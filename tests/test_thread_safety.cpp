#define DJ_DISABLE_GIL 1

#include <deep_jit/cache/memory.hpp>
#include <deep_jit/utils/lazy.hpp>
#include <deep_jit/utils/parser.hpp>

#include <atomic>
#include <barrier>
#include <cassert>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace std::chrono_literals;

void test_lazy_init_concurrent() {
    for (int round = 0; round < 32; ++round) {
        std::atomic<int> calls{0};
        deep_jit::LazyInit<int> lazy([&calls] {
            ++calls;
            std::this_thread::sleep_for(1ms);
            return std::make_shared<int>(42);
        });
        constexpr int kThreads = 16;
        std::barrier start(kThreads);
        std::vector<std::thread> threads;
        std::vector<int*> pointers(kThreads, nullptr);
        std::vector<std::shared_ptr<int>> shared(kThreads);
        for (int t = 0; t < kThreads; ++t) {
            threads.emplace_back([&, t] {
                start.arrive_and_wait();
                pointers[t] = lazy.operator->();
                shared[t] = lazy.get();
            });
        }
        for (auto& thread : threads)
            thread.join();
        assert(calls.load() == 1);
        for (int t = 0; t < kThreads; ++t) {
            assert(pointers[t] == pointers[0]);
            assert(shared[t].get() == pointers[0]);
            assert(*shared[t] == 42);
        }
    }
}

void test_parser_concurrent() {
    const auto dir = std::filesystem::temp_directory_path() / "deep-jit-parser-thread-test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir / "pkg");
    {
        std::ofstream(dir / "pkg/leaf.hpp") << "inline int leaf() { return 1; }\n";
        std::ofstream(dir / "pkg/mid_a.hpp") << "#include <pkg/leaf.hpp>\ninline int mid_a() { return leaf() + 1; }\n";
        std::ofstream(dir / "pkg/mid_b.hpp") << "#include <pkg/leaf.hpp>\ninline int mid_b() { return leaf() + 2; }\n";
        std::ofstream(dir / "pkg/top.hpp") << "#include <pkg/mid_a.hpp>\n#include <pkg/mid_b.hpp>\n";
        std::ofstream(dir / "pkg/cycle_a.hpp") << "#include <pkg/cycle_b.hpp>\n";
        std::ofstream(dir / "pkg/cycle_b.hpp") << "#include <pkg/cycle_a.hpp>\n";
    }

    const std::string source = "#include <pkg/top.hpp>\n__global__ void k() {}\n";
    deep_jit::Parser ref({dir}, {"pkg/"});
    const auto expected = ref.parse_into_hash(source);

    for (int round = 0; round < 32; ++round) {
        deep_jit::Parser parser({dir}, {"pkg/"});
        constexpr int kThreads = 16;
        std::barrier start(kThreads);
        std::vector<std::thread> threads;
        std::vector<std::string> results(kThreads);
        for (int t = 0; t < kThreads; ++t) {
            threads.emplace_back([&, t] {
                start.arrive_and_wait();
                for (int iter = 0; iter < 50; ++iter) {
                    results[t] = parser.parse_into_hash(source);
                    assert(results[t] == expected);
                }
            });
        }
        for (auto& thread : threads)
            thread.join();
    }

    // Circular include still throws cleanly without corrupting parser state.
    deep_jit::Parser cycle_parser({dir}, {"pkg/"});
    bool threw = false;
    try {
        (void)cycle_parser.parse_into_hash("#include <pkg/cycle_a.hpp>\n");
    } catch (const deep_jit::exception::Exception&) {
        threw = true;
    }
    assert(threw);
    assert(cycle_parser.parse_into_hash(source) == expected);

    std::filesystem::remove_all(dir);
}

void test_mem_cache_concurrent() {
    // Same-key cold miss coalesces onto a single factory call.
    for (int round = 0; round < 16; ++round) {
        deep_jit::MemCache<std::string, int> cache;
        std::atomic<int> builds{0};
        constexpr int kThreads = 16;
        std::barrier start(kThreads);
        std::vector<std::thread> threads;
        std::vector<std::shared_ptr<int>> values(kThreads);
        for (int t = 0; t < kThreads; ++t) {
            threads.emplace_back([&, t] {
                start.arrive_and_wait();
                values[t] = cache.get_or_create("same", [&builds] {
                    ++builds;
                    std::this_thread::sleep_for(2ms);
                    return std::make_shared<int>(99);
                });
            });
        }
        for (auto& thread : threads)
            thread.join();
        assert(builds.load() == 1);
        for (int t = 0; t < kThreads; ++t) {
            assert(values[t].get() == values[0].get());
            assert(*values[t] == 99);
        }
    }

    // Distinct keys + mixed hits/misses run concurrently without contention or races.
    {
        deep_jit::MemCache<int, int> cache;
        std::atomic<int> builds{0};
        constexpr int kThreads = 16;
        constexpr int kKeys = 64;
        std::barrier start(kThreads);
        std::vector<std::thread> threads;
        for (int t = 0; t < kThreads; ++t) {
            threads.emplace_back([&, t] {
                start.arrive_and_wait();
                for (int iter = 0; iter < 100; ++iter) {
                    const int key = (t * 7 + iter) % kKeys;
                    auto v = cache.get_or_create(key, [key, &builds] {
                        ++builds;
                        return std::make_shared<int>(key * 3);
                    });
                    assert(*v == key * 3);
                }
            });
        }
        for (auto& thread : threads)
            thread.join();
        assert(builds.load() == kKeys);
    }

    // Failure propagates to coalesced waiters and allows subsequent retries.
    {
        deep_jit::MemCache<std::string, int> cache;
        std::atomic<int> attempts{0};
        constexpr int kThreads = 8;
        std::barrier start(kThreads);
        std::atomic<int> failures{0};
        std::vector<std::thread> threads;
        for (int t = 0; t < kThreads; ++t) {
            threads.emplace_back([&] {
                start.arrive_and_wait();
                try {
                    (void)cache.get_or_create("flaky", [&attempts]() -> std::shared_ptr<int> {
                        ++attempts;
                        std::this_thread::sleep_for(5ms);
                        throw std::runtime_error("transient compile failure");
                    });
                    assert(false);
                } catch (const std::runtime_error& error) {
                    assert(std::string(error.what()) == "transient compile failure");
                    ++failures;
                }
            });
        }
        for (auto& thread : threads)
            thread.join();
        assert(attempts.load() == 1);
        assert(failures.load() == kThreads);

        auto recovered = cache.get_or_create("flaky", [] { return std::make_shared<int>(7); });
        assert(*recovered == 7);
    }
}

int main() {
    test_lazy_init_concurrent();
    test_parser_concurrent();
    test_mem_cache_concurrent();
    return 0;
}
