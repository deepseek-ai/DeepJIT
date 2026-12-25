#include <deep_jit/utils/executor.hpp>

#include <cassert>
#include <cerrno>
#include <cstdlib>
#include <iostream>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

using namespace std::chrono_literals;
using deep_jit::IOTimeoutError;
using deep_jit::ThreadExecutor;

thread_local int worker_marker = 0;

template<typename F>
void expect_timeout(F&& f) {
    try {
        f();
        assert(false && "expected a timeout");
    } catch (const IOTimeoutError&) {}
}

void test_results_and_errors() {
    ThreadExecutor executor;
    auto id = executor.run([] { return std::this_thread::get_id(); });
    assert(id != std::this_thread::get_id());
    assert(executor.run([] { return std::this_thread::get_id(); }) == id);
    assert(executor.run([p = std::make_unique<int>(42)] { return *p; }) == 42);
    auto value = executor.run([] { return std::make_unique<int>(17); });
    assert(*value == 17);
    int count = 0;
    auto increment = [&] { ++count; };
    executor.run(increment, 0ms);
    assert(count == 1);
    assert(&executor.run([&]() -> int& { return count; }) == &count);
    try {
        executor.run([] {
            worker_marker = 77;
            throw std::runtime_error("injected I/O failure");
        });
        assert(false);
    } catch (const std::runtime_error& error) {
        assert(std::string(error.what()) == "injected I/O failure");
    }
    assert(executor.run([] { return worker_marker; }) == 0);
}

void test_independent_timeouts() {
    ThreadExecutor executor;
    std::promise<void> started, release, finished;
    auto gate = release.get_future().share();
    auto old_worker = std::async(std::launch::async, [&] {
        expect_timeout([&] {
            executor.run([&, gate] {
                started.set_value();
                gate.wait();
                finished.set_value();
            }, 100ms);
        });
    });
    started.get_future().get();
    std::vector<std::future<int>> callers;
    for (int i = 0; i < 4; ++i) {
        callers.push_back(std::async(std::launch::async, [&executor, i] {
            return executor.run([i] {
                std::this_thread::sleep_for(60ms);
                return i;
            }, 200ms);
        }));
    }
    old_worker.get();
    for (int i = 0; i < 4; ++i)
        assert(callers[i].get() == i);
    release.set_value();
    finished.get_future().get();
    assert(executor.run([] { return 42; }) == 42);
}

void test_capture_destruction() {
    ThreadExecutor executor;
    std::promise<void> release, destroyed;
    auto gate = release.get_future().share();
    const auto caller = std::this_thread::get_id();
    auto deleter = [&, gate, caller](int* pointer) {
        assert(std::this_thread::get_id() != caller);
        gate.wait();
        delete pointer;
        destroyed.set_value();
    };
    expect_timeout([&] {
        executor.run([p = std::unique_ptr<int, decltype(deleter)>(new int(7), deleter)] {
            return *p;
        }, 50ms);
    });
    assert(executor.run([] { return 23; }) == 23);
    release.set_value();
    destroyed.get_future().get();
}

void test_timeout_completion_race() {
    ThreadExecutor executor;
    for (int i = 0; i < 150; ++i) {
        try {
            executor.run([] { std::this_thread::sleep_for(1ms); }, 1ms);
        } catch (const IOTimeoutError&) {}
        assert(executor.run([i] { return i; }, 500ms) == i);
    }
}

void test_consecutive_timeouts() {
    ThreadExecutor executor;
    std::promise<void> release;
    auto gate = release.get_future().share();
    std::vector<std::future<void>> finished;
    for (int i = 0; i < 3; ++i) {
        std::promise<void> completion;
        finished.push_back(completion.get_future());
        const auto start = std::chrono::steady_clock::now();
        expect_timeout([&] {
            executor.run([gate, completion = std::move(completion)]() mutable {
                gate.wait();
                completion.set_value();
            }, 40ms);
        });
        assert(std::chrono::steady_clock::now() - start >= 40ms);
    }
    assert(executor.run([] { return 11; }) == 11);
    release.set_value();
    for (auto& future : finished)
        future.get();
}

void test_run_in_iothread() {
    const auto worker = deep_jit::run_in_iothread([] { return std::this_thread::get_id(); });
    assert(worker != std::this_thread::get_id());
    assert(deep_jit::run_in_iothread([worker] {
        assert(std::this_thread::get_id() == worker);
        return deep_jit::run_in_iothread([p = std::make_unique<int>(42)] { return *p; });
    }) == 42);
    try {
        deep_jit::run_in_iothread([] {
            deep_jit::run_in_iothread([] { throw std::runtime_error("nested failure"); });
        });
        assert(false);
    } catch (const std::runtime_error& error) {
        assert(std::string(error.what()) == "nested failure");
    }
    assert(deep_jit::run_in_iothread([] { return 7; }) == 7);
}

void wait_clean_child(const pid_t child, const std::chrono::milliseconds timeout = 3s) {
    assert(child > 0);
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    int status = 0;
    while (true) {
        const pid_t reaped = ::waitpid(child, &status, WNOHANG);
        if (reaped == child)
            break;
        assert(reaped == 0 or (reaped < 0 and errno == EINTR));
        if (std::chrono::steady_clock::now() >= deadline) {
            ::kill(child, SIGKILL);
            while (::waitpid(child, &status, 0) < 0 and errno == EINTR) {}
            assert(false && "forked child hung");
        }
        std::this_thread::sleep_for(1ms);
    }
    assert(WIFEXITED(status) and WEXITSTATUS(status) == 0);
}

void test_fork_safety() {
    auto local = std::make_unique<ThreadExecutor>();
    const auto parent_local_worker = local->run([] { return std::this_thread::get_id(); });
    const auto parent_io_worker = deep_jit::run_in_iothread([] { return std::this_thread::get_id(); });
    assert(parent_local_worker != std::this_thread::get_id());
    assert(parent_io_worker != std::this_thread::get_id());
    std::cout.flush();
    std::cerr.flush();

    // Child 1: exits without touching DeepJIT; local and global destructors must not detach dead parent threads.
    const pid_t exit_child = ::fork();
    if (exit_child == 0) {
        local.reset();
        std::exit(0);
    }
    wait_clean_child(exit_child);

    // Child 2: continues using both local ThreadExecutor (including 0ms timeout) and global io_executor,
    // and forks a grandchild that also uses io_executor.
    const pid_t work_child = ::fork();
    if (work_child == 0) {
        const auto child_local_worker = local->run([] { return std::this_thread::get_id(); }, 0ms);
        assert(child_local_worker != std::this_thread::get_id());
        assert(local->run([] { return 77; }, 500ms) == 77);
        const auto child_io_worker = deep_jit::run_in_iothread([] { return std::this_thread::get_id(); });
        assert(child_io_worker != std::this_thread::get_id());
        assert(deep_jit::run_in_iothread([] { return 99; }) == 99);

        const pid_t grandchild = ::fork();
        if (grandchild == 0) {
            assert(deep_jit::run_in_iothread([] { return 123; }) == 123);
            local.reset();
            std::exit(0);
        }
        wait_clean_child(grandchild, 2s);
        local.reset();
        std::exit(0);
    }
    wait_clean_child(work_child, 5s);

    // Parent workers remain intact and reusable after children exit.
    assert(local->run([] { return std::this_thread::get_id(); }) == parent_local_worker);
    assert(deep_jit::run_in_iothread([] { return std::this_thread::get_id(); }) == parent_io_worker);
}

int main(int argc, char** argv) {
    if (argc > 1) {
        if (std::string_view(argv[1]) == "disable-fallback") {
            const auto caller = std::this_thread::get_id();
            assert(deep_jit::detail::disable_cache_fallback());
            assert(deep_jit::run_in_iothread([] { return std::this_thread::get_id(); }) == caller);
            assert(not deep_jit::detail::in_iothread);
            return 0;
        }
        // The process must exit without joining this permanently blocked worker.
        std::promise<void> release;
        auto gate = release.get_future().share();
        ThreadExecutor executor;
        expect_timeout([&] { executor.run([gate] { gate.wait(); }, 20ms); });
        return 0;
    }
    test_fork_safety();
    test_results_and_errors();
    test_independent_timeouts();
    test_capture_destruction();
    test_timeout_completion_race();
    test_consecutive_timeouts();
    test_run_in_iothread();
    std::cout << "Executor tests passed\n";
}
