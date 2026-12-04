#pragma once

#include <concepts>
#include <filesystem>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>

#include <deep_jit/cache/disk.hpp>
#include <deep_jit/cache/memory.hpp>
#include <deep_jit/runtime/config.hpp>
#include <deep_jit/runtime/precompiler.hpp>
#include <deep_jit/utils/env.hpp>
#include <deep_jit/utils/gil.hpp>
#include <deep_jit/utils/hash.hpp>
#include <deep_jit/utils/lazy.hpp>
#include <deep_jit/utils/parser.hpp>

namespace deep_jit {

namespace detail {

template <typename Backend>
concept HasDeviceVariants = requires(const typename Backend::Device& dev) {
    typename Backend::Device::Properties;
    { dev.get_arch_major() } -> std::same_as<int>;
};

template <typename SourceFn, typename Backend>
concept VariantSourceFn = HasDeviceVariants<Backend> and
                          not std::convertible_to<SourceFn, std::string> and
                          requires(SourceFn& fn, const typename Backend::Device& dev) {
                              { fn(dev) } -> std::convertible_to<std::string>;
                          };

template <typename Backend>
struct VariantTraits {
    struct Empty {};
    using Device = Empty;
    using Storage = Empty;
};

template <HasDeviceVariants Backend>
struct VariantTraits<Backend> {
    using Device = typename Backend::Device;
    using Storage = std::vector<Device>;
};

}  // namespace detail

template <typename Backend>
class Runtime {
public:
    using Device = Backend::Device;
    using Kernel = Backend::Kernel;
    using CompilerOptions = Backend::CompilerOptions;
    using LaunchOptions = Backend::LaunchOptions;

    Config config;
    Env env;
    Device device;
    CompilerOptions default_compiler_options;
    LaunchOptions default_launch_options;
    DiskCache disk_cache;
    Backend backend;
    Parser parser;
    MemCache<std::string, Kernel> mem_cache;
    hash::FNV1a hash_base;

    explicit Runtime(Config config)
        : config(std::move(config)),
          env(this->config.env_prefix),
          default_compiler_options(CompilerOptions::default_options(env, device)),
          default_launch_options(LaunchOptions::default_options(env)),
          disk_cache(DiskCache::from_env(env)),
          backend(env),
          parser(this->config.include_dirs, this->config.include_prefixes),
          compile_variants_enabled(env.get<bool>("JIT_COMPILE_VARIANTS", true)) {
        // Hash contains 5 parts:
        //   - Extra signature (base, unchanged)
        //   - Compiler version (base, unchanged)
        //   - Compiler options
        //   - Post hook
        //   - Code (contains its includes)
        hash_base.update(this->config.extra_signature);
        hash_base.update(this->backend.compiler_info.get_hash());

        if (env.get<bool>("JIT_DRY_RUN", false)) {
            const auto num_cpus = std::thread::hardware_concurrency();
            const int num_workers = env.get<int>("JIT_COMPILE_THREADS", num_cpus == 0 ? 1 : static_cast<int>(num_cpus));
            precompiler = std::make_unique<Precompiler>(num_workers);
        }
    }

    // Register target devices for sidecar multi-variant compilation.
    // Passing an empty list clears registered variants and restores single-device compilation.
    void register_variants(std::vector<typename detail::VariantTraits<Backend>::Device> variants)
        requires detail::HasDeviceVariants<Backend> {
        const std::lock_guard lock(variants_mutex);
        registered_variants = std::move(variants);
    }

    std::shared_ptr<Kernel> compile(const std::string& name, const std::string& source, const CompilerOptions& override_options = {}) {
        const auto options = default_compiler_options.override_with(override_options);
        const auto key = cache_key(source, options);
        if (precompiler) {
            enqueue_precompile(
                name, [&](const Device&) -> const std::string& { return source; }, source, key, options, override_options);
            return nullptr;
        }
        return mem_cache.get_or_create(key, [&] {
            return compile_primary_and_sidecars<true>(
                name, [&](const Device&) -> const std::string& { return source; }, source, key, options, override_options);
        });
    }

    template <typename SourceFn>
        requires detail::VariantSourceFn<SourceFn, Backend>
    std::shared_ptr<Kernel> compile(const std::string& name, SourceFn&& source_fn, const CompilerOptions& override_options = {}) {
        const std::string source = source_fn(device);
        if (precompiler) {
            const auto options = default_compiler_options.override_with(override_options);
            const std::string key = source.empty() ? std::string{} : cache_key(source, options);
            enqueue_precompile(name, source_fn, source, key, options, override_options);
            return nullptr;
        }
        DJ_HOST_ASSERT(not source.empty(), "source generator returned empty source for current device");
        const auto options = default_compiler_options.override_with(override_options);
        const auto key = cache_key(source, options);
        return mem_cache.get_or_create(key, [&] {
            return compile_primary_and_sidecars<true>(name, source_fn, source, key, options, override_options);
        });
    }

    std::filesystem::path compile_without_load(const std::string& name, const std::string& source, const CompilerOptions& override_options = {}) {
        const auto options = default_compiler_options.override_with(override_options);
        const auto key = cache_key(source, options);
        return compile_primary_and_sidecars<false>(
            name, [&](const Device&) -> const std::string& { return source; }, source, key, options, override_options);
    }

    template <typename SourceFn>
        requires detail::VariantSourceFn<SourceFn, Backend>
    std::filesystem::path compile_without_load(const std::string& name, SourceFn&& source_fn, const CompilerOptions& override_options = {}) {
        const std::string source = source_fn(device);
        const auto options = default_compiler_options.override_with(override_options);
        const std::string key = source.empty() ? std::string{} : cache_key(source, options);
        return compile_primary_and_sidecars<false>(name, source_fn, source, key, options, override_options);
    }

    std::filesystem::path compile(const std::string& name, const std::string& source,
                                  const std::string& key, const CompilerOptions& options) const {
        return compile_impl<false>(name, source, key, options);
    }

    template <typename... Args>
    void launch(const std::shared_ptr<Kernel>& kernel, const LaunchOptions& override_options, const Args&... args) {
        if (precompiler)
            return;
        DJ_HOST_ASSERT(kernel != nullptr, "kernel must not be null");
        kernel->launch(default_launch_options.override_with(override_options), args...);
    }

    std::string cache_key(const std::string& source, const CompilerOptions& options) {
        auto hash = hash_base;
        options.update_hash(hash);
        return hash.update(options.get_post_hook_hash(config))
                   .update(parser.parse_into_hash(source))
                   .get_hex_digest();
    }

private:
    std::unique_ptr<Precompiler> precompiler;
    bool compile_variants_enabled = true;
    mutable std::mutex variants_mutex;
    [[no_unique_address]] typename detail::VariantTraits<Backend>::Storage registered_variants{};

    struct VariantTarget {
        std::string source;
        std::string key;
        CompilerOptions options;
    };

    [[nodiscard]] std::vector<Device> snapshot_variants() const requires detail::HasDeviceVariants<Backend> {
        const std::lock_guard lock(variants_mutex);
        return registered_variants;
    }

    template <typename SourceFn>
    std::vector<VariantTarget> collect_sidecar_targets(SourceFn&& source_fn,
                                                       const CompilerOptions& override_options,
                                                       const std::vector<Device>& variants,
                                                       const std::string& primary_key)
        requires detail::HasDeviceVariants<Backend> {
        std::vector<VariantTarget> targets;
        std::unordered_set<std::string> seen;
        if (not primary_key.empty())
            seen.insert(primary_key);
        for (const auto& variant: variants) {
            if (variant.get_arch_major() != device.get_arch_major())
                continue;
            std::string src = source_fn(variant);
            if (src.empty())
                continue;
            auto opts = Backend::resolve_variant_options(default_compiler_options, override_options, device, variant);
            auto key = cache_key(src, opts);
            if (seen.insert(key).second)
                targets.push_back({std::move(src), std::move(key), std::move(opts)});
        }
        return targets;
    }

    template <typename SourceFn>
    void enqueue_precompile(const std::string& name,
                            SourceFn&& source_fn,
                            const std::string& cur_source,
                            const std::string& cur_key,
                            const CompilerOptions& cur_options,
                            const CompilerOptions& override_options) {
        if (not cur_source.empty()) {
            const auto primary_dedup = name + "." + cur_key;
            if (precompiler->is_submitted(primary_dedup))
                return;
            precompiler->enqueue(primary_dedup, [this, name, cur_source, cur_key, cur_options] {
                compile_impl<false>(name, cur_source, cur_key, cur_options);
            });
        }
        if constexpr (detail::HasDeviceVariants<Backend>) {
            if (compile_variants_enabled) {
                if (const auto variants = snapshot_variants(); not variants.empty()) {
                    for (auto& t: collect_sidecar_targets(source_fn, override_options, variants, cur_key)) {
                        const auto dedup_key = name + "." + t.key;
                        precompiler->enqueue(dedup_key, [this, name, t = std::move(t)] {
                            compile_impl<false>(name, t.source, t.key, t.options);
                        });
                    }
                }
            }
        }
    }

    std::filesystem::path compile_sidecars_only(const std::string& name,
                                                const std::vector<VariantTarget>& sidecars) const
        requires detail::HasDeviceVariants<Backend> {
        [[maybe_unused]] GilScopedRelease gil_release;
        std::vector<std::future<std::filesystem::path>> futures;
        futures.reserve(sidecars.size());
        for (const auto& t: sidecars) {
            futures.push_back(std::async(std::launch::async, [this, &name, &t] {
                return compile_impl<false>(name, t.source, t.key, t.options);
            }));
        }
        std::filesystem::path result;
        std::exception_ptr first_error;
        for (auto& fut: futures) {
            try {
                const auto path = fut.get();
                if (result.empty())
                    result = path;
            } catch (...) {
                if (not first_error)
                    first_error = std::current_exception();
            }
        }
        if (first_error)
            std::rethrow_exception(first_error);
        return result;
    }

    // Check primary disk cache first; only evaluate and compile sidecar variants when
    // the primary entry misses disk cache and actually requires compilation.
    template <bool load, typename SourceFn>
    auto compile_primary_and_sidecars(const std::string& name,
                                      SourceFn&& source_fn,
                                      const std::string& cur_source,
                                      const std::string& cur_key,
                                      const CompilerOptions& cur_options,
                                      const CompilerOptions& override_options) {
        if constexpr (not detail::HasDeviceVariants<Backend>) {
            return compile_impl<load>(name, cur_source, cur_key, cur_options);
        } else {
            if (not compile_variants_enabled)
                return compile_impl<load>(name, cur_source, cur_key, cur_options);

            if constexpr (not load) {
                if (cur_source.empty()) {
                    const auto variants = snapshot_variants();
                    if (variants.empty())
                        return std::filesystem::path{};
                    const auto sidecars = collect_sidecar_targets(source_fn, override_options, variants, cur_key);
                    return compile_sidecars_only(name, sidecars);
                }
            }

            std::optional<GilScopedRelease> gil_release(std::in_place);
            std::vector<VariantTarget> sidecars;
            std::vector<std::future<std::filesystem::path>> futures;
            bool sidecars_started = false;
            std::exception_ptr first_error;
            using Result = std::conditional_t<load, std::shared_ptr<Kernel>, std::filesystem::path>;
            Result result{};

            size_t first_root = 0;
            for (;;) {
                auto entry = disk_cache.entry(name, cur_key, first_root);
                try {
                    if (not entry.hit) {
                        if (not sidecars_started) {
                            sidecars_started = true;
                            if (const auto variants = snapshot_variants(); not variants.empty()) {
                                // Re-acquire GIL (if originally held) while evaluating `source_fn` and `parser`.
                                gil_release.reset();
                                sidecars = collect_sidecar_targets(source_fn, override_options, variants, cur_key);
                                gil_release.emplace();
                                futures.reserve(sidecars.size());
                                for (const auto& t: sidecars) {
                                    futures.push_back(std::async(std::launch::async, [this, &name, &t] {
                                        return compile_impl<false>(name, t.source, t.key, t.options);
                                    }));
                                }
                            }
                        }
                        backend.compile(cur_source, entry.path, env, config, cur_options);
                        entry.commit();
                    }
                    if constexpr (load) {
                        if constexpr (requires { backend.load(entry.path, env, disk_cache); })
                            result = backend.load(entry.path, env, disk_cache);
                        else
                            result = Backend::load(entry.path, env);
                    } else {
                        result = entry.path;
                    }
                    break;
                } catch (const std::exception& error) {
                    if (detail::disable_cache_fallback()) {
                        first_error = std::current_exception();
                        break;
                    }
                    entry.abandoned = dynamic_cast<const IOTimeoutError*>(&error) != nullptr or
                                      std::string_view(error.what()).find("command timed out") != std::string_view::npos;
                    disk_cache.report_error(entry.root_index, error);
                    first_root = entry.root_index + 1;
                    if (first_root == disk_cache.paths.size()) {
                        first_error = std::current_exception();
                        break;
                    }
                } catch (...) {
                    first_error = std::current_exception();
                    break;
                }
            }

            for (auto& fut: futures) {
                try {
                    fut.get();
                } catch (...) {
                    if (not first_error)
                        first_error = std::current_exception();
                }
            }
            if (first_error)
                std::rethrow_exception(first_error);
            return result;
        }
    }

    template <bool load>
    auto compile_impl(const std::string& name, const std::string& source,
                      const std::string& key, const CompilerOptions& options) const {
        [[maybe_unused]] GilScopedRelease gil_release;
        size_t first_root = 0;
        for (;;) {
            auto entry = disk_cache.entry(name, key, first_root);
            try {
                if (not entry.hit) {
                    backend.compile(source, entry.path, env, config, options);
                    entry.commit();
                }
                if constexpr (load) {
                    if constexpr (requires { backend.load(entry.path, env, disk_cache); })
                        return backend.load(entry.path, env, disk_cache);
                    else
                        return Backend::load(entry.path, env);
                } else {
                    return entry.path;
                }
            } catch (const std::exception& error) {
                if (detail::disable_cache_fallback())
                    throw;
                // Only timed-out IO or timed-out commands can still be using this directory.
                entry.abandoned = dynamic_cast<const IOTimeoutError*>(&error) != nullptr or
                                  std::string_view(error.what()).find("command timed out") != std::string_view::npos;
                disk_cache.report_error(entry.root_index, error);
                first_root = entry.root_index + 1;
                if (first_root == disk_cache.paths.size()) throw;
            }
        }
    }
};

template <typename Backend>
inline LazyInit<Runtime<Backend>> create_lazy_jit(Config config) {
    return LazyInit<Runtime<Backend>>([config = std::move(config)] {
        return std::make_shared<Runtime<Backend>>(config);
    });
}

}  // namespace deep_jit
