#pragma once

#include <algorithm>
#include <concepts>
#include <filesystem>
#include <future>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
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
concept SupportsVariants = requires(const typename Backend::Device& dev,
                                    const typename Backend::CompilerOptions& opts) {
    { dev.get_arch_major() } -> std::same_as<int>;
    { Backend::resolve_variant_options(opts, opts, dev, dev) } -> std::same_as<typename Backend::CompilerOptions>;
};

template <typename Prop, typename Device>
concept DevicePropertyFor = std::equality_comparable<Prop> and requires(const Device& dev) {
    { Prop::from(dev) } -> std::same_as<Prop>;
};

// Matches callables whose parameters are all `DevicePropertyFor<..., Device>`
// (including 0-parameter callables), exposing `Tuple` and `project(dev)` for deduplication.
template <typename T, typename Device>
struct ProjectedCall : std::false_type {};

template <typename Device, bool NoExcept, typename R, typename... Props>
    requires (std::convertible_to<R, std::string> and (DevicePropertyFor<std::remove_cvref_t<Props>, Device> and ...))
struct ProjectedCall<R (*)(Props...) noexcept(NoExcept), Device> : std::true_type {
    using Tuple = std::tuple<std::remove_cvref_t<Props>...>;
    [[nodiscard]] static Tuple project([[maybe_unused]] const Device& dev) {
        return {std::remove_cvref_t<Props>::from(dev)...};
    }
};

template <typename Device, bool NoExcept, typename C, typename R, typename... Props>
struct ProjectedCall<R (C::*)(Props...) const noexcept(NoExcept), Device> : ProjectedCall<R (*)(Props...) noexcept(NoExcept), Device> {};

template <typename Device, bool NoExcept, typename C, typename R, typename... Props>
struct ProjectedCall<R (C::*)(Props...) noexcept(NoExcept), Device> : ProjectedCall<R (*)(Props...) noexcept(NoExcept), Device> {};

template <typename Fn, typename Device>
    requires requires { &std::decay_t<Fn>::operator(); }
struct ProjectedCall<Fn, Device> : ProjectedCall<decltype(&std::decay_t<Fn>::operator()), Device> {};

template <typename SourceFn, typename Backend>
concept VariantSourceFn =
    SupportsVariants<Backend> and
    not std::convertible_to<SourceFn, std::string> and
    ProjectedCall<SourceFn, typename Backend::Device>::value;

struct NoopOnMiss {};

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

    void register_variants(std::vector<Device> target_variants) requires detail::SupportsVariants<Backend> {
        variants = std::move(target_variants);
    }

    std::shared_ptr<Kernel> compile(const std::string& name, const std::string& source, const CompilerOptions& override_options = {}) {
        return compile_entry<true>(name, [&]() -> const std::string& { return source; }, override_options);
    }

    template <typename SourceFn>
        requires detail::VariantSourceFn<SourceFn, Backend>
    std::shared_ptr<Kernel> compile(const std::string& name, SourceFn&& source_fn, const CompilerOptions& override_options = {}) {
        return compile_entry<true>(name, source_fn, override_options);
    }

    std::filesystem::path compile_without_load(const std::string& name, const std::string& source, const CompilerOptions& override_options = {}) {
        return compile_entry<false>(name, [&]() -> const std::string& { return source; }, override_options);
    }

    template <typename SourceFn>
        requires detail::VariantSourceFn<SourceFn, Backend>
    std::filesystem::path compile_without_load(const std::string& name, SourceFn&& source_fn, const CompilerOptions& override_options = {}) {
        return compile_entry<false>(name, source_fn, override_options);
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
        return options_hash(options).update(parser.parse_into_hash(source)).get_hex_digest();
    }

private:
    struct VariantTarget {
        std::string source;
        std::string key;
        CompilerOptions options;
    };

    std::unique_ptr<Precompiler> precompiler;
    bool compile_variants_enabled = true;
    std::vector<Device> variants;
    std::optional<std::pair<CompilerOptions, hash::FNV1a>> cached_default_options_hash;

    [[nodiscard]] hash::FNV1a options_hash(const CompilerOptions& options) const {
        auto hash = hash_base;
        options.update_hash(hash);
        hash.update(options.get_post_hook_hash(config));
        return hash;
    }

    [[nodiscard]] hash::FNV1a default_options_hash() {
        if (not cached_default_options_hash or cached_default_options_hash->first != default_compiler_options)
            cached_default_options_hash.emplace(default_compiler_options, options_hash(default_compiler_options));
        return cached_default_options_hash->second;
    }

    template <typename SourceFn>
    std::vector<VariantTarget> collect_sidecar_targets(SourceFn& source_fn,
                                                       const std::string& cur_source,
                                                       const std::string& cur_source_hash,
                                                       const std::string& primary_key,
                                                       const CompilerOptions& override_options)
        requires detail::SupportsVariants<Backend> {
        using Call = detail::ProjectedCall<SourceFn, Device>;
        struct Cached {
            typename Call::Tuple props;
            std::string source;
            std::string hash;
        };
        std::vector<Cached> proj_cache = {{Call::project(device), cur_source, cur_source_hash}};
        std::vector<VariantTarget> targets;
        std::unordered_set<std::string> seen;
        if (not primary_key.empty())
            seen.insert(primary_key);

        for (const auto& variant: variants) {
            if (variant.get_arch_major() != device.get_arch_major())
                continue;
            const auto props = Call::project(variant);
            auto it = std::ranges::find_if(proj_cache, [&](const auto& e) { return e.props == props; });
            if (it == proj_cache.end()) {
                std::string src = std::apply(source_fn, props);
                std::string hash = src.empty() ? std::string{} : parser.parse_into_hash(src);
                proj_cache.push_back({props, std::move(src), std::move(hash)});
                it = std::prev(proj_cache.end());
            }
            if (it->source.empty())
                continue;
            auto opts = Backend::resolve_variant_options(default_compiler_options, override_options, device, variant);
            auto key = options_hash(opts).update(it->hash).get_hex_digest();
            if (seen.insert(key).second)
                targets.push_back({it->source, std::move(key), std::move(opts)});
        }
        return targets;
    }

    template <bool load, typename SourceFn>
    auto compile_entry(const std::string& name, SourceFn&& source_fn, const CompilerOptions& override_options) {
        using Call = detail::ProjectedCall<SourceFn, Device>;
        const auto cur_props = Call::project(device);
        decltype(auto) source = std::apply(source_fn, cur_props);
        if constexpr (load) {
            if (not precompiler)
                DJ_HOST_ASSERT(not source.empty(), "source generator returned empty source for current device");
        }

        std::optional<CompilerOptions> overridden;
        if (override_options != CompilerOptions{})
            overridden.emplace(default_compiler_options.override_with(override_options));
        const auto& options = overridden ? *overridden : default_compiler_options;

        std::string source_hash, key;
        if (not source.empty()) {
            source_hash = parser.parse_into_hash(source);
            auto hash = overridden ? options_hash(options) : default_options_hash();
            key = hash.update(source_hash).get_hex_digest();
        }

        if constexpr (load) {
            if (precompiler) {
                enqueue_precompile(name, source_fn, source, source_hash, key, options, override_options);
                return std::shared_ptr<Kernel>{};
            }
            return mem_cache.get_or_create(key, [&] {
                return compile_with_sidecars<true>(name, source_fn, source, source_hash, key, options, override_options);
            });
        } else {
            return compile_with_sidecars<false>(name, source_fn, source, source_hash, key, options, override_options);
        }
    }

    template <typename SourceFn>
    void enqueue_precompile(const std::string& name,
                            [[maybe_unused]] SourceFn& source_fn,
                            const std::string& cur_source,
                            [[maybe_unused]] const std::string& cur_source_hash,
                            const std::string& cur_key,
                            const CompilerOptions& cur_options,
                            [[maybe_unused]] const CompilerOptions& override_options) {
        if (not cur_source.empty()) {
            precompiler->enqueue(name + "." + cur_key, [this, name, cur_source, cur_key, cur_options] {
                compile_impl<false>(name, cur_source, cur_key, cur_options);
            });
        }
        if constexpr (detail::SupportsVariants<Backend>) {
            if (compile_variants_enabled and not variants.empty()) {
                for (auto& t: collect_sidecar_targets(source_fn, cur_source, cur_source_hash, cur_key, override_options)) {
                    precompiler->enqueue(name + "." + t.key, [this, name, t = std::move(t)] {
                        compile_impl<false>(name, t.source, t.key, t.options);
                    });
                }
            }
        }
    }

    // Check primary disk cache first; only evaluate and compile sidecar variants when
    // the primary entry misses disk cache and actually requires compilation.
    template <bool load, typename SourceFn>
    auto compile_with_sidecars(const std::string& name,
                               [[maybe_unused]] SourceFn& source_fn,
                               const std::string& cur_source,
                               [[maybe_unused]] const std::string& cur_source_hash,
                               const std::string& cur_key,
                               const CompilerOptions& cur_options,
                               [[maybe_unused]] const CompilerOptions& override_options) {
        if constexpr (not detail::SupportsVariants<Backend>) {
            return compile_impl<load>(name, cur_source, cur_key, cur_options);
        } else {
            if (not compile_variants_enabled or variants.empty())
                return compile_impl<load>(name, cur_source, cur_key, cur_options);

            std::vector<VariantTarget> sidecars;
            std::vector<std::future<std::filesystem::path>> futures;
            bool sidecars_started = false;
            auto start_sidecars = [&] {
                if (sidecars_started)
                    return;
                sidecars_started = true;
                sidecars = collect_sidecar_targets(source_fn, cur_source, cur_source_hash, cur_key, override_options);
                futures.reserve(sidecars.size());
                for (const auto& t: sidecars) {
                    futures.push_back(std::async(std::launch::async, [this, &name, &t] {
                        return compile_impl<false>(name, t.source, t.key, t.options);
                    }));
                }
            };
            auto join_sidecars = [&](const bool rethrow) {
                if (futures.empty())
                    return std::filesystem::path{};
                [[maybe_unused]] GilScopedRelease gil_release;
                std::filesystem::path first_path;
                std::exception_ptr sidecar_error;
                for (auto& fut: futures) {
                    try {
                        auto path = fut.get();
                        if (first_path.empty())
                            first_path = std::move(path);
                    } catch (...) {
                        if (not sidecar_error)
                            sidecar_error = std::current_exception();
                    }
                }
                if (rethrow and sidecar_error)
                    std::rethrow_exception(sidecar_error);
                return first_path;
            };

            if constexpr (not load) {
                if (cur_source.empty()) {
                    start_sidecars();
                    return join_sidecars(true);
                }
            }

            try {
                auto result = compile_impl<load>(name, cur_source, cur_key, cur_options, start_sidecars);
                join_sidecars(true);
                return result;
            } catch (...) {
                join_sidecars(false);
                throw;
            }
        }
    }

    template <bool load, typename OnMiss = detail::NoopOnMiss>
    auto compile_impl(const std::string& name, const std::string& source,
                      const std::string& key, const CompilerOptions& options,
                      OnMiss&& on_miss = {}) const {
        std::optional<GilScopedRelease> gil_release(std::in_place);
        size_t first_root = 0;
        for (;;) {
            auto entry = disk_cache.entry(name, key, first_root);
            if (not entry.hit) {
                if constexpr (not std::same_as<std::remove_cvref_t<OnMiss>, detail::NoopOnMiss>) {
                    gil_release.reset();
                    on_miss();
                    gil_release.emplace();
                }
            }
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
