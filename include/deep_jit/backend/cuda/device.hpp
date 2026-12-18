#pragma once

#include <cstdint>
#include <format>
#include <optional>
#include <string>
#include <utility>

#include <cuda_runtime.h>

#include <deep_jit/utils/exception.hpp>

namespace deep_jit::cuda {

inline void check_cuda_runtime(const cudaError_t error, const char* expression) {
    if (error != cudaSuccess) {
        DJ_PANIC("{} failed with CUDA error {} ({}): {}",
                 expression,
                 static_cast<int>(error),
                 cudaGetErrorName(error),
                 cudaGetErrorString(error));
    }
}

#ifndef DJ_CUDA_RUNTIME_CHECK
#define DJ_CUDA_RUNTIME_CHECK(expr) ::deep_jit::cuda::check_cuda_runtime((expr), #expr)
#endif

class Device {
public:
    // Optional-field mirror of the hardware properties exposed by Device.
    // Unset fields inherit from the base Device in `with(...)`.
    struct Properties {
        std::optional<int> arch_major{};
        std::optional<int> arch_minor{};
        std::optional<int> num_sms{};
        std::optional<int> num_l2_cache_bytes{};
        std::optional<int> num_smem_bytes{};
        std::optional<int64_t> clock_rate{};  // Exact Hz
    };

private:
    mutable cudaDeviceProp prop{};
    mutable int64_t clock_rate = 0;
    mutable bool initialized = false;

public:
    [[nodiscard]] Device with(const Properties& overrides) const {
        DJ_HOST_ASSERT(not overrides.arch_major or *overrides.arch_major > 0, "invalid arch_major in Device::Properties");
        DJ_HOST_ASSERT(not overrides.arch_minor or (*overrides.arch_minor >= 0 and *overrides.arch_minor < 10),
                       "invalid arch_minor in Device::Properties");
        DJ_HOST_ASSERT(not overrides.num_sms or *overrides.num_sms > 0, "invalid num_sms in Device::Properties");
        DJ_HOST_ASSERT(not overrides.num_l2_cache_bytes or *overrides.num_l2_cache_bytes >= 0,
                       "invalid num_l2_cache_bytes in Device::Properties");
        DJ_HOST_ASSERT(not overrides.num_smem_bytes or *overrides.num_smem_bytes >= 0,
                       "invalid num_smem_bytes in Device::Properties");
        DJ_HOST_ASSERT(not overrides.clock_rate or *overrides.clock_rate > 0, "invalid clock_rate in Device::Properties");

        Device copy;
        copy.prop = get_prop();
        copy.clock_rate = overrides.clock_rate ? *overrides.clock_rate : get_clock_rate();
        copy.initialized = true;
        if (overrides.arch_major) copy.prop.major = *overrides.arch_major;
        if (overrides.arch_minor) copy.prop.minor = *overrides.arch_minor;
        if (overrides.num_sms) copy.prop.multiProcessorCount = *overrides.num_sms;
        if (overrides.num_l2_cache_bytes) copy.prop.l2CacheSize = *overrides.num_l2_cache_bytes;
        if (overrides.num_smem_bytes) copy.prop.sharedMemPerBlockOptin = static_cast<size_t>(*overrides.num_smem_bytes);
        return copy;
    }

    const cudaDeviceProp& get_prop() const {
        if (not initialized) {
            // `cudaFree(nullptr)` is to ensure the current CUDA context exists before later driver API calls
            int device_index = 0;
            DJ_CUDA_RUNTIME_CHECK(cudaGetDevice(&device_index));
            DJ_CUDA_RUNTIME_CHECK(cudaFree(nullptr));
            DJ_CUDA_RUNTIME_CHECK(cudaGetDeviceProperties(&prop, device_index));
            initialized = true;
        }
        return prop;
    }

    int get_num_sms() const { return get_prop().multiProcessorCount; }

    int get_num_l2_cache_bytes() const { return get_prop().l2CacheSize; }

    int get_num_smem_bytes() const { return static_cast<int>(get_prop().sharedMemPerBlockOptin); }

    int64_t get_clock_rate() const {
        if (clock_rate == 0) {
            int device_index = 0;
            int rate = 0;
            DJ_CUDA_RUNTIME_CHECK(cudaGetDevice(&device_index));
            DJ_CUDA_RUNTIME_CHECK(cudaDeviceGetAttribute(&rate, cudaDevAttrClockRate, device_index));
            clock_rate = static_cast<int64_t>(rate) * 1000;
        }
        return clock_rate;
    }

    int get_arch_major() const { return get_prop().major; }

    int get_arch_minor() const { return get_prop().minor; }

    std::pair<int, int> get_arch_pair() const { return {get_arch_major(), get_arch_minor()}; }

    std::string get_arch(const bool use_arch_family = true, const bool number_only = false) const {
        const auto [major, minor] = get_arch_pair();
        const auto arch = std::to_string(major * 10 + minor);

        // E.g., sm_80, sm_90, sm_100
        if (number_only or major < 9)
            return arch;

        // E.g., sm_90a, sm_100f, sm_100a
        if (major > 9)
            return arch + (use_arch_family ? "f" : "a");
        return arch + "a";
    }
};

// Strongly-typed wrapper around a single `Device` getter (e.g. `NumSMs`, `ClockRate`).
// Taking `DeviceProperty` parameters in a variant callback lets `Runtime` deduplicate
// identical property combinations across variants before generating or parsing sources.
template <auto Getter>
struct DeviceProperty {
    using Value = std::invoke_result_t<decltype(Getter), const Device&>;
    Value value{};

    constexpr DeviceProperty() = default;
    constexpr explicit DeviceProperty(const Value value) noexcept : value(value) {}
    constexpr operator Value() const noexcept { return value; }
    constexpr bool operator==(const DeviceProperty&) const noexcept = default;
    [[nodiscard]] static DeviceProperty from(const Device& dev) { return DeviceProperty((dev.*Getter)()); }
};

using ArchMajor = DeviceProperty<&Device::get_arch_major>;
using ArchMinor = DeviceProperty<&Device::get_arch_minor>;
using NumSMs = DeviceProperty<&Device::get_num_sms>;
using L2CacheBytes = DeviceProperty<&Device::get_num_l2_cache_bytes>;
using SmemBytes = DeviceProperty<&Device::get_num_smem_bytes>;
using ClockRate = DeviceProperty<&Device::get_clock_rate>;

}  // namespace deep_jit::cuda

template <auto Getter>
struct std::formatter<deep_jit::cuda::DeviceProperty<Getter>>
    : std::formatter<typename deep_jit::cuda::DeviceProperty<Getter>::Value> {
    auto format(const deep_jit::cuda::DeviceProperty<Getter>& prop, auto& ctx) const {
        return std::formatter<typename deep_jit::cuda::DeviceProperty<Getter>::Value>::format(prop.value, ctx);
    }
};
