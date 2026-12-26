#pragma once

#include <exception>
#include <future>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>

#include <deep_jit/utils/gil.hpp>

namespace deep_jit {

// In-memory cache keyed by value type. Concurrent reads share a reader lock,
// and concurrent misses on the same key coalesce onto a single factory call.
template <typename Key, typename Value>
class MemCache {
    mutable std::shared_mutex mutex;
    std::unordered_map<Key, std::shared_future<std::shared_ptr<Value>>> in_flight;

public:
    std::unordered_map<Key, std::shared_ptr<Value>> cache;

    template <typename Factory>
    std::shared_ptr<Value> get_or_create(const Key& key, Factory&& factory) {
        {
            const std::shared_lock lock(mutex);
            if (const auto iterator = cache.find(key); iterator != cache.end())
                return iterator->second;
        }

        std::shared_future<std::shared_ptr<Value>> waiter;
        std::promise<std::shared_ptr<Value>> promise;
        {
            const std::unique_lock lock(mutex);
            if (const auto iterator = cache.find(key); iterator != cache.end())
                return iterator->second;
            if (const auto iterator = in_flight.find(key); iterator != in_flight.end()) {
                waiter = iterator->second;
            } else {
                in_flight.emplace(key, promise.get_future().share());
            }
        }
        if (waiter.valid()) {
            [[maybe_unused]] GilScopedRelease gil_release;
            return waiter.get();
        }

        try {
            auto value = factory();
            {
                const std::unique_lock lock(mutex);
                cache.emplace(key, value);
                in_flight.erase(key);
            }
            promise.set_value(value);
            return value;
        } catch (...) {
            const auto exception = std::current_exception();
            {
                const std::unique_lock lock(mutex);
                in_flight.erase(key);
            }
            promise.set_exception(exception);
            std::rethrow_exception(exception);
        }
    }
};

}  // namespace deep_jit
