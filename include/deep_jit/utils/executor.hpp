#pragma once

#include <charconv>
#include <chrono>
#include <concepts>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <unistd.h>
#include <utility>

#if defined(__has_include)
#if __has_include(<sanitizer/lsan_interface.h>)
#if defined(__SANITIZE_ADDRESS__)
#include <sanitizer/lsan_interface.h>
#define DEEP_JIT_EXECUTOR_HAS_LSAN 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(leak_sanitizer)
#include <sanitizer/lsan_interface.h>
#define DEEP_JIT_EXECUTOR_HAS_LSAN 1
#endif
#endif
#endif
#endif

namespace deep_jit {

namespace detail {
inline thread_local bool in_iothread = false;
}

class IOTimeoutError : public std::runtime_error {
public:
    IOTimeoutError() : std::runtime_error("I/O task timed out") {}
};

class ThreadExecutor {
    struct Context {
        std::mutex lock;
        std::condition_variable cv;
        std::packaged_task<void()> task;
        bool done = false;
        bool stopped = false;
    };

    // Serialize submissions through completion/retirement. Queueing does not
    // consume a task's timeout, and an old timeout cannot retire a newer task.
    std::mutex run_lock;
    std::shared_ptr<Context> context;
    pid_t worker_pid = 0;

    static void thread_main(std::shared_ptr<Context> ctx) {
        detail::in_iothread = true;
        while (true) {
            std::unique_lock<std::mutex> lock(ctx->lock);
            ctx->cv.wait(lock, [&] { return ctx->stopped or ctx->task.valid(); });
            auto task = std::move(ctx->task);
            const bool stopped = ctx->stopped;
            lock.unlock();

            // Even a task abandoned before execution is destroyed on the worker.
            if (stopped)
                return;
            task();
            task = {};

            // Capture destruction is part of the timed operation, outside locks.
            lock.lock();
            ctx->done = true;
            lock.unlock();
            ctx->cv.notify_one();
        }
    }

    // Called with run_lock held, or during destruction. Never join stuck I/O.
    // After fork(), the parent's worker thread no longer exists in the child:
    // drop our reference without locking or detaching (the dead worker frame
    // still holds a reference so ~Context() does not destroy a locked mutex
    // or waited condition variable).
    void stop() {
        auto ctx = std::move(context);
        const pid_t pid = std::exchange(worker_pid, 0);
        if (not ctx)
            return;
        if (pid != ::getpid()) {
#ifdef DEEP_JIT_EXECUTOR_HAS_LSAN
            __lsan_ignore_object(ctx.get());
#endif
            return;
        }
        {
            const std::lock_guard lock(ctx->lock);
            ctx->stopped = true;
        }
        ctx->cv.notify_one();
    }

public:
    ThreadExecutor() = default;
    ThreadExecutor(const ThreadExecutor&) = delete;
    ThreadExecutor& operator=(const ThreadExecutor&) = delete;

    ~ThreadExecutor() {
        stop();
    }

    // Captures must own everything used after a timeout; borrowed objects must
    // outlive the worker. Concurrent run() calls are supported, but recursive
    // calls on the same executor and concurrent destruction are not.
    // Zero disables the timeout. Timing starts at submission to the idle worker.
    template<typename F>
        requires std::invocable<std::decay_t<F>&>
    auto run(F&& f, std::chrono::milliseconds timeout = std::chrono::seconds(10))
        -> std::invoke_result_t<std::decay_t<F>&> {
        using Result = std::invoke_result_t<std::decay_t<F>&>;
        if (timeout.count() < 0)
            throw std::invalid_argument("I/O timeout must be nonnegative");
        const std::lock_guard submission_lock(run_lock);

        std::promise<Result> promise;
        auto result = promise.get_future();
        std::packaged_task<void()> task(
            [f = std::forward<F>(f), promise = std::move(promise)]() mutable {
                try {
                    if constexpr (std::is_void_v<Result>) {
                        std::invoke(f);
                        promise.set_value();
                    } else {
                        promise.set_value(std::invoke(f));
                    }
                } catch (...) {
                    promise.set_exception(std::current_exception());
                }
            });

        const pid_t pid = ::getpid();
        if (context and worker_pid != pid)
            stop();
        if (not context) {
            auto ctx = std::make_shared<Context>();
            std::thread(thread_main, ctx).detach();
            context = std::move(ctx);
            worker_pid = pid;
        }
        std::unique_lock lock(context->lock);
        context->done = false;
        context->task = std::move(task);
        context->cv.notify_one();
        bool done = true;
        if (timeout.count() == 0)
            context->cv.wait(lock, [&] { return context->done; });
        else
            done = context->cv.wait_for(lock, timeout, [&] { return context->done; });
        lock.unlock();

        if (not done) {
            stop();
            throw IOTimeoutError();
        }
        try {
            return result.get();
        } catch (...) {
            stop();
            throw;
        }
    }
};

namespace detail {

// Initialize before global JIT handles so their workers can use IO during shutdown.
inline ThreadExecutor io_executor;

inline std::chrono::milliseconds io_timeout() {
    static const auto timeout = [] {
        int ms = 10'000;
        if (const char* raw = std::getenv("DJ_FS_TIMEOUT_MS")) {
            const auto end = raw + std::strlen(raw);
            const auto [ptr, error] = std::from_chars(raw, end, ms);
            if (error != std::errc{} or ptr != end or ms < 0)
                throw std::invalid_argument("invalid DJ_FS_TIMEOUT_MS");
        }
        return std::chrono::milliseconds(ms);
    }();
    return timeout;
}

inline bool disable_cache_fallback() {
    static const bool disabled = [] {
        int value = 0;
        if (const char* raw = std::getenv("DJ_DISABLE_CACHE_FALLBACK")) {
            const auto end = raw + std::strlen(raw);
            const auto [ptr, error] = std::from_chars(raw, end, value);
            if (error != std::errc{} or ptr != end)
                throw std::invalid_argument("invalid DJ_DISABLE_CACHE_FALLBACK");
        }
        return value != 0;
    }();
    return disabled;
}

} // namespace detail

// Own captures: a timed-out operation may outlive its caller. Nested calls
// execute directly on the worker under the outer operation's timeout.
template<typename F>
auto run_in_iothread(F&& f) -> std::invoke_result_t<std::decay_t<F>&> {
    if (detail::in_iothread or detail::disable_cache_fallback())
        return std::invoke(f);
    return detail::io_executor.run(std::forward<F>(f), detail::io_timeout());
}

} // namespace deep_jit

#ifdef DEEP_JIT_EXECUTOR_HAS_LSAN
#undef DEEP_JIT_EXECUTOR_HAS_LSAN
#endif
