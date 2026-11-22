#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <thread>
#include <type_traits>
#include <utility>
#include <unordered_map>
#include <vector>

#include "AffinityHelpers.hpp"
#include "JoiningThread.hpp"

#ifdef WITH_PYTHON_SUPPORT
    #include "ScopedGIL.hpp"
#endif


namespace rapidgzip
{
/**
 * Function evaluations can be given to a ThreadPool instance,
 * which assigns the evaluation to one of its threads to be evaluated in parallel.
 */
class ThreadPool
{
public:
    using ThreadPinning = std::unordered_map</* thread Index */ size_t, /* core ID */ uint32_t>;

private:
    /**
     * A small type-erasure function wrapper for non-copyable function objects with no function arguments.
     *
     * std::function<void()> won't work to wrap std::packaged_task
     * because the former requires a copy-constructible object, which the latter is not.
     * @see http://www.open-std.org/jtc1/sc22/wg21/docs/lwg-defects.html#1287
     *
     * By upcasting from a templated specialized derived class to this base class, the template type is "erased".
     * However, @ref BaseFunctor can't be directly used with very much correctly because the default
     * operations like copy, move and so on won't work correctly with the members in the derived class when it
     * is called from the base class type.
     * For this reason, this FunctionWrapper creates a unique_ptr of @ref BaseFunctor.
     */
    class PackagedTaskWrapper
    {
    private:
        struct BaseFunctor
        {
            virtual void
            operator()() = 0;

            virtual
            ~BaseFunctor() = default;
        };

        template<class T_Functor>
        struct SpecializedFunctor :
            BaseFunctor
        {
            explicit
            SpecializedFunctor( T_Functor&& functor ) :
                m_functor( std::move( functor ) )
            {}

            void
            operator()() override
            {
                m_functor();
            }

        private:
            T_Functor m_functor;
        };

    public:
        template<class T_Functor, std::enable_if_t<std::is_invocable_v<T_Functor>, void>* = nullptr>
        explicit
        PackagedTaskWrapper( T_Functor&& functor ) :
            m_impl( std::make_unique<SpecializedFunctor<T_Functor> >( std::forward<T_Functor>( functor ) ) )
        {}

        void
        operator()()
        {
            ( *m_impl )();
        }

    private:
        std::unique_ptr<BaseFunctor> m_impl;
    };

public:
    explicit
    ThreadPool( size_t        threadCount = availableCores(),
                ThreadPinning threadPinning = {} ) :
        m_threadCount( threadCount ),
        m_threadPinning( std::move( threadPinning ) ),
        m_threadBusyNanoseconds( m_threadCount )
    {
        for ( auto& busyTime : m_threadBusyNanoseconds ) {
            busyTime.store( 0, std::memory_order_relaxed );
        }
        m_threads.reserve( m_threadCount );
    }

    ~ThreadPool()
    {
        stop();
    }

    void
    stop()
    {
        /* Drop queued tasks so a later submit() after restarting the workers cannot run stale work.
         * Their packaged tasks are destroyed outside the lock, which breaks their promises. */
        std::decay_t<decltype( m_tasks )> discardedTasks;
        {
            const std::lock_guard lock( m_mutex );
            m_threadPoolRunning = false;
            discardedTasks.swap( m_tasks );
            m_pingWorkers.notify_all();
        }
        discardedTasks.clear();
        /* Wake waitForAnyCompletion() so it can observe the stopped pool instead of waiting for a task.
         * The empty critical section prevents a lost wakeup between its predicate check and wait. */
        {
            const std::scoped_lock lock( m_completionMutex );
        }
        m_completionCondition.notify_all();

    #ifdef WITH_PYTHON_SUPPORT
        /* The GIL needs to be unlocked for the worker threads to not wait infinitely when calling methods
         * on a given Python file object. In this waiting time, they also wouldn't check m_threadPoolRunning,
         * nor PyErr_CheckSignals and therefore would deadlock. */
        const ScopedGILUnlock unlockedGIL;
    #endif

        m_threads.clear();
    }

    /**
     * Any function taking no arguments and returning any argument may be submitted to be executed.
     * The returned future can be used to access the result when it is really needed.
     * @param priority Tasks are processed ordered by their priority, i.e., tasks with priority 0
     *        are processed only after all tasks with priority 0 have been processed.
     */
    template<class T_Functor, std::enable_if_t<std::is_invocable_v<T_Functor>, void>* = nullptr>
    std::future<decltype( std::declval<T_Functor>()() )>
    submit( T_Functor&& task,
            int         priority = 0 )
    {
        const std::lock_guard lock( m_mutex );

        if ( m_threadCount == 0 ) {
            return std::async( std::launch::deferred, std::forward<T_Functor>( task ) );
        }

        /* A previous stop() may have joined all workers, e.g., before forking. Start them again on demand. */
        m_threadPoolRunning = true;

        /* Use a packaged task, which abstracts handling the return type and makes the task return void. */
        using ReturnType = decltype( std::declval<T_Functor>()() );
        std::packaged_task<ReturnType()> packagedTask{ std::forward<T_Functor>( task ) };
        auto resultFuture = packagedTask.get_future();
        m_tasks[priority].emplace_back( std::move( packagedTask ) );

        /* A non-idle worker is either running a task or has just been spawned and will pick one up.
         * Together with the queued tasks, that gives the number of workers the current backlog needs.
         * The old check only spawned when no worker was idle at the submit instant, so a burst of
         * submits made while one worker was still idle kept that single worker, and no later submit
         * was guaranteed to repair the pool. */
        const auto queuedTasks = std::accumulate( m_tasks.begin(), m_tasks.end(), size_t( 0 ),
                                                  [] ( auto sum, auto& pair ) { return sum + pair.second.size(); } );
        const auto busyThreadCount = m_threads.size() - m_idleThreadCount.load();
        const auto requiredThreadCount = std::min( m_threadCount, busyThreadCount + queuedTasks );
        while ( m_threads.size() < requiredThreadCount ) {
            spawnThread();
        }

        m_pingWorkers.notify_one();

        return resultFuture;
    }

    [[nodiscard]] size_t
    capacity() const
    {
        return m_threadCount;
    }

    /**
     * @return Busy time of each worker thread in seconds, indexed by thread index. A thread that is not
     *         spawned yet has a zero entry.
     */
    [[nodiscard]] std::vector<double>
    busyTimesInSeconds() const
    {
        std::vector<double> result;
        result.reserve( m_threadBusyNanoseconds.size() );
        for ( const auto& nanoseconds : m_threadBusyNanoseconds ) {
            result.emplace_back( static_cast<double>( nanoseconds.load( std::memory_order_relaxed ) ) * 1e-9 );
        }
        return result;
    }

    [[nodiscard]] size_t
    unprocessedTasksCount( const std::optional<int> priority = {} ) const
    {
        const std::lock_guard lock( m_mutex );
        if ( priority ) {
            const auto tasks = m_tasks.find( *priority );
            return tasks == m_tasks.end() ? 0 : tasks->second.size();
        }
        return std::accumulate( m_tasks.begin(), m_tasks.end(), size_t( 0 ),
                                [] ( size_t sum, const auto& tasks ) { return sum + tasks.second.size(); } );
    }

    /** Number of tasks whose packaged task has stored its result or exception. */
    [[nodiscard]] uint64_t
    completedTaskCount() const
    {
        const std::scoped_lock lock( m_completionMutex );
        return m_completedTaskCount;
    }

    /**
     * Waits until at least one task has completed since @p observedCompletedTaskCount, the pool is
     * stopped, or the timeout expires. This is the pool-level equivalent of std::when_any (C++26),
     * reduced to the only fact the prefetch pipeline needs: that some task completed. C++17 has no
     * when_any or future continuation, so a single std::future cannot observe the other in-flight
     * tasks; polling one future every few milliseconds was the old workaround.
     *
     * The counter is incremented after the packaged task has stored its result or exception, so a
     * caller woken by the change can read a ready future. The caller must snapshot the counter before
     * checking the condition it waits for: any completion that changes that condition must also
     * change the counter, otherwise the wait can miss it. Deferred tasks from a zero-thread pool do
     * not notify; a caller that can submit deferred tasks must handle std::future_status::deferred.
     *
     * @param observedCompletedTaskCount Snapshot from completedTaskCount(). Updated to the current count.
     * @return True if the count changed or the pool stopped, false on timeout.
     */
    [[nodiscard]] bool
    waitForAnyCompletion( uint64_t&                       observedCompletedTaskCount,
                          const std::chrono::milliseconds timeout ) const
    {
        std::unique_lock lock( m_completionMutex );
        const auto changed = m_completionCondition.wait_for(
            lock, timeout,
            [&] () {
                return ( m_completedTaskCount != observedCompletedTaskCount )
                       || !m_threadPoolRunning.load();
            } );
        observedCompletedTaskCount = m_completedTaskCount;
        return changed;
    }

private:
    /** Does not lock the completion mutex. Call under a lock or from notifyTaskCompletion(). */
    void
    notifyTaskCompletion()
    {
        {
            const std::scoped_lock lock( m_completionMutex );
            ++m_completedTaskCount;
        }
        m_completionCondition.notify_all();
    }
    /**
     * Does not lock! Therefore it is a private method that should only be called with a lock.
     */
    [[nodiscard]] bool
    hasUnprocessedTasks() const
    {
        return std::any_of( m_tasks.begin(), m_tasks.end(),
                            [] ( const auto& tasks ) { return !tasks.second.empty(); } );
    }

    void
    workerMain( size_t threadIndex )
    {
        if ( const auto pinning = m_threadPinning.find( threadIndex ); pinning != m_threadPinning.end() ) {
            pinThreadToLogicalCore( static_cast<int>( pinning->second ) );
        }

        while ( m_threadPoolRunning )
        {
            std::unique_lock<std::mutex> tasksLock( m_mutex );
            ++m_idleThreadCount;
            m_pingWorkers.wait( tasksLock, [this] () { return hasUnprocessedTasks() || !m_threadPoolRunning; } );
            --m_idleThreadCount;

            if ( !m_threadPoolRunning ) {
                break;
            }

            const auto nonEmptyTasks = std::find_if( m_tasks.begin(), m_tasks.end(),
                                                     [] ( const auto& tasks ) { return !tasks.second.empty(); } );
            if ( nonEmptyTasks != m_tasks.end() ) {
                auto task = std::move( nonEmptyTasks->second.front() );
                nonEmptyTasks->second.pop_front();
                tasksLock.unlock();

                /* The packaged task has stored its result or exception before operator() returns. Wake
                 * waiters only after that point so that a future observed after the wakeup is ready. */
                const auto tTaskStart = std::chrono::steady_clock::now();
                try {
                    task();
                } catch ( ... ) {
                    const auto tTaskEnd = std::chrono::steady_clock::now();
                    m_threadBusyNanoseconds[threadIndex].fetch_add(
                        static_cast<uint64_t>( std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                   tTaskEnd - tTaskStart ).count() ),
                        std::memory_order_relaxed );
                    notifyTaskCompletion();
                    throw;
                }
                const auto tTaskEnd = std::chrono::steady_clock::now();
                m_threadBusyNanoseconds[threadIndex].fetch_add(
                    static_cast<uint64_t>( std::chrono::duration_cast<std::chrono::nanoseconds>(
                                               tTaskEnd - tTaskStart ).count() ),
                    std::memory_order_relaxed );
                notifyTaskCompletion();
            }
        }
    }

    void
    spawnThread()
    {
        m_threads.emplace_back( [this, i = m_threads.size()] () { workerMain( i ); } );
    }

private:
    std::atomic<bool> m_threadPoolRunning = true;

    mutable std::mutex m_completionMutex;
    mutable std::condition_variable m_completionCondition;
    uint64_t m_completedTaskCount{ 0 };

    const size_t m_threadCount;
    const ThreadPinning m_threadPinning;
    std::vector<std::atomic<uint64_t> > m_threadBusyNanoseconds;
    std::atomic<size_t> m_idleThreadCount{ 0 };

    std::map</* priority */ int, std::deque<PackagedTaskWrapper> > m_tasks;
    /** necessary for m_tasks AND m_pingWorkers or else the notify_all might go unnoticed! */

    mutable std::mutex m_mutex;
    std::condition_variable m_pingWorkers;

    /**
     * Should come last so that it's lifetime is the shortest, i.e., there is no danger for the other
     * members to not yet be constructed or be already destructed while a task is still running.
     */
    std::vector<JoiningThread> m_threads;
};
}  // namespace rapidgzip
