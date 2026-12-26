// libgsp/utils/Parallel.h and Threads.h on their own: threads_for, run_parallel, parallel_for and the thread
// ceiling, used the way a program of its own would.  (Ported from libstb's tests/cpp/test_parallel.cpp.)
#include "conftest.hpp"

#include <atomic>
#include <cstddef>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "libgsp/utils/Parallel.h"
#include "libgsp/utils/Threads.h"

UTEST(GspParallel, SmallWorkStaysOnOneThreadAndBigWorkMay) {
    gsp::thread_scope scope(8);
    ASSERT_EQ(gsp::utils::threads_for(0.0), std::size_t(1));
    ASSERT_EQ(gsp::utils::threads_for(-5.0), std::size_t(1));
    ASSERT_EQ(gsp::utils::threads_for(1000.0), std::size_t(1));  // a microsecond is not worth a thread
    const std::size_t big = gsp::utils::threads_for(1e9);        // a second of work: all the threads allowed
    ASSERT_TRUE(big >= 1 && big <= 8);
    gsp::thread_scope one(1);
    ASSERT_EQ(gsp::utils::threads_for(1e9), std::size_t(1));
}

UTEST(GspParallel, ParallelForVisitsEveryIndexOnceInContiguousPieces) {
    for (int threads : {1, 3, 8}) {
        gsp::thread_scope scope(threads);
        const std::size_t n = 1000;
        std::vector<int> hits(n, 0);
        std::atomic<int> pieces{0};
        std::atomic<bool> bad_piece{false};
        // 1e7 ns per item: ten milliseconds each, so the work is big enough to be shared
        gsp::utils::parallel_for(n, 1e7, [&](std::size_t begin, std::size_t end) {
            if (!(begin < end && end <= n)) bad_piece = true;  // a piece is never empty
            for (std::size_t i = begin; i < end; ++i) ++hits[i];
            ++pieces;
        });
        ASSERT_FALSE(bad_piece.load());
        for (int h : hits) ASSERT_EQ(h, 1);
        ASSERT_TRUE(pieces.load() >= 1 && pieces.load() <= threads);
    }
    int calls = 0;
    gsp::utils::parallel_for(0, 1e9, [&](std::size_t, std::size_t) { ++calls; });
    ASSERT_EQ(calls, 0);  // nothing to do: the function is not called
}

UTEST(GspParallel, SumDoesNotDependOnTheNumberOfThreads) {
    std::vector<long> v(100000);
    std::iota(v.begin(), v.end(), 1L);
    long expected = 0;
    for (long x : v) expected += x;
    for (int threads : {1, 2, 5}) {
        gsp::thread_scope scope(threads);
        std::vector<long> partial(16, 0);
        std::atomic<std::size_t> next{0};
        gsp::utils::parallel_for(v.size(), 1e5, [&](std::size_t begin, std::size_t end) {
            long s = 0;
            for (std::size_t i = begin; i < end; ++i) s += v[i];
            partial[next.fetch_add(1)] = s;
        });
        long total = 0;
        for (long p : partial) total += p;
        ASSERT_EQ(total, expected);
    }
}

UTEST(GspParallel, RunParallelRunsEachPieceOnceAndTheFirstExceptionWins) {
    gsp::thread_scope scope(4);
    std::vector<std::atomic<int>> runs(6);
    for (auto& r : runs) r = 0;
    gsp::utils::run_parallel(6, [&](std::size_t i) { runs[i].fetch_add(1); });
    for (auto& r : runs) ASSERT_EQ(r.load(), 1);

    std::atomic<int> none{0};
    gsp::utils::run_parallel(0, [&](std::size_t) { ++none; });
    ASSERT_EQ(none.load(), 0);  // k == 0 runs nothing
    std::thread::id where;
    gsp::utils::run_parallel(1, [&](std::size_t) { where = std::this_thread::get_id(); });
    ASSERT_TRUE(where == std::this_thread::get_id());  // one piece: this thread, none is started

    std::atomic<int> finished{0};
    bool caught = false;
    try {
        gsp::utils::run_parallel(4, [&](std::size_t i) {
            if (i == 2) throw std::runtime_error("piece 2");
            if (i == 3) throw std::logic_error("piece 3");
            ++finished;
        });
    } catch (const std::runtime_error& e) {  // the first in piece order, after all the pieces ended
        caught = std::string(e.what()) == "piece 2";
    }
    ASSERT_TRUE(caught);
    ASSERT_EQ(finished.load(), 2);
}

UTEST(GspParallel, GrainCanBeLoweredForTestsAndRunsAreCounted) {
    gsp::thread_scope scope(4);
    const auto before = gsp::detail::parallel_runs();
    gsp::detail::set_parallel_grain_ns(10.0);  // now 1 microsecond of work is worth a thread
    ASSERT_GE(gsp::utils::threads_for(1000.0), std::size_t(2));
    std::atomic<int> sum{0};
    gsp::utils::run_parallel(3, [&](std::size_t i) { sum += int(i) + 1; });
    gsp::detail::set_parallel_grain_ns(0.0);  // back to the default
    ASSERT_EQ(sum.load(), 6);
    ASSERT_EQ(gsp::detail::parallel_runs(), before + 1);
    ASSERT_EQ(gsp::utils::threads_for(1000.0), std::size_t(1));
}
