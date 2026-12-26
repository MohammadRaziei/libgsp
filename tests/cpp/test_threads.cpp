// libgsp/utils/Threads.h: the process-wide ceiling, thread_scope, and the LIBGSP_THREADS parser.
#include "conftest.hpp"

#include <stdexcept>
#include <thread>

#include "libgsp/utils/Threads.h"

namespace {
struct RestoreAuto {  // leave the process setting as found (automatic) whatever a test does
    ~RestoreAuto() { gsp::set_threads(0); }
};
}  // namespace

UTEST(GspThreads, CountIsAtLeastOneAndAutoUsesTheAvailableCpus) {
    RestoreAuto restore;
    ASSERT_GE(gsp::detail::available_cpus(), 1);
    ASSERT_TRUE(gsp::set_threads(0));
    ASSERT_EQ(gsp::thread_count(), gsp::detail::available_cpus());
}

UTEST(GspThreads, SetThreadsIsAHardCeilingAndRejectsNegatives) {
    RestoreAuto restore;
    ASSERT_TRUE(gsp::set_threads(3));
    ASSERT_EQ(gsp::thread_count(), 3);
    ASSERT_TRUE(gsp::set_threads(1));
    ASSERT_EQ(gsp::thread_count(), 1);
    ASSERT_FALSE(gsp::set_threads(-1));
    ASSERT_EQ(gsp::thread_count(), 1);  // unchanged
}

UTEST(GspThreads, ScopesNestAndOnlyAffectTheCallingThread) {
    RestoreAuto restore;
    gsp::set_threads(5);
    {
        gsp::thread_scope outer(2);
        ASSERT_EQ(gsp::thread_count(), 2);
        {
            gsp::thread_scope inner(7);
            ASSERT_EQ(gsp::thread_count(), 7);
        }
        ASSERT_EQ(gsp::thread_count(), 2);  // the outer scope is back
        int other = 0;
        std::thread([&] { other = gsp::thread_count(); }).join();
        ASSERT_EQ(other, 5);  // another thread follows the process setting
    }
    ASSERT_EQ(gsp::thread_count(), 5);
    ASSERT_EXCEPTION(gsp::thread_scope bad(-1), std::invalid_argument);
    ASSERT_EQ(gsp::thread_count(), 5);  // a failed scope changed nothing
}

UTEST(GspThreads, EnvironmentSettingParser) {
    int n = -1;
    ASSERT_TRUE(gsp::detail::parse_threads_setting("auto", n));
    ASSERT_EQ(n, 0);
    ASSERT_TRUE(gsp::detail::parse_threads_setting("off", n));
    ASSERT_EQ(n, 1);
    ASSERT_TRUE(gsp::detail::parse_threads_setting("12", n));
    ASSERT_EQ(n, 12);
    for (const char* bad : {"", "-1", "4x", "many", "1234567"}) ASSERT_FALSE_MSG(gsp::detail::parse_threads_setting(bad, n), message(bad).c_str());
}
