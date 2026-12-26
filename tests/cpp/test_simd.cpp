// libgsp/utils/Simd.h: backend listing, selection and per-thread scopes.  (Ported from libstb's SIMD tests.)
#include "conftest.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "libgsp/utils/Simd.h"

namespace {
struct RestoreAuto {
    ~RestoreAuto() { gsp::set_simd("auto"); }
};
}  // namespace

UTEST(GspSimd, BackendsAreListedBestFirstAndEndWithScalar) {
    const std::vector<std::string> b = gsp::simd_backends();
    ASSERT_FALSE(b.empty());
    ASSERT_EQ(b.back(), "scalar");
    RestoreAuto restore;
    ASSERT_TRUE(gsp::set_simd("auto"));
    ASSERT_EQ(std::string(gsp::simd_name()), b.front());  // the default is the best one
}

UTEST(GspSimd, SetSimdSwitchesToAnyListedNameAndRejectsOthers) {
    RestoreAuto restore;
    for (const std::string& name : gsp::simd_backends()) {
        ASSERT_TRUE_MSG(gsp::set_simd(name), message(name).c_str());
        ASSERT_EQ(std::string(gsp::simd_name()), name);
    }
    const std::string before = gsp::simd_name();
    ASSERT_FALSE(gsp::set_simd("avx9000"));
    ASSERT_EQ(std::string(gsp::simd_name()), before);  // unchanged
}

UTEST(GspSimd, ScopeIsPerThreadNestsAndRestores) {
    RestoreAuto restore;
    gsp::set_simd("auto");
    const std::string best = gsp::simd_name();
    {
        gsp::simd_scope outer("scalar");
        ASSERT_EQ(std::string(gsp::simd_name()), "scalar");
        ASSERT_EQ(gsp::detail::current_simd_backend(), gsp::detail::simd_backend::scalar);
        {
            gsp::simd_scope inner("auto");
            ASSERT_EQ(std::string(gsp::simd_name()), best);
        }
        ASSERT_EQ(std::string(gsp::simd_name()), "scalar");
        std::string other;
        std::thread([&] { other = gsp::simd_name(); }).join();
        ASSERT_EQ(other, best);  // another thread is not affected
    }
    ASSERT_EQ(std::string(gsp::simd_name()), best);
    ASSERT_EXCEPTION(gsp::simd_scope bad("nonsense"), std::invalid_argument);
    ASSERT_EQ(std::string(gsp::simd_name()), best);
}
