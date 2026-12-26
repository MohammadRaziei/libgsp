// What the C++ tests share, like a conftest.py: includes and helper functions. The tests themselves are plain
// utest.h (tests/utest): UTEST, UTEST_F, EXPECT_* and ASSERT_*. A helper that asserts takes `int* utest_result`.
#pragma once

// utest.h pulls in <windows.h> on Windows: keep it lean and without min/max macros.
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#endif

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "utest/utest.h"

/// The text of an assertion message made of several values: EXPECT_EQ_MSG(a, b, message("n = ", n).c_str()).
template <class... T>
std::string message(const T&... parts) {
    std::ostringstream os;
    (os << ... << parts);
    return os.str();
}

/// Tolerance of EXPECT_NEAR for two doubles that should agree to the last few bits.
inline double ulps(double expected, int n = 4) {
    return n * std::numeric_limits<double>::epsilon() * std::max(std::abs(expected), std::numeric_limits<double>::min());
}
