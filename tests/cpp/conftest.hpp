#pragma once

// The tests run on utest.h (tests/utest), laid out as in libstb. utest.h has no fixtures with C++ members, no typed
// or parameterized tests and no `<< "message"` on assertions, so this header adds them under the names the tests use.
// Differences to know about:
//  - a TYPED_TEST or TEST_P is ONE utest test that loops over its types or parameters;
//  - the name generator of INSTANTIATE_TEST_SUITE_P is ignored;
//  - TEST/TEST_F/... must be at global scope (utest.h declares `extern utest_state` where the test stands).

// utest.h pulls in <windows.h> on Windows: keep it lean and without min/max macros.
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#endif

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <iterator>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "utest/utest.h"

namespace gsptest {

inline int* result = nullptr;   // utest's result slot of the running test
inline std::string context;     // "type #1" / "parameter #3" inside looping tests

struct Message {
    std::ostringstream os;
    template <class T>
    Message& operator<<(const T& v) {
        os << v;
        return *this;
    }
};

inline void report(const char* file, int line, const std::string& text) {
    if (result) *result = UTEST_TEST_FAILURE;
    std::printf("%s:%d: Failure%s%s\n%s\n", file, line, context.empty() ? "" : " in ", context.c_str(), text.c_str());
}

struct Failure {
    const char* file;
    int line;
    std::string text;
    void operator=(const Message& m) const {
        const std::string extra = m.os.str();
        report(file, line, extra.empty() ? text : text + "\n" + extra);
    }
};

template <class T, class = void>
struct streamable : std::false_type {};
template <class T>
struct streamable<T, std::void_t<decltype(std::declval<std::ostream&>() << std::declval<const T&>())>>
    : std::true_type {};

template <class T>
std::string show(const T& v) {
    if constexpr (std::is_arithmetic_v<T>) {
        std::ostringstream os;
        os.precision(17);
        os << +v;
        return os.str();
    } else if constexpr (streamable<T>::value) {
        std::ostringstream os;
        os << v;
        return os.str();
    } else {
        return "<not printable>";
    }
}

struct Result {
    bool ok;
    std::string text;
    explicit operator bool() const { return ok; }
};

template <class A, class B, class Op>
Result compare(const A& a, const B& b, Op op, const char* expr) {
    if (op(a, b)) return {true, {}};
    return {false, std::string(expr) + "\n  left:  " + show(a) + "\n  right: " + show(b)};
}

// GoogleTest's EXPECT_DOUBLE_EQ: equal within 4 units in the last place.
inline bool almost_equal(double a, double b) {
    if (std::isnan(a) || std::isnan(b)) return false;
    const auto biased = [](double d) {
        std::uint64_t u;
        std::memcpy(&u, &d, sizeof u);
        const std::uint64_t sign = std::uint64_t(1) << 63;
        return (u & sign) ? ~u + 1 : sign | u;
    };
    const std::uint64_t x = biased(a), y = biased(b);
    return (x > y ? x - y : y - x) <= 4;
}

// GoogleTest's *_STREQ: C strings by content, two null pointers are equal.
inline bool same_cstr(const char* a, const char* b) {
    return (a && b) ? std::strcmp(a, b) == 0 : a == b;
}

}  // namespace gsptest

namespace testing {

class Test;

}  // namespace testing

namespace gsptest {
struct Access;
}

namespace testing {

class Test {
    friend struct gsptest::Access;

public:
    virtual ~Test() = default;

protected:
    virtual void SetUp() {}
    virtual void TearDown() {}
    virtual void TestBody() = 0;
};

template <class T>
class TestWithParam : public Test {
public:
    using ParamType = T;
    static inline const T* current_param = nullptr;
    const T& GetParam() const { return *current_param; }
};

template <class T>
struct TestParamInfo {
    T param;
    std::size_t index;
};

template <class... T>
struct Types {};

template <class C>
auto ValuesIn(const C& c) {
    using std::begin;
    using std::end;
    return std::vector<std::decay_t<decltype(*begin(c))>>(begin(c), end(c));
}

}  // namespace testing

namespace gsptest {

struct Access {
    static void run(testing::Test& t) {
        t.SetUp();
        t.TestBody();
        t.TearDown();
    }
};

// utest.h does not catch exceptions: an escaping one would end the whole run.
template <class T>
void run(int* utest_result) {
    result = utest_result;
    try {
        T test;
        Access::run(test);
    } catch (const std::exception& e) {
        report(__FILE__, __LINE__, std::string("unexpected exception: ") + e.what());
    } catch (...) {
        report(__FILE__, __LINE__, "unexpected exception");
    }
}

template <template <class> class Case, class... T>
void run_typed(int* utest_result, testing::Types<T...>) {
    int index = 0;
    ((context = "type #" + std::to_string(index++), run<Case<T>>(utest_result)), ...);
    context.clear();
}

template <class Suite>
std::vector<typename Suite::ParamType>& params() {
    static std::vector<typename Suite::ParamType> values;
    return values;
}

template <class Suite, class Case>
void run_params(int* utest_result) {
    std::size_t index = 0;
    for (const auto& p : params<Suite>()) {
        context = "parameter #" + std::to_string(index++);
        Suite::current_param = &p;
        run<Case>(utest_result);
    }
    context.clear();
    if (index == 0) {
        result = utest_result;
        report(__FILE__, __LINE__, "no parameters were instantiated");
    }
}

template <class Suite, class Values>
bool add_params(const Values& values) {
    auto& all = params<Suite>();
    all.insert(all.end(), values.begin(), values.end());
    return true;
}

}  // namespace gsptest

// ── Test definitions ────────────────────────────────────────────────────────
#define GSPTEST_DEFINE(SUITE, NAME, BASE)                         \
    struct SUITE##_##NAME##_Test : BASE {                         \
        void TestBody() override;                                 \
    };                                                            \
    UTEST(SUITE, NAME) {                                          \
        gsptest::run<SUITE##_##NAME##_Test>(utest_result);        \
    }                                                             \
    void SUITE##_##NAME##_Test::TestBody()

#define TEST(SUITE, NAME) GSPTEST_DEFINE(SUITE, NAME, ::testing::Test)
#define TEST_F(FIXTURE, NAME) GSPTEST_DEFINE(FIXTURE, NAME, FIXTURE)

#define TEST_P(SUITE, NAME)                                               \
    struct SUITE##_##NAME##_Test : SUITE {                                \
        void TestBody() override;                                         \
    };                                                                    \
    UTEST(SUITE, NAME) {                                                  \
        gsptest::run_params<SUITE, SUITE##_##NAME##_Test>(utest_result);  \
    }                                                                     \
    void SUITE##_##NAME##_Test::TestBody()

#define INSTANTIATE_TEST_SUITE_P(PREFIX, SUITE, VALUES, ...) \
    static const bool PREFIX##_##SUITE##_added = gsptest::add_params<SUITE>(VALUES)

#define TYPED_TEST_SUITE(SUITE, ...) using gsptest_types_##SUITE = __VA_ARGS__

#define TYPED_TEST(SUITE, NAME)                                                      \
    template <class gsptest_T>                                                       \
    struct SUITE##_##NAME##_Test : SUITE<gsptest_T> {                                \
        using TypeParam = gsptest_T;                                                 \
        using TestFixture = SUITE<gsptest_T>;                                        \
        void TestBody() override;                                                    \
    };                                                                               \
    UTEST(SUITE, NAME) {                                                             \
        gsptest::run_typed<SUITE##_##NAME##_Test>(utest_result, gsptest_types_##SUITE{}); \
    }                                                                                \
    template <class gsptest_T>                                                       \
    void SUITE##_##NAME##_Test<gsptest_T>::TestBody()

// ── Assertions ──────────────────────────────────────────────────────────────
// utest.h has its own EXPECT_*/ASSERT_* that cannot take `<< "message"`: replace the ones the tests use.
#undef EXPECT_TRUE
#undef EXPECT_FALSE
#undef EXPECT_EQ
#undef EXPECT_NE
#undef EXPECT_LT
#undef EXPECT_LE
#undef EXPECT_GT
#undef EXPECT_GE
#undef EXPECT_NEAR
#undef ASSERT_NEAR
#undef EXPECT_STREQ
#undef ASSERT_STREQ
#undef ASSERT_LE
#undef ASSERT_TRUE
#undef ASSERT_FALSE
#undef ASSERT_EQ
#undef ASSERT_NE
#undef ASSERT_LT
#undef ASSERT_GT
#undef ASSERT_GE

// ONFAIL is empty for EXPECT_* and `return` for ASSERT_*.
#define GSPTEST_CHECK(CHECK, ONFAIL)                 \
    switch (0)                                       \
    case 0:                                          \
    default:                                         \
        if (const gsptest::Result gsptest_r = CHECK) \
            ;                                        \
        else                                         \
            ONFAIL gsptest::Failure{__FILE__, __LINE__, gsptest_r.text} = gsptest::Message()

#define GSPTEST_BOOL(X, WANT, TEXT) (gsptest::Result{static_cast<bool>(X) == (WANT), TEXT})
#define GSPTEST_CMP(A, B, OP, TEXT) \
    (gsptest::compare((A), (B), [](const auto& a_, const auto& b_) { return a_ OP b_; }, TEXT))

#define EXPECT_TRUE(X) GSPTEST_CHECK(GSPTEST_BOOL((X), true, "expected true: " #X), )
#define ASSERT_TRUE(X) GSPTEST_CHECK(GSPTEST_BOOL((X), true, "expected true: " #X), return)
#define EXPECT_FALSE(X) GSPTEST_CHECK(GSPTEST_BOOL((X), false, "expected false: " #X), )
#define ASSERT_FALSE(X) GSPTEST_CHECK(GSPTEST_BOOL((X), false, "expected false: " #X), return)

#define EXPECT_EQ(A, B) GSPTEST_CHECK(GSPTEST_CMP(A, B, ==, #A " == " #B), )
#define ASSERT_EQ(A, B) GSPTEST_CHECK(GSPTEST_CMP(A, B, ==, #A " == " #B), return)
#define EXPECT_NE(A, B) GSPTEST_CHECK(GSPTEST_CMP(A, B, !=, #A " != " #B), )
#define ASSERT_NE(A, B) GSPTEST_CHECK(GSPTEST_CMP(A, B, !=, #A " != " #B), return)
#define EXPECT_LT(A, B) GSPTEST_CHECK(GSPTEST_CMP(A, B, <, #A " < " #B), )
#define ASSERT_LT(A, B) GSPTEST_CHECK(GSPTEST_CMP(A, B, <, #A " < " #B), return)
#define EXPECT_LE(A, B) GSPTEST_CHECK(GSPTEST_CMP(A, B, <=, #A " <= " #B), )
#define ASSERT_LE(A, B) GSPTEST_CHECK(GSPTEST_CMP(A, B, <=, #A " <= " #B), return)
#define EXPECT_STREQ(A, B) GSPTEST_CHECK(gsptest::compare((A), (B), gsptest::same_cstr, #A " == " #B), )
#define ASSERT_STREQ(A, B) GSPTEST_CHECK(gsptest::compare((A), (B), gsptest::same_cstr, #A " == " #B), return)
#define EXPECT_GT(A, B) GSPTEST_CHECK(GSPTEST_CMP(A, B, >, #A " > " #B), )
#define ASSERT_GT(A, B) GSPTEST_CHECK(GSPTEST_CMP(A, B, >, #A " > " #B), return)
#define EXPECT_GE(A, B) GSPTEST_CHECK(GSPTEST_CMP(A, B, >=, #A " >= " #B), )
#define ASSERT_GE(A, B) GSPTEST_CHECK(GSPTEST_CMP(A, B, >=, #A " >= " #B), return)

#define EXPECT_NEAR(A, B, TOL)                                                                                   \
    GSPTEST_CHECK(gsptest::compare(static_cast<double>(A), static_cast<double>(B),                               \
                                   [&](double a_, double b_) { return std::fabs(a_ - b_) <= (TOL); },           \
                                   "|" #A " - " #B "| <= " #TOL), )
#define ASSERT_NEAR(A, B, TOL)                                                                                   \
    GSPTEST_CHECK(gsptest::compare(static_cast<double>(A), static_cast<double>(B),                               \
                                   [&](double a_, double b_) { return std::fabs(a_ - b_) <= (TOL); },           \
                                   "|" #A " - " #B "| <= " #TOL), return)

#define EXPECT_DOUBLE_EQ(A, B) \
    GSPTEST_CHECK(gsptest::compare(static_cast<double>(A), static_cast<double>(B), gsptest::almost_equal, #A " == " #B), )
#define ASSERT_DOUBLE_EQ(A, B)                                                                                   \
    GSPTEST_CHECK(gsptest::compare(static_cast<double>(A), static_cast<double>(B), gsptest::almost_equal,        \
                                   #A " == " #B), return)

#define GSPTEST_THROWS(STMT, EX, ONFAIL)                                           \
    GSPTEST_CHECK(([&]() -> gsptest::Result {                                      \
                      try {                                                        \
                          STMT;                                                    \
                      } catch (EX const&) {                                        \
                          return {true, {}};                                       \
                      } catch (...) {                                              \
                          return {false, "threw something other than " #EX ": " #STMT}; \
                      }                                                            \
                      return {false, "did not throw " #EX ": " #STMT};             \
                  }()), ONFAIL)

#define GSPTEST_NO_THROW(STMT, ONFAIL)                      \
    GSPTEST_CHECK(([&]() -> gsptest::Result {               \
                      try {                                 \
                          STMT;                             \
                      } catch (...) {                       \
                          return {false, "threw: " #STMT};  \
                      }                                     \
                      return {true, {}};                    \
                  }()), ONFAIL)

#define EXPECT_THROW(STMT, EX) GSPTEST_THROWS(STMT, EX, )
#define ASSERT_THROW(STMT, EX) GSPTEST_THROWS(STMT, EX, return)
#define EXPECT_NO_THROW(STMT) GSPTEST_NO_THROW(STMT, )
#define ASSERT_NO_THROW(STMT) GSPTEST_NO_THROW(STMT, return)
