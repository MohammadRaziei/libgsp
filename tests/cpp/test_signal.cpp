// tests/test_signal.cpp
#include "conftest.hpp"
#include <sstream>
#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <limits>
#include <optional>
#include "libgsp/Signal.h"

using gsp::Signal;
using gsp::SignalMask;

// ---- Typed fixture holding shared state for all tests ----
template <class S>
struct SignalFixture_State {
  using Vec = Eigen::Matrix<S, Eigen::Dynamic, 1>;
  using Mat = Eigen::Matrix<S, Eigen::Dynamic, Eigen::Dynamic>;
  using SpMat = Eigen::SparseMatrix<S>;

  // Shared objects
  Mat  M_rect;     // 3x4, rows 0/1 don't touch col2, row2 touches col2
  SpMat Ms_rect;   // sparse view of M_rect
  Signal<S> sig;   // values [10,20,30,40], mask [1,1,0,1]

  static uint32_t countTrue(const SignalMask& m) {
    uint32_t c = 0;
    for (uint32_t i = 0; i < m.size(); ++i) if (m.at(i)) ++c;
    return c;
  }

    SignalFixture_State() {
    // Build M_rect (3x4)
    M_rect.resize(3,4);
    M_rect <<
      S(1), S(2), S(0), S(0),
      S(0), S(1), S(0), S(1),
      S(5), S(0), S(7), S(0);
    Ms_rect = M_rect.sparseView();

    // Build signal with mask [1,1,0,1]
    Vec x(4);
    x << S(10), S(20), S(30), S(40);
    SignalMask mask(4, { {0,true}, {1,true}, {2,false}, {3,true} });
    sig = Signal<S>(x, mask); // applyMask() را هرجا نیاز شد می‌زنیم
  }
};

// ---- Tests ----

template <class TypeParam>
static void SignalFixture_ConstructFromVectorAndMask(int* utest_result) {
  using S = TypeParam;
  Signal<S> s2({S(1), S(2), S(3), S(4)}, { {0,true}, {1,false}, {2,true}, {3,true} });
  ASSERT_EQ(s2.size(), 4);
  EXPECT_TRUE(s2.mask(0));
  EXPECT_FALSE(s2.mask(1));
  EXPECT_TRUE(s2.mask(2));
  EXPECT_TRUE(s2.mask(3));
  EXPECT_TRUE(s2.get(0).has_value());
  EXPECT_FALSE(s2.get(1).has_value());
}
UTEST(SignalFixture, ConstructFromVectorAndMask_float) { SignalFixture_ConstructFromVectorAndMask<float>(utest_result); }
UTEST(SignalFixture, ConstructFromVectorAndMask_double) { SignalFixture_ConstructFromVectorAndMask<double>(utest_result); }

template <class TypeParam>
static void SignalFixture_DenseMul_PropagatesMask_AndZerosMaskedOutputs(int* utest_result) {
  SignalFixture_State<TypeParam> f;
  using S = TypeParam;
  auto out = f.sig.mul(f.M_rect); // 3x4 * 4x1 -> 3x1, mask cols->rows

  ASSERT_EQ(out.size(), 3);
  EXPECT_TRUE(out.mask(0));
  EXPECT_TRUE(out.mask(1));
  EXPECT_FALSE(out.mask(2)); // row2 touches col2(false)

  EXPECT_NEAR(static_cast<double>(out.signal(0)), 50.0, ulps(50.0)); // 1*10 + 2*20
  EXPECT_NEAR(static_cast<double>(out.signal(1)), 60.0, ulps(60.0)); // 1*20 + 1*40
  EXPECT_NEAR(static_cast<double>(out.signal(2)), 0.0, ulps(0.0));  // masked by applyMask()
}
UTEST(SignalFixture, DenseMul_PropagatesMask_AndZerosMaskedOutputs_float) { SignalFixture_DenseMul_PropagatesMask_AndZerosMaskedOutputs<float>(utest_result); }
UTEST(SignalFixture, DenseMul_PropagatesMask_AndZerosMaskedOutputs_double) { SignalFixture_DenseMul_PropagatesMask_AndZerosMaskedOutputs<double>(utest_result); }

template <class TypeParam>
static void SignalFixture_SparseMul_PropagatesMask_AndZerosMaskedOutputs(int* utest_result) {
  SignalFixture_State<TypeParam> f;
  using S = TypeParam;
  auto out = f.sig.mul(f.Ms_rect);

  ASSERT_EQ(out.size(), 3);
  EXPECT_TRUE(out.mask(0));
  EXPECT_TRUE(out.mask(1));
  EXPECT_FALSE(out.mask(2));

  EXPECT_NEAR(static_cast<double>(out.signal(0)), 50.0, ulps(50.0));
  EXPECT_NEAR(static_cast<double>(out.signal(1)), 60.0, ulps(60.0));
  EXPECT_NEAR(static_cast<double>(out.signal(2)), 0.0, ulps(0.0));
}
UTEST(SignalFixture, SparseMul_PropagatesMask_AndZerosMaskedOutputs_float) { SignalFixture_SparseMul_PropagatesMask_AndZerosMaskedOutputs<float>(utest_result); }
UTEST(SignalFixture, SparseMul_PropagatesMask_AndZerosMaskedOutputs_double) { SignalFixture_SparseMul_PropagatesMask_AndZerosMaskedOutputs<double>(utest_result); }

template <class TypeParam>
static void SignalFixture_DenseImul_InPlaceMatchesMul(int* utest_result) {
  SignalFixture_State<TypeParam> f;
  using S = TypeParam;
  auto s_copy = f.sig;
  auto out    = f.sig.mul(f.M_rect);
  s_copy.imul(f.M_rect);

  ASSERT_EQ(s_copy.size(), out.size());
  for (int i = 0; i < out.size(); ++i) {
    EXPECT_EQ(s_copy.mask(i), out.mask(i));
    EXPECT_NEAR(static_cast<double>(s_copy.signal(i)), static_cast<double>(out.signal(i)), ulps(static_cast<double>(out.signal(i))));
  }
}
UTEST(SignalFixture, DenseImul_InPlaceMatchesMul_float) { SignalFixture_DenseImul_InPlaceMatchesMul<float>(utest_result); }
UTEST(SignalFixture, DenseImul_InPlaceMatchesMul_double) { SignalFixture_DenseImul_InPlaceMatchesMul<double>(utest_result); }

template <class TypeParam>
static void SignalFixture_Apply_OnlyOnValidIndices(int* utest_result) {
  SignalFixture_State<TypeParam> f;
  using S = TypeParam;
  auto out = f.sig.apply([](const S& v){ return v*v; });

  ASSERT_EQ(out.size(), 4);
  EXPECT_TRUE(out.mask(0));
  EXPECT_TRUE(out.mask(1));
  EXPECT_FALSE(out.mask(2));
  EXPECT_TRUE(out.mask(3));

  EXPECT_NEAR(static_cast<double>(out.signal(0)), 100.0, ulps(100.0));
  EXPECT_NEAR(static_cast<double>(out.signal(1)), 400.0, ulps(400.0));
  EXPECT_NEAR(static_cast<double>(out.signal(2)), 0.0, ulps(0.0));
  EXPECT_NEAR(static_cast<double>(out.signal(3)), 1600.0, ulps(1600.0));
}
UTEST(SignalFixture, Apply_OnlyOnValidIndices_float) { SignalFixture_Apply_OnlyOnValidIndices<float>(utest_result); }
UTEST(SignalFixture, Apply_OnlyOnValidIndices_double) { SignalFixture_Apply_OnlyOnValidIndices<double>(utest_result); }

template <class TypeParam>
static void SignalFixture_ApplyInplace_OnlyOnValidIndices(int* utest_result) {
  SignalFixture_State<TypeParam> f;
  using S = TypeParam;
  auto s = f.sig.applyMask();
  s.applyInplace([](const S& v){ return v + S(1); });

  EXPECT_NEAR(static_cast<double>(s.signal(0)), 11.0, ulps(11.0));
  EXPECT_NEAR(static_cast<double>(s.signal(1)), 21.0, ulps(21.0));
  EXPECT_NEAR(static_cast<double>(s.signal(2)), 0.0, ulps(0.0)); // masked stays zero
  EXPECT_NEAR(static_cast<double>(s.signal(3)), 41.0, ulps(41.0));
}
UTEST(SignalFixture, ApplyInplace_OnlyOnValidIndices_float) { SignalFixture_ApplyInplace_OnlyOnValidIndices<float>(utest_result); }
UTEST(SignalFixture, ApplyInplace_OnlyOnValidIndices_double) { SignalFixture_ApplyInplace_OnlyOnValidIndices<double>(utest_result); }

template <class TypeParam>
static void SignalFixture_ElementwiseOps_CombineMasksAndZeroMasked(int* utest_result) {
  SignalFixture_State<TypeParam> f;
  using S = TypeParam;

  // sigA: [1,2,3,4], mask [1,0,1,1]
  Eigen::Matrix<S, Eigen::Dynamic, 1> a(4);
  a << S(1), S(2), S(3), S(4);
  SignalMask maskA(4, { {0,true}, {1,false}});
  Signal<S> sigA(a, maskA);
  sigA.applyMask();

  // sigB: fixture’s signal (mask [1,1,0,1])
  auto sigB = f.sig;
  sigB.applyMask();

  auto ssum  = sigA + sigB;
  auto sprod = sigA * sigB;

  // Mask union: idx 1 and 2 false
  for (const auto* s : {&ssum, &sprod}) {
    EXPECT_TRUE(s->mask(0));
    EXPECT_FALSE(s->mask(1));
    EXPECT_FALSE(s->mask(2));
    EXPECT_TRUE(s->mask(3));
  }

  EXPECT_NEAR(static_cast<double>(ssum.signal(0)), 11.0, ulps(11.0));
  EXPECT_NEAR(static_cast<double>(ssum.signal(1)), 0.0, ulps(0.0));
  EXPECT_NEAR(static_cast<double>(ssum.signal(2)), 0.0, ulps(0.0));
  EXPECT_NEAR(static_cast<double>(ssum.signal(3)), 44.0, ulps(44.0));

  EXPECT_NEAR(static_cast<double>(sprod.signal(0)), 10.0, ulps(10.0));
  EXPECT_NEAR(static_cast<double>(sprod.signal(1)), 0.0, ulps(0.0));
  EXPECT_NEAR(static_cast<double>(sprod.signal(2)), 0.0, ulps(0.0));
  EXPECT_NEAR(static_cast<double>(sprod.signal(3)), 160.0, ulps(160.0));
}
UTEST(SignalFixture, ElementwiseOps_CombineMasksAndZeroMasked_float) { SignalFixture_ElementwiseOps_CombineMasksAndZeroMasked<float>(utest_result); }
UTEST(SignalFixture, ElementwiseOps_CombineMasksAndZeroMasked_double) { SignalFixture_ElementwiseOps_CombineMasksAndZeroMasked<double>(utest_result); }

template <class TypeParam>
static void SignalFixture_SetOptional_TogglesMaskSemantics(int* utest_result) {
  using S = TypeParam;
  Signal<S> s(4); // all zeros, mask true by default

  s.setMask(2, false);
  s.applyMask();
  EXPECT_FALSE(s.mask(2));
  EXPECT_NEAR(static_cast<double>(s.signal(2)), 0.0, ulps(0.0));

  s.set(2, S(5));
  EXPECT_TRUE_MSG(s.mask(2), "Setting a value should mark index as valid");
  EXPECT_NEAR(static_cast<double>(s.signal(2)), 5.0, ulps(5.0));

  s.set(2, std::optional<S>());
  EXPECT_FALSE(s.mask(2));
  EXPECT_NEAR(static_cast<double>(s.signal(2)), 0.0, ulps(0.0));
}
UTEST(SignalFixture, SetOptional_TogglesMaskSemantics_float) { SignalFixture_SetOptional_TogglesMaskSemantics<float>(utest_result); }
UTEST(SignalFixture, SetOptional_TogglesMaskSemantics_double) { SignalFixture_SetOptional_TogglesMaskSemantics<double>(utest_result); }

template <class TypeParam>
static void SignalFixture_Compressed_ContainsOnlyValidInOrder(int* utest_result) {
  SignalFixture_State<TypeParam> f;
  using S = TypeParam;

  Eigen::Matrix<S, Eigen::Dynamic, 1> a(4);
  a << S(1), S(2), S(3), S(4);
  SignalMask mask(4, { {0,true}, {1,false}, {2,true}, {3,true} });
  Signal<S> s(a, mask);
  s.applyMask();

  auto comp = s.compressed();
  const uint32_t expected = f.countTrue(mask);

  ASSERT_EQ(static_cast<uint32_t>(comp.size()), expected);
  ASSERT_EQ(comp.size(), 3);
  EXPECT_NEAR(static_cast<double>(comp.signal(0)), 1.0, ulps(1.0));
  EXPECT_NEAR(static_cast<double>(comp.signal(1)), 3.0, ulps(3.0));
  EXPECT_NEAR(static_cast<double>(comp.signal(2)), 4.0, ulps(4.0));
  EXPECT_TRUE(comp.mask(0));
  EXPECT_TRUE(comp.mask(1));
  EXPECT_TRUE(comp.mask(2));
}
UTEST(SignalFixture, Compressed_ContainsOnlyValidInOrder_float) { SignalFixture_Compressed_ContainsOnlyValidInOrder<float>(utest_result); }
UTEST(SignalFixture, Compressed_ContainsOnlyValidInOrder_double) { SignalFixture_Compressed_ContainsOnlyValidInOrder<double>(utest_result); }

// A wrong index or size is an exception, not an out-of-bounds access (Eigen does not check once NDEBUG is defined).
template <class TypeParam>
static void SignalFixture_WrongIndexIsAnError(int* utest_result) {
    using T = TypeParam;
    gsp::Signal<T> s({T(1), T(2), T(3)});
    EXPECT_EXCEPTION(s.get(3), std::out_of_range);
    EXPECT_EXCEPTION(s.get(-1), std::out_of_range);
    EXPECT_EXCEPTION(s.set(3, T(1)), std::out_of_range);
    EXPECT_EXCEPTION(s.signal(3u), std::out_of_range);
    const gsp::Signal<T>& c = s;
    EXPECT_EXCEPTION(c.signal(7u), std::out_of_range);
    EXPECT_EQ(*s.get(2), T(3));  // the last index is fine
}
UTEST(SignalFixture, WrongIndexIsAnError_float) { SignalFixture_WrongIndexIsAnError<float>(utest_result); }
UTEST(SignalFixture, WrongIndexIsAnError_double) { SignalFixture_WrongIndexIsAnError<double>(utest_result); }

template <class TypeParam>
static void SignalFixture_WrongSizeIsAnError(int* utest_result) {
    using T = TypeParam;
    gsp::Signal<T> a({T(1), T(2), T(3)});
    gsp::Signal<T> b({T(1), T(2)});
    EXPECT_EXCEPTION(a + b, std::invalid_argument);
    EXPECT_EXCEPTION(a - b, std::invalid_argument);
    EXPECT_EXCEPTION(a * b, std::invalid_argument);
    EXPECT_EXCEPTION(a / b, std::invalid_argument);
    EXPECT_EXCEPTION(a += b, std::invalid_argument);
    EXPECT_EXCEPTION(a -= b, std::invalid_argument);
    EXPECT_EXCEPTION(a *= b, std::invalid_argument);
    EXPECT_EXCEPTION(a /= b, std::invalid_argument);
    EXPECT_EQ(a.size(), 3u);  // and a is as it was

    Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> m = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>::Identity(2, 2);
    EXPECT_EXCEPTION(a.mul(m), std::invalid_argument);
    EXPECT_EXCEPTION(a.imul(m), std::invalid_argument);
    Eigen::SparseMatrix<T> sm(2, 2);
    sm.setIdentity();
    EXPECT_EXCEPTION(a.mul(sm), std::invalid_argument);
    EXPECT_EXCEPTION(a.imul(sm), std::invalid_argument);
    EXPECT_EQ(a.size(), 3u);
}
UTEST(SignalFixture, WrongSizeIsAnError_float) { SignalFixture_WrongSizeIsAnError<float>(utest_result); }
UTEST(SignalFixture, WrongSizeIsAnError_double) { SignalFixture_WrongSizeIsAnError<double>(utest_result); }

// operator/ and operator/= did not compile (Eigen has no vector / vector): element-wise, masks combined, masked outputs zero
template <class TypeParam>
static void SignalFixture_DivisionIsElementWise(int* utest_result) {
    using T = TypeParam;
    gsp::Signal<T> a({T(8), T(9), T(10)}, {{1, false}});  // a[1] is masked out
    gsp::Signal<T> b({T(2), T(3), T(5)});
    gsp::Signal<T> q = a / b;
    EXPECT_EQ(q.size(), 3u);
    EXPECT_EQ(*q.get(0), T(4));
    EXPECT_FALSE(q.get(1).has_value());
    EXPECT_EQ(*q.get(2), T(2));
    a /= b;
    EXPECT_EQ(*a.get(0), T(4));
    EXPECT_FALSE(a.get(1).has_value());
    EXPECT_EQ(*a.get(2), T(2));
}
UTEST(SignalFixture, DivisionIsElementWise_float) { SignalFixture_DivisionIsElementWise<float>(utest_result); }
UTEST(SignalFixture, DivisionIsElementWise_double) { SignalFixture_DivisionIsElementWise<double>(utest_result); }

// operator*= was a matrix product of two vectors, not the element-wise product that operator* is
template <class TypeParam>
static void SignalFixture_MultiplyAssignIsElementWiseLikeMultiply(int* utest_result) {
    using T = TypeParam;
    gsp::Signal<T> a({T(2), T(3), T(4)}, {{1, false}});
    gsp::Signal<T> b({T(5), T(6), T(7)});
    gsp::Signal<T> product = a * b;
    a *= b;
    for (uint32_t i = 0; i < 3; ++i) EXPECT_EQ(a.get(i).has_value(), product.get(i).has_value());
    EXPECT_EQ(*a.get(0), T(10));
    EXPECT_FALSE(a.get(1).has_value());
    EXPECT_EQ(*a.get(2), T(28));
}
UTEST(SignalFixture, MultiplyAssignIsElementWiseLikeMultiply_float) { SignalFixture_MultiplyAssignIsElementWiseLikeMultiply<float>(utest_result); }
UTEST(SignalFixture, MultiplyAssignIsElementWiseLikeMultiply_double) { SignalFixture_MultiplyAssignIsElementWiseLikeMultiply<double>(utest_result); }

// ---- invariants of the mask and of the length ----

UTEST(SignalMaskInvariant, RevealedSampleDoesNotPropagate) {
  SignalMask mask(3);
  mask.set(1, false);
  mask.set(1, true);
  EXPECT_EQ(mask.complement().nonZeros(), 0);
  mask.imul(Eigen::SparseMatrix<double>(Eigen::MatrixXd::Ones(3, 3).sparseView()));
  EXPECT_EQ(mask.nnz(), 3u);
}

UTEST(SignalMaskInvariant, ProductRowsAreUniqueAndSorted) {
  Eigen::MatrixXd A(3, 3);
  A << 1, 1, 0,
       0, 1, 1,
       1, 0, 1;
  SignalMask mask(3, {{0, false}, {1, false}});

  const SignalMask dense = mask.mul(A);
  const SignalMask sparse = mask.mul(Eigen::SparseMatrix<double>(A.sparseView()));
  for (const SignalMask* out : {&dense, &sparse}) {
    EXPECT_EQ(out->complement().nonZeros(), 3);
    EXPECT_EQ(out->nnz(), 0u);
  }
}

UTEST(SignalInvariant, FloatElementAccess) {
  Signal<float> s(3);
  s[0] = 1.5f;
  const Signal<float>& view = s;
  EXPECT_EQ(view[0], 1.5f);
  EXPECT_EXCEPTION(s[3], std::out_of_range);
}

UTEST(SignalInvariant, LengthMatchesMask) {
  EXPECT_EXCEPTION((Signal<double>({1, 2, 3, 4}, {1, 0})), std::invalid_argument);
  Signal<double> s(3);
  EXPECT_EXCEPTION(s.setComplementMask(SignalMask::SparseComplementMask(2)), std::invalid_argument);
}

UTEST(SignalInvariant, HiddenNanDoesNotReachPresentOutputs) {
  Signal<double> s({std::numeric_limits<double>::quiet_NaN(), 2.0});
  s.setMask(0, false);
  Eigen::MatrixXd A(2, 2);
  A << 1, 0,
       0, 1;
  const auto out = s.mul(A);
  EXPECT_FALSE(out.get(0).has_value());
  EXPECT_EQ(*out.get(1), 2.0);
}

UTEST(SignalDivision, IntegerDivisionSkipsMissingSamples) {
  Signal<int> a({10, 20});
  Signal<int> b({2, 0});
  EXPECT_EXCEPTION(a / b, std::domain_error);
  b.setMask(1, false);
  const auto out = a / b;
  EXPECT_EQ(*out.get(0), 5);
  EXPECT_FALSE(out.get(1).has_value());
}

UTEST(SignalMasked, ZeroesACopyOnly) {
  Signal<double> s({1, 2, 3});
  s.setMask(1, false);
  const auto out = s.masked();
  EXPECT_EQ(out.signal()(1), 0.0);
  EXPECT_EQ(s.signal()(1), 2.0);
  EXPECT_FALSE(out.get(1).has_value());
}

UTEST(SignalMasked, MaskUnionMergesBothIndexLists) {
  SignalMask a(5, {{0, false}, {3, false}});
  const SignalMask b(5, {{1, false}, {3, false}});
  a += b;
  EXPECT_EQ(a.complement().nonZeros(), 3);
  EXPECT_EQ(a.nnz(), 2u);
}

UTEST(SignalString, ExplicitConversionMatchesStream) {
  static_assert(!std::is_convertible_v<Signal<double>, std::string>);
  static_assert(!std::is_convertible_v<SignalMask, std::string>);
  const Signal<double> s({1, 2});
  std::ostringstream signal_out, mask_out;
  signal_out << s;
  mask_out << s.mask();
  EXPECT_EQ(signal_out.str(), static_cast<std::string>(s));
  EXPECT_EQ(mask_out.str(), static_cast<std::string>(s.mask()));
}
