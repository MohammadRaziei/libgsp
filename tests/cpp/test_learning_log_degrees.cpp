// tests/cpp/test_learning_log_degrees.cpp
//
// Golden-reference tests for gsp::GraphLearningLogDegrees.
//
// The expected values in tests/data/learning/*.csv were produced by the original
// GSPBox / UNLocBoX MATLAB code (run under Octave) with
// tests/data/learning/gen_reference.m. Regenerate them with that script, never by hand.
//
// Per-iteration trajectories are not compared (the step size differs slightly from GSPBox, see
// norm_K); converged results and final objective values are.

#include "conftest.hpp"
#include <Eigen/Dense>
#include <Eigen/Sparse>

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "libgsp/learning/GraphLearningLogDegrees.h"
#include "learning_test_data.h"

namespace {

using Dense  = Eigen::MatrixXd;
using Sparse = Eigen::SparseMatrix<double>;

constexpr int    kMaxIter = 200000;
constexpr double kSolverTol = 1e-12;   // same as the reference generator
constexpr double kWeightTol = 1e-6;    // max |W - W_ref| accepted

using gsp_test::readCsv;

double maxAbsDiff(const Dense& a, const Dense& b) {
    if (a.rows() != b.rows() || a.cols() != b.cols()) return std::numeric_limits<double>::infinity();
    return (a - b).cwiseAbs().maxCoeff();
}

// Compares with a relative tolerance, treating matching infinities as equal.
void expectClose(int* utest_result, double got, double expected, double rel, const std::string& ctx) {
    if (std::isinf(expected)) {
        EXPECT_TRUE_MSG(std::isinf(got) && (got > 0) == (expected > 0), message(ctx, ": got ", got, ", expected ", expected).c_str());
        return;
    }
    EXPECT_NEAR_MSG(got, expected, rel * std::max(1.0, std::abs(expected)), message(ctx).c_str());
}

template <class Learner>
void configure(Learner& l) {
    l.setVerbosity(0).setMaxIterations(kMaxIter).setTolerance(kSolverTol);
}

} // namespace

// ---------------------------------------------------------------------------
// theta (gsp_compute_graph_learning_theta)
// ---------------------------------------------------------------------------

UTEST(LearningLogDegreesTheta, MatchesGspbox) {
    const Dense Z = readCsv("Z.csv");
    const Dense ref = readCsv("theta.csv");   // columns: k, geom_mean, theta, theta_min, theta_max

    gsp::GraphLearningLogDegrees<Dense> learner;
    for (Eigen::Index r = 0; r < ref.rows(); ++r) {
        const int  k    = static_cast<int>(ref(r, 0));
        const bool geom = ref(r, 1) != 0.0;
        const std::string ctx = "k=" + std::to_string(k) + " geom_mean=" + std::to_string(geom);

        expectClose(utest_result, learner.calc_theta(Z, k, geom), ref(r, 2), 1e-9, ctx + " theta");

        const auto b = learner.theta_bounds(Z, k, geom);
        expectClose(utest_result, b.theta,     ref(r, 2), 1e-9, ctx + " bounds.theta");
        expectClose(utest_result, b.theta_min, ref(r, 3), 1e-9, ctx + " theta_min");
        expectClose(utest_result, b.theta_max, ref(r, 4), 1e-9, ctx + " theta_max");
    }
}

UTEST(LearningLogDegreesTheta, SortedInputGivesSameResult) {
    // is_sorted = true: Z is an n x (n-1) matrix of ascending neighbour distances (no diagonal).
    const Dense Z = readCsv("Z.csv");
    const Eigen::Index n = Z.rows();
    Dense Zs(n, n - 1);
    for (Eigen::Index i = 0; i < n; ++i) {
        std::vector<double> row;
        for (Eigen::Index j = 0; j < n; ++j) if (j != i) row.push_back(Z(i, j));
        std::sort(row.begin(), row.end());
        for (Eigen::Index j = 0; j < n - 1; ++j) Zs(i, j) = row[static_cast<size_t>(j)];
    }

    gsp::GraphLearningLogDegrees<Dense> learner;
    for (int k : {1, 2, 3, 5, 8}) {
        expectClose(utest_result, learner.calc_theta(Zs, k, false, true), learner.calc_theta(Z, k), 1e-12, "k=" + std::to_string(k));
    }
}

UTEST(LearningLogDegreesTheta, RejectsInvalidK) {
    const Dense Z = readCsv("Z.csv");   // 20 nodes -> at most 19 neighbours per row
    gsp::GraphLearningLogDegrees<Dense> learner;
    EXPECT_EXCEPTION(learner.calc_theta(Z, 0), std::invalid_argument);
    EXPECT_EXCEPTION(learner.calc_theta(Z, -3), std::invalid_argument);
    EXPECT_EXCEPTION(learner.calc_theta(Z, 20), std::invalid_argument);
}

UTEST(LearningLogDegreesProx, SumLogMatchesUnlocbox) {
    const Dense ref = readCsv("prox_sum_log.csv");   // columns: x, gamma, prox_sum_log(x, gamma)
    Eigen::VectorXd x = ref.col(0);
    const double gamma = ref(0, 1);

    const Eigen::VectorXd y = gsp::GraphLearningLogDegrees<Dense>::prox_sum_log(x, gamma);
    ASSERT_EQ(y.size(), ref.rows());
    for (Eigen::Index i = 0; i < y.size(); ++i) {
        EXPECT_NEAR_MSG(y(i), ref(i, 2), 1e-12, message("x=", x(i)).c_str());
    }
}

// ---------------------------------------------------------------------------
// Solver, dense input
// ---------------------------------------------------------------------------

UTEST(LearningLogDegreesDense, Case1_AlphaBetaOne) {
    const Dense Zs  = readCsv("Zs_case1.csv");
    const Dense ref = readCsv("W_case1.csv");

    gsp::GraphLearningLogDegrees<Dense> learner;
    configure(learner);
    learner.setAlpha(1.0).setBeta(1.0);
    const Dense W = learner.compute(Zs);

    EXPECT_LT(maxAbsDiff(W, ref), kWeightTol);
    EXPECT_LT_MSG(learner.getStats().iterations, kMaxIter, "did not converge");
}

UTEST(LearningLogDegreesDense, Case2_DifferentAlphaBeta) {
    const Dense Zs  = readCsv("Zs_case1.csv");
    const Dense ref = readCsv("W_case2.csv");

    gsp::GraphLearningLogDegrees<Dense> learner;
    configure(learner);
    learner.setAlpha(2.0).setBeta(0.5);

    EXPECT_LT(maxAbsDiff(learner.compute(Zs), ref), kWeightTol);
}

UTEST(LearningLogDegreesDense, Case3_MaxWeight) {
    const Dense Zs  = readCsv("Zs_case3.csv");
    const Dense ref = readCsv("W_case3.csv");

    gsp::GraphLearningLogDegrees<Dense> learner;
    configure(learner);
    learner.setAlpha(1.0).setBeta(1.0).setMaxWeight(0.3);
    const Dense W = learner.compute(Zs);

    EXPECT_LE(W.maxCoeff(), 0.3 + 1e-12);
    EXPECT_LT(maxAbsDiff(W, ref), kWeightTol);
}

UTEST(LearningLogDegreesDense, Case4_Prior) {
    const Dense Zs  = readCsv("Zs_case1.csv");
    const Dense W0  = readCsv("W0_case4.csv");
    const Dense ref = readCsv("W_case4.csv");

    gsp::GraphLearningLogDegrees<Dense> learner;
    configure(learner);
    learner.setAlpha(1.0).setBeta(1.0).setPrior(W0, 0.5);

    EXPECT_LT(maxAbsDiff(learner.compute(Zs), ref), kWeightTol);
}

UTEST(LearningLogDegreesDense, ResultIsAValidGraph) {
    const Dense Zs = readCsv("Zs_case1.csv");

    gsp::GraphLearningLogDegrees<Dense> learner;
    configure(learner);
    const Dense W = learner.compute(Zs);

    EXPECT_LT_MSG((W - W.transpose()).cwiseAbs().maxCoeff(), 1e-10, "W must be symmetric");
    EXPECT_EQ_MSG(W.diagonal().cwiseAbs().maxCoeff(), 0.0, "W must have a zero diagonal");
    // The reference (GSPBox) also returns round-off negatives of about -1e-13.
    EXPECT_GE_MSG(W.minCoeff(), -1e-9, "weights must be non-negative");
    EXPECT_GT_MSG(W.rowwise().sum().minCoeff(), 0.0, "every node must have positive degree");
}

// ---------------------------------------------------------------------------
// Solver, sparse input (learning restricted to the non-zero pattern of Z)
// ---------------------------------------------------------------------------

UTEST(LearningLogDegreesSparse, Case5_MaskedKnnPattern) {
    const Dense Zm   = readCsv("Zs_case5.csv");
    const Dense mask = readCsv("mask_case5.csv");
    const Dense ref  = readCsv("W_case5.csv");

    std::vector<Eigen::Triplet<double>> trips;
    for (Eigen::Index i = 0; i < Zm.rows(); ++i)
        for (Eigen::Index j = 0; j < Zm.cols(); ++j)
            if (mask(i, j) != 0.0) trips.emplace_back(static_cast<int>(i), static_cast<int>(j), Zm(i, j));
    Sparse Z(Zm.rows(), Zm.cols());
    Z.setFromTriplets(trips.begin(), trips.end());

    gsp::GraphLearningLogDegrees<Sparse> learner;
    configure(learner);
    learner.setAlpha(1.0).setBeta(1.0);
    const Sparse W = learner.compute(Z);
    const Dense Wd = Dense(W);

    EXPECT_LT(maxAbsDiff(Wd, ref), kWeightTol);
    for (Eigen::Index i = 0; i < Wd.rows(); ++i) {
        for (Eigen::Index j = 0; j < Wd.cols(); ++j) {
            if (mask(i, j) == 0.0) {
                EXPECT_EQ_MSG(Wd(i, j), 0.0, message("weight outside the mask at ", i, ",", j).c_str());
            }
        }
    }
}

UTEST(LearningLogDegreesSparse, ExplicitZeroDiagonalInThePatternIsIgnored) {
    // kNN output with exclude_self = false carries the diagonal as explicit zeros (sample08 feeds it
    // straight to the learner). They must not turn into self-loops.
    const Dense Zm   = readCsv("Zs_case5.csv");
    const Dense mask = readCsv("mask_case5.csv");
    const Dense ref  = readCsv("W_case5.csv");

    std::vector<Eigen::Triplet<double>> trips;
    for (Eigen::Index i = 0; i < Zm.rows(); ++i) {
        for (Eigen::Index j = 0; j < Zm.cols(); ++j)
            if (mask(i, j) != 0.0) trips.emplace_back(static_cast<int>(i), static_cast<int>(j), Zm(i, j));
        trips.emplace_back(static_cast<int>(i), static_cast<int>(i), 0.0);
    }
    Sparse Z(Zm.rows(), Zm.cols());
    Z.setFromTriplets(trips.begin(), trips.end());

    gsp::GraphLearningLogDegrees<Sparse> learner;
    configure(learner);
    const Dense Wd = Dense(learner.compute(Z));

    EXPECT_EQ(Wd.diagonal().cwiseAbs().maxCoeff(), 0.0);
    EXPECT_LT(maxAbsDiff(Wd, ref), kWeightTol);
}

// ---------------------------------------------------------------------------
// autoCompute
// ---------------------------------------------------------------------------

UTEST(LearningLogDegreesAuto, AutoComputeMatchesReference) {
    const Dense Z   = readCsv("Z.csv");
    const Dense ref = readCsv("W_case1.csv");   // theta(k=3) * Z, alpha = beta = 1

    gsp::GraphLearningLogDegrees<Dense> learner;
    configure(learner);

    EXPECT_LT(maxAbsDiff(learner.autoCompute(Z, 3), ref), kWeightTol);
}

UTEST(LearningLogDegreesAuto, AutoComputeUsesUnitAlphaBeta) {
    // theta is derived for alpha = beta = 1, so autoCompute must solve with 1/1 whatever was set.
    const Dense Z   = readCsv("Z.csv");
    const Dense ref = readCsv("W_case1.csv");

    gsp::GraphLearningLogDegrees<Dense> learner;
    configure(learner);
    learner.setAlpha(3.0).setBeta(1.0);

    EXPECT_LT(maxAbsDiff(learner.autoCompute(Z, 3), ref), kWeightTol);
}

UTEST(LearningLogDegreesAuto, AutoComputeRestoresConfiguredAlphaBeta) {
    const Dense Z    = readCsv("Z.csv");
    const Dense Zs   = readCsv("Zs_case1.csv");    // theta(k=3) * Z
    const Dense ref6 = readCsv("W_case6.csv");     // compute(Zs) with alpha = 3, beta = 1

    gsp::GraphLearningLogDegrees<Dense> learner;
    configure(learner);
    learner.setAlpha(3.0).setBeta(1.0);
    (void)learner.autoCompute(Z, 3);

    EXPECT_LT_MSG(maxAbsDiff(learner.compute(Zs), ref6), kWeightTol, "alpha/beta were changed by autoCompute");
}

UTEST(LearningLogDegreesScaling, ThetaOverSqrtAlphaBetaInvariance) {
    // (theta, alpha, beta) is equivalent to (theta/sqrt(alpha*beta), 1, 1) with weights scaled
    // by sqrt(alpha/beta). This is why theta is only meaningful for alpha = beta = 1.
    const Dense Zs  = readCsv("Zs_case1.csv");
    const double a = 3.0, b = 1.0;

    gsp::GraphLearningLogDegrees<Dense> unit;
    configure(unit);
    const Dense W11 = unit.compute(Zs);

    gsp::GraphLearningLogDegrees<Dense> general;
    configure(general);
    general.setAlpha(a).setBeta(b);
    const Dense W = general.compute(Zs * std::sqrt(a * b));

    EXPECT_LT(maxAbsDiff(W, std::sqrt(a / b) * W11), 1e-6);
}

// ---------------------------------------------------------------------------
// Stats
// ---------------------------------------------------------------------------

UTEST(LearningLogDegreesStats, OffByDefault) {
    const Dense Zs = readCsv("Zs_case1.csv");

    gsp::GraphLearningLogDegrees<Dense> learner;
    configure(learner);
    (void)learner.compute(Zs);
    const auto s = learner.getStats();

    EXPECT_GT(s.iterations, 0);
    EXPECT_TRUE(s.f_eval.empty());
    EXPECT_TRUE(s.total_eval.empty());
}

UTEST(LearningLogDegreesStats, RecordedPerIterationAndMatchGspboxAtConvergence) {
    const Dense Zs  = readCsv("Zs_case1.csv");
    const Dense obj = readCsv("obj_case1.csv");   // f, g, h, f+g+h, pos_violation at the last iteration

    gsp::GraphLearningLogDegrees<Dense> learner;
    configure(learner);
    learner.setRecordStats(true);
    (void)learner.compute(Zs);
    const auto s = learner.getStats();

    ASSERT_GT(s.iterations, 0);
    const size_t n = static_cast<size_t>(s.iterations);
    ASSERT_EQ(s.f_eval.size(), n);
    ASSERT_EQ(s.g_eval.size(), n);
    ASSERT_EQ(s.h_eval.size(), n);
    ASSERT_EQ(s.total_eval.size(), n);
    ASSERT_EQ(s.pos_violation.size(), n);

    // First iterate is W = 0: f = h = 0 and every degree is 0, so g = +inf (as in GSPBox).
    EXPECT_EQ(s.f_eval.front(), 0.0);
    EXPECT_EQ(s.h_eval.front(), 0.0);
    EXPECT_TRUE(std::isinf(s.g_eval.front()) && s.g_eval.front() > 0);

    for (size_t i = 1; i < n; ++i) {
        EXPECT_NEAR_MSG(s.total_eval[i], s.f_eval[i] + s.g_eval[i] + s.h_eval[i], ulps(s.f_eval[i] + s.g_eval[i] + s.h_eval[i]), message("iteration ", i).c_str());
    }

    // Both implementations converge to the same optimum, so the final objective terms agree.
    expectClose(utest_result, s.f_eval.back(),     obj(0, 0), 1e-7, "f");
    expectClose(utest_result, s.g_eval.back(),     obj(0, 1), 1e-7, "g");
    expectClose(utest_result, s.h_eval.back(),     obj(0, 2), 1e-7, "h");
    expectClose(utest_result, s.total_eval.back(), obj(0, 3), 1e-7, "f+g+h");
    EXPECT_NEAR(s.pos_violation.back(), obj(0, 4), 1e-9);
}

UTEST(LearningLogDegreesStats, RecordedForSparseInputWithPrior) {
    // Exercises the sparse code path of the statistics and the prior term of h.
    const Dense Zm   = readCsv("Zs_case5.csv");
    const Dense mask = readCsv("mask_case5.csv");

    std::vector<Eigen::Triplet<double>> trips;
    for (Eigen::Index i = 0; i < Zm.rows(); ++i)
        for (Eigen::Index j = 0; j < Zm.cols(); ++j)
            if (mask(i, j) != 0.0) trips.emplace_back(static_cast<int>(i), static_cast<int>(j), Zm(i, j));
    Sparse Z(Zm.rows(), Zm.cols());
    Z.setFromTriplets(trips.begin(), trips.end());

    gsp::GraphLearningLogDegrees<Sparse> sparse;
    configure(sparse);
    sparse.setRecordStats(true);
    const Sparse W = sparse.compute(Z);

    // Same problem solved densely on the masked weights must give the same final objective:
    // evaluate it independently from W.
    const Dense Wd(W);
    const double f = (Zm.cwiseProduct(Wd)).sum();
    const double h = Wd.squaredNorm() / 2.0;
    double g = 0.0;
    for (double d : Eigen::VectorXd(Wd.rowwise().sum())) g -= std::log(d);

    const auto s = sparse.getStats();
    ASSERT_FALSE(s.total_eval.empty());
    expectClose(utest_result, s.f_eval.back(), f, 1e-7, "f");
    expectClose(utest_result, s.g_eval.back(), g, 1e-7, "g");
    expectClose(utest_result, s.h_eval.back(), h, 1e-7, "h");
}
