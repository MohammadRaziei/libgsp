// tests/cpp/test_learning_components.cpp
//
// Unit tests of the building blocks of graph learning: EdgeSet (incidence operator), CostEdges (matrix
// adapter), the free theta-selection functions, and properties of the solver/facade that the
// golden-reference tests do not cover (step-size safety, triangle handling, input validation).

#include "conftest.hpp"
#include <Eigen/Dense>
#include <Eigen/Sparse>

#include <cmath>
#include <random>
#include <vector>

#include "libgsp/learning/Distance.h"
#include "libgsp/learning/GraphLearner.h"
#include "libgsp/learning/GraphLearningLogDegrees.h"
#include "libgsp/learning/GraphLearningUtils.h"
#include "libgsp/learning/ThetaSelection.h"
#include "libgsp/EdgeSet.h"
#include "libgsp/learning/detail/CostEdges.h"
#include "learning_test_data.h"

namespace {

using Dense  = Eigen::MatrixXd;
using Sparse = Eigen::SparseMatrix<double>;
using gsp::EdgeSet;
using gsp::learning::detail::edgesFromCost;
using gsp::learning::detail::gatherOnEdges;
using gsp::learning::detail::matrixFromEdges;
using gsp::learning::detail::Vec;
using gsp_test::readCsv;

// Random symmetric sparse cost matrix (both triangles stored) with edge probability p.
Sparse randomSymmetric(int n, double p, unsigned seed, bool upper_only = false, bool lower_only = false) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> u(0.0, 1.0), cost(0.5, 2.0);
    std::vector<Eigen::Triplet<double>> t;
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j)
            if (u(rng) < p) {
                const double c = cost(rng);
                if (!lower_only) t.emplace_back(i, j, c);
                if (!upper_only) t.emplace_back(j, i, c);
            }
    Sparse Z(n, n);
    Z.setFromTriplets(t.begin(), t.end());
    return Z;
}

Dense squaredDistances(const Dense& X) {
    Dense Z(X.rows(), X.rows());
    for (Eigen::Index i = 0; i < X.rows(); ++i)
        for (Eigen::Index j = 0; j < X.rows(); ++j) Z(i, j) = (X.row(i) - X.row(j)).squaredNorm();
    return Z;
}

} // namespace

// ---------------------------------------------------------------------------
// EdgeSet and the cost-matrix adapters
// ---------------------------------------------------------------------------

UTEST(EdgeSet, IncidenceOperatorsAreAdjoint) {
    const Sparse Z = randomSymmetric(40, 0.2, 1);
    Vec<double> cost;
    const EdgeSet edges = edgesFromCost(Z, cost);
    ASSERT_GT(edges.size(), 0);

    std::mt19937 rng(2);
    std::normal_distribution<double> g;
    Vec<double> w(edges.size()), v(edges.nodes());
    for (auto& x : w) x = g(rng);
    for (auto& x : v) x = g(rng);

    Vec<double> Sw, Stv;
    edges.degrees(w, Sw);
    edges.spread(v, Stv);
    EXPECT_NEAR(Sw.dot(v), w.dot(Stv), 1e-10);   // <S w, v> = <w, S' v>
}

UTEST(EdgeSet, OperatorNormBoundIsExactForRegularGraphsAndAnUpperBoundOtherwise) {
    auto trueNorm = [](const EdgeSet& e) {
        Dense S = Dense::Zero(e.nodes(), e.size());
        for (Eigen::Index k = 0; k < e.size(); ++k) { S(e.row(k), k) = 1; S(e.col(k), k) = 1; }
        return Eigen::JacobiSVD<Dense>(S).singularValues()(0);
    };

    // complete graph: sqrt(2 (n - 1)), the value GSPBox uses
    const int n = 12;
    Vec<double> cost;
    const EdgeSet complete = edgesFromCost(Dense(Dense::Ones(n, n)), cost);
    EXPECT_NEAR(complete.operatorNormBound(), std::sqrt(2.0 * (n - 1)), 1e-12);
    EXPECT_NEAR(trueNorm(complete), complete.operatorNormBound(), 1e-9);

    // cycle (2-regular): exact
    std::vector<Eigen::Triplet<double>> t;
    for (int i = 0; i < n; ++i) { t.emplace_back(i, (i + 1) % n, 1.0); t.emplace_back((i + 1) % n, i, 1.0); }
    Sparse C(n, n);
    C.setFromTriplets(t.begin(), t.end());
    const EdgeSet cycle = edgesFromCost(C, cost);
    EXPECT_NEAR(cycle.operatorNormBound(), trueNorm(cycle), 1e-9);

    // irregular random graphs: a guaranteed upper bound
    for (unsigned seed = 1; seed <= 5; ++seed) {
        const EdgeSet e = edgesFromCost(randomSymmetric(30, 0.15, seed), cost);
        EXPECT_GE_MSG(e.operatorNormBound(), trueNorm(e) - 1e-9, message("seed ", seed).c_str());
    }
}

UTEST(CostEdges, FromCostGivesTheSameEdgesWhicheverTriangleIsStored) {
    Vec<double> c_full, c_up, c_low;
    const EdgeSet full = edgesFromCost(randomSymmetric(30, 0.2, 3), c_full);
    const EdgeSet up   = edgesFromCost(randomSymmetric(30, 0.2, 3, /*upper_only=*/true), c_up);
    const EdgeSet low  = edgesFromCost(randomSymmetric(30, 0.2, 3, false, /*lower_only=*/true), c_low);

    ASSERT_EQ(full.size(), up.size());
    ASSERT_EQ(full.size(), low.size());
    for (Eigen::Index e = 0; e < full.size(); ++e) {
        EXPECT_EQ(full.row(e), up.row(e));  EXPECT_EQ(full.col(e), up.col(e));
        EXPECT_EQ(full.row(e), low.row(e)); EXPECT_EQ(full.col(e), low.col(e));
    }
    EXPECT_EQ(c_full, c_up);
    EXPECT_EQ(c_full, c_low);
}

UTEST(CostEdges, FromCostIgnoresTheDiagonalAndRejectsAsymmetricOrNaNInput) {
    Vec<double> cost;
    Dense Z = squaredDistances(readCsv("demo_X.csv").topRows(10));
    Z.diagonal().setConstant(123.0);   // the diagonal must be ignored
    EXPECT_EQ(edgesFromCost(Z, cost).size(), 45);

    Dense asym = Z;  asym(2, 5) += 1.0;
    EXPECT_EXCEPTION(edgesFromCost(asym, cost), std::invalid_argument);

    Dense nan = Z;  nan(1, 3) = nan(3, 1) = std::nan("");
    EXPECT_EXCEPTION(edgesFromCost(nan, cost), std::invalid_argument);

    Sparse S = randomSymmetric(10, 0.5, 4);
    S.coeffRef(0, 1) = 1.0;  S.coeffRef(1, 0) = 5.0;   // same pair, different values
    EXPECT_EXCEPTION(edgesFromCost(S, cost), std::invalid_argument);

    EXPECT_EXCEPTION(edgesFromCost(Dense(Dense::Ones(3, 4)), cost), std::invalid_argument);
}

UTEST(CostEdges, GatherAndToMatrixRoundTrip) {
    Vec<double> cost;
    const Sparse Z = randomSymmetric(25, 0.25, 5);
    const EdgeSet edges = edgesFromCost(Z, cost);

    // sparse: pattern is exactly the edge set (both triangles), values survive the round trip
    const Sparse W = matrixFromEdges<Sparse>(edges, cost);
    EXPECT_EQ(W.nonZeros(), 2 * edges.size());
    EXPECT_EQ(Dense(W), Dense(Z));
    EXPECT_EQ(gatherOnEdges<double>(edges, W), cost);

    // dense: same values, zeros elsewhere
    const Dense Wd = matrixFromEdges<Dense>(edges, cost);
    EXPECT_EQ(Wd, Dense(Z));
    EXPECT_EQ(gatherOnEdges<double>(edges, Wd), cost);
    EXPECT_EQ_MSG(gatherOnEdges<double>(edges, Sparse(W.triangularView<Eigen::StrictlyLower>())), cost, "lower triangle only");
}

// ---------------------------------------------------------------------------
// Theta selection as free functions
// ---------------------------------------------------------------------------

UTEST(ThetaSelection, DenseAndSparseInputGiveTheSameBounds) {
    const Dense Z = readCsv("Z.csv");
    const Sparse Zs = Z.sparseView();   // off-diagonal entries are all positive, the diagonal is dropped
    for (int k : {1, 2, 3, 5}) {
        for (bool geom : {false, true}) {
            const auto a = gsp::learning::thetaBounds(Z, k, geom);
            const auto b = gsp::learning::thetaBounds(Zs, k, geom);
            EXPECT_EQ_MSG(a.theta, b.theta, message("k=", k).c_str());
            EXPECT_EQ(a.theta_min, b.theta_min);
            EXPECT_EQ(a.theta_max, b.theta_max);
        }
    }
}

UTEST(ThetaSelection, DirectedSparseMatrixIsReadRowByRow) {
    // A directed kNN matrix (row i = neighbours of i) is not symmetric: theta must use the rows,
    // i.e. agree with the sorted-neighbour formulation.
    const Dense X = readCsv("demo_X.csv");
    gsp::KnnDistance<double> knn;
    knn.setMetric(gsp::DistanceMetric::L2Distance).setKFixed(9).setExcludeSelf(false);
    const Sparse D = knn.compute(X, X, /*compute_self=*/false);
    const Sparse D2 = D.cwiseProduct(D);
    Sparse directed = D2;
    directed.prune([](int i, int j, double) { return i != j; });

    const Dense sorted = gsp::sortedNeighborValues(D2);
    EXPECT_NEAR(gsp::learning::selectTheta(directed, 4), gsp::learning::selectTheta(sorted, 4, false, true), 1e-12);
}

// ---------------------------------------------------------------------------
// Solver / facade properties
// ---------------------------------------------------------------------------

namespace {
Dense demoScaledCost() {
    const Dense Z = squaredDistances(readCsv("demo_X.csv"));
    return Z * gsp::learning::selectTheta(Z, 4);
}
} // namespace

UTEST(LearningSolver, AnyStepSizeUpToOneConvergesToTheSameGraph) {
    // The step is bounded by 1 / (2 (beta + c) + ||K||). With ||K|| underestimated the iteration
    // fails to converge for step sizes near 1; with the true bound every step in (0, 1] is safe.
    const Dense Zs = demoScaledCost();

    gsp::GraphLearningLogDegrees<Dense> reference;
    reference.setVerbosity(0).setMaxIterations(20000).setTolerance(1e-10).setStepSize(0.5);
    const Dense W_ref = reference.compute(Zs);

    for (double step : {0.9, 1.0}) {
        gsp::GraphLearningLogDegrees<Dense> learner;
        learner.setVerbosity(0).setMaxIterations(20000).setTolerance(1e-10).setStepSize(step);
        const Dense W = learner.compute(Zs);
        EXPECT_LT_MSG(learner.getStats().iterations, 20000, message("step ", step, " did not converge").c_str());
        EXPECT_LT_MSG((W - W_ref).cwiseAbs().maxCoeff(), 1e-5, message("step ", step).c_str());
    }
}

UTEST(LearningSolver, SparseCostStoredInOneTriangleGivesTheSameGraphAsTheFullMatrix) {
    const Sparse Zfull = randomSymmetric(60, 0.15, 6);
    const Sparse Zup   = randomSymmetric(60, 0.15, 6, /*upper_only=*/true);

    gsp::GraphLearningLogDegrees<Sparse> a, b;
    for (auto* l : {&a, &b}) l->setVerbosity(0).setMaxIterations(20000).setTolerance(1e-10);
    EXPECT_EQ(Dense(a.compute(Zfull)), Dense(b.compute(Zup)));
}

UTEST(LearningSolver, ResultKeepsTheEdgePatternOfSparseInput) {
    const Sparse Z = randomSymmetric(50, 0.15, 7);
    gsp::GraphLearningLogDegrees<Sparse> learner;
    learner.setVerbosity(0).setMaxIterations(500);
    const Sparse W = learner.compute(Z);

    EXPECT_EQ(W.nonZeros(), Z.nonZeros());
    for (int c = 0; c < W.outerSize(); ++c)
        for (Sparse::InnerIterator it(W, c); it; ++it) EXPECT_NE(it.row(), it.col());
}

UTEST(LearningSolver, NothingToLearnReturnsAnEmptyGraph) {
    const Sparse Z(5, 5);   // no possible edge
    gsp::GraphLearningLogDegrees<Sparse> learner;
    learner.setVerbosity(0);
    const Sparse W = learner.compute(Z);
    EXPECT_EQ(W.rows(), 5);
    EXPECT_EQ(W.nonZeros(), 0);
    EXPECT_EQ(learner.getStats().iterations, 0);
}

UTEST(LearningSolver, ComputeRejectsInvalidCostMatrices) {
    gsp::GraphLearningLogDegrees<Dense> learner;
    learner.setVerbosity(0);
    Dense asym = demoScaledCost();  asym(0, 1) *= 2;
    EXPECT_EXCEPTION(learner.compute(asym), std::invalid_argument);
    EXPECT_EXCEPTION(learner.compute(Dense(Dense::Ones(3, 4))), std::invalid_argument);
}

UTEST(LearningSolver, SettersRejectValuesTheModelCannotUse) {
    gsp::GraphLearningLogDegrees<Dense> l;
    EXPECT_EXCEPTION(l.setAlpha(0.0), std::invalid_argument);
    EXPECT_EXCEPTION(l.setAlpha(-1.0), std::invalid_argument);
    EXPECT_EXCEPTION(l.setBeta(-0.1), std::invalid_argument);
    EXPECT_EXCEPTION(l.setMaxIterations(0), std::invalid_argument);
    EXPECT_EXCEPTION(l.setTolerance(0.0), std::invalid_argument);
    EXPECT_EXCEPTION(l.setStepSize(0.0), std::invalid_argument);
    EXPECT_EXCEPTION(l.setStepSize(1.5), std::invalid_argument);
    EXPECT_EXCEPTION(l.setMaxWeight(0.0), std::invalid_argument);
    EXPECT_EXCEPTION(l.setPrior(Dense::Zero(3, 3), -1.0), std::invalid_argument);
    l.setBeta(0.0).setStepSize(1.0);
}

UTEST(LearningSolver, ThreadsDoNotChangeTheResult) {
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    Dense X(300, 2);
    for (Eigen::Index i = 0; i < X.size(); ++i) X(i) = u(rng);
    gsp::GraphLearner learner;
    learner.setK(4).setMaxIterations(100);
    for (const int knn : {0, 8}) {  // all pairs; uneven node degrees
        learner.setKnn(knn);
        gsp::LearnGraphInfo one, four;
        Sparse serial, threaded;
        {
            gsp::thread_scope scope(1);
            serial = learner.learn(X, &one).toSparse().weights();
        }
        const auto before = gsp::detail::parallel_runs();
        gsp::detail::set_parallel_grain_ns(1.0);
        {
            gsp::thread_scope scope(4);
            threaded = learner.learn(X, &four).toSparse().weights();
        }
        gsp::detail::set_parallel_grain_ns(0.0);
        EXPECT_GT(gsp::detail::parallel_runs(), before);
        EXPECT_EQ(one.iterations, four.iterations);
        EXPECT_EQ(serial.nonZeros(), threaded.nonZeros());
        EXPECT_EQ((serial - threaded).norm(), 0.0);
    }
}

UTEST(LearningSolver, LargeSparseSetIsThreadIndependent) {  // enough edges to be cut into blocks
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    Dense X(100000, 2);
    for (Eigen::Index i = 0; i < X.size(); ++i) X(i) = u(rng);
    gsp::GraphLearner learner;
    learner.setK(4).setKnn(8).setMaxIterations(10);
    Sparse serial, threaded;
    {
        gsp::thread_scope scope(1);
        serial = learner.learn(X).toSparse().weights();
    }
    {
        gsp::thread_scope scope(4);
        threaded = learner.learn(X).toSparse().weights();
    }
    EXPECT_GT(serial.nonZeros(), Eigen::Index(1) << 18);
    EXPECT_EQ((serial - threaded).norm(), 0.0);
}
