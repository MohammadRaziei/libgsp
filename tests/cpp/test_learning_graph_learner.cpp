// tests/cpp/test_learning_graph_learner.cpp
//
// Tests of the high-level gsp::GraphLearner on the data of GSPBox's gsp_demo_learn_graph_large
// (reference: tests/data/learning/demo_*.csv).

#include "conftest.hpp"
#include <Eigen/Dense>
#include <Eigen/Sparse>

#include <cmath>
#include <random>

#include "libgsp/learning/GraphLearner.h"
#include "libgsp/learning/GraphLearningLogDegrees.h"
#include "libgsp/utils/Parallel.h"
#include "libgsp/utils/Threads.h"
#include "learning_test_data.h"

namespace {

using Dense  = Eigen::MatrixXd;
using Sparse = Eigen::SparseMatrix<double>;
using gsp_test::readCsv;
using gsp_test::readTriplets;

gsp::GraphLearner tightLearner(int k, int knn) {
    gsp::GraphLearner l;
    l.setK(k).setKnn(knn).setMaxIterations(200000).setTolerance(1e-12);
    return l;
}

double maxDiff(const Dense& a, const Dense& b) {
    return (a.rows() == b.rows() && a.cols() == b.cols()) ? (a - b).cwiseAbs().maxCoeff()
                                                          : std::numeric_limits<double>::infinity();
}

Dense weightsOf(const gsp::EdgeGraph& g) { return Dense(g.toDense().weights()); }

} // namespace

UTEST(GraphLearner, DenseModeMatchesGspboxDemo) {
    const Dense X = readCsv("demo_X.csv");
    const Dense theta = readCsv("demo_theta.csv");
    const Dense stats = readCsv("demo_stats.csv");

    gsp::LearnGraphInfo info;
    const auto g = tightLearner(4, 0).learn(X, &info);

    EXPECT_EQ(g.numNodes(), static_cast<size_t>(X.rows()));
    EXPECT_LT(maxDiff(weightsOf(g), Dense(readTriplets("demo_W_dense.csv", X.rows()))), 1e-6);
    EXPECT_NEAR(info.theta, theta(0, 0), 1e-9 * theta(0, 0));
    EXPECT_NEAR(info.average_degree, stats(0, 0), 1e-12);
    EXPECT_GT(info.iterations, 0);
}

UTEST(GraphLearner, KnnModeMatchesGspboxDemo) {
    const Dense X = readCsv("demo_X.csv");
    const Dense theta = readCsv("demo_theta.csv");
    const Dense stats = readCsv("demo_stats.csv");

    gsp::LearnGraphInfo info;
    const auto g = tightLearner(4, 8).learn(X, &info);   // GSPBox: 2k neighbours

    EXPECT_LT(maxDiff(weightsOf(g), Dense(readTriplets("demo_W_knn.csv", X.rows()))), 1e-6);
    EXPECT_NEAR(info.theta, theta(0, 1), 1e-9 * theta(0, 1));
    EXPECT_NEAR(info.average_degree, stats(0, 2), 1e-12);
}

UTEST(GraphLearner, ResultIsAnUndirectedNonNegativeGraphWithoutSelfLoops) {
    const Dense X = readCsv("demo_X.csv");
    for (int knn : {0, 8}) {
        const auto g = tightLearner(4, knn).learn(X);
        const Dense W = weightsOf(g);
        EXPECT_FALSE_MSG(g.isDirected(), message("knn=", knn).c_str());
        EXPECT_EQ_MSG((W - W.transpose()).cwiseAbs().maxCoeff(), 0.0, message("knn=", knn, ": exactly symmetric").c_str());
        EXPECT_EQ_MSG(W.diagonal().cwiseAbs().maxCoeff(), 0.0, message("knn=", knn).c_str());
        EXPECT_GE_MSG(W.minCoeff(), 0.0, message("knn=", knn).c_str());
        EXPECT_GE(W.rowwise().sum().minCoeff(), 0.0);
        EXPECT_GT((W.array() > 0).count(), 0);
    }
}

UTEST(GraphLearner, TheEdgeGraphIsTheListOfTheLearnedEdges) {
    const Dense X = readCsv("demo_X.csv");
    gsp::LearnGraphInfo info;
    const auto g = tightLearner(4, 8).learn(X, &info);

    ASSERT_GT(g.numEdges(), 0u);
    EXPECT_EQ(info.average_degree, 2.0 * static_cast<double>(g.numEdges()) / static_cast<double>(X.rows()));
    for (double w : g.edgeWeights()) EXPECT_GE_MSG(w, 1e-4, "every weight is at least the threshold");
    EXPECT_EQ(g.edgeSet().nodes(), X.rows());
}

UTEST(GraphLearner, SparseAndDenseGraphsHoldTheSameWeights) {
    const Dense X = readCsv("demo_X.csv");
    const auto g = tightLearner(4, 8).learn(X);
    EXPECT_EQ(maxDiff(Dense(g.toSparse().weights()), Dense(g.toDense().weights())), 0.0);
}

UTEST(GraphLearner, TwoDimensionalPointsBecomeCoordinates) {
    const Dense X = readCsv("demo_X.csv");
    const auto g = tightLearner(4, 8).learn(X);
    const Dense c = g.coords();
    ASSERT_EQ(c.rows(), X.rows());
    ASSERT_EQ(c.cols(), 3);
    EXPECT_EQ(maxDiff(c.leftCols(2), X), 0.0);
    EXPECT_EQ(c.col(2).cwiseAbs().maxCoeff(), 0.0);
}

UTEST(GraphLearner, IsDeterministic) {
    const Dense X = readCsv("demo_X.csv");
    const auto a = tightLearner(4, 8).learn(X);
    const auto b = tightLearner(4, 8).learn(X);
    EXPECT_EQ(a.edgeWeights(), b.edgeWeights());
}

// The distances and the kNN queries run on several threads when the problem is big enough: the graph must be exactly
// the same whatever the number of threads. (The grain is lowered so that this small data does use threads.)
UTEST(GraphLearner, TheGraphDoesNotDependOnTheNumberOfThreads) {
    const Dense X = readCsv("demo_X.csv");
    gsp::detail::set_parallel_grain_ns(1.0);
    for (int knn : {0, 8}) {
        gsp::thread_scope one(1);
        const auto serial = tightLearner(4, knn).learn(X);
        const auto runs_before = gsp::detail::parallel_runs();
        {
            gsp::thread_scope many(8);
            const auto parallel = tightLearner(4, knn).learn(X);
            EXPECT_GT_MSG(gsp::detail::parallel_runs(), runs_before, message("knn=", knn, ": threads were used").c_str());
            EXPECT_EQ_MSG(parallel.edgeWeights(), serial.edgeWeights(), message("knn=", knn).c_str());
            ASSERT_EQ(parallel.edgeSet().size(), serial.edgeSet().size());
            for (Eigen::Index e = 0; e < serial.edgeSet().size(); ++e) {
                ASSERT_EQ(parallel.edgeSet().row(e), serial.edgeSet().row(e));
                ASSERT_EQ(parallel.edgeSet().col(e), serial.edgeSet().col(e));
            }
        }
    }
    gsp::detail::set_parallel_grain_ns(0.0);
}

UTEST(GraphLearner, HighDimensionalKnnModeAgreesWithBruteForceKnn) {
    // 6-D points: the kd-tree based search of the learner must give the same graph as the
    // brute-force kNN assembled by hand from the library pieces.
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    const int n = 150, d = 6, k = 3, knn = 6;
    Dense X(n, d);
    for (int i = 0; i < n; ++i) for (int j = 0; j < d; ++j) X(i, j) = u(rng);

    const auto g = tightLearner(k, knn).learn(X);

    gsp::KnnDistance<double> bf;
    bf.setMetric(gsp::DistanceMetric::L2Distance).setKFixed(knn + 1).setExcludeSelf(false);
    const Sparse D = bf.compute(X, X, false);
    const Sparse D2 = D.cwiseProduct(D);
    Sparse Zdir = D2;
    Zdir.prune([](int i, int j, double) { return i != j; });

    gsp::GraphLearningLogDegrees<Sparse> learner;
    learner.setVerbosity(0).setMaxIterations(200000).setTolerance(1e-12);
    const double theta = gsp::GraphLearningLogDegrees<Dense>().calc_theta(gsp::sortedNeighborValues(D2), k, false, true);
    const Sparse Zsym = gsp::symmetrize(Zdir, gsp::SymmetrizeMode::Full);
    const Sparse W = gsp::threshold(gsp::symmetrize(learner.compute(Sparse(Zsym * theta)), gsp::SymmetrizeMode::Average), 1e-4);

    EXPECT_LT(maxDiff(weightsOf(g), Dense(W)), 1e-6);
    EXPECT_EQ_MSG(g.coords().cols(), 3, "graph keeps its default 3-column coordinates for high-dim points");
}

UTEST(GraphLearner, RejectsInvalidSettings) {
    gsp::GraphLearner l;
    EXPECT_EXCEPTION(l.setK(0), std::invalid_argument);
    EXPECT_EXCEPTION(l.setKnn(-1), std::invalid_argument);
    EXPECT_EXCEPTION(l.setThreshold(-1e-3), std::invalid_argument);
    EXPECT_EXCEPTION(l.setThreshold(std::numeric_limits<double>::infinity()), std::invalid_argument);
    EXPECT_EXCEPTION(l.setMaxIterations(0), std::invalid_argument);
    EXPECT_EXCEPTION(l.setTolerance(0.0), std::invalid_argument);
}

UTEST(GraphLearner, RejectsDataThatDoesNotFitTheSettings) {
    const Dense X = readCsv("demo_X.csv");   // 256 points

    EXPECT_EXCEPTION(tightLearner(255, 0).learn(X), std::invalid_argument);   // k > n - 2
    EXPECT_EXCEPTION(tightLearner(4, 4).learn(X), std::invalid_argument);     // knn < k + 1
    EXPECT_EXCEPTION(tightLearner(4, 256).learn(X), std::invalid_argument);   // knn > n - 1

    EXPECT_EXCEPTION(tightLearner(4, 0).learn(Dense(X.topRows(2))), std::invalid_argument);   // too few points
    Dense bad = X;
    bad(3, 1) = std::nan("");
    EXPECT_EXCEPTION(tightLearner(4, 0).learn(bad), std::invalid_argument);
}

UTEST(GraphLearner, RejectsDuplicatePoints) {
    Dense X = readCsv("demo_X.csv");
    X.row(10) = X.row(20);
    EXPECT_EXCEPTION(tightLearner(4, 0).learn(X), std::invalid_argument);
    EXPECT_EXCEPTION(tightLearner(4, 8).learn(X), std::invalid_argument);
}
