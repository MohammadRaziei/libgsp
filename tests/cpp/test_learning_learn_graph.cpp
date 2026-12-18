// tests/cpp/test_learning_learn_graph.cpp
//
// Tests of the high-level gsp::learnGraph() on the data of GSPBox's gsp_demo_learn_graph_large
// (reference: tests/data/learning/demo_*.csv).

#include <gtest/gtest.h>
#include <Eigen/Dense>
#include <Eigen/Sparse>

#include <cmath>
#include <random>

#include "libgsp/learning/LearnGraph.h"
#include "learning_test_data.h"

namespace {

using Dense  = Eigen::MatrixXd;
using Sparse = Eigen::SparseMatrix<double>;
using gsp_test::readCsv;
using gsp_test::readTriplets;

gsp::LearnGraphOptions tightOptions(int k, int knn) {
    gsp::LearnGraphOptions o;
    o.k = k;
    o.knn = knn;
    o.max_iterations = 200000;
    o.tolerance = 1e-12;
    return o;
}

double maxDiff(const Dense& a, const Dense& b) {
    return (a.rows() == b.rows() && a.cols() == b.cols()) ? (a - b).cwiseAbs().maxCoeff()
                                                          : std::numeric_limits<double>::infinity();
}

} // namespace

TEST(LearnGraph, DenseModeMatchesGspboxDemo) {
    const Dense X = readCsv("demo_X.csv");
    const Dense theta = readCsv("demo_theta.csv");
    const Dense stats = readCsv("demo_stats.csv");

    gsp::LearnGraphInfo info;
    const auto g = gsp::learnGraph(X, tightOptions(4, 0), &info);

    EXPECT_EQ(g.numNodes(), static_cast<size_t>(X.rows()));
    EXPECT_LT(maxDiff(Dense(g.weights()), Dense(readTriplets("demo_W_dense.csv", X.rows()))), 1e-6);
    EXPECT_NEAR(info.theta, theta(0, 0), 1e-9 * theta(0, 0));
    EXPECT_NEAR(info.average_degree, stats(0, 0), 1e-12);
    EXPECT_GT(info.iterations, 0);
}

TEST(LearnGraph, KnnModeMatchesGspboxDemo) {
    const Dense X = readCsv("demo_X.csv");
    const Dense theta = readCsv("demo_theta.csv");
    const Dense stats = readCsv("demo_stats.csv");

    gsp::LearnGraphInfo info;
    const auto g = gsp::learnGraph(X, tightOptions(4, 8), &info);   // GSPBox: 2k neighbours

    EXPECT_LT(maxDiff(Dense(g.weights()), Dense(readTriplets("demo_W_knn.csv", X.rows()))), 1e-6);
    EXPECT_NEAR(info.theta, theta(0, 1), 1e-9 * theta(0, 1));
    EXPECT_NEAR(info.average_degree, stats(0, 2), 1e-12);
}

TEST(LearnGraph, ResultIsAnUndirectedNonNegativeGraphWithoutSelfLoops) {
    const Dense X = readCsv("demo_X.csv");
    for (int knn : {0, 8}) {
        const auto g = gsp::learnGraph(X, tightOptions(4, knn));
        const Dense W(g.weights());
        EXPECT_FALSE(g.isDirected()) << "knn=" << knn;
        EXPECT_EQ((W - W.transpose()).cwiseAbs().maxCoeff(), 0.0) << "knn=" << knn << ": exactly symmetric";
        EXPECT_EQ(W.diagonal().cwiseAbs().maxCoeff(), 0.0) << "knn=" << knn;
        EXPECT_GE(W.minCoeff(), 0.0) << "knn=" << knn;
        EXPECT_GE(W.rowwise().sum().minCoeff(), 0.0);
        EXPECT_GT((W.array() > 0).count(), 0);
    }
}

TEST(LearnGraph, SparseAndDenseGraphTypesHoldTheSameWeights) {
    const Dense X = readCsv("demo_X.csv");
    const auto sparse_graph = gsp::learnGraph<gsp::sparsematrix>(X, tightOptions(4, 8));
    const auto dense_graph  = gsp::learnGraph<gsp::densematrix>(X, tightOptions(4, 8));
    EXPECT_EQ(maxDiff(Dense(sparse_graph.weights()), Dense(dense_graph.weights())), 0.0);
}

TEST(LearnGraph, TwoDimensionalPointsBecomeCoordinates) {
    const Dense X = readCsv("demo_X.csv");
    const auto g = gsp::learnGraph(X, tightOptions(4, 8));
    const Dense c = g.coords();
    ASSERT_EQ(c.rows(), X.rows());
    ASSERT_EQ(c.cols(), 3);
    EXPECT_EQ(maxDiff(c.leftCols(2), X), 0.0);
    EXPECT_EQ(c.col(2).cwiseAbs().maxCoeff(), 0.0);
}

TEST(LearnGraph, IsDeterministic) {
    const Dense X = readCsv("demo_X.csv");
    const auto a = gsp::learnGraph(X, tightOptions(4, 8));
    const auto b = gsp::learnGraph(X, tightOptions(4, 8));
    EXPECT_EQ(maxDiff(Dense(a.weights()), Dense(b.weights())), 0.0);
}

TEST(LearnGraph, HighDimensionalKnnModeAgreesWithBruteForceKnn) {
    // 6-D points: the kd-tree based search of learnGraph must give the same graph as the
    // brute-force kNN assembled by hand from the library pieces.
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    const int n = 150, d = 6, k = 3, knn = 6;
    Dense X(n, d);
    for (int i = 0; i < n; ++i) for (int j = 0; j < d; ++j) X(i, j) = u(rng);

    const auto g = gsp::learnGraph(X, tightOptions(k, knn));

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

    EXPECT_LT(maxDiff(Dense(g.weights()), Dense(W)), 1e-6);
    EXPECT_EQ(g.coords().cols(), 3) << "graph keeps its default 3-column coordinates for high-dim points";
}

TEST(LearnGraph, RejectsInvalidArguments) {
    const Dense X = readCsv("demo_X.csv");   // 256 points
    auto opts = [] { return tightOptions(4, 0); };

    { auto o = opts(); o.k = 0;            EXPECT_THROW(gsp::learnGraph(X, o), std::invalid_argument); }
    { auto o = opts(); o.k = 255;          EXPECT_THROW(gsp::learnGraph(X, o), std::invalid_argument); }   // k > n - 2
    { auto o = opts(); o.knn = 4;          EXPECT_THROW(gsp::learnGraph(X, o), std::invalid_argument); }   // knn < k + 1
    { auto o = opts(); o.knn = 256;        EXPECT_THROW(gsp::learnGraph(X, o), std::invalid_argument); }   // knn > n - 1
    { auto o = opts(); o.knn = -1;         EXPECT_THROW(gsp::learnGraph(X, o), std::invalid_argument); }
    { auto o = opts(); o.threshold = -1e-3; EXPECT_THROW(gsp::learnGraph(X, o), std::invalid_argument); }
    { auto o = opts(); o.max_iterations = 0; EXPECT_THROW(gsp::learnGraph(X, o), std::invalid_argument); }
    { auto o = opts(); o.tolerance = 0.0;  EXPECT_THROW(gsp::learnGraph(X, o), std::invalid_argument); }

    EXPECT_THROW(gsp::learnGraph(Dense(X.topRows(2)), opts()), std::invalid_argument);   // too few points
    Dense bad = X; bad(3, 1) = std::nan("");
    EXPECT_THROW(gsp::learnGraph(bad, opts()), std::invalid_argument);
}

TEST(LearnGraph, RejectsDuplicatePoints) {
    Dense X = readCsv("demo_X.csv");
    X.row(10) = X.row(20);
    EXPECT_THROW(gsp::learnGraph(X, tightOptions(4, 0)), std::invalid_argument);
    EXPECT_THROW(gsp::learnGraph(X, tightOptions(4, 8)), std::invalid_argument);
}
