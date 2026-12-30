// gsp::learning metrics against GSPBox (tests/data/learning/gen_reference_tcer.m), and independence of the basis.

#include "conftest.hpp"
#include <Eigen/Dense>

#include <vector>

#include "libgsp/graphs/Generators.h"
#include "libgsp/learning/Metrics.h"
#include "libgsp/spectral/GraphFourier.h"
#include "learning_test_data.h"

UTEST(LearningMetrics, MatchesGspbox) {
    std::vector<Eigen::Triplet<double>> edges;
    for (int i = 0; i < 11; ++i) {
        edges.emplace_back(i, i + 1, i + 1.0);
        edges.emplace_back(i + 1, i, i + 1.0);
    }
    Eigen::SparseMatrix<double, Eigen::RowMajor> W(12, 12);
    W.setFromTriplets(edges.begin(), edges.end());
    gsp::SparseGraph g(12);
    g.setWeights(W, false);
    auto dense = gsp::DenseGraphFourier::fromGraph(g);
    const Eigen::MatrixXd X = gsp_test::readCsv("tcer_X.csv"), ref = gsp_test::readCsv("tcer.csv");
    EXPECT_NEAR(gsp::learning::tcer(dense, X), ref(0, 0), 1e-10);
    EXPECT_NEAR(gsp::learning::tcer(dense, X, true), ref(0, 1), 1e-10);
    const Eigen::MatrixXd ratio = gsp_test::readCsv("stationarity.csv");
    EXPECT_NEAR(gsp::learning::stationarityRatio(dense, X), ratio(0, 0), 1e-10);
}

UTEST(LearningMetrics, DoesNotDependOnTheBasis) {
    const auto g = gsp::graphs::Ring(64).build();  // a ring: eigenvalues come in pairs
    auto dense = gsp::DenseGraphFourier::fromGraph(g);
    auto sparse = gsp::SparseGraphFourier::fromGraph(g);
    const Eigen::MatrixXd X = Eigen::MatrixXd::Random(64, 5);
    EXPECT_NEAR(gsp::learning::tcer(sparse, X), gsp::learning::tcer(dense, X), 1e-8);
    EXPECT_NEAR(gsp::learning::tcer(sparse, X, true), gsp::learning::tcer(dense, X, true), 1e-8);
    EXPECT_NEAR(gsp::learning::stationarityRatio(sparse, X), gsp::learning::stationarityRatio(dense, X), 1e-8);
}

UTEST(LearningMetrics, InvalidArgumentsThrow) {
    auto f = gsp::DenseGraphFourier::fromGraph(gsp::graphs::Path(3).build());
    EXPECT_EXCEPTION((void)gsp::learning::tcer(f, Eigen::MatrixXd::Ones(2, 1)), std::invalid_argument);
    EXPECT_EXCEPTION((void)gsp::learning::tcer(f, Eigen::MatrixXd::Zero(3, 1)), std::invalid_argument);
    EXPECT_EXCEPTION((void)gsp::learning::stationarityRatio(f, Eigen::MatrixXd::Zero(3, 1)), std::invalid_argument);
}
