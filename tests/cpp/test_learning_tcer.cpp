// gsp::learning::tcer against GSPBox (tests/data/learning/gen_reference_tcer.m).

#include "conftest.hpp"
#include <Eigen/Dense>

#include "libgsp/learning/Tcer.h"
#include "libgsp/graphs/Generators.h"
#include "libgsp/spectral/GraphFourier.h"
#include "learning_test_data.h"

UTEST(LearningTcer, MatchesGspbox) {
    const Eigen::MatrixXd U = gsp_test::readCsv("tcer_U.csv"), X = gsp_test::readCsv("tcer_X.csv");
    const Eigen::MatrixXd ref = gsp_test::readCsv("tcer.csv");
    EXPECT_NEAR(gsp::learning::tcer(U, X), ref(0, 0), 1e-12);
    EXPECT_NEAR(gsp::learning::tcer(U, X, true), ref(0, 1), 1e-12);
}

UTEST(LearningTcer, InvalidArgumentsThrow) {
    const Eigen::MatrixXd U = Eigen::MatrixXd::Identity(3, 3);
    EXPECT_EXCEPTION((void)gsp::learning::tcer(U, Eigen::MatrixXd::Ones(2, 1)), std::invalid_argument);
    EXPECT_EXCEPTION((void)gsp::learning::tcer(U, Eigen::MatrixXd::Zero(3, 1)), std::invalid_argument);
}

UTEST(LearningTcer, SparseTransformMatchesDenseBasis) {
    const auto g = gsp::graphs::Path(64).build();  // a path: no repeated eigenvalues
    auto dense = gsp::DenseGraphFourier::fromGraph(g);
    auto sparse = gsp::SparseGraphFourier::fromGraph(g);
    dense.init();
    const Eigen::MatrixXd X = Eigen::MatrixXd::Random(64, 5);
    EXPECT_NEAR(gsp::learning::tcer(sparse, X), gsp::learning::tcer(dense.basis(), X), 1e-8);
    EXPECT_NEAR(gsp::learning::tcer(sparse, X, true), gsp::learning::tcer(dense.basis(), X, true), 1e-8);
}
