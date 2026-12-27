#include "conftest.hpp"

#include <Eigen/Dense>

#include "libgsp/reduction/Sparsifier.h"

namespace {

Eigen::MatrixXd completeLaplacian(int n) {
    return static_cast<double>(n) * Eigen::MatrixXd::Identity(n, n) - Eigen::MatrixXd::Ones(n, n);
}

}  // namespace

UTEST(Sparsifier, ResultIsASparserLaplacianWithASimilarSpectrum) {
    const Eigen::MatrixXd l = completeLaplacian(60);  // 1770 edges; all nonzero eigenvalues are 60
    const Eigen::MatrixXd s(gsp::Sparsifier(l).setSamples(900).setSeed(3).apply());

    ASSERT_LE((s.array() < 0.0).count() / 2, 900);
    EXPECT_NEAR((s - s.transpose()).norm(), 0.0, 1e-9);
    EXPECT_NEAR(s.rowwise().sum().norm(), 0.0, 1e-9);

    const Eigen::VectorXd values = Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(s).eigenvalues();
    ASSERT_GT(values(1), 30.0);
    ASSERT_LE(values(59), 100.0);
}

UTEST(Sparsifier, KeepsABridge) {
    // two complete graphs joined by one edge: its leverage is 1, so it is sampled
    Eigen::MatrixXd l = Eigen::MatrixXd::Zero(60, 60);
    l.block(0, 0, 30, 30) = completeLaplacian(30);
    l.block(30, 30, 30, 30) = completeLaplacian(30);
    l(0, 0) += 1.0;
    l(30, 30) += 1.0;
    l(0, 30) = l(30, 0) = -1.0;
    const Eigen::MatrixXd s(gsp::Sparsifier(l).setSamples(600).setSeed(1).apply());
    ASSERT_LE(s(0, 30), -0.1);
}

UTEST(Sparsifier, SmallGraphIsUnchanged) {
    const Eigen::MatrixXd l = completeLaplacian(5);
    const Eigen::MatrixXd s(gsp::Sparsifier(l).apply());
    EXPECT_NEAR((s - l).norm(), 0.0, 1e-12);
}
