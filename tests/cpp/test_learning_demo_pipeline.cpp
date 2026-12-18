// tests/cpp/test_learning_demo_pipeline.cpp
//
// End-to-end test of the graph-learning pipeline, ported from GSPBox's
// demos/gsp_demo_learn_graph_large.m (16x16 noisy grid, k = 4):
//
//     points -> squared distances -> theta -> learn -> threshold          (dense)
//     points -> squared distances -> mask (Z < 0.02) -> learn -> threshold (masked)
//     points -> kNN (2k+1) -> symmetrize -> theta (sorted) -> learn -> threshold
//
// Reference values: tests/data/learning/demo_*.csv from gen_reference_demo.m (exact kNN, see the
// header of that script for why FLANN's approximate search is not used).

#include <gtest/gtest.h>
#include <Eigen/Dense>
#include <Eigen/Sparse>

#include <algorithm>
#include <cmath>
#include <set>
#include <vector>

#include "libgsp/learning/Distance.h"
#include "libgsp/learning/GraphLearningLogDegrees.h"
#include "libgsp/learning/GraphLearningUtils.h"
#include "learning_test_data.h"

namespace {

using Dense  = Eigen::MatrixXd;
using Sparse = Eigen::SparseMatrix<double>;
using gsp_test::readCsv;

constexpr int    kK         = 4;        // neighbours per node the method aims for
constexpr double kThreshold = 1e-4;     // weights below this are removed (as in the demo)
constexpr int    kMaxIter   = 200000;
constexpr double kSolverTol = 1e-12;
constexpr double kWeightTol = 1e-6;

struct Demo {
    Dense X;   // n x 2 points
    Dense Z;   // n x n squared euclidean distances
    Eigen::Index n = 0;

    Demo() {
        X = readCsv("demo_X.csv");
        n = X.rows();
        Z.resize(n, n);
        for (Eigen::Index i = 0; i < n; ++i)
            for (Eigen::Index j = 0; j < n; ++j)
                Z(i, j) = (X.row(i) - X.row(j)).squaredNorm();
    }
};

template <class Learner>
void configure(Learner& l) {
    l.setVerbosity(0).setMaxIterations(kMaxIter).setTolerance(kSolverTol);
}

// (row, col, value) triplets, 1-based, as written by the generator
Sparse readTriplets(const std::string& name, Eigen::Index n) {
    const Dense t = readCsv(name);
    std::vector<Eigen::Triplet<double>> trips;
    for (Eigen::Index r = 0; r < t.rows(); ++r)
        trips.emplace_back(static_cast<int>(t(r, 0)) - 1, static_cast<int>(t(r, 1)) - 1, t(r, 2));
    Sparse W(n, n);
    W.setFromTriplets(trips.begin(), trips.end());
    return W;
}

// Compares two sparse matrices: same pattern and values within tol.
void expectSameSparse(const Sparse& got, const Sparse& ref, double tol, const std::string& what) {
    EXPECT_EQ(got.nonZeros(), ref.nonZeros()) << what << ": different number of edges";
    const double diff = (Dense(got) - Dense(ref)).cwiseAbs().maxCoeff();
    EXPECT_LT(diff, tol) << what << ": max |W - W_ref|";
}

// Mask of the demo: pairs closer than sqrt(0.02), without the diagonal.
Sparse distanceMask(const Demo& d, double bound) {
    std::vector<Eigen::Triplet<double>> trips;
    for (Eigen::Index i = 0; i < d.n; ++i)
        for (Eigen::Index j = 0; j < d.n; ++j)
            if (i != j && d.Z(i, j) < bound) trips.emplace_back(static_cast<int>(i), static_cast<int>(j), d.Z(i, j));
    Sparse M(d.n, d.n);
    M.setFromTriplets(trips.begin(), trips.end());
    return M;
}

// Directed kNN: every row holds its k nearest points (itself included, as an explicit 0),
// values are squared distances.
Sparse directedKnnSquared(const Demo& d, int k_with_self) {
    gsp::KnnDistance<double> knn;
    knn.setMetric(gsp::DistanceMetric::L2Distance).setKFixed(k_with_self).setExcludeSelf(false);
    Sparse D = knn.compute(d.X, d.X, /*compute_self=*/false);
    return D.cwiseProduct(D);   // distance -> squared distance, same pattern
}

Sparse withoutDiagonal(const Sparse& A) {
    Sparse R = A;
    R.prune([](int i, int j, double) { return i != j; });
    return R;
}

std::vector<std::set<int>> neighbourSets(const Sparse& A) {
    std::vector<std::set<int>> sets(static_cast<size_t>(A.rows()));
    for (int c = 0; c < A.outerSize(); ++c)
        for (Sparse::InnerIterator it(A, c); it; ++it)
            if (it.row() != it.col()) sets[static_cast<size_t>(it.row())].insert(static_cast<int>(it.col()));
    return sets;
}

} // namespace

// ---------------------------------------------------------------------------
// theta
// ---------------------------------------------------------------------------

TEST(LearningDemoPipeline, ThetaFromDenseZMatchesReference) {
    const Demo d;
    const Dense theta = readCsv("demo_theta.csv");   // theta_dense, theta_sorted

    gsp::GraphLearningLogDegrees<Dense> learner;
    EXPECT_NEAR(learner.calc_theta(d.Z, kK), theta(0, 0), 1e-9 * theta(0, 0));
}

// ---------------------------------------------------------------------------
// 1) dense Z
// ---------------------------------------------------------------------------

TEST(LearningDemoPipeline, DenseSolveMatchesReference) {
    const Demo d;
    const Dense stats = readCsv("demo_stats.csv");   // avg edges/node dense, mask, knn, ...

    gsp::GraphLearningLogDegrees<Dense> learner;
    configure(learner);
    const Dense W = gsp::threshold(learner.autoCompute(d.Z, kK), kThreshold);
    const Sparse Wt = W.sparseView();

    expectSameSparse(Wt, readTriplets("demo_W_dense.csv", d.n), kWeightTol, "dense");
    EXPECT_NEAR(static_cast<double>(Wt.nonZeros()) / static_cast<double>(d.n), stats(0, 0), 1e-12);
}

// ---------------------------------------------------------------------------
// 2) Z restricted to a distance mask (sparse solver)
// ---------------------------------------------------------------------------

TEST(LearningDemoPipeline, MaskedSolveMatchesReference) {
    const Demo d;
    const Dense theta = readCsv("demo_theta.csv");

    gsp::GraphLearningLogDegrees<Sparse> learner;
    configure(learner);
    learner.setAlpha(1.0).setBeta(1.0);
    const Sparse Z = distanceMask(d, 0.02);
    const Sparse W = gsp::threshold(learner.compute(Sparse(Z * theta(0, 0))), kThreshold);

    expectSameSparse(W, readTriplets("demo_W_mask.csv", d.n), kWeightTol, "masked");
}

// ---------------------------------------------------------------------------
// 3) kNN -> symmetrize -> theta from sorted distances -> learn
// ---------------------------------------------------------------------------

TEST(LearningDemoPipeline, KnnNeighboursMatchExactReference) {
    const Demo d;
    const Dense ref = readCsv("demo_knn_idx.csv");   // n x 8, 1-based, self excluded

    const auto sets = neighbourSets(directedKnnSquared(d, 2 * kK + 1));
    ASSERT_EQ(static_cast<Eigen::Index>(sets.size()), d.n);
    int differing = 0;
    for (Eigen::Index i = 0; i < d.n; ++i) {
        std::set<int> expected;
        for (Eigen::Index j = 0; j < ref.cols(); ++j) expected.insert(static_cast<int>(ref(i, j)) - 1);
        if (sets[static_cast<size_t>(i)] != expected) ++differing;
    }
    EXPECT_EQ(differing, 0) << "nodes whose neighbour set differs from the exact reference";
}

TEST(LearningDemoPipeline, ThetaFromSortedKnnDistancesMatchesReference) {
    const Demo d;
    const Dense theta = readCsv("demo_theta.csv");

    const Dense Zsorted = gsp::sortedNeighborValues(directedKnnSquared(d, 2 * kK + 1));
    ASSERT_EQ(Zsorted.cols(), 2 * kK);

    gsp::GraphLearningLogDegrees<Dense> learner;
    EXPECT_NEAR(learner.calc_theta(Zsorted, kK, false, /*is_sorted=*/true), theta(0, 1), 1e-9 * theta(0, 1));
}

TEST(LearningDemoPipeline, KnnSolveMatchesReference) {
    const Demo d;
    const Dense theta = readCsv("demo_theta.csv");
    const Dense stats = readCsv("demo_stats.csv");

    const Sparse directed = directedKnnSquared(d, 2 * kK + 1);
    const Sparse Zsym = gsp::symmetrize(withoutDiagonal(directed), gsp::SymmetrizeMode::Full);
    EXPECT_EQ(Zsym.nonZeros(), static_cast<Eigen::Index>(stats(0, 6)));

    gsp::GraphLearningLogDegrees<Sparse> learner;
    configure(learner);
    learner.setAlpha(1.0).setBeta(1.0);
    const Sparse W = gsp::threshold(learner.compute(Sparse(Zsym * theta(0, 1))), kThreshold);

    expectSameSparse(W, readTriplets("demo_W_knn.csv", d.n), kWeightTol, "knn");
    EXPECT_NEAR(static_cast<double>(W.nonZeros()) / static_cast<double>(d.n), stats(0, 2), 1e-12);
}

// ---------------------------------------------------------------------------
// The method's promise: about k edges per node, and the three variants agree
// ---------------------------------------------------------------------------

TEST(LearningDemoPipeline, AverageDegreeIsAboutKAndVariantsAgree) {
    const Dense stats = readCsv("demo_stats.csv");
    EXPECT_NEAR(stats(0, 0), kK, 0.1);
    EXPECT_NEAR(stats(0, 1), kK, 0.1);
    EXPECT_NEAR(stats(0, 2), kK, 0.1);

    const Sparse dense = readTriplets("demo_W_dense.csv", 256);
    const Sparse mask  = readTriplets("demo_W_mask.csv", 256);
    const Sparse knn   = readTriplets("demo_W_knn.csv", 256);
    EXPECT_LT((Dense(dense) - Dense(mask)).norm() / Dense(dense).norm(), 1e-3);
    EXPECT_LT((Dense(dense) - Dense(knn)).norm() / Dense(dense).norm(), 1e-3);
}

// ---------------------------------------------------------------------------
// KnnDistance self query (compute(X)): the graph it returns must be the union of the directed
// kNN relations, i.e. i~j iff j is among the k nearest of i OR i is among the k nearest of j.
// It must not depend on how the points are numbered.
// ---------------------------------------------------------------------------

TEST(LearningDemoPipeline, KnnSelfQueryIsUnionOfDirectedNeighbours) {
    const Demo d;

    const Sparse directed = directedKnnSquared(d, 2 * kK + 1);
    const Sparse expected = gsp::symmetrize(withoutDiagonal(directed), gsp::SymmetrizeMode::Full);

    gsp::KnnDistance<double> knn;
    knn.setMetric(gsp::DistanceMetric::L2Distance).setKFixed(2 * kK + 1).setExcludeSelf(true).setTriangularOnly(false);
    const Sparse got = knn.compute(d.X);   // distances, not squared
    const Sparse got_sq = got.cwiseProduct(got);

    EXPECT_EQ(got_sq.nonZeros(), expected.nonZeros()) << "edge count differs from the union of directed kNN";
    EXPECT_LT((Dense(got_sq) - Dense(expected)).cwiseAbs().maxCoeff(), 1e-12);
}

TEST(LearningDemoPipeline, KnnSelfQueryDoesNotDependOnPointOrder) {
    const Demo d;

    // reverse the numbering of the points
    Dense Xr(d.n, d.X.cols());
    for (Eigen::Index i = 0; i < d.n; ++i) Xr.row(i) = d.X.row(d.n - 1 - i);

    gsp::KnnDistance<double> knn;
    knn.setMetric(gsp::DistanceMetric::L2Distance).setKFixed(2 * kK + 1).setExcludeSelf(true).setTriangularOnly(false);
    const Dense A  = Dense(knn.compute(d.X));
    const Dense Ar = Dense(knn.compute(Xr));

    // A re-indexed with the reversed numbering must equal Ar
    Dense A_rev(d.n, d.n);
    for (Eigen::Index i = 0; i < d.n; ++i)
        for (Eigen::Index j = 0; j < d.n; ++j) A_rev(i, j) = A(d.n - 1 - i, d.n - 1 - j);

    EXPECT_LT((A_rev - Ar).cwiseAbs().maxCoeff(), 1e-12);
}

TEST(LearningDemoPipeline, KnnSelfQueryOptions) {
    const Demo d;
    const Dense full = Dense(gsp::KnnDistance<double>()
            .setMetric(gsp::DistanceMetric::L2Distance).setKFixed(2 * kK + 1)
            .setExcludeSelf(true).setTriangularOnly(false).compute(d.X));

    // exclude_self = false keeps the diagonal, as explicit zeros, and nothing else changes
    const Sparse with_self = gsp::KnnDistance<double>()
            .setMetric(gsp::DistanceMetric::L2Distance).setKFixed(2 * kK + 1)
            .setExcludeSelf(false).setTriangularOnly(false).compute(d.X);
    int diagonal = 0;
    for (int c = 0; c < with_self.outerSize(); ++c)
        for (Sparse::InnerIterator it(with_self, c); it; ++it)
            if (it.row() == it.col()) { ++diagonal; EXPECT_EQ(it.value(), 0.0); }
    EXPECT_EQ(diagonal, d.n);
    EXPECT_EQ(Dense(with_self), full);

    // triangular_only keeps exactly the upper triangle of the full graph
    const Dense upper = Dense(gsp::KnnDistance<double>()
            .setMetric(gsp::DistanceMetric::L2Distance).setKFixed(2 * kK + 1)
            .setExcludeSelf(true).setTriangularOnly(true).compute(d.X));
    EXPECT_EQ(upper, Dense(full.triangularView<Eigen::StrictlyUpper>()));
}

TEST(LearningDemoPipeline, NanoflannSelfQueryMatchesBruteForce) {
    const Demo d;

    for (bool exclude_self : {true, false}) {
        for (bool triangular : {false, true}) {
            const Dense brute = Dense(gsp::KnnDistance<double>()
                    .setMetric(gsp::DistanceMetric::L2Distance).setKFixed(2 * kK + 1)
                    .setExcludeSelf(exclude_self).setTriangularOnly(triangular).compute(d.X));
            const Dense ann = Dense(gsp::NanoflannAnnDistance<double>()
                    .setMetric(gsp::DistanceMetric::L2Distance).setKFixed(2 * kK + 1)
                    .setExcludeSelf(exclude_self).setTriangularOnly(triangular).compute(d.X));
            EXPECT_LT((brute - ann).cwiseAbs().maxCoeff(), 1e-9)
                << "exclude_self=" << exclude_self << " triangular_only=" << triangular;
        }
    }
}
