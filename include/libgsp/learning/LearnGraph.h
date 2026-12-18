#ifndef LIBGSP_LEARNGRAPH_H
#define LIBGSP_LEARNGRAPH_H

#pragma once

// learnGraph(): points -> learned gsp::Graph (log-degrees model of Kalofolias).
//
//   dense mode (knn == 0):  squared distances -> theta -> learn -> symmetrize -> threshold
//   kNN mode   (knn  > 0):  kNN -> squared distances -> symmetrize -> theta (sorted) -> learn
//                           -> symmetrize -> threshold
//
// This is the pipeline of GSPBox's gsp_demo_learn_graph_large, with an exact kNN search.

#include "libgsp/Graph.h"
#include "libgsp/learning/Distance.h"
#include "libgsp/learning/GraphLearningLogDegrees.h"
#include "libgsp/learning/GraphLearningUtils.h"

#include <Eigen/Dense>
#include <Eigen/Sparse>

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace gsp {

struct LearnGraphOptions {
    // Aimed average number of neighbours per node (the "k" of theta selection). Needs k >= 1.
    int k = 5;
    // 0: use all pairs (dense, O(n^2) memory). > 0: only learn on the symmetrised kNN graph with
    // this many neighbours per node (itself excluded); needs knn >= k + 1. GSPBox uses 2*k.
    int knn = 0;
    // Learned weights below this are removed (0 keeps every strictly positive weight).
    double threshold = 1e-4;
    // Solver settings (GSPBox defaults).
    int max_iterations = 1000;
    double tolerance = 1e-5;
    int verbosity = 0;
};

struct LearnGraphInfo {
    double theta = 0.0;           // scale applied to the squared distances
    int iterations = 0;           // solver iterations
    double seconds = 0.0;         // solver time
    double average_degree = 0.0;  // edges per node of the returned graph
};

namespace detail {

inline void validateLearnGraphInput(const Eigen::MatrixXd& points, const LearnGraphOptions& o) {
    const Eigen::Index n = points.rows();
    if (n < 3) throw std::invalid_argument("learnGraph: at least 3 points are needed");
    if (points.cols() < 1) throw std::invalid_argument("learnGraph: points must have at least one column");
    if (!points.allFinite()) throw std::invalid_argument("learnGraph: points contain NaN or Inf");
    if (o.k < 1) throw std::invalid_argument("learnGraph: k must be >= 1");
    if (!(o.threshold >= 0.0) || !std::isfinite(o.threshold)) {
        throw std::invalid_argument("learnGraph: threshold must be a finite number >= 0");
    }
    if (o.max_iterations < 1) throw std::invalid_argument("learnGraph: max_iterations must be >= 1");
    if (!(o.tolerance > 0.0)) throw std::invalid_argument("learnGraph: tolerance must be > 0");
    if (o.knn < 0) throw std::invalid_argument("learnGraph: knn must be >= 0");
    if (o.knn == 0) {
        if (o.k > n - 2) throw std::invalid_argument("learnGraph: k must be <= n - 2");
    } else {
        if (o.knn < o.k + 1) throw std::invalid_argument("learnGraph: knn must be >= k + 1");
        if (o.knn > n - 1) throw std::invalid_argument("learnGraph: knn must be <= n - 1");
    }
}

inline Eigen::MatrixXd squaredDistances(const Eigen::MatrixXd& X) {
    const Eigen::Index n = X.rows();
    Eigen::MatrixXd Z = Eigen::MatrixXd::Zero(n, n);
    for (Eigen::Index i = 0; i < n; ++i) {
        for (Eigen::Index j = i + 1; j < n; ++j) {
            Z(i, j) = Z(j, i) = (X.row(i) - X.row(j)).squaredNorm();
        }
    }
    return Z;
}

template <class Learner>
void configureLearner(Learner& l, const LearnGraphOptions& o) {
    l.setAlpha(1.0).setBeta(1.0);   // theta is derived for alpha = beta = 1
    l.setVerbosity(o.verbosity).setMaxIterations(o.max_iterations).setTolerance(o.tolerance);
}

inline void checkTheta(double theta) {
    if (!std::isfinite(theta) || theta <= 0.0) {
        throw std::runtime_error("learnGraph: could not choose theta (k too large for the data?)");
    }
}

} // namespace detail

// Learns an undirected graph whose nodes are the rows of `points`.
//   Matrix: weight matrix type of the returned graph (gsp::sparsematrix or gsp::densematrix).
// Points with at most 3 coordinates are stored as the graph's vertex coordinates.
// Throws std::invalid_argument for invalid options or data (including duplicate points, whose
// zero distance makes the problem degenerate).
template <class Matrix = gsp::sparsematrix>
Graph<Matrix> learnGraph(const Eigen::MatrixXd& points,
                         const LearnGraphOptions& options = LearnGraphOptions(),
                         LearnGraphInfo* info = nullptr) {
    using SparseD = Eigen::SparseMatrix<double>;
    detail::validateLearnGraphInput(points, options);
    const Eigen::Index n = points.rows();
    const double thr = options.threshold > 0.0 ? options.threshold : std::numeric_limits<double>::min();

    SparseD W;
    double theta = 0.0;
    int iterations = 0;
    double seconds = 0.0;

    if (options.knn == 0) {
        const Eigen::MatrixXd Z = detail::squaredDistances(points);
        for (Eigen::Index i = 0; i < n; ++i)
            for (Eigen::Index j = i + 1; j < n; ++j)
                if (Z(i, j) <= 0.0) throw std::invalid_argument("learnGraph: duplicate points");

        GraphLearningLogDegrees<Eigen::MatrixXd> learner;
        detail::configureLearner(learner, options);
        theta = learner.calc_theta(Z, options.k);
        detail::checkTheta(theta);

        Eigen::MatrixXd Wd = learner.compute(Eigen::MatrixXd(Z * theta));
        iterations = learner.getStats().iterations;
        seconds = learner.getStats().time;

        Wd = threshold(symmetrize(Wd, SymmetrizeMode::Average), thr);
        Wd.diagonal().setZero();
        W = Wd.sparseView();
    } else {
        NanoflannAnnDistance<double> ann;
        ann.setMetric(DistanceMetric::L2Distance).setKFixed(options.knn + 1).setExcludeSelf(false);
        const SparseD D = ann.compute(points, points, /*compute_self=*/false);   // directed, itself included

        for (int c = 0; c < D.outerSize(); ++c)
            for (SparseD::InnerIterator it(D, c); it; ++it)
                if (it.row() != it.col() && !(it.value() > 0.0)) {
                    throw std::invalid_argument("learnGraph: duplicate points");
                }

        const SparseD D2 = D.cwiseProduct(D);                                    // squared distances
        SparseD Zdir = D2;
        Zdir.prune([](int i, int j, double) { return i != j; });
        const Eigen::MatrixXd Zsorted = sortedNeighborValues(D2);

        GraphLearningLogDegrees<SparseD> learner;
        detail::configureLearner(learner, options);
        // calc_theta does not use the learner's state; Z_sorted is dense whatever the solver's type
        theta = GraphLearningLogDegrees<Eigen::MatrixXd>().calc_theta(Zsorted, options.k, false, /*is_sorted=*/true);
        detail::checkTheta(theta);

        const SparseD Zsym = symmetrize(Zdir, SymmetrizeMode::Full);
        SparseD Wl = learner.compute(SparseD(Zsym * theta));
        iterations = learner.getStats().iterations;
        seconds = learner.getStats().time;

        W = threshold(symmetrize(Wl, SymmetrizeMode::Average), thr);
    }
    W.prune([](int i, int j, double) { return i != j; });   // no self loops, whatever the solver left

    Graph<Matrix> graph(static_cast<uint32_t>(n), /*is_directed=*/false);
    Matrix w;
    if constexpr (gsp::types::is_eigen_sparse<Matrix>::value) {
        w = Matrix(W.template cast<typename Matrix::Scalar>());
    } else {
        w = Eigen::MatrixXd(W).template cast<typename Matrix::Scalar>();
    }
    graph.setWeights(w, /*is_directed=*/false);

    if (points.cols() <= 3) {
        Eigen::MatrixXd coords = Eigen::MatrixXd::Zero(n, 3);
        coords.leftCols(points.cols()) = points;
        graph.setCoords(coords);
    }

    if (info != nullptr) {
        info->theta = theta;
        info->iterations = iterations;
        info->seconds = seconds;
        info->average_degree = static_cast<double>(W.nonZeros()) / static_cast<double>(n);
    }
    return graph;
}

} // namespace gsp

#endif // LIBGSP_LEARNGRAPH_H
