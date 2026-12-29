#ifndef LIBGSP_GRAPHLEARNER_H
#define LIBGSP_GRAPHLEARNER_H

#pragma once

// GraphLearner: points -> learned gsp::EdgeGraph (log-degrees model of Kalofolias, or l2-degrees: setL2Degrees).
//
//   gsp::GraphLearner learner;
//   learner.setK(5).setKnn(10);
//   gsp::EdgeGraph g = learner.learn(points);        // g.toSparse(), g.toDense() when a matrix is needed
//
//   dense mode (knn == 0):  squared distances -> theta -> learn -> threshold
//   kNN mode   (knn  > 0):  kNN -> squared distances -> symmetrize -> theta (sorted) -> learn -> threshold
//
// This is the pipeline of GSPBox's gsp_demo_learn_graph_large, with an exact kNN search. It runs on the
// vector of edge weights the solver works on: no n x n matrix is built after the squared distances, and the
// learned weights are moved into the returned EdgeGraph as they are.
//
// The squared distances (dense mode) and the kNN queries (kNN mode) are computed on several threads when the
// problem is big enough (see libgsp/utils/Parallel.h); the result does not depend on the number of threads.

#include "libgsp/EdgeGraph.h"
#include "libgsp/learning/Distance.h"
#include "libgsp/learning/GraphLearningUtils.h"
#include "libgsp/learning/L2Degrees.h"
#include "libgsp/learning/ThetaSelection.h"
#include "libgsp/learning/detail/CostEdges.h"
#include "libgsp/learning/detail/LogDegreesProblem.h"
#include "libgsp/learning/detail/PrimalDualSolver.h"
#include "libgsp/utils/Logging.h"
#include "libgsp/utils/Parallel.h"

#include <Eigen/Dense>
#include <Eigen/Sparse>

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace gsp {

// What the last learn() did.
struct LearnGraphInfo {
    double theta = 0.0;           // scale applied to the squared distances
    int iterations = 0;           // solver iterations
    double seconds = 0.0;         // solver time
    double average_degree = 0.0;  // edges per node of the returned graph
};

namespace detail {

// Squared distances between the rows of X. Row i of the upper triangle is computed (and mirrored) by thread
// i mod k, so threads never write the same entry and the matrix is the same whatever k is.
inline Eigen::MatrixXd squaredDistances(const Eigen::MatrixXd& X) {
    const Eigen::Index n = X.rows();
    Eigen::MatrixXd Z = Eigen::MatrixXd::Zero(n, n);
    // Measured on one core: 10.6 ns per pair for 2 coordinates, 12.9 ns for 8. Half of that is the floor.
    const double pairs = 0.5 * static_cast<double>(n) * static_cast<double>(n - 1);
    const std::size_t k = gsp::utils::threads_for(pairs * (5.0 + 0.25 * static_cast<double>(X.cols())));
    gsp::utils::run_parallel(k, [&](std::size_t t) {
        for (Eigen::Index i = static_cast<Eigen::Index>(t); i < n; i += static_cast<Eigen::Index>(k)) {
            for (Eigen::Index j = i + 1; j < n; ++j) Z(i, j) = Z(j, i) = (X.row(i) - X.row(j)).squaredNorm();
        }
    });
    return Z;
}

} // namespace detail

class GraphLearner {
public:
    // Aimed average number of neighbours per node (the "k" of theta selection). Needs k >= 1.
    GraphLearner& setK(int k) {
        if (k < 1) throw std::invalid_argument("GraphLearner: k must be >= 1");
        k_ = k;
        return *this;
    }
    // 0: use all pairs (dense, O(n^2) memory). > 0: only learn on the symmetrised kNN graph with this many
    // neighbours per node (itself excluded); needs knn >= k + 1. GSPBox uses 2 * k.
    GraphLearner& setKnn(int knn) {
        if (knn < 0) throw std::invalid_argument("GraphLearner: knn must be >= 0");
        knn_ = knn;
        return *this;
    }
    // a > 0: learn the l2-degrees model with this a (see L2Degrees.h) on the plain squared distances; k and theta
    // are not used. 0 (default): the log-degrees model.
    GraphLearner& setL2Degrees(double a) {
        if (!(a >= 0.0) || !std::isfinite(a)) throw std::invalid_argument("GraphLearner: l2 a must be a finite number >= 0");
        l2_a_ = a;
        return *this;
    }
    // Learned weights below this are removed (0 keeps every strictly positive weight).
    GraphLearner& setThreshold(double threshold) {
        if (!(threshold >= 0.0) || !std::isfinite(threshold)) {
            throw std::invalid_argument("GraphLearner: threshold must be a finite number >= 0");
        }
        threshold_ = threshold;
        return *this;
    }
    // Solver settings (GSPBox defaults: 1000 iterations, tolerance 1e-5).
    GraphLearner& setMaxIterations(int max_iterations) {
        if (max_iterations < 1) throw std::invalid_argument("GraphLearner: max_iterations must be >= 1");
        max_iterations_ = max_iterations;
        return *this;
    }
    GraphLearner& setTolerance(double tolerance) {
        if (!(tolerance > 0.0)) throw std::invalid_argument("GraphLearner: tolerance must be > 0");
        tolerance_ = tolerance;
        return *this;
    }
    // 0: silent, 1: summary, 2: every iteration.
    GraphLearner& setVerbosity(int verbosity) {
        verbosity_ = verbosity;
        return *this;
    }

    // Learns an undirected graph whose nodes are the rows of `points`. Points with at most 3 coordinates are
    // stored as the graph's vertex coordinates. Throws std::invalid_argument for data that does not fit the
    // settings (too few points, k or knn too large, NaN) and for duplicate points, whose zero distance makes
    // the problem degenerate.
    gsp::EdgeGraph learn(const Eigen::MatrixXd& points, gsp::LearnGraphInfo* info = nullptr) const {
        namespace ld = learning::detail;
        using SparseD = Eigen::SparseMatrix<double>;
        using Vector = ld::Vec<double>;

        validate(points);
        const Eigen::Index n = points.rows();
        const double thr = threshold_ > 0.0 ? threshold_ : std::numeric_limits<double>::min();

        // 1. the edges and the cost of each: squared distance times theta
        Vector cost;
        gsp::EdgeSet edges;
        double theta = 1.0;  // l2-degrees: the cost is not scaled
        if (knn_ == 0) {
            const Eigen::MatrixXd Z = detail::squaredDistances(points);
            for (Eigen::Index i = 0; i < n; ++i)
                for (Eigen::Index j = i + 1; j < n; ++j)
                    if (Z(i, j) <= 0.0) throw std::invalid_argument("GraphLearner: duplicate points");
            if (l2_a_ == 0.0) {
                theta = learning::selectTheta(Z, k_);
                checkTheta(theta);
            }
            edges = ld::edgesFromCost(Z, cost);
        } else {
            NanoflannAnnDistance<double> ann;
            ann.setMetric(DistanceMetric::L2Distance).setKFixed(knn_ + 1).setExcludeSelf(false);
            const SparseD D = ann.compute(points, points, /*compute_self=*/false);   // directed, itself included
            for (int c = 0; c < D.outerSize(); ++c)
                for (SparseD::InnerIterator it(D, c); it; ++it)
                    if (it.row() != it.col() && !(it.value() > 0.0)) {
                        throw std::invalid_argument("GraphLearner: duplicate points");
                    }
            SparseD Zdir = D.cwiseProduct(D);   // squared distances
            Zdir.prune([](int i, int j, double) { return i != j; });
            if (l2_a_ == 0.0) {
                theta = learning::selectTheta(Zdir, k_);   // rows of the directed kNN matrix
                checkTheta(theta);
            }
            edges = ld::edgesFromCost(symmetrize(Zdir, SymmetrizeMode::Full), cost);
        }
        cost *= theta;

        // 2. solve
        gsp::logging::Logger logger = gsp::logging::getLogger("GraphLearner");
        ld::SolverOptions options;
        options.max_iterations = max_iterations_;
        options.tolerance = tolerance_;
        Vector w;
        int iterations = 0;
        bool converged = false;
        const auto start = std::chrono::steady_clock::now();
        if (l2_a_ > 0.0) {
            auto result = learning::learnL2Degrees<double>(edges, cost, l2_a_, options);
            w = std::move(result.w);
            iterations = result.iterations;
            converged = result.converged;
        } else {
            // alpha = beta = 1: theta is derived for them
            const ld::LogDegreesProblem<double> problem(edges, cost, 1.0, 1.0, std::numeric_limits<double>::infinity(), nullptr, 0.0);
            auto result = ld::solvePrimalDual(problem, Vector(Vector::Zero(edges.size())), options, [&](const ld::IterationInfo& it) {
                if (verbosity_ > 1) {
                    GSP_LOG(logger, info) << "Iter " << it.iteration << ": Primal "
                                          << httpp::logging::sformat("%.6e", it.rel_primal) << ", Dual "
                                          << httpp::logging::sformat("%.6e", it.rel_dual);
                }
            });
            w = std::move(result.w);
            iterations = result.iterations;
            converged = result.converged;
        }
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        if (verbosity_ > 0) {
            if (converged) GSP_LOG(logger, info) << "Converged at iteration " << (iterations - 1);
            GSP_LOG(logger, info) << "Finished. Time: " << httpp::logging::sformat("%.3f", seconds) << "s";
        }

        // 3. keep the edges of weight >= thr. An edge joins i < j, so there are no self-loops, and the weights are
        //    one per undirected edge, so there is nothing to symmetrize.
        std::vector<int> rows, cols;
        std::vector<double> weights;
        for (Eigen::Index e = 0; e < edges.size(); ++e) {
            if (!(w[e] >= thr)) continue;
            rows.push_back(edges.row(e));
            cols.push_back(edges.col(e));
            weights.push_back(w[e]);
        }
        const std::size_t kept = weights.size();
        gsp::EdgeGraph graph(gsp::EdgeSet(n, std::move(rows), std::move(cols)), std::move(weights));

        if (points.cols() <= 3) {
            Eigen::MatrixXd coords = Eigen::MatrixXd::Zero(n, 3);
            coords.leftCols(points.cols()) = points;
            graph.setCoords(coords);
        }
        if (info != nullptr) {
            info->theta = theta;
            info->iterations = iterations;
            info->seconds = seconds;
            info->average_degree = 2.0 * static_cast<double>(kept) / static_cast<double>(n);
        }
        return graph;
    }

private:
    void validate(const Eigen::MatrixXd& points) const {
        const Eigen::Index n = points.rows();
        if (n < 3) throw std::invalid_argument("GraphLearner: at least 3 points are needed");
        if (points.cols() < 1) throw std::invalid_argument("GraphLearner: points must have at least one column");
        if (!points.allFinite()) throw std::invalid_argument("GraphLearner: points contain NaN or Inf");
        const bool uses_k = l2_a_ == 0.0;
        if (knn_ == 0) {
            if (uses_k && k_ > n - 2) throw std::invalid_argument("GraphLearner: k must be <= n - 2");
        } else {
            if (uses_k && knn_ < k_ + 1) throw std::invalid_argument("GraphLearner: knn must be >= k + 1");
            if (knn_ > n - 1) throw std::invalid_argument("GraphLearner: knn must be <= n - 1");
        }
    }

    static void checkTheta(double theta) {
        if (!std::isfinite(theta) || theta <= 0.0) {
            throw std::runtime_error("GraphLearner: could not choose theta (k too large for the data?)");
        }
    }

    double l2_a_ = 0.0;
    int k_ = 5;
    int knn_ = 0;
    double threshold_ = 1e-4;
    int max_iterations_ = 1000;
    double tolerance_ = 1e-5;
    int verbosity_ = 0;
};

} // namespace gsp

#endif // LIBGSP_GRAPHLEARNER_H
