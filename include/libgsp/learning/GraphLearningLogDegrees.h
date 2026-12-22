// // Created by mohammad on 3/12/26.
//

#ifndef LIBGSP_GRAPHLEARNINGLOGDEGREES_H
#define LIBGSP_GRAPHLEARNINGLOGDEGREES_H

#pragma once

// GraphLearningLogDegrees: learns a graph from a matrix of squared distances with the log-degrees
// model of Kalofolias (port of GSPBox's gsp_learn_graph_log_degrees).
//
// This class is the public facade. The work is split in independent parts:
//   detail/CostEdges.h           cost matrix <-> edge vector (the incidence operator is gsp::EdgeTopology)
//   detail/LogDegreesProblem.h   the model (gradient and proximal operators)
//   detail/PrimalDualSolver.h    the algorithm (forward-backward-forward splitting)
//   ThetaSelection.h             choice of the scale theta for a target number of neighbours
// The solver works on the vector of edge weights, never on n x n matrices, so dense and sparse
// inputs share one code path.

#include "libgsp/utils/Matrix.h"
#include "libgsp/utils/Logging.h"
#include "libgsp/learning/ThetaSelection.h"
#include "libgsp/learning/detail/CostEdges.h"
#include "libgsp/learning/detail/LogDegreesProblem.h"
#include "libgsp/learning/detail/PrimalDualSolver.h"

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <vector>
#include <cmath>
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <type_traits>


namespace gsp {

    template<typename MatrixType>
    class GraphLearningLogDegrees {
    public:
        using Scalar = typename std::decay_t<MatrixType>::Scalar;
        using Index = typename std::decay_t<MatrixType>::Index;

        // Optimization statistics.
        // `iterations` and `time` are always filled. The per-iteration vectors below are only
        // filled when setRecordStats(true) was called (they cost one extra pass over the weights
        // per iteration). Definitions follow GSPBox (gsp_learn_graph_log_degrees), evaluated on the
        // iterate at the start of each iteration, with w the vector of edge weights (upper triangle):
        //   f_eval        = 2 z'w                          (= sum_ij Z_ij W_ij)
        //   g_eval        = -alpha * sum_i log(d_i),       d = W * 1
        //   h_eval        = beta*||w||^2 [+ c*||w - w0||^2]
        //   total_eval    = f + g + h
        //   pos_violation = -sum(min(0, w))
        struct Stats {
            std::vector<double> f_eval;
            std::vector<double> g_eval;
            std::vector<double> h_eval;
            std::vector<double> total_eval;
            std::vector<double> pos_violation;
            double time = 0.0;
            int iterations = 0;
        };

        // Result of theta_bounds(): theta is the value used to scale Z, [theta_min, theta_max]
        // are the bounds it is derived from (see gsp_compute_graph_learning_theta).
        using ThetaBounds = learning::ThetaBounds;

        GraphLearningLogDegrees() = default;

        // Setters for parameters. They throw std::invalid_argument for values the model cannot use.
        GraphLearningLogDegrees& setAlpha(Scalar a);          // > 0
        GraphLearningLogDegrees& setBeta(Scalar b);           // >= 0
        GraphLearningLogDegrees& setMaxIterations(int max_it);// >= 1
        GraphLearningLogDegrees& setTolerance(Scalar tol);    // > 0
        GraphLearningLogDegrees& setStepSize(Scalar step);    // in (0, 1]
        GraphLearningLogDegrees& setVerbosity(int verb);
        GraphLearningLogDegrees& setMaxWeight(Scalar max_w);  // > 0 (inf: unbounded)

        // Record per-iteration f/g/h/total/pos_violation in Stats (default: off).
        GraphLearningLogDegrees& setRecordStats(bool enable);

        // Initial weights (same type and size as Z). Read on the edges of Z.
        GraphLearningLogDegrees& setInitialW(const MatrixType &W_init);

        // Prior W0 and its weight c >= 0: adds c ||w - w0||^2 to the objective.
        GraphLearningLogDegrees& setPrior(const MatrixType &W0, Scalar c);

        // Learns the weights of the graph whose possible edges, with their costs, are given by the
        // symmetric matrix Z (squared distances, usually scaled by theta):
        //   dense Z : every pair is a possible edge
        //   sparse Z: the stored off-diagonal entries are the possible edges (the diagonal is
        //             ignored; a pair stored in one triangle only counts)
        // The result has the type of Z and is exactly symmetric with a zero diagonal. For sparse Z
        // its pattern is the set of possible edges. Throws std::invalid_argument if Z is not
        // square, not symmetric or contains NaN.
        MatrixType compute(const MatrixType &Z);

        // GSPBox recipe: theta = calc_theta(Z, k); W = compute(theta * Z) with alpha = beta = 1.
        // The theta bounds are derived for alpha = beta = 1 (the neighbour count depends only on
        // theta / sqrt(alpha*beta)), so for this call alpha and beta are forced to 1 and the values
        // configured on this object are restored afterwards. Other settings (prior, max weight,
        // tolerance, ...) are honoured. For other alpha/beta call compute() with a scaled Z.
        MatrixType autoCompute(const MatrixType &Z_input, int k);

        // Get statistics
        Stats getStats() const { return stats_; }

        // Proximal operator of -sum(log(.)): element-wise (x + sqrt(x^2 + 4*gamma)) / 2.
        // Works on any dense matrix/vector expression.
        template<typename Derived>
        static typename Derived::PlainObject prox_sum_log(const Eigen::MatrixBase<Derived> &X, Scalar gamma) {
            return learning::detail::proxSumLog(X.array(), gamma).matrix();
        }

        // Scale factor theta for Z such that each node ends up with about k neighbours
        // (gsp_compute_graph_learning_theta). Throws std::invalid_argument if k < 1 or if k is
        // larger than the number of neighbours available in every row. See ThetaSelection.h, whose
        // free functions (learning::selectTheta, learning::thetaBounds) do not need a learner.
        double calc_theta(const MatrixType& Z_input, int k, bool geom_mean = false, bool is_sorted = false) const {
            return learning::selectTheta(Z_input, k, geom_mean, is_sorted);
        }
        ThetaBounds theta_bounds(const MatrixType& Z_input, int k, bool geom_mean = false, bool is_sorted = false) const {
            return learning::thetaBounds(Z_input, k, geom_mean, is_sorted);
        }

    private:
        gsp::logging::Logger logger_ = gsp::logging::getLogger("GraphLearningLogDegrees");

        // Parameters (GSPBox defaults)
        Scalar alpha_ = 1.0;
        Scalar beta_ = 1.0;
        int maxit_ = 1000;
        Scalar tol_ = 1e-5;
        Scalar step_size_ = 0.5;
        int verbosity_ = 1;
        Scalar max_w_ = std::numeric_limits<Scalar>::infinity();
        bool record_stats_ = false;

        // Prior parameters
        bool has_prior_ = false;
        Scalar prior_c_ = 0.0;
        MatrixType W0_;

        // Initial point
        bool has_init_ = false;
        MatrixType W_init_;

        Stats stats_;
    };

    // -----------------------------------------------------------------------------
    // Implementation
    // -----------------------------------------------------------------------------

    template<typename MatrixType>
    GraphLearningLogDegrees<MatrixType>& GraphLearningLogDegrees<MatrixType>::setAlpha(Scalar a) {
        if (!(a > 0)) throw std::invalid_argument("GraphLearningLogDegrees: alpha must be > 0");
        alpha_ = a;
        return *this;
    }

    template<typename MatrixType>
    GraphLearningLogDegrees<MatrixType>& GraphLearningLogDegrees<MatrixType>::setBeta(Scalar b) {
        if (!(b >= 0)) throw std::invalid_argument("GraphLearningLogDegrees: beta must be >= 0");
        beta_ = b;
        return *this;
    }

    template<typename MatrixType>
    GraphLearningLogDegrees<MatrixType>& GraphLearningLogDegrees<MatrixType>::setMaxIterations(int max_it) {
        if (max_it < 1) throw std::invalid_argument("GraphLearningLogDegrees: max iterations must be >= 1");
        maxit_ = max_it;
        return *this;
    }

    template<typename MatrixType>
    GraphLearningLogDegrees<MatrixType>& GraphLearningLogDegrees<MatrixType>::setTolerance(Scalar tol) {
        if (!(tol > 0)) throw std::invalid_argument("GraphLearningLogDegrees: tolerance must be > 0");
        tol_ = tol;
        return *this;
    }

    template<typename MatrixType>
    GraphLearningLogDegrees<MatrixType>& GraphLearningLogDegrees<MatrixType>::setStepSize(Scalar step) {
        if (!(step > 0 && step <= 1)) throw std::invalid_argument("GraphLearningLogDegrees: step size must be in (0, 1]");
        step_size_ = step;
        return *this;
    }

    template<typename MatrixType>
    GraphLearningLogDegrees<MatrixType>& GraphLearningLogDegrees<MatrixType>::setVerbosity(int verb) {
        verbosity_ = verb;
        return *this;
    }

    template<typename MatrixType>
    GraphLearningLogDegrees<MatrixType>& GraphLearningLogDegrees<MatrixType>::setMaxWeight(Scalar max_w) {
        if (!(max_w > 0)) throw std::invalid_argument("GraphLearningLogDegrees: max weight must be > 0");
        max_w_ = max_w;
        return *this;
    }

    template<typename MatrixType>
    GraphLearningLogDegrees<MatrixType>& GraphLearningLogDegrees<MatrixType>::setRecordStats(bool enable) {
        record_stats_ = enable;
        return *this;
    }

    template<typename MatrixType>
    GraphLearningLogDegrees<MatrixType>& GraphLearningLogDegrees<MatrixType>::setInitialW(const MatrixType &W_init) {
        W_init_ = W_init;
        has_init_ = true;
        return *this;
    }

    template<typename MatrixType>
    GraphLearningLogDegrees<MatrixType>& GraphLearningLogDegrees<MatrixType>::setPrior(const MatrixType &W0, Scalar c) {
        if (!(c >= 0)) throw std::invalid_argument("GraphLearningLogDegrees: prior weight must be >= 0");
        W0_ = W0;
        prior_c_ = c;
        has_prior_ = true;
        return *this;
    }

    template<typename MatrixType>
    MatrixType GraphLearningLogDegrees<MatrixType>::compute(const MatrixType &Z_input) {
        namespace ld = learning::detail;
        using Vector = ld::Vec<Scalar>;

        // 1. matrix -> edge vector
        Vector cost;
        const gsp::EdgeTopology edges = ld::edgesFromCost(Z_input, cost);
        const Vector w_prior = has_prior_ ? ld::gatherOnEdges<Scalar>(edges, W0_) : Vector();
        Vector w_start = has_init_ ? ld::gatherOnEdges<Scalar>(edges, W_init_) : Vector(Vector::Zero(edges.size()));

        stats_ = Stats();
        if (verbosity_ > 1) {
            GSP_LOG(logger_, info) << "Starting optimization... Nodes: " << edges.nodes() << ", edges: " << edges.size();
        }
        if (edges.size() == 0) {   // nothing to learn
            return ld::matrixFromEdges<MatrixType>(edges, w_start);
        }

        // 2. solve
        const ld::LogDegreesProblem<Scalar> problem(edges, cost, alpha_, beta_, max_w_,
                                                    has_prior_ ? &w_prior : nullptr, prior_c_);
        ld::SolverOptions options;
        options.max_iterations = maxit_;
        options.tolerance = static_cast<double>(tol_);
        options.step_size = static_cast<double>(step_size_);
        options.record_objective = record_stats_;

        auto result = ld::solvePrimalDual(problem, std::move(w_start), options, [this](const ld::IterationInfo& it) {
            if (verbosity_ > 1) {
                GSP_LOG(logger_, info) << "Iter " << it.iteration << ": Primal "
                                       << httpp::logging::sformat("%.6e", it.rel_primal) << ", Dual "
                                       << httpp::logging::sformat("%.6e", it.rel_dual);
            }
        });

        // 3. statistics and logging
        stats_.iterations = result.iterations;
        stats_.time = result.seconds;
        for (const auto& t : result.history) {
            stats_.f_eval.push_back(t.f);
            stats_.g_eval.push_back(t.g);
            stats_.h_eval.push_back(t.h);
            stats_.total_eval.push_back(t.f + t.g + t.h);
            stats_.pos_violation.push_back(t.pos_violation);
        }
        if (verbosity_ > 0) {
            if (result.converged) {
                GSP_LOG(logger_, info) << "Converged at iteration " << (result.iterations - 1);
            }
            GSP_LOG(logger_, info) << "Finished. Time: " << httpp::logging::sformat("%.3f", stats_.time) << "s";
        }

        // 4. edge vector -> matrix
        return ld::matrixFromEdges<MatrixType>(edges, result.w);
    }

    template<typename MatrixType>
    MatrixType GraphLearningLogDegrees<MatrixType>::autoCompute(const MatrixType &Z_input, int k) {
        const double theta = calc_theta(Z_input, k);

        // alpha = beta = 1 for this call only; the caller's values are restored on every exit path.
        struct Restore {
            Scalar& a; Scalar& b; Scalar saved_a; Scalar saved_b;
            ~Restore() { a = saved_a; b = saved_b; }
        } restore{alpha_, beta_, alpha_, beta_};
        alpha_ = Scalar(1);
        beta_  = Scalar(1);

        return compute(Z_input * theta);
    }

} // namespace gsp

#endif //LIBGSP_GRAPHLEARNINGLOGDEGREES_H
