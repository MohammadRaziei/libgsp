#ifndef LIBGSP_LEARNING_L2DEGREES_H
#define LIBGSP_LEARNING_L2DEGREES_H

#pragma once

// The l2-degrees graph-learning model (GSPBox's gsp_learn_graph_l2_degrees; Dong et al.):
//
//     min_w   2 z'w + a (||w||^2 + ||S w||^2 / 2) [+ c ||w - w0||^2]
//     s.t.    2 sum(w) = n,   0 <= w <= max_weight
//
// over the edge weights w (see EdgeSet). It is not a `Problem` of PrimalDualSolver: the dual variable is one
// number (the constraint) instead of one per node, and the gradient needs the degrees of its argument.
//
// ponytail: single-threaded. Make it go over the edges in blocks, as PrimalDualSolver does, if large graphs need it.

#include "libgsp/EdgeSet.h"
#include "libgsp/learning/detail/PrimalDualSolver.h"  // SolverOptions

#include <Eigen/Dense>

#include <cmath>
#include <limits>
#include <stdexcept>

namespace gsp {
namespace learning {

template <class Scalar>
struct L2DegreesResult {
    gsp::EdgeSet::Vector<Scalar> w;  // edge weights; like GSPBox's, not clipped: tiny negatives can remain
    int iterations = 0;
    bool converged = false;
};

// `cost` is z (one per edge), `prior` is w0 (nullptr: no prior) with weight `prior_c`.
// Of `options`, max_iterations, tolerance and step_size are used.
template <class Scalar>
L2DegreesResult<Scalar> learnL2Degrees(const gsp::EdgeSet& edges, const gsp::EdgeSet::Vector<Scalar>& cost, Scalar a,
                                       const detail::SolverOptions& options = {},
                                       const gsp::EdgeSet::Vector<Scalar>* prior = nullptr, Scalar prior_c = 0,
                                       Scalar max_weight = std::numeric_limits<Scalar>::infinity()) {
    using Vector = gsp::EdgeSet::Vector<Scalar>;
    const Eigen::Index m = edges.size();
    const Scalar n = static_cast<Scalar>(edges.nodes());
    edges.operatorNormBound();  // throws for self-loops and directed sets

    if (cost.size() != m || !cost.allFinite()) throw std::invalid_argument("learnL2Degrees: one finite cost per edge");
    if (!(a > 0) || !std::isfinite(a)) throw std::invalid_argument("learnL2Degrees: a must be > 0");
    if (prior != nullptr && (prior->size() != m || !prior->allFinite() || !(prior_c >= 0) || !std::isfinite(prior_c))) {
        throw std::invalid_argument("learnL2Degrees: the prior needs one finite weight per edge and c >= 0");
    }
    if (m == 0 || !(max_weight > 0) || !(2 * max_weight * static_cast<Scalar>(m) >= n)) {
        throw std::invalid_argument("learnL2Degrees: no weights satisfy 2 sum(w) = n with these edges and max_weight");
    }

    const Scalar c = prior != nullptr ? prior_c : Scalar(0);
    const Scalar lipschitz = 2 * a * n + 2 * c;
    const Scalar norm_k = 2 * std::sqrt(static_cast<Scalar>(m));
    const Scalar gamma = static_cast<Scalar>(options.step_size) / (lipschitz + norm_k);

    Vector degrees, spread;
    // out = grad h(x) = a (2 x + S'S x) [+ 2 c (x - w0)]
    const auto gradient = [&](const Vector& x, Vector& out) {
        edges.degrees(x, degrees);
        edges.spread(degrees, spread);
        out = a * (2 * x + spread);
        if (prior != nullptr) out += 2 * c * (x - *prior);
    };
    const auto prox = [&](Vector& x) { x = (x - 2 * gamma * cost).cwiseMax(Scalar(0)).cwiseMin(max_weight); };

    L2DegreesResult<Scalar> result;
    Vector w = Vector::Zero(m), grad, Y, P, Q;
    Scalar v = 0;  // dual of the constraint: K w = 2 sum(w)
    for (int iter = 0; iter < options.max_iterations; ++iter) {
        gradient(w, grad);
        Y = w - gamma * (grad.array() + 2 * v).matrix();
        const Scalar y = v + gamma * 2 * w.sum();
        P = Y;
        prox(P);
        const Scalar p = y - gamma * n;
        gradient(P, grad);
        Q = P - gamma * (grad.array() + 2 * p).matrix();
        const Scalar q = p + gamma * 2 * P.sum();

        const Scalar rel_primal = (Q - Y).norm() / (w.norm() + Scalar(1e-10));
        const Scalar rel_dual = std::abs(q - y) / (std::abs(v) + Scalar(1e-10));
        w += Q - Y;
        v += q - y;
        result.iterations = iter + 1;
        if (rel_primal < options.tolerance && rel_dual < options.tolerance) {
            result.converged = true;
            break;
        }
    }
    result.w = std::move(w);
    return result;
}

} // namespace learning
} // namespace gsp

#endif // LIBGSP_LEARNING_L2DEGREES_H
