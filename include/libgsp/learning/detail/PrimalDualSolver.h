#ifndef LIBGSP_LEARNING_DETAIL_PRIMALDUALSOLVER_H
#define LIBGSP_LEARNING_DETAIL_PRIMALDUALSOLVER_H

#pragma once

// Forward-backward-forward primal-dual splitting (Komodakis & Pesquet, "Playing with duality")
// for   min_w  f(w) + g(K w) + h(w)   with h smooth, as used by GSPBox for graph learning.
//
// The solver is the ALGORITHM only: it knows nothing about graphs, matrices or logging. The model
// is a `Problem` (see LogDegreesProblem for the interface); progress is reported through an
// optional observer, called as observer(IterationInfo).

#include "libgsp/EdgeSet.h"
#include "libgsp/learning/detail/Segments.h"

#include <Eigen/Dense>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <vector>

namespace gsp {
namespace learning {
namespace detail {

struct SolverOptions {
    int max_iterations = 1000;
    double tolerance = 1e-5;       // on the relative change of the primal and of the dual variable
    double step_size = 0.5;        // in (0, 1]: fraction of the largest admissible step
    bool record_objective = false; // keep problem.evaluate() of every iterate
};

struct IterationInfo {
    int iteration = 0;
    double rel_primal = 0.0;
    double rel_dual = 0.0;
};

// ||a - b|| (||a|| if b is null) over fixed-size blocks, so the sum, and with it the iteration at which the
// solver stops, is the same for every number of threads.
template <class Vector>
typename Vector::Scalar blockNorm(const Vector& a, const Vector* b = nullptr) {
    using Scalar = typename Vector::Scalar;
    constexpr Eigen::Index block = 4096;
    std::vector<Scalar> sums(static_cast<std::size_t>((a.size() + block - 1) / block));
    gsp::utils::parallel_for(sums.size(), 0.5 * block, [&](std::size_t first, std::size_t last) {
        for (std::size_t k = first; k < last; ++k) {
            const Eigen::Index i = static_cast<Eigen::Index>(k) * block, n = std::min(block, a.size() - i);
            sums[k] = b ? (a.segment(i, n) - b->segment(i, n)).squaredNorm() : a.segment(i, n).squaredNorm();
        }
    });
    Scalar total = 0;
    for (const Scalar s : sums) total += s;
    return std::sqrt(total);
}

struct NoObserver {
    void operator()(const IterationInfo&) const {}
};

template <class Problem>
struct SolverResult {
    using Scalar = typename Problem::Scalar;
    gsp::EdgeSet::Vector<Scalar> w;                              // primal solution (edge weights)
    gsp::EdgeSet::Vector<Scalar> v;                              // dual variable (one entry per node)
    int iterations = 0;
    bool converged = false;
    double seconds = 0.0;
    std::vector<typename Problem::Terms> history;   // objective at the start of each iteration
};

template <class Problem, class Observer = NoObserver>
SolverResult<Problem> solvePrimalDual(const Problem& problem, gsp::EdgeSet::Vector<typename Problem::Scalar> w,
                                      const SolverOptions& options, Observer&& observer = Observer()) {
    using Scalar = typename Problem::Scalar;
    using Vector = gsp::EdgeSet::Vector<Scalar>;
    const auto start = std::chrono::steady_clock::now();

    // The step must satisfy gamma < 1 / mu, mu = Lipschitz(grad h) + ||K||. GSPBox maps
    // step_size in [0,1] onto [eps, (1 - eps)/mu] with eps = 0, hence gamma = step_size / mu.
    const Scalar mu = problem.lipschitzH() + problem.normK();
    const Scalar gamma = static_cast<Scalar>(options.step_size) / mu;

    SolverResult<Problem> result;
    Vector v, Y, P, Q, tmp;                     // per-edge workspace, allocated once
    Vector y, p, q, Kw, KP;                     // per-node workspace
    problem.applyK(w, v);                       // dual variable starts at the degrees of w

    if (options.record_objective) {
        result.history.reserve(static_cast<size_t>(std::min(options.max_iterations, 4096)));
    }

    for (int iter = 0; iter < options.max_iterations; ++iter) {
        // primal-dual step at w, v
        problem.gradH(w, tmp);
        problem.applyKt(v, Y);
        forSegments(Y.size(), 0.5, [&](Eigen::Index b, Eigen::Index n) {   // Y = w - gamma (grad h(w) + K' v)
            Y.segment(b, n) = w.segment(b, n) - gamma * (tmp.segment(b, n) + Y.segment(b, n));
        });
        problem.applyK(w, Kw);
        y = v + gamma * Kw;                     // y = v + gamma K w

        problem.proxF(Y, gamma, P);             // P = prox_{gamma f}(Y)
        problem.proxGStar(y, gamma, p);         // p = prox_{gamma g*}(y)

        // correction step at P, p
        problem.gradH(P, tmp);
        problem.applyKt(p, Q);
        forSegments(Q.size(), 0.5, [&](Eigen::Index b, Eigen::Index n) {   // Q = P - gamma (grad h(P) + K' p)
            Q.segment(b, n) = P.segment(b, n) - gamma * (tmp.segment(b, n) + Q.segment(b, n));
        });
        problem.applyK(P, KP);
        q = p + gamma * KP;                     // q = p + gamma K P

        const double rel_primal = static_cast<double>(blockNorm(Q, &Y) / (blockNorm(w) + Scalar(1e-10)));
        const double rel_dual = static_cast<double>((q - y).norm() / (v.norm() + Scalar(1e-10)));

        if (options.record_objective) result.history.push_back(problem.evaluate(w, Kw));

        forSegments(w.size(), 0.5, [&](Eigen::Index b, Eigen::Index n) { w.segment(b, n) += Q.segment(b, n) - Y.segment(b, n); });
        v += q - y;
        result.iterations = iter + 1;
        observer(IterationInfo{iter, rel_primal, rel_dual});

        if (rel_primal < options.tolerance && rel_dual < options.tolerance) {
            result.converged = true;
            break;
        }
    }

    result.w = std::move(w);
    result.v = std::move(v);
    result.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return result;
}

} // namespace detail
} // namespace learning
} // namespace gsp

#endif // LIBGSP_LEARNING_DETAIL_PRIMALDUALSOLVER_H
