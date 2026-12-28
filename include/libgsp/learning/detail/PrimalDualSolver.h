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
#include "libgsp/utils/Parallel.h"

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

    // Every iteration reads the edges twice and stores nothing per edge but w itself: Y, P and Q are cheap to
    // recompute, and moving them through RAM is what limited the speed and the scaling over threads.
    //
    // The edges are cut into blocks, each with its own node sums, added up in block order. The number of blocks
    // depends on the problem only, so the result is the same for every number of threads.
    const gsp::EdgeSet& edges = problem.edgeSet();
    const Eigen::Index m = edges.size(), n = edges.nodes();
    // Dense sets get up to 64 blocks. In a sparse one the node sums cost about as much as the edges, so only a
    // large set is cut, into 8.
    const Eigen::Index least = m >= (1 << 19) ? 8 : 1;
    const Eigen::Index blocks = std::max(least, std::min<Eigen::Index>(64, m / (8 * std::max<Eigen::Index>(n, 1))));
    const Eigen::Index per_block = (m + blocks - 1) / blocks;
    const auto forBlocks = [&](auto&& fn) {
        gsp::utils::parallel_for(static_cast<std::size_t>(blocks), 3.0 * static_cast<double>(per_block),
                                 [&](std::size_t first, std::size_t last) {
            for (auto k = static_cast<Eigen::Index>(first); k < static_cast<Eigen::Index>(last); ++k) {
                fn(k, std::min(m, k * per_block), std::min(m, (k + 1) * per_block));
            }
        });
    };

    SolverResult<Problem> result;
    Vector v, y, p, q, Kw, KP;                  // per node
    edges.degrees(w, v);                        // dual variable starts at the degrees of w
    Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic> Kw_part(n, blocks), KP_part(n, blocks);
    std::vector<Scalar> diff2(static_cast<std::size_t>(blocks)), norm2(static_cast<std::size_t>(blocks));

    if (options.record_objective) {
        result.history.reserve(static_cast<size_t>(std::min(options.max_iterations, 4096)));
    }

    for (int iter = 0; iter < options.max_iterations; ++iter) {
        // primal-dual step at w, v: Y = w - gamma (grad h(w) + K' v), P = prox_{gamma f}(Y)
        forBlocks([&](Eigen::Index k, Eigen::Index begin, Eigen::Index end) {
            auto kw = Kw_part.col(k);
            auto kp = KP_part.col(k);
            kw.setZero();
            kp.setZero();
            for (Eigen::Index e = begin; e < end; ++e) {
                const auto i = edges.row(e);
                const auto j = edges.col(e);
                const Scalar we = w[e];
                const Scalar P = problem.proxF(we - gamma * (problem.gradH(we, e) + (v[i] + v[j])), e, gamma);
                kw[i] += we;
                kw[j] += we;
                kp[i] += P;
                kp[j] += P;
            }
        });
        Kw.resize(n);
        KP.resize(n);
        gsp::utils::parallel_for(static_cast<std::size_t>(n), 1.0 * static_cast<double>(blocks), [&](std::size_t b, std::size_t e) {
            const auto first = static_cast<Eigen::Index>(b), len = static_cast<Eigen::Index>(e - b);
            // column by column, not rowwise().sum(): that adds in an order that depends on where the segment starts
            Kw.segment(first, len) = Kw_part.col(0).segment(first, len);
            KP.segment(first, len) = KP_part.col(0).segment(first, len);
            for (Eigen::Index k = 1; k < blocks; ++k) {
                Kw.segment(first, len) += Kw_part.col(k).segment(first, len);
                KP.segment(first, len) += KP_part.col(k).segment(first, len);
            }
        });
        y = v + gamma * Kw;                     // y = v + gamma K w
        problem.proxGStar(y, gamma, p);         // p = prox_{gamma g*}(y)
        q = p + gamma * KP;                     // q = p + gamma K P
        if (options.record_objective) result.history.push_back(problem.evaluate(w, Kw));

        // correction step: Q = P - gamma (grad h(P) + K' p), w += Q - Y
        forBlocks([&](Eigen::Index k, Eigen::Index begin, Eigen::Index end) {
            Scalar d2 = 0, w2 = 0;
            for (Eigen::Index e = begin; e < end; ++e) {
                const auto i = edges.row(e);
                const auto j = edges.col(e);
                const Scalar we = w[e];
                const Scalar Y = we - gamma * (problem.gradH(we, e) + (v[i] + v[j]));
                const Scalar P = problem.proxF(Y, e, gamma);
                const Scalar d = P - gamma * (problem.gradH(P, e) + (p[i] + p[j])) - Y;
                d2 += d * d;
                w2 += we * we;
                w[e] = we + d;
            }
            diff2[static_cast<std::size_t>(k)] = d2;
            norm2[static_cast<std::size_t>(k)] = w2;
        });
        Scalar d2 = 0, w2 = 0;
        for (const Scalar s : diff2) d2 += s;
        for (const Scalar s : norm2) w2 += s;

        const double rel_primal = static_cast<double>(std::sqrt(d2) / (std::sqrt(w2) + Scalar(1e-10)));
        const double rel_dual = static_cast<double>((q - y).norm() / (v.norm() + Scalar(1e-10)));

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
