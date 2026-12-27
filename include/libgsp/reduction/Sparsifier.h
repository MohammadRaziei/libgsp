//
// Spectral sparsification by effective-resistance sampling (Spielman and Srivastava).
// Edges are sampled with replacement, with probability proportional to their leverage w_e R_e, and reweighted so that
// the expected laplacian is the original one.  The leverages are estimated with random projections and CG.
//
// n = number of nodes, E = number of edges, k = number of projections, q = number of samples.
// Memory O(n + E + q).  Time: k CG solves, each iteration O(n + E).
//

#ifndef LIBGSP_REDUCTION_SPARSIFIER_H
#define LIBGSP_REDUCTION_SPARSIFIER_H
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

#include "libgsp/utils/ConjugateGradient.h"
#include "libgsp/utils/SymmetricSparse.h"
#include "libgsp/utils/Types.h"

namespace gsp {

class Sparsifier {
public:
    /// l: a laplacian with non-negative edge weights, dense or sparse.
    template <class Derived>
    explicit Sparsifier(const Eigen::EigenBase<Derived>& l) : laplacian_(gsp::detail::symmetricSparse(l.derived())) {}

    /// Target accuracy, in (0, 1): smaller keeps more edges.  It sets the default number of samples,
    /// 2 n ln n / epsilon^2, which is a practical choice and not the constant of the theorem.
    Sparsifier& setEpsilon(double epsilon) {
        if (!(epsilon > 0.0 && epsilon < 1.0)) throw std::invalid_argument("Sparsifier: epsilon must be in (0, 1).");
        epsilon_ = epsilon;
        return *this;
    }

    /// Number of edge samples; 0 (default) derives it from epsilon.  The result has at most this many edges.
    Sparsifier& setSamples(std::size_t samples) {
        samples_ = samples;
        return *this;
    }

    /// Number of random projections of the leverage estimate; 0 (default): max(16, 4 ln n).
    Sparsifier& setProjections(int projections) {
        if (projections < 0) throw std::invalid_argument("Sparsifier: projections must not be negative.");
        projections_ = projections;
        return *this;
    }

    Sparsifier& setSeed(std::uint64_t seed) {
        seed_ = seed;
        return *this;
    }

    /// The sparsified laplacian.  Connectivity and the epsilon bound hold with high probability, not always.
    /// A graph that has no more edges than samples is returned unchanged.
    gsp::sparsematrix apply() const {
        const Eigen::Index n = laplacian_.rows();

        // incidence matrix with B B^T = L
        std::vector<Eigen::Index> heads, tails;
        std::vector<double> weights;
        std::vector<Eigen::Triplet<double>> entries;
        for (Eigen::Index i = 0; i < n; ++i) {
            for (gsp::sparsematrix::InnerIterator it(laplacian_, i); it; ++it) {
                if (it.col() <= i || it.value() == 0.0) continue;
                if (it.value() > 0.0) throw std::invalid_argument("Sparsifier: edge weights must be non-negative.");
                const auto e = static_cast<Eigen::Index>(weights.size());
                const double root = std::sqrt(-it.value());
                entries.emplace_back(i, e, -root);
                entries.emplace_back(it.col(), e, root);
                heads.push_back(i);
                tails.push_back(it.col());
                weights.push_back(-it.value());
            }
        }

        const auto num_edges = static_cast<Eigen::Index>(weights.size());
        const double log_n = std::log(static_cast<double>(std::max<Eigen::Index>(n, 2)));
        const std::size_t samples =
            samples_ > 0 ? samples_
                         : static_cast<std::size_t>(std::ceil(2.0 * static_cast<double>(n) * log_n / (epsilon_ * epsilon_)));
        if (static_cast<std::size_t>(num_edges) <= samples) return laplacian_;

        gsp::sparsematrix b(n, num_edges);
        b.setFromTriplets(entries.begin(), entries.end());
        const gsp::sparsematrix bt = b.transpose();
        const gsp::sparsematrix l = b * bt;

        const Eigen::VectorXd preconditioner = Eigen::VectorXd(l.diagonal()).unaryExpr([](double d) { return d > 0.0 ? 1.0 / d : 1.0; });
        const auto multiply = [&](const Eigen::VectorXd& v) -> Eigen::VectorXd { return l * v; };

        // leverage_e = w_e R_e = || e-th row of B^T L^+ B ||^2, estimated with random signs
        const int projections = projections_ > 0 ? projections_ : std::max(16, static_cast<int>(std::ceil(4.0 * log_n)));
        std::mt19937_64 rng(seed_);
        std::bernoulli_distribution coin(0.5);
        Eigen::VectorXd leverage = Eigen::VectorXd::Zero(num_edges);
        Eigen::VectorXd signs(num_edges);
        for (int k = 0; k < projections; ++k) {
            for (Eigen::Index e = 0; e < num_edges; ++e) signs(e) = coin(rng) ? 1.0 : -1.0;
            const Eigen::VectorXd rhs = b * signs;
            const Eigen::VectorXd z = gsp::detail::conjugateGradient(multiply, rhs, preconditioner, 1e-4, 10000);
            const Eigen::VectorXd projected = bt * z;
            leverage += projected.cwiseAbs2();
        }
        // a floor keeps every edge reachable even if its estimate is zero
        leverage = (leverage / static_cast<double>(projections)).cwiseMax(1e-12);

        const double total = leverage.sum();
        std::discrete_distribution<Eigen::Index> draw(leverage.data(), leverage.data() + leverage.size());
        std::vector<std::size_t> count(static_cast<std::size_t>(num_edges), 0);
        for (std::size_t s = 0; s < samples; ++s) ++count[static_cast<std::size_t>(draw(rng))];

        std::vector<Eigen::Triplet<double>> out;
        for (Eigen::Index e = 0; e < num_edges; ++e) {
            const auto c = count[static_cast<std::size_t>(e)];
            if (c == 0) continue;
            const double w = static_cast<double>(c) * weights[e] * total / (static_cast<double>(samples) * leverage(e));
            out.emplace_back(heads[e], tails[e], -w);
            out.emplace_back(tails[e], heads[e], -w);
            out.emplace_back(heads[e], heads[e], w);
            out.emplace_back(tails[e], tails[e], w);
        }
        gsp::sparsematrix result(n, n);
        result.setFromTriplets(out.begin(), out.end());
        return result;
    }

private:
    gsp::sparsematrix laplacian_;
    double epsilon_ = 0.3;
    std::size_t samples_ = 0;
    int projections_ = 0;
    std::uint64_t seed_ = 0;
};

}  // namespace gsp

#endif  // LIBGSP_REDUCTION_SPARSIFIER_H
