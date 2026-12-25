//
// Graph filters h(L) x, applied with a Chebyshev polynomial: mat-vecs only, no eigendecomposition.
//

#ifndef LIBGSP_FILTERS_FILTERS_H
#define LIBGSP_FILTERS_FILTERS_H
#pragma once

#include <algorithm>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <vector>

#include <Eigen/Core>
#include <Eigen/SparseCore>

#include "libgsp/Graph.h"

namespace gsp::filters {

/// A spectral kernel h(lambda).
using Kernel = std::function<double(double)>;

// ---- kernels ----

/// exp(-tau * lambda)
inline Kernel heat(double tau) {
    return [tau](double l) { return std::exp(-tau * l); };
}

/// tau * lambda * exp(-tau * lambda): band-pass, 0 at lambda = 0.
inline Kernel mexicanHat(double tau) {
    return [tau](double l) { return tau * l * std::exp(-tau * l); };
}

/// 1 / (1 + gamma * lambda): the solution of min ||x - y||^2 + gamma * y^T L y.
inline Kernel tikhonov(double gamma) {
    return [gamma](double l) { return 1.0 / (1.0 + gamma * l); };
}

// ---- filter ----

/// Chebyshev approximation of h(L) on [0, lmax].  The coefficients are computed once, per kernel, at construction.
/// The signals are the columns of x.
class ChebyshevFilter {
public:
    template <class Matrix>
    ChebyshevFilter(const gsp::Graph<Matrix>& graph, const std::vector<Kernel>& kernels, int order = 30)
        : lmax_(graph.lmax()) {
        if (kernels.empty()) throw std::invalid_argument("ChebyshevFilter: at least one kernel is needed.");
        if (order < 1) throw std::invalid_argument("ChebyshevFilter: order must be at least 1.");

        const gsp::sparsematrix b = graph.incidence().template cast<double>();
        laplacian_ = b * gsp::sparsematrix(b.transpose());

        const int points = std::max(order + 1, 64);
        const double pi = std::acos(-1.0);
        for (const auto& h : kernels) {
            Eigen::VectorXd c = Eigen::VectorXd::Zero(order + 1);
            for (int j = 0; j < points; ++j) {
                const double theta = pi * (j + 0.5) / points;
                const double value = h(0.5 * lmax_ * (std::cos(theta) + 1.0));
                for (int k = 0; k <= order; ++k) c(k) += 2.0 / points * value * std::cos(k * theta);
            }
            c(0) *= 0.5;
            coefficients_.push_back(std::move(c));
        }
    }

    double lmax() const { return lmax_; }
    std::size_t numKernels() const { return coefficients_.size(); }

    /// h_i(L) x for every kernel i.
    std::vector<gsp::densematrix> analysis(const gsp::densematrix& x) const {
        std::vector<gsp::densematrix> out;
        out.reserve(numKernels());
        for (const auto& c : coefficients_) out.push_back(apply(c, x));
        return out;
    }

    /// sum_i h_i(L) y_i: the adjoint of analysis().  It is not the inverse.
    gsp::densematrix synthesis(const std::vector<gsp::densematrix>& y) const {
        if (y.size() != numKernels()) throw std::invalid_argument("synthesis: one signal per kernel is needed.");
        gsp::densematrix out = apply(coefficients_[0], y[0]);
        for (std::size_t i = 1; i < y.size(); ++i) out += apply(coefficients_[i], y[i]);
        return out;
    }

private:
    gsp::densematrix apply(const Eigen::VectorXd& c, const gsp::densematrix& x) const {
        if (x.rows() != laplacian_.rows()) throw std::invalid_argument("ChebyshevFilter: x must have one row per node.");
        // a graph without edges has L = 0: only T_k(-1) = (-1)^k is left
        const double scale = lmax_ > 0.0 ? 2.0 / lmax_ : 0.0;
        const auto shifted = [&](const gsp::densematrix& v) -> gsp::densematrix { return scale * (laplacian_ * v) - v; };

        gsp::densematrix previous = x;
        gsp::densematrix current = shifted(x);
        gsp::densematrix out = c(0) * previous + c(1) * current;
        for (Eigen::Index k = 2; k < c.size(); ++k) {
            gsp::densematrix next = 2.0 * shifted(current) - previous;
            out += c(k) * next;
            previous = std::move(current);
            current = std::move(next);
        }
        return out;
    }

    double lmax_;
    gsp::sparsematrix laplacian_;
    std::vector<Eigen::VectorXd> coefficients_;
};

}  // namespace gsp::filters

#endif  // LIBGSP_FILTERS_FILTERS_H
