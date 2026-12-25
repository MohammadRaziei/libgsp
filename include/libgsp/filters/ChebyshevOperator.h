//
// h(S) x for a filter h and a symmetric matrix S (laplacian, normalized laplacian, weights, ...), applied with a
// Chebyshev polynomial: mat-vecs only, no eigendecomposition.
//
// Parameters
//     n = number of nodes (order of S)
//     E = number of edges (a sparse S has O(n + E) non-zeros)
//     m = number of signals (columns of x)
//     K = number of kernels of the filter
//     p = order (degree) of the Chebyshev polynomial
//
// Memory
//     the matrix S                    O(n + E)
//     spectrum estimate (Lanczos)     O(n)
//     Chebyshev coefficients          O(K p)
//     recurrence work arrays          O(n m)       independent of p: only the last terms are kept
//     result of analysis()            O(K n m)
//
//   In total O(n + E + K n m + K p).  For E = O(n) and fixed K, m, p this is O(n).
//   A dense input is scanned in O(n^2), and the dense matrix itself already takes O(n^2).
//
// Time
//     analysis(), synthesis()         O(K p m (n + E))
//

#ifndef LIBGSP_FILTERS_CHEBYSHEVOPERATOR_H
#define LIBGSP_FILTERS_CHEBYSHEVOPERATOR_H
#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include <Eigen/Core>
#include <Eigen/SparseCore>

#include "libgsp/filters/Filters.h"
#include "libgsp/spectral/SpectralInterval.h"
#include "libgsp/utils/Types.h"

namespace gsp::filters {

/// Chebyshev approximation of a filter on [lmin, lmax], the interval holding the spectrum of S.  The coefficients are computed once, at construction.
/// The signals are the columns of x.
class ChebyshevOperator {
public:
    using Interval = gsp::spectral::SpectralInterval;

    /// The interval is estimated with gsp::spectral::estimateSpectrum.
    template <class Derived>
    ChebyshevOperator(const Eigen::EigenBase<Derived>& s, const Filter& filter, int order = 30)
        : matrix_(toSparse(s.derived())), interval_(gsp::spectral::estimateSpectrum(matrix_)) {
        init(filter, order);
    }

    /// With a known interval.  It must hold the whole spectrum: the polynomial diverges outside it.
    template <class Derived>
    ChebyshevOperator(const Eigen::EigenBase<Derived>& s, const Filter& filter, int order, Interval interval)
        : matrix_(toSparse(s.derived())), interval_(interval) {
        init(filter, order);
    }

    Interval interval() const { return interval_; }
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
    template <class Derived>
    static gsp::sparsematrix toSparse(const Derived& s) {
        if (s.rows() != s.cols()) throw std::invalid_argument("ChebyshevOperator: the matrix must be square.");
        gsp::sparsematrix out;
        if constexpr (std::is_base_of_v<Eigen::SparseMatrixBase<Derived>, Derived>)
            out = s.template cast<double>();
        else
            out = s.template cast<double>().sparseView();

        const gsp::sparsematrix transposed = out.transpose();
        if ((out - transposed).norm() > 1e-10 * out.norm()) throw std::invalid_argument("ChebyshevOperator: the matrix must be symmetric.");
        return out;
    }

    void init(const Filter& filter, int order) {
        if (order < 1) throw std::invalid_argument("ChebyshevOperator: order must be at least 1.");
        if (!(interval_.lmin <= interval_.lmax)) throw std::invalid_argument("ChebyshevOperator: lmin must not exceed lmax.");

        const int points = std::max(order + 1, 64);
        const double pi = std::acos(-1.0);
        const double center = 0.5 * (interval_.lmax + interval_.lmin);
        const double radius = 0.5 * (interval_.lmax - interval_.lmin);
        for (std::size_t i = 0; i < filter.size(); ++i) {
            Eigen::VectorXd c = Eigen::VectorXd::Zero(order + 1);
            for (int j = 0; j < points; ++j) {
                const double theta = pi * (j + 0.5) / points;
                const double value = filter.response(i, center + radius * std::cos(theta), interval_.lmax);
                for (int k = 0; k <= order; ++k) c(k) += 2.0 / points * value * std::cos(k * theta);
            }
            c(0) *= 0.5;
            coefficients_.push_back(std::move(c));
        }
    }

    gsp::densematrix apply(const Eigen::VectorXd& c, const gsp::densematrix& x) const {
        if (x.rows() != matrix_.rows()) throw std::invalid_argument("ChebyshevOperator: x must have one row per node.");
        // T_k of the matrix mapped from [lmin, lmax] to [-1, 1]; an empty interval leaves a constant filter
        const double center = 0.5 * (interval_.lmax + interval_.lmin);
        const double radius = 0.5 * (interval_.lmax - interval_.lmin);
        const double scale = radius > 0.0 ? 1.0 / radius : 0.0;
        const auto shifted = [&](const gsp::densematrix& v) -> gsp::densematrix { return scale * (matrix_ * v - center * v); };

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

    gsp::sparsematrix matrix_;
    Interval interval_;
    std::vector<Eigen::VectorXd> coefficients_;
};

}  // namespace gsp::filters

#endif  // LIBGSP_FILTERS_CHEBYSHEVOPERATOR_H
