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

#ifndef LIBGSP_FILTERS_GRAPHFILTER_H
#define LIBGSP_FILTERS_GRAPHFILTER_H
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include <Eigen/Core>
#include <Eigen/SparseCore>

#include "libgsp/filters/Filters.h"
#include "libgsp/spectral/SpectralInterval.h"
#include "libgsp/utils/ConjugateGradient.h"
#include "libgsp/utils/SymmetricSparse.h"
#include "libgsp/utils/Types.h"

namespace gsp::filters {

/// Bounds of sum_i h_i(lambda)^2 over the interval.
struct FrameBounds {
    double lower = 0.0;
    double upper = 0.0;
};

/// A filter bank on a graph: h_i(S) x for a symmetric matrix S, by Chebyshev approximation on [lmin, lmax].
/// The signals are the columns of x.
class GraphFilter {
public:
    /// The interval is estimated with gsp::spectral::estimateSpectrum.
    template <class Derived>
    GraphFilter(const Eigen::EigenBase<Derived>& s, const FilterBank& bank, int order = 30)
        : matrix_(gsp::detail::symmetricSparse(s.derived())), bank_(bank), order_(order) {
        const auto interval = gsp::spectral::estimateSpectrum(matrix_);
        lmax_ = interval.lmax;
        lmin_ = interval.lmin;
        update();
    }

    /// With a known interval.  It must hold the whole spectrum: the polynomial diverges outside it.
    template <class Derived>
    GraphFilter(const Eigen::EigenBase<Derived>& s, const FilterBank& bank, int order, double lmax, double lmin = 0.0)
        : matrix_(gsp::detail::symmetricSparse(s.derived())), bank_(bank), order_(order), lmax_(lmax), lmin_(lmin) {
        update();
    }

    /// Recomputes the coefficients; the interval is kept.
    GraphFilter& setOrder(int order) {
        const int previous = order_;
        order_ = order;
        try {
            update();
        } catch (...) {
            order_ = previous;
            throw;
        }
        return *this;
    }

    GraphFilter& setSpectrum(double lmax, double lmin = 0.0) {
        if (!(lmin <= lmax)) throw std::invalid_argument("GraphFilter: lmin must not exceed lmax.");
        lmax_ = lmax;
        lmin_ = lmin;
        update();
        return *this;
    }

    int order() const { return order_; }
    double lmax() const { return lmax_; }
    double lmin() const { return lmin_; }
    std::size_t numKernels() const { return bank_.size(); }
    Eigen::Index size() const { return matrix_.rows(); }

    /// Same as analysis().
    std::vector<gsp::densematrix> operator()(const gsp::densematrix& x) const { return analysis(x); }

    /// h(L) x as a plain vector, for a bank of one kernel and one signal.
    Eigen::VectorXd apply(const Eigen::VectorXd& x) const {
        if (numKernels() != 1) throw std::invalid_argument("GraphFilter::apply: the bank has several kernels, use analysis().");
        return apply(coefficients_[0], gsp::densematrix(x)).col(0);
    }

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

    /// Extremes of sum_i p_i(lambda)^2 (p_i: the polynomials really applied), sampled on the interval.
    /// lower > 0 means analysis() can be inverted.
    FrameBounds frameBounds(int samples = 1000) const {
        if (samples < 2) throw std::invalid_argument("frameBounds: at least two samples are needed.");
        FrameBounds out{std::numeric_limits<double>::infinity(), 0.0};
        for (int s = 0; s < samples; ++s) {
            const double t = -1.0 + 2.0 * s / (samples - 1);
            double sum = 0.0;
            for (const auto& c : coefficients_) {
                double previous = 1.0, current = t, value = c(0) + c(1) * t;
                for (Eigen::Index k = 2; k < c.size(); ++k) {
                    const double next = 2.0 * t * current - previous;
                    value += c(k) * next;
                    previous = current;
                    current = next;
                }
                sum += value * value;
            }
            out.lower = std::min(out.lower, sum);
            out.upper = std::max(out.upper, sum);
        }
        return out;
    }

    /// Least-squares x from y = analysis(x): conjugate gradient on sum_i h_i(S)^2 x = synthesis(y).
    /// Memory O(n (K + m)); every iteration costs 2 K p mat-vecs per signal.
    gsp::densematrix inverse(const std::vector<gsp::densematrix>& y, double tolerance = 1e-8, int max_iterations = 1000) const {
        const FrameBounds bounds = frameBounds();
        if (!(bounds.lower > 1e-10 * bounds.upper))
            throw std::runtime_error("GraphFilter::inverse: the filter bank is not invertible (lower frame bound is 0).");

        const gsp::densematrix b = synthesis(y);
        const Eigen::VectorXd preconditioner = Eigen::VectorXd::Ones(b.rows());
        const auto normal = [&](const Eigen::VectorXd& v) -> Eigen::VectorXd {
            const gsp::densematrix column = v;
            return synthesis(analysis(column)).col(0);
        };

        gsp::densematrix x(b.rows(), b.cols());
        for (Eigen::Index j = 0; j < b.cols(); ++j)
            x.col(j) = gsp::detail::conjugateGradient(normal, Eigen::VectorXd(b.col(j)), preconditioner, tolerance, max_iterations);
        return x;
    }

private:
    void update() {
        if (bank_.empty()) throw std::invalid_argument("GraphFilter: at least one kernel is needed.");
        if (order_ < 1) throw std::invalid_argument("GraphFilter: order must be at least 1.");
        if (!(lmin_ <= lmax_)) throw std::invalid_argument("GraphFilter: lmin must not exceed lmax.");

        const int points = std::max(order_ + 1, 64);
        const double pi = std::acos(-1.0);
        const double center = 0.5 * (lmax_ + lmin_);
        const double radius = 0.5 * (lmax_ - lmin_);
        std::vector<Eigen::VectorXd> coefficients;
        for (const auto& h : bank_) {
            Eigen::VectorXd c = Eigen::VectorXd::Zero(order_ + 1);
            for (int j = 0; j < points; ++j) {
                const double theta = pi * (j + 0.5) / points;
                const double value = h(center + radius * std::cos(theta), lmax_, lmin_);
                for (int k = 0; k <= order_; ++k) c(k) += 2.0 / points * value * std::cos(k * theta);
            }
            c(0) *= 0.5;
            coefficients.push_back(std::move(c));
        }
        coefficients_ = std::move(coefficients);
    }

    gsp::densematrix apply(const Eigen::VectorXd& c, const gsp::densematrix& x) const {
        if (x.rows() != matrix_.rows()) throw std::invalid_argument("GraphFilter: x must have one row per node.");
        // T_k of the matrix mapped from [lmin, lmax] to [-1, 1]; an empty interval leaves a constant filter
        const double center = 0.5 * (lmax_ + lmin_);
        const double radius = 0.5 * (lmax_ - lmin_);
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
    FilterBank bank_;
    int order_;
    double lmax_ = 0.0;
    double lmin_ = 0.0;
    std::vector<Eigen::VectorXd> coefficients_;
};

}  // namespace gsp::filters

#endif  // LIBGSP_FILTERS_GRAPHFILTER_H
