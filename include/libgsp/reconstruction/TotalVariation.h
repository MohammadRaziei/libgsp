//
// Total variation of a graph signal: ||B^T x||_1 = sum over edges of sqrt(w_ij) |x_i - x_j|.
// Unlike x^T L x it keeps sharp jumps between clusters.  Solved with the Chambolle-Pock primal-dual iteration.
//
// n = number of nodes, E = number of edges.  Memory O(n + E); every iteration costs O(n + E).
//

#ifndef LIBGSP_RECONSTRUCTION_TOTALVARIATION_H
#define LIBGSP_RECONSTRUCTION_TOTALVARIATION_H
#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "libgsp/Signal.h"
#include "libgsp/spectral/detail/SpectrumProbe.h"
#include "libgsp/utils/SymmetricSparse.h"
#include "libgsp/utils/Types.h"

namespace gsp {

class TotalVariation {
public:
    /// b: the incidence matrix (nodes x edges), as returned by BaseGraph::incidence().
    template <class Derived>
    explicit TotalVariation(const Eigen::SparseMatrixBase<Derived>& b)
        : incidence_(b.template cast<double>()), transposed_(incidence_.transpose()) {
        for (Eigen::Index e = 0; e < transposed_.outerSize(); ++e) {
            int count = 0;
            double sum = 0.0, size = 0.0;
            for (gsp::sparsematrix::InnerIterator it(transposed_, e); it; ++it, ++count) {
                sum += it.value();
                size += std::abs(it.value());
            }
            if (count != 2 || std::abs(sum) > 1e-6 * size)
                throw std::invalid_argument("TotalVariation: not an incidence matrix (two opposite entries per column).");
        }
    }

    /// gamma = 0 (default), inpainting: min ||B^T x||_1 with the observed values kept exactly.
    /// gamma > 0, denoising: min 1/2 sum_{observed} (x_i - y_i)^2 + gamma ||B^T x||_1.
    TotalVariation& setGamma(double gamma) {
        if (!(gamma >= 0.0)) throw std::invalid_argument("TotalVariation: gamma must be non-negative.");
        gamma_ = gamma;
        return *this;
    }

    /// Stop when the relative change of one iteration is below this.  It is not a bound on the distance to the optimum.
    TotalVariation& setTolerance(double tolerance) {
        if (!(tolerance > 0.0)) throw std::invalid_argument("TotalVariation: tolerance must be positive.");
        tolerance_ = tolerance;
        return *this;
    }

    TotalVariation& setMaxIterations(int max_iterations) {
        if (max_iterations < 1) throw std::invalid_argument("TotalVariation: max_iterations must be at least 1.");
        max_iterations_ = max_iterations;
        return *this;
    }

    /// The full signal.  Every connected component needs an observed node.  Inpainting may have several minimizers.
    Signal<double> apply(const Signal<double>& signal) const {
        const Eigen::Index n = incidence_.rows();
        if (static_cast<Eigen::Index>(signal.size()) != n) throw std::invalid_argument("TotalVariation: the signal must have one value per node.");

        Eigen::VectorXd observed = Eigen::VectorXd::Zero(n);
        Eigen::VectorXd y = Eigen::VectorXd::Zero(n);
        for (Eigen::Index i = 0; i < n; ++i) {
            if (!signal.mask(static_cast<uint32_t>(i))) continue;
            observed(i) = 1.0;
            y(i) = signal.signal()(i);
        }
        const gsp::sparsematrix laplacian = incidence_ * transposed_;
        gsp::detail::requireObservedComponents(laplacian, observed);
        if (incidence_.cols() == 0) return Signal<double>(y);

        // tau * sigma * ||B||^2 < 1, with ||B||^2 = lambda_max(L) <= gershgorin(L)
        const double step = 0.99 / std::sqrt(gsp::detail::SpectrumProbe::gershgorin(laplacian));
        const double clip = gamma_ > 0.0 ? gamma_ : 1.0;

        Eigen::VectorXd x = y, x_bar = y;
        Eigen::VectorXd dual = Eigen::VectorXd::Zero(incidence_.cols());
        for (int it = 0; it < max_iterations_; ++it) {
            const Eigen::VectorXd gradient = transposed_ * x_bar;
            const Eigen::VectorXd next_dual = (dual + step * gradient).cwiseMin(clip).cwiseMax(-clip);
            const Eigen::VectorXd divergence = incidence_ * next_dual;
            Eigen::VectorXd next = x - step * divergence;
            for (Eigen::Index i = 0; i < n; ++i) {
                if (observed(i) == 0.0) continue;
                next(i) = gamma_ > 0.0 ? (next(i) + step * y(i)) / (1.0 + step) : y(i);
            }

            const bool done = (next - x).norm() <= tolerance_ * std::max(1.0, next.norm()) &&
                              (next_dual - dual).norm() <= tolerance_ * std::max(1.0, next_dual.norm());
            x_bar = 2.0 * next - x;
            x = std::move(next);
            dual = next_dual;
            if (done) return Signal<double>(x);
        }
        throw std::runtime_error("TotalVariation: no convergence, raise the number of iterations or the tolerance.");
    }

private:
    gsp::sparsematrix incidence_;
    gsp::sparsematrix transposed_;
    double gamma_ = 0.0;
    double tolerance_ = 1e-7;
    int max_iterations_ = 20000;
};

}  // namespace gsp

#endif  // LIBGSP_RECONSTRUCTION_TOTALVARIATION_H
