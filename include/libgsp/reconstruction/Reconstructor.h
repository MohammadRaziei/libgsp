//
// Fills the masked values of a graph signal, assuming it is smooth: x^T L x is small.
//
// n = number of nodes, E = number of edges.  Memory O(n + E); every CG iteration costs O(n + E).
//

#ifndef LIBGSP_RECONSTRUCTION_RECONSTRUCTOR_H
#define LIBGSP_RECONSTRUCTION_RECONSTRUCTOR_H
#pragma once

#include <stdexcept>

#include "libgsp/Signal.h"
#include "libgsp/utils/ConjugateGradient.h"
#include "libgsp/utils/SymmetricSparse.h"
#include "libgsp/utils/Types.h"

namespace gsp {

class Reconstructor {
public:
    /// l: a laplacian (symmetric positive semidefinite), dense or sparse.
    template <class Derived>
    explicit Reconstructor(const Eigen::EigenBase<Derived>& l) : laplacian_(gsp::detail::symmetricSparse(l.derived())) {}

    /// gamma = 0 (default): the observed values are kept exactly and only the missing ones are solved for
    /// (L_mm x_m = -L_mo x_o).  gamma > 0, for noisy data: min sum_{observed} (x_i - y_i)^2 + gamma x^T L x.
    Reconstructor& setGamma(double gamma) {
        if (!(gamma >= 0.0)) throw std::invalid_argument("Reconstructor: gamma must be non-negative.");
        gamma_ = gamma;
        return *this;
    }

    Reconstructor& setTolerance(double tolerance) {
        if (!(tolerance > 0.0)) throw std::invalid_argument("Reconstructor: tolerance must be positive.");
        tolerance_ = tolerance;
        return *this;
    }

    Reconstructor& setMaxIterations(int max_iterations) {
        if (max_iterations < 1) throw std::invalid_argument("Reconstructor: max_iterations must be at least 1.");
        max_iterations_ = max_iterations;
        return *this;
    }

    /// The full signal (nothing masked).  Every connected component needs at least one observed node.
    Signal<double> apply(const Signal<double>& signal) const {
        const Eigen::Index n = laplacian_.rows();
        if (static_cast<Eigen::Index>(signal.size()) != n) throw std::invalid_argument("Reconstructor: the signal must have one value per node.");

        Eigen::VectorXd observed = Eigen::VectorXd::Zero(n);
        Eigen::VectorXd y = Eigen::VectorXd::Zero(n);
        for (Eigen::Index i = 0; i < n; ++i) {
            if (!signal.mask(static_cast<uint32_t>(i))) continue;
            observed(i) = 1.0;
            y(i) = signal.signal()(i);
        }
        gsp::detail::requireObservedComponents(laplacian_, observed);

        const Eigen::VectorXd missing = Eigen::VectorXd::Ones(n) - observed;
        const Eigen::VectorXd diagonal = laplacian_.diagonal();
        const auto inverseOf = [](const Eigen::VectorXd& d) -> Eigen::VectorXd {
            return d.unaryExpr([](double v) { return v > 0.0 ? 1.0 / v : 1.0; });
        };

        if (gamma_ == 0.0) {
            // the system restricted to the missing nodes, kept at length n
            const auto restricted = [&](const Eigen::VectorXd& v) -> Eigen::VectorXd {
                const Eigen::VectorXd lv = laplacian_ * v;
                return missing.cwiseProduct(lv);
            };
            const Eigen::VectorXd b = -restricted(y);
            const Eigen::VectorXd x = y + gsp::detail::conjugateGradient(restricted, b, inverseOf(diagonal), tolerance_, max_iterations_);
            return Signal<double>(x);
        }

        const auto regularized = [&](const Eigen::VectorXd& v) -> Eigen::VectorXd {
            const Eigen::VectorXd lv = laplacian_ * v;
            return observed.cwiseProduct(v) + gamma_ * lv;
        };
        const Eigen::VectorXd m = observed + gamma_ * diagonal;
        const Eigen::VectorXd x = gsp::detail::conjugateGradient(regularized, y, inverseOf(m), tolerance_, max_iterations_);
        return Signal<double>(x);
    }

private:
    gsp::sparsematrix laplacian_;
    double gamma_ = 0.0;
    double tolerance_ = 1e-8;
    int max_iterations_ = 1000;
};

}  // namespace gsp

#endif  // LIBGSP_RECONSTRUCTION_RECONSTRUCTOR_H
