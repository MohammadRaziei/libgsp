//
// Matrix-free preconditioned conjugate gradient for a symmetric positive (semi)definite operator.
//
// Memory: four vectors of length n besides what the operator needs.
//

#ifndef LIBGSP_UTILS_CONJUGATEGRADIENT_H
#define LIBGSP_UTILS_CONJUGATEGRADIENT_H
#pragma once

#include <stdexcept>

#include <Eigen/Core>

namespace gsp::detail {

/// Solves A x = b until ||b - A x|| <= tolerance * ||b||.
/// apply(v) returns A v; preconditioner is the positive diagonal of M^-1.  Throws if it does not converge.
template <class Apply>
Eigen::VectorXd conjugateGradient(const Apply& apply, const Eigen::VectorXd& b, const Eigen::VectorXd& preconditioner,
                                  double tolerance, int max_iterations) {
    if (!(tolerance > 0.0)) throw std::invalid_argument("conjugateGradient: tolerance must be positive.");
    Eigen::VectorXd x = Eigen::VectorXd::Zero(b.size());
    const double target = tolerance * b.norm();
    Eigen::VectorXd r = b;
    if (r.norm() <= target) return x;

    Eigen::VectorXd z = preconditioner.cwiseProduct(r);
    Eigen::VectorXd p = z;
    double rz = r.dot(z);
    for (int it = 0; it < max_iterations; ++it) {
        const Eigen::VectorXd ap = apply(p);
        const double curvature = p.dot(ap);
        if (!(curvature > 0.0)) throw std::runtime_error("conjugateGradient: the operator is not positive definite.");
        const double alpha = rz / curvature;
        x += alpha * p;
        r -= alpha * ap;
        if (r.norm() <= target) return x;
        z = preconditioner.cwiseProduct(r);
        const double next = r.dot(z);
        p = z + (next / rz) * p;
        rz = next;
    }
    throw std::runtime_error("conjugateGradient: no convergence, raise the number of iterations or the tolerance.");
}

}  // namespace gsp::detail

#endif  // LIBGSP_UTILS_CONJUGATEGRADIENT_H
