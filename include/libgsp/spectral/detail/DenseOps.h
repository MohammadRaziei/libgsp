#ifndef LIBGSP_SPECTRAL_DENSEOPS_H
#define LIBGSP_SPECTRAL_DENSEOPS_H
#pragma once

// Small dense helpers shared by the spectral algorithms.

#include <Eigen/Dense>

#include "libgsp/utils/Random.h"
#include "libgsp/utils/Types.h"

namespace gsp::detail {

/// Standard normal vector drawn from `rng` (the basis must be regenerated identically in every pass: see utils/Random.h).
inline gsp::densevector_t<double> randomNormal(Eigen::Index n, DeterministicRandom& rng) {
    gsp::densevector_t<double> v(n);
    for (Eigen::Index i = 0; i < n; ++i) v[i] = rng.normal();
    return v;
}

/// Orthonormal basis of the columns of A (thin Q of a Householder QR).
inline gsp::densematrix thinQ(const gsp::densematrix& A) {
    Eigen::HouseholderQR<gsp::densematrix> qr(A);
    return qr.householderQ() * gsp::densematrix::Identity(A.rows(), A.cols());
}

/// V - Y Y^T V  (Y may have zero columns).
inline gsp::densematrix project(const gsp::densematrix& Y, const gsp::densematrix& V) {
    if (Y.cols() == 0) return V;
    return V - Y * (Y.transpose() * V);
}

}  // namespace gsp::detail

#endif  // LIBGSP_SPECTRAL_DENSEOPS_H
