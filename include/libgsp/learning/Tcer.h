#ifndef LIBGSP_LEARNING_TCER_H
#define LIBGSP_LEARNING_TCER_H

#pragma once

// TCER, Total Cumulative Energy Residual (GSPBox's gsp_learn_tcer): how well a graph's Fourier basis packs the
// energy of the data X (one signal per column) into its low frequencies, compared with the best possible basis
// (the SVD of X). 0 is as good as the SVD, larger is worse.
//
// Columns of one repeated eigenvalue share their energy equally: how it splits among them depends on which basis
// the eigensolver happened to return. So the value does not depend on the transform used; on graphs without
// repeated eigenvalues it is GSPBox's.

#include "libgsp/spectral/GraphFourierTransform.h"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <functional>
#include <stdexcept>

namespace gsp {
namespace learning {

// `transform`: exact and complete (dense, or sparse that did not fall back to a band frame).
// `sort`: take the frequencies in order of the energy they capture, not ascending.
inline double tcer(GraphFourierTransform& transform, const Eigen::MatrixXd& X, bool sort = false) {
    const Eigen::Index n = transform.size();
    if (n == 0 || X.rows() != n || !X.allFinite() || !(X.squaredNorm() > 0)) {
        throw std::invalid_argument("tcer: needs finite, non-zero data X with one row per node");
    }
    transform.init();
    if (!transform.complete() || transform.coefficientCount() != n || transform.theta().size() != n) {
        throw std::invalid_argument("tcer: needs an exact, complete transform (not a band frame)");
    }

    // energy per coefficient, in ascending frequency
    const Eigen::VectorXd by_coefficient = transform.forward(X).rowwise().squaredNorm();
    const auto order = transform.spectralOrder();
    Eigen::VectorXd theta(n), energy(n);
    for (Eigen::Index i = 0; i < n; ++i) {
        theta[i] = transform.theta()[order[static_cast<std::size_t>(i)]];
        energy[i] = by_coefficient[order[static_cast<std::size_t>(i)]];
    }

    const double same = 1e-8 * std::max(1.0, std::abs(theta[n - 1]));  // eigenvalues this close are one
    for (Eigen::Index first = 0, last = 1; first < n; first = last++) {
        while (last < n && theta[last] - theta[last - 1] <= same) ++last;
        energy.segment(first, last - first).setConstant(energy.segment(first, last - first).mean());
    }
    if (sort) std::sort(energy.data(), energy.data() + n, std::greater<double>());

    // sum_k cumsum(e)_k = sum_i (n - i) e_i
    const Eigen::VectorXd weight = Eigen::VectorXd::LinSpaced(n, static_cast<double>(n), 1.0);
    const Eigen::VectorXd s = X.bdcSvd().singularValues();  // min(n, signals) of them, the rest are 0
    return 1.0 - weight.dot(energy) / weight.head(s.size()).dot(s.cwiseAbs2());
}

} // namespace learning
} // namespace gsp

#endif // LIBGSP_LEARNING_TCER_H
