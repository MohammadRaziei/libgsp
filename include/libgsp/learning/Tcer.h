#ifndef LIBGSP_LEARNING_TCER_H
#define LIBGSP_LEARNING_TCER_H

#pragma once

// Total Cumulative Energy Residual (GSPBox's gsp_learn_tcer): how well a graph's Fourier basis U fits data X
// (one signal per column). It compares the energy the first k columns of U capture, summed over k, with what the
// best possible basis (the SVD of X) captures: 0 is as good as the SVD, larger is worse.

#include "libgsp/spectral/GraphFourierTransform.h"

#include <Eigen/Dense>

#include <algorithm>
#include <functional>
#include <stdexcept>

namespace gsp {
namespace learning {

namespace detail {

// energy[i]: what column i of the basis captures of X
inline double tcerOfEnergy(Eigen::VectorXd energy, const Eigen::MatrixXd& X, bool sort) {
    const Eigen::Index n = energy.size();
    // sum_k cumsum(e)_k = sum_i (n - i) e_i
    const Eigen::VectorXd weight = Eigen::VectorXd::LinSpaced(n, static_cast<double>(n), 1.0);
    if (sort) std::sort(energy.data(), energy.data() + n, std::greater<double>());

    const Eigen::VectorXd s = X.bdcSvd().singularValues();  // min(n, samples) of them, the rest are 0
    const double best = weight.head(s.size()).dot(s.cwiseAbs2());
    return 1.0 - weight.dot(energy) / best;
}

inline void checkTcerData(Eigen::Index n, const Eigen::MatrixXd& X) {
    if (n == 0 || X.rows() != n || !X.allFinite() || !(X.squaredNorm() > 0)) {
        throw std::invalid_argument("tcer: needs finite, non-zero data X with one row per node");
    }
}

} // namespace detail

// `sort`: take the columns of U in order of the energy they capture, not in the given (frequency) order.
inline double tcer(const Eigen::MatrixXd& U, const Eigen::MatrixXd& X, bool sort = false) {
    detail::checkTcerData(U.rows(), X);
    if (U.cols() != U.rows() || !U.allFinite()) throw std::invalid_argument("tcer: the basis U must be finite and n x n");
    return detail::tcerOfEnergy((U.transpose() * X).rowwise().squaredNorm(), X, sort);
}

// The same without forming U, e.g. with SparseGraphFourier. The transform must be exact and complete: a band
// frame has no frequencies to order by. (Within a repeated eigenvalue the value depends on the basis chosen.)
inline double tcer(GraphFourierTransform& transform, const Eigen::MatrixXd& X, bool sort = false) {
    const Eigen::Index n = transform.size();
    detail::checkTcerData(n, X);
    transform.init();
    if (!transform.complete() || transform.coefficientCount() != n || transform.theta().size() != n) {
        throw std::invalid_argument("tcer: needs an exact, complete transform (not a band frame)");
    }
    const Eigen::VectorXd by_coefficient = transform.forward(X).rowwise().squaredNorm();
    const auto order = transform.spectralOrder();  // coefficients are not promised to be in frequency order
    Eigen::VectorXd energy(n);
    for (Eigen::Index i = 0; i < n; ++i) energy[i] = by_coefficient[order[static_cast<std::size_t>(i)]];
    return detail::tcerOfEnergy(std::move(energy), X, sort);
}

} // namespace learning
} // namespace gsp

#endif // LIBGSP_LEARNING_TCER_H
