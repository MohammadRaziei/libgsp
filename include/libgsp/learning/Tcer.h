#ifndef LIBGSP_LEARNING_TCER_H
#define LIBGSP_LEARNING_TCER_H

#pragma once

// Total Cumulative Energy Residual (GSPBox's gsp_learn_tcer): how well a graph's Fourier basis U fits data X
// (one signal per column). It compares the energy the first k columns of U capture, summed over k, with what the
// best possible basis (the SVD of X) captures: 0 is as good as the SVD, larger is worse.

#include <Eigen/Dense>

#include <algorithm>
#include <functional>
#include <stdexcept>

namespace gsp {
namespace learning {

// `sort`: take the columns of U in order of the energy they capture, not in the given (frequency) order.
inline double tcer(const Eigen::MatrixXd& U, const Eigen::MatrixXd& X, bool sort = false) {
    const Eigen::Index n = U.rows();
    if (n == 0 || U.cols() != n || X.rows() != n || !U.allFinite() || !X.allFinite() || !(X.squaredNorm() > 0)) {
        throw std::invalid_argument("tcer: needs a finite n x n basis U and finite, non-zero data X with n rows");
    }
    // sum_k cumsum(e)_k = sum_i (n - i) e_i
    const Eigen::VectorXd weight = Eigen::VectorXd::LinSpaced(n, static_cast<double>(n), 1.0);

    Eigen::VectorXd graph = (U.transpose() * X).rowwise().squaredNorm();
    if (sort) std::sort(graph.data(), graph.data() + n, std::greater<double>());

    const Eigen::VectorXd s = X.bdcSvd().singularValues();  // min(n, samples) of them, the rest are 0
    const double best = weight.head(s.size()).dot(s.cwiseAbs2());
    return 1.0 - weight.dot(graph) / best;
}

} // namespace learning
} // namespace gsp

#endif // LIBGSP_LEARNING_TCER_H
