#ifndef LIBGSP_LEARNING_THETASELECTION_H
#define LIBGSP_LEARNING_THETASELECTION_H

#pragma once

// Choice of the scale theta for the squared-distance matrix Z of a graph-learning problem:
// with W = learn(theta * Z, alpha = 1, beta = 1) every node ends up with about k neighbours
// (Kalofolias & Perraudin, "Large scale graph learning from smooth signals"; GSPBox:
// gsp_compute_graph_learning_theta / gsp_compute_theta_bounds).
//
// For every node the neighbour distances are sorted ascending, z_1 <= z_2 <= ..., B_K = z_1+...+z_K
//     theta_u(K) = mean over nodes of 1 / sqrt(K z_K^2 - B_K z_K)        (or the geometric mean)
// and for k neighbours theta_max = theta_u(k), theta_min = theta_u(k+1) (0 if there is no (k+1)-th
// neighbour). theta = sqrt(theta_min*theta_max) for k > 1, 1.1*theta_min for k = 1 (theta_u(1) is
// infinite). A tie among the first K distances makes theta_u(K) infinite, as in GSPBox.

#include <Eigen/Dense>
#include <Eigen/Sparse>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace gsp {
namespace learning {

struct ThetaBounds {
    double theta = 0.0;
    double theta_min = 0.0;
    double theta_max = 0.0;
};

namespace detail {

// fillRow(i, row) appends the neighbour distances of node i to `row`.
template <class FillRow>
ThetaBounds thetaFromRows(Eigen::Index n, FillRow&& fillRow, int k, bool geom_mean) {
    if (k < 1) throw std::invalid_argument("theta selection: k must be >= 1");
    ThetaBounds result;
    if (n == 0) return result;

    const size_t K_hi = static_cast<size_t>(k);
    const size_t need = K_hi + 1;                     // the (k+1) smallest neighbours are needed

    double acc_k = 0.0, acc_k1 = 0.0;                 // sums of the terms (or of their logs)
    Eigen::Index cnt_k = 0, cnt_k1 = 0;               // number of nodes contributing

    std::vector<double> row;
    for (Eigen::Index i = 0; i < n; ++i) {
        row.clear();
        fillRow(i, row);

        const size_t m = std::min(row.size(), need);
        if (m == 0) continue;
        std::partial_sort(row.begin(), row.begin() + static_cast<std::ptrdiff_t>(m), row.end());

        double B = 0.0;                               // inclusive cumulative sum B_K
        for (size_t idx = 0; idx < m; ++idx) {
            const double z = row[idx];
            B += z;
            const size_t K = idx + 1;
            if (K != K_hi && K != need) continue;

            const double term = static_cast<double>(K) * z * z - B * z;   // >= 0 for sorted z
            const double val = term > 0.0 ? 1.0 / std::sqrt(term) : std::numeric_limits<double>::infinity();
            const double x = geom_mean ? std::log(val) : val;
            if (K == K_hi) { acc_k += x;  ++cnt_k; }
            else           { acc_k1 += x; ++cnt_k1; }
        }
    }

    if (cnt_k == 0) {
        throw std::invalid_argument("theta selection: k exceeds the number of available neighbours");
    }
    auto mean = [geom_mean](double acc, Eigen::Index cnt) {
        const double m = acc / static_cast<double>(cnt);
        return geom_mean ? std::exp(m) : m;
    };
    result.theta_max = mean(acc_k, cnt_k);
    result.theta_min = cnt_k1 > 0 ? mean(acc_k1, cnt_k1) : 0.0;
    result.theta = (k > 1) ? std::sqrt(result.theta_min * result.theta_max) : result.theta_min * 1.1;
    return result;
}

} // namespace detail

// Z: matrix of squared distances. Dense: every off-diagonal entry of a row is a neighbour.
// Sparse: the stored off-diagonal entries of a row are its neighbours (rows may differ in length;
// a position is averaged over the rows that have it), so a directed kNN matrix works as is.
// With is_sorted = true, Z is a plain n x m matrix of neighbour distances (no diagonal), as built
// by gsp::sortedNeighborValues.
template <class Derived>
ThetaBounds thetaBounds(const Eigen::MatrixBase<Derived>& Z, int k, bool geom_mean = false, bool is_sorted = false) {
    return detail::thetaFromRows(Z.rows(), [&](Eigen::Index i, std::vector<double>& row) {
        for (Eigen::Index j = 0; j < Z.cols(); ++j) {
            if (is_sorted || j != i) row.push_back(static_cast<double>(Z(i, j)));
        }
    }, k, geom_mean);
}

template <class Scalar, int Options, class StorageIndex>
ThetaBounds thetaBounds(const Eigen::SparseMatrix<Scalar, Options, StorageIndex>& Z, int k,
                        bool geom_mean = false, bool is_sorted = false) {
    const Eigen::SparseMatrix<Scalar, Eigen::RowMajor, StorageIndex> R(Z);   // rows = neighbour lists
    return detail::thetaFromRows(R.rows(), [&](Eigen::Index i, std::vector<double>& row) {
        for (typename Eigen::SparseMatrix<Scalar, Eigen::RowMajor, StorageIndex>::InnerIterator it(R, i); it; ++it) {
            if (is_sorted || it.col() != i) row.push_back(static_cast<double>(it.value()));
        }
    }, k, geom_mean);
}

template <class MatrixType>
double selectTheta(const MatrixType& Z, int k, bool geom_mean = false, bool is_sorted = false) {
    return thetaBounds(Z, k, geom_mean, is_sorted).theta;
}

} // namespace learning
} // namespace gsp

#endif // LIBGSP_LEARNING_THETASELECTION_H
