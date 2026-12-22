//
// The matrices derived from the weight matrix W of a graph: degrees, Laplacian and the normalized forms.
//
// They are pure functions of W (dense or sparse Eigen matrix) and return their result by value, so a result
// never refers to the graph it came from and calling them on a const graph from several threads is safe.
// Graph<Matrix>::laplacian() and friends are these functions applied to the graph's weights.
//
//   degrees(W)                      d = W 1                (row sums: the out-degree if W is not symmetric)
//   laplacian(W)                    L = D - W              (a self-loop does not count)
//   normalizedWeight(W)             D^-1/2 W D^-1/2
//   normalizedLaplacian(W)          D^-1/2 L D^-1/2
//   asymmetricNormalizedWeight(W)   D^-1 W                 (the random-walk matrix)
//
// degrees and laplacian keep the scalar of W; the normalized ones are in float_of<scalar>. A node of degree
// <= 0 is treated as isolated: its factor in D^-1/2 or D^-1 is 0.
//

#ifndef LIBGSP_UTILS_GRAPHMATRICES_H
#define LIBGSP_UTILS_GRAPHMATRICES_H
#pragma once

#include <cmath>
#include <vector>

#include <Eigen/Core>
#include <Eigen/SparseCore>

#include "libgsp/utils/Types.h"

namespace gsp::matrix {

namespace detail {

template <class Matrix>
inline constexpr bool is_dense_v = gsp::types::is_eigen_dense<Matrix>::value;
template <class Matrix>
inline constexpr bool is_sparse_v = gsp::types::is_eigen_sparse<Matrix>::value;

// d^-1 and d^-1/2, with 0 where d <= 0
template <class Float, class Vector>
Eigen::Matrix<Float, Eigen::Dynamic, 1> inverseDegrees(const Vector& d) {
    return d.template cast<Float>().unaryExpr([](Float x) -> Float { return x > Float(0) ? Float(1) / x : Float(0); });
}

template <class Float, class Vector>
Eigen::Matrix<Float, Eigen::Dynamic, 1> inverseSqrtDegrees(const Vector& d) {
    return d.template cast<Float>().unaryExpr([](Float x) -> Float { return x > Float(0) ? Float(1) / std::sqrt(x) : Float(0); });
}

// N <- diag(s) N diag(s)
template <class FloatMatrix, class Vector>
void scaleBothSides(FloatMatrix& N, const Vector& s) {
    if constexpr (is_dense_v<FloatMatrix>) {
        N = N.array().rowwise() * s.transpose().array();
        N = N.array().colwise() * s.array();
    } else {
        for (int k = 0; k < N.outerSize(); ++k)
            for (typename FloatMatrix::InnerIterator it(N, k); it; ++it) it.valueRef() *= s[it.row()] * s[it.col()];
    }
}

// N <- diag(s) N
template <class FloatMatrix, class Vector>
void scaleRows(FloatMatrix& N, const Vector& s) {
    if constexpr (is_dense_v<FloatMatrix>) {
        N = N.array().colwise() * s.array();
    } else {
        for (int k = 0; k < N.outerSize(); ++k)
            for (typename FloatMatrix::InnerIterator it(N, k); it; ++it) it.valueRef() *= s[it.row()];
    }
}

// L = D - W for the given degrees d of W
template <class Matrix, class Vector>
Matrix laplacianFromDegrees(const Matrix& W, const Vector& d) {
    using Scalar = gsp::types::elem_t<Matrix>;
    static_assert(is_dense_v<Matrix> || is_sparse_v<Matrix>, "laplacian: Matrix must be an Eigen dense Matrix or SparseMatrix");
    if constexpr (is_dense_v<Matrix>) {
        Matrix L = -W;
        L.diagonal().array() += d.array();
        return L;
    } else {
        const int n = static_cast<int>(W.rows());
        std::vector<Eigen::Triplet<Scalar>> triplets;
        triplets.reserve(static_cast<size_t>(W.nonZeros()) + static_cast<size_t>(n));
        for (int k = 0; k < W.outerSize(); ++k)
            for (typename Matrix::InnerIterator it(W, k); it; ++it)
                if (it.row() != it.col()) triplets.emplace_back(it.row(), it.col(), static_cast<Scalar>(-it.value()));
        for (int i = 0; i < n; ++i) triplets.emplace_back(i, i, static_cast<Scalar>(d[i]) - static_cast<Scalar>(W.coeff(i, i)));
        Matrix L(n, n);
        L.setFromTriplets(triplets.begin(), triplets.end());
        L.makeCompressed();
        return L;
    }
}

} // namespace detail

template <class Matrix>
gsp::types::densevector_m<Matrix> degrees(const Matrix& W) {
    return W * gsp::types::densevector_m<Matrix>::Ones(W.cols());
}

template <class Matrix>
Matrix laplacian(const Matrix& W) {
    return detail::laplacianFromDegrees(W, degrees(W));
}

template <class Matrix>
gsp::types::matrix_float_t<Matrix> normalizedWeight(const Matrix& W) {
    using Float = gsp::types::float_of<gsp::types::elem_t<Matrix>>;
    gsp::types::matrix_float_t<Matrix> N = W.template cast<Float>();
    detail::scaleBothSides(N, detail::inverseSqrtDegrees<Float>(degrees(W)));
    return N;
}

template <class Matrix>
gsp::types::matrix_float_t<Matrix> normalizedLaplacian(const Matrix& W) {
    using Float = gsp::types::float_of<gsp::types::elem_t<Matrix>>;
    const auto d = degrees(W);
    gsp::types::matrix_float_t<Matrix> N = detail::laplacianFromDegrees(W, d).template cast<Float>();
    detail::scaleBothSides(N, detail::inverseSqrtDegrees<Float>(d));
    return N;
}

template <class Matrix>
gsp::types::matrix_float_t<Matrix> asymmetricNormalizedWeight(const Matrix& W) {
    using Float = gsp::types::float_of<gsp::types::elem_t<Matrix>>;
    gsp::types::matrix_float_t<Matrix> N = W.template cast<Float>();
    detail::scaleRows(N, detail::inverseDegrees<Float>(degrees(W)));
    return N;
}

} // namespace gsp::matrix

#endif // LIBGSP_UTILS_GRAPHMATRICES_H
