#pragma once

// The kinds of data the graph functions of Python work on (connective): the two graphs, and the matrices they give back.
//
// Nothing here needs numpy (or scipy, or torch): a matrix is given to Python as a connective `Array`, a view of the memory of the
// result (no copy) with
//   - the buffer protocol: memoryview(x), and numpy.asarray(x) without a copy when the user has numpy;
//   - DLPack: x.__dlpack__(): torch.from_dlpack(x), numpy.from_dlpack(x), ...;
//   - x.numpy(): numpy.asarray(x) on request (an ImportError that says so without numpy), as a PyTorch tensor has;
//   - shape, strides, dtype, tolist(), x[i, j].
// What is given:
//   - a dense matrix is a 2-D Array (float64) and a vector a 1-D one; they are stored the way Eigen stores them (by columns),
//     with the strides that say so: nothing is copied or transposed, and numpy sees a Fortran-ordered array;
//   - a sparse matrix is a connective `SparseArray`: CSR or CSC (the way Eigen stores it) with data, indices, indptr (views, no
//     copy), shape and nnz; .tocoo() gives rows, cols, data, and .to_scipy() imports scipy only when called.
// Both are the result of the call, not a view of the graph: a graph that changes later does not change what was given.

#include <nanobind/nanobind.h>

#include <Eigen/Core>
#include <Eigen/SparseCore>
#include <cstddef>
#include <cstdint>
#include <connective/dispatch.hpp>
#include <connective/nanobind.hpp>
#include <vector>

#include "libgsp/Graph.h"

// the graphs: a class bound by nanobind, move-only
template <>
struct connective::nanobind_backend::kind<gsp::SparseGraph> : connective::class_kind<gsp::SparseGraph> {};
template <>
struct connective::nanobind_backend::kind<gsp::DenseGraph> : connective::class_kind<gsp::DenseGraph> {};

namespace gsp_py {
inline constexpr connective::kinds<gsp::SparseGraph, gsp::DenseGraph> graph_kinds{};
}

// a dense matrix or vector, as an Array over the matrix itself (moved to the heap, kept alive by the Array)
template <class S, int R, int C, int O, int MR, int MC>
struct connective::nanobind_backend::kind<Eigen::Matrix<S, R, C, O, MR, MC>> {
    using matrix = Eigen::Matrix<S, R, C, O, MR, MC>;
    using new_ret = nanobind::object;
    static constexpr auto new_policy = nanobind::rv_policy::automatic;
    static new_ret wrap(matrix&& m) {
        auto* owned = new matrix(std::move(m));
        nanobind::capsule owner(owned, [](void* p) noexcept { delete static_cast<matrix*>(p); });
        const std::size_t rows = static_cast<std::size_t>(owned->rows());
        const std::size_t cols = static_cast<std::size_t>(owned->cols());
        if constexpr (C == 1) {
            const std::size_t shape[1] = {rows};
            return connective::make_array<S>(owned->data(), 1, shape, owner);
        } else {
            const std::size_t shape[2] = {rows, cols};
            // strides in elements, as Eigen stores it
            const std::int64_t strides[2] = {(O & Eigen::RowMajor) ? std::int64_t(cols) : 1, (O & Eigen::RowMajor) ? 1 : std::int64_t(rows)};
            return connective::make_array<S>(owned->data(), 2, shape, owner, strides);
        }
    }
};

namespace gsp_py {
// Eigen's compressed storage, for connective::sparse_kind
template <int O, class I>
struct EigenSparseTraits {
    template <class T>
    using matrix = Eigen::SparseMatrix<T, O, I>;
    using index = I;
    static constexpr const char* format = (O & Eigen::RowMajor) ? "csr" : "csc";
    template <class T> static void compress(matrix<T>& m) { m.makeCompressed(); }
    template <class T> static std::size_t rows(const matrix<T>& m) { return static_cast<std::size_t>(m.rows()); }
    template <class T> static std::size_t cols(const matrix<T>& m) { return static_cast<std::size_t>(m.cols()); }
    template <class T> static std::size_t nnz(const matrix<T>& m) { return static_cast<std::size_t>(m.nonZeros()); }
    template <class T> static T* values(matrix<T>& m) { return m.valuePtr(); }
    template <class T> static I* indices(matrix<T>& m) { return m.innerIndexPtr(); }
    template <class T> static I* indptr(matrix<T>& m) { return m.outerIndexPtr(); }
    // y = m x, x and y of k columns, stored by columns
    template <class T>
    static void matmul(const matrix<T>& m, const T* x, std::size_t k, T* y) {
        using Dense = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;
        Eigen::Map<Dense>(y, m.rows(), static_cast<Eigen::Index>(k)) =
            m * Eigen::Map<const Dense>(x, m.cols(), static_cast<Eigen::Index>(k));
    }
    // from triplets: the indices of an argument need not be sorted, and Eigen wants them sorted
    template <class T>
    static matrix<T> view(std::size_t nrows, std::size_t ncols, std::size_t count, const T* v, const I* ind, const I* ptr) {
        std::vector<Eigen::Triplet<T, I>> entries;
        entries.reserve(count);
        const std::size_t major = (O & Eigen::RowMajor) ? nrows : ncols;
        for (std::size_t k = 0; k < major; ++k)
            for (I at = ptr[k]; at < ptr[k + 1]; ++at) {
                const I outer = static_cast<I>(k), inner = ind[at];
                entries.emplace_back((O & Eigen::RowMajor) ? outer : inner, (O & Eigen::RowMajor) ? inner : outer, v[at]);
            }
        matrix<T> m(static_cast<Eigen::Index>(nrows), static_cast<Eigen::Index>(ncols));
        m.setFromTriplets(entries.begin(), entries.end());
        return m;
    }
};
}  // namespace gsp_py

// a sparse matrix, as a connective SparseArray
template <class S, int O, class I>
struct connective::nanobind_backend::kind<Eigen::SparseMatrix<S, O, I>> : connective::sparse_kind<gsp_py::EigenSparseTraits<O, I>, S> {};

namespace gsp_py {
// An Eigen vector, matrix or sparse matrix as the Python object its kind makes (an Array, or a SparseArray), for a binding that
// builds its results by hand (with the GIL held).
template <class M>
nanobind::object to_array(M&& m) {
    using K = connective::nanobind_backend::kind<std::decay_t<M>>;
    return nanobind::object(K::wrap(std::decay_t<M>(std::forward<M>(m))));
}
}  // namespace gsp_py
