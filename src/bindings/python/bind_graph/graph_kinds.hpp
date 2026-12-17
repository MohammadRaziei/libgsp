#pragma once

// The kinds of data the graph functions of Python work on (polybind): the two graphs, and the matrices they give back.
//
// Nothing here needs numpy (or scipy): a matrix is given to Python as a `memoryview` of the standard library, which numpy.asarray
// (and anything that reads the buffer protocol) reads without a copy when the user has it:
//   - a dense matrix is a 2-D memoryview (n x m, row-major, format 'd'), a vector a 1-D one;
//   - a sparse matrix is its COO triple `(rows, cols, values)`: three 1-D memoryviews (int64, int64, float64), sorted by row.
// Both are a copy of the matrix: a graph that changes later does not change what was given.

#include <nanobind/nanobind.h>

#include <Eigen/Core>
#include <Eigen/SparseCore>
#include <cstddef>
#include <cstdint>
#include <polybind/dispatch.hpp>
#include <polybind/nanobind.hpp>
#include <vector>

#include "libgsp/Graph.h"

// the graphs: a class bound by nanobind, move-only
template <>
struct polybind::nanobind_backend::kind<gsp::SparseGraph> : polybind::class_kind<gsp::SparseGraph> {};
template <>
struct polybind::nanobind_backend::kind<gsp::DenseGraph> : polybind::class_kind<gsp::DenseGraph> {};

namespace gsp_py {
inline constexpr polybind::kinds<gsp::SparseGraph, gsp::DenseGraph> graph_kinds{};
}

// a dense matrix or vector, as a memoryview (row-major: Eigen's column-major storage is copied into the order Python reads)
template <class S, int R, int C, int O, int MR, int MC>
struct polybind::nanobind_backend::kind<Eigen::Matrix<S, R, C, O, MR, MC>> {
    using matrix = Eigen::Matrix<S, R, C, O, MR, MC>;
    using new_ret = nanobind::object;
    static constexpr auto new_policy = nanobind::rv_policy::automatic;
    static new_ret wrap(matrix&& m) {
        const std::size_t rows = static_cast<std::size_t>(m.rows());
        const std::size_t cols = static_cast<std::size_t>(m.cols());
        std::vector<S> rowmajor(rows * cols);
        for (std::size_t i = 0; i < rows; ++i)
            for (std::size_t j = 0; j < cols; ++j) rowmajor[i * cols + j] = m(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j));
        if constexpr (C == 1) {
            const std::size_t shape[1] = {rows};
            return polybind::make_buffer<S>(rowmajor.data(), shape, 1);
        } else {
            const std::size_t shape[2] = {rows, cols};
            return polybind::make_buffer<S>(rowmajor.data(), shape, 2);
        }
    }
};

// a sparse matrix, as the triple (rows, cols, values) of its entries
template <class S, int O, class I>
struct polybind::nanobind_backend::kind<Eigen::SparseMatrix<S, O, I>> {
    using matrix = Eigen::SparseMatrix<S, O, I>;
    using new_ret = nanobind::tuple;
    static constexpr auto new_policy = nanobind::rv_policy::automatic;
    static new_ret wrap(matrix&& m) {
        std::vector<std::int64_t> rows, cols;
        std::vector<S> values;
        rows.reserve(static_cast<std::size_t>(m.nonZeros()));
        cols.reserve(rows.capacity());
        values.reserve(rows.capacity());
        for (int k = 0; k < m.outerSize(); ++k)
            for (typename matrix::InnerIterator it(m, k); it; ++it) {
                rows.push_back(it.row());
                cols.push_back(it.col());
                values.push_back(it.value());
            }
        const std::size_t shape[1] = {rows.size()};
        return nanobind::make_tuple(polybind::make_buffer<std::int64_t>(rows.data(), shape, 1),
                                    polybind::make_buffer<std::int64_t>(cols.data(), shape, 1),
                                    polybind::make_buffer<S>(values.data(), shape, 1));
    }
};
