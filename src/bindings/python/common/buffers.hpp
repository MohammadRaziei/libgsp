#pragma once

// How the bindings read what Python gives: a buffer of exactly the expected type (any strides), or a list/tuple of numbers. Nothing is
// converted behind the user's back (a float32 buffer is not a float64 one; a numpy array is not a list), and nothing here needs numpy:
// a buffer is whatever has the buffer protocol or DLPack (a memoryview, array.array seen as 2-D, a connective Array, numpy when installed).

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <Eigen/Core>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace gsp_py {

namespace nb = nanobind;

template <class T>
using vec_view = nb::ndarray<const T, nb::ndim<1>, nb::device::cpu>;
template <class T>
using mat_view = nb::ndarray<const T, nb::ndim<2>, nb::device::cpu>;
using index_view = nb::ndarray<const std::int64_t, nb::ndim<1>, nb::device::cpu>;

inline bool is_list(nb::handle h) { return PyList_Check(h.ptr()) != 0; }
inline bool is_tuple(nb::handle h) { return PyTuple_Check(h.ptr()) != 0; }
inline bool is_seq(nb::handle h) { return is_list(h) || is_tuple(h); }
inline std::size_t seq_size(nb::handle h) {
    return static_cast<std::size_t>(is_list(h) ? PyList_Size(h.ptr()) : PyTuple_Size(h.ptr()));
}
inline nb::handle seq_item(nb::handle h, std::size_t i) {
    return nb::handle(is_list(h) ? PyList_GetItem(h.ptr(), static_cast<Py_ssize_t>(i)) : PyTuple_GetItem(h.ptr(), static_cast<Py_ssize_t>(i)));
}

template <class T>
Eigen::Matrix<T, Eigen::Dynamic, 1> vector_of(const vec_view<T>& a) {
    Eigen::Matrix<T, Eigen::Dynamic, 1> v(static_cast<Eigen::Index>(a.shape(0)));
    const T* p = a.data();
    for (std::size_t i = 0; i < a.shape(0); ++i) v(static_cast<Eigen::Index>(i)) = p[static_cast<std::int64_t>(i) * a.stride(0)];
    return v;
}

template <class T>
Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> matrix_of(const mat_view<T>& a) {
    Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> m(static_cast<Eigen::Index>(a.shape(0)), static_cast<Eigen::Index>(a.shape(1)));
    const T* p = a.data();
    for (std::size_t i = 0; i < a.shape(0); ++i)
        for (std::size_t j = 0; j < a.shape(1); ++j)
            m(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) =
                p[static_cast<std::int64_t>(i) * a.stride(0) + static_cast<std::int64_t>(j) * a.stride(1)];
    return m;
}

// a matrix (m x n) from lists (or tuples) of lists of numbers; only those, any other sequence is not converted
template <class T>
Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> matrix_of_lists(nb::handle rows) {
    const char* wrong = "a matrix is a 2-D buffer, lists of lists of numbers, or the COO triple (rows, cols, values)";
    if (!is_seq(rows)) throw nb::type_error(wrong);
    const std::size_t m = seq_size(rows);
    const std::size_t n = m == 0 ? 0 : (is_seq(seq_item(rows, 0)) ? seq_size(seq_item(rows, 0)) : 0);
    Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> out(static_cast<Eigen::Index>(m), static_cast<Eigen::Index>(n));
    for (std::size_t i = 0; i < m; ++i) {
        nb::handle row = seq_item(rows, i);
        if (!is_seq(row)) throw nb::type_error(wrong);
        if (seq_size(row) != n) throw std::invalid_argument("every row of a matrix needs as many numbers as the first one");
        for (std::size_t j = 0; j < n; ++j) {
            T value{};
            if (!nb::try_cast(seq_item(row, j), value)) throw nb::type_error("the entries of a matrix are numbers");
            out(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = value;
        }
    }
    return out;
}

// a vector from a list (or tuple) of numbers
template <class T>
Eigen::Matrix<T, Eigen::Dynamic, 1> vector_of_list(nb::handle values) {
    if (!is_seq(values)) throw nb::type_error("a vector is a buffer of float64 or a list of numbers: other types are not converted");
    Eigen::Matrix<T, Eigen::Dynamic, 1> out(static_cast<Eigen::Index>(seq_size(values)));
    for (std::size_t i = 0; i < seq_size(values); ++i) {
        T value{};
        if (!nb::try_cast(seq_item(values, i), value)) throw nb::type_error("the entries of a vector are numbers");
        out(static_cast<Eigen::Index>(i)) = value;
    }
    return out;
}

}  // namespace gsp_py
