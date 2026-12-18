// The signals of libgsp for Python, with polybind and without numpy or scipy (the casters of nanobind/eigen are not used: they ask numpy).
//
//   - SignalMask       which values of a signal are there (the others are "missing")
//   - SignalFloat, SignalDouble   a vector of numbers and its mask; `Signal` is SignalDouble. A missing value is None: Signal([1.0, None, 3.0])
//   - SparseGraphSignal, DenseGraphSignal   a signal on the nodes of a graph (the signal has as many values as the graph has nodes)
//
// What the functions of the two signals have in common is registered once (polybind::def_dispatch): a method of each class and a
// function of the module, and what makes a new signal gives back one of the same type; `*_inplace` changes the signal and gives it back.
// Vectors come out as an Array (the buffer protocol, DLPack, .numpy(): graph_kinds.hpp), a copy of the values: a signal that changes
// later does not change what was given. They go in as a buffer of exactly the type of the signal (float64 for SignalDouble, float32
// for SignalFloat: another type is not converted) or as a list/tuple of numbers. A matrix goes in as a 2-D buffer, as lists of lists,
// or as the COO triple (rows, cols, values) that a SparseGraph gives (the shape is then (size, size), or `shape=(rows, cols)`).

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/operators.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "libgsp/Graph.h"
#include "libgsp/GraphSignal.h"
#include "libgsp/Signal.h"
#include "signal_kinds.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace {

const char* const kNotConverted =
    "a buffer of exactly the type of the signal (float64 for SignalDouble, float32 for SignalFloat) or a list of numbers: other types are not converted";

template <class T>
using vec_view = nb::ndarray<const T, nb::ndim<1>, nb::device::cpu>;
template <class T>
using mat_view = nb::ndarray<const T, nb::ndim<2>, nb::device::cpu>;
using index_view = nb::ndarray<const std::int64_t, nb::ndim<1>, nb::device::cpu>;

bool is_list(nb::handle h) { return PyList_Check(h.ptr()) != 0; }
bool is_tuple(nb::handle h) { return PyTuple_Check(h.ptr()) != 0; }
bool is_seq(nb::handle h) { return is_list(h) || is_tuple(h); }
std::size_t seq_size(nb::handle h) { return static_cast<std::size_t>(is_list(h) ? PyList_Size(h.ptr()) : PyTuple_Size(h.ptr())); }
nb::handle seq_item(nb::handle h, std::size_t i) {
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
            m(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = p[static_cast<std::int64_t>(i) * a.stride(0) + static_cast<std::int64_t>(j) * a.stride(1)];
    return m;
}

// lists (or tuples) of numbers, and None for a value that is missing; only those, an other sequence is not converted
template <class T>
std::vector<std::optional<T>> optionals_of(nb::handle values) {
    if (!is_seq(values)) throw nb::type_error(kNotConverted);
    std::vector<std::optional<T>> out(seq_size(values));
    for (std::size_t i = 0; i < out.size(); ++i) {
        nb::handle item = seq_item(values, i);
        if (item.is_none()) continue;
        T value{};
        if (!nb::try_cast(item, value)) throw nb::type_error("the values of a signal are numbers (or None for a missing one)");
        out[i] = value;
    }
    return out;
}

template <class T>
Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> matrix_of_lists(nb::handle rows) {
    if (!is_seq(rows)) throw nb::type_error("a matrix is a 2-D buffer, lists of lists of numbers, or the COO triple (rows, cols, values)");
    const std::size_t m = seq_size(rows);
    const std::size_t n = m == 0 ? 0 : (is_seq(seq_item(rows, 0)) ? seq_size(seq_item(rows, 0)) : 0);
    Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> out(static_cast<Eigen::Index>(m), static_cast<Eigen::Index>(n));
    for (std::size_t i = 0; i < m; ++i) {
        nb::handle row = seq_item(rows, i);
        if (!is_seq(row)) throw nb::type_error("a matrix is a 2-D buffer, lists of lists of numbers, or the COO triple (rows, cols, values)");
        if (seq_size(row) != n) throw std::invalid_argument("every row of a matrix needs as many numbers as the first one");
        for (std::size_t j = 0; j < n; ++j) {
            T value{};
            if (!nb::try_cast(seq_item(row, j), value)) throw nb::type_error("the entries of a matrix are numbers");
            out(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = value;
        }
    }
    return out;
}

template <class T>
Eigen::SparseMatrix<T> coo_of(const index_view& rows, const index_view& cols, const vec_view<T>& values, std::size_t default_size,
                              const std::optional<std::tuple<std::size_t, std::size_t>>& shape) {
    if (rows.shape(0) != cols.shape(0) || rows.shape(0) != values.shape(0))
        throw std::invalid_argument("the COO triple (rows, cols, values) has three arrays of one length");
    const std::size_t nrows = shape ? std::get<0>(*shape) : default_size;
    const std::size_t ncols = shape ? std::get<1>(*shape) : default_size;
    std::vector<Eigen::Triplet<T>> triplets;
    triplets.reserve(rows.shape(0));
    for (std::size_t k = 0; k < rows.shape(0); ++k) {
        const std::int64_t i = rows.data()[static_cast<std::int64_t>(k) * rows.stride(0)];
        const std::int64_t j = cols.data()[static_cast<std::int64_t>(k) * cols.stride(0)];
        if (i < 0 || j < 0 || static_cast<std::size_t>(i) >= nrows || static_cast<std::size_t>(j) >= ncols)
            throw std::invalid_argument("an index of the COO triple is out of the shape of the matrix");
        triplets.emplace_back(static_cast<int>(i), static_cast<int>(j), values.data()[static_cast<std::int64_t>(k) * values.stride(0)]);
    }
    Eigen::SparseMatrix<T> m(static_cast<Eigen::Index>(nrows), static_cast<Eigen::Index>(ncols));
    m.setFromTriplets(triplets.begin(), triplets.end());
    return m;
}

using shape_t = std::optional<std::tuple<std::size_t, std::size_t>>;

template <class T>
using coo_t = std::tuple<index_view, index_view, vec_view<T>>;

// Python indexes: negative ones count from the end; one that is out of range becomes -1, which the signal (or the mask) refuses
// with an IndexError (it is never narrowed into a valid index)
int index_of(std::int64_t i, std::size_t size) {
    if (i < 0) i += static_cast<std::int64_t>(size);
    return (i < 0 || i >= static_cast<std::int64_t>(size)) ? -1 : static_cast<int>(i);
}

template <class T>
nb::class_<gsp::Signal<T>> bind_signal_class(nb::module_& m, const char* name) {
    using S = gsp::Signal<T>;
    using Dense = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;
    nb::class_<S> cls(m, name);
    cls.def(
           "__init__",
           [](S* self, int size) {
               if (size < 0) throw std::invalid_argument("the size of a signal is not negative");
               new (self) S(size);
           },
           "size"_a = 0)
        .def(
            "__init__",
            [](S* self, const vec_view<T>& values, const std::optional<gsp::SignalMask>& mask) {
                auto v = vector_of<T>(values);
                if (mask) new (self) S(v, *mask);
                else new (self) S(v);
            },
            nb::arg("values").noconvert(), "mask"_a = nb::none())
        .def("__init__", [](S* self, nb::object values) { new (self) S(optionals_of<T>(values)); }, "values"_a)
        .def("resize", [](S& s, int size) {
            if (size < 0) throw std::invalid_argument("the size of a signal is not negative");
            s.resize(size);
        }, "size"_a)
        .def("size", &S::size)
        .def("__len__", &S::size)
        .def_prop_ro("mask", [](const S& s) -> gsp::SignalMask { return s.mask(); })
        .def("set_mask", nb::overload_cast<gsp::SignalMask>(&S::setMask), "mask"_a)
        .def("set_mask", nb::overload_cast<uint32_t, bool>(&S::setMask), "idx"_a, "value"_a)
        .def("get", [](const S& s, std::int64_t i) { return s.get(index_of(i, s.size())); }, "idx"_a)
        .def("set", [](S& s, std::int64_t i, const std::optional<T>& v) -> S& { s.set(index_of(i, s.size()), v); return s; }, "idx"_a, "value"_a,
             nb::rv_policy::reference)
        .def("__getitem__", [](const S& s, std::int64_t i) { return s.get(index_of(i, s.size())); })
        .def("__setitem__", [](S& s, std::int64_t i, const std::optional<T>& v) { s.set(index_of(i, s.size()), v); })
        // a matrix times the signal: a 2-D buffer, lists of lists, or the COO triple of a SparseGraph
        .def("mul", [](const S& s, const mat_view<T>& matrix) { return s.mul(matrix_of<T>(matrix)); }, nb::arg("matrix").noconvert())
        .def("mul", [](const S& s, const coo_t<T>& coo, const shape_t& shape) {
            return s.mul(coo_of<T>(std::get<0>(coo), std::get<1>(coo), std::get<2>(coo), s.size(), shape));
        }, nb::arg("coo").noconvert(), "shape"_a = nb::none())
        .def("mul", [](const S& s, nb::object rows) { return s.mul(matrix_of_lists<T>(rows)); }, "matrix"_a)
        .def("mul_inplace", [](S& s, const mat_view<T>& matrix) -> S& { s.imul(matrix_of<T>(matrix)); return s; }, nb::arg("matrix").noconvert(),
             nb::rv_policy::reference)
        .def("mul_inplace", [](S& s, const coo_t<T>& coo, const shape_t& shape) -> S& {
            s.imul(coo_of<T>(std::get<0>(coo), std::get<1>(coo), std::get<2>(coo), s.size(), shape));
            return s;
        }, nb::arg("coo").noconvert(), "shape"_a = nb::none(), nb::rv_policy::reference)
        .def("mul_inplace", [](S& s, nb::object rows) -> S& { s.imul(matrix_of_lists<T>(rows)); return s; }, "matrix"_a, nb::rv_policy::reference)
        // element-wise, with the masks combined (a missing value stays missing)
        .def("__add__", [](const S& a, const S& b) { return a + b; }, nb::is_operator())
        .def("__sub__", [](const S& a, const S& b) { return a - b; }, nb::is_operator())
        .def("__mul__", [](const S& a, const S& b) { return a * b; }, nb::is_operator())
        .def("__truediv__", [](const S& a, const S& b) { return a / b; }, nb::is_operator())
        .def("__iadd__", [](S& a, const S& b) -> S& { a += b; return a; }, nb::is_operator(), nb::rv_policy::none)
        .def("__isub__", [](S& a, const S& b) -> S& { a -= b; return a; }, nb::is_operator(), nb::rv_policy::none)
        .def("__imul__", [](S& a, const S& b) -> S& { a *= b; return a; }, nb::is_operator(), nb::rv_policy::none)
        .def("__itruediv__", [](S& a, const S& b) -> S& { a /= b; return a; }, nb::is_operator(), nb::rv_policy::none)
        .def("__repr__", [name](const S& s) {
            nb::list values = polybind::nanobind_backend::kind<std::vector<std::optional<T>>>::wrap(s.vector());
            return std::string(name) + "(" + nb::cast<std::string>(nb::repr(values)) + ")";
        });
    return cls;
}

template <class Matrix>
void bind_graph_signal(nb::module_& m, const char* name) {
    using G = gsp::Graph<Matrix>;
    using GS = gsp::GraphSignal<Matrix, double>;
    nb::class_<GS>(m, name)
        // the graph is not copied: the signal keeps it alive
        .def(nb::init<const G&, const gsp::Signal<double>&>(), "graph"_a, "signal"_a, nb::keep_alive<1, 2>())
        .def_prop_ro("graph", [](const GS& gs) -> const G& { return gs.graph(); }, nb::rv_policy::reference_internal)
        .def_prop_ro("signal", [](GS& gs) -> gsp::Signal<double>& { return gs.signal(); }, nb::rv_policy::reference_internal)
        .def("__repr__", [name](const GS& gs) {
            return std::string(name) + "(num_nodes=" + std::to_string(gs.graph().numNodes()) + ")";
        });
}

}  // namespace

void bind_signals(nb::module_& m) {
    nb::class_<gsp::SignalMask>(m, "SignalMask")
        .def(nb::init<uint32_t>(), "size"_a = 0)
        .def(
            "__init__",
            [](gsp::SignalMask* self, nb::object values) {  // [True, False, True]: False is a missing value
                if (!is_seq(values)) throw nb::type_error("a mask is a size or a list of booleans");
                const std::size_t n = seq_size(values);
                new (self) gsp::SignalMask(static_cast<uint32_t>(n));
                for (std::size_t i = 0; i < n; ++i) {
                    bool value = true;
                    if (!nb::try_cast(seq_item(values, i), value, /*convert=*/false)) throw nb::type_error("a mask is a list of booleans");
                    if (!value) self->set(static_cast<uint32_t>(i), false);
                }
            },
            "values"_a)
        .def("resize", &gsp::SignalMask::resize)
        .def("set", &gsp::SignalMask::set, "idx"_a, "value"_a)
        .def("at", &gsp::SignalMask::at, "idx"_a)
        .def("size", &gsp::SignalMask::size)
        .def("__len__", &gsp::SignalMask::size)
        .def("nnz", &gsp::SignalMask::nnz)
        .def("__getitem__", [](const gsp::SignalMask& mask, std::int64_t i) { return mask.at(static_cast<uint32_t>(index_of(i, mask.size()))); })
        .def("__setitem__", [](gsp::SignalMask& mask, std::int64_t i, bool value) { mask.set(static_cast<uint32_t>(index_of(i, mask.size())), value); })
        .def("tolist", [](const gsp::SignalMask& mask) {
            nb::list out;
            for (uint32_t i = 0; i < mask.size(); ++i) out.append(mask.at(i));
            return out;
        })
        .def("__add__", [](const gsp::SignalMask& a, const gsp::SignalMask& b) { return a + b; }, nb::is_operator())
        .def("__iadd__", [](gsp::SignalMask& a, const gsp::SignalMask& b) -> gsp::SignalMask& { a += b; return a; }, nb::is_operator(),
             nb::rv_policy::none)
        .def("__str__", &gsp::SignalMask::str)
        .def("__repr__", [](const gsp::SignalMask& mask) { return "SignalMask(" + mask.str() + ")"; });

    auto sf = bind_signal_class<float>(m, "SignalFloat");
    auto sd = bind_signal_class<double>(m, "SignalDouble");
    m.attr("Signal") = sd;

    auto both = [&] { return polybind::in(sf, sd); };

    // the values: a copy as an Array (a masked value is 0), or as a list (a masked value is None)
    polybind::def_dispatch(m, both(), "values", gsp_py::signal_kinds, [](const auto& s) { return s.signal(); }, "s"_a);
    polybind::def_dispatch(m, both(), "to_list", gsp_py::signal_kinds, [](const auto& s) { return s.vector(); }, "s"_a);

    // a new signal, of the same type
    polybind::def_dispatch(m, both(), "compressed", gsp_py::signal_kinds, [](const auto& s) { return s.compressed(); }, "s"_a);
    polybind::def_dispatch(m, both(), "add", gsp_py::signal_kinds, [](const auto& a, const auto& b) { return a + b; }, "s"_a, "other"_a);
    polybind::def_dispatch(m, both(), "sub", gsp_py::signal_kinds, [](const auto& a, const auto& b) { return a - b; }, "s"_a, "other"_a);
    polybind::def_dispatch(m, both(), "multiply", gsp_py::signal_kinds, [](const auto& a, const auto& b) { return a * b; }, "s"_a, "other"_a);
    polybind::def_dispatch(m, both(), "divide", gsp_py::signal_kinds, [](const auto& a, const auto& b) { return a / b; }, "s"_a, "other"_a);

    // changes the signal and gives it back
    polybind::def_dispatch(m, both(), "add_inplace", gsp_py::signal_kinds, [](auto& a, const auto& b) { a += b; }, "s"_a, "other"_a);
    polybind::def_dispatch(m, both(), "sub_inplace", gsp_py::signal_kinds, [](auto& a, const auto& b) { a -= b; }, "s"_a, "other"_a);
    polybind::def_dispatch(m, both(), "multiply_inplace", gsp_py::signal_kinds, [](auto& a, const auto& b) { a *= b; }, "s"_a, "other"_a);
    polybind::def_dispatch(m, both(), "divide_inplace", gsp_py::signal_kinds, [](auto& a, const auto& b) { a /= b; }, "s"_a, "other"_a);

    bind_graph_signal<gsp::sparsematrix>(m, "SparseGraphSignal");
    bind_graph_signal<gsp::densematrix>(m, "DenseGraphSignal");
}
