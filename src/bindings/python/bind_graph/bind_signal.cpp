// The signals of libgsp for Python, with connective and without numpy or scipy (the casters of nanobind/eigen are not used: they ask numpy).
//
//   - SignalMask       which values of a signal are there (the others are "missing")
//   - SignalFloat, SignalDouble   a vector of numbers and its mask; `Signal` is SignalDouble. A missing value is None: Signal([1.0, None, 3.0])
//   - shift, dirichlet_energy, total_variation, interpolate   a signal on the nodes of a graph
//
// What the functions of the two signals have in common is registered once (connective::def_dispatch): a method of each class and a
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
#include "libgsp/algorithms/SignalOps.h"
#include "shift_names.hpp"
#include "libgsp/Signal.h"
#include "buffers.hpp"
#include "signal_kinds.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace {

const char* const kNotConverted =
    "a buffer of exactly the type of the signal (float64 for SignalDouble, float32 for SignalFloat) or a list of numbers: other types are not converted";

using gsp_py::index_view;
using gsp_py::is_seq;
using gsp_py::mat_view;
using gsp_py::matrix_of;
using gsp_py::matrix_of_lists;
using gsp_py::seq_item;
using gsp_py::seq_size;
using gsp_py::vec_view;
using gsp_py::vector_of;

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

// the matrix of a SparseArray or of a scipy.sparse matrix (csr or csc); its values must have the signal's dtype
template <class T>
using sparse_t = connective::sparse_input<T, int>;

template <class T>
Eigen::SparseMatrix<T> matrix_of(const sparse_t<T>& a) {
    using Rows = connective::sparse_kind<gsp_py::EigenSparseTraits<Eigen::RowMajor, int>, T>;
    using Cols = connective::sparse_kind<gsp_py::EigenSparseTraits<Eigen::ColMajor, int>, T>;
    if (a.format == "csr") return Eigen::SparseMatrix<T>(Rows::make_view(a));
    return Cols::make_view(a);
}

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
        // a SparseArray (or a scipy.sparse matrix) carries its own shape
        .def("mul", [](const S& s, const sparse_t<T>& a) {
            return s.mul(matrix_of<T>(a));
        }, "matrix"_a)
        .def("mul", [](const S& s, nb::object rows) { return s.mul(matrix_of_lists<T>(rows)); }, "matrix"_a)
        .def("mul_inplace", [](S& s, const mat_view<T>& matrix) -> S& { s.imul(matrix_of<T>(matrix)); return s; }, nb::arg("matrix").noconvert(),
             nb::rv_policy::reference)
        .def("mul_inplace", [](S& s, const coo_t<T>& coo, const shape_t& shape) -> S& {
            s.imul(coo_of<T>(std::get<0>(coo), std::get<1>(coo), std::get<2>(coo), s.size(), shape));
            return s;
        }, nb::arg("coo").noconvert(), "shape"_a = nb::none(), nb::rv_policy::reference)
        .def("mul_inplace", [](S& s, const sparse_t<T>& a) -> S& {
            s.imul(matrix_of<T>(a));
            return s;
        }, "matrix"_a, nb::rv_policy::reference)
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
            nb::list values = connective::nanobind_backend::kind<std::vector<std::optional<T>>>::wrap(s.vector());
            return std::string(name) + "(" + nb::cast<std::string>(nb::repr(values)) + ")";
        });
    return cls;
}

template <class G, class T>
void bind_shift(nb::module_& m) {
    m.def("shift", [](const G& g, const gsp::Signal<T>& s, const std::string& type) {
        return gsp::shift(g, s, gsp_py::shift_from_name(type));
    }, "graph"_a, "signal"_a, "type"_a = "weights");
}

template <class T>
void bind_signal_ops(nb::module_& m) {
    bind_shift<gsp::SparseGraph, T>(m);
    bind_shift<gsp::DenseGraph, T>(m);
    m.def("dirichlet_energy", &gsp::dirichletEnergy<T>, "graph"_a, "signal"_a);
    m.def("total_variation", &gsp::totalVariation<T>, "graph"_a, "signal"_a);
    m.def("interpolate", &gsp::interpolate<T>, "graph"_a, "signal"_a);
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

    auto both = [&] { return connective::in(sf, sd); };

    // a signal on the nodes of a graph; the result has the scalar of the signal
    bind_signal_ops<float>(m);
    bind_signal_ops<double>(m);

    // the values: a copy as an Array (a masked value is 0), or as a list (a masked value is None)
    connective::def_dispatch(m, both(), "values", gsp_py::signal_kinds, [](const auto& s) {
        return typename std::decay_t<decltype(s)>::VectorT(s.masked().signal());
    }, "s"_a);
    connective::def_dispatch(m, both(), "to_list", gsp_py::signal_kinds, [](const auto& s) { return s.vector(); }, "s"_a);

    // a copy with another value type. "float32"/"float64", or a numpy dtype; Python's float is float64, as for numpy.
    const auto astype = [](const auto& signal, const nb::object& dtype) -> nb::object {
        std::string name;
        if (nb::isinstance<nb::str>(dtype)) name = nb::cast<std::string>(dtype);
        else if (dtype.is(nb::handle(reinterpret_cast<PyObject*>(&PyFloat_Type)))) name = "float64";
        else if (nb::hasattr(dtype, "__name__")) name = nb::cast<std::string>(dtype.attr("__name__"));
        else if (nb::hasattr(dtype, "name")) name = nb::cast<std::string>(dtype.attr("name"));
        if (name == "float32") return nb::cast(signal.template astype<float>());
        if (name == "float64") return nb::cast(signal.template astype<double>());
        throw nb::type_error("a signal is float32 or float64");
    };
    sf.def("astype", [astype](const gsp::Signal<float>& x, const nb::object& dtype) { return astype(x, dtype); }, "dtype"_a);
    sd.def("astype", [astype](const gsp::Signal<double>& x, const nb::object& dtype) { return astype(x, dtype); }, "dtype"_a);

    // a new signal, of the same type
    connective::def_dispatch(m, both(), "masked", gsp_py::signal_kinds, [](const auto& s) { return s.masked(); }, "s"_a);
    connective::def_dispatch(m, both(), "compressed", gsp_py::signal_kinds, [](const auto& s) { return s.compressed(); }, "s"_a);
    connective::def_dispatch(m, both(), "add", gsp_py::signal_kinds, [](const auto& a, const auto& b) { return a + b; }, "s"_a, "other"_a);
    connective::def_dispatch(m, both(), "sub", gsp_py::signal_kinds, [](const auto& a, const auto& b) { return a - b; }, "s"_a, "other"_a);
    connective::def_dispatch(m, both(), "multiply", gsp_py::signal_kinds, [](const auto& a, const auto& b) { return a * b; }, "s"_a, "other"_a);
    connective::def_dispatch(m, both(), "divide", gsp_py::signal_kinds, [](const auto& a, const auto& b) { return a / b; }, "s"_a, "other"_a);

    // changes the signal and gives it back
    connective::def_dispatch(m, both(), "add_inplace", gsp_py::signal_kinds, [](auto& a, const auto& b) { a += b; }, "s"_a, "other"_a);
    connective::def_dispatch(m, both(), "sub_inplace", gsp_py::signal_kinds, [](auto& a, const auto& b) { a -= b; }, "s"_a, "other"_a);
    connective::def_dispatch(m, both(), "multiply_inplace", gsp_py::signal_kinds, [](auto& a, const auto& b) { a *= b; }, "s"_a, "other"_a);
    connective::def_dispatch(m, both(), "divide_inplace", gsp_py::signal_kinds, [](auto& a, const auto& b) { a /= b; }, "s"_a, "other"_a);

}
