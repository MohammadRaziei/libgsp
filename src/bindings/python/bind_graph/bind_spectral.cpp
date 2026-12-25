// The graph Fourier transforms of libgsp for Python, with polybind and without numpy. They are part of the one extension module
// `libgsp.graph` (one copy of libgsp in the process, and the graphs, signals and Arrays they speak of are right there); `libgsp.spectral`
// is a Python file that gives the same names a place of their own.
//
// The two algorithms have the same three steps, and the class is the choice:
//     f = spectral.DenseGraphFourier(g)        # exact: init() does the eigendecomposition L = U diag(theta) U^T, O(n^3), O(n^2) memory
//     f = spectral.SparseGraphFourier(g)       # large sparse graphs, O(n log n) memory
//     f.set_tolerance(1e-4).set_seed(7)        # the builder of SparseGraphFourier: every set_...() returns f, before init()
//     f.init()                                  # when the time is spent; forward() and backward() run it if you did not
//     xhat = f.forward(x);  x = f.backward(xhat)
// Either kind of graph goes into either class (a SparseGraph into DenseGraphFourier is made dense, a DenseGraph into SparseGraphFourier
// sparse). GraphFourierTransform is what both are (isinstance): the code that transforms signals does not care which. What the algorithm
// decided and found is read from properties of the transform (f.method, f.reason, f.complete). shift and method are names ("laplacian", "shift_invert": any case, - or _) or the enum
// itself; an unknown name is a ValueError that lists the right ones.
// The transform belongs to the matrix as it was when it was made: a graph that changes later does not change it.
// Vectors and matrices come out as Arrays (buffer protocol, DLPack, .numpy(): graph_kinds.hpp) and go in as a float64 buffer or lists.
// The transform of a vector is a vector, of a matrix (columns: several signals) a matrix, of a Signal a Signal, of a GraphSignal a Signal.

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>

#include <algorithm>
#include <cctype>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "buffers.hpp"
#include "libgsp/GraphSignal.h"
#include "libgsp/spectral/GraphFourier.h"
#include "signal_kinds.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace gsp_py {

inline std::string normalized_name(std::string_view name) {
    std::string out;
    for (char c : name) out += (c == '-' || c == ' ') ? '_' : static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

inline gsp::ShiftType shift_from_name(std::string_view name) {
    const std::string n = normalized_name(name);
    if (n == "weights") return gsp::ShiftType::Weights;
    if (n == "laplacian") return gsp::ShiftType::Laplacian;
    if (n == "normalized_weights") return gsp::ShiftType::NormalizedWeights;
    if (n == "normalized_laplacian") return gsp::ShiftType::NormalizedLaplacian;
    throw std::invalid_argument("unknown shift \"" + std::string(name) + "\": use weights, laplacian, normalized_weights or normalized_laplacian");
}

inline gsp::FourierMethod method_from_name(std::string_view name) {
    const std::string n = normalized_name(name);
    if (n == "auto") return gsp::FourierMethod::Auto;
    if (n == "shift_invert") return gsp::FourierMethod::ShiftInvert;
    if (n == "band") return gsp::FourierMethod::Band;
    throw std::invalid_argument("unknown method \"" + std::string(name) + "\": use auto, shift_invert or band");
}

inline const char* method_name(gsp::FourierMethod m) {
    switch (m) {
        case gsp::FourierMethod::Auto: return "auto";
        case gsp::FourierMethod::ShiftInvert: return "shift_invert";
        case gsp::FourierMethod::Band: return "band";
    }
    return "auto";
}

// a method given as a name or as the enum itself
inline gsp::FourierMethod method_of(nb::handle h) {
    gsp::FourierMethod m;
    if (nb::try_cast(h, m, /*convert=*/false)) return m;
    std::string name;
    if (nb::try_cast(h, name, /*convert=*/false)) return method_from_name(name);
    throw nb::type_error("method is a name (\"auto\", \"shift_invert\", \"band\") or a FourierMethod");
}

// a shift given as a name or as the enum itself
inline gsp::ShiftType shift_of(nb::handle h) {
    gsp::ShiftType v;
    if (nb::try_cast(h, v, /*convert=*/false)) return v;
    std::string name;
    if (nb::try_cast(h, name, /*convert=*/false)) return shift_from_name(name);
    throw nb::type_error("shift is a name (\"weights\", \"laplacian\", \"normalized_weights\", \"normalized_laplacian\") or a ShiftType");
}

}  // namespace gsp_py

namespace {

using gsp_py::to_array;
using Transform = gsp::GraphFourierTransform;

template <class F>
auto without_gil(F&& f) {
    nb::gil_scoped_release release;
    return f();
}

// forward and backward share their shape: a vector, a matrix, lists, a Signal (and for forward a GraphSignal)
template <class Apply>
void def_transform(nb::class_<Transform>& cls, const char* name, Apply apply) {
    using Vec = Transform::densevector;
    using Mat = Transform::densematrix;
    cls.def(name, [apply](Transform& f, const gsp::Signal<double>& s) { return without_gil([&] { return apply(f, s); }); }, "signal"_a)
        .def(name, [apply](Transform& f, const gsp_py::vec_view<double>& x) {
                 Vec in = gsp_py::vector_of<double>(x);
                 return to_array(without_gil([&] { return apply(f, in); }));
             }, nb::arg("x").noconvert())
        .def(name, [apply](Transform& f, const gsp_py::mat_view<double>& x) {
                 Mat in = gsp_py::matrix_of<double>(x);
                 return to_array(without_gil([&] { return apply(f, in); }));
             }, nb::arg("x").noconvert())
        .def(name, [apply](Transform& f, nb::object x) {  // lists: [..] is a vector, [[..], ..] the columns' matrix
                 if (gsp_py::is_seq(x) && gsp_py::seq_size(x) > 0 && gsp_py::is_seq(gsp_py::seq_item(x, 0))) {
                     Mat in = gsp_py::matrix_of_lists<double>(x);
                     return to_array(without_gil([&] { return apply(f, in); }));
                 }
                 Vec in = gsp_py::vector_of_list<double>(x);
                 return to_array(without_gil([&] { return apply(f, in); }));
             }, "x"_a);
}

// a setter of the builder: the same function, snake_case, giving back the transform it was called on
template <class T>
void def_setter(nb::class_<gsp::SparseGraphFourier, Transform>& cls, const char* name, gsp::SparseGraphFourier& (gsp::SparseGraphFourier::*fn)(T), const char* arg) {
    cls.def(name, [fn](gsp::SparseGraphFourier& f, T value) -> gsp::SparseGraphFourier& { return (f.*fn)(value); }, nb::arg(arg), nb::rv_policy::reference);
}

}  // namespace

void bind_spectral(nb::module_& m) {

    nb::enum_<gsp::ShiftType>(m, "ShiftType", "The matrix of a graph that is diagonalized.")
        .value("weights", gsp::ShiftType::Weights)
        .value("laplacian", gsp::ShiftType::Laplacian)
        .value("normalized_weights", gsp::ShiftType::NormalizedWeights)
        .value("normalized_laplacian", gsp::ShiftType::NormalizedLaplacian);
    nb::enum_<gsp::FourierMethod>(m, "FourierMethod", "The algorithm of a graph Fourier transform.")
        .value("auto", gsp::FourierMethod::Auto)
        .value("shift_invert", gsp::FourierMethod::ShiftInvert)
        .value("band", gsp::FourierMethod::Band);

    // the interface and its algorithms
    nb::class_<Transform> transform(m, "GraphFourierTransform",
                                    "What DenseGraphFourier and SparseGraphFourier are: init(), forward(x) the spectrum of x, backward(xhat) the signal of a spectrum.");
    transform
        .def("init", [](Transform& f) -> Transform& {
            without_gil([&] { f.init(); return 0; });  // the time goes here (the eigendecomposition, the factorization); idempotent
            return f;
        }, nb::rv_policy::reference)
        .def_prop_ro("is_initialized", &Transform::isInitialized)
        .def_prop_ro("complete", [](const Transform& f) { return without_gil([&] { return f.complete(); }); })
        .def("size", &Transform::size)
        .def("coefficient_count", &Transform::coefficientCount)
        .def("theta", [](const Transform& f) { return to_array(Transform::densevector(f.theta())); })
        .def("spectral_order", [](const Transform& f) {
            const auto order = f.spectralOrder();
            Eigen::Matrix<std::int64_t, Eigen::Dynamic, 1> v(static_cast<Eigen::Index>(order.size()));
            for (std::size_t i = 0; i < order.size(); ++i) v(static_cast<Eigen::Index>(i)) = order[i];
            return to_array(std::move(v));
        });
    // a signal living on a graph (the graph itself is not used: the size is checked). Before def_transform: its last overload, the one
    // for lists, takes any object, so everything registered after it would never be tried.
    transform
        .def("forward", [](Transform& f, gsp::GraphSignal<gsp::sparsematrix, double>& gs) { return f.forward(gs); }, "graph_signal"_a)
        .def("forward", [](Transform& f, gsp::GraphSignal<gsp::densematrix, double>& gs) { return f.forward(gs); }, "graph_signal"_a);
    def_transform(transform, "forward", [](Transform& f, const auto& x) { return f.forward(x); });
    def_transform(transform, "backward", [](Transform& f, const auto& x) { return f.backward(x); });

    nb::class_<gsp::DenseGraphFourier, Transform> dense_engine(m, "DenseGraphFourier", "The exact transform, by the dense eigendecomposition (O(n^3) time, O(n^2) memory).");
    dense_engine
        .def("__init__", [](gsp::DenseGraphFourier* self, const gsp::DenseGraph& g, nb::object shift) {
            new (self) gsp::DenseGraphFourier(gsp::DenseGraphFourier::fromGraph(g, gsp_py::shift_of(shift)));
        }, "graph"_a, "shift"_a = "laplacian")
        .def("__init__", [](gsp::DenseGraphFourier* self, const gsp::SparseGraph& g, nb::object shift) {
            new (self) gsp::DenseGraphFourier(gsp::DenseGraphFourier::fromGraph(g, gsp_py::shift_of(shift)));
        }, "graph"_a, "shift"_a = "laplacian")
        .def("init", [](gsp::DenseGraphFourier& f) -> gsp::DenseGraphFourier& {
            without_gil([&] { f.init(); return 0; });
            return f;
        }, nb::rv_policy::reference)
        .def_prop_ro("lo", &gsp::DenseGraphFourier::lo)
        .def_prop_ro("hi", &gsp::DenseGraphFourier::hi)
        .def_prop_ro("psd", &gsp::DenseGraphFourier::psd)
        .def_prop_ro("basis", [](const gsp::DenseGraphFourier& f) { return to_array(Transform::densematrix(f.basis())); })
        .def("__repr__", [](const gsp::DenseGraphFourier& f) { return "DenseGraphFourier(size=" + std::to_string(f.size()) + ")"; });

    using Sparse = gsp::SparseGraphFourier;
    nb::class_<Sparse, Transform> sparse_engine(m, "SparseGraphFourier",
                                                "The transform of a large sparse graph (O(n log n) memory): exact or of a controlled error. "
                                                "The set_...() calls tune it, each returns it, and they come before init().");
    sparse_engine
        .def("__init__", [](Sparse* self, const gsp::SparseGraph& g, nb::object shift) {
            new (self) Sparse(Sparse::fromGraph(g, gsp_py::shift_of(shift)));
        }, "graph"_a, "shift"_a = "laplacian")
        .def("__init__", [](Sparse* self, const gsp::DenseGraph& g, nb::object shift) {
            new (self) Sparse(Sparse::fromGraph(g.toSparse(), gsp_py::shift_of(shift)));
        }, "graph"_a, "shift"_a = "laplacian")
        .def("init", [](Sparse& f) -> Sparse& {
            without_gil([&] { f.init(); return 0; });
            return f;
        }, nb::rv_policy::reference)
        .def_prop_ro("psd", &Sparse::psd)
        .def_prop_ro("lo", &Sparse::lo)
        .def_prop_ro("hi", &Sparse::hi)
        .def_prop_ro("fill_per_vertex", &Sparse::fillPerVertex)
        .def_prop_ro("fill_limit", &Sparse::fillLimit)
        .def_prop_ro("model_hours", &Sparse::modelHours)
        .def_prop_ro("window_size", &Sparse::windowSize)
        .def_prop_ro("windows", &Sparse::windows)
        .def_prop_ro("band_degree", &Sparse::bandDegree)
        .def_prop_ro("band_defect", &Sparse::bandDefect)
        .def_prop_ro("reduced_size", &Sparse::reducedSize)
        .def_prop_ro("twin_classes", &Sparse::twinClasses)
        .def_prop_ro("twin_vectors", &Sparse::twinVectors)
        .def_prop_ro("tiny_blocks", &Sparse::tinyBlocks)
        .def_prop_ro("tiny_vertices", &Sparse::tinyVertices)
        .def_prop_ro("solved_size", &Sparse::solvedSize)
        .def_prop_ro("kept", &Sparse::kept)
        .def_prop_ro("shortfall", &Sparse::shortfall)
        .def_prop_ro("block_fills", &Sparse::blockFills)
        .def("set_method", [](Sparse& f, nb::object method) -> Sparse& {
            f.setMethod(gsp_py::method_of(method));
            return f;
        }, "method"_a, nb::rv_policy::reference)
        .def_prop_ro("method", [](const Sparse& f) { return f.method(); })  // what init() decided (Auto before)
        .def_prop_ro("reason", [](const Sparse& f) { return f.reason(); })
        .def("__repr__", [](const Sparse& f) {
            return std::string("SparseGraphFourier(size=") + std::to_string(f.size()) + ", method='" + gsp_py::method_name(f.method()) + "')";
        });
    // the builder: the C++ setters, each of which returns the transform (an unusable value is a ValueError, a setting after init() a RuntimeError)
    def_setter(sparse_engine, "set_tolerance", &Sparse::setTolerance, "tolerance");
    def_setter(sparse_engine, "set_memory_factor", &Sparse::setMemoryFactor, "factor");
    def_setter(sparse_engine, "set_time_budget_hours", &Sparse::setTimeBudgetHours, "hours");
    def_setter(sparse_engine, "set_positive_semidefinite", &Sparse::setPositiveSemidefinite, "psd");
    def_setter(sparse_engine, "set_twin_reduction", &Sparse::setTwinReduction, "enabled");
    def_setter(sparse_engine, "set_exact_piece_size", &Sparse::setExactPieceSize, "vertices");
    def_setter(sparse_engine, "set_band_count", &Sparse::setBandCount, "bands");
    def_setter(sparse_engine, "set_band_degree", &Sparse::setBandDegree, "degree");
    def_setter(sparse_engine, "set_window_size", &Sparse::setWindowSize, "eigenvalues");
    def_setter(sparse_engine, "set_seed", &Sparse::setSeed, "seed");
}
