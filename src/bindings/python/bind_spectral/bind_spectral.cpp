// The graph Fourier transforms of libgsp for Python: `libgsp.spectral`, with polybind and without numpy.
//
// The design, in the patterns it uses:
//   - Strategy        GraphFourier is the interface (an abstract class: isinstance(f, GraphFourier)); DenseGraphFourier (exact, by the
//                     dense eigendecomposition) and SparseGraphFourier (large sparse graphs) are the engines. Code that transforms signals
//                     does not care which one it has.
//   - Factory         `fourier(g, shift, options)` (also `g.fourier(...)`, a method of both kinds of graph, registered once by polybind)
//                     builds the engine from the kind of graph and from options.method.
//   - Parameter Object  FourierOptions: every setting in one immutable value, checked when it is made (ValueError, with the name of the
//                     setting), compared, hashed, printed, copied with replace(). No chain of setters, no init() state machine.
//   - Value objects   FourierInfo (what the engine decided and why) is read-only.
//   - Enums by name   shift and method are strings ("laplacian", "shift_invert": any case, - or _) or the enum itself; an unknown name
//                     is a ValueError that lists the right ones.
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
    if (n == "dense") return gsp::FourierMethod::Dense;
    if (n == "shift_invert") return gsp::FourierMethod::ShiftInvert;
    if (n == "band") return gsp::FourierMethod::Band;
    throw std::invalid_argument("unknown method \"" + std::string(name) + "\": use auto, dense, shift_invert or band");
}

inline const char* method_name(gsp::FourierMethod m) {
    switch (m) {
        case gsp::FourierMethod::Auto: return "auto";
        case gsp::FourierMethod::Dense: return "dense";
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
    throw nb::type_error("method is a name (\"auto\", \"dense\", \"shift_invert\", \"band\") or a FourierMethod");
}

}  // namespace gsp_py

template <>
struct polybind::enum_names<gsp::ShiftType> {
    static constexpr bool enabled = true;
    static gsp::ShiftType from_name(std::string_view name) { return gsp_py::shift_from_name(name); }
};
template <>
struct polybind::enum_names<gsp::FourierMethod> {
    static constexpr bool enabled = true;
    static gsp::FourierMethod from_name(std::string_view name) { return gsp_py::method_from_name(name); }
};

// what the factory gives back: an engine, as its own Python class (nanobind finds the derived type)
template <>
struct polybind::nanobind_backend::kind<std::unique_ptr<gsp::GraphFourierTransform>> {
    using new_ret = std::unique_ptr<gsp::GraphFourierTransform>;
    static constexpr auto new_policy = nanobind::rv_policy::take_ownership;
    static new_ret wrap(new_ret&& engine) { return std::move(engine); }
};

namespace {

using gsp_py::to_array;
using Transform = gsp::GraphFourierTransform;
using Options = gsp::FourierOptions;

template <class F>
auto without_gil(F&& f) {
    nb::gil_scoped_release release;
    return f();
}

nb::dict options_dict(const Options& o) {
    nb::dict d;
    d["method"] = gsp_py::method_name(o.method);
    d["tolerance"] = o.tolerance;
    d["memory_factor"] = o.memoryFactor;
    d["time_budget_hours"] = o.timeBudgetHours;
    d["positive_semidefinite"] = o.positiveSemidefinite;
    d["twin_reduction"] = o.twinReduction;
    d["exact_piece_size"] = o.exactPieceSize;
    d["band_count"] = o.bandCount;
    d["band_degree"] = o.bandDegree;
    d["window_size"] = o.windowSize;
    d["seed"] = o.seed;
    return d;
}

nb::dict info_dict(const gsp::FourierInfo& i) {
    nb::dict d;
    d["method"] = gsp_py::method_name(i.method);
    d["reason"] = i.reason;
    d["n"] = i.n;
    d["psd"] = i.psd;
    d["lo"] = i.lo;
    d["hi"] = i.hi;
    d["fill_per_vertex"] = i.fillPerVertex;
    d["fill_limit"] = i.fillLimit;
    d["model_hours"] = i.modelHours;
    d["window_size"] = i.windowSize;
    d["windows"] = i.windows;
    d["band_degree"] = i.bandDegree;
    d["band_defect"] = i.bandDefect;
    d["reduced_size"] = i.reducedSize;
    d["twin_classes"] = i.twinClasses;
    d["twin_vectors"] = i.twinVectors;
    d["tiny_blocks"] = i.tinyBlocks;
    d["tiny_vertices"] = i.tinyVertices;
    d["engine_size"] = i.engineSize;
    d["kept"] = i.kept;
    d["complete"] = i.complete;
    d["shortfall"] = i.shortfall;
    d["block_fills"] = i.blockFills;
    return d;
}

std::string repr_of(const char* name, const nb::dict& d) {
    std::string out = std::string(name) + "(";
    bool first = true;
    for (auto item : d) {
        if (!first) out += ", ";
        first = false;
        out += nb::cast<std::string>(item.first) + "=" + nb::cast<std::string>(nb::repr(item.second));
    }
    return out + ")";
}

// forward and backward share their shape: a vector, a matrix, lists, a Signal (and for forward a GraphSignal)
template <class Apply>
void def_transform(nb::class_<Transform>& cls, const char* name, Apply apply) {
    using Vec = Transform::densevector;
    using Mat = Transform::densematrix;
    cls.def(name, [apply](Transform& f, const gsp::Signal<double>& s) { return without_gil([&] { return apply(f, s); }); }, "signal"_a)
        .def(name, [apply](Transform& f, const gsp_py::vec_view<double>& x) {
                 Vec in = gsp_py::vector_of<double>(x);
                 Vec out = without_gil([&] { return apply(f, in); });
                 return to_array(std::move(out));
             }, nb::arg("x").noconvert())
        .def(name, [apply](Transform& f, const gsp_py::mat_view<double>& x) {
                 Mat in = gsp_py::matrix_of<double>(x);
                 Mat out = without_gil([&] { return apply(f, in); });
                 return to_array(std::move(out));
             }, nb::arg("x").noconvert())
        .def(name, [apply](Transform& f, nb::object x) {  // lists: [..] is a vector, [[..], ..] the columns' matrix
                 if (gsp_py::is_seq(x) && gsp_py::seq_size(x) > 0 && gsp_py::is_seq(gsp_py::seq_item(x, 0))) {
                     Mat in = gsp_py::matrix_of_lists<double>(x);
                     Mat out = without_gil([&] { return apply(f, in); });
                     return to_array(std::move(out));
                 }
                 Vec in = gsp_py::vector_of_list<double>(x);
                 Vec out = without_gil([&] { return apply(f, in); });
                 return to_array(std::move(out));
             }, "x"_a);
}

}  // namespace

NB_MODULE(spectral, m) {
    m.doc() = "libgsp graph Fourier transforms";
    nb::module_::import_("libgsp.graph");  // the graphs, signals and Arrays this module speaks of

    nb::enum_<gsp::ShiftType>(m, "ShiftType", "The matrix of a graph that is diagonalized.")
        .value("weights", gsp::ShiftType::Weights)
        .value("laplacian", gsp::ShiftType::Laplacian)
        .value("normalized_weights", gsp::ShiftType::NormalizedWeights)
        .value("normalized_laplacian", gsp::ShiftType::NormalizedLaplacian);
    nb::enum_<gsp::FourierMethod>(m, "FourierMethod", "The engine of a graph Fourier transform.")
        .value("auto", gsp::FourierMethod::Auto)
        .value("dense", gsp::FourierMethod::Dense)
        .value("shift_invert", gsp::FourierMethod::ShiftInvert)
        .value("band", gsp::FourierMethod::Band);

    nb::class_<Options>(m, "FourierOptions",
                        "Every setting of a graph Fourier transform, in one immutable value, checked when it is made.")
        .def(
            "__init__",
            [](Options* self, nb::object method, double tolerance, double memory_factor, double time_budget_hours, bool positive_semidefinite,
               bool twin_reduction, int exact_piece_size, int band_count, int band_degree, int window_size, std::uint64_t seed) {
                Options o;
                o.method = gsp_py::method_of(method);
                o.tolerance = tolerance;
                o.memoryFactor = memory_factor;
                o.timeBudgetHours = time_budget_hours;
                o.positiveSemidefinite = positive_semidefinite;
                o.twinReduction = twin_reduction;
                o.exactPieceSize = exact_piece_size;
                o.bandCount = band_count;
                o.bandDegree = band_degree;
                o.windowSize = window_size;
                o.seed = seed;
                o.validate();
                new (self) Options(o);
            },
            nb::kw_only(), "method"_a = "auto", "tolerance"_a = 1e-3, "memory_factor"_a = 12.0, "time_budget_hours"_a = 2.0,
            "positive_semidefinite"_a = false, "twin_reduction"_a = true, "exact_piece_size"_a = 48, "band_count"_a = 16,
            "band_degree"_a = 0, "window_size"_a = 0, "seed"_a = 0)
        .def_prop_ro("method", [](const Options& o) { return o.method; })
        .def_ro("tolerance", &Options::tolerance)
        .def_ro("memory_factor", &Options::memoryFactor)
        .def_ro("time_budget_hours", &Options::timeBudgetHours)
        .def_ro("positive_semidefinite", &Options::positiveSemidefinite)
        .def_ro("twin_reduction", &Options::twinReduction)
        .def_ro("exact_piece_size", &Options::exactPieceSize)
        .def_ro("band_count", &Options::bandCount)
        .def_ro("band_degree", &Options::bandDegree)
        .def_ro("window_size", &Options::windowSize)
        .def_ro("seed", &Options::seed)
        .def("to_dict", [](const Options& o) { return options_dict(o); })
        .def("replace", [](const Options& o, nb::kwargs changes) {  // a copy with some settings changed (and checked)
            nb::dict merged = options_dict(o);
            for (auto item : changes) {
                if (!merged.contains(item.first)) throw nb::type_error(("FourierOptions has no setting \"" + nb::cast<std::string>(item.first) + "\"").c_str());
                merged[item.first] = item.second;
            }
            nb::object made = nb::steal(PyObject_Call(nb::type<Options>().ptr(), nb::tuple().ptr(), merged.ptr()));
            if (!made.is_valid()) throw nb::python_error();
            return nb::cast<Options>(made);
        })
        .def("__eq__", [](const Options& a, const Options& b) {
            return a.method == b.method && a.tolerance == b.tolerance && a.memoryFactor == b.memoryFactor && a.timeBudgetHours == b.timeBudgetHours &&
                   a.positiveSemidefinite == b.positiveSemidefinite && a.twinReduction == b.twinReduction && a.exactPieceSize == b.exactPieceSize &&
                   a.bandCount == b.bandCount && a.bandDegree == b.bandDegree && a.windowSize == b.windowSize && a.seed == b.seed;
        }, nb::is_operator())
        .def("__hash__", [](const Options& o) {
            nb::list values;
            for (auto item : options_dict(o)) values.append(item.second);
            return nb::hash(nb::tuple(values));
        })
        .def("__repr__", [](const Options& o) { return repr_of("FourierOptions", options_dict(o)); });

    nb::class_<gsp::FourierInfo>(m, "FourierInfo", "What an engine decided, and why (read-only).")
        .def_prop_ro("method", [](const gsp::FourierInfo& i) { return i.method; })
        .def_ro("reason", &gsp::FourierInfo::reason)
        .def_ro("n", &gsp::FourierInfo::n)
        .def_ro("psd", &gsp::FourierInfo::psd)
        .def_ro("lo", &gsp::FourierInfo::lo)
        .def_ro("hi", &gsp::FourierInfo::hi)
        .def_ro("fill_per_vertex", &gsp::FourierInfo::fillPerVertex)
        .def_ro("fill_limit", &gsp::FourierInfo::fillLimit)
        .def_ro("model_hours", &gsp::FourierInfo::modelHours)
        .def_ro("window_size", &gsp::FourierInfo::windowSize)
        .def_ro("windows", &gsp::FourierInfo::windows)
        .def_ro("band_degree", &gsp::FourierInfo::bandDegree)
        .def_ro("band_defect", &gsp::FourierInfo::bandDefect)
        .def_ro("reduced_size", &gsp::FourierInfo::reducedSize)
        .def_ro("twin_classes", &gsp::FourierInfo::twinClasses)
        .def_ro("twin_vectors", &gsp::FourierInfo::twinVectors)
        .def_ro("tiny_blocks", &gsp::FourierInfo::tinyBlocks)
        .def_ro("tiny_vertices", &gsp::FourierInfo::tinyVertices)
        .def_ro("engine_size", &gsp::FourierInfo::engineSize)
        .def_ro("kept", &gsp::FourierInfo::kept)
        .def_ro("complete", &gsp::FourierInfo::complete)
        .def_ro("shortfall", &gsp::FourierInfo::shortfall)
        .def_ro("block_fills", &gsp::FourierInfo::blockFills)
        .def("to_dict", [](const gsp::FourierInfo& i) { return info_dict(i); })
        .def("__repr__", [](const gsp::FourierInfo& i) {
            return std::string("FourierInfo(method='") + gsp_py::method_name(i.method) + "', n=" + std::to_string(i.n) + ", kept=" +
                   std::to_string(i.kept) + ", complete=" + (i.complete ? "True" : "False") + ")";
        });

    // the interface and its engines
    nb::class_<Transform> transform(m, "GraphFourier", "A graph Fourier transform: forward(x) is the spectrum of x, backward(xhat) the signal of a spectrum.");
    transform.def("size", &Transform::size)
        .def("coefficient_count", &Transform::coefficientCount)
        .def_prop_ro("method", [](const Transform& f) { return f.method(); })
        .def("info", &Transform::info)
        .def("theta", [](const Transform& f) { return to_array(Transform::densevector(f.theta())); })
        .def("spectral_order", [](const Transform& f) {
            const auto order = f.spectralOrder();
            Eigen::Matrix<std::int64_t, Eigen::Dynamic, 1> v(static_cast<Eigen::Index>(order.size()));
            for (std::size_t i = 0; i < order.size(); ++i) v(static_cast<Eigen::Index>(i)) = order[i];
            return to_array(std::move(v));
        })
        .def("__repr__", [](const Transform& f) {
            return std::string("GraphFourier(method='") + gsp_py::method_name(f.method()) + "', size=" + std::to_string(f.size()) + ")";
        });
    // a signal living on a graph (the graph itself is not used: the size is checked). Before def_transform: its last overload, the one
    // for lists, takes any object, so everything registered after it would never be tried.
    transform
        .def("forward", [](Transform& f, gsp::GraphSignal<gsp::sparsematrix, double>& gs) { return f.forward(gs); }, "graph_signal"_a)
        .def("forward", [](Transform& f, gsp::GraphSignal<gsp::densematrix, double>& gs) { return f.forward(gs); }, "graph_signal"_a);
    def_transform(transform, "forward", [](Transform& f, const auto& x) { return f.forward(x); });
    def_transform(transform, "backward", [](Transform& f, const auto& x) { return f.backward(x); });

    nb::class_<gsp::DenseGraphFourier, Transform>(m, "DenseGraphFourier", "The exact transform, by the dense eigendecomposition (O(n^3), O(n^2) memory).")
        .def_prop_ro("basis", [](const gsp::DenseGraphFourier& f) { return to_array(Transform::densematrix(f.basis())); });
    nb::class_<gsp::SparseGraphFourier, Transform>(m, "SparseGraphFourier", "The transform of a large sparse graph (O(n log n) memory): exact or of a controlled error.")
        .def_prop_ro("reason", [](const gsp::SparseGraphFourier& f) { return f.reason(); });

    // the Factory: one function for both kinds of graph, and a method of each
    auto sparse = nb::borrow<nb::class_<gsp::SparseGraph>>(nb::type<gsp::SparseGraph>());
    auto dense = nb::borrow<nb::class_<gsp::DenseGraph>>(nb::type<gsp::DenseGraph>());
    polybind::def_dispatch(
        m, polybind::in(sparse, dense), "fourier", gsp_py::graph_kinds,
        [](const auto& g, gsp::ShiftType shift, Options options) { return gsp::makeGraphFourier(g, shift, options); }, "g"_a,
        "shift"_a = "laplacian", "options"_a = Options{});
    m.attr("graph_fourier") = m.attr("fourier");
}
