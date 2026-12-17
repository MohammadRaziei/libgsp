#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/optional.h>
#include <nanobind/eigen/dense.h>
#include <nanobind/eigen/sparse.h>

#include <string>
#include "libgsp/Graph.h"
#include "libgsp/Signal.h"
#include "libgsp/GraphSignal.h"
#include "libgsp/iterators/EdgeGenerator.h"
// #include "libgsp/io/File.h"

namespace nb = nanobind;
using namespace nb::literals;

// The graphs (Graph, SparseGraph, DenseGraph, Coord, Edge, Node, VertexGraph, the edge generators) are in bind_graph.cpp; they
// need no numpy. What stays here still passes Eigen vectors and matrices (the casters of nanobind/eigen, which ask numpy).
void bind_graphs(nb::module_& m);

// Template function for binding Signal class
template <typename T>
void bind_signal(nb::module_ &m, const char *name) {
    using SignalType = gsp::Signal<T>;
    
    nb::class_<SignalType>(m, name)
        .def("__init__", [](SignalType* self, int size) { new (self) SignalType(static_cast<size_t>(size)); }, "size"_a = 0)
        .def(nb::init<const typename SignalType::VectorT&>(), "vec"_a)
        .def(nb::init<const typename SignalType::VectorT&, const gsp::SignalMask&>(), "vec"_a, "mask"_a)
        .def("resize", &SignalType::resize)
        .def("size", &SignalType::size)
        .def("setMask", nb::overload_cast<gsp::SignalMask>(&SignalType::setMask))
        .def("setMask", nb::overload_cast<uint32_t, bool>(&SignalType::setMask))
        .def("mask", nb::overload_cast<>(&SignalType::mask, nb::const_))
        .def("mask", nb::overload_cast<uint32_t>(&SignalType::mask, nb::const_))
        .def("signal", nb::overload_cast<>(&SignalType::signal), nb::rv_policy::reference_internal)
        .def("signal", nb::overload_cast<uint32_t>(&SignalType::signal, nb::const_))
        .def("signal", nb::overload_cast<uint32_t>(&SignalType::signal), nb::rv_policy::reference)
        .def("set", &SignalType::set)
        .def("get", &SignalType::get)
        .def("vector", &SignalType::vector)
        .def("mul", nb::overload_cast<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>&>(&SignalType::mul, nb::const_))
        .def("mul", nb::overload_cast<const Eigen::SparseMatrix<T>&>(&SignalType::mul, nb::const_))
        .def("imul", nb::overload_cast<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>&>(&SignalType::imul))
        .def("imul", nb::overload_cast<const Eigen::SparseMatrix<T>&>(&SignalType::imul))
        .def("__mul__", nb::overload_cast<const SignalType&>(&SignalType::operator*, nb::const_))
        .def("__add__", nb::overload_cast<const SignalType&>(&SignalType::operator+, nb::const_))
        .def("__sub__", nb::overload_cast<const SignalType&>(&SignalType::operator-, nb::const_))
        .def("__imul__", nb::overload_cast<const SignalType&>(&SignalType::operator*=))
        .def("__iadd__", nb::overload_cast<const SignalType&>(&SignalType::operator+=))
        .def("__isub__", nb::overload_cast<const SignalType&>(&SignalType::operator-=))
        .def("__str__", [](const SignalType& s) { return static_cast<std::string>(s); })
        .def("compressed", &SignalType::compressed);
}

// Template function for binding GraphSignal class
template <typename Matrix, typename T>
void bind_graph_signal(nb::module_ &m, const char *name) {
    using GraphSignalType = gsp::GraphSignal<Matrix, T>;
    
    nb::class_<GraphSignalType>(m, name)
        .def(nb::init<gsp::Graph<Matrix>&, const gsp::Signal<T>&>(), "graph"_a, "signal"_a)
        .def("graph", [](GraphSignalType& self) -> gsp::Graph<Matrix>& { 
            return const_cast<gsp::Graph<Matrix>&>(self.graph()); 
        }, nb::rv_policy::reference)
        .def("signal", nb::overload_cast<>(&GraphSignalType::signal), nb::rv_policy::reference);
}

NB_MODULE(graph, m) {   // the CMake target (bind_graph -> graph.abi3.so) and test_graph_binding.py say `libgsp.graph`
    m.doc() = "libgsp graph library";

    bind_graphs(m);

    // SignalMask
    nb::class_<gsp::SignalMask>(m, "SignalMask")
        .def(nb::init<uint32_t>(), "size"_a = 0)
        .def("resize", &gsp::SignalMask::resize)
        .def("set", &gsp::SignalMask::set, "idx"_a, "value"_a)
        .def("at", &gsp::SignalMask::at, "idx"_a)
        .def("size", &gsp::SignalMask::size)
        .def("nnz", &gsp::SignalMask::nnz)
        .def("__str__", &gsp::SignalMask::str);

    // Signal template specializations
    bind_signal<double>(m, "SignalDouble");
    bind_signal<float>(m, "SignalFloat");

    // GraphSignal template specializations - temporarily disabled due to const issues
    // bind_graph_signal<gsp::sparsematrix, double>(m, "GraphSignalSparseDouble");
    // bind_graph_signal<gsp::densematrix, double>(m, "GraphSignalDenseDouble");

    // IO functions
    // m.def("readFile", &gsp::io::readFile, "filename"_a);
    // m.def("writeFile", &gsp::io::writeFile, "filename"_a, "data"_a);
}
