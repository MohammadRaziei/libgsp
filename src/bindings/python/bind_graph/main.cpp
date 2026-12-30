#include <nanobind/nanobind.h>

namespace nb = nanobind;

// The module `libgsp.graph` (the CMake target bind_graph builds graph.abi3.so). It needs no numpy: nothing here includes the casters of
// nanobind/eigen (they ask numpy); the arrays come out as connective Arrays (graph_kinds.hpp) and go in as buffers or lists.
//   bind_graph.cpp    Coord, Edge, Node, VertexGraph, Graph, SparseGraph, DenseGraph, the edge generators
//   bind_signal.cpp   SignalMask, SignalFloat, SignalDouble (Signal), the operations on a signal of a graph
//   bind_spectral.cpp ShiftType, FourierMethod, GraphFourierTransform, DenseGraphFourier, SparseGraphFourier (libgsp/spectral.py names them)
void bind_graphs(nb::module_& m);
void bind_signals(nb::module_& m);
void bind_spectral(nb::module_& m);
void bind_layouts(nb::module_& m);
void bind_generators(nb::module_& m);
void bind_plots(nb::module_& m);
void bind_learning(nb::module_& m);
void bind_filters(nb::module_& m);

NB_MODULE(graph, m) {
    m.doc() = "libgsp graph library";

    bind_graphs(m);
    bind_signals(m);
    bind_spectral(m);  // after the signals: the transforms take Signals
    bind_layouts(m);
    bind_generators(m);  // after the layouts: set_layout takes them
    bind_plots(m);
    bind_learning(m);  // after the generators: they register EdgeGraph
    bind_filters(m);   // after the signals: the filters take and give Signals

    // IO functions
    // m.def("readFile", &gsp::io::readFile, "filename"_a);
    // m.def("writeFile", &gsp::io::writeFile, "filename"_a, "data"_a);
}
