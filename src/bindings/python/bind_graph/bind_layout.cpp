// The layouts of libgsp (gsp::layout) for Python; `libgsp.layout` names them.
//     xyz = layout.Spring().set_seed(1).set_dim(2).compute(graph)      # n x 3 Array (.numpy() with numpy)
//     xyz = layout.Auto().compute(4, [(0, 1), (1, 2), (2, 3)])         # without a graph: (u, v) or (u, v, weight)

#include <nanobind/nanobind.h>

#include <cstdint>
#include <vector>

#include "buffers.hpp"
#include "graph_kinds.hpp"
#include "libgsp/layout/Layout.h"

namespace nb = nanobind;
using namespace nb::literals;
namespace gl = gsp::layout;

namespace {

gl::EdgeList edges_of(nb::handle edges) {
    if (!gsp_py::is_seq(edges)) throw nb::type_error("edges is a list of (u, v) or (u, v, weight)");
    gl::EdgeList out;
    for (std::size_t i = 0; i < gsp_py::seq_size(edges); ++i) {
        const nb::handle e = gsp_py::seq_item(edges, i);
        if (!gsp_py::is_seq(e) || gsp_py::seq_size(e) < 2 || gsp_py::seq_size(e) > 3)
            throw nb::type_error("every edge is (u, v) or (u, v, weight)");
        out.emplace_back(nb::cast<int>(gsp_py::seq_item(e, 0)), nb::cast<int>(gsp_py::seq_item(e, 1)),
                         gsp_py::seq_size(e) == 3 ? nb::cast<double>(gsp_py::seq_item(e, 2)) : 1.0);
    }
    return out;
}

// a layout class with its dimension setter
template <class L>
nb::class_<L, gl::Layout> def_layout(nb::module_& m, const char* name) {
    nb::class_<L, gl::Layout> cls(m, name);
    cls.def(nb::init<>());
    cls.def("set_dim", [](L& self, int dim) -> L& { return self.setDim(dim); }, "dim"_a, nb::rv_policy::reference);
    return cls;
}

// a setter of the builder: snake_case, gives back the layout it was called on
template <class L, class T>
void def_set(nb::class_<L, gl::Layout>& cls, const char* name, L& (L::*fn)(T), const char* arg) {
    cls.def(name, [fn](L& self, T value) -> L& { return (self.*fn)(value); }, nb::arg(arg), nb::rv_policy::reference);
}

}  // namespace

void bind_layouts(nb::module_& m) {
    nb::class_<gl::Layout>(m, "Layout", "Computes node coordinates: an n x 3 Array.")
        .def("compute", [](const gl::Layout& l, const gsp::SparseGraph& g) { return gsp_py::to_array(l.compute(g)); }, "graph"_a)
        .def("compute", [](const gl::Layout& l, const gsp::DenseGraph& g) { return gsp_py::to_array(l.compute(g)); }, "graph"_a)
        .def("compute", [](const gl::Layout& l, std::uint32_t n, nb::object edges) {
            return gsp_py::to_array(l.compute(n, edges_of(edges)));
        }, "num_nodes"_a, "edges"_a);

    auto spring = def_layout<gl::Spring>(m, "Spring");
    def_set(spring, "set_seed", &gl::Spring::setSeed, "seed");
    def_set(spring, "set_iterations", &gl::Spring::setIterations, "iterations");
    def_set(spring, "set_k", &gl::Spring::setK, "k");
    def_set(spring, "set_scale", &gl::Spring::setScale, "scale");
    def_set(spring, "set_threshold", &gl::Spring::setThreshold, "threshold");
    def_set(spring, "set_theta", &gl::Spring::setTheta, "theta");

    auto stress = def_layout<gl::Stress>(m, "Stress");
    def_set(stress, "set_seed", &gl::Stress::setSeed, "seed");
    def_set(stress, "set_iterations", &gl::Stress::setIterations, "iterations");
    def_set(stress, "set_tolerance", &gl::Stress::setTolerance, "tolerance");
    def_set(stress, "set_scale", &gl::Stress::setScale, "scale");

    auto sparse = def_layout<gl::SparseStress>(m, "SparseStress");
    def_set(sparse, "set_seed", &gl::SparseStress::setSeed, "seed");
    def_set(sparse, "set_pivots", &gl::SparseStress::setPivots, "pivots");
    def_set(sparse, "set_iterations", &gl::SparseStress::setIterations, "iterations");
    def_set(sparse, "set_tolerance", &gl::SparseStress::setTolerance, "tolerance");
    def_set(sparse, "set_scale", &gl::SparseStress::setScale, "scale");

    auto fa2 = def_layout<gl::ForceAtlas2>(m, "ForceAtlas2");
    def_set(fa2, "set_seed", &gl::ForceAtlas2::setSeed, "seed");
    def_set(fa2, "set_iterations", &gl::ForceAtlas2::setIterations, "iterations");
    def_set(fa2, "set_scaling_ratio", &gl::ForceAtlas2::setScalingRatio, "ratio");
    def_set(fa2, "set_gravity", &gl::ForceAtlas2::setGravity, "gravity");
    def_set(fa2, "set_strong_gravity", &gl::ForceAtlas2::setStrongGravity, "enabled");
    def_set(fa2, "set_lin_log", &gl::ForceAtlas2::setLinLog, "enabled");
    def_set(fa2, "set_edge_weight_influence", &gl::ForceAtlas2::setEdgeWeightInfluence, "influence");
    def_set(fa2, "set_theta", &gl::ForceAtlas2::setTheta, "theta");
    def_set(fa2, "set_scale", &gl::ForceAtlas2::setScale, "scale");

    auto radial = def_layout<gl::Radial>(m, "Radial");
    def_set(radial, "set_root", &gl::Radial::setRoot, "root");
    def_set(radial, "set_radius", &gl::Radial::setRadius, "radius");
    auto shell = def_layout<gl::Shell>(m, "Shell");
    def_set(shell, "set_shells", &gl::Shell::setShells, "shells");
    def_set(shell, "set_radius", &gl::Shell::setRadius, "radius");
    auto circular = def_layout<gl::Circular>(m, "Circular");
    def_set(circular, "set_radius", &gl::Circular::setRadius, "radius");
    auto random = def_layout<gl::Random>(m, "Random");
    def_set(random, "set_seed", &gl::Random::setSeed, "seed");
    auto automatic = def_layout<gl::Auto>(m, "Auto");
    def_set(automatic, "set_seed", &gl::Auto::setSeed, "seed");
}
