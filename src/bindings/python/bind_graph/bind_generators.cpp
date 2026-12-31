// The graph generators of libgsp (gsp::graphs) for Python; `libgsp.generators` names them.
//     g = generators.BarabasiAlbert(300, 2).set_seed(1).set_layout(layout.Auto().set_dim(2)).build()
//     d = generators.Grid2d(4, 5).build_dense()
// Every setter gives back the generator itself, so the calls can come in any order before build().

#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>

#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

#include "buffers.hpp"
#include "graph_kinds.hpp"
#include "libgsp/graphs/Generators.h"
#include "libgsp/layout/Layout.h"

namespace nb = nanobind;
using namespace nb::literals;
namespace gg = gsp::graphs;
namespace gl = gsp::layout;

namespace {

struct NoConstructor {};  // the constructor is added by hand

// which setters a generator has
#define GSP_HAS(NAME, CALL)                                                                \
    template <class G, class = void>                                                       \
    struct NAME : std::false_type {};                                                      \
    template <class G>                                                                     \
    struct NAME<G, std::void_t<decltype(std::declval<G&>().CALL)>> : std::true_type {};
GSP_HAS(has_seed, setSeed(std::uint64_t{}))
GSP_HAS(has_neighbors, setNeighbors(std::uint32_t{}))
GSP_HAS(has_noise, setNoise(double{}))
GSP_HAS(has_dimension, setDimension(std::uint32_t{}))
#undef GSP_HAS

// G with its constructor arguments `Args` and every setter it has
template <class G, class... Args, class... Names>
nb::class_<G, gg::GraphGenerator> def_generator(nb::module_& m, const char* name, const Names&... names) {
    nb::class_<G, gg::GraphGenerator> cls(m, name);
    if constexpr (sizeof...(Args) == 0)
        cls.def(nb::init<>());
    else if constexpr (!(std::is_same_v<Args, NoConstructor> || ...))
        cls.def(nb::init<Args...>(), names...);
    auto set = [&](const char* setter, auto value_type, const char* arg, auto call) {
        using T = typename decltype(value_type)::type;
        cls.def(setter, [call](nb::object self, T value) {
            call(nb::cast<G&>(self), value);
            return self;
        }, nb::arg(arg));
    };
    if constexpr (has_seed<G>::value)
        set("set_seed", std::common_type<std::uint64_t>{}, "seed", [](auto& g, std::uint64_t v) { g.setSeed(v); });
    if constexpr (has_neighbors<G>::value) {
        set("set_neighbors", std::common_type<std::uint32_t>{}, "k", [](auto& g, std::uint32_t v) { g.setNeighbors(v); });
        set("set_sigma", std::common_type<double>{}, "sigma", [](auto& g, double v) { g.setSigma(v); });
        set("set_weighted", std::common_type<bool>{}, "weighted", [](auto& g, bool v) { g.setWeighted(v); });
        set("set_mutual", std::common_type<bool>{}, "mutual", [](auto& g, bool v) { g.setMutual(v); });
    }
    if constexpr (has_noise<G>::value) set("set_noise", std::common_type<double>{}, "noise", [](auto& g, double v) { g.setNoise(v); });
    if constexpr (has_dimension<G>::value)
        set("set_dimension", std::common_type<std::uint32_t>{}, "dimension", [](auto& g, std::uint32_t v) { g.setDimension(v); });
    return cls;
}

// setLayout is a template on the type of the layout: one overload for each
template <class... L>
void def_set_layout(nb::class_<gg::GraphGenerator>& cls) {
    (cls.def("set_layout", [](nb::object self, const L& layout) {
        nb::cast<gg::GraphGenerator&>(self).setLayout(layout);
        return self;
    }, "layout"_a), ...);
}

}  // namespace

void bind_generators(nb::module_& m) {
    nb::class_<gsp::EdgeGraph, gsp::BaseGraph>(m, "EdgeGraph", "A graph stored as its edges, without a matrix.")
        .def(nb::init<std::uint32_t>(), "num_nodes"_a)
        .def("to_sparse", [](const gsp::EdgeGraph& e) { return e.toSparse(); })
        .def("to_dense", [](const gsp::EdgeGraph& e) { return e.to<gsp::DenseGraph>(); });

    nb::class_<gg::GraphGenerator> base(m, "GraphGenerator", "build() gives a SparseGraph, build_dense() a DenseGraph, build_edge_graph() an EdgeGraph.");
    base.def("build", [](const gg::GraphGenerator& g) { return g.build(); })
        .def("build_dense", [](const gg::GraphGenerator& g) { return g.build<gsp::DenseGraph>(); })
        .def("build_edge_graph", [](const gg::GraphGenerator& g) { return g.build<gsp::EdgeGraph>(); })
        .def("clear_layout", [](nb::object self) {
            nb::cast<gg::GraphGenerator&>(self).clearLayout();
            return self;
        });
    def_set_layout<gl::Auto, gl::Spring, gl::Stress, gl::SparseStress, gl::ForceAtlas2, gl::Radial, gl::Shell, gl::Circular,
                   gl::Random>(base);

    using u = std::uint32_t;
    def_generator<gg::Complete, u>(m, "Complete", "num_nodes"_a);
    def_generator<gg::Path, u>(m, "Path", "num_nodes"_a);
    def_generator<gg::Ring, u, u>(m, "Ring", "num_nodes"_a, "neighbors"_a = 1);
    def_generator<gg::Star, u>(m, "Star", "num_nodes"_a);
    def_generator<gg::Grid2d, u, u>(m, "Grid2d", "rows"_a, "cols"_a);
    def_generator<gg::Torus, u, u>(m, "Torus", "rows"_a, "cols"_a);
    def_generator<gg::BalancedTree, u, u>(m, "BalancedTree", "branching"_a, "height"_a);
    def_generator<gg::Wheel, u>(m, "Wheel", "num_nodes"_a);
    def_generator<gg::CompleteBipartite, u, u>(m, "CompleteBipartite", "size_a"_a, "size_b"_a);
    def_generator<gg::FullyConnected, std::vector<u>>(m, "FullyConnected", "layer_sizes"_a);
    def_generator<gg::Grid3d, u, u, u>(m, "Grid3d", "layers"_a, "rows"_a, "cols"_a);
    def_generator<gg::Hypercube, u>(m, "Hypercube", "dimension"_a);
    def_generator<gg::RingOfCliques, u, u>(m, "RingOfCliques", "num_cliques"_a, "clique_size"_a);
    def_generator<gg::Circulant, u, std::vector<u>>(m, "Circulant", "num_nodes"_a, "offsets"_a);
    def_generator<gg::Harary, u, u>(m, "Harary", "num_nodes"_a, "degree"_a);
    def_generator<gg::Rook, u, u>(m, "Rook", "rows"_a, "cols"_a);
    def_generator<gg::GeneralizedPetersen, u, u>(m, "GeneralizedPetersen", "n"_a, "k"_a);
    def_generator<gg::Petersen>(m, "Petersen");

    def_generator<gg::ErdosRenyi, u, double>(m, "ErdosRenyi", "num_nodes"_a, "p"_a);
    def_generator<gg::BarabasiAlbert, u, u>(m, "BarabasiAlbert", "num_nodes"_a, "attach"_a);
    def_generator<gg::RandomRegular, u, u>(m, "RandomRegular", "num_nodes"_a, "degree"_a);
    auto sbm = def_generator<gg::StochasticBlockModel, std::vector<u>, double, double>(m, "StochasticBlockModel", "block_sizes"_a,
                                                                                      "p_intra"_a, "p_inter"_a);
    sbm.def(nb::init<u, u, double, double>(), "num_nodes"_a, "num_blocks"_a, "p_intra"_a, "p_inter"_a);
    def_generator<gg::WattsStrogatz, u, u, double>(m, "WattsStrogatz", "num_nodes"_a, "k"_a, "p"_a);
    def_generator<gg::NewmanWattsStrogatz, u, u, double>(m, "NewmanWattsStrogatz", "num_nodes"_a, "k"_a, "p"_a);
    def_generator<gg::RandomTree, u>(m, "RandomTree", "num_nodes"_a);

    // NearestNeighbors takes the points (one per row): a float64 buffer or a list of rows
    auto knn = def_generator<gg::NearestNeighbors, NoConstructor>(m, "NearestNeighbors");
    knn.def("__init__", [](gg::NearestNeighbors* self, const gsp_py::mat_view<double>& points) {
           new (self) gg::NearestNeighbors(gsp_py::matrix_of<double>(points));
       }, nb::arg("points").noconvert())
        .def("__init__", [](gg::NearestNeighbors* self, nb::object rows) {
            new (self) gg::NearestNeighbors(gsp_py::matrix_of_lists<double>(rows));
        }, "points"_a);
    def_generator<gg::Sensor, u>(m, "Sensor", "num_nodes"_a);
    def_generator<gg::Comet, u, u>(m, "Comet", "num_nodes"_a = 32, "star_degree"_a = 12);
    auto spiral = def_generator<gg::Spiral, u>(m, "Spiral", "num_nodes"_a = 200);
    spiral.def("set_turns", &gg::Spiral::setTurns, "turns"_a, nb::rv_policy::reference_internal)
        .def("set_start", &gg::Spiral::setStart, "degrees"_a, nb::rv_policy::reference_internal)
        .def("set_bandwidth", &gg::Spiral::setBandwidth, "bandwidth"_a, nb::rv_policy::reference_internal);
    def_generator<gg::Iran, u>(m, "Iran", "num_nodes"_a = 400)
        .def("set_string_art", &gg::Iran::setStringArt, "string_art"_a, nb::rv_policy::reference_internal);
    def_generator<gg::SwissRoll, u>(m, "SwissRoll", "num_nodes"_a);
    def_generator<gg::TwoMoons, u>(m, "TwoMoons", "num_nodes"_a);
    def_generator<gg::Sphere, u>(m, "Sphere", "num_nodes"_a);
    def_generator<gg::RandomGeometric, u, double>(m, "RandomGeometric", "num_nodes"_a, "radius"_a);
}
