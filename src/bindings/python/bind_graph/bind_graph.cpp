// The graphs of libgsp for Python, with connective (https://github.com/zerocost-dev/connective) and without numpy or scipy.
//
//   - Graph            the base of SparseGraph and DenseGraph (isinstance(g, Graph) is true for both)
//   - SparseGraph      weights kept as a sparse matrix; DenseGraph: as a dense one
//   - one name for both: the functions that work on a graph are registered once for the two kinds (connective::def_dispatch),
//     as a method of each class and as a function of the module (`laplacian(g)` is `g.laplacian()`); the ones that make a
//     new graph give back a graph of the same kind, the ones that end with `_inplace` change the graph and give it back
//   - matrices come out as an Array (dense) or as a SparseArray (sparse): a view of the result with
//     the buffer protocol, DLPack and .numpy(), no numpy needed (graph_kinds.hpp); they go in as any buffer of float64 (a memoryview, array.array seen as 2-D, a numpy array when the
//     user has it) or as nested lists, without a silent conversion of another type

#include <nanobind/stl/array.h>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/operators.h>
#include <nanobind/stl/filesystem.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "buffers.hpp"
#include "graph_kinds.hpp"
#include "libgsp/GraphOps.h"
#include "libgsp/algorithms/Paths.h"
#include "libgsp/spectral/PageRank.h"
#include "libgsp/Graph.h"
#include "libgsp/io/GraphIO.h"
#include "libgsp/iterators/EdgeGenerator.h"

// the results of the algorithms: classes bound by nanobind
template <>
struct connective::nanobind_backend::kind<gsp::algorithms::ShortestPaths> : connective::class_kind<gsp::algorithms::ShortestPaths> {};
template <>
struct connective::nanobind_backend::kind<gsp::algorithms::PathResult> : connective::class_kind<gsp::algorithms::PathResult> {};

namespace nb = nanobind;
using namespace nb::literals;

namespace {

using weights_view = nb::ndarray<const double, nb::ndim<2>, nb::device::cpu>;
using edge_tuple = std::tuple<uint32_t, uint32_t, double>;

std::vector<gsp::Edge> to_edges(const std::vector<edge_tuple>& tuples) {
    std::vector<gsp::Edge> edges;
    edges.reserve(tuples.size());
    for (const auto& [source, target, weight] : tuples) edges.emplace_back(source, target, weight);
    return edges;
}

// a square float64 matrix, from a buffer of any strides or from nested lists, as the weights of a graph of type Matrix
template <class Matrix>
Matrix weights_of(const Eigen::MatrixXd& dense) {
    if (dense.rows() != dense.cols()) throw std::invalid_argument("the weights of a graph are a square matrix");
    if constexpr (gsp::types::is_eigen_sparse<Matrix>::value) {
        return Matrix(dense.sparseView());
    } else {
        return dense;
    }
}

Eigen::MatrixXd dense_of(const weights_view& a) {
    Eigen::MatrixXd dense(static_cast<Eigen::Index>(a.shape(0)), static_cast<Eigen::Index>(a.shape(1)));
    const double* p = a.data();
    for (std::size_t i = 0; i < a.shape(0); ++i)
        for (std::size_t j = 0; j < a.shape(1); ++j)
            dense(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = p[static_cast<std::int64_t>(i) * a.stride(0) + static_cast<std::int64_t>(j) * a.stride(1)];
    return dense;
}

// nested lists (or tuples) of numbers: only those. Any other sequence (a numpy float32 array, say) is not converted behind the user's
// back: the buffers of float64 are the other overload
Eigen::MatrixXd dense_of(nb::handle rows) {
    const char* wrong = "the weights are a buffer of float64 (a memoryview, numpy...) or lists of lists of numbers: other types are not converted";
    auto is_list = [](nb::handle h) { return PyList_Check(h.ptr()) != 0; };
    auto is_tuple = [](nb::handle h) { return PyTuple_Check(h.ptr()) != 0; };
    auto size = [&](nb::handle h) { return static_cast<Eigen::Index>(is_list(h) ? PyList_Size(h.ptr()) : PyTuple_Size(h.ptr())); };
    auto item = [&](nb::handle h, Eigen::Index i) { return nb::handle(is_list(h) ? PyList_GetItem(h.ptr(), i) : PyTuple_GetItem(h.ptr(), i)); };
    if (!is_list(rows) && !is_tuple(rows)) throw nb::type_error(wrong);
    const Eigen::Index n = size(rows);
    Eigen::MatrixXd dense(n, n);
    for (Eigen::Index i = 0; i < n; ++i) {
        nb::handle row = item(rows, i);
        if (!is_list(row) && !is_tuple(row)) throw nb::type_error(wrong);
        if (size(row) != n) throw std::invalid_argument("the weights of a graph are a square matrix: every row needs as many numbers as there are rows");
        for (Eigen::Index j = 0; j < n; ++j) {
            double value = 0.0;
            if (!nb::try_cast(item(row, j), value)) throw nb::type_error("the weights are numbers");
            dense(i, j) = value;
        }
    }
    return dense;
}

// The signals of a file for Python: by position or by name, each a SignalFloat or a SignalDouble.
struct PySignals {
    std::vector<std::string> names;
    nb::list signals;

    std::size_t index(const nb::object& key) const {
        if (nb::isinstance<nb::str>(key)) {
            const auto name = nb::cast<std::string>(key);
            for (std::size_t i = 0; i < names.size(); ++i)
                if (names[i] == name) return i;
            throw nb::key_error(name.c_str());
        }
        auto i = nb::cast<std::int64_t>(key);
        if (i < 0) i += static_cast<std::int64_t>(names.size());
        if (i < 0 || i >= static_cast<std::int64_t>(names.size())) throw nb::index_error("no such signal");
        return static_cast<std::size_t>(i);
    }
};

gsp::io::StoredSignal stored_signal(std::string name, nb::handle signal) {
    if (nb::isinstance<gsp::Signal<double>>(signal)) return {std::move(name), nb::cast<const gsp::Signal<double>&>(signal), false};
    if (nb::isinstance<gsp::Signal<float>>(signal))
        return {std::move(name), nb::cast<const gsp::Signal<float>&>(signal).astype<double>(), true};
    throw nb::type_error("a signal is a SignalFloat or a SignalDouble");
}

// save() also takes 1-D float64 buffers (a numpy array) where it takes a Signal
nb::object as_signal(nb::handle value) {
    gsp_py::vec_view<double> view;
    if (nb::try_cast(value, view, /*convert=*/false)) return nb::cast(gsp::Signal<double>(gsp_py::vector_of<double>(view)));
    return nb::borrow(value);
}

std::vector<gsp::io::StoredSignal> stored_signals(const nb::object& signals) {
    std::vector<gsp::io::StoredSignal> out;
    if (signals.is_none()) return out;
    if (nb::isinstance<PySignals>(signals)) {
        const auto& set = nb::cast<const PySignals&>(signals);
        for (std::size_t i = 0; i < set.names.size(); ++i) out.push_back(stored_signal(set.names[i], set.signals[i]));
    } else if (nb::isinstance<nb::dict>(signals)) {
        for (auto [name, signal] : nb::cast<nb::dict>(signals)) out.push_back(stored_signal(nb::cast<std::string>(name), as_signal(signal)));
    } else if (nb::isinstance<nb::list>(signals) || nb::isinstance<nb::tuple>(signals)) {
        std::size_t i = 0;
        for (nb::handle signal : signals) out.push_back(stored_signal("s" + std::to_string(i++), as_signal(signal)));
    } else {
        throw nb::type_error("signals are a list, a dict or a SignalSet");
    }
    return out;
}

// the methods of one graph class that are not the same function for the two kinds: constructors, setters, operators
template <class Matrix>
nb::class_<gsp::Graph<Matrix>, gsp::BaseGraph> bind_graph_class(nb::module_& m, const char* name) {
    using G = gsp::Graph<Matrix>;
    nb::class_<G, gsp::BaseGraph> cls(m, name);
    cls.def(
           "__init__",
           [](G* self, uint32_t num_nodes, bool directed) { (new (self) G(num_nodes))->setDirected(directed); },
           "num_nodes"_a, "directed"_a = GSP_IS_DIRECTED_DEFAULT)
        .def_static("load", &gsp::io::load<G>, "path"_a, "Read a .graphml or .gsp file.")
        .def(nb::init<gsp::VertexGraph&&>(), "other"_a)
        .def("set_edges", nb::overload_cast<const std::vector<gsp::Edge>&, bool>(&G::setEdges), "edges"_a,
             "directed"_a = GSP_IS_DIRECTED_DEFAULT)
        .def("set_edges", [](G& g, const std::vector<edge_tuple>& edges, bool directed) { g.setEdges(to_edges(edges), directed); },
             "edges"_a, "directed"_a = GSP_IS_DIRECTED_DEFAULT)
        .def("set_edges", nb::overload_cast<gsp::ConstEdgeGenerator&, bool>(&G::setEdges), "generator"_a,
             "directed"_a = GSP_IS_DIRECTED_DEFAULT)
        .def("set_weights", [](G& g, const weights_view& w, bool directed) { g.setWeights(weights_of<Matrix>(dense_of(w)), directed); },
             nb::arg("matrix").noconvert(), "directed"_a = GSP_IS_DIRECTED_DEFAULT)
        .def("set_weights", [](G& g, nb::object rows, bool directed) { g.setWeights(weights_of<Matrix>(dense_of(rows)), directed); },
             "matrix"_a, "directed"_a = GSP_IS_DIRECTED_DEFAULT)
        .def("iter_edges", nb::overload_cast<double>(&G::iterEdges, nb::const_), "thresh"_a = 0.0)
        .def("iter_edges", nb::overload_cast<double>(&G::iterEdges), "thresh"_a = 0.0)
        .def("__add__", [](const G& a, const G& b) { return a + b; }, nb::is_operator())
        .def("__mul__", [](const G& a, const G& b) { return a * b; }, nb::is_operator())
        .def("__iadd__", [](G& a, const G& b) -> G& { a += b; return a; }, nb::is_operator(), nb::rv_policy::none)
        .def("__repr__", [name](const G& g) {
            return std::string(name) + "(num_nodes=" + std::to_string(g.numNodes()) + ", directed=" + (g.isDirected() ? "True" : "False") + ")";
        });
    return cls;
}

}  // namespace

void bind_graphs(nb::module_& m) {
    namespace algo = gsp::algorithms;
    nb::class_<algo::ShortestPaths>(m, "ShortestPaths")
        .def_ro("source", &algo::ShortestPaths::source)
        .def_ro("distance", &algo::ShortestPaths::distance, "inf where there is no path")
        .def_ro("parent", &algo::ShortestPaths::parent)
        .def("path", &algo::ShortestPaths::path, "target"_a);
    nb::class_<algo::PathResult>(m, "PathResult")
        .def_ro("vertices", &algo::PathResult::vertices)
        .def_ro("cost", &algo::PathResult::cost);

    // Structs
    nb::class_<gsp::Coord>(m, "Coord")
        .def(nb::init<>())
        .def(nb::init<double, double, double>(), "x"_a, "y"_a, "z"_a = 0.0)
        .def_prop_rw("x", &gsp::Coord::x, &gsp::Coord::setX)
        .def_prop_rw("y", &gsp::Coord::y, &gsp::Coord::setY)
        .def_prop_rw("z", &gsp::Coord::z, &gsp::Coord::setZ)
        .def("set", [](gsp::Coord& c, double x, double y, double z) { c.set(x, y, z); }, "x"_a, "y"_a, "z"_a = 0.0)
        .def("detach", &gsp::Coord::detach)
        .def("is_detached", &gsp::Coord::isDetached)
        .def("__repr__", [](const gsp::Coord& c) {
            return "Coord(x=" + std::to_string(c.x()) + ", y=" + std::to_string(c.y()) + ", z=" + std::to_string(c.z()) + ")";
        });

    nb::class_<gsp::Edge>(m, "Edge")
        .def(nb::init<uint32_t, uint32_t, double>(), "source"_a, "target"_a, "weight"_a = 1.0)
        .def_prop_ro("source", &gsp::Edge::source)
        .def_prop_ro("target", &gsp::Edge::target)
        .def_prop_rw("weight", &gsp::Edge::weight, &gsp::Edge::setWeight)
        .def("detach", &gsp::Edge::detach)
        .def("is_detached", &gsp::Edge::isDetached)
        .def("__repr__", [](const gsp::Edge& e) {
            return "Edge(source=" + std::to_string(e.source()) + ", target=" + std::to_string(e.target()) + ", weight=" + std::to_string(e.weight()) + ")";
        });

    // The edges an EdgeGenerator hands out: same interface as Edge, writes go through to the graph
    nb::class_<gsp::EdgeRef, gsp::Edge>(m, "EdgeRef");

    nb::class_<gsp::Node>(m, "Node")
        .def(nb::init<uint32_t, const gsp::Coord&, const std::string&>(), "id"_a, "coord"_a, "name"_a)
        .def_rw("id", &gsp::Node::id)
        .def_rw("coord", &gsp::Node::coord)
        .def_rw("name", &gsp::Node::name)
        .def("__repr__", [](const gsp::Node& n) {
            return "Node(id=" + std::to_string(n.id) + ", coord=" + nb::cast<std::string>(nb::repr(nb::cast(n.coord))) + ", name=" + n.name + ")";
        });

    // EdgeGenerator classes: Python iterators
    nb::class_<gsp::EdgeGenerator>(m, "EdgeGenerator")
        .def("reset", &gsp::EdgeGenerator::reset)
        .def("next", &gsp::EdgeGenerator::next)
        .def("__iter__", [](gsp::EdgeGenerator& gen) -> gsp::EdgeGenerator& {
            gen.reset();
            return gen;
        })
        .def("__next__", [](gsp::EdgeGenerator& gen) -> std::optional<gsp::EdgeRef> {
            auto edge = gen.next();
            if (!edge.has_value()) throw nb::stop_iteration();
            return edge;
        });

    nb::class_<gsp::ConstEdgeGenerator>(m, "ConstEdgeGenerator")
        .def("reset", &gsp::ConstEdgeGenerator::reset)
        .def("next", &gsp::ConstEdgeGenerator::next)
        .def("__iter__", [](gsp::ConstEdgeGenerator& gen) -> gsp::ConstEdgeGenerator& {
            gen.reset();
            return gen;
        })
        .def("__next__", [](gsp::ConstEdgeGenerator& gen) -> std::optional<gsp::Edge> {
            auto edge = gen.next();
            if (!edge.has_value()) throw nb::stop_iteration();
            return edge;
        });

    // The vertices of a graph (coordinates and names) and the base class of every graph
    nb::class_<gsp::VertexGraph>(m, "VertexGraph")
        .def(nb::init<uint32_t>(), "num_nodes"_a)
        .def("set_coords", nb::overload_cast<const gsp::VertexGraph::CoordMat&>(&gsp::VertexGraph::setCoords), "coords"_a)
        .def("set_coords", nb::overload_cast<const std::vector<gsp::Coord>&>(&gsp::VertexGraph::setCoords), "coords"_a)
        .def("set_coord", nb::overload_cast<uint32_t, const gsp::Coord&>(&gsp::VertexGraph::setCoord), "idx"_a, "coord"_a)
        .def("set_coord", nb::overload_cast<uint32_t, double, double, double>(&gsp::VertexGraph::setCoord), "idx"_a, "x"_a, "y"_a, "z"_a = 0.0)
        .def("coord", nb::overload_cast<uint32_t>(&gsp::VertexGraph::coord), "idx"_a)
        .def("coord", nb::overload_cast<uint32_t>(&gsp::VertexGraph::coord, nb::const_), "idx"_a)
        .def("set_names", &gsp::VertexGraph::setNames, "names"_a)
        .def("name", &gsp::VertexGraph::name, "idx"_a)
        .def("nodes", &gsp::VertexGraph::nodes)
        .def("clear_names", &gsp::VertexGraph::clearNames)
        .def("clear_coords", &gsp::VertexGraph::clearCoords)
        .def_prop_ro("num_nodes", &gsp::VertexGraph::numNodes)
        .def_prop_ro("names", &gsp::VertexGraph::names)
        .def_prop_ro("coords", [](const gsp::VertexGraph& g) { return gsp_py::to_array(g.coords()); })
        .def_prop_ro("type", &gsp::VertexGraph::type)
        .def("__add__", &gsp::VertexGraph::operator+, nb::rv_policy::take_ownership)
        .def("__iadd__", &gsp::VertexGraph::operator+=, nb::rv_policy::reference)
        .def("__mul__", &gsp::VertexGraph::operator*, nb::rv_policy::take_ownership)
        .def("add", &gsp::VertexGraph::add, "other"_a, nb::rv_policy::take_ownership)
        .def("mul", &gsp::VertexGraph::mul, "other"_a, nb::rv_policy::take_ownership);

    nb::class_<PySignals>(m, "SignalSet")
        .def("__len__", [](const PySignals& s) { return s.names.size(); })
        .def("__getitem__", [](const PySignals& s, const nb::object& key) -> nb::object { return s.signals[s.index(key)]; })
        .def("__iter__", [](const PySignals& s) { return nb::iter(s.signals); })
        .def("__contains__", [](const PySignals& s, const std::string& name) {
            return std::find(s.names.begin(), s.names.end(), name) != s.names.end();
        })
        .def_ro("names", &PySignals::names);
    m.def("save_signals", [](const std::filesystem::path& path, const nb::object& signals) {
        gsp::io::writeSignals(path, stored_signals(signals));
    }, "path"_a, "signals"_a, "Write signals without a graph to a .gsp file; signals: a list, a dict or a SignalSet.");
    m.def("load_signals", [](const std::filesystem::path& path) {
        PySignals out;
        for (auto& s : gsp::io::readStoredSignals(path)) {
            out.names.push_back(s.name);
            if (s.single) out.signals.append(nb::cast(s.signal.astype<float>()));
            else out.signals.append(nb::cast(std::move(s.signal)));
        }
        return out;
    }, "path"_a, "The signals of a file, saved alone or with a graph.");

    // `Graph`: what SparseGraph and DenseGraph have in common
    nb::class_<gsp::BaseGraph, gsp::VertexGraph>(m, "Graph")
        .def("set_edges", &gsp::BaseGraph::setEdges, "edges"_a, "directed"_a = GSP_IS_DIRECTED_DEFAULT)
        .def("iter_edges", nb::overload_cast<double>(&gsp::BaseGraph::iterEdges, nb::const_), "thresh"_a = 0.0)
        .def("iter_edges", nb::overload_cast<double>(&gsp::BaseGraph::iterEdges), "thresh"_a = 0.0)
        .def("edges", &gsp::BaseGraph::edges, "thresh"_a = 0.0)
        .def("is_directed", &gsp::BaseGraph::isDirected)
        .def("save", [](const gsp::BaseGraph& g, const std::filesystem::path& path, const nb::object& signals) {
            gsp::io::write(g, path, stored_signals(signals));
        }, "path"_a, "signals"_a = nb::none(), "Write a .graphml or .gsp file, by the extension; signals: a list, a dict or a SignalSet.")
        .def_static("load", &gsp::io::load<gsp::SparseGraph>, "path"_a, "Read a .graphml or .gsp file as a SparseGraph.")
        .def("set_is_directed_unsafe", &gsp::BaseGraph::setIsDirectedUnsafe, "directed"_a);

    auto sparse = bind_graph_class<gsp::sparsematrix>(m, "SparseGraph");
    auto dense = bind_graph_class<gsp::densematrix>(m, "DenseGraph");

    // The functions that are the same for the two kinds: once each, a method of each class and a function of the module.
    auto both = [&] { return connective::in(sparse, dense); };

    // matrices: copies, in the form of graph_kinds.hpp
    connective::def_dispatch(m, both(), "weights", gsp_py::graph_kinds, [](const auto& g) { return g.weights(); }, "g"_a);
    connective::def_dispatch(m, both(), "laplacian", gsp_py::graph_kinds, [](const auto& g) { return g.laplacian(); }, "g"_a);
    connective::def_dispatch(m, both(), "normalized_laplacian", gsp_py::graph_kinds, [](const auto& g) { return g.normalizedLaplacian(); }, "g"_a);
    connective::def_dispatch(m, both(), "normalized_weight", gsp_py::graph_kinds, [](const auto& g) { return g.normalizedWeight(); }, "g"_a);
    connective::def_dispatch(m, both(), "asymmetric_normalized_weight", gsp_py::graph_kinds,
                           [](const auto& g) { return g.asymmetricNormalizedWeight(); }, "g"_a);
    connective::def_dispatch(m, both(), "degrees", gsp_py::graph_kinds, [](const auto& g) { return g.degrees(); }, "g"_a);

    // a new graph, of the same kind
    connective::def_dispatch(m, both(), "pagerank", gsp_py::graph_kinds, [](const auto& g, double damping) {
        using Matrix = std::decay_t<decltype(g.weights())>;
        return gsp::PageRank<Matrix>(g, damping).run();
    }, "g"_a, "damping"_a = 0.85, "PageRank of the nodes (sums to 1).");
    connective::def_dispatch(m, both(), "clone", gsp_py::graph_kinds, [](const auto& g) { return g.clone(); }, "g"_a);
    connective::def_dispatch(m, both(), "add", gsp_py::graph_kinds, [](const auto& g, const auto& other) { return g.add(other); }, "g"_a, "other"_a);
    connective::def_dispatch(m, both(), "mul", gsp_py::graph_kinds, [](const auto& g, const auto& other) { return g.mul(other); }, "g"_a, "other"_a);
    connective::def_dispatch(m, both(), "kron", gsp_py::graph_kinds, [](const auto& g, const auto& other) { return g.kron(other); }, "g"_a, "other"_a);

    // a new graph, of the other kind (or a copy when it is the same)
    connective::def_dispatch(m, both(), "to_sparse", gsp_py::graph_kinds, [](const auto& g, double thresh) { return g.toSparse(thresh); }, "g"_a,
                           "thresh"_a = 0.0);
    connective::def_dispatch(m, both(), "to_dense", gsp_py::graph_kinds, [](const auto& g, double thresh) { return g.toDense(thresh); }, "g"_a,
                           "thresh"_a = 0.0);

    // changes the graph and gives it back
    connective::def_dispatch(m, both(), "add_inplace", gsp_py::graph_kinds, [](auto& g, const auto& other) { g.iadd(other); }, "g"_a, "other"_a);

    // graph operations (GraphOps.h) and paths (algorithms/Paths.h)
    connective::def_dispatch(m, both(), "transform_weights_inplace", gsp_py::graph_kinds, [](auto& g, const nb::callable& f) {
        const nb::gil_scoped_acquire gil;  // def_dispatch releases it, and the callback is Python
        gsp::transformWeights(g, [&f](double w) { return nb::cast<double>(f(w)); });
    }, "g"_a, "f"_a);
    connective::def_dispatch(m, both(), "filter_edges_inplace", gsp_py::graph_kinds, [](auto& g, const nb::callable& keep) {
        const nb::gil_scoped_acquire gil;  // def_dispatch releases it, and the callback is Python
        gsp::filterEdges(g, [&keep](const gsp::Edge& e) { return nb::cast<bool>(keep(e.detach())); });
    }, "g"_a, "keep"_a);
    connective::def_dispatch(m, both(), "induced_subgraph", gsp_py::graph_kinds,
                           [](const auto& g, const std::vector<uint32_t>& nodes) { return gsp::inducedSubgraph(g, nodes); }, "g"_a, "nodes"_a);
    connective::def_dispatch(m, both(), "line_graph", gsp_py::graph_kinds, [](const auto& g) { return gsp::lineGraph(g); }, "g"_a);
    connective::def_dispatch(m, both(), "bfs", gsp_py::graph_kinds,
                           [](const auto& g, uint32_t source) { return gsp::algorithms::bfs(g, source); }, "g"_a, "source"_a);
    connective::def_dispatch(m, both(), "dijkstra", gsp_py::graph_kinds,
                           [](const auto& g, uint32_t source) { return gsp::algorithms::dijkstra(g, source); }, "g"_a, "source"_a);
    connective::def_dispatch(m, both(), "astar", gsp_py::graph_kinds, [](const auto& g, uint32_t source, uint32_t target, const nb::callable& h) {
        const nb::gil_scoped_acquire gil;  // def_dispatch releases it, and the callback is Python
        return gsp::algorithms::astar(g, source, target, [&h](uint32_t v) { return nb::cast<double>(h(v)); });
    }, "g"_a, "source"_a, "target"_a, "heuristic"_a);
}
