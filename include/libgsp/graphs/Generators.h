//
// Graph generators: deterministic families, random models and point-cloud (nearest-neighbour) graphs.
//

#ifndef LIBGSP_GRAPHS_GENERATORS_H
#define LIBGSP_GRAPHS_GENERATORS_H
#pragma once

// gsp::graphs builds ready-made undirected graphs with generator objects (builders).
//
//   - the parameters that define the graph go to the constructor: Grid2d(rows, cols), ErdosRenyi(n, p)
//   - the secondary ones are fluent setters: setSeed, setNoise, setNeighbors, ...
//   - build() creates the graph; a generator can be kept and built again (for example with other seeds)
//
//   auto g = gsp::graphs::Ring(100).build();                                  // gsp::SparseGraph
//   auto d = gsp::graphs::Grid2d(8, 8).build<gsp::DenseGraph>();
//   auto e = gsp::graphs::Grid2d(8, 8).build<gsp::EdgeGraph>();               // an edge list, no matrix
//   auto r = gsp::graphs::ErdosRenyi(10000, 0.001).setSeed(7).build();
//   auto m = gsp::graphs::TwoMoons(500).setNoise(0.1).setNeighbors(8).setSeed(3).build();
//
//   gsp::graphs::BarabasiAlbert ba(1000, 3);
//   for (std::uint64_t seed = 0; seed < 100; ++seed) use(ba.setSeed(seed).build());
//
// Conventions
//   - Graphs are undirected, without self loops, and every edge has weight 1 -- except the point-cloud graphs,
//     whose weights come from a Gaussian kernel (see setSigma and setWeighted).
//   - Nodes are numbered 0 .. num_nodes - 1; the numbering of each family is documented on its class.
//   - Every generator sets the vertex coordinates (x, y, z).  The families that have a natural layout use it; the
//     others (ErdosRenyi, BarabasiAlbert, RandomRegular, StochasticBlockModel, RandomTree) get the layout that suits
//     them, the choice of gsp::layout::Auto(): Spring, ForceAtlas2 or Radial.  That is the default, up to 10000 nodes
//     (above that these families build without coordinates, because the layout costs too much for a default; a plot
//     lays such a graph out itself).  The layout is computed once per build(), from the seed of the generator.
//     setLayout(...) replaces it with any gsp::layout; setLayout(Auto()) only sets the dimension or the seed of the
//     automatic choice (and has no size limit); clearLayout() builds without coordinates:
//         gsp::graphs::ErdosRenyi(1000, 0.01).setSeed(1).setLayout(gsp::layout::Spring().setSeed(1)).build();
//         gsp::graphs::BarabasiAlbert(300, 2).setSeed(1).setLayout(gsp::layout::Auto().setDim(2)).build();
//         gsp::graphs::ErdosRenyi(1000, 0.01).clearLayout().build();
//     Call setLayout last: it returns the common base class, so the setters of the generator cannot follow it.
//   - Random generators have a seed (default 0) and are reproducible: the same parameters and seed give the same
//     graph on every platform and standard library (they use gsp::DeterministicRandom, not <random>).
//   - Invalid arguments throw std::invalid_argument, from the constructor or the setter that received them.
//
// A generator of your own derives from GraphGenerator and implements topology():
//
//   class Edge01 : public gsp::graphs::GraphGenerator {
//       gsp::graphs::Topology topology() const override { return {2, {{0, 1, 1.0}}, {}}; }
//   };
//
// The algorithms live in src/sources/GraphGenerators.cpp; build<G>() only turns their result into a graph.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <Eigen/Core>
#include <Eigen/SparseCore>

#include "libgsp/EdgeGraph.h"
#include "libgsp/Graph.h"
#include "libgsp/layout/Layout.h"
#include "libgsp/utils/Export.h"
#include "libgsp/utils/Types.h"

namespace gsp::graphs {

/// Plain description of a graph, what a generator's topology() returns: the undirected edges and, optionally, the
/// coordinates.  build() calls normalize(), so a custom generator may give the edges in any order and direction.
struct Topology {
    std::uint32_t num_nodes = 0;
    std::vector<Eigen::Triplet<double>> edges;  // (node, node, weight)
    Eigen::MatrixXd coords;                     // num_nodes x 3, or empty when there is no natural layout

    /// Brings the edges to the form row < col, sorted, each one once (of repeated edges the first is kept).
    /// Throws std::invalid_argument for a node out of range, a self loop, a non-finite weight or coords of a wrong shape.
    void normalize() {
        if (coords.size() != 0 && (coords.rows() != static_cast<Eigen::Index>(num_nodes) || coords.cols() != 3))
            throw std::invalid_argument("Topology: coords must be empty or num_nodes x 3");
        for (auto& e : edges) {
            if (e.row() < 0 || e.col() < 0 || static_cast<std::uint32_t>(e.row()) >= num_nodes ||
                static_cast<std::uint32_t>(e.col()) >= num_nodes || e.row() == e.col() || !std::isfinite(e.value()))
                throw std::invalid_argument("Topology: invalid edge (" + std::to_string(e.row()) + ", " + std::to_string(e.col()) + ")");
            if (e.row() > e.col()) e = Eigen::Triplet<double>(e.col(), e.row(), e.value());
        }
        const auto less = [](const auto& a, const auto& b) { return a.row() != b.row() ? a.row() < b.row() : a.col() < b.col(); };
        const auto same = [](const auto& a, const auto& b) { return a.row() == b.row() && a.col() == b.col(); };
        if (!std::is_sorted(edges.begin(), edges.end(), less)) std::stable_sort(edges.begin(), edges.end(), less);
        edges.erase(std::unique(edges.begin(), edges.end(), same), edges.end());
    }
};

namespace detail {

/// The weight matrix type of a Graph<Matrix>.
template <class G>
struct MatrixOf {
    static_assert(sizeof(G) == 0, "build<G>(): G is gsp::SparseGraph, gsp::DenseGraph or gsp::EdgeGraph");
};
template <class Matrix>
struct MatrixOf<gsp::Graph<Matrix>> {
    using type = Matrix;
};

/// Builds the undirected EdgeGraph described by `topology`: the edge list, no matrix.
inline gsp::EdgeGraph assembleEdges(const Topology& topology) {
    std::vector<gsp::Edge> edges;
    edges.reserve(topology.edges.size());
    for (const auto& e : topology.edges)
        edges.emplace_back(static_cast<std::uint32_t>(e.row()), static_cast<std::uint32_t>(e.col()), e.value());
    gsp::EdgeGraph graph(topology.num_nodes);
    graph.setEdges(edges, false);
    if (topology.coords.cols() == 3 && topology.coords.rows() == static_cast<Eigen::Index>(topology.num_nodes))
        graph.setCoords(topology.coords);
    return graph;
}

/// Builds the undirected Graph<Matrix> described by `topology`.
template <class Matrix>
gsp::Graph<Matrix> assemble(const Topology& topology) {
    using scalar_type = typename gsp::Graph<Matrix>::scalar_type;

    const auto n = static_cast<Eigen::Index>(topology.num_nodes);
    gsp::Graph<Matrix> graph(topology.num_nodes);

    Matrix weights;
    if constexpr (gsp::types::is_eigen_sparse<Matrix>::value) {
        std::vector<Eigen::Triplet<scalar_type>> triplets;
        triplets.reserve(2 * topology.edges.size());
        for (const auto& e : topology.edges) {
            triplets.emplace_back(e.row(), e.col(), static_cast<scalar_type>(e.value()));
            triplets.emplace_back(e.col(), e.row(), static_cast<scalar_type>(e.value()));
        }
        weights.resize(n, n);
        weights.setFromTriplets(triplets.begin(), triplets.end());
        weights.makeCompressed();
    } else {
        weights = Matrix::Zero(n, n);
        for (const auto& e : topology.edges) {
            weights(e.row(), e.col()) = static_cast<scalar_type>(e.value());
            weights(e.col(), e.row()) = static_cast<scalar_type>(e.value());
        }
    }
    graph.setWeights(weights, false);

    if (topology.coords.cols() == 3 && topology.coords.rows() == n) graph.setCoords(topology.coords);
    return graph;
}

/// Settings of the nearest-neighbour graphs.
struct NeighborOptions {
    std::uint32_t k = 6;
    bool weighted = true;
    double sigma = 0.0;
    bool mutual = false;
};

}  // namespace detail

// ===============================================================================================================
// Base class
// ===============================================================================================================

/// Common interface of all generators: build() creates the graph.  A generator can be built any number of times;
/// for fixed parameters (and seed) every build gives the same graph.
class GSP_API GraphGenerator {
public:
    virtual ~GraphGenerator() = default;

    /// The graph, as the graph type `G`: gsp::SparseGraph (default), gsp::DenseGraph or gsp::EdgeGraph.
    template <class G = gsp::SparseGraph>
    [[nodiscard]] G build() const {
        if constexpr (std::is_same_v<G, gsp::EdgeGraph>)
            return detail::assembleEdges(laidOutTopology());
        else
            return detail::assemble<typename detail::MatrixOf<G>::type>(laidOutTopology());
    }

    /// Places the nodes with `layout` (a copy is kept), instead of the natural layout of the family, if it has one.
    /// The layout sees the edges of the generated graph, so it is computed once per build().
    template <class L>
    GraphGenerator& setLayout(const L& layout) {
        static_assert(std::is_base_of_v<gsp::layout::Layout, L>, "setLayout: the argument must be a gsp::layout::Layout");
        if constexpr (std::is_same_v<L, gsp::layout::Auto>) {
            auto_ = layout;
            auto_explicit_ = true;
            layout_.reset();
        } else {
            layout_ = std::make_shared<const L>(layout);
        }
        drop_coords_ = false;
        return *this;
    }

    /// Builds graphs without vertex coordinates, even for the families that have a natural layout.
    GraphGenerator& clearLayout() {
        layout_.reset();
        auto_ = gsp::layout::Auto();
        auto_explicit_ = false;
        drop_coords_ = true;
        return *this;
    }

protected:
    GraphGenerator() = default;
    GraphGenerator(const GraphGenerator&) = default;
    GraphGenerator& operator=(const GraphGenerator&) = default;

    [[nodiscard]] virtual Topology topology() const = 0;

    /// The layout that Auto() stands for in this family, for a graph of `num_nodes` nodes.  nullptr (default) = the
    /// family has a natural layout, which is kept.  The families without one override it.
    [[nodiscard]] virtual std::unique_ptr<gsp::layout::Layout> autoLayout(const gsp::layout::Auto& options, std::uint32_t num_nodes) const {
        (void)options;
        (void)num_nodes;
        return nullptr;
    }

private:
    /// topology() with the coordinates chosen by setLayout() / clearLayout().
    [[nodiscard]] Topology laidOutTopology() const {
        Topology t = topology();
        t.normalize();
        if (layout_) {
            t.coords = layout_->compute(t.num_nodes, t.edges);
        } else if (drop_coords_) {
            t.coords.resize(0, 0);
        } else if (t.num_nodes > 0 && !(t.coords.cols() == 3 && t.coords.rows() == static_cast<Eigen::Index>(t.num_nodes)) &&
                   (auto_explicit_ || t.num_nodes <= gsp::layout::Auto::maxSpringNodes())) {
            // no natural layout: the automatic one (the default, unless the graph is big and Auto() was not asked for)
            if (const auto chosen = autoLayout(auto_, t.num_nodes)) t.coords = chosen->compute(t.num_nodes, t.edges);
        }
        return t;
    }

    std::shared_ptr<const gsp::layout::Layout> layout_;  // set by setLayout(L) for every layout but Auto
    gsp::layout::Auto auto_;                              // the settings of the automatic choice
    bool auto_explicit_ = false;                          // setLayout(Auto()) was called
    bool drop_coords_ = false;
};

namespace detail {

// Building blocks of the setters.  They are class templates over the concrete generator (`Derived`), so that the
// setters return it and can be chained in any order: Sensor(64).setNeighbors(8).setSeed(2).setSigma(0.3).

/// Adds setSeed / seed.
template <class Derived, class Base = GraphGenerator>
class Seeded : public Base {
public:
    Derived& setSeed(std::uint64_t seed) {
        seed_ = seed;
        return static_cast<Derived&>(*this);
    }
    [[nodiscard]] std::uint64_t seed() const { return seed_; }

protected:
    std::uint64_t seed_ = 0;
};

/// Adds the nearest-neighbour settings: neighbours per node, kernel width, weighted or not, mutual or not.
template <class Derived, class Base = GraphGenerator>
class NeighborBased : public Base {
public:
    /// Number of nearest neighbours of every node (default 6); clamped to num_nodes - 1.
    Derived& setNeighbors(std::uint32_t k) {
        if (k == 0) throw std::invalid_argument("setNeighbors: k must be at least 1");
        options_.k = k;
        return static_cast<Derived&>(*this);
    }
    /// Gaussian kernel width: an edge of length d gets the weight exp(-d^2 / (2 sigma^2)).
    /// 0 (default) = automatic: the mean distance to the k-th neighbour (1 if that is 0).
    Derived& setSigma(double sigma) {
        if (!(sigma >= 0.0)) throw std::invalid_argument("setSigma: sigma must be non-negative");
        options_.sigma = sigma;
        return static_cast<Derived&>(*this);
    }
    /// true (default): kernel weights.  false: every weight is 1.
    Derived& setWeighted(bool weighted) {
        options_.weighted = weighted;
        return static_cast<Derived&>(*this);
    }
    /// false (default): an edge exists when either endpoint is among the other's k nearest.
    /// true: only when both are.
    Derived& setMutual(bool mutual) {
        options_.mutual = mutual;
        return static_cast<Derived&>(*this);
    }

    [[nodiscard]] std::uint32_t neighbors() const { return options_.k; }
    [[nodiscard]] double sigma() const { return options_.sigma; }
    [[nodiscard]] bool weighted() const { return options_.weighted; }
    [[nodiscard]] bool mutual() const { return options_.mutual; }

protected:
    NeighborOptions options_;
};

}  // namespace detail

// ===============================================================================================================
// Deterministic families
// ===============================================================================================================

/// Complete graph K_n: every pair of nodes is joined.  Layout: unit circle.
class GSP_API Complete : public GraphGenerator {
public:
    explicit Complete(std::uint32_t num_nodes);

protected:
    [[nodiscard]] Topology topology() const override;

private:
    std::uint32_t num_nodes_;
};

/// Path P_n: node i is joined to node i + 1.  Layout: node i at (i, 0).
class GSP_API Path : public GraphGenerator {
public:
    explicit Path(std::uint32_t num_nodes);

protected:
    [[nodiscard]] Topology topology() const override;

private:
    std::uint32_t num_nodes_;
};

/// Ring (cycle) C_n: node i is joined to the `neighbors` nodes on each side, i +- 1 .. i +- neighbors (mod n).
/// `neighbors` = 1 is the plain cycle.  Layout: unit circle.
class GSP_API Ring : public GraphGenerator {
public:
    explicit Ring(std::uint32_t num_nodes, std::uint32_t neighbors = 1);

protected:
    [[nodiscard]] Topology topology() const override;

private:
    std::uint32_t num_nodes_, neighbors_;
};

/// Star S_n: node 0 is the hub, joined to every other node.  Layout: hub at the origin, leaves on the unit circle.
class GSP_API Star : public GraphGenerator {
public:
    explicit Star(std::uint32_t num_nodes);

protected:
    [[nodiscard]] Topology topology() const override;

private:
    std::uint32_t num_nodes_;
};

/// Rectangular grid of `rows` x `cols` nodes with 4-neighbour connectivity.
/// Node (r, c) has index r * cols + c and sits at (c, r, 0).
class GSP_API Grid2d : public GraphGenerator {
public:
    Grid2d(std::uint32_t rows, std::uint32_t cols);

protected:
    [[nodiscard]] Topology topology() const override;

private:
    std::uint32_t rows_, cols_;
};

/// Torus: the `rows` x `cols` grid with wrap-around in both directions (every node has degree 4 when rows and
/// cols are at least 3).  Node (r, c) has index r * cols + c; the layout is a torus surface in 3D.
class GSP_API Torus : public GraphGenerator {
public:
    Torus(std::uint32_t rows, std::uint32_t cols);

protected:
    [[nodiscard]] Topology topology() const override;

private:
    std::uint32_t rows_, cols_;
};

/// Balanced `branching`-ary tree of the given `height` (a single root has height 0), with
/// (branching^(height+1) - 1) / (branching - 1) nodes numbered level by level: node i has the children
/// branching * i + 1 .. branching * i + branching.  Layout: one row per level, root on top.
class GSP_API BalancedTree : public GraphGenerator {
public:
    BalancedTree(std::uint32_t branching, std::uint32_t height);

protected:
    [[nodiscard]] Topology topology() const override;

private:
    std::uint32_t branching_, height_;
};

/// Wheel W_n: node 0 is the hub, joined to every node of a cycle through nodes 1 .. n - 1.
/// Layout: hub at the origin, the rim on the unit circle.
class GSP_API Wheel : public GraphGenerator {
public:
    explicit Wheel(std::uint32_t num_nodes);

protected:
    [[nodiscard]] Topology topology() const override;

private:
    std::uint32_t num_nodes_;
};

/// Complete bipartite graph K_{a,b}: nodes 0 .. a - 1 form the first side, the next b nodes the second one, and
/// every node of one side is joined to every node of the other.  Layout: two columns.
class GSP_API CompleteBipartite : public GraphGenerator {
public:
    CompleteBipartite(std::uint32_t size_a, std::uint32_t size_b);

protected:
    [[nodiscard]] Topology topology() const override;

private:
    std::uint32_t size_a_, size_b_;
};

/// The wiring of a fully connected neural network: `layer_sizes[l]` nodes in layer l, every one joined to every node
/// of the next layer, no edges inside a layer (not the complete graph, see Complete).  Nodes are numbered layer by
/// layer; CompleteBipartite(a, b) is FullyConnected({a, b}).  Layout: one column per layer.
class GSP_API FullyConnected : public GraphGenerator {
public:
    explicit FullyConnected(std::vector<std::uint32_t> layer_sizes);

protected:
    [[nodiscard]] Topology topology() const override;

private:
    std::vector<std::uint32_t> layer_sizes_;
};

/// Box grid of `layers` x `rows` x `cols` nodes with 6-neighbour connectivity.
/// Node (l, r, c) has index (l * rows + r) * cols + c and sits at (c, r, l).
class GSP_API Grid3d : public GraphGenerator {
public:
    Grid3d(std::uint32_t layers, std::uint32_t rows, std::uint32_t cols);

protected:
    [[nodiscard]] Topology topology() const override;

private:
    std::uint32_t layers_, rows_, cols_;
};

/// Hypercube Q_d: 2^d nodes, two of them are joined when their indices differ in exactly one bit.
/// Layout: the low ceil(d / 2) bits of the index give x, the remaining bits give y.
class GSP_API Hypercube : public GraphGenerator {
public:
    explicit Hypercube(std::uint32_t dimension);

protected:
    [[nodiscard]] Topology topology() const override;

private:
    std::uint32_t dimension_;
};

/// Ring of cliques: `num_cliques` complete graphs of `clique_size` nodes, numbered one after the other, with the
/// last node of every clique joined to the first node of the next one (cyclically).  A classic benchmark for
/// community detection.  Layout: the cliques on a big circle, the nodes of each one on a small circle.
class GSP_API RingOfCliques : public GraphGenerator {
public:
    RingOfCliques(std::uint32_t num_cliques, std::uint32_t clique_size);

protected:
    [[nodiscard]] Topology topology() const override;

private:
    std::uint32_t num_cliques_, clique_size_;
};

/// Circulant graph C_n(offsets): node i is joined to the nodes i +- d (mod n) for every offset d.  Offsets d and
/// n - d are the same, so every offset is in 1 .. n - 1; d = n / 2 gives a perfect matching.  Ring(n, k) is
/// Circulant(n, {1, .., k}).  Layout: unit circle.
class GSP_API Circulant : public GraphGenerator {
public:
    Circulant(std::uint32_t num_nodes, std::vector<std::uint32_t> offsets);

protected:
    [[nodiscard]] Topology topology() const override;

private:
    std::uint32_t num_nodes_;
    std::vector<std::uint32_t> offsets_;
};

/// Harary graph H_{k,n}: the standard deterministic k-regular graph on n nodes (the counterpart of RandomRegular),
/// a circulant: node i is joined to i +- 1 .. i +- k / 2 and, for odd k, also to the opposite node i + n / 2.
/// Requires k < num_nodes and num_nodes * k even.  Layout: unit circle.
class GSP_API Harary : public GraphGenerator {
public:
    Harary(std::uint32_t num_nodes, std::uint32_t degree);

protected:
    [[nodiscard]] Topology topology() const override;

private:
    std::uint32_t num_nodes_, degree_;
};

/// Rook's graph: the `rows` x `cols` board in which two cells are joined when a rook moves between them, that
/// is when they share a row or a column (the Cartesian product K_rows x K_cols).
/// Node (r, c) has index r * cols + c and sits at (c, r, 0).
class GSP_API Rook : public GraphGenerator {
public:
    Rook(std::uint32_t rows, std::uint32_t cols);

protected:
    [[nodiscard]] Topology topology() const override;

private:
    std::uint32_t rows_, cols_;
};

/// Generalized Petersen graph GP(n, k), 1 <= k and 2k < n: an outer n-cycle (nodes 0 .. n - 1), an inner star
/// polygon (nodes n .. 2n - 1, node n + i joined to n + (i + k) mod n) and a spoke between node i and node n + i.
/// Cubic (3-regular) on 2n nodes; GP(n, 1) is the prism, GP(8, 3) the Moebius-Kantor graph.
/// Layout: outer cycle on the unit circle, inner polygon on the circle of radius 1/2.
class GSP_API GeneralizedPetersen : public GraphGenerator {
public:
    GeneralizedPetersen(std::uint32_t n, std::uint32_t k);

protected:
    [[nodiscard]] Topology topology() const override;

private:
    std::uint32_t n_, k_;
};

/// The Petersen graph, GP(5, 2): 10 nodes, 15 edges, 3-regular, diameter 2, girth 5 -- the smallest cubic graph
/// without triangles and 4-cycles.  Nodes 0 .. 4 form the outer pentagon, nodes 5 .. 9 the inner pentagram.
class GSP_API Petersen : public GraphGenerator {
public:
    Petersen() = default;

protected:
    [[nodiscard]] Topology topology() const override;
};

// ===============================================================================================================
// Random models
// ===============================================================================================================

/// Erdos-Renyi G(n, p): every pair of nodes is joined independently with probability `p`, in O(n + edges) time.
class GSP_API ErdosRenyi : public detail::Seeded<ErdosRenyi> {
public:
    ErdosRenyi(std::uint32_t num_nodes, double p);

protected:
    [[nodiscard]] Topology topology() const override;
    [[nodiscard]] std::unique_ptr<gsp::layout::Layout> autoLayout(const gsp::layout::Auto& options, std::uint32_t num_nodes) const override;

private:
    std::uint32_t num_nodes_;
    double p_;
};

/// Barabasi-Albert preferential attachment: starts from a star on `attach` + 1 nodes, then every new node joins
/// `attach` distinct existing nodes chosen with probability proportional to their degree.
/// Requires 1 <= attach < num_nodes.
class GSP_API BarabasiAlbert : public detail::Seeded<BarabasiAlbert> {
public:
    BarabasiAlbert(std::uint32_t num_nodes, std::uint32_t attach);

protected:
    [[nodiscard]] Topology topology() const override;
    [[nodiscard]] std::unique_ptr<gsp::layout::Layout> autoLayout(const gsp::layout::Auto& options, std::uint32_t num_nodes) const override;

private:
    std::uint32_t num_nodes_, attach_;
};

/// Random `degree`-regular graph (every node has exactly `degree` neighbours), sampled with the pairing model of
/// Steger and Wormald.  Requires degree < num_nodes and num_nodes * degree even.
class GSP_API RandomRegular : public detail::Seeded<RandomRegular> {
public:
    RandomRegular(std::uint32_t num_nodes, std::uint32_t degree);

protected:
    [[nodiscard]] Topology topology() const override;
    [[nodiscard]] std::unique_ptr<gsp::layout::Layout> autoLayout(const gsp::layout::Auto& options, std::uint32_t num_nodes) const override;

private:
    std::uint32_t num_nodes_, degree_;
};

/// Stochastic block model: nodes of the same block are joined with probability `p_intra`, nodes of different
/// blocks with `p_inter`.  Blocks are contiguous index ranges, in the order given.
class GSP_API StochasticBlockModel : public detail::Seeded<StochasticBlockModel> {
public:
    /// Blocks of the given sizes.
    StochasticBlockModel(std::vector<std::uint32_t> block_sizes, double p_intra, double p_inter);

    /// `num_blocks` blocks of (almost) equal size: the first num_nodes % num_blocks blocks get one node more.
    StochasticBlockModel(std::uint32_t num_nodes, std::uint32_t num_blocks, double p_intra, double p_inter);

protected:
    [[nodiscard]] Topology topology() const override;
    [[nodiscard]] std::unique_ptr<gsp::layout::Layout> autoLayout(const gsp::layout::Auto& options, std::uint32_t num_nodes) const override;

private:
    std::vector<std::uint32_t> block_sizes_;
    double p_intra_, p_inter_;
};

/// Watts-Strogatz small-world graph: a ring lattice in which every node is joined to its `k` nearest nodes
/// (k / 2 on each side), then every lattice edge is rewired with probability `p`: it keeps one endpoint and gets
/// a uniformly random new other one (never a self loop or a duplicate).  The number of edges stays n * k / 2.
/// For small p the graph keeps the high clustering of the lattice but has short paths, like real networks;
/// p = 0 is the lattice itself and p = 1 is close to a random graph.  Requires k even and k < num_nodes.
/// Layout: unit circle.
class GSP_API WattsStrogatz : public detail::Seeded<WattsStrogatz> {
public:
    WattsStrogatz(std::uint32_t num_nodes, std::uint32_t k, double p);

protected:
    [[nodiscard]] Topology topology() const override;

private:
    std::uint32_t num_nodes_, k_;
    double p_;
};

/// Newman-Watts-Strogatz small-world graph: the same ring lattice, but instead of rewiring edges, a shortcut to
/// a uniformly random node is added with probability `p` for every lattice edge.  No edge is removed, so the graph
/// stays connected.  Requires k even and k < num_nodes.  Layout: unit circle.
class GSP_API NewmanWattsStrogatz : public detail::Seeded<NewmanWattsStrogatz> {
public:
    NewmanWattsStrogatz(std::uint32_t num_nodes, std::uint32_t k, double p);

protected:
    [[nodiscard]] Topology topology() const override;

private:
    std::uint32_t num_nodes_, k_;
    double p_;
};

/// Uniform random tree: every labelled tree on `num_nodes` nodes is equally likely (random Pruefer sequence).
class GSP_API RandomTree : public detail::Seeded<RandomTree> {
public:
    explicit RandomTree(std::uint32_t num_nodes);

protected:
    [[nodiscard]] Topology topology() const override;
    [[nodiscard]] std::unique_ptr<gsp::layout::Layout> autoLayout(const gsp::layout::Auto& options, std::uint32_t num_nodes) const override;

private:
    std::uint32_t num_nodes_;
};

// ===============================================================================================================
// Point clouds
// ===============================================================================================================

/// Nearest-neighbour graph of the rows of `points` (num_points x dimension).  Node i is joined to its k nearest
/// points (Euclidean distance, see setNeighbors, setSigma, setWeighted and setMutual); the layout is the points
/// themselves when the dimension is at most 3.
class GSP_API NearestNeighbors : public detail::NeighborBased<NearestNeighbors> {
public:
    explicit NearestNeighbors(Eigen::MatrixXd points);

protected:
    [[nodiscard]] Topology topology() const override;

private:
    Eigen::MatrixXd points_;
};

/// Sensor network: `num_nodes` points drawn uniformly in the unit square, joined to their nearest neighbours.
class GSP_API Sensor : public detail::NeighborBased<Sensor, detail::Seeded<Sensor>> {
public:
    explicit Sensor(std::uint32_t num_nodes);

protected:
    [[nodiscard]] Topology topology() const override;

private:
    std::uint32_t num_nodes_;
};

/// A comet: node 0 joined to nodes 1 .. star_degree (the head), and a path from node star_degree to the end (the tail).
class GSP_API Comet : public GraphGenerator {
public:
    explicit Comet(std::uint32_t num_nodes = 32, std::uint32_t star_degree = 12);

protected:
    [[nodiscard]] Topology topology() const override;

private:
    std::uint32_t num_nodes_;
    std::uint32_t star_degree_;
};

/// Noisy points along a spiral, numbered along the arc, joined to those of their nearest neighbours that are less than
/// `bandwidth` positions away (GSPBox gsp_spiral; default 24 neighbours).  setNoise: uniform in [0, noise).
class GSP_API Spiral : public detail::NeighborBased<Spiral, detail::Seeded<Spiral>> {
public:
    explicit Spiral(std::uint32_t num_nodes = 200);

    Spiral& setTurns(double turns);
    Spiral& setStart(double degrees);
    Spiral& setNoise(double noise);
    Spiral& setBandwidth(std::uint32_t bandwidth);

protected:
    [[nodiscard]] Topology topology() const override;

private:
    std::uint32_t num_nodes_;
    double turns_ = 3.0;
    double start_ = 90.0;
    double noise_ = 5.0;
    std::uint32_t bandwidth_ = 4;
};

/// The map of Iran (x = longitude * cos 32.5, y = latitude, degrees), deterministic, all weights 1.  By default a mesh:
/// points on the border and spread over the inside, joined when no other point lies in the circle on the edge
/// (Gabriel graph).  With setStringArt: every point is a pin on the border, and the threads stay inside the map.
class GSP_API Iran : public GraphGenerator {
public:
    explicit Iran(std::uint32_t num_nodes = 400);

    Iran& setStringArt(bool string_art);

protected:
    [[nodiscard]] Topology topology() const override;

private:
    std::uint32_t num_nodes_;
    bool string_art_ = false;
};

/// Swiss roll: points on the rolled-up plane t -> (t cos t, 21 h, t sin t), t in [1.5 pi, 4.5 pi], h in [0, 1]
/// (the scikit-learn definition), plus Gaussian noise, joined to their nearest neighbours.
class GSP_API SwissRoll : public detail::NeighborBased<SwissRoll, detail::Seeded<SwissRoll>> {
public:
    explicit SwissRoll(std::uint32_t num_nodes);

    /// Standard deviation of the Gaussian noise added to every coordinate (default 0).
    SwissRoll& setNoise(double noise);
    [[nodiscard]] double noise() const { return noise_; }

protected:
    [[nodiscard]] Topology topology() const override;

private:
    std::uint32_t num_nodes_;
    double noise_ = 0.0;
};

/// Two interleaving half circles ("two moons") plus Gaussian noise, joined to their nearest neighbours.  The first
/// ceil(num_nodes / 2) nodes form the upper moon, the rest the lower one.
class GSP_API TwoMoons : public detail::NeighborBased<TwoMoons, detail::Seeded<TwoMoons>> {
public:
    explicit TwoMoons(std::uint32_t num_nodes);

    /// Standard deviation of the Gaussian noise added to every coordinate (default 0.05).
    TwoMoons& setNoise(double noise);
    [[nodiscard]] double noise() const { return noise_; }

protected:
    [[nodiscard]] Topology topology() const override;

private:
    std::uint32_t num_nodes_;
    double noise_ = 0.05;
};

/// `num_nodes` points drawn uniformly on the unit sphere, joined to their nearest neighbours.
class GSP_API Sphere : public detail::NeighborBased<Sphere, detail::Seeded<Sphere>> {
public:
    explicit Sphere(std::uint32_t num_nodes);

protected:
    [[nodiscard]] Topology topology() const override;

private:
    std::uint32_t num_nodes_;
};

/// Random geometric graph: `num_nodes` points drawn uniformly in the unit square (cube, interval), two of them are
/// joined when their distance is at most `radius`.  Built in O(n + edges) with a grid of cells.  Layout: the points.
class GSP_API RandomGeometric : public detail::Seeded<RandomGeometric> {
public:
    RandomGeometric(std::uint32_t num_nodes, double radius);

    /// Dimension of the space, 1, 2 (default) or 3.
    RandomGeometric& setDimension(std::uint32_t dimension);
    [[nodiscard]] std::uint32_t dimension() const { return dimension_; }

protected:
    [[nodiscard]] Topology topology() const override;

private:
    std::uint32_t num_nodes_;
    double radius_;
    std::uint32_t dimension_ = 2;
};

}  // namespace gsp::graphs

#endif  // LIBGSP_GRAPHS_GENERATORS_H
