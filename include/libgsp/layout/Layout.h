//
// Graph layouts: where to put the nodes of a graph that has no coordinates of its own.
//

#ifndef LIBGSP_LAYOUT_LAYOUT_H
#define LIBGSP_LAYOUT_LAYOUT_H
#pragma once

// gsp::layout computes vertex coordinates.  A layout is a small object with fluent setters; compute() returns the
// coordinates as an n x 3 matrix (z = 0 for 2D), the shape of VertexGraph::coords().  It does not change the graph:
// like networkx's *_layout functions it only returns the positions.
//
//   Eigen::MatrixXd xy = gsp::layout::Spring().setSeed(1).setIterations(100).compute(graph);
//   graph.setCoords(xy);
//
//   // or hand the layout to a generator, which sets the coordinates when it builds the graph:
//   auto g = gsp::graphs::ErdosRenyi(1000, 0.01).setLayout(gsp::layout::Spring().setSeed(1)).build();
//
// Layouts                      cost per layout (n nodes, m edges)
//   Spring       Fruchterman-Reingold force-directed layout, as networkx.spring_layout (the default of nx.draw).
//                                O(iterations * (n log n + m)) with Barnes-Hut
//   Stress       stress majorization: Euclidean distances follow the shortest-path distances.  Tidy and nearly
//                independent of the seed; good for trees and sparse graphs.   O(n^2) memory, O(n (n + m)) + O(iterations * n^2) time
//   SparseStress stress majorization over the edges and k pivots only, for big graphs.
//                O(k n + m) memory, O(k (n + m) + k^2 n) + O(iterations * (k n + m)) time
//   ForceAtlas2  force-directed layout made for scale-free networks (hubs, hairballs), with Barnes-Hut.
//                                O(iterations * (n log n + m))
//   Radial       rings of equal distance from a root node, one wedge per subtree.  O(n + m)
//   Shell        concentric rings by degree: hubs in the middle.  O(n log n + m)
//   Circular     the nodes on the unit circle, in index order (networkx.circular_layout).  O(n)
//   Random       uniform random positions in [0, 1)^dim (networkx.random_layout).  O(n)
//   Auto         chooses one of the layouts above from the structure of the graph (see below).  A generator
//                (gsp::graphs) chooses by the family of the graph it builds instead.
//
// Conventions
//   - Dimensions: setDim(2) gives a flat layout (z = 0), setDim(3) a 3D one, setDim(0) -- the default -- lets the
//     layout choose (today: 3).  In 3D, Circular, Shell and Radial use spheres (points spread evenly with a
//     Fibonacci spiral) where the 2D layout uses circles.  effectiveDim() tells the dimension that compute() uses.
//   - Edges are undirected: the pair (i, j) and the pair (j, i) are the same edge; a repeated pair counts once, with
//     the largest of its weights; self loops are ignored.  The weight of an edge makes its attraction stronger.
//   - The random start positions use gsp::DeterministicRandom: they depend only on the seed, never on the platform
//     or the standard library.  (The force iterations are floating-point sums, so the final coordinates can differ
//     in the last digits between compilers.)
//   - Invalid arguments throw std::invalid_argument, from the setter that received them or from compute().
//
// Threads: the Barnes-Hut repulsion of Spring and ForceAtlas2 uses several threads for big graphs (see
// libgsp/utils/Threads.h); the coordinates do not depend on how many.
//
// The algorithms live in src/sources/Layout.cpp.

#include <cstdint>
#include <stdexcept>
#include <vector>

#include <Eigen/Core>
#include <Eigen/SparseCore>

#include "libgsp/utils/Export.h"

namespace gsp {
class BaseGraph;
}

namespace gsp::layout {

/// Undirected edges as (node, node, weight) triplets.
using EdgeList = std::vector<Eigen::Triplet<double>>;

/// Common interface of all layouts.
class GSP_API Layout {
public:
    virtual ~Layout() = default;

    /// Coordinates (num_nodes x 3) of a graph given by its node count and its edges.  This is the form the
    /// generators use, before the graph exists.
    [[nodiscard]] virtual Eigen::MatrixXd compute(std::uint32_t num_nodes, const EdgeList& edges) const = 0;

    /// Coordinates (num_nodes x 3) of `graph`.
    [[nodiscard]] Eigen::MatrixXd compute(const gsp::BaseGraph& graph) const;

    /// The requested dimension: 0 = automatic (default), 2 or 3.
    [[nodiscard]] int dim() const { return dim_; }

    /// The dimension that compute() uses: 2 or 3 (automatic = 3).
    [[nodiscard]] int effectiveDim() const { return dim_ == 0 ? 3 : dim_; }

protected:
    Layout() = default;
    Layout(const Layout&) = default;
    Layout& operator=(const Layout&) = default;

    int dim_ = 0;
};

/// Adds setDim() to a layout, returning the layout itself so the setters chain.
template <class Derived>
class Dimensional : public Layout {
public:
    /// 2 = flat layout (z = 0), 3 = 3D layout, 0 (default) = automatic.
    Derived& setDim(int dim) {
        if (dim != 0 && dim != 2 && dim != 3) throw std::invalid_argument("layout setDim: dim must be 0 (automatic), 2 or 3");
        dim_ = dim;
        return static_cast<Derived&>(*this);
    }
};

/// Fruchterman-Reingold: every pair of nodes repels with the force k^2 / d, every edge attracts with w * d^2 / k.
/// The nodes move in the direction of their net force by at most the "temperature", which falls linearly to zero
/// over the iterations.  The repulsion uses a Barnes-Hut tree (see setTheta).  Cost: O(iterations * (n log n + edges))
/// time, O(n + edges) memory.
class GSP_API Spring final : public Dimensional<Spring> {
public:
    /// Seed of the random start positions (default 0).
    Spring& setSeed(std::uint64_t seed);
    /// Number of iterations (default 50); 0 returns the start positions, scaled.
    Spring& setIterations(int iterations);
    /// Optimal distance between nodes.  0 (default) = automatic: 1 / sqrt(n), or, with fixed nodes, the size of the
    /// start positions divided by sqrt(n).
    Spring& setK(double k);
    /// The result is centred on the origin and scaled so that its largest coordinate is `scale` (default 1).  Not
    /// applied when there are fixed nodes.
    Spring& setScale(double scale);
    /// Stops early when the mean movement of a node in an iteration falls below this (default 1e-4).
    Spring& setThreshold(double threshold);
    /// Start positions, num_nodes rows and at least `effectiveDim()` columns.  Default: uniform random in [0, 1)^dim.
    Spring& setInitial(const Eigen::MatrixXd& positions);
    /// Nodes that do not move.  Needs setInitial().
    Spring& setFixed(std::vector<std::uint32_t> nodes);

    /// Barnes-Hut opening angle (default 1.2): a group of nodes repels as one when size / distance < theta.
    /// Larger is faster and coarser; 0 = exact repulsion, O(n^2) per iteration.
    Spring& setTheta(double theta);

    using Layout::compute;
    [[nodiscard]] Eigen::MatrixXd compute(std::uint32_t num_nodes, const EdgeList& edges) const override;

    [[nodiscard]] double theta() const { return theta_; }
    [[nodiscard]] std::uint64_t seed() const { return seed_; }
    [[nodiscard]] int iterations() const { return iterations_; }
    [[nodiscard]] double k() const { return k_; }
    [[nodiscard]] double scale() const { return scale_; }
    [[nodiscard]] double threshold() const { return threshold_; }

private:
    std::uint64_t seed_ = 0;
    int iterations_ = 50;
    double k_ = 0.0;
    double scale_ = 1.0;
    double threshold_ = 1e-4;
    double theta_ = 1.2;
    Eigen::MatrixXd initial_;
    std::vector<std::uint32_t> fixed_;
};

/// The nodes on the circle of radius `radius` (default 1), node i at the angle 2 pi i / n.  In 3D: on the sphere, in
/// index order along a Fibonacci spiral from pole to pole.  Ignores the edges.
class GSP_API Circular final : public Dimensional<Circular> {
public:
    Circular& setRadius(double radius);

    using Layout::compute;
    [[nodiscard]] Eigen::MatrixXd compute(std::uint32_t num_nodes, const EdgeList& edges) const override;

    [[nodiscard]] double radius() const { return radius_; }

private:
    double radius_ = 1.0;
};

/// Uniform random positions in [0, 1)^dim.  Ignores the edges.
class GSP_API Random final : public Dimensional<Random> {
public:
    Random& setSeed(std::uint64_t seed);

    using Layout::compute;
    [[nodiscard]] Eigen::MatrixXd compute(std::uint32_t num_nodes, const EdgeList& edges) const override;

    [[nodiscard]] std::uint64_t seed() const { return seed_; }

private:
    std::uint64_t seed_ = 0;
};


/// Stress majorization (Gansner, Koren and North, "Graph drawing by stress majorization"): it minimises
///     sum over pairs i < j of  (|x_i - x_j| - d_ij)^2 / d_ij^2,
/// where d_ij is the number of edges on the shortest path from i to j (edge weights are ignored).  Nodes of
/// different components are put at the distance (longest path + 1).  The start is a short Spring layout; every
/// iteration moves each node in turn to the weighted mean of the positions that its distances ask for.
/// Needs a distance matrix: 4 n^2 bytes.
class GSP_API Stress final : public Dimensional<Stress> {
public:
    /// Seed of the start (default 0).
    Stress& setSeed(std::uint64_t seed);
    /// Maximum number of iterations (default 200).
    Stress& setIterations(int iterations);
    /// Stops when an iteration lowers the stress by less than this fraction of it (default 1e-4).
    Stress& setTolerance(double tolerance);
    /// The result is centred on the origin and scaled so that its largest coordinate is `scale` (default 1).
    Stress& setScale(double scale);
    /// Start positions, num_nodes rows and at least `effectiveDim()` columns.  Default: a Spring layout.
    Stress& setInitial(const Eigen::MatrixXd& positions);

    using Layout::compute;
    [[nodiscard]] Eigen::MatrixXd compute(std::uint32_t num_nodes, const EdgeList& edges) const override;

    [[nodiscard]] std::uint64_t seed() const { return seed_; }
    [[nodiscard]] int iterations() const { return iterations_; }
    [[nodiscard]] double tolerance() const { return tolerance_; }
    [[nodiscard]] double scale() const { return scale_; }

private:
    std::uint64_t seed_ = 0;
    int iterations_ = 200;
    double tolerance_ = 1e-4;
    double scale_ = 1.0;
    Eigen::MatrixXd initial_;
};

/// Sparse stress model (Ortmann, Klammler and Brandes, 2016): the approximation of Stress for big graphs.  A node
/// keeps one term per neighbour and one per pivot, instead of one per other node; a pivot stands for the nodes of
/// its region, so its term weighs more.  The pivots are spread over the graph (max-min), and the start is PivotMDS
/// (Brandes and Pich, 2007) on the distances to them.  Edge weights are ignored.  Memory: O(k n + edges).
class GSP_API SparseStress final : public Dimensional<SparseStress> {
public:
    /// Seed of the first pivot and of the small jitter of the start (default 0).
    SparseStress& setSeed(std::uint64_t seed);
    /// Number of pivots k (default 100; 0 = default).  More is closer to Stress and costs more; clamped to n.
    SparseStress& setPivots(int pivots);
    /// Maximum number of iterations (default 200).
    SparseStress& setIterations(int iterations);
    /// Stops when the mean movement of a node in an iteration is below 10 times this, in edge lengths (default 1e-4).
    SparseStress& setTolerance(double tolerance);
    /// The result is centred on the origin and scaled so that its largest coordinate is `scale` (default 1).
    SparseStress& setScale(double scale);

    using Layout::compute;
    [[nodiscard]] Eigen::MatrixXd compute(std::uint32_t num_nodes, const EdgeList& edges) const override;

    [[nodiscard]] std::uint64_t seed() const { return seed_; }
    [[nodiscard]] int pivots() const { return pivots_; }
    [[nodiscard]] int iterations() const { return iterations_; }
    [[nodiscard]] double tolerance() const { return tolerance_; }
    [[nodiscard]] double scale() const { return scale_; }

private:
    std::uint64_t seed_ = 0;
    int pivots_ = 100;
    int iterations_ = 200;
    double tolerance_ = 1e-4;
    double scale_ = 1.0;
};

/// ForceAtlas2 (Jacomy, Venturini, Heymann and Bastian, 2014), the layout of Gephi.  Nodes repel with the
/// force kr (deg_i + 1)(deg_j + 1) / d, edges attract with w^delta d (or w^delta log(1 + d) with LinLog) and gravity
/// pulls every node to the origin; the step size adapts to how much the nodes swing.  Hubs repel strongly, so the
/// periphery of a scale-free graph does not collapse onto them.  The repulsion uses a Barnes-Hut quadtree (octree in 3D).
class GSP_API ForceAtlas2 final : public Dimensional<ForceAtlas2> {
public:
    /// Seed of the random start positions (default 0).
    ForceAtlas2& setSeed(std::uint64_t seed);
    /// Number of iterations (default 200).
    ForceAtlas2& setIterations(int iterations);
    /// kr, the strength of the repulsion (default 2): larger spreads the layout out.
    ForceAtlas2& setScalingRatio(double scaling_ratio);
    /// Strength of the gravity towards the origin (default 1); 0 switches it off.
    ForceAtlas2& setGravity(double gravity);
    /// true: gravity grows with the distance to the origin, which keeps separate components together (default false).
    ForceAtlas2& setStrongGravity(bool strong);
    /// true: attraction log(1 + d) instead of d, which separates the clusters (default false).
    ForceAtlas2& setLinLog(bool lin_log);
    /// delta, the exponent of the edge weights in the attraction (default 1; 0 ignores the weights).
    ForceAtlas2& setEdgeWeightInfluence(double delta);
    /// Barnes-Hut opening angle (default 1.2): a group of nodes counts as one when size / distance < theta.  0 = exact
    /// repulsion, O(n^2) per iteration.
    ForceAtlas2& setTheta(double theta);
    /// The result is centred on the origin and scaled so that its largest coordinate is `scale` (default 1).
    ForceAtlas2& setScale(double scale);

    using Layout::compute;
    [[nodiscard]] Eigen::MatrixXd compute(std::uint32_t num_nodes, const EdgeList& edges) const override;

    [[nodiscard]] std::uint64_t seed() const { return seed_; }
    [[nodiscard]] int iterations() const { return iterations_; }
    [[nodiscard]] double scalingRatio() const { return scaling_ratio_; }
    [[nodiscard]] double gravity() const { return gravity_; }
    [[nodiscard]] bool strongGravity() const { return strong_gravity_; }
    [[nodiscard]] bool linLog() const { return lin_log_; }
    [[nodiscard]] double edgeWeightInfluence() const { return edge_weight_influence_; }
    [[nodiscard]] double theta() const { return theta_; }
    [[nodiscard]] double scale() const { return scale_; }

private:
    std::uint64_t seed_ = 0;
    int iterations_ = 200;
    double scaling_ratio_ = 2.0;
    double gravity_ = 1.0;
    bool strong_gravity_ = false;
    bool lin_log_ = false;
    double edge_weight_influence_ = 1.0;
    double theta_ = 1.2;
    double scale_ = 1.0;
};

/// Radial layout: a breadth-first search from the root gives every node its distance in edges; the nodes at
/// distance k lie on the k-th ring, and every subtree of the search tree gets a wedge of the circle as wide as its
/// number of nodes.  Nodes that the root cannot reach lie on one more ring, in index order.  Edge weights are ignored.
/// In 3D the rings are spheres, and the nodes of a sphere follow the preorder of the search tree along a Fibonacci
/// spiral, so a subtree stays together.
class GSP_API Radial final : public Dimensional<Radial> {
public:
    /// The root, placed at the origin.  Default: the node with the most neighbours (the lowest index among equals).
    Radial& setRoot(std::uint32_t root);
    /// Radius of the outermost ring (default 1); the rings are equally spaced.
    Radial& setRadius(double radius);

    using Layout::compute;
    [[nodiscard]] Eigen::MatrixXd compute(std::uint32_t num_nodes, const EdgeList& edges) const override;

    [[nodiscard]] double radius() const { return radius_; }
    [[nodiscard]] bool hasRoot() const { return has_root_; }
    [[nodiscard]] std::uint32_t root() const { return root_; }

private:
    bool has_root_ = false;
    std::uint32_t root_ = 0;
    double radius_ = 1.0;
};

/// Concentric rings by degree (the number of neighbours): the nodes with the most neighbours lie on the innermost
/// ring.  By default the rings are the powers of two of the degree: 1, 2-3, 4-7, 8-15, ...  (nodes without
/// neighbours on the outermost one), which shows the hubs of a scale-free graph.  With setShells(k) the nodes, sorted
/// by degree, are cut into k rings of equal node density.  Inside a ring the nodes follow in order of decreasing
/// degree, then of index.  In 3D the rings are concentric spheres.
class GSP_API Shell final : public Dimensional<Shell> {
public:
    /// Number of rings; 0 (default) = one ring per power of two of the degree.
    Shell& setShells(int shells);
    /// Radius of the outermost ring (default 1).
    Shell& setRadius(double radius);

    using Layout::compute;
    [[nodiscard]] Eigen::MatrixXd compute(std::uint32_t num_nodes, const EdgeList& edges) const override;

    [[nodiscard]] int shells() const { return shells_; }
    [[nodiscard]] double radius() const { return radius_; }

private:
    int shells_ = 0;
    double radius_ = 1.0;
};

/// Chooses the layout for you.  It only holds the settings that every layout has (setDim, setSeed); what it computes
/// depends on where it is used:
///   - given to a generator (gsp::graphs::...::setLayout(Auto())), or left to the generator, which behaves as
///     Auto() when setLayout() and clearLayout() are not called: the generator picks the layout that suits its family.
///     Families that have a natural layout (Complete, Grid2d, Torus, WattsStrogatz, Sensor, ...) keep it -- Auto does
///     not change their dimension.  The others get Spring (ErdosRenyi, RandomRegular, StochasticBlockModel),
///     ForceAtlas2 (BarabasiAlbert) or Radial (RandomTree).
///   - given to compute(): a guess from the shape of the graph -- Radial for a tree; SparseStress above
///     maxSpringNodes() nodes (it ignores the edge weights); when a few hubs have far more neighbours than average,
///     ForceAtlas2 (SparseStress above maxForceAtlasNodes()); Spring for the rest.
/// A generator follows the same size limits.  GraphPlot uses this for a graph without coordinates.
/// The seed is the one of setSeed(); when it is not set, a generator uses its own seed, so that the graph and its
/// layout are reproducible together, and compute() uses 0.
class GSP_API Auto final : public Dimensional<Auto> {
public:
    /// Seed of the layout that is chosen (see above).
    Auto& setSeed(std::uint64_t seed) {
        seed_ = seed;
        has_seed_ = true;
        return *this;
    }

    using Layout::compute;
    [[nodiscard]] Eigen::MatrixXd compute(std::uint32_t num_nodes, const EdgeList& edges) const override;

    [[nodiscard]] bool hasSeed() const { return has_seed_; }
    [[nodiscard]] std::uint64_t seed() const { return seed_; }
    /// The seed of setSeed() if there is one, `fallback` otherwise.
    [[nodiscard]] std::uint64_t seedOr(std::uint64_t fallback) const { return has_seed_ ? seed_ : fallback; }

    /// Largest graph for which the choice of compute() is Spring, and up to which a generator that was not given
    /// setLayout() lays its graph out.
    [[nodiscard]] static constexpr std::uint32_t maxSpringNodes() { return 10000; }
    /// The same for ForceAtlas2, which costs several times more per node: above it, graphs with hubs get SparseStress.
    [[nodiscard]] static constexpr std::uint32_t maxForceAtlasNodes() { return 3000; }

private:
    std::uint64_t seed_ = 0;
    bool has_seed_ = false;
};

}  // namespace gsp::layout

#endif  // LIBGSP_LAYOUT_LAYOUT_H
