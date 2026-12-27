//
// Created by Mohammad on 8/17/2025.
//

#ifndef LIBGSP_BASEGRAPH_H
#define LIBGSP_BASEGRAPH_H
#pragma once


#include "libgsp/utils/Export.h"
#include <optional>
#include <memory>
#include <type_traits>

#include "VertexGraph.h"
#include "libgsp/utils/Types.h"
#include "libgsp/EdgeSet.h"

#define GSP_IS_DIRECTED_DEFAULT true



namespace gsp::detail {

/// Where a graph keeps its edges, so that BaseGraph::forEachEdge can loop over them directly. All null: unknown.
struct EdgeStorage {
    const gsp::sparsematrix* sparse = nullptr;
    const gsp::densematrix* dense = nullptr;
    const gsp::EdgeSet* list = nullptr;
    const std::vector<double>* list_weights = nullptr;
};

}  // namespace gsp::detail

namespace gsp {
    class EdgeGenerator;
    class ConstEdgeGenerator;
    class Edge;
    class BaseGraph;
    class EdgeRef;
    template <class Matrix> class Graph;
}

// An edge as a plain value: source, target and weight. It does not touch any graph.
//
// Edge is also the base class of EdgeRef, the edge handed out by a graph's EdgeGenerator, whose
// writes go through to the graph. The only virtual write point is setWeight(), so every way of
// writing (operator=(double), +=, ...) works through an `Edge&` that really is an EdgeRef.
// Copying an EdgeRef into an Edge slices it on purpose: the copy is a detached snapshot.
// Edge is not assignable: assigning an Edge through a reference to an EdgeRef would replace only
// the base subobject and silently skip the write-through (C++ Core Guidelines C.67).
class GSP_API gsp::Edge {
public:
    // inline: every traversal makes one Edge per edge
    Edge(uint32_t source, uint32_t target, double weight = 1.0) : source_(source), target_(target), weight_(weight) {}
    Edge(const gsp::Edge& other) = default;
    // assignable, so that a std::vector<Edge> can be sorted; assigning data never writes into a graph
    virtual Edge& operator=(const gsp::Edge& other) = default;
    virtual ~Edge() = default;

    Edge& operator=(double weight);
    Edge& operator+=(double weight);
    Edge& operator-=(double weight);
    Edge& operator*=(double weight);
    Edge& operator/=(double weight);

    // The weight is cached: it is the weight when the edge was produced (or last set).
    [[nodiscard]] double weight() const { return weight_; }
    [[nodiscard]] uint32_t source() const { return source_; }
    [[nodiscard]] uint32_t target() const { return target_; }

    virtual void setWeight(double weight);
    virtual bool isDetached() const;

    // A plain Edge with the same source, target and weight, unrelated to any graph.
    gsp::Edge detach() const;

protected:
    uint32_t source_, target_;
    double weight_;
};

// An edge of a graph: like Edge, but setWeight() also writes the new weight into the graph, through
// BaseGraph::setEdgeWeight, so the graph keeps its own invariants (symmetry, cached matrices).
// The handle points at its graph: it must not outlive it.
class GSP_API gsp::EdgeRef final : public gsp::Edge {
public:
    EdgeRef(uint32_t source, uint32_t target, double weight, gsp::BaseGraph* graph)
        : gsp::Edge(source, target, weight), graph_(graph) {}
    using gsp::Edge::operator=;
    // a handle is not reassigned: `ref = 2.0` writes a weight, and `ref = edge` does not compile
    EdgeRef(const EdgeRef&) = default;
    EdgeRef& operator=(const EdgeRef&) = delete;

    void setWeight(double weight) override;
    bool isDetached() const override;

private:
    // reached only through an Edge&: take the data and let go of the graph, so that a later write cannot
    // land on an edge this handle was not made for
    gsp::Edge& operator=(const gsp::Edge& other) noexcept override {
        gsp::Edge::operator=(other);
        graph_ = nullptr;
        return *this;
    }

    gsp::BaseGraph* graph_;
};


class GSP_API gsp::BaseGraph : public gsp::VertexGraph {
   public:
    BaseGraph(uint32_t num_nodes);
    BaseGraph(const gsp::BaseGraph& other) = delete;
    BaseGraph(gsp::BaseGraph&& other) noexcept;
    explicit BaseGraph(const gsp::BaseGraph* other) noexcept;
    explicit BaseGraph(const gsp::VertexGraph* other) noexcept;
    explicit BaseGraph(gsp::VertexGraph&& other) noexcept;
    virtual ~BaseGraph();
    void operator=(const gsp::BaseGraph& other) = delete;
    BaseGraph& operator=(gsp::BaseGraph&& other) noexcept;

    virtual void setEdges(const std::vector<gsp::Edge>& edges, bool is_directed = GSP_IS_DIRECTED_DEFAULT) = 0;

    // Sets the weight of the edge source -> target, which must already be part of the graph. This is the one
    // way an EdgeRef writes: the graph keeps its invariants (an undirected edge is written in both directions,
    // derived matrices are recomputed on next use).
    virtual void setEdgeWeight(uint32_t source, uint32_t target, double weight) = 0;

    // The weight matrix in sparse form, without a copy when the graph already holds one; otherwise it is built
    // into `storage`, which has to outlive the returned reference.
    virtual const gsp::sparsematrix& sparseWeights(gsp::sparsematrix& storage) const;

    virtual gsp::ConstEdgeGenerator iterEdges(double thresh = 0.0) const = 0;
    virtual gsp::EdgeGenerator iterEdges(double thresh = 0.0) = 0;

    /// Calls f(source, target, weight) for every edge that iterEdges(thresh) gives, in the same order. The fastest
    /// way over the edges: the loop over the storage is inlined with f. Do not change the structure of the graph from f.
    template <class F>
    void forEachEdge(F&& f, double thresh = 0.0) const;  // defined in iterators/EdgeGenerator.h

    /// What forEachEdge reads; a new kind of graph may leave it empty and is then walked with iterEdges().
    virtual gsp::detail::EdgeStorage edgeStorage() const { return {}; }

    virtual std::vector<gsp::Edge> edges(double thresh = 0.0) const;


    // The same graph as a graph of another type, whatever the type of this one: Target is the graph type
    // (to<gsp::DenseGraph>(), to<gsp::EdgeGraph>()) or the matrix type of a Graph<Matrix>. The vertex data is
    // copied and the edges with |weight| <= thresh are left out, so by default those of weight 0. The result is
    // directed as this graph is.
    // The header of the target type (Graph.h, EdgeGraph.h) has to be included where this is called.
    template <class Target>
    auto to(double thresh = 0.0) const {
        using Result = std::conditional_t<std::is_base_of_v<gsp::BaseGraph, Target>, Target, gsp::Graph<Target>>;
        Result graph(static_cast<const gsp::VertexGraph*>(this));
        // edges(), not iterEdges(): the generator type is still incomplete here, which Clang rejects
        graph.setEdges(this->edges(thresh), this->isDirected());
        return graph;
    }

    bool isDirected() const;
    void setIsDirectedUnsafe(bool);

    // nodes x edges, B(i, e) = -sqrt(w) and B(j, e) = +sqrt(w) for the edge e = (i < j), so that L = B B^T.
    // Edges are ordered by (i, j); self-loops are skipped.  Needs an undirected graph with non-negative weights.
    // n = number of nodes, E = number of edges: the result takes O(n + E) memory.
    gsp::sparsematrix incidence() const;

    // ---- algebra on the weight matrix, in place ----
    // The other graph may be of another type; it needs the same number of nodes, in the same order.  An absent edge
    // is a weight of 0, and weights that become 0 are removed.  The binary operations give a directed graph if one
    // of the two is directed, and take the names and coordinates this graph does not have from the other.
    // Negative weights are allowed here, but not by incidence(), TotalVariation, Reconstructor or KronReduction.
    using gsp::VertexGraph::iadd;
    BaseGraph& iadd(const gsp::BaseGraph& other);      // W1 + W2
    BaseGraph& isub(const gsp::BaseGraph& other);      // W1 - W2
    BaseGraph& imaximum(const gsp::BaseGraph& other);  // union:        max(W1, W2), so max(-1, absent) = 0
    BaseGraph& iminimum(const gsp::BaseGraph& other);  // intersection: min(W1, W2), so min(-1, absent) = -1
    BaseGraph& iscale(double factor);
    BaseGraph& idivide(double divisor);
    BaseGraph& ineg();
    BaseGraph& iabs();

protected:
    // The one write the algebra needs (Graph<Matrix> and EdgeGraph override it).
    virtual void assignWeights(const gsp::sparsematrix& weights, bool is_directed);

    bool is_directed_ = GSP_IS_DIRECTED_DEFAULT;

private:
    gsp::sparsematrix squareWeights() const;
    void replaceWeights(gsp::sparsematrix weights, bool is_directed);
    template <class Op>
    BaseGraph& combine(const gsp::BaseGraph& other, const Op& op);
};

#include "libgsp/iterators/EdgeGenerator.h"


#endif  // LIBGSP_BASEGRAPH_H
