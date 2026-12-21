//
// Created by Mohammad on 8/17/2025.
//

#ifndef LIBGSP_BASEGRAPH_H
#define LIBGSP_BASEGRAPH_H
#pragma once


#include <optional>
#include <memory>

#include "VertexGraph.h"

#define GSP_IS_DIRECTED_DEFAULT true



namespace gsp {
    class EdgeGenerator;
    class ConstEdgeGenerator;
    class Edge;
    class BaseGraph;
    class EdgeRef;
}

// An edge as a plain value: source, target and weight. It does not touch any graph.
//
// Edge is also the base class of EdgeRef, the edge handed out by a graph's EdgeGenerator, whose
// writes go through to the graph. The only virtual write point is setWeight(), so every way of
// writing (operator=(double), +=, ...) works through an `Edge&` that really is an EdgeRef.
// Copying an EdgeRef into an Edge slices it on purpose: the copy is a detached snapshot.
// Edge is not assignable: assigning an Edge through a reference to an EdgeRef would replace only
// the base subobject and silently skip the write-through (C++ Core Guidelines C.67).
class gsp::Edge {
public:
    Edge(uint32_t source, uint32_t target, double weight = 1.0);
    Edge(const gsp::Edge& other) = default;
    Edge& operator=(const gsp::Edge& other) = delete;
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
    const uint32_t source_, target_;
    double weight_;
};

// An edge of a graph: like Edge, but setWeight() also writes the new weight into the graph, through
// BaseGraph::setEdgeWeight, so the graph keeps its own invariants (symmetry, cached matrices).
// The handle points at its graph: it must not outlive it.
class gsp::EdgeRef final : public gsp::Edge {
public:
    EdgeRef(uint32_t source, uint32_t target, double weight, gsp::BaseGraph* graph);
    using gsp::Edge::operator=;

    void setWeight(double weight) override;
    bool isDetached() const override;

private:
    gsp::BaseGraph* graph_;
};


class gsp::BaseGraph : public gsp::VertexGraph {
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

    virtual gsp::ConstEdgeGenerator iterEdges(double thresh = 0.0) const = 0;
    virtual gsp::EdgeGenerator iterEdges(double thresh = 0.0) = 0;

    virtual std::vector<gsp::Edge> edges(double thresh = 0.0) const;

    bool isDirected() const;
    void setIsDirectedUnsafe(bool);

protected:
    bool is_directed_ = GSP_IS_DIRECTED_DEFAULT;
};

#include "libgsp/iterators/EdgeGenerator.h"


#endif  // LIBGSP_BASEGRAPH_H
