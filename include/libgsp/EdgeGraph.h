//
// gsp::EdgeGraph: an undirected graph stored as its list of edges (EdgeSet) and one weight per edge.
//
// Next to Graph<Matrix> it is the third way to hold a graph, for graphs that are an edge list by nature
// (the result of graph learning, kNN graphs): memory is E weights and 2E indices, with no n x n matrix and
// no mirrored copy of each edge. Everything that only needs the edges works on a BaseGraph and so on this
// class too (iterEdges, edges, plotting); anything that needs a matrix (Laplacian, spectra) asks
// for to<Matrix>().
//
//   * undirected only: setEdges(edges, true) throws;
//   * no self-loops; an edge is stored once, whichever order its ends are given in;
//   * the set of edges is fixed by setEdges (or the constructor); an EdgeRef changes a weight, and
//     setEdgeWeight on a pair that is not an edge throws std::invalid_argument;
//   * an edge of weight 0 is stored but, as in Graph<Matrix>, not visited by iterEdges unless
//     thresh < 0.
//

#ifndef LIBGSP_EDGEGRAPH_H
#define LIBGSP_EDGEGRAPH_H
#pragma once

#include "libgsp/utils/Export.h"
#include <cstddef>
#include <vector>

#include <Eigen/Core>

#include "libgsp/BaseGraph.h"
#include "libgsp/EdgeSet.h"
#include "libgsp/Graph.h"

namespace gsp {

class GSP_API EdgeGraph : public gsp::BaseGraph {
public:
    // A graph without edges.
    explicit EdgeGraph(uint32_t num_nodes);
    // The edges of `edge_set` with weights[e] on edge e (std::invalid_argument if the sizes differ).
    EdgeGraph(gsp::EdgeSet edge_set, std::vector<double> weights);
    // No edges; the vertex data (coordinates, names) is copied.
    explicit EdgeGraph(const gsp::VertexGraph* vertices);

    EdgeGraph(const EdgeGraph&) = delete;
    EdgeGraph& operator=(const EdgeGraph&) = delete;
    EdgeGraph(EdgeGraph&&) noexcept = default;
    EdgeGraph& operator=(EdgeGraph&&) noexcept = default;
    ~EdgeGraph() override = default;

    gsp::EdgeGraph clone() const;

    // Replaces the edges. Edge ends are in range and distinct; an edge listed twice must have the same weight
    // (std::invalid_argument otherwise). If it throws, the graph is unchanged.
    void setEdges(const std::vector<gsp::Edge>& edges, bool is_directed = GSP_IS_DIRECTED_DEFAULT) override;
    // The same, from the edges of a generator (the edges of another graph).
    void setEdges(gsp::ConstEdgeGenerator& generator, bool is_directed = GSP_IS_DIRECTED_DEFAULT);
    void setEdgeWeight(uint32_t source, uint32_t target, double weight) override;

    gsp::ConstEdgeGenerator iterEdges(double thresh = 0.0) const override;
    gsp::EdgeGenerator iterEdges(double thresh = 0.0) override;

    const gsp::EdgeSet& edgeSet() const { return edge_set_; }
    const std::vector<double>& edgeWeights() const { return weights_; }
    std::size_t numEdges() const { return weights_.size(); }

    // The weighted degree of every node.
    Eigen::VectorXd degrees() const;

    // to<Target>() is BaseGraph::to: the graph as a Graph<Matrix> (to<gsp::DenseGraph>() or to<densematrix>()).
    gsp::SparseGraph toSparse(double thresh = 0.0) const { return to<gsp::SparseGraph>(thresh); }
    // The same as to<gsp::DenseGraph>(thresh), but filled straight into the one n x n matrix instead of going
    // through triplets: the way to get a dense graph out of a large one.
    gsp::DenseGraph toDense(double thresh = 0.0) const;

private:
    gsp::EdgeSet edge_set_;
    std::vector<double> weights_;
};

} // namespace gsp

#endif // LIBGSP_EDGEGRAPH_H
