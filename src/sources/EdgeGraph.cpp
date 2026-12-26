#include "libgsp/EdgeGraph.h"

#include <cmath>
#include <memory>
#include <stdexcept>


namespace {

// The edges of an EdgeGraph in storage order, skipping those with |weight| <= thresh. Read only: writing an
// edge is EdgeGraph::setEdgeWeight, reached through the EdgeRef that EdgeGenerator wraps around each edge.
class EdgeGraphCursor {
public:
    EdgeGraphCursor(const gsp::EdgeGraph* graph, double thresh) : graph_(graph), thresh_(thresh) {}

    void reset() { next_ = 0; }

    std::optional<gsp::Edge> next() {
        const auto& edge_set = graph_->edgeSet();
        const auto& weights = graph_->edgeWeights();
        while (next_ < weights.size()) {
            const std::size_t e = next_++;
            if (std::abs(weights[e]) <= thresh_) continue;
            const auto index = static_cast<Eigen::Index>(e);
            return gsp::Edge(static_cast<uint32_t>(edge_set.row(index)), static_cast<uint32_t>(edge_set.col(index)), weights[e]);
        }
        return std::nullopt;
    }

private:
    const gsp::EdgeGraph* graph_;
    double thresh_;
    std::size_t next_ = 0;
};

} // namespace

gsp::EdgeGraph::EdgeGraph(uint32_t num_nodes) : gsp::BaseGraph(num_nodes), edge_set_(num_nodes, {}, {}) {
    is_directed_ = false;
}

gsp::EdgeGraph::EdgeGraph(gsp::EdgeSet edge_set, std::vector<double> weights)
    : gsp::BaseGraph(static_cast<uint32_t>(edge_set.nodes())), edge_set_(std::move(edge_set)), weights_(std::move(weights)) {
    is_directed_ = edge_set_.isDirected();
    if (static_cast<Eigen::Index>(weights_.size()) != edge_set_.size()) {
        throw std::invalid_argument("EdgeGraph: there must be one weight per edge");
    }
}

gsp::EdgeGraph::EdgeGraph(const gsp::VertexGraph* vertices)
    : gsp::BaseGraph(vertices), edge_set_(static_cast<Eigen::Index>(vertices->numNodes()), {}, {}) {
    is_directed_ = false;
}

gsp::EdgeGraph gsp::EdgeGraph::clone() const {
    gsp::EdgeGraph copy(dynamic_cast<const gsp::VertexGraph*>(this));
    copy.edge_set_ = edge_set_;
    copy.weights_ = weights_;
    copy.is_directed_ = is_directed_;
    return copy;
}

void gsp::EdgeGraph::setEdges(const std::vector<gsp::Edge>& edges, bool is_directed) {
    const std::uint64_t n = numNodes();
    std::vector<Eigen::Triplet<double>> triplets;
    triplets.reserve(edges.size());
    for (const auto& e : edges) {
        if (e.source() >= n || e.target() >= n) throw std::invalid_argument("Edge endpoint is out of range.");
        const auto source = static_cast<int>(e.source()), target = static_cast<int>(e.target());
        if (is_directed) triplets.emplace_back(source, target, e.weight());
        else triplets.emplace_back(std::min(source, target), std::max(source, target), e.weight());
    }

    // Row-major order (the upper triangle if undirected) is the edge list: sorted by (i, j), duplicates merged.
    Eigen::SparseMatrix<double, Eigen::RowMajor> sorted(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n));
    sorted.setFromTriplets(triplets.begin(), triplets.end(), [](double previous, double next) {
        if (previous != next) throw std::invalid_argument("An edge listed twice must have the same weight.");
        return previous;
    });
    const auto m = static_cast<std::size_t>(sorted.nonZeros());
    std::vector<int> rows, cols;
    rows.reserve(m);
    cols.reserve(m);
    for (int i = 0; i < sorted.outerSize(); ++i) {
        for (int k = sorted.outerIndexPtr()[i]; k < sorted.outerIndexPtr()[i + 1]; ++k) {
            rows.push_back(i);
            cols.push_back(sorted.innerIndexPtr()[k]);
        }
    }
    std::vector<double> weights(sorted.valuePtr(), sorted.valuePtr() + m);

    edge_set_ = gsp::EdgeSet(static_cast<Eigen::Index>(n), std::move(rows), std::move(cols), is_directed);
    weights_ = std::move(weights);
    is_directed_ = is_directed;
}

void gsp::EdgeGraph::setEdges(gsp::ConstEdgeGenerator& generator, bool is_directed) {
    std::vector<gsp::Edge> edges;
    while (auto e = generator.next()) edges.push_back(*e);
    setEdges(edges, is_directed);
}

void gsp::EdgeGraph::setEdgeWeight(uint32_t source, uint32_t target, double weight) {
    const auto e = edge_set_.find(static_cast<int>(source), static_cast<int>(target));
    if (!e) throw std::invalid_argument("EdgeGraph::setEdgeWeight: the pair is not an edge of the graph.");
    weights_[static_cast<std::size_t>(*e)] = weight;
}

gsp::ConstEdgeGenerator gsp::EdgeGraph::iterEdges(double thresh) const {
    return gsp::ConstEdgeGenerator(gsp::detail::EdgeCursor(EdgeGraphCursor(this, thresh)));
}

gsp::EdgeGenerator gsp::EdgeGraph::iterEdges(double thresh) {
    return gsp::EdgeGenerator(gsp::detail::EdgeCursor(EdgeGraphCursor(this, thresh)), this);
}

gsp::DenseGraph gsp::EdgeGraph::toDense(double thresh) const {
    const auto n = static_cast<Eigen::Index>(numNodes());
    gsp::densematrix weights = gsp::densematrix::Zero(n, n);
    for (Eigen::Index e = 0; e < edge_set_.size(); ++e) {
        const double w = weights_[static_cast<std::size_t>(e)];
        if (std::abs(w) <= thresh) continue;
        weights(edge_set_.row(e), edge_set_.col(e)) = static_cast<gsp::densematrix::Scalar>(w);
        if (!is_directed_) weights(edge_set_.col(e), edge_set_.row(e)) = static_cast<gsp::densematrix::Scalar>(w);
    }
    gsp::DenseGraph graph(static_cast<const gsp::VertexGraph*>(this));
    graph.setWeights(weights, is_directed_);
    return graph;
}

Eigen::VectorXd gsp::EdgeGraph::degrees() const {
    Eigen::VectorXd out;
    edge_set_.degrees(Eigen::Map<const Eigen::VectorXd>(weights_.data(), static_cast<Eigen::Index>(weights_.size())), out);
    return out;
}

// ---- algebra ----

void gsp::EdgeGraph::assignWeights(const gsp::sparsematrix& weights, bool is_directed) {
    std::vector<gsp::Edge> edges;
    for (Eigen::Index i = 0; i < weights.outerSize(); ++i) {
        for (gsp::sparsematrix::InnerIterator it(weights, i); it; ++it) {
            if (is_directed || it.col() >= it.row())
                edges.emplace_back(static_cast<uint32_t>(it.row()), static_cast<uint32_t>(it.col()), it.value());
        }
    }
    setEdges(edges, is_directed);
}
