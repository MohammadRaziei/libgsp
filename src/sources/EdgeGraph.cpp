#include "libgsp/EdgeGraph.h"

#include <cmath>
#include <memory>
#include <stdexcept>


namespace {

// The edges of an EdgeGraph in storage order, skipping those with |weight| <= thresh. Read only: writing an
// edge is EdgeGraph::setEdgeWeight, reached through the EdgeRef that EdgeGenerator wraps around each edge.
class EdgeGraphCursor final : public gsp::BaseStateEdgeGenerator {
public:
    EdgeGraphCursor(const gsp::EdgeGraph* graph, double thresh) : graph_(graph), thresh_(thresh) {}

    void reset() override { next_ = 0; }

    std::optional<gsp::Edge> nextValue() override {
        const auto& topology = graph_->topology();
        const auto& weights = graph_->edgeWeights();
        while (next_ < weights.size()) {
            const std::size_t e = next_++;
            if (std::abs(weights[e]) <= thresh_) continue;
            const auto index = static_cast<Eigen::Index>(e);
            return gsp::Edge(static_cast<uint32_t>(topology.row(index)), static_cast<uint32_t>(topology.col(index)), weights[e]);
        }
        return std::nullopt;
    }

private:
    const gsp::EdgeGraph* graph_;
    double thresh_;
    std::size_t next_ = 0;
};

} // namespace

gsp::EdgeGraph::EdgeGraph(uint32_t num_nodes) : gsp::BaseGraph(num_nodes), topology_(num_nodes, {}, {}) {
    is_directed_ = false;
}

gsp::EdgeGraph::EdgeGraph(gsp::EdgeTopology topology, std::vector<double> weights)
    : gsp::BaseGraph(static_cast<uint32_t>(topology.nodes())), topology_(std::move(topology)), weights_(std::move(weights)) {
    if (static_cast<Eigen::Index>(weights_.size()) != topology_.size()) {
        throw std::invalid_argument("EdgeGraph: there must be one weight per edge");
    }
    is_directed_ = false;
}

gsp::EdgeGraph::EdgeGraph(const gsp::VertexGraph* vertices)
    : gsp::BaseGraph(vertices), topology_(static_cast<Eigen::Index>(vertices->numNodes()), {}, {}) {
    is_directed_ = false;
}

gsp::EdgeGraph gsp::EdgeGraph::clone() const {
    gsp::EdgeGraph copy(dynamic_cast<const gsp::VertexGraph*>(this));
    copy.topology_ = topology_;
    copy.weights_ = weights_;
    return copy;
}

void gsp::EdgeGraph::setEdges(const std::vector<gsp::Edge>& edges, bool is_directed) {
    if (is_directed) throw std::invalid_argument("EdgeGraph is undirected: setEdges(edges, true) is not supported.");

    const std::uint64_t n = numNodes();
    std::vector<Eigen::Triplet<double>> triplets;
    triplets.reserve(edges.size());
    for (const auto& e : edges) {
        if (e.source() >= n || e.target() >= n) throw std::invalid_argument("Edge endpoint is out of range.");
        if (e.source() == e.target()) throw std::invalid_argument("EdgeGraph has no self-loops.");
        triplets.emplace_back(static_cast<int>(std::min(e.source(), e.target())), static_cast<int>(std::max(e.source(), e.target())), e.weight());
    }

    // The upper triangle in row-major order is the edge list: sorted by (i, j), duplicates merged.
    Eigen::SparseMatrix<double, Eigen::RowMajor> sorted(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n));
    sorted.setFromTriplets(triplets.begin(), triplets.end(), [](double previous, double next) {
        if (previous != next) throw std::invalid_argument("Weights for undirected edges must be equal.");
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

    topology_ = gsp::EdgeTopology(static_cast<Eigen::Index>(n), std::move(rows), std::move(cols));
    weights_ = std::move(weights);
}

void gsp::EdgeGraph::setEdges(gsp::ConstEdgeGenerator& generator, bool is_directed) {
    std::vector<gsp::Edge> edges;
    while (auto e = generator.next()) edges.push_back(*e);
    setEdges(edges, is_directed);
}

void gsp::EdgeGraph::setEdgeWeight(uint32_t source, uint32_t target, double weight) {
    const auto e = topology_.find(static_cast<int>(source), static_cast<int>(target));
    if (source == target || !e) throw std::invalid_argument("EdgeGraph::setEdgeWeight: the pair is not an edge of the graph.");
    weights_[static_cast<std::size_t>(*e)] = weight;
}

gsp::ConstEdgeGenerator gsp::EdgeGraph::iterEdges(double thresh) const {
    return gsp::ConstEdgeGenerator(std::make_shared<EdgeGraphCursor>(this, thresh));
}

gsp::EdgeGenerator gsp::EdgeGraph::iterEdges(double thresh) {
    return gsp::EdgeGenerator(std::make_shared<EdgeGraphCursor>(this, thresh), this);
}

gsp::DenseGraph gsp::EdgeGraph::toDense(double thresh) const {
    const auto n = static_cast<Eigen::Index>(numNodes());
    gsp::densematrix weights = gsp::densematrix::Zero(n, n);
    for (Eigen::Index e = 0; e < topology_.size(); ++e) {
        const double w = weights_[static_cast<std::size_t>(e)];
        if (std::abs(w) <= thresh) continue;
        weights(topology_.row(e), topology_.col(e)) = weights(topology_.col(e), topology_.row(e)) = static_cast<gsp::densematrix::Scalar>(w);
    }
    gsp::DenseGraph graph(static_cast<const gsp::VertexGraph*>(this));
    graph.setWeights(weights, false);
    return graph;
}

Eigen::VectorXd gsp::EdgeGraph::degrees() const {
    Eigen::VectorXd out;
    topology_.degrees(Eigen::Map<const Eigen::VectorXd>(weights_.data(), static_cast<Eigen::Index>(weights_.size())), out);
    return out;
}
