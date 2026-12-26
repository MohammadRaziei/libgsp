//
// Created by Mohammad on 8/17/2025.
//

#include "libgsp/Graph.h"
#include "libgsp/BaseGraph.h"

#include <cmath>
#include <stdexcept>
#include <vector>


void gsp::Edge::setWeight(double weight) { weight_ = weight; }

gsp::Edge& gsp::Edge::operator=(double weight) { setWeight(weight); return *this; }
gsp::Edge& gsp::Edge::operator+=(double weight) { setWeight(weight_ + weight); return *this; }
gsp::Edge& gsp::Edge::operator-=(double weight) { setWeight(weight_ - weight); return *this; }
gsp::Edge& gsp::Edge::operator*=(double weight) { setWeight(weight_ * weight); return *this; }
gsp::Edge& gsp::Edge::operator/=(double weight) { setWeight(weight_ / weight); return *this; }

gsp::Edge gsp::Edge::detach() const {
    return gsp::Edge(source_, target_, weight_);
}

bool gsp::Edge::isDetached() const { return true; }

void gsp::EdgeRef::setWeight(double weight) {
    if (graph_) graph_->setEdgeWeight(source_, target_, weight);
    weight_ = weight;
}

bool gsp::EdgeRef::isDetached() const { return graph_ == nullptr; }

gsp::BaseGraph::BaseGraph(uint32_t num_nodes) : VertexGraph(num_nodes) {}
gsp::BaseGraph::~BaseGraph() {}
gsp::BaseGraph::BaseGraph(gsp::BaseGraph&& other) noexcept : VertexGraph(std::move(other)), is_directed_(other.is_directed_) {}
gsp::BaseGraph::BaseGraph(const gsp::BaseGraph *other) noexcept :
    gsp::VertexGraph(dynamic_cast<const gsp::VertexGraph*>(other)), is_directed_(other->is_directed_) {}
gsp::BaseGraph::BaseGraph(const gsp::VertexGraph *other) noexcept :
   gsp::VertexGraph(other) {}
gsp::BaseGraph::BaseGraph(gsp::VertexGraph &&other) noexcept :
        gsp::VertexGraph(std::move(other)) {}

gsp::BaseGraph& gsp::BaseGraph::operator=(gsp::BaseGraph&& other) noexcept {
    if (this != &other) {
        VertexGraph::operator=(std::move(other));
    }
    return *this;
}

std::vector<gsp::Edge> gsp::BaseGraph::edges(double thresh) const {
    // Create a temporary generator to get all edges
    auto gen = this->iterEdges(thresh);
    gen.reset(); // Reset to beginning
    std::vector<gsp::Edge> edges;
    while (auto edge = gen.next()) {
        edges.push_back(*edge);
    }
    return edges;
}


bool gsp::BaseGraph::isDirected() const {
    return this->is_directed_;
}

void gsp::BaseGraph::setIsDirectedUnsafe(bool is_directed) {
    this->is_directed_ = is_directed;
}

const gsp::sparsematrix& gsp::BaseGraph::sparseWeights(gsp::sparsematrix& storage) const {
    storage = to<gsp::SparseGraph>().weights();
    return storage;
}

// ---- incidence ----

gsp::sparsematrix gsp::BaseGraph::incidence() const {
    if (is_directed_) throw std::invalid_argument("incidence() needs an undirected graph.");

    gsp::sparsematrix storage;
    const gsp::sparsematrix& w = sparseWeights(storage);
    std::vector<Eigen::Triplet<double>> triplets;
    Eigen::Index num_edges = 0;
    for (Eigen::Index i = 0; i < w.outerSize(); ++i) {
        for (gsp::sparsematrix::InnerIterator it(w, i); it; ++it) {
            if (it.col() <= it.row() || it.value() == 0.0) continue;
            if (!(it.value() > 0.0)) throw std::invalid_argument("Edge weights must be non-negative.");
            const double root = std::sqrt(it.value());
            triplets.emplace_back(it.row(), num_edges, -root);
            triplets.emplace_back(it.col(), num_edges, root);
            ++num_edges;
        }
    }

    gsp::sparsematrix b(static_cast<Eigen::Index>(numNodes()), num_edges);
    b.setFromTriplets(triplets.begin(), triplets.end());
    return b;
}

// ---- algebra ----

void gsp::BaseGraph::assignWeights(const gsp::sparsematrix&, bool) {
    throw std::logic_error("This graph type does not support algebra on its weights.");
}

// the weights as an n x n matrix, also for a graph without any
gsp::sparsematrix gsp::BaseGraph::squareWeights() const {
    gsp::sparsematrix storage;
    const gsp::sparsematrix& w = sparseWeights(storage);
    const auto n = static_cast<Eigen::Index>(numNodes());
    if (w.rows() == n && w.cols() == n) return w;
    return gsp::sparsematrix(n, n);
}

void gsp::BaseGraph::replaceWeights(gsp::sparsematrix weights, bool is_directed) {
    weights.prune([](Eigen::Index, Eigen::Index, double v) { return v != 0.0; });
    assignWeights(weights, is_directed);
}

template <class Op>
gsp::BaseGraph& gsp::BaseGraph::combine(const gsp::BaseGraph& other, const Op& op) {
    if (numNodes() != other.numNodes()) throw std::invalid_argument("Number of nodes has mismatched!");
    const gsp::sparsematrix a = squareWeights();
    const gsp::sparsematrix b = other.squareWeights();
    replaceWeights(op(a, b), is_directed_ || other.is_directed_);
    VertexGraph::iadd(static_cast<const gsp::VertexGraph&>(other));
    return *this;
}

gsp::BaseGraph& gsp::BaseGraph::iadd(const gsp::BaseGraph& other) {
    return combine(other, [](const auto& a, const auto& b) -> gsp::sparsematrix { return a + b; });
}

gsp::BaseGraph& gsp::BaseGraph::isub(const gsp::BaseGraph& other) {
    return combine(other, [](const auto& a, const auto& b) -> gsp::sparsematrix { return a - b; });
}

gsp::BaseGraph& gsp::BaseGraph::imaximum(const gsp::BaseGraph& other) {
    return combine(other, [](const auto& a, const auto& b) -> gsp::sparsematrix { return a.cwiseMax(b); });
}

gsp::BaseGraph& gsp::BaseGraph::iminimum(const gsp::BaseGraph& other) {
    return combine(other, [](const auto& a, const auto& b) -> gsp::sparsematrix { return a.cwiseMin(b); });
}

gsp::BaseGraph& gsp::BaseGraph::iscale(double factor) {
    if (!std::isfinite(factor)) throw std::invalid_argument("The factor must be finite.");
    replaceWeights(factor * squareWeights(), is_directed_);
    return *this;
}

gsp::BaseGraph& gsp::BaseGraph::idivide(double divisor) {
    if (divisor == 0.0 || !std::isfinite(divisor)) throw std::invalid_argument("The divisor must be finite and non-zero.");
    replaceWeights(squareWeights() / divisor, is_directed_);
    return *this;
}

gsp::BaseGraph& gsp::BaseGraph::ineg() { return iscale(-1.0); }

gsp::BaseGraph& gsp::BaseGraph::iabs() {
    replaceWeights(squareWeights().cwiseAbs(), is_directed_);
    return *this;
}
