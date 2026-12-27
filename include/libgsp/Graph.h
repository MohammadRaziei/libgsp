//
// Created by Mohammad on 7/20/2025.
// (Generic scalar support; ONLY normalized_* are computed/stored in matrix_float_t)
//

#ifndef LIBGSP_GRAPH_H
#define LIBGSP_GRAPH_H
#pragma once

#include <vector>
#include <cstdint>
#include <memory>
#include <type_traits>
#include <optional>
#include <algorithm>
#include <cmath>
#include <string>
#include <stdexcept>

#include <Eigen/Core>
#include <Eigen/SparseCore>

#include "BaseGraph.h"
#include "libgsp/utils/Types.h"
#include "libgsp/utils/GraphMatrices.h"
#include "libgsp/utils/Logging.h"
#include <limits>

// ============================================================
// gsp::Graph
// ============================================================

namespace gsp {

template <class Matrix>
class Graph : public gsp::BaseGraph {
public:
    using densevector = typename gsp::types::densevector_m<Matrix>;
    using value_type  = Matrix;
    using scalar_type  = typename types::elem_t<Matrix>;

    // Normalized outputs are computed/stored in float_of<elem_t<Matrix>>
    using normalized_matrix = gsp::types::matrix_float_t<Matrix>;

public:
    // Directed by default: setEdges() and setWeights() say what the data is, setDirected() covers setEdgeWeight().
    explicit Graph(uint32_t num_nodes);
    Graph(const gsp::Graph<Matrix>& other) = delete;
    Graph(gsp::Graph<Matrix>&& other) noexcept;
    explicit Graph(const gsp::Graph<Matrix>* other) noexcept;
    explicit Graph(const gsp::VertexGraph* other) noexcept;
    explicit Graph(gsp::VertexGraph&& other) noexcept;

    ~Graph() override;

    void operator=(const gsp::Graph<Matrix>& other) = delete;
    gsp::Graph<Matrix>& operator=(gsp::Graph<Matrix>&& other) noexcept;

    void setEdges(const std::vector<gsp::Edge>& edges,
                  bool is_directed = GSP_IS_DIRECTED_DEFAULT) override;

    void setEdges(gsp::ConstEdgeGenerator& generator,
                  bool is_directed = GSP_IS_DIRECTED_DEFAULT);

    // Making a graph undirected needs symmetric weights: it throws rather than changing them.
    Graph& setDirected(bool is_directed);

    void setWeights(const Matrix& matrix, bool is_directed = GSP_IS_DIRECTED_DEFAULT);
    void setWeights(const std::vector<gsp::Edge>& edges, bool is_directed = GSP_IS_DIRECTED_DEFAULT);

    virtual void validateWeights(const Matrix&);

    const Matrix& weights() const;

    // The matrices derived from the weights (see utils/GraphMatrices.h), computed when asked and returned by value:
    // a result never refers to the graph, so it stays valid whatever happens to the graph afterwards. Asking a const
    // graph from several threads is safe; changing a graph while another thread reads it is not. Keep the result
    // if it is needed again.
    Matrix laplacian() const;

    const gsp::sparsematrix& sparseWeights(gsp::sparsematrix& storage) const override;


    // ONLY these are float_of-based (matrix_float_t)
    normalized_matrix normalizedLaplacian() const;
    normalized_matrix normalizedWeight() const;
    normalized_matrix asymmetricNormalizedWeight() const;

    densevector degrees() const;

    gsp::detail::EdgeStorage edgeStorage() const override {
        gsp::detail::EdgeStorage storage;
        if constexpr (std::is_same_v<Matrix, gsp::sparsematrix>) storage.sparse = &weights_;
        else if constexpr (std::is_same_v<Matrix, gsp::densematrix>) storage.dense = &weights_;
        return storage;
    }

    // Edge iteration
    gsp::ConstEdgeGenerator iterEdges(double thresh = 0.0) const override;
    gsp::EdgeGenerator iterEdges(double thresh = 0.0) override;

    // Writes one existing edge (both directions if the graph is undirected).
    void setEdgeWeight(uint32_t source, uint32_t target, double weight) override;

    // Deep copy (preserves concrete Graph<Matrix>)
    gsp::Graph<Matrix> clone() const;

    // BaseGraph::to<Target>(), with a shortcut when the target is this very type: a copy.
    template <class Target>
    auto to(double thresh = 0.0) const {
        if constexpr (std::is_same_v<Matrix, Target> || std::is_same_v<gsp::Graph<Matrix>, Target>) {
            if (thresh == 0.0) {
                GSP_LOG(logger_, warning) << "Warning: Graph is already " << type_ << "!";
                return clone();
            }
        }
        return gsp::BaseGraph::template to<Target>(thresh);
    }

    Graph<sparsematrix_t<scalar_type>> toSparse(double thresh = 0.0) const;
    Graph<densematrix_t<scalar_type>>  toDense(double thresh = 0.0) const;

    // operators (see BaseGraph for their meaning); the result has the type of this graph
    Graph& iadd(const gsp::BaseGraph& other) { BaseGraph::iadd(other); return *this; }
    Graph& isub(const gsp::BaseGraph& other) { BaseGraph::isub(other); return *this; }
    Graph& imaximum(const gsp::BaseGraph& other) { BaseGraph::imaximum(other); return *this; }
    Graph& iminimum(const gsp::BaseGraph& other) { BaseGraph::iminimum(other); return *this; }
    Graph& iscale(double factor) { BaseGraph::iscale(factor); return *this; }
    Graph& idivide(double divisor) { BaseGraph::idivide(divisor); return *this; }
    Graph& ineg() { BaseGraph::ineg(); return *this; }
    Graph& iabs() { BaseGraph::iabs(); return *this; }
    Graph add(const gsp::BaseGraph& other) const { Graph out(this); out.iadd(other); return out; }
    Graph sub(const gsp::BaseGraph& other) const { Graph out(this); out.isub(other); return out; }
    Graph maximum(const gsp::BaseGraph& other) const { Graph out(this); out.imaximum(other); return out; }
    Graph minimum(const gsp::BaseGraph& other) const { Graph out(this); out.iminimum(other); return out; }
    Graph scale(double factor) const { Graph out(this); out.iscale(factor); return out; }
    Graph divide(double divisor) const { Graph out(this); out.idivide(divisor); return out; }
    Graph neg() const { Graph out(this); out.ineg(); return out; }
    Graph abs() const { Graph out(this); out.iabs(); return out; }

    Graph operator+(const gsp::BaseGraph& other) const { return add(other); }
    Graph operator-(const gsp::BaseGraph& other) const { return sub(other); }
    Graph operator|(const gsp::BaseGraph& other) const { return maximum(other); }
    Graph operator&(const gsp::BaseGraph& other) const { return minimum(other); }
    Graph operator-() const { return neg(); }
    Graph operator*(double factor) const { return scale(factor); }
    Graph operator/(double divisor) const { return divide(divisor); }
    Graph& operator+=(const gsp::BaseGraph& other) { return iadd(other); }
    Graph& operator-=(const gsp::BaseGraph& other) { return isub(other); }
    Graph& operator|=(const gsp::BaseGraph& other) { return imaximum(other); }
    Graph& operator&=(const gsp::BaseGraph& other) { return iminimum(other); }
    Graph& operator*=(double factor) { return iscale(factor); }
    Graph& operator/=(double divisor) { return idivide(divisor); }
    // found by argument-dependent lookup only, so that they do not hide std::abs inside namespace gsp
    friend Graph operator*(double factor, const Graph& graph) { return graph.scale(factor); }
    friend Graph abs(const Graph& graph) { return graph.abs(); }

    gsp::Graph<Matrix> kron(const gsp::Graph<Matrix>& other) const;
    gsp::Graph<Matrix> mul(const gsp::Graph<Matrix>& other) const;
    gsp::Graph<Matrix> operator*(const gsp::Graph<Matrix>& other) const;

protected:
    void assignWeights(const gsp::sparsematrix& weights, bool is_directed) override;

    Matrix weights_;
    gsp::logging::Logger logger_;

private:
    // Installs the weights given as triplets (see setEdges). Strong guarantee: if it throws, the
    // graph is unchanged.
    void assembleWeights(const std::vector<Eigen::Triplet<double>>& triplets, bool is_directed);
    std::string detType() const;
};


// NOTE: These aliases may still point to your default double types from Types.h,
// but Graph itself is now generic for any Eigen dense/sparse scalar.
    using SparseGraph = Graph<sparsematrix>;
    using DenseGraph  = Graph<densematrix>;

} // namespace gsp


// ============================================================
// Implementations
// ============================================================

#include "libgsp/utils/Matrix.h"
#include "libgsp/iterators/MatrixCursor.h"

// ---------------- Graph ----------------

template <class Matrix>
gsp::Graph<Matrix>::Graph(uint32_t num_nodes)
    : BaseGraph(num_nodes),
      logger_(gsp::logging::getLogger(detType())) {
    type_ = detType();
}

template <class Matrix>
gsp::Graph<Matrix>::Graph(const gsp::Graph<Matrix>* other) noexcept
    : gsp::BaseGraph(dynamic_cast<const BaseGraph*>(other)),
      weights_(other->weights_),
      logger_(gsp::logging::getLogger(detType())) {
    type_ = detType();
}

template <class Matrix>
gsp::Graph<Matrix>::Graph(gsp::Graph<Matrix>&& other) noexcept
    : BaseGraph(std::move(other)),
      weights_(std::move(other.weights_)),
      logger_(gsp::logging::getLogger(detType())) {
    type_ = detType();
}

template <class Matrix>
gsp::Graph<Matrix>::Graph(gsp::VertexGraph&& other) noexcept
    : BaseGraph(std::move(other)),
      logger_(gsp::logging::getLogger(detType())) {
    type_ = detType();
}

template <class Matrix>
gsp::Graph<Matrix>::Graph(const gsp::VertexGraph* other) noexcept
    : gsp::BaseGraph(other),
      logger_(gsp::logging::getLogger(detType())) {
    type_ = detType();
}

template <class Matrix>
std::string gsp::Graph<Matrix>::detType() const {
    if constexpr (gsp::types::is_eigen_sparse<std::remove_cv_t<std::remove_reference_t<Matrix>>>::value) {
        return "SparseGraph";
    } else if constexpr (gsp::types::is_eigen_dense<std::remove_cv_t<std::remove_reference_t<Matrix>>>::value) {
        return "DenseGraph";
    }
    return "UnknownGraph";
}

template <class Matrix>
gsp::Graph<Matrix>& gsp::Graph<Matrix>::operator=(gsp::Graph<Matrix>&& other) noexcept {
    if (this == &other) return *this;

    BaseGraph::operator=(std::move(other));
    weights_ = std::move(other.weights_);
    is_directed_ = other.is_directed_;

    return *this;
}

template <class Matrix>
void gsp::Graph<Matrix>::setWeights(const Matrix& matrix, bool is_directed) {
    weights_ = matrix;
    is_directed_ = is_directed;
}

template <class Matrix>
void gsp::Graph<Matrix>::setWeights(const std::vector<gsp::Edge>& edges, bool is_directed) {
    setEdges(edges, is_directed);
}

namespace gsp::detail {

// Appends the triplets of one edge: the edge itself and, in an undirected graph, its mirror.
// Edges of weight 0 are skipped.
inline void appendEdge(std::vector<Eigen::Triplet<double>>& triplets, std::uint64_t num_nodes,
                       std::uint32_t source, std::uint32_t target, double weight, bool is_directed) {
    if (source >= num_nodes || target >= num_nodes) throw std::invalid_argument("Edge endpoint is out of range.");
    if (weight == 0.0) return;
    triplets.emplace_back(source, target, weight);
    if (!is_directed && source != target) triplets.emplace_back(target, source, weight);
}

} // namespace gsp::detail

template <class Matrix>
void gsp::Graph<Matrix>::setEdges(const std::vector<gsp::Edge>& edges, bool is_directed) {
    std::vector<Eigen::Triplet<double>> triplets;
    triplets.reserve(edges.size() * (is_directed ? 1 : 2));
    for (const auto& e : edges) gsp::detail::appendEdge(triplets, this->numNodes(), e.source(), e.target(), e.weight(), is_directed);
    assembleWeights(triplets, is_directed);
}

template <class Matrix>
void gsp::Graph<Matrix>::setEdges(gsp::ConstEdgeGenerator& generator, bool is_directed) {
    std::vector<Eigen::Triplet<double>> triplets;
    while (auto e = generator.next()) gsp::detail::appendEdge(triplets, this->numNodes(), e->source(), e->target(), e->weight(), is_directed);
    assembleWeights(triplets, is_directed);
}

template <class Matrix>
void gsp::Graph<Matrix>::assembleWeights(const std::vector<Eigen::Triplet<double>>& triplets, bool is_directed) {
    const auto n = static_cast<Eigen::Index>(this->numNodes());

    // Eigen sorts the triplets and merges those at the same position. An undirected edge listed
    // twice (or as both (i,j) and (j,i)) must have the same weight; in a directed graph the last wins.
    // Assemble in the storage order of the target so that the conversion below never has to
    // transpose (dense targets take either order).
    constexpr bool is_sparse = std::is_base_of_v<Eigen::SparseMatrixBase<Matrix>, Matrix>;
    constexpr int order = (is_sparse && Matrix::IsRowMajor) ? Eigen::RowMajor : Eigen::ColMajor;
    Eigen::SparseMatrix<double, order> assembled(n, n);
    assembled.setFromTriplets(triplets.begin(), triplets.end(), [is_directed](double previous, double next) {
        if (!is_directed && previous != next) throw std::invalid_argument("Weights for undirected edges must be equal.");
        return next;
    });
    Matrix weights = assembled.template cast<typename Matrix::Scalar>();   // sparse or dense, as the graph wants

    is_directed_ = is_directed;
    weights_ = std::move(weights);
}

template <class Matrix>
void gsp::Graph<Matrix>::validateWeights(const Matrix&) {}

template <class Matrix>
gsp::Graph<Matrix>::~Graph() {
    gsp::matrix::free(weights_);
}

template <class Matrix>
const Matrix& gsp::Graph<Matrix>::weights() const {
    return weights_;
}

template <class Matrix>
gsp::ConstEdgeGenerator gsp::Graph<Matrix>::iterEdges(double thresh) const {
    return gsp::ConstEdgeGenerator(gsp::detail::EdgeCursor(gsp::detail::MatrixCursor<Matrix>(&weights_, is_directed_, thresh)));
}

template <class Matrix>
gsp::EdgeGenerator gsp::Graph<Matrix>::iterEdges(double thresh) {
    return gsp::EdgeGenerator(gsp::detail::EdgeCursor(gsp::detail::MatrixCursor<Matrix>(&weights_, is_directed_, thresh)), this);
}

template <class Matrix>
void gsp::Graph<Matrix>::setEdgeWeight(uint32_t source, uint32_t target, double weight) {
    using Scalar = typename Matrix::Scalar;
    const auto value = static_cast<Scalar>(static_cast<gsp::types::float_of<Scalar>>(weight));
    // coeffRef finds an existing entry of a sparse matrix without changing its structure, so iterators over it stay valid.
    weights_.coeffRef(source, target) = value;
    if (!is_directed_ && source != target) weights_.coeffRef(target, source) = value;
}

template <class Matrix>
gsp::Graph<Matrix> gsp::Graph<Matrix>::clone() const {
    return gsp::Graph<Matrix>(this);
}

template <class Matrix>
gsp::Graph<gsp::sparsematrix_t<gsp::types::elem_t<Matrix>>> gsp::Graph<Matrix>::toSparse(double thresh) const {
    return to<gsp::sparsematrix_t<gsp::types::elem_t<Matrix>>>(thresh);
}

template <class Matrix>
gsp::Graph<gsp::densematrix_t<gsp::types::elem_t<Matrix>>> gsp::Graph<Matrix>::toDense(double thresh) const {
    return to<gsp::densematrix_t<gsp::types::elem_t<Matrix>>>(thresh);
}

// ---- derived matrices ----

template <class Matrix>
typename gsp::Graph<Matrix>::densevector gsp::Graph<Matrix>::degrees() const {
    return gsp::matrix::degrees(weights_);
}

template <class Matrix>
const gsp::sparsematrix& gsp::Graph<Matrix>::sparseWeights(gsp::sparsematrix& storage) const {
    if constexpr (std::is_same_v<Matrix, gsp::sparsematrix>) {
        return weights_;
    } else {
        if constexpr (std::is_base_of_v<Eigen::SparseMatrixBase<Matrix>, Matrix>) {
            storage = weights_.template cast<gsp::sparsematrix::Scalar>();
        } else {
            storage = weights_.template cast<gsp::sparsematrix::Scalar>().sparseView();
        }
        return storage;
    }
}

template <class Matrix>
Matrix gsp::Graph<Matrix>::laplacian() const {
    return gsp::matrix::laplacian(weights_);
}

template <class Matrix>
typename gsp::Graph<Matrix>::normalized_matrix gsp::Graph<Matrix>::normalizedWeight() const {
    return gsp::matrix::normalizedWeight(weights_);
}

template <class Matrix>
typename gsp::Graph<Matrix>::normalized_matrix gsp::Graph<Matrix>::normalizedLaplacian() const {
    return gsp::matrix::normalizedLaplacian(weights_);
}

template <class Matrix>
typename gsp::Graph<Matrix>::normalized_matrix gsp::Graph<Matrix>::asymmetricNormalizedWeight() const {
    return gsp::matrix::asymmetricNormalizedWeight(weights_);
}

// ---------------- operators ----------------

template <class Matrix>
gsp::Graph<Matrix>& gsp::Graph<Matrix>::setDirected(bool is_directed) {
    if (!is_directed && is_directed_) {
        gsp::sparsematrix storage;
        const gsp::sparsematrix& w = sparseWeights(storage);
        const gsp::sparsematrix transposed = w.transpose();
        if ((w - transposed).norm() != 0.0) throw std::invalid_argument("setDirected(false): the weights are not symmetric.");
    }
    is_directed_ = is_directed;
    return *this;
}

template <class Matrix>
void gsp::Graph<Matrix>::assignWeights(const gsp::sparsematrix& weights, bool is_directed) {
    // never truncate silently in a graph of integers or booleans
    if constexpr (std::is_integral_v<scalar_type>) {
        for (Eigen::Index i = 0; i < weights.outerSize(); ++i) {
            for (gsp::sparsematrix::InnerIterator it(weights, i); it; ++it) {
                const double v = it.value();
                bool fits = v >= static_cast<double>(std::numeric_limits<scalar_type>::lowest());
                if constexpr (!std::is_same_v<scalar_type, bool>)
                    fits = fits && v == std::floor(v) && v <= static_cast<double>(std::numeric_limits<scalar_type>::max());
                if (!fits) throw std::invalid_argument("The result does not fit the weight type of this graph.");
            }
        }
    }

    if constexpr (gsp::types::is_eigen_sparse<Matrix>::value)
        weights_ = weights.template cast<scalar_type>();
    else
        weights_ = gsp::densematrix(weights).template cast<scalar_type>();
    is_directed_ = is_directed;
}

template <class Matrix>
gsp::Graph<Matrix> gsp::Graph<Matrix>::operator*(const gsp::Graph<Matrix>& other) const {
    return mul(other);
}

template <class Matrix>
gsp::Graph<Matrix> gsp::Graph<Matrix>::kron(const gsp::Graph<Matrix>& other) const {
    gsp::Graph<Matrix> graph(std::move(gsp::VertexGraph::mul(other)));
    bool is_directed = is_directed_ || other.is_directed_;
    auto w = gsp::matrix::kron(weights_, other.weights_);
    graph.setWeights(w, is_directed);
    return graph;
}

template <class Matrix>
gsp::Graph<Matrix> gsp::Graph<Matrix>::mul(const gsp::Graph<Matrix>& other) const {
    gsp::Graph<Matrix> graph(std::move(gsp::VertexGraph::mul(other)));
    bool is_directed = is_directed_ || other.is_directed_;
    auto w = gsp::matrix::kronSum(weights_, other.weights_);
    graph.setWeights(w, is_directed);
    return graph;
}

#endif  // LIBGSP_GRAPH_H
