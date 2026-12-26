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
#include "libgsp/Signal.h"
#include "libgsp/utils/Types.h"
#include "libgsp/utils/GraphMatrices.h"
#include "libgsp/utils/Logging.h"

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
    explicit Graph(uint32_t num_nodes, bool is_directed = GSP_IS_DIRECTED_DEFAULT);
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

    void setWeights(const Matrix& matrix, bool is_directed = GSP_IS_DIRECTED_DEFAULT);
    void setWeights(const std::vector<gsp::Edge>& edges, bool is_directed = GSP_IS_DIRECTED_DEFAULT);

    virtual void validateWeights(const Matrix&);

    const Matrix& weights() const;

    // The matrices derived from the weights (see utils/GraphMatrices.h), computed when asked and returned by value:
    // a result never refers to the graph, so it stays valid whatever happens to the graph afterwards. Asking a const
    // graph from several threads is safe; changing a graph while another thread reads it is not. Keep the result
    // if it is needed again.
    Matrix laplacian() const;

    gsp::Signal<double> applyShift(const gsp::Signal<double>& x, gsp::ShiftType type) const override;
    const gsp::sparsematrix& sparseWeights(gsp::sparsematrix& storage) const override;

    // ONLY these are float_of-based (matrix_float_t)
    normalized_matrix normalizedLaplacian() const;
    normalized_matrix normalizedWeight() const;
    normalized_matrix asymmetricNormalizedWeight() const;

    densevector degrees() const;

    // Differential operators.  They need an undirected graph with non-negative weights.
    using float_type = gsp::types::float_of<scalar_type>;
    using incidence_matrix = gsp::sparsematrix_t<float_type>;

    // nodes x edges, B(i, e) = -sqrt(w) and B(j, e) = +sqrt(w) for the edge e = (i < j), so that L = B B^T.
    // Edges are ordered by (i, j); self-loops are skipped.
    // n = number of nodes, E = number of edges.  Memory O(n + E); time O(n + E) for a sparse graph, O(n^2) for dense.
    incidence_matrix incidence() const;

    // grad: node signals -> edge signals (B^T x).  div: edge signals -> node signals (B y).  div(grad(x)) = L x.
    // Each call builds the incidence matrix: keep incidence() to apply it many times.
    // With m signals (columns): memory O(n + E + E m) for grad, O(n + E + n m) for div.
    gsp::densematrix_t<float_type> grad(const gsp::densematrix_t<float_type>& x) const;
    gsp::densematrix_t<float_type> div(const gsp::densematrix_t<float_type>& y) const;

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

    // operators:
    gsp::Graph<Matrix>& iadd(const gsp::Graph<Matrix>& other);
    gsp::Graph<Matrix>& operator+=(const gsp::Graph<Matrix>& other);
    gsp::Graph<Matrix> add(const gsp::Graph<Matrix>& other) const;
    gsp::Graph<Matrix> operator+(const gsp::Graph<Matrix>& other) const;

    gsp::Graph<Matrix> kron(const gsp::Graph<Matrix>& other) const;
    gsp::Graph<Matrix> mul(const gsp::Graph<Matrix>& other) const;
    gsp::Graph<Matrix> operator*(const gsp::Graph<Matrix>& other) const;

protected:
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
gsp::Graph<Matrix>::Graph(uint32_t num_nodes, bool is_directed)
    : BaseGraph(num_nodes),
      logger_(gsp::logging::getLogger(detType())) {
    type_ = detType();
    is_directed_ = is_directed;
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
gsp::Signal<double> gsp::Graph<Matrix>::applyShift(const gsp::Signal<double>& x, gsp::ShiftType type) const {
    // Signal<double>::mul takes a dense or a column-major sparse matrix of doubles
    const auto apply = [&x](const auto& matrix) {
        using M = std::decay_t<decltype(matrix)>;
        if constexpr (std::is_base_of_v<Eigen::SparseMatrixBase<M>, M>) {
            return x.mul(Eigen::SparseMatrix<double>(matrix.template cast<double>()));
        } else {
            return x.mul(Eigen::MatrixXd(matrix.template cast<double>()));
        }
    };
    switch (type) {
        case gsp::ShiftType::Weights: return apply(weights_);
        case gsp::ShiftType::Laplacian: return apply(laplacian());
        case gsp::ShiftType::NormalizedWeights: return apply(normalizedWeight());
        case gsp::ShiftType::NormalizedLaplacian: return apply(normalizedLaplacian());
    }
    throw std::invalid_argument("applyShift: unknown shift type");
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

// ---- differential operators ----

template <class Matrix>
typename gsp::Graph<Matrix>::incidence_matrix gsp::Graph<Matrix>::incidence() const {
    if (is_directed_) {
        const std::string msg = "incidence() needs an undirected graph.";
        GSP_LOG(logger_, error) << msg;
        throw std::invalid_argument(msg);
    }

    const auto n = static_cast<Eigen::Index>(this->numNodes());
    std::vector<Eigen::Triplet<float_type>> triplets;
    Eigen::Index num_edges = 0;

    const auto append = [&](Eigen::Index i, Eigen::Index j, float_type w) {
        if (j <= i || w == float_type(0)) return;
        if (!(w > float_type(0))) throw std::invalid_argument("Edge weights must be non-negative.");
        const float_type root = std::sqrt(w);
        triplets.emplace_back(i, num_edges, -root);
        triplets.emplace_back(j, num_edges, root);
        ++num_edges;
    };

    if constexpr (gsp::types::is_eigen_sparse<Matrix>::value) {
        const gsp::sparsematrix_t<float_type> w = weights_.template cast<float_type>();
        for (Eigen::Index i = 0; i < w.outerSize(); ++i)
            for (typename gsp::sparsematrix_t<float_type>::InnerIterator it(w, i); it; ++it) append(it.row(), it.col(), it.value());
    } else {
        // an empty weight matrix means no edges
        for (Eigen::Index i = 0; i < weights_.rows(); ++i)
            for (Eigen::Index j = i + 1; j < weights_.cols(); ++j) append(i, j, static_cast<float_type>(weights_(i, j)));
    }

    incidence_matrix b(n, num_edges);
    b.setFromTriplets(triplets.begin(), triplets.end());
    return b;
}

template <class Matrix>
gsp::densematrix_t<typename gsp::Graph<Matrix>::float_type> gsp::Graph<Matrix>::grad(const gsp::densematrix_t<float_type>& x) const {
    if (x.rows() != static_cast<Eigen::Index>(this->numNodes())) throw std::invalid_argument("grad: x must have one row per node.");
    return incidence().transpose() * x;
}

template <class Matrix>
gsp::densematrix_t<typename gsp::Graph<Matrix>::float_type> gsp::Graph<Matrix>::div(const gsp::densematrix_t<float_type>& y) const {
    const incidence_matrix b = incidence();
    if (y.rows() != b.cols()) throw std::invalid_argument("div: y must have one row per edge.");
    return b * y;
}

// ---------------- operators ----------------

template <class Matrix>
gsp::Graph<Matrix>& gsp::Graph<Matrix>::iadd(const gsp::Graph<Matrix>& other) {
    if (numNodes() != other.numNodes()) {
        std::string msg = httpp::str_cat("Number of nodes has mismatched! (", numNodes(), " != ", other.numNodes(), ")");
        GSP_LOG(logger_, error) << msg;
        throw std::invalid_argument(msg);
    }
    gsp::VertexGraph::iadd(dynamic_cast<const gsp::VertexGraph&>(other));
    is_directed_ |= other.is_directed_;
    weights_ += other.weights_;
    return *this;
}

template <class Matrix>
gsp::Graph<Matrix>& gsp::Graph<Matrix>::operator+=(const gsp::Graph<Matrix>& other) {
    return iadd(other);
}

template <class Matrix>
gsp::Graph<Matrix> gsp::Graph<Matrix>::add(const gsp::Graph<Matrix>& other) const {
    gsp::Graph<Matrix> out(this);
    out.iadd(other);
    return out;
}

template <class Matrix>
gsp::Graph<Matrix> gsp::Graph<Matrix>::operator+(const gsp::Graph<Matrix>& other) const {
    return add(other);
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
