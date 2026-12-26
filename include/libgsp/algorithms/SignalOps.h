//
// Operations on a signal that lives on the nodes of a graph (one sample per node). The graph knows nothing about
// signals; a signal keeps its scalar type (integer results are rounded).
//

#ifndef LIBGSP_SIGNALOPS_H
#define LIBGSP_SIGNALOPS_H
#pragma once

#include <Eigen/IterativeLinearSolvers>

#include <cmath>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "libgsp/GraphOps.h"
#include "libgsp/Signal.h"
#include "libgsp/spectral/SpectralTypes.h"

namespace gsp {
namespace detail {

template <class T>
void checkSize(const BaseGraph& graph, const Signal<T>& x) {
    if (graph.numNodes() != x.size()) throw std::invalid_argument("the signal needs one sample per node of the graph");
}

template <class T>
T fromDouble(double value) {
    if constexpr (std::is_integral_v<T>) return static_cast<T>(std::llround(value));
    else return static_cast<T>(value);
}

// f(i, j, w) for every non-zero W(i, j)
template <class F>
void forEachEntry(const BaseGraph& graph, F&& f) {
    const bool directed = graph.isDirected();
    forEachEdge(graph, [&](uint32_t i, uint32_t j, double w) {
        f(i, j, w);
        if (!directed && i != j) f(j, i, w);
    });
}

// S x for every shift operator, written with W only: `product(v)` is W v, computed the way the graph stores W
template <class T, class Product>
Signal<T> shift(const BaseGraph& graph, const Signal<T>& x, ShiftType type, Product&& product) {
    checkSize(graph, x);
    const bool laplacian = type == ShiftType::Laplacian || type == ShiftType::NormalizedLaplacian;
    const bool normalized = type == ShiftType::NormalizedWeights || type == ShiftType::NormalizedLaplacian;
    const auto n = static_cast<Eigen::Index>(x.size());

    Eigen::VectorXd degree;
    if (laplacian || normalized) degree = product(Eigen::VectorXd(Eigen::VectorXd::Ones(n)));
    Eigen::VectorXd scale = Eigen::VectorXd::Ones(n);  // D^-1/2; 0 for an isolated node
    if (normalized) scale = degree.unaryExpr([](double d) { return d > 0 ? 1.0 / std::sqrt(d) : 0.0; });

    const Signal<T> present = x.masked();  // a hidden NaN must not reach the other outputs
    const Eigen::VectorXd v = present.signal().template cast<double>().cwiseProduct(scale);
    Eigen::VectorXd y = product(v);
    if (laplacian) y = degree.cwiseProduct(v) - y;
    y = y.cwiseProduct(scale);

    // an output is missing when a missing sample has a non-zero coefficient in it
    SignalMask mask = x.mask();
    if (mask.nnz() != x.size()) {
        SignalMask out(x.size());
        Eigen::VectorXd self = Eigen::VectorXd::Zero(n);
        forEachEntry(graph, [&](uint32_t i, uint32_t j, double w) {
            if (i == j) self(i) = w;
            else if (!x.mask().at(j) && w * scale(i) * scale(j) != 0) out.set(i, false);
        });
        for (uint32_t i = 0; i < x.size(); ++i) {
            const double diagonal = (laplacian ? degree(i) - self(i) : self(i)) * scale(i);
            if (!x.mask().at(i) && diagonal != 0) out.set(i, false);
        }
        mask = out;
    }

    typename Signal<T>::VectorT values(n);
    for (Eigen::Index i = 0; i < n; ++i) values(i) = fromDouble<T>(y(i));
    return Signal<T>(values, mask);
}

inline void checkUndirected(const BaseGraph& graph) {
    if (graph.isDirected()) throw std::invalid_argument("an undirected graph is needed");
    forEachEdge(graph, [](uint32_t, uint32_t, double w) {
        if (w < 0) throw std::invalid_argument("non-negative weights are needed");
    });
}

// sum of term(w_ij, x_i - x_j) over the edges whose two ends are present
template <class T, class Term>
double sumOverEdges(const BaseGraph& graph, const Signal<T>& x, Term term) {
    checkSize(graph, x);
    checkUndirected(graph);
    double sum = 0.0;
    forEachEdge(graph, [&](uint32_t i, uint32_t j, double w) {
        if (x.mask().at(i) && x.mask().at(j)) {
            sum += term(w, static_cast<double>(x.signal()(i)) - static_cast<double>(x.signal()(j)));
        }
    });
    return sum;
}

}  // namespace detail

// S x. A dense graph is multiplied as dense, a sparse one as sparse, an edge list edge by edge.
template <class Matrix, class T>
Signal<T> shift(const Graph<Matrix>& graph, const Signal<T>& x, ShiftType type = ShiftType::Weights) {
    return detail::shift(graph, x, type, [&graph](const Eigen::VectorXd& v) -> Eigen::VectorXd {
        return graph.weights().template cast<double>() * v;
    });
}

template <class T>
Signal<T> shift(const EdgeGraph& graph, const Signal<T>& x, ShiftType type = ShiftType::Weights) {
    return detail::shift(graph, x, type, [&graph](const Eigen::VectorXd& v) {
        Eigen::VectorXd y = Eigen::VectorXd::Zero(v.size());
        detail::forEachEntry(graph, [&](uint32_t i, uint32_t j, double w) { y(i) += w * v(j); });
        return y;
    });
}

// The three below need an undirected graph with non-negative weights (std::invalid_argument otherwise).
// Edges with a missing end are skipped by the two measures.
template <class T>
double dirichletEnergy(const BaseGraph& graph, const Signal<T>& x) {  // sum_{i<j} w_ij (x_i - x_j)^2 = x' L x
    return detail::sumOverEdges(graph, x, [](double w, double d) { return w * d * d; });
}

template <class T>
double totalVariation(const BaseGraph& graph, const Signal<T>& x) {  // sum_{i<j} w_ij |x_i - x_j|
    return detail::sumOverEdges(graph, x, [](double w, double d) { return w * std::abs(d); });
}

// Fills the missing samples by minimising x' L x with the present ones fixed. A connected component without any
// present sample stays missing.
template <class T>
Signal<T> interpolate(const BaseGraph& graph, const Signal<T>& x) {
    detail::checkSize(graph, x);
    detail::checkUndirected(graph);
    const auto n = static_cast<Eigen::Index>(x.size());

    std::vector<Eigen::Triplet<double>> triplets;
    detail::forEachEntry(graph, [&](uint32_t i, uint32_t j, double w) {
        if (i != j && w != 0) triplets.emplace_back(i, j, w);
    });
    Eigen::SparseMatrix<double> weights(n, n);
    weights.setFromTriplets(triplets.begin(), triplets.end());

    // unknowns: the missing nodes that reach a present one; only for them is the linear system definite
    std::vector<Eigen::Index> queue;
    std::vector<Eigen::Index> nodes;
    std::vector<Eigen::Index> unknown(static_cast<size_t>(n), -1);
    for (Eigen::Index i = 0; i < n; ++i) {
        if (x.mask().at(static_cast<uint32_t>(i))) queue.push_back(i);
    }
    for (size_t head = 0; head < queue.size(); ++head) {
        for (Eigen::SparseMatrix<double>::InnerIterator it(weights, queue[head]); it; ++it) {
            const Eigen::Index node = it.index();
            if (x.mask().at(static_cast<uint32_t>(node)) || unknown[node] >= 0) continue;
            unknown[node] = static_cast<Eigen::Index>(nodes.size());
            nodes.push_back(node);
            queue.push_back(node);
        }
    }

    Signal<T> out = x.masked();
    if (nodes.empty()) return out;

    const auto m = static_cast<Eigen::Index>(nodes.size());
    std::vector<Eigen::Triplet<double>> entries;
    Eigen::VectorXd rhs = Eigen::VectorXd::Zero(m);
    for (Eigen::Index row = 0; row < m; ++row) {
        double degree = 0.0;
        for (Eigen::SparseMatrix<double>::InnerIterator it(weights, nodes[row]); it; ++it) {
            const Eigen::Index node = it.index();
            degree += it.value();
            if (unknown[node] >= 0) entries.emplace_back(row, unknown[node], -it.value());
            else rhs(row) += it.value() * static_cast<double>(x.signal()(node));
        }
        entries.emplace_back(row, row, degree);
    }
    Eigen::SparseMatrix<double> system(m, m);
    system.setFromTriplets(entries.begin(), entries.end());

    // conjugate gradient (diagonal preconditioner): no fill-in, so the memory stays linear in nodes and edges
    Eigen::ConjugateGradient<Eigen::SparseMatrix<double>, Eigen::Lower | Eigen::Upper> solver;
    solver.setTolerance(1e-12);
    solver.compute(system);
    const Eigen::VectorXd solution = solver.solve(rhs);
    if (solver.info() != Eigen::Success) throw std::runtime_error("interpolate: conjugate gradient did not converge");
    for (Eigen::Index row = 0; row < m; ++row) {
        out.set(static_cast<int>(nodes[row]), detail::fromDouble<T>(solution(row)));
    }
    return out;
}

}  // namespace gsp

#endif  // LIBGSP_SIGNALOPS_H
