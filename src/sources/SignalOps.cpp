#include "libgsp/algorithms/SignalOps.h"

#include <Eigen/IterativeLinearSolvers>

#include <cmath>
#include <stdexcept>
#include <vector>

namespace gsp {
namespace {

void checkSize(const BaseGraph& graph, const Signal<double>& x) {
    if (graph.numNodes() != x.size()) throw std::invalid_argument("the signal needs one sample per node of the graph");
}

// the symmetric weight matrix of a graph the Laplacian is defined for (see BaseGraph::sparseWeights)
const sparsematrix& undirectedWeights(const BaseGraph& graph, sparsematrix& storage) {
    if (graph.isDirected()) throw std::invalid_argument("an undirected graph is needed");
    const sparsematrix& weights = graph.sparseWeights(storage);
    for (Eigen::Index k = 0; k < weights.outerSize(); ++k) {
        for (sparsematrix::InnerIterator it(weights, k); it; ++it) {
            if (it.value() < 0) throw std::invalid_argument("non-negative weights are needed");
        }
    }
    return weights;
}

// sum of term(w_ij, x_i - x_j) over the edges whose two ends are present
template <typename Term>
double sumOverEdges(const BaseGraph& graph, const Signal<double>& x, Term term) {
    checkSize(graph, x);
    sparsematrix storage;
    const sparsematrix& weights = undirectedWeights(graph, storage);
    const auto values = x.masked();
    double sum = 0.0;
    for (Eigen::Index k = 0; k < weights.outerSize(); ++k) {
        for (sparsematrix::InnerIterator it(weights, k); it; ++it) {
            const auto i = static_cast<uint32_t>(it.row());
            const auto j = static_cast<uint32_t>(it.col());
            if (i < j && x.mask().at(i) && x.mask().at(j)) sum += term(double(it.value()), values.signal()(i) - values.signal()(j));
        }
    }
    return sum;
}

}  // namespace

Signal<double> shift(const BaseGraph& graph, const Signal<double>& x, ShiftType type) {
    checkSize(graph, x);
    return graph.applyShift(x, type);
}

double dirichletEnergy(const BaseGraph& graph, const Signal<double>& x) {
    return sumOverEdges(graph, x, [](double w, double d) { return w * d * d; });
}

double totalVariation(const BaseGraph& graph, const Signal<double>& x) {
    return sumOverEdges(graph, x, [](double w, double d) { return w * std::abs(d); });
}

Signal<double> interpolate(const BaseGraph& graph, const Signal<double>& x) {
    checkSize(graph, x);
    sparsematrix storage;
    const sparsematrix& weights = undirectedWeights(graph, storage);
    const auto n = static_cast<Eigen::Index>(x.size());

    // unknowns: the missing nodes that reach a present one; only for them is the linear system definite
    std::vector<Eigen::Index> queue;
    std::vector<Eigen::Index> unknown(static_cast<size_t>(n), -1);
    std::vector<Eigen::Index> nodes;
    for (Eigen::Index i = 0; i < n; ++i) {
        if (x.mask().at(static_cast<uint32_t>(i))) queue.push_back(i);
    }
    for (size_t head = 0; head < queue.size(); ++head) {
        for (sparsematrix::InnerIterator it(weights, queue[head]); it; ++it) {
            const Eigen::Index node = it.index();
            if (it.value() == 0 || x.mask().at(static_cast<uint32_t>(node)) || unknown[node] >= 0) continue;
            unknown[node] = static_cast<Eigen::Index>(nodes.size());
            nodes.push_back(node);
            queue.push_back(node);
        }
    }

    Signal<double> out = x.masked();
    if (nodes.empty()) return out;

    const auto m = static_cast<Eigen::Index>(nodes.size());
    std::vector<Eigen::Triplet<double>> entries;
    Eigen::VectorXd rhs = Eigen::VectorXd::Zero(m);
    for (Eigen::Index row = 0; row < m; ++row) {
        double degree = 0.0;
        for (sparsematrix::InnerIterator it(weights, nodes[row]); it; ++it) {
            const Eigen::Index node = it.index();
            const double w = it.value();
            if (w == 0 || node == nodes[row]) continue;
            degree += w;
            if (unknown[node] >= 0) entries.emplace_back(row, unknown[node], -w);
            else rhs(row) += w * out.signal()(node);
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
    for (Eigen::Index row = 0; row < m; ++row) out.set(static_cast<int>(nodes[row]), solution(row));
    return out;
}

}  // namespace gsp
