//
// The gradient of node signals along the edges, and its adjoint (the divergence): adjoint(apply(x)) = L x.
//
// n = number of nodes, E = number of edges, m = number of signals (columns).
// Memory O(n + E) for the operator, O(E m) and O(n m) for the results.
//

#ifndef LIBGSP_OPERATORS_GRAPHGRADIENT_H
#define LIBGSP_OPERATORS_GRAPHGRADIENT_H
#pragma once

#include <stdexcept>

#include "libgsp/utils/Types.h"

namespace gsp {

class GraphGradient {
public:
    /// b: the incidence matrix (nodes x edges), as returned by BaseGraph::incidence().
    explicit GraphGradient(const gsp::sparsematrix& b) : incidence_(b), transposed_(b.transpose()) {}

    /// node signals -> edge signals: B^T x
    gsp::densematrix apply(const gsp::densematrix& x) const {
        if (x.rows() != incidence_.rows()) throw std::invalid_argument("GraphGradient::apply: one row per node is needed.");
        return transposed_ * x;
    }

    /// edge signals -> node signals: B y (positive means a net inflow)
    gsp::densematrix adjoint(const gsp::densematrix& y) const {
        if (y.rows() != incidence_.cols()) throw std::invalid_argument("GraphGradient::adjoint: one row per edge is needed.");
        return incidence_ * y;
    }

private:
    gsp::sparsematrix incidence_;
    gsp::sparsematrix transposed_;
};

}  // namespace gsp

#endif  // LIBGSP_OPERATORS_GRAPHGRADIENT_H
