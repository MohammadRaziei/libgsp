//
// Operations on a signal that lives on the nodes of a graph (one sample per node).
//

#ifndef LIBGSP_SIGNALOPS_H
#define LIBGSP_SIGNALOPS_H
#pragma once

#include "libgsp/Graph.h"
#include "libgsp/Signal.h"
#include "libgsp/spectral/SpectralTypes.h"
#include "libgsp/utils/Export.h"

namespace gsp {

// S x. An output is missing when a missing sample contributes to it.
GSP_API Signal<double> shift(const BaseGraph& graph, const Signal<double>& x, ShiftType type = ShiftType::Weights);

// The three below need an undirected graph with non-negative weights (std::invalid_argument otherwise).
// Edges with a missing end are skipped by the two measures.
GSP_API double dirichletEnergy(const BaseGraph& graph, const Signal<double>& x);  // sum_{i<j} w_ij (x_i - x_j)^2 = x' L x
GSP_API double totalVariation(const BaseGraph& graph, const Signal<double>& x);   // sum_{i<j} w_ij |x_i - x_j|

// Fills the missing samples by minimising x' L x with the present ones fixed. A connected component without any
// present sample stays missing.
GSP_API Signal<double> interpolate(const BaseGraph& graph, const Signal<double>& x);

}  // namespace gsp

#endif  // LIBGSP_SIGNALOPS_H
