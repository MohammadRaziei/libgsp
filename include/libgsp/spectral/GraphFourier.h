// GraphFourier - the graph Fourier transforms of libgsp, and the one function that builds the right one.
//
//   GraphFourierTransform   the interface (Strategy): forward / backward of vectors, matrices, Signals, GraphSignals; theta(); info()
//   DenseGraphFourier       exact, by the dense eigendecomposition (graphs that fit in n^2 numbers)
//   SparseGraphFourier      exact or controlled-error, memory O(n log n) (large sparse graphs)
//   FourierOptions          every setting in one checked value (a Parameter Object)
//   makeGraphFourier()      the Factory: the engine from the kind of graph and from FourierOptions::method
//
//     auto fourier = gsp::makeGraphFourier(graph);                                   // Laplacian, the natural engine
//     auto xhat = fourier->forward(x);
//     gsp::FourierOptions o; o.method = gsp::FourierMethod::Band; o.tolerance = 1e-4;
//     auto band = gsp::makeGraphFourier(graph, gsp::ShiftType::NormalizedLaplacian, o);
#ifndef LIBGSP_GRAPHFOURIER_H
#define LIBGSP_GRAPHFOURIER_H
#pragma once

#include <memory>

#include "libgsp/Graph.h"
#include "libgsp/GraphSignal.h"
#include "libgsp/spectral/DenseGraphFourier.h"
#include "libgsp/spectral/FourierOptions.h"
#include "libgsp/spectral/GraphFourierTransform.h"
#include "libgsp/spectral/SparseGraphFourier.h"
#include "libgsp/spectral/SpectralTypes.h"
#include "libgsp/utils/Logging.h"

namespace gsp {

namespace detail {
// the matrix of a graph that the transform diagonalizes, as doubles
template <class Matrix>
Matrix shiftMatrixOf(const Graph<Matrix>& graph, ShiftType shift) {
    switch (shift) {
        case ShiftType::Weights:             return graph.weights();
        case ShiftType::Laplacian:           return graph.laplacian();
        case ShiftType::NormalizedWeights:   return graph.normalizedWeight().template cast<typename Matrix::Scalar>();
        case ShiftType::NormalizedLaplacian: return graph.normalizedLaplacian().template cast<typename Matrix::Scalar>();
    }
    return graph.laplacian();
}
}  // namespace detail

/// The graph Fourier transform of `graph` (of the matrix `shift` picks: weights, Laplacian, or their normalized versions).
/// The engine is the natural one for the kind of graph (Auto: dense for a DenseGraph, the sparse ones for a SparseGraph) unless
/// `options.method` says otherwise: Dense takes either kind of graph, ShiftInvert and Band too (a dense graph is made sparse).
/// The engine is initialized (probed, factorized: this is where the time goes), so a failure is reported here and not at the first
/// forward(). The transform belongs to the matrix as it is now: a graph that changes later does not change it. Throws std::invalid_argument
/// for options that cannot be used and for a matrix that is not symmetric.
template <class Matrix>
std::unique_ptr<GraphFourierTransform> makeGraphFourier(const Graph<Matrix>& graph, ShiftType shift = ShiftType::Laplacian,
                                                        const FourierOptions& options = {}) {
    options.validate();
    constexpr bool graphIsSparse = gsp::types::is_eigen_sparse<Matrix>::value;
    const Matrix m = detail::shiftMatrixOf(graph, shift);
    const bool dense = options.method == FourierMethod::Dense || (options.method == FourierMethod::Auto && !graphIsSparse);
    if (dense) return std::make_unique<DenseGraphFourier>(densematrix_t<double>(m.template cast<double>()));
    gsp::sparsematrix_t<double> sparse;
    if constexpr (graphIsSparse) sparse = m.template cast<double>();
    else sparse = Eigen::MatrixXd(m.template cast<double>()).sparseView();
    auto fourier = std::make_unique<SparseGraphFourier>(sparse);
    fourier->configure(options);
    fourier->init();  // a factory gives an engine that is ready: info() and method() already say what it decided
    return fourier;
}

}  // namespace gsp

#endif  // LIBGSP_GRAPHFOURIER_H
