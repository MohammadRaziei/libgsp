// DenseGraphFourier - the exact graph Fourier transform, by a dense eigendecomposition (Eigen::SelfAdjointEigenSolver).
//
// The same three steps as SparseGraphFourier, in the same order:
//     gsp::DenseGraphFourier f(L);        // or DenseGraphFourier::fromGraph(graph): L is checked (square, symmetric) and kept
//     f.init();                      // L = U diag(theta) U^T, O(n^3) time and O(n^2) memory; idempotent
//     auto xhat = f.forward(x);      // U^T x
//     auto x2   = f.backward(xhat);  // U xhat
// forward(), backward() and the accessors call init() themselves when it has not been called, so init() is for deciding WHEN the
// time is spent. The transform is exactly orthonormal (Parseval holds, backward(forward(x)) == x to machine precision), theta() is
// ascending (spectralOrder() is the identity). For a graph that fits in n^2 numbers; for a large sparse one use SparseGraphFourier.
// L must be square and symmetric (up to 1e-10 relative, like SparseGraphFourier): std::invalid_argument otherwise.
// Not thread-safe (init() is lazy and the accessors may run it).
#ifndef LIBGSP_DENSEGRAPHFOURIER_H
#define LIBGSP_DENSEGRAPHFOURIER_H
#pragma once

#include <Eigen/Core>
#include <vector>

#include "libgsp/spectral/GraphFourierTransform.h"
#include "libgsp/spectral/SpectralTypes.h"

namespace gsp {

class DenseGraphFourier final : public GraphFourierTransform {
public:
    /// L is copied; nothing is computed until init().
    explicit DenseGraphFourier(const densematrix& L);

    /// From a graph of either kind (the matrix is copied: the transform belongs to it, not to the graph).
    template <class GraphT>
    static DenseGraphFourier fromGraph(const GraphT& graph, ShiftType shift = ShiftType::Laplacian) {
        switch (shift) {
            case ShiftType::Weights:             return DenseGraphFourier(toDense(graph.weights()));
            case ShiftType::Laplacian:           return DenseGraphFourier(toDense(graph.laplacian()));
            case ShiftType::NormalizedWeights:   return DenseGraphFourier(toDense(graph.normalizedWeight()));
            case ShiftType::NormalizedLaplacian: return DenseGraphFourier(toDense(graph.normalizedLaplacian()));
        }
        return DenseGraphFourier(toDense(graph.laplacian()));
    }

    /// The eigendecomposition. Does nothing the second time.
    DenseGraphFourier& init() override;

    Eigen::Index size() const override { return n_; }
    Eigen::Index coefficientCount() const override { return n_; }
    bool isInitialized() const { return inited_; }  ///< has init() run (the eigendecomposition is done)?
    void fillInfo(FourierInfo& info) const override;  ///< n, the interval of the spectrum, psd, and (after init()) kept == n, complete
    const densevector& theta() const override;
    std::vector<Eigen::Index> spectralOrder() const override;

    densevector forward(const densevector& x) override;
    densematrix forward(const densematrix& X) override;
    densevector backward(const densevector& xhat) override;
    densematrix backward(const densematrix& Xhat) override;
    using GraphFourierTransform::backward;  // the Signal versions, the Eigen expressions, and the calls with an info
    using GraphFourierTransform::forward;
    // Not `using GraphFourierTransform::init`: MSVC then reports init() as ambiguous (C2668), because the covariant
    // override does not hide the base declaration there.
    DenseGraphFourier& init(FourierInfo info) {
        GraphFourierTransform::init(info);
        return *this;
    }

    /// The eigenvectors U (columns, ascending eigenvalue).
    const densematrix& basis() const;

private:
    template <class T>
    static densematrix toDense(const T& m) {
        return densematrix(m.template cast<double>());
    }
    void ensureInit() const;

    Eigen::Index n_ = 0;
    mutable bool inited_ = false;
    mutable densematrix M_;  // L, until init() has diagonalized it
    mutable densematrix U_;
    mutable densevector theta_;
};

}  // namespace gsp

#endif  // LIBGSP_DENSEGRAPHFOURIER_H
