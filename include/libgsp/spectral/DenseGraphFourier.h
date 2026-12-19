// DenseGraphFourier - the exact graph Fourier transform by a dense eigendecomposition (Eigen::SelfAdjointEigenSolver).
//
// L = U diag(theta) U^T is computed once, in the constructor (O(n^3) time, O(n^2) memory); then x_hat = U^T x and x = U x_hat are
// matrix products, and the transform is exactly orthonormal (Parseval holds, backward(forward(x)) == x to machine precision).
// theta() is ascending, so spectralOrder() is the identity. It is the engine for graphs that fit in a dense matrix (and the one to
// compare the approximate sparse engines with); for a large sparse graph use SparseGraphFourier. L must be square and symmetric
// (up to 1e-10 relative, like SparseGraphFourier): std::invalid_argument otherwise.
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

    FourierMethod method() const override { return FourierMethod::Dense; }
    Eigen::Index size() const override { return static_cast<Eigen::Index>(theta_.size()); }
    Eigen::Index coefficientCount() const override { return size(); }
    FourierInfo info() const override { return info_; }
    const densevector& theta() const override { return theta_; }
    std::vector<Eigen::Index> spectralOrder() const override;

    densevector forward(const densevector& x) override;
    densematrix forward(const densematrix& X) override;
    densevector backward(const densevector& xhat) override;
    densematrix backward(const densematrix& Xhat) override;
    using GraphFourierTransform::backward;  // the Signal versions
    using GraphFourierTransform::forward;

    /// The eigenvectors U (columns, ascending eigenvalue).
    const densematrix& basis() const { return U_; }

private:
    template <class T>
    static densematrix toDense(const T& m) {
        return densematrix(m.template cast<double>());
    }

    densematrix U_;
    densevector theta_;
    FourierInfo info_;
};

}  // namespace gsp

#endif  // LIBGSP_DENSEGRAPHFOURIER_H
