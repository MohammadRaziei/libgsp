#ifndef LIBGSP_SPECTRAL_SPECTRALTRANSFORM_H
#define LIBGSP_SPECTRAL_SPECTRALTRANSFORM_H
#pragma once

#include <Eigen/Core>

#include "libgsp/utils/Types.h"

namespace gsp::detail {

/// What a transform knows about its basis once (and if) it has been generated.  Reports of the parts of a composite
/// transform are added together.
struct BasisReport {
    bool known = true;         ///< false while some algorithm has not generated its basis yet
    bool frame = false;        ///< some part is a band frame (complete by construction, no eigenpairs)
    Eigen::Index kept = 0;     ///< coefficients backed by eigenvectors (or frame vectors)
    Eigen::Index shortfall = 0;
    Eigen::Index blockFills = 0;

    BasisReport& operator+=(const BasisReport& o) {
        known = known && o.known;
        frame = frame || o.frame;
        kept += o.kept;
        shortfall += o.shortfall;
        blockFills += o.blockFills;
        return *this;
    }
};

/// A linear map  x (size() entries) -> x_hat (coefficientCount() entries)  and its inverse.  The exact stages (twin
/// vertices, small pieces) and the iterative algorithms all implement it, and the composite and decorator stages
/// (PieceSet, TwinReduction) are built from the same interface, so each layer only knows the one below it.
class SpectralTransform {
public:
    using Vec = gsp::densevector_t<double>;
    using Mat = gsp::densematrix;
    using Index = Eigen::Index;

    virtual ~SpectralTransform() = default;

    /// Length of x.
    virtual Index size() const = 0;
    /// Length of x_hat.
    virtual Index coefficientCount() = 0;

    /// Columns are independent signals.
    virtual Mat forward(const Mat& X) = 0;
    virtual Mat backward(const Mat& Xhat) = 0;

    /// Eigenvalue of every coefficient; empty when the transform is (partly) a band frame.
    virtual const Vec& theta() = 0;
    virtual BasisReport basisReport() const = 0;
};

}  // namespace gsp::detail

#endif  // LIBGSP_SPECTRAL_SPECTRALTRANSFORM_H
