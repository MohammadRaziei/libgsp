//
// What gsp::SparseGraphFourier reports about itself (see SparseGraphFourier.h for the transform).
//
#ifndef LIBGSP_FOURIERINFO_H
#define LIBGSP_FOURIERINFO_H
#pragma once

#include <Eigen/Core>
#include <string>

namespace gsp {

enum class FourierMethod {
    Auto,         ///< decide in init() from the factor fill-in and a time model
    ShiftInvert,  ///< force the exact method (init() throws if the factor would not fit the memory rule)
    Band,         ///< force the approximate band frame
    Dense         ///< what DenseGraphFourier reports about itself (the dense eigendecomposition). Not a choice of SparseGraphFourier: the class is the choice
};

struct FourierInfo {
    FourierMethod method = FourierMethod::Auto;     ///< chosen engine (ShiftInvert or Band) once init() has run
    std::string reason;               ///< why
    Eigen::Index n = 0;
    bool psd = false;
    double lo = 0.0, hi = 0.0;        ///< interval used for the spectrum
    double fillPerVertex = -1.0;      ///< (nnz(L)+nnz(U)) / n of the factor; just above fillLimit when counting stopped at the limit; -1 if not probed
    double fillLimit = 0.0;
    double modelHours = 0.0;          ///< estimated single-core hours of one shift-invert pass (measured on 3 pilot windows)
    int windowSize = 0;
    Eigen::Index windows = 0;         ///< number of spectral windows (shift-invert)
    int bandDegree = 0;               ///< Chebyshev degree of the band frame (when it is used)
    double bandDefect = 0.0;          ///< sup |sum g_b^2 - 1|: the frame's guaranteed round-trip error
    // structure reductions (known after init())
    Eigen::Index reducedSize = 0;     ///< size of the quotient matrix after the twin reduction
    Eigen::Index twinClasses = 0;     ///< twin classes with at least two vertices
    Eigen::Index twinVectors = 0;     ///< exact eigenvectors they give (sum of class size - 1)
    Eigen::Index tinyBlocks = 0;      ///< small connected pieces diagonalized exactly
    Eigen::Index tinyVertices = 0;
    Eigen::Index engineSize = 0;      ///< vertices left to the iterative engine (0: everything was analytic)
    // filled after the first complete pass of the basis (forward or backward):
    Eigen::Index kept = 0;            ///< eigenvectors found (== n when complete)
    bool complete = false;            ///< kept == n; otherwise the transform is not invertible exactly
    Eigen::Index shortfall = 0;       ///< eigenvalues the inertia count promised but that were not recovered
    Eigen::Index blockFills = 0;      ///< windows that needed the (slower) block fallback for multiplicities
};

}  // namespace gsp

#endif  // LIBGSP_FOURIERINFO_H
