// What choosing and preparing an algorithm found out. Internal: the public face is the getters of SparseGraphFourier.
#ifndef LIBGSP_SPECTRAL_FOURIERALGORITHMREPORT_H
#define LIBGSP_SPECTRAL_FOURIERALGORITHMREPORT_H
#pragma once

#include <Eigen/Core>
#include <string>

#include "libgsp/spectral/SpectralTypes.h"

namespace gsp::detail {

struct SpectrumBounds {
    bool psd = false;
    double lo = 0.0, hi = 0.0;  ///< interval used for the spectrum
};

/// The probes of the exact algorithm (kept when it is refused: they are why).
struct ShiftInvertStats {
    double fillPerVertex = -1.0;  ///< (nnz(L)+nnz(U)) / n of the factor; just above fillLimit when counting stopped there; -1 if not probed
    double fillLimit = 0.0;
    double modelHours = 0.0;      ///< estimated single-core hours of one pass
    int windowSize = 0;
    Eigen::Index windows = 0;
};

struct BandStats {
    int degree = 0;       ///< Chebyshev degree
    double defect = 0.0;  ///< sup |sum g_b^2 - 1|: the guaranteed round-trip error
};

struct FourierAlgorithmReport {
    FourierMethod method = FourierMethod::Auto;
    std::string reason;
    SpectrumBounds spectrum;
    ShiftInvertStats shiftInvert;
    BandStats band;
};

}  // namespace gsp::detail

#endif  // LIBGSP_SPECTRAL_FOURIERALGORITHMREPORT_H
