#ifndef LIBGSP_SPECTRAL_SPECTRALWINDOWS_H
#define LIBGSP_SPECTRAL_SPECTRALWINDOWS_H
#pragma once

#include "libgsp/utils/Export.h"
#include <cstddef>
#include <vector>

namespace gsp::detail {

/// The spectrum [lo, hi] cut into consecutive windows [a_i, b_i).  Each window is solved on a slightly larger
/// interval [a_i - pad * w_i, b_i + pad * w_i), w_i = b_i - a_i, so that eigenvalues near a boundary are found by
/// the window that holds them with room to spare.
class GSP_API SpectralWindows {
public:
    /// The padded interval of one window.
    struct Range {
        double lo = 0.0, hi = 0.0;
    };

    /// `inner` are the boundaries between windows (from the density of states).  Boundaries can pile up on one heavily
    /// repeated eigenvalue (tori, hypercubes, stars...) and leave windows of zero width, in which no shift keeps
    /// clear of that eigenvalue: any window narrower than a millionth of the spectrum is merged into its neighbour
    /// (the last boundary is always kept).
    SpectralWindows(const std::vector<double>& inner, double lo, double hi, double pad);

    std::size_t count() const { return bounds_.size() - 1; }

    /// [a_i - pad * w_i, b_i + pad * w_i)
    Range padded(std::size_t i) const;

    /// Lower end of the padded interval of window i.
    double paddedLow(std::size_t i) const { return paddedLow_[i]; }

    /// Minimum of paddedLow over window i and all LATER windows (paddedLow itself is not monotone).
    double minPaddedLowFrom(std::size_t i) const { return minPaddedLowFrom_[i]; }

private:
    double pad_;
    std::vector<double> bounds_;
    std::vector<double> paddedLow_, minPaddedLowFrom_;
};

}  // namespace gsp::detail

#endif  // LIBGSP_SPECTRAL_SPECTRALWINDOWS_H
