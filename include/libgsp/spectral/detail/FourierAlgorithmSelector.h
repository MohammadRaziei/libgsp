#ifndef LIBGSP_SPECTRAL_FOURIERALGORITHMSELECTOR_H
#define LIBGSP_SPECTRAL_FOURIERALGORITHMSELECTOR_H
#pragma once

#include "libgsp/utils/Export.h"
#include <memory>

#include "libgsp/spectral/detail/FourierConfig.h"
#include "libgsp/spectral/detail/FourierAlgorithmReport.h"
#include "libgsp/spectral/detail/SpectralTransform.h"
#include "libgsp/utils/Types.h"

namespace gsp::detail {

/// Chooses the algorithm for ONE sparse symmetric matrix: the exact ShiftInvertFourier when its memory rule and time model
/// allow it, the approximate BandFrameFourier otherwise (or when forced by FourierConfig::method).  The returned
/// report tells why.
class GSP_API FourierAlgorithmSelector {
public:
    using SpRow = gsp::sparsematrix;

    /// `psd`: is the matrix positive semidefinite (its spectrum starts at 0)?
    FourierAlgorithmSelector(const FourierConfig& config, bool psd) : config_(config), psd_(psd) {}

    struct Choice {
        std::unique_ptr<SpectralTransform> transform;
        FourierAlgorithmReport report;  ///< what was chosen, and why
    };

    /// `M` must be symmetric with at least FourierConfig::minIterativeSize rows (throws std::invalid_argument otherwise).
    Choice select(SpRow M) const;

private:
    Choice bandOn(SpRow M, const FourierAlgorithmReport& report) const;

    FourierConfig config_;
    bool psd_;
};

}  // namespace gsp::detail

#endif  // LIBGSP_SPECTRAL_FOURIERALGORITHMSELECTOR_H
