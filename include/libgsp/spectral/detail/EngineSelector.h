#ifndef LIBGSP_SPECTRAL_ENGINESELECTOR_H
#define LIBGSP_SPECTRAL_ENGINESELECTOR_H
#pragma once

#include "libgsp/utils/Export.h"
#include <memory>

#include "libgsp/spectral/detail/FourierConfig.h"
#include "libgsp/spectral/detail/SpectralEngine.h"
#include "libgsp/utils/Types.h"

namespace gsp::detail {

/// Chooses the engine for ONE sparse symmetric matrix: the exact ShiftInvertEngine when its memory rule and time model
/// allow it, the approximate BandEngine otherwise (or when forced by FourierConfig::method).  The chosen engine's
/// info() tells why.
class GSP_API EngineSelector {
public:
    using SpRow = gsp::sparsematrix;

    /// `psd`: is the matrix positive semidefinite (its spectrum starts at 0)?
    EngineSelector(const FourierConfig& config, bool psd) : config_(config), psd_(psd) {}

    /// `M` must be symmetric with at least FourierConfig::minEngineSize rows (throws std::invalid_argument otherwise).
    std::unique_ptr<SpectralEngine> select(SpRow M) const;

private:
    std::unique_ptr<SpectralEngine> bandOn(SpRow M, const FourierInfoData& report) const;

    FourierConfig config_;
    bool psd_;
};

}  // namespace gsp::detail

#endif  // LIBGSP_SPECTRAL_ENGINESELECTOR_H
