#ifndef LIBGSP_SPECTRAL_SPECTRALENGINE_H
#define LIBGSP_SPECTRAL_SPECTRALENGINE_H
#pragma once

#include "libgsp/spectral/detail/EngineReport.h"
#include "libgsp/spectral/detail/FourierConfig.h"
#include "libgsp/spectral/detail/SpectralTransform.h"

namespace gsp::detail {

/// An iterative transform of ONE sparse symmetric matrix (or operator): the exact ShiftInvertEngine or the
/// approximate BandEngine.  The method is a strategy chosen by EngineSelector, not a flag inside one class.
class SpectralEngine : public SpectralTransform {
public:
    /// What the engine knows about the spectrum and about why it was chosen.
    virtual const EngineReport& report() const = 0;
};

}  // namespace gsp::detail

#endif  // LIBGSP_SPECTRAL_SPECTRALENGINE_H
