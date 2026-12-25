//
// Interval [lmin, lmax] holding the spectrum of a symmetric matrix (laplacian, weights, ...).
//
// Memory: a few vectors of length n, O(n).  Time: two 30-step Lanczos runs, O(30 (n + E)).
//     n = order of the matrix (number of nodes), E = number of edges (nnz = O(n + E)).
//

#ifndef LIBGSP_SPECTRAL_SPECTRALINTERVAL_H
#define LIBGSP_SPECTRAL_SPECTRALINTERVAL_H
#pragma once

#include <cstdint>
#include <stdexcept>

#include "libgsp/spectral/detail/SpectrumProbe.h"
#include "libgsp/utils/Types.h"

namespace gsp::spectral {

struct SpectralInterval {
    double lmin = 0.0;
    double lmax = 0.0;
};

/// Each end is min(Gershgorin bound, Lanczos extreme + 2%), lmin widened by 2% of the range when negative.
/// An lmin within rounding of 0 (a positive semidefinite matrix) is returned as exactly 0.
/// The Lanczos part is an estimate, not a proven bound.
inline SpectralInterval estimateSpectrum(const gsp::sparsematrix& s, std::uint64_t seed = 0) {
    if (s.rows() != s.cols()) throw std::invalid_argument("estimateSpectrum: the matrix must be square.");
    const double bound = gsp::detail::SpectrumProbe::gershgorin(s);
    if (bound == 0.0) return {};  // empty or zero matrix

    const gsp::detail::SpectrumProbe probe(s);
    SpectralInterval out;
    out.lmax = probe.upperBound(bound, 1.0, seed);
    out.lmin = -probe.upperBound(bound, -1.0, seed);
    if (out.lmin >= -1e-6 * bound)
        out.lmin = 0.0;
    else
        out.lmin -= 0.02 * (out.lmax - out.lmin);
    return out;
}

}  // namespace gsp::spectral

#endif  // LIBGSP_SPECTRAL_SPECTRALINTERVAL_H
