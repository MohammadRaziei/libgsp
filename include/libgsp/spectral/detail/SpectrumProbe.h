#ifndef LIBGSP_SPECTRAL_SPECTRUMPROBE_H
#define LIBGSP_SPECTRAL_SPECTRUMPROBE_H
#pragma once

#include "libgsp/utils/Export.h"
#include <cstdint>
#include <functional>
#include <vector>

#include <Eigen/Core>

#include "libgsp/utils/Types.h"

namespace gsp::detail {

/// Cheap, O(n)-memory information about the spectrum of a symmetric operator A, from a few Lanczos runs that need
/// nothing but mat-vecs: bounds of the spectrum and the density of states.  A is a sparse matrix or a structured
/// operator that is never formed.
class GSP_API SpectrumProbe {
public:
    using Vec = gsp::densevector_t<double>;
    using Mat = gsp::densematrix;
    using Index = Eigen::Index;
    using SpRow = gsp::sparsematrix;

    /// y = A x
    using MatVec = std::function<void(const Vec&, Vec&)>;

    struct Interval {
        double lo = 0.0, hi = 0.0;
    };

    SpectrumProbe(MatVec mv, Index n) : mv_(std::move(mv)), n_(n) {}
    /// Probe of a sparse matrix; `M` must outlive the probe.
    explicit SpectrumProbe(const SpRow& M);

    /// max_i sum_j |M_ij|
    static double gershgorin(const SpRow& M);

    /// Upper bound of the spectrum of sign*A: min(`gershgorin`, 30-step Lanczos Ritz maximum + 2%).
    double upperBound(double gershgorin, double sign, std::uint64_t seed) const;

    /// Interval holding the spectrum: [0, hi] when A is positive semidefinite, else [-upper(-A) - 2%, hi].
    Interval interval(double gershgorin, bool psd, std::uint64_t seed) const;

    /// Boundaries of windows holding about p eigenvalues each (equal counts), from a Lanczos-quadrature density of
    /// states (6 Rademacher vectors, 300 steps).  The last one is just above `hi`.
    std::vector<double> equalCountBoundaries(double hi, int p, std::uint64_t seed) const;

private:
    struct Tridiagonal {
        Vec alpha, beta;
        double norm = 0.0;  ///< |x| of the starting vector
    };
    /// m-step Lanczos from x for the operator sign*A; three vectors live, no reorthogonalization.
    Tridiagonal lanczos(double sign, const Vec& x, int m) const;
    /// piecewise-linear interpolation, clamped at the ends (numpy.interp for increasing xs)
    static double interpolate(double x, const Vec& xs, const Vec& ys);

    MatVec mv_;
    Index n_;
};

}  // namespace gsp::detail

#endif  // LIBGSP_SPECTRAL_SPECTRUMPROBE_H
