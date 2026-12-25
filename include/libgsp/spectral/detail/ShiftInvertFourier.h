#ifndef LIBGSP_SPECTRAL_SHIFTINVERTFOURIER_H
#define LIBGSP_SPECTRAL_SHIFTINVERTFOURIER_H
#pragma once

#include "libgsp/utils/Export.h"
#include <memory>
#include <vector>

#include "libgsp/spectral/detail/ShiftFactor.h"
#include "libgsp/spectral/detail/FourierAlgorithmReport.h"
#include "libgsp/spectral/detail/FourierConfig.h"
#include "libgsp/spectral/detail/SpectralTransform.h"
#include "libgsp/spectral/detail/SpectralWindows.h"
#include "libgsp/spectral/detail/SpectrumProbe.h"
#include "libgsp/utils/Random.h"

namespace gsp::detail {

/// The exact algorithm: an orthonormal eigenbasis of ONE sparse symmetric matrix, built window by window (sparse LDL^T of
/// M - sigma I, Lanczos in shift-invert mode, the number of eigenvalues of each window certified by Sylvester's law of
/// inertia) and regenerated deterministically on every pass, so it is never stored.
///
/// A new algorithm only knows the matrix: decide() probes whether the method is affordable (memory rule on the factor
/// fill, memory rule on the window sizes, a time model measured on pilot windows) and says so.  FourierAlgorithmSelector uses it
/// to choose between this algorithm and BandFrameFourier; an algorithm for which decide() answered Band must not be transformed.
class GSP_API ShiftInvertFourier : public SpectralTransform {
public:
    using Method = FourierMethod;
    using SpRow = gsp::sparsematrix;
    using SpCol = gsp::sparsematrix_col;
    using Interval = SpectrumProbe::Interval;

    /// Constants of the Lanczos runs inside one window.
    struct GSP_API Lanczos {
        /// restarts per call; a smaller cap loses eigenvectors of windows with a dense spectrum
        int maxRestarts = 1000;
        /// basis size ncv = basisScale * k + basisExtra (measured: 1.25k..2k changes neither peak memory nor time much)
        double basisScale = 2.0;
        int basisExtra = 1;

        /// ncv for k wanted eigenpairs of an n x n matrix (Spectra needs k < ncv <= n)
        Index basisSize(Index k, Index n) const;
    };

    /// `M` is symmetric with at least FourierConfig::minIterativeSize rows; `spectrum` bounds its eigenvalues.
    ShiftInvertFourier(SpRow M, const FourierConfig& config, bool psd, const Interval& spectrum);
    // not copyable; said explicitly because MSVC defines every special member of an exported class
    ShiftInvertFourier(const ShiftInvertFourier&) = delete;
    ShiftInvertFourier& operator=(const ShiftInvertFourier&) = delete;

    /// Probe the method.  Fills report() (reason, fill, windows, time model) and returns ShiftInvert if this algorithm can
    /// do the job, Band if the band frame should be used instead.  Throws only when ShiftInvert was forced and fails.
    Method decide();

    /// Gives the matrix back (to build a band frame on it after decide() said Band).
    SpRow releaseMatrix() { return std::move(M_); }

    Index size() const override { return n_; }
    Index coefficientCount() override { return basisDone_ ? theta_.size() : n_; }
    Mat forward(const Mat& X) override;
    Mat backward(const Mat& Xhat) override;
    const Vec& theta() override;
    BasisReport basisReport() const override;
    const FourierAlgorithmReport& report() const { return report_; }

private:
    /// eigenpairs of a window before the cleanup chain
    struct RawWindow {
        Mat Y;
        Vec th, res;
        Index expected = 0;
        bool block = false;
    };

    ShiftFactor& factor(size_t k);
    void ensureWindows();
    Index windowCount(ShiftFactor& f, size_t i);
    bool countAllWindows(ShiftFactor& f, double stopAbove);
    std::vector<size_t> pilotPicks() const;
    bool fillWithinCap(double cap) const;
    Method probe();
    void blockFill(ShiftFactor& f, const Mat& Y, double wlo, double whi, Index need, DeterministicRandom& rng, Mat& Yb, Vec& tb);
    RawWindow rawWindow(size_t i, ShiftFactor& f);
    void canonicalClusters(Mat& Y, Vec& th, double delta);
    template <class F>
    void pass(F&& f);

    FourierConfig config_;
    FourierAlgorithmReport report_;
    Index n_ = 0;
    SpRow M_;   // row-major (mat-vecs)
    SpCol Mc_;  // same matrix, column-major, with the full diagonal stored (LDL^T)
    SpCol I_;   // identity
    Interval spectrum_;
    double specNorm_ = 1.0;

    // accuracy of the exact algorithm, derived from FourierConfig::tolerance (defaults: 1e-6, 1e-5, 1e-4).  The basis is
    // always orthonormalized, so the round trip stays exact; these only decide how well each vector solves M v = theta v.
    double eigTol_ = 1e-6;       // Lanczos convergence (Spectra)
    double acceptTol_ = 1e-5;    // a Ritz pair is accepted only with a true residual below this (relative to the spectral radius)
    double residualTol_ = 1e-4;  // cleanup: vectors with a larger residual (relative to the spectral radius) are dropped

    Lanczos lanczos_;
    ShiftFactor::Pivots pivots_;
    double windowPad_ = 0.1;  // each window is solved on [a - pad*w, b + pad*w)

    int windowSize_ = 16;  // eigenvalues per window
    std::unique_ptr<SpectralWindows> windows_;
    std::vector<Index> expectedCount_;  // eigenvalues of each window, counted once by Sylvester's law of inertia (-1: not yet)
    Index maxExpected_ = 0;
    std::vector<std::unique_ptr<ShiftFactor>> factors_;
    Vec signRef_;
    Vec theta_;
    bool basisDone_ = false;
    Index kept_ = 0, shortfall_ = 0, blockFills_ = 0;  ///< found by the first pass
};

}  // namespace gsp::detail

#endif  // LIBGSP_SPECTRAL_SHIFTINVERTFOURIER_H
