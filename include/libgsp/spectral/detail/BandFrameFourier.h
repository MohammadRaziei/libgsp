#ifndef LIBGSP_SPECTRAL_BANDFRAMEFOURIER_H
#define LIBGSP_SPECTRAL_BANDFRAMEFOURIER_H
#pragma once

#include "libgsp/utils/Export.h"
#include <functional>

#include "libgsp/spectral/detail/FourierAlgorithmReport.h"
#include "libgsp/spectral/detail/FourierConfig.h"
#include "libgsp/spectral/detail/SpectralTransform.h"

namespace gsp::detail {

/// An invertible tight frame of `bandCount` Chebyshev-filtered band signals g_b(A) x of a symmetric operator A with
/// spectrum inside [lo, hi]; sum_b g_b^2 = 1 (up to the polynomial truncation).  It needs nothing but mat-vecs, so A
/// may be a structured operator that is never formed.  x_hat has bandCount * n entries and no eigenvalues.
class GSP_API BandFrameFourier : public SpectralTransform {
public:
    using MatVec = std::function<void(const Vec&, Vec&)>;
    using RowMat = gsp::densematrix_row;

    /// `matvecNs` is a rough cost of one mat-vec, to decide whether threads pay.  `report` is what the caller already
    /// knows (interval, why the band frame was chosen, ...); the degree and defect are added to it.
    BandFrameFourier(Index n, MatVec mv, double lo, double hi, double matvecNs, const FourierConfig& config, const FourierAlgorithmReport& known);

    Index size() const override { return n_; }
    Index coefficientCount() override { return static_cast<Index>(nb_) * n_; }
    Mat forward(const Mat& X) override;
    Mat backward(const Mat& Xhat) override;
    const Vec& theta() override { return theta_; }
    BasisReport basisReport() const override;
    const FourierAlgorithmReport& report() const { return report_; }

private:
    /// (nb x m) Chebyshev coefficients of the windows
    static Mat coefficients(int nb, int m, double lo, double hi);
    /// sup over the interval of |sum_b p_b^2 - 1| (the defect does not depend on the operator, only on nb and m)
    static double frameDefect(const Mat& C);
    /// smooth 0 -> 1 ramp (Meyer)
    static double ramp(double u);
    /// band window b of nb on [lo, hi] with sum_b g_b^2 = 1 (centres equally spaced)
    static double window(int b, int nb, double lo, double hi, double lam);

    Index n_;
    MatVec mv_;
    double lo_, hi_;
    double matvecNs_;
    int nb_, m_ = 0;
    Mat C_;
    double defect_ = 0.0;  ///< sup_t |sum_b g_b(t)^2 - 1|: bounds the round-trip and Parseval errors (relative to |x|)
    Vec theta_;            ///< always empty: a band frame has no eigenvalues
    FourierAlgorithmReport report_;
};

}  // namespace gsp::detail

#endif  // LIBGSP_SPECTRAL_BANDFRAMEFOURIER_H
