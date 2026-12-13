#include "libgsp/spectral/detail/ShiftFactor.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace gsp::detail {

void ShiftFactor::ensureAnalyzed() {
    if (analyzed_) return;
    ldlt_.analyzePattern(matrix_);
    analyzed_ = true;
}

bool ShiftFactor::factorAt(double s, double* minPivot) {
    ensureAnalyzed();
    SpCol A = matrix_ - s * identity_;
    ldlt_.factorize(A);
    if (ldlt_.info() != Eigen::Success) {
        if (minPivot) *minPivot = 0.0;
        return false;
    }
    const double piv = ldlt_.vectorD().cwiseAbs().minCoeff();
    if (minPivot) *minPivot = piv;
    return piv >= pivots_.singular * radius_;
}

ShiftFactor::Index ShiftFactor::countBelow(double t) {
    for (int tr = 0; tr < 5; ++tr) {
        const double s = t + 1e-9 * std::max(1.0, std::abs(t)) * std::pow(10.0, tr);
        if (factorAt(s)) return ldlt_.negativePivots();
    }
    throw std::runtime_error("SparseGraphFourier: singular shift in the inertia count");
}

double ShiftFactor::symbolicStrictNnz() {
    ensureAnalyzed();
    return ldlt_.symbolicStrictNnz();
}

void ShiftInvertOp::perform_op(const double* xin, double* yout) const {
    using Vec = gsp::densevector_t<double>;
    Eigen::Map<const Vec> x(xin, n_);
    Eigen::Map<Vec> y(yout, n_);
    if (Y_.cols() == 0) {
        y = f_.solve(x);
    } else {
        Vec u = x - Y_ * (Y_.transpose() * x);
        u = f_.solve(u);
        y = u - Y_ * (Y_.transpose() * u);
    }
}

}  // namespace gsp::detail
