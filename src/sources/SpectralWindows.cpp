#include "libgsp/spectral/detail/SpectralWindows.h"

#include <algorithm>
#include <limits>

namespace gsp::detail {

SpectralWindows::SpectralWindows(const std::vector<double>& inner, double lo, double hi, double pad) : pad_(pad) {
    std::vector<double> b;
    b.push_back(lo - 1e-9);
    b.insert(b.end(), inner.begin(), inner.end());
    std::sort(b.begin(), b.end());
    b.erase(std::unique(b.begin(), b.end()), b.end());
    for (double v : b)
        if (v >= lo - 1e-9) bounds_.push_back(v);
    {
        const double minW = 1e-6 * std::max(hi - lo, 1e-12);
        std::vector<double> merged;
        for (size_t q = 0; q < bounds_.size(); ++q) {
            const bool last = (q + 1 == bounds_.size());
            if (merged.empty() || bounds_[q] - merged.back() >= minW) merged.push_back(bounds_[q]);
            else if (last) merged.back() = bounds_[q];
        }
        if (merged.size() >= 2) bounds_ = std::move(merged);
    }
    const size_t W = count();
    paddedLow_.assign(W, 0.0);
    minPaddedLowFrom_.assign(W, 0.0);
    for (size_t i = 0; i < W; ++i) paddedLow_[i] = bounds_[i] - pad_ * (bounds_[i + 1] - bounds_[i]);
    double run = std::numeric_limits<double>::infinity();
    for (size_t i = W; i-- > 0;) {
        run = std::min(run, paddedLow_[i]);
        minPaddedLowFrom_[i] = run;
    }
}

SpectralWindows::Range SpectralWindows::padded(std::size_t i) const {
    const double a = bounds_[i], b = bounds_[i + 1], w = b - a;
    return Range{a - pad_ * w, b + pad_ * w};
}

}  // namespace gsp::detail
