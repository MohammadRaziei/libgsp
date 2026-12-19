//
// Implementation of include/libgsp/plotting/AxisSpec.h
//

#include "libgsp/plotting/AxisSpec.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace gsp {

const char* toString(LegendPosition p) {
    switch (p) {
        case LegendPosition::Auto: return "auto";
        case LegendPosition::TopRight: return "top-right";
        case LegendPosition::TopLeft: return "top-left";
        case LegendPosition::BottomRight: return "bottom-right";
        case LegendPosition::BottomLeft: return "bottom-left";
        case LegendPosition::Outside: return "outside";
    }
    return "auto";
}

namespace {

constexpr double kPad = 0.05;  // 5 % padding on automatic sides

Limits resolveDim(const Dim& d, double dmin, double dmax, bool have_data) {
    double lo = d.min ? *d.min : (have_data ? dmin : 0.0);
    double hi = d.max ? *d.max : (have_data ? dmax : 1.0);
    if (!std::isfinite(lo)) lo = 0.0;
    if (!std::isfinite(hi)) hi = lo + 1.0;
    if (lo > hi) std::swap(lo, hi);

    if (d.scale == Scale::Log) {
        // A log axis needs positive limits; repair instead of producing NaN.
        if (hi <= 0.0) { lo = 1.0; hi = 10.0; }
        if (lo <= 0.0) lo = hi * 1e-3;
        if (lo == hi) { lo /= 2.0; hi *= 2.0; }
        const double llo = std::log10(lo), lhi = std::log10(hi);
        const double span = lhi - llo;
        if (!d.min) lo = std::pow(10.0, llo - kPad * span);
        if (!d.max) hi = std::pow(10.0, lhi + kPad * span);
        return {lo, hi};
    }

    if (lo == hi) {
        const double delta = (lo == 0.0) ? 1.0 : std::fabs(lo) * 0.1;
        lo -= delta;
        hi += delta;
    } else {
        const double span = hi - lo;
        if (!d.min) lo -= kPad * span;
        if (!d.max) hi += kPad * span;
    }
    return {lo, hi};
}

void expandCentered(Limits& l, double new_span) {
    const double mid = 0.5 * (l.lo + l.hi);
    l.lo = mid - 0.5 * new_span;
    l.hi = mid + 0.5 * new_span;
}

}  // namespace

ResolvedLimits AxisSpec::resolveLimits(const Bounds& b, double aspect) const {
    const bool have = !b.empty();
    ResolvedLimits r;
    r.x = resolveDim(x, b.xmin, b.xmax, have);
    r.y = resolveDim(y, b.ymin, b.ymax, have);
    r.z = resolveDim(z, b.zmin, b.zmax, have && b.zmin <= b.zmax);

    if (equalAspect && aspect > 0.0 && x.scale == Scale::Linear && y.scale == Scale::Linear) {
        // units per pixel must be equal on both axes: grow the one that is smaller
        const double ux = (r.x.hi - r.x.lo) / aspect;  // per unit of height
        const double uy = (r.y.hi - r.y.lo);
        if (ux > uy) {
            expandCentered(r.y, ux);
        } else {
            expandCentered(r.x, uy * aspect);
        }
    }
    return r;
}

std::vector<double> niceTicks(double lo, double hi, int target) {
    std::vector<double> out;
    if (!std::isfinite(lo) || !std::isfinite(hi) || !(hi > lo) || target < 1) return out;

    const double raw = (hi - lo) / target;
    const double mag = std::pow(10.0, std::floor(std::log10(raw)));
    const double f = raw / mag;
    const double step = (f < 1.5 ? 1.0 : f < 3.0 ? 2.0 : f < 7.0 ? 5.0 : 10.0) * mag;

    const double eps = step * 1e-9;
    const double first = std::ceil((lo - eps) / step);
    for (int i = 0; i <= 200; ++i) {
        const double v = (first + i) * step;
        if (v > hi + eps) break;
        out.push_back(std::fabs(v) < eps ? 0.0 : v);
    }
    return out;
}

std::vector<double> logTicks(double lo, double hi) {
    std::vector<double> out;
    if (!(lo > 0.0) || !(hi > lo) || !std::isfinite(hi)) return out;
    const int k0 = static_cast<int>(std::ceil(std::log10(lo) - 1e-9));
    const int k1 = static_cast<int>(std::floor(std::log10(hi) + 1e-9));
    const bool fine = (k1 - k0) < 2;  // fewer than 3 decades: add 2x and 5x
    for (int k = k0 - (fine ? 1 : 0); k <= k1; ++k) {
        for (double m : {1.0, 2.0, 5.0}) {
            if (m != 1.0 && !fine) break;
            const double v = m * std::pow(10.0, k);
            if (v >= lo * (1 - 1e-9) && v <= hi * (1 + 1e-9)) out.push_back(v);
        }
    }
    return out;
}

std::vector<double> ticksFor(const Dim& d, const Limits& lim) {
    if (!d.ticks.empty()) {
        std::vector<double> out;
        for (double t : d.ticks) {
            if (std::isfinite(t) && t >= lim.lo && t <= lim.hi) out.push_back(t);
        }
        return out;
    }
    return d.scale == Scale::Log ? logTicks(lim.lo, lim.hi) : niceTicks(lim.lo, lim.hi);
}

std::string formatTick(double v) {
    if (!std::isfinite(v)) return "";
    if (std::fabs(v) < 1e-12) return "0";
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.6g", v);
    return buf;
}

}  // namespace gsp
