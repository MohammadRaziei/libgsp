//
// Colormaps: t in [0, 1] -> Color.  Used by GraphPlot::setColormap, in the manner of gsp::layout:
//     plot.setColormap(gsp::colormap::Jet().setReversed(true).setLevels(8));
// A colormap of your own derives from Adjustable<Yours> and implements sample().
//

#ifndef LIBGSP_PLOTTING_COLORMAP_H
#define LIBGSP_PLOTTING_COLORMAP_H
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

#include "libgsp/utils/Color.h"

namespace gsp::colormap {

class Colormap {
public:
    virtual ~Colormap() = default;

    /// Color at t.  t is clamped to [0, 1]; a non-finite t counts as 0.
    [[nodiscard]] Color at(double t) const {
        t = std::isfinite(t) ? std::clamp(t, 0.0, 1.0) : 0.0;
        if (levels_ > 0) t = std::min(std::floor(t * levels_), levels_ - 1.0) / (levels_ - 1.0);
        return sample(reversed_ ? 1.0 - t : t);
    }

    [[nodiscard]] int levels() const { return levels_; }

protected:
    [[nodiscard]] virtual Color sample(double t) const = 0;  // t is in [0, 1]

    static Color rgb(double r, double g, double b) {
        auto q = [](double v) { return static_cast<uint8_t>(std::lround(std::clamp(v, 0.0, 1.0) * 255.0)); };
        return Color(q(r), q(g), q(b));
    }

    /// Linear interpolation between evenly spaced colours (at least two).
    static Color blend(const std::vector<Color>& stops, double t) {
        const double pos = t * static_cast<double>(stops.size() - 1);
        const std::size_t i = std::min(static_cast<std::size_t>(pos), stops.size() - 2);
        const double f = pos - static_cast<double>(i);
        const Color &a = stops[i], &b = stops[i + 1];
        auto mix = [f](int x, int y) { return (x + (y - x) * f) / 255.0; };
        return rgb(mix(a.r(), b.r()), mix(a.g(), b.g()), mix(a.b(), b.b()));
    }

    bool reversed_ = false;
    int levels_ = 0;  // 0 => continuous
};

/// The settings every colormap shares; they return the concrete class.
template <class Derived>
class Adjustable : public Colormap {
public:
    Derived& setReversed(bool on) {
        reversed_ = on;
        return static_cast<Derived&>(*this);
    }

    /// Number of flat colour steps (at least 2), or 0 for a continuous map.
    Derived& setLevels(int levels) {
        if (levels != 0 && levels < 2) throw std::invalid_argument("Colormap::setLevels: 0 or at least 2.");
        levels_ = levels;
        return static_cast<Derived&>(*this);
    }
};

/// Blue - light grey - red.  The default for signals.
class Coolwarm final : public Adjustable<Coolwarm> {
    Color sample(double t) const override { return blend({{59, 76, 192}, {221, 221, 221}, {180, 4, 38}}, t); }
};

/// The default for node color channels.
class Viridis final : public Adjustable<Viridis> {
    Color sample(double t) const override {
        return blend({{68, 1, 84}, {59, 82, 139}, {33, 145, 140}, {94, 201, 98}, {253, 231, 37}}, t);
    }
};

/// MATLAB's jet.
class Jet final : public Adjustable<Jet> {
    Color sample(double t) const override {
        auto channel = [t](double center) { return 1.5 - std::fabs(4.0 * t - center); };
        return rgb(channel(3), channel(2), channel(1));
    }
};

/// MATLAB's hot: black - red - yellow - white.
class Hot final : public Adjustable<Hot> {
    Color sample(double t) const override { return rgb(t * 8 / 3, t * 8 / 3 - 1, t * 4 - 3); }
};

class Gray final : public Adjustable<Gray> {
    Color sample(double t) const override { return rgb(t, t, t); }
};

/// MATLAB's cool: cyan - magenta.
class Cool final : public Adjustable<Cool> {
    Color sample(double t) const override { return rgb(t, 1.0 - t, 1.0); }
};

/// Evenly spaced colours of your choice, interpolated linearly.
class Custom final : public Adjustable<Custom> {
public:
    explicit Custom(std::vector<Color> stops) : stops_(std::move(stops)) {
        if (stops_.size() < 2) throw std::invalid_argument("Custom colormap: at least two colors are needed.");
    }

private:
    Color sample(double t) const override { return blend(stops_, t); }
    std::vector<Color> stops_;
};

}  // namespace gsp::colormap

#endif  // LIBGSP_PLOTTING_COLORMAP_H
