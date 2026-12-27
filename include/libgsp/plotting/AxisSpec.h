//
// AxisSpec: everything that describes a coordinate system independent of the backend.
//

#ifndef LIBGSP_PLOTTING_AXISSPEC_H
#define LIBGSP_PLOTTING_AXISSPEC_H
#pragma once

#include "libgsp/utils/Export.h"
#include <optional>
#include <string>
#include <vector>

#include "libgsp/plotting/Types.h"

namespace gsp {

enum class Scale { Linear, Log };

// Where the legend goes; Auto = the corner with the least overlap with the data.
enum class LegendPosition { Auto, TopRight, TopLeft, BottomRight, BottomLeft, Outside };

GSP_API const char* toString(LegendPosition p);

struct Limits {
    double lo = 0.0;
    double hi = 1.0;
};

// One dimension (x, y or z). min/max set => fixed limit; unset => taken from the data (with padding).
struct Dim {
    std::string label;
    std::optional<double> min;
    std::optional<double> max;
    std::vector<double> ticks;  // empty => automatic
    Scale scale = Scale::Linear;
};

struct ResolvedLimits {
    Limits x, y, z;
};

struct GSP_API AxisSpec {
    std::string title;
    bool grid = true;
    bool frame = true;  // border, ticks and tick labels
    bool equalAspect = false;
    Theme theme = Theme::Auto;
    std::optional<bool> toolbar;  // rotate/zoom/save buttons; unset = shown by the interactive views, hidden by the static ones
    bool legend = true;  // one entry per plot; clicking an entry shows/hides that plot
    LegendPosition legendPosition = LegendPosition::Auto;
    std::optional<double> zoom;                // camera zoom, 0.25..8 (1 = the whole graph), graph axes only
    std::optional<double> azimuth, elevation;  // camera in degrees (elevation 90 = top view), graph axes only
    Dim x, y, z;

    // Union of all layers' bounds -> concrete limits. Never returns NaN or an empty range.
    // `aspect` is (plot area width / height) in px; only used when equalAspect is set (0 = unknown).
    ResolvedLimits resolveLimits(const Bounds& b, double aspect = 0.0) const;
};

// "Nice" tick positions (1, 2, 5 x 10^k) inside [lo, hi]. Empty if the range is degenerate.
GSP_API std::vector<double> niceTicks(double lo, double hi, int target = 6);
// 10^k (and 2x / 5x when there are fewer than 3 decades) inside [lo, hi]; lo must be > 0.
GSP_API std::vector<double> logTicks(double lo, double hi);
// Explicit ticks of `d` that lie inside `lim`, or automatic ticks for its scale.
GSP_API std::vector<double> ticksFor(const Dim& d, const Limits& lim);
GSP_API std::string formatTick(double v);

}  // namespace gsp

#endif  // LIBGSP_PLOTTING_AXISSPEC_H
