//
// Implementation of include/libgsp/plotting/GraphPlot.h
//

#include "libgsp/plotting/GraphPlot.h"
#include "libgsp/layout/Layout.h"
#include "Scene.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <set>
#include <stdexcept>

#include "libgsp/BaseGraph.h"
#include "libgsp/Signal.h"

namespace gsp {

namespace {

struct Rgb { double r, g, b; };

Color toColor(Rgb c) {
    auto q = [](double v) { return static_cast<uint8_t>(std::lround(std::max(0.0, std::min(1.0, v)) * 255.0)); };
    return Color(q(c.r), q(c.g), q(c.b));
}

template <size_t N>
Color interpolate(const Rgb (&stops)[N], double t) {
    if (!std::isfinite(t)) t = 0.0;
    t = std::max(0.0, std::min(1.0, t));
    const double pos = t * (N - 1);
    const size_t i = std::min<size_t>(static_cast<size_t>(pos), N - 2);
    const double f = pos - static_cast<double>(i);
    const Rgb &a = stops[i], &b = stops[i + 1];
    return toColor({a.r + (b.r - a.r) * f, a.g + (b.g - a.g) * f, a.b + (b.b - a.b) * f});
}

std::string fmtValue(double v) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.4g", v);
    return buf;
}

}  // namespace

Color viridis(double t) {
    static const Rgb stops[] = {{0.267, 0.005, 0.329}, {0.230, 0.322, 0.546}, {0.128, 0.567, 0.551},
                                {0.369, 0.789, 0.383}, {0.993, 0.906, 0.144}};
    return interpolate(stops, t);
}

Color coolwarm(double t) {
    static const Rgb stops[] = {{0.230, 0.299, 0.754}, {0.865, 0.865, 0.865}, {0.706, 0.016, 0.150}};
    return interpolate(stops, t);
}

// ---------------------------------------------------------------------------
GraphPlot::GraphPlot(const BaseGraph& graph) {
    const uint32_t n = graph.numNodes();

    // coordinates: a graph without them gets a spring layout, or a circle when it is too big for that
    const auto& cm = graph.coords();
    _coords.resize(n);
    const bool have_coords = static_cast<uint32_t>(cm.rows()) == n;
    Eigen::MatrixXd laid_out;
    if (!have_coords && n > 0) {
        constexpr uint32_t kMaxSpringNodes = 3000;  // the spring layout costs O(n^2) per iteration
        laid_out = n <= kMaxSpringNodes ? layout::Spring().setDim(2).compute(graph) : layout::Circular().setDim(2).compute(n, {});
    }
    for (uint32_t i = 0; i < n; ++i) {
        if (have_coords) {
            _coords[i] = {cm(i, 0), cm(i, 1), cm(i, 2)};
        } else {
            _coords[i] = {laid_out(i, 0), laid_out(i, 1), laid_out(i, 2)};
        }
    }
    _names = graph.names();

    // edges: drop self loops, out-of-range ends, and the mirrored copy of undirected edges
    const bool directed = graph.isDirected();
    std::set<std::pair<uint32_t, uint32_t>> seen;
    for (const auto& e : graph.edges()) {
        const uint32_t s = e.source(), t = e.target();
        if (s == t || s >= n || t >= n) continue;
        const auto key = directed ? std::make_pair(s, t) : std::make_pair(std::min(s, t), std::max(s, t));
        if (!seen.insert(key).second) continue;
        _edges.emplace_back(s, t, e.weight());
    }
}

GraphPlot::GraphPlot(const BaseGraph& graph, const Signal<double>& signal) : GraphPlot(graph) {
    if (signal.size() != graph.numNodes()) {
        throw std::invalid_argument("GraphPlot: signal size does not match the number of nodes");
    }
    _signal.resize(signal.size());
    for (uint32_t i = 0; i < signal.size(); ++i) _signal[i] = signal[i];
}

GraphPlot& GraphPlot::setSignal(const std::vector<double>& values) {
    if (values.size() != _coords.size()) {
        throw std::invalid_argument("GraphPlot::setSignal: size does not match the number of nodes");
    }
    mutate([&] { _signal = values; });
    return *this;
}

GraphPlot& GraphPlot::clearSignal() {
    mutate([&] { _signal.clear(); });
    return *this;
}

GraphPlot& GraphPlot::setSignalScale(double scale) {
    mutate([&] { _signal_scale = scale; });
    return *this;
}

GraphPlot& GraphPlot::setSignalStyle(SignalStyle style) {
    mutate([&] { _style = style; });
    return *this;
}

GraphPlot& GraphPlot::setStemDirection(double x, double y, double z) {
    mutate([&] { _stem_dir = {x, y, z}; });
    return *this;
}

std::optional<Colorbar> GraphPlot::computeColorbar() const {
    double max = 0;
    for (double v : _signal)
        if (std::isfinite(v)) max = std::max(max, std::fabs(v));
    std::array<double, 3> n{};
    const bool planar = scene::planeNormal(_coords, n);
    const bool colored = _style == SignalStyle::Color || _style == SignalStyle::Both || _style == SignalStyle::Auto;
    (void)planar;
    if (_signal.empty() || max == 0 || !colored) return std::nullopt;
    Colorbar c;
    c.max = max;
    for (int i = 0; i < 24; ++i) {
        const double t = i / 23.0;
        c.stops.push_back(_colormap ? _colormap(t) : coolwarm(t));
    }
    return c;
}

GraphPlot& GraphPlot::setShowStems(bool on) {
    mutate([&] { _show_stems = on; });
    return *this;
}

GraphPlot& GraphPlot::setColormap(ColorStrategy f) {
    mutate([&] { _colormap = std::move(f); });
    return *this;
}

GraphPlot& GraphPlot::setTooltip(TooltipStrategy f) {
    mutate([&] { _tooltip = std::move(f); });
    return *this;
}

size_t GraphPlot::numNodes() const { return _coords.size(); }
size_t GraphPlot::numEdges() const { return _edges.size(); }

std::vector<Primitive> GraphPlot::computePrimitives() const {
    std::vector<Primitive> out;
    out.reserve(_edges.size() + _coords.size() * 2);

    for (const auto& [s, t, w] : _edges) {
        (void)w;
        prim::Segment seg;
        seg.x0 = _coords[s][0]; seg.y0 = _coords[s][1]; seg.z0 = _coords[s][2];
        seg.x1 = _coords[t][0]; seg.y1 = _coords[t][1]; seg.z1 = _coords[t][2];
        // color left unset: the layer's color decides (renderers draw graph edges in the theme's edge color)
        seg.width = 2.0;
        out.emplace_back(std::move(seg));
    }

    const bool has_signal = !_signal.empty();
    double max = 0.0;  // largest magnitude: zero maps to the middle of the colormap
    for (double v : _signal)
        if (std::isfinite(v)) max = std::max(max, std::fabs(v));

    std::array<double, 3> normal{0, 0, 1};
    const bool planar = scene::planeNormal(_coords, normal);
    const SignalStyle style = _style != SignalStyle::Auto ? _style : planar ? SignalStyle::Stem : SignalStyle::Color;
    const bool colored = style == SignalStyle::Color || style == SignalStyle::Both;
    const bool stems = _show_stems && (style == SignalStyle::Stem || style == SignalStyle::Both);

    std::array<double, 3> dir = _stem_dir;
    if (dir[0] == 0 && dir[1] == 0 && dir[2] == 0) dir = planar ? normal : std::array<double, 3>{0, 0, 1};

    double extent = 0.0;
    for (int k = 0; k < 3 && !_coords.empty(); ++k) {
        double lo = _coords[0][k], hi = lo;
        for (const auto& c : _coords) { lo = std::min(lo, c[k]); hi = std::max(hi, c[k]); }
        extent = std::max(extent, hi - lo);
    }
    const double scale = _signal_scale != 0 ? _signal_scale : max > 0 ? 0.25 * (extent > 0 ? extent : 1.0) / max : 1.0;

    // large graphs get small nodes and no text
    const size_t n = _coords.size();
    const bool labelled = n <= 50;
    const double radius = n <= 20 ? 16.0 : std::max(3.0, 16.0 * std::sqrt(20.0 / static_cast<double>(n)));

    for (uint32_t i = 0; i < _coords.size(); ++i) {
        const double v = has_signal ? _signal[i] : 0.0;
        const std::string name = i < _names.size() ? _names[i] : std::string();

        prim::Point p;
        p.x = _coords[i][0]; p.y = _coords[i][1]; p.z = _coords[i][2];
        if (has_signal && style != SignalStyle::None && std::isfinite(v)) {
            const double t = max > 0 ? 0.5 + 0.5 * v / max : 0.5;
            p.tint = _colormap ? _colormap(t) : coolwarm(t);
        }
        p.color = colored && p.tint ? *p.tint : Color(0x22, 0xb8, 0xd6);
        p.size = radius;
        if (_tooltip) {
            p.label = _tooltip(i, v, name);
        } else {
            p.label = (name.empty() ? "node " + std::to_string(i) : name) + (has_signal ? ": " + fmtValue(v) : std::string());
        }
        if (labelled) p.text = name.empty() ? "v" + std::to_string(i) : name;
        out.emplace_back(std::move(p));

        if (has_signal && stems && std::isfinite(v)) {
            prim::Stem st;
            st.x = _coords[i][0]; st.y = _coords[i][1];
            st.base = _coords[i][2];
            st.z = _coords[i][2] + v * scale;
            st.dx = dir[0]; st.dy = dir[1]; st.dz = dir[2];
            st.on_z = true;
            st.color = Color(0xef, 0x44, 0x44);
            st.width = 3.0;
            st.offset = radius;
            if (labelled) st.label = fmtValue(v);
            out.emplace_back(std::move(st));
        }
    }
    return out;
}

}  // namespace gsp
