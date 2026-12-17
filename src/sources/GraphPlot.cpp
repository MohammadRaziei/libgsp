//
// Implementation of include/libgsp/plotting/GraphPlot.h
//

#include "libgsp/plotting/GraphPlot.h"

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

std::string hex(Rgb c) {
    auto q = [](double v) { return static_cast<int>(std::lround(std::max(0.0, std::min(1.0, v)) * 255.0)); };
    char buf[16];
    std::snprintf(buf, sizeof buf, "#%02x%02x%02x", q(c.r), q(c.g), q(c.b));
    return buf;
}

template <size_t N>
std::string interpolate(const Rgb (&stops)[N], double t) {
    if (!std::isfinite(t)) t = 0.0;
    t = std::max(0.0, std::min(1.0, t));
    const double pos = t * (N - 1);
    const size_t i = std::min<size_t>(static_cast<size_t>(pos), N - 2);
    const double f = pos - static_cast<double>(i);
    const Rgb &a = stops[i], &b = stops[i + 1];
    return hex({a.r + (b.r - a.r) * f, a.g + (b.g - a.g) * f, a.b + (b.b - a.b) * f});
}

std::string fmtValue(double v) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.4g", v);
    return buf;
}

}  // namespace

std::string viridis(double t) {
    static const Rgb stops[] = {{0.267, 0.005, 0.329}, {0.230, 0.322, 0.546}, {0.128, 0.567, 0.551},
                                {0.369, 0.789, 0.383}, {0.993, 0.906, 0.144}};
    return interpolate(stops, t);
}

std::string coolwarm(double t) {
    static const Rgb stops[] = {{0.230, 0.299, 0.754}, {0.865, 0.865, 0.865}, {0.706, 0.016, 0.150}};
    return interpolate(stops, t);
}

// ---------------------------------------------------------------------------
GraphPlot::GraphPlot(const BaseGraph& graph) {
    const uint32_t n = graph.numNodes();

    // coordinates: fall back to a circle when the graph has none
    const auto& cm = graph.coords();
    _coords.resize(n);
    const bool have_coords = static_cast<uint32_t>(cm.rows()) == n;
    const double two_pi = 6.283185307179586;
    for (uint32_t i = 0; i < n; ++i) {
        if (have_coords) {
            _coords[i] = {cm(i, 0), cm(i, 1), cm(i, 2)};
        } else {
            _coords[i] = {std::cos(two_pi * i / std::max<uint32_t>(n, 1)), std::sin(two_pi * i / std::max<uint32_t>(n, 1)), 0.0};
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
        seg.color = "var(--gsp-c7)";
        seg.width = 1.0;
        out.emplace_back(std::move(seg));
    }

    const bool has_signal = !_signal.empty();
    double lo = 0.0, hi = 0.0;
    if (has_signal) {
        lo = std::numeric_limits<double>::infinity();
        hi = -lo;
        for (double v : _signal) {
            if (!std::isfinite(v)) continue;
            lo = std::min(lo, v);
            hi = std::max(hi, v);
        }
        if (!(lo <= hi)) { lo = 0.0; hi = 0.0; }
    }

    for (uint32_t i = 0; i < _coords.size(); ++i) {
        const double v = has_signal ? _signal[i] : 0.0;
        const std::string name = i < _names.size() ? _names[i] : std::string();

        prim::Point p;
        p.x = _coords[i][0]; p.y = _coords[i][1]; p.z = _coords[i][2];
        if (has_signal && std::isfinite(v)) {
            const double t = hi > lo ? (v - lo) / (hi - lo) : 0.5;
            p.color = _colormap ? _colormap(t) : viridis(t);
        }
        if (_tooltip) {
            p.label = _tooltip(i, v, name);
        } else {
            p.label = (name.empty() ? "node " + std::to_string(i) : name) + (has_signal ? ": " + fmtValue(v) : std::string());
        }
        const std::string color = p.color;
        out.emplace_back(std::move(p));

        if (has_signal && _show_stems && std::isfinite(v)) {
            prim::Stem st;
            st.x = _coords[i][0]; st.y = _coords[i][1];
            st.base = _coords[i][2];
            st.z = _coords[i][2] + v * _signal_scale;
            st.on_z = true;
            st.color = color;
            out.emplace_back(std::move(st));
        }
    }
    return out;
}

}  // namespace gsp
