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
#include "libgsp/utils/Logging.h"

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

namespace {

namespace {
// non-finite values have no stem and no colour; say so instead of dropping them silently
void warnNonFinite(const std::vector<double>& values) {
    const auto bad = std::count_if(values.begin(), values.end(), [](double v) { return !std::isfinite(v); });
    if (bad > 0) {
        GSP_LOG(gsp::logging::getLogger("GraphPlot"), warning)
            << bad << " of " << values.size() << " signal values are NaN or infinite; they are not drawn";
    }
}
}  // namespace

struct GraphModel : PlotModel {
    explicit GraphModel(const BaseGraph& graph);
    using PlotModel::mutate;
    const char* typeName() const override { return "graph"; }
    std::vector<Primitive> computePrimitives() const override;
    std::optional<Colorbar> computeColorbar() const override;

    std::vector<std::array<double, 3>> _coords;
    std::vector<std::string> _names;
    std::vector<std::tuple<uint32_t, uint32_t, double>> _edges;
    bool _directed = false;
    std::vector<double> _signal;  // empty => no signal
    double _signal_scale = 0.0;  // 0 => automatic
    SignalStyle _style = SignalStyle::Auto;
    std::array<double, 3> _stem_dir{0, 0, 0};  // 0 => automatic
    bool _show_stems = true;
    std::vector<double> _node_radius;    // empty => automatic
    double _node_opacity = -1.0;        // -1 => automatic
    double _node_px = 0.0;               // exact radius of every node; 0 => not set
    double _node_scale = 1.0, _edge_scale = 1.0;
    std::vector<double> _color_at;       // position in the colormap; empty => not set
    double _color_min = 0.0, _color_max = 0.0;
    std::vector<double> _edge_width;     // empty => 2 px
    bool _show_labels = false;
    ColorStrategy _colormap;
    TooltipStrategy _tooltip;
};

}  // namespace

// ---------------------------------------------------------------------------
GraphModel::GraphModel(const BaseGraph& graph) {
    const uint32_t n = graph.numNodes();

    // coordinates: a graph without them is laid out flat, with the layout that suits its shape
    const auto& cm = graph.coords();
    _coords.resize(n);
    const bool have_coords = static_cast<uint32_t>(cm.rows()) == n;
    Eigen::MatrixXd laid_out;
    if (!have_coords && n > 0) laid_out = layout::Auto().setDim(2).compute(graph);
    for (uint32_t i = 0; i < n; ++i) {
        if (have_coords) {
            _coords[i] = {cm(i, 0), cm(i, 1), cm(i, 2)};
        } else {
            _coords[i] = {laid_out(i, 0), laid_out(i, 1), laid_out(i, 2)};
        }
    }
    _names = graph.names();

    // edges: drop out-of-range ends and the mirrored copy of undirected edges; self loops are kept and drawn as loops
    _directed = graph.isDirected();
    const bool directed = _directed;
    std::set<std::pair<uint32_t, uint32_t>> seen;
    for (const auto& e : graph.edges()) {
        const uint32_t s = e.source(), t = e.target();
        if (s >= n || t >= n) continue;
        const auto key = directed ? std::make_pair(s, t) : std::make_pair(std::min(s, t), std::max(s, t));
        if (!seen.insert(key).second) continue;
        _edges.emplace_back(s, t, e.weight());
    }
}

GraphPlot::GraphPlot(const BaseGraph& graph) : PlotHandle(std::make_shared<GraphModel>(graph)) {}

GraphPlot::GraphPlot(const BaseGraph& graph, const Signal<double>& signal) : GraphPlot(graph) {
    auto& m = model<GraphModel>();
    if (signal.size() != graph.numNodes()) {
        throw std::invalid_argument("GraphPlot: signal size does not match the number of nodes");
    }
    m._signal.resize(signal.size());
    const auto values = signal.masked();
    for (uint32_t i = 0; i < signal.size(); ++i) m._signal[i] = values.signal()(i);
    warnNonFinite(m._signal);
}

GraphPlot& GraphPlot::setSignal(const std::vector<double>& values) {
    auto& m = model<GraphModel>();
    if (values.size() != m._coords.size()) {
        throw std::invalid_argument("GraphPlot::setSignal: size does not match the number of nodes");
    }
    warnNonFinite(values);
    m.mutate([&] { m._signal = values; });
    return *this;
}

GraphPlot& GraphPlot::clearSignal() {
    auto& m = model<GraphModel>();
    m.mutate([&] { m._signal.clear(); });
    return *this;
}

GraphPlot& GraphPlot::setSignalScale(double scale) {
    auto& m = model<GraphModel>();
    m.mutate([&] { m._signal_scale = scale; });
    return *this;
}

GraphPlot& GraphPlot::setSignalStyle(SignalStyle style) {
    auto& m = model<GraphModel>();
    m.mutate([&] { m._style = style; });
    return *this;
}

GraphPlot& GraphPlot::setStemDirection(double x, double y, double z) {
    auto& m = model<GraphModel>();
    m.mutate([&] { m._stem_dir = {x, y, z}; });
    return *this;
}

std::optional<Colorbar> GraphModel::computeColorbar() const {
    if (!_color_at.empty()) {  // the node colour channel takes the colorbar
        Colorbar c;
        c.min = _color_min;
        c.max = _color_max;
        for (int i = 0; i < 24; ++i) c.stops.push_back(_colormap ? _colormap(i / 23.0) : viridis(i / 23.0));
        return c;
    }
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
    auto& m = model<GraphModel>();
    m.mutate([&] { m._show_stems = on; });
    return *this;
}

GraphPlot& GraphPlot::setColormap(ColorStrategy f) {
    auto& m = model<GraphModel>();
    m.mutate([&] { m._colormap = std::move(f); });
    return *this;
}

namespace {
double positive(double v, const char* what) {
    if (!(v > 0) || !std::isfinite(v)) throw std::invalid_argument(std::string("GraphPlot::") + what + ": need a positive number");
    return v;
}
}  // namespace

GraphPlot& GraphPlot::setNodeSize(double px) {
    positive(px, "setNodeSize");
    auto& m = model<GraphModel>();
    m.mutate([&] { m._node_px = px; m._node_radius.clear(); });
    return *this;
}

GraphPlot& GraphPlot::setNodeScale(double factor) {
    positive(factor, "setNodeScale");
    auto& m = model<GraphModel>();
    m.mutate([&] { m._node_scale = factor; });
    return *this;
}

GraphPlot& GraphPlot::setNodeOpacity(double opacity) {
    if (!(opacity >= 0.0 && opacity <= 1.0)) throw std::invalid_argument("GraphPlot::setNodeOpacity: need a number in [0, 1]");
    auto& m = model<GraphModel>();
    m.mutate([&] { m._node_opacity = opacity; });
    return *this;
}

GraphPlot& GraphPlot::setEdgeScale(double factor) {
    positive(factor, "setEdgeScale");
    auto& m = model<GraphModel>();
    m.mutate([&] { m._edge_scale = factor; });
    return *this;
}

GraphPlot& GraphPlot::setNodeSize(const Channel& channel) {
    auto& m = model<GraphModel>();
    const auto at = channel.positions(channel.values(numNodes()), ChannelScale::Sqrt);
    const auto [low, high] = channel.rangeOr(3.0, 12.0);
    std::vector<double> radius(at.size());
    for (size_t i = 0; i < at.size(); ++i) radius[i] = low + at[i] * (high - low);
    m.mutate([&] { m._node_radius = std::move(radius); m._node_px = 0.0; });
    return *this;
}

GraphPlot& GraphPlot::setNodeColor(const Channel& channel) {
    auto& m = model<GraphModel>();
    const auto values = channel.values(numNodes());
    auto at = channel.positions(values, ChannelScale::Linear);
    const auto [low, high] = std::minmax_element(values.begin(), values.end());
    const double min = values.empty() ? 0.0 : *low, max = values.empty() ? 0.0 : *high;
    m.mutate([&] {
        m._color_at = std::move(at);
        m._color_min = min;
        m._color_max = max;
    });
    return *this;
}

GraphPlot& GraphPlot::setEdgeWidth(const std::function<double(uint32_t, uint32_t, double)>& value, double low, double high) {
    auto& m = model<GraphModel>();
    if (!value) throw std::invalid_argument("GraphPlot::setEdgeWidth: empty function");
    const Channel channel = Channel([&](uint32_t i) {
                                const auto& [s, t, w] = m._edges[i];
                                return value(s, t, w);
                            }).range(low, high);
    const auto at = channel.positions(channel.values(m._edges.size()), ChannelScale::Linear);
    std::vector<double> width(at.size());
    for (size_t i = 0; i < at.size(); ++i) width[i] = low + at[i] * (high - low);
    m.mutate([&] { m._edge_width = std::move(width); });
    return *this;
}

GraphPlot& GraphPlot::setEdgeWidthByWeight(double low, double high) {
    return setEdgeWidth([](uint32_t, uint32_t, double w) { return w; }, low, high);
}

GraphPlot& GraphPlot::setNodeLabels(const std::vector<std::string>& labels) {
    auto& m = model<GraphModel>();
    if (labels.size() != numNodes()) throw std::invalid_argument("GraphPlot::setNodeLabels: need one label per node");
    m.mutate([&] {
        m._names = labels;
        m._show_labels = true;
    });
    return *this;
}

GraphPlot& GraphPlot::setTooltip(TooltipStrategy f) {
    auto& m = model<GraphModel>();
    m.mutate([&] { m._tooltip = std::move(f); });
    return *this;
}

size_t GraphPlot::numNodes() const { return model<GraphModel>()._coords.size(); }
size_t GraphPlot::numEdges() const { return model<GraphModel>()._edges.size(); }

std::vector<Primitive> GraphModel::computePrimitives() const {
    std::vector<Primitive> out;
    out.reserve(_edges.size() + _coords.size() * 2);

    const size_t n = _coords.size();
    const double radius = n <= 10 ? 16.0 : std::max(2.5, 16.0 * std::sqrt(10.0 / static_cast<double>(n)));
    const double edge_width = 2.0 * std::max(0.5, std::sqrt(radius / 16.0));
    const auto node_radius = [&](size_t i) {
        if (_node_px > 0) return _node_px;
        return (_node_radius.empty() ? radius : _node_radius[i]) * _node_scale;
    };

    for (size_t e = 0; e < _edges.size(); ++e) {
        const auto& [s, t, w] = _edges[e];
        (void)w;
        prim::Segment seg;
        seg.x0 = _coords[s][0]; seg.y0 = _coords[s][1]; seg.z0 = _coords[s][2];
        seg.x1 = _coords[t][0]; seg.y1 = _coords[t][1]; seg.z1 = _coords[t][2];
        // color left unset: the layer's color decides (renderers draw graph edges in the theme's edge color)
        seg.width = (_edge_width.empty() ? edge_width : _edge_width[e]) * _edge_scale;
        seg.source = static_cast<int>(s);
        seg.target = static_cast<int>(t);
        seg.directed = _directed;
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

    // large graphs get no text
    const bool labelled = n <= 50;
    GSP_LOG(gsp::logging::getLogger("GraphPlot"), debug)
        << "drawing " << n << " nodes and " << _edges.size() << " edges, node radius " << (_node_px > 0 ? _node_px : radius * _node_scale);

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
        if (!_color_at.empty()) {
            p.tint = _colormap ? _colormap(_color_at[i]) : viridis(_color_at[i]);
            p.color = *p.tint;
        }
        p.size = node_radius(i);
        p.opacity = _node_opacity;
        if (_tooltip) {
            p.label = _tooltip(i, v, name);
        } else {
            p.label = (name.empty() ? "node " + std::to_string(i) : name) + (has_signal ? ": " + fmtValue(v) : std::string());
        }
        if (labelled || _show_labels) p.text = name.empty() ? "v" + std::to_string(i) : name;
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
            st.offset = node_radius(i);
            if (labelled) st.label = fmtValue(v);
            out.emplace_back(std::move(st));
        }
    }
    return out;
}

}  // namespace gsp

// The CRTP bases are exported from here: a Windows DLL has only the members that it instantiates, and a client
// of an exported class template imports all of them instead of making its own.
template class gsp::PlotHandle<gsp::GraphPlot>;
