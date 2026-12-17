//
// Implementation of include/libgsp/plotting/Plot.h
//

#include "libgsp/plotting/Plot.h"

#include <cmath>
#include <stdexcept>

namespace gsp {

// ---------------------------------------------------------------------------
// Plot
// ---------------------------------------------------------------------------
Plot::Plot() = default;
Plot::~Plot() = default;

Plot& Plot::setLabel(const std::string& label) {
    mutate([&] { _label = label; });
    return *this;
}

std::string Plot::label() const {
    std::lock_guard<std::mutex> g(_state_mtx);
    return _label;
}

Plot& Plot::setStyle(const Style& style) {
    mutate([&] { _style = style; });
    return *this;
}

Style Plot::style() const {
    std::lock_guard<std::mutex> g(_state_mtx);
    return _style;
}

void Plot::touch() { _version.fetch_add(1, std::memory_order_acq_rel); }

std::optional<Fragment> Plot::renderFor(const std::string&, const RenderContext&) const { return std::nullopt; }

Bounds Plot::computeBounds(const std::vector<Primitive>& prims) const { return boundsOf(prims); }

// Caller holds _state_mtx.
void Plot::refresh() const {
    const uint64_t v = version();
    if (_cached_prims && _cached_version == v) return;
    auto prims = std::make_shared<std::vector<Primitive>>(computePrimitives());
    _cached_bounds = computeBounds(*prims);
    _cached_prims = std::move(prims);
    _cached_version = v;
}

Bounds Plot::bounds() const {
    std::lock_guard<std::mutex> g(_state_mtx);
    refresh();
    return _cached_bounds;
}

std::shared_ptr<const std::vector<Primitive>> Plot::primitives() const {
    std::lock_guard<std::mutex> g(_state_mtx);
    refresh();
    return _cached_prims;
}

// ---------------------------------------------------------------------------
// PrimitivePlot
// ---------------------------------------------------------------------------
PrimitivePlot::PrimitivePlot(std::vector<Primitive> prims) : _prims(std::move(prims)) {}

PrimitivePlot& PrimitivePlot::setPrimitives(std::vector<Primitive> prims) {
    mutate([&] { _prims = std::move(prims); });
    return *this;
}

PrimitivePlot& PrimitivePlot::add(Primitive p) {
    mutate([&] { _prims.push_back(std::move(p)); });
    return *this;
}

std::vector<Primitive> PrimitivePlot::computePrimitives() const { return _prims; }

// ---------------------------------------------------------------------------
// RawHtmlPlot
// ---------------------------------------------------------------------------
RawHtmlPlot::RawHtmlPlot(std::string html) : _html(std::move(html)) {}

RawHtmlPlot& RawHtmlPlot::setHtml(std::string html) {
    mutate([&] { _html = std::move(html); });
    return *this;
}

std::string RawHtmlPlot::html() const {
    return read([&] { return _html; });
}

std::optional<Fragment> RawHtmlPlot::renderFor(const std::string&, const RenderContext&) const {
    Fragment f;
    f.html = html();
    return f;
}

// ---------------------------------------------------------------------------
// XYPlot and friends
// ---------------------------------------------------------------------------
XYPlot& XYPlot::setData(std::vector<double> x, std::vector<double> y, std::vector<double> z) {
    if (x.size() != y.size() || (!z.empty() && z.size() != x.size())) {
        throw std::invalid_argument("XYPlot::setData: x, y (and z) must have the same size");
    }
    mutate([&] {
        _x = std::move(x);
        _y = std::move(y);
        _z = std::move(z);
    });
    return *this;
}

size_t XYPlot::size() const {
    return read([&] { return _x.size(); });
}

ScatterPlot::ScatterPlot(std::vector<double> x, std::vector<double> y, std::vector<double> z) {
    setData(std::move(x), std::move(y), std::move(z));
}

std::vector<Primitive> ScatterPlot::computePrimitives() const {
    std::vector<Primitive> out;
    out.reserve(_x.size());
    for (size_t i = 0; i < _x.size(); ++i) {
        const double z = _z.empty() ? 0.0 : _z[i];
        if (!std::isfinite(_x[i]) || !std::isfinite(_y[i])) continue;
        prim::Point p;
        p.x = _x[i];
        p.y = _y[i];
        p.z = std::isfinite(z) ? z : 0.0;
        out.emplace_back(std::move(p));
    }
    return out;
}

LinePlot::LinePlot(std::vector<double> x, std::vector<double> y, std::vector<double> z) {
    setData(std::move(x), std::move(y), std::move(z));
}

std::vector<Primitive> LinePlot::computePrimitives() const {
    std::vector<Primitive> out;
    if (_x.size() < 2) return out;
    out.reserve(_x.size() - 1);
    auto ok = [&](size_t i) { return std::isfinite(_x[i]) && std::isfinite(_y[i]) && (_z.empty() || std::isfinite(_z[i])); };
    for (size_t i = 0; i + 1 < _x.size(); ++i) {
        if (!ok(i) || !ok(i + 1)) continue;  // gap
        prim::Segment s;
        s.x0 = _x[i];     s.y0 = _y[i];     s.z0 = _z.empty() ? 0.0 : _z[i];
        s.x1 = _x[i + 1]; s.y1 = _y[i + 1]; s.z1 = _z.empty() ? 0.0 : _z[i + 1];
        out.emplace_back(std::move(s));
    }
    return out;
}

StemPlot::StemPlot(std::vector<double> x, std::vector<double> y, std::vector<double> z) {
    setData(std::move(x), std::move(y), std::move(z));
}

StemPlot& StemPlot::setBaseline(double base) {
    mutate([&] { _base = base; });
    return *this;
}

std::vector<Primitive> StemPlot::computePrimitives() const {
    std::vector<Primitive> out;
    out.reserve(_x.size() * 2);
    const bool on_z = !_z.empty();
    for (size_t i = 0; i < _x.size(); ++i) {
        if (!std::isfinite(_x[i]) || !std::isfinite(_y[i]) || (on_z && !std::isfinite(_z[i]))) continue;
        prim::Stem s;
        s.x = _x[i];
        s.y = _y[i];
        s.z = on_z ? _z[i] : 0.0;
        s.base = _base;
        s.on_z = on_z;
        out.emplace_back(s);
        // the marker at the tip
        prim::Point tip;
        tip.x = s.x;
        tip.y = s.y;
        tip.z = s.z;
        out.emplace_back(std::move(tip));
    }
    return out;
}

}  // namespace gsp
