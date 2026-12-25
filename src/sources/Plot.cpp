//
// Implementation of include/libgsp/plotting/Plot.h
//

#include "libgsp/plotting/Plot.h"

#include <cmath>
#include <stdexcept>

namespace gsp {

// ---------------------------------------------------------------------------
// PlotModel
// ---------------------------------------------------------------------------
PlotModel::PlotModel() = default;
PlotModel::~PlotModel() = default;

void PlotModel::setLabel(const std::string& label) {
    mutate([&] { _label = label; });
}

std::string PlotModel::label() const {
    std::lock_guard<std::mutex> g(_state_mtx);
    return _label;
}

void PlotModel::setStyle(const Style& style) {
    mutate([&] { _style = style; });
}

Style PlotModel::style() const {
    std::lock_guard<std::mutex> g(_state_mtx);
    return _style;
}

void PlotModel::touch() { _version.fetch_add(1, std::memory_order_acq_rel); }

std::optional<Fragment> PlotModel::renderFor(const std::string&, const RenderContext&) const { return std::nullopt; }

Bounds PlotModel::computeBounds(const std::vector<Primitive>& prims) const { return boundsOf(prims); }

// Caller holds _state_mtx.
void PlotModel::refresh() const {
    const uint64_t v = version();
    if (_cached_prims && _cached_version == v) return;
    auto prims = std::make_shared<std::vector<Primitive>>(computePrimitives());
    _cached_bounds = computeBounds(*prims);
    _cached_prims = std::move(prims);
    _cached_version = v;
}

Bounds PlotModel::bounds() const {
    std::lock_guard<std::mutex> g(_state_mtx);
    refresh();
    return _cached_bounds;
}

std::shared_ptr<const std::vector<Primitive>> PlotModel::primitives() const {
    std::lock_guard<std::mutex> g(_state_mtx);
    refresh();
    return _cached_prims;
}

// ---------------------------------------------------------------------------
// Plot (the handle)
// ---------------------------------------------------------------------------
Plot::Plot(std::shared_ptr<PlotModel> model) : _model(std::move(model)) {
    if (!_model) throw std::invalid_argument("Plot: null model");
}
Plot& Plot::setLabel(const std::string& label) {
    _model->setLabel(label);
    return *this;
}
std::string Plot::label() const { return _model->label(); }
Plot& Plot::setStyle(const Style& style) {
    _model->setStyle(style);
    return *this;
}
Style Plot::style() const { return _model->style(); }
Bounds Plot::bounds() const { return _model->bounds(); }
std::shared_ptr<const std::vector<Primitive>> Plot::primitives() const { return _model->primitives(); }
uint64_t Plot::version() const { return _model->version(); }
std::optional<Colorbar> Plot::colorbar() const { return _model->colorbar(); }
std::optional<Fragment> Plot::renderFor(const std::string& viewKey, const RenderContext& ctx) const {
    return _model->renderFor(viewKey, ctx);
}
const char* Plot::typeName() const { return _model->typeName(); }

// ---------------------------------------------------------------------------
// PrimitivePlot
// ---------------------------------------------------------------------------
namespace {

class PrimitiveModel : public PlotModel {
   public:
    explicit PrimitiveModel(std::vector<Primitive> prims) : _prims(std::move(prims)) {}
    void set(std::vector<Primitive> prims) {
        mutate([&] { _prims = std::move(prims); });
    }
    void add(Primitive p) {
        mutate([&] { _prims.push_back(std::move(p)); });
    }
    const char* typeName() const override { return "primitives"; }

   protected:
    std::vector<Primitive> computePrimitives() const override { return _prims; }

   private:
    std::vector<Primitive> _prims;
};

class RawHtmlModel : public PlotModel {
   public:
    explicit RawHtmlModel(std::string html) : _html(std::move(html)) {}
    void set(std::string html) {
        mutate([&] { _html = std::move(html); });
    }
    std::string html() const {
        return read([&] { return _html; });
    }
    std::optional<Fragment> renderFor(const std::string&, const RenderContext&) const override {
        Fragment f;
        f.html = html();
        return f;
    }
    const char* typeName() const override { return "raw_html"; }

   protected:
    std::vector<Primitive> computePrimitives() const override { return {}; }

   private:
    std::string _html;
};

class ScatterModel : public XYModel {
   public:
    const char* typeName() const override { return "scatter"; }

   protected:
    std::vector<Primitive> computePrimitives() const override;
};

class LineModel : public XYModel {
   public:
    const char* typeName() const override { return "line"; }

   protected:
    std::vector<Primitive> computePrimitives() const override;
};

class StemModel : public XYModel {
   public:
    void setBaseline(double base) {
        mutate([&] { _base = base; });
    }
    const char* typeName() const override { return "stem"; }

   protected:
    std::vector<Primitive> computePrimitives() const override;

   private:
    double _base = 0.0;
};

}  // namespace

PrimitivePlot::PrimitivePlot(std::vector<Primitive> prims)
    : PlotHandle(std::make_shared<PrimitiveModel>(std::move(prims))) {}

PrimitivePlot& PrimitivePlot::setPrimitives(std::vector<Primitive> prims) {
    model<PrimitiveModel>().set(std::move(prims));
    return *this;
}

PrimitivePlot& PrimitivePlot::add(Primitive p) {
    model<PrimitiveModel>().add(std::move(p));
    return *this;
}

// ---------------------------------------------------------------------------
// RawHtmlPlot
// ---------------------------------------------------------------------------
RawHtmlPlot::RawHtmlPlot(std::string html) : PlotHandle(std::make_shared<RawHtmlModel>(std::move(html))) {}

RawHtmlPlot& RawHtmlPlot::setHtml(std::string html) {
    model<RawHtmlModel>().set(std::move(html));
    return *this;
}

std::string RawHtmlPlot::html() const { return model<RawHtmlModel>().html(); }

// ---------------------------------------------------------------------------
// XY plots
// ---------------------------------------------------------------------------
void XYModel::setData(std::vector<double> x, std::vector<double> y, std::vector<double> z) {
    if (x.size() != y.size() || (!z.empty() && z.size() != x.size())) {
        throw std::invalid_argument("XYModel::setData: x, y (and z) must have the same size");
    }
    mutate([&] {
        _x = std::move(x);
        _y = std::move(y);
        _z = std::move(z);
    });
}

size_t XYModel::size() const {
    return read([&] { return _x.size(); });
}

ScatterPlot::ScatterPlot(std::vector<double> x, std::vector<double> y, std::vector<double> z) : XYPlot(std::make_shared<ScatterModel>()) {
    setData(std::move(x), std::move(y), std::move(z));
}

std::vector<Primitive> ScatterModel::computePrimitives() const {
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

LinePlot::LinePlot(std::vector<double> x, std::vector<double> y, std::vector<double> z) : XYPlot(std::make_shared<LineModel>()) {
    setData(std::move(x), std::move(y), std::move(z));
}

std::vector<Primitive> LineModel::computePrimitives() const {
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

StemPlot::StemPlot(std::vector<double> x, std::vector<double> y, std::vector<double> z) : XYPlot(std::make_shared<StemModel>()) {
    setData(std::move(x), std::move(y), std::move(z));
}

StemPlot& StemPlot::setBaseline(double base) {
    model<StemModel>().setBaseline(base);
    return *this;
}

std::vector<Primitive> StemModel::computePrimitives() const {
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

// The CRTP bases are exported from here: a Windows DLL has only the members that it instantiates, and a client
// of an exported class template imports all of them instead of making its own.
template class gsp::PlotHandle<gsp::PrimitivePlot>;
template class gsp::PlotHandle<gsp::RawHtmlPlot>;
template class gsp::PlotHandle<gsp::ScatterPlot>;
template class gsp::PlotHandle<gsp::LinePlot>;
template class gsp::PlotHandle<gsp::StemPlot>;
template class gsp::XYPlot<gsp::ScatterPlot>;
template class gsp::XYPlot<gsp::LinePlot>;
template class gsp::XYPlot<gsp::StemPlot>;
