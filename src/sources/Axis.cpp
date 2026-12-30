//
// Created by Mohammad on 8/24/2025.
//

#include "Scene.h"
#include "libgsp/plotting/Axis.h"
#include "libgsp/plotting/GraphPlot.h"

#include <algorithm>
#include <httpp/str_cat.hpp>

#include <fstream>
#include <map>
#include <mustache.hpp>
#include <optional>
#include <set>
#include <stdexcept>

#include "libgsp/plotting/Registry.h"
#include "libgsp/plotting/Render.h"
#include "libgsp/utils/Logging.h"

namespace gsp {

namespace {

const std::string kDefaultView;  // empty: chosen by what the axis holds, see resolveView

struct Snapshot {
    AxisSpec spec;
    bool grid_set = false, aspect_set = false;  // chosen by the caller
    std::string width, height, view;
    std::optional<Isolation> isolation;
    std::vector<Plot> plots;
    uint64_t version = 0;
};

struct Built {
    AxisModel model;
    std::vector<Fragment> raws;
    std::vector<std::string> warnings;
    std::shared_ptr<const AxisRenderer> renderer;
    std::string view_used;
};

bool supported(const RendererCaps& caps, const Primitive& p) {
    const PrimitiveKind k = kindOf(p);
    if (k == PrimitiveKind::Custom) {
        return caps.supports(k) && caps.custom_kinds.count(std::get<prim::Custom>(p).kind) > 0;
    }
    return caps.supports(k);
}

bool onlyGraphs(const std::vector<Plot>& plots) {
    return !plots.empty() && std::all_of(plots.begin(), plots.end(), [](const auto& p) {
        return std::string(p.typeName()) == "graph";
    });
}

// without setView: an axis of graphs is interactive (WebGL, or a 2D canvas in the browser), anything else is SVG
std::string resolveView(const std::string& view, const std::vector<Plot>& plots) {
    if (!view.empty()) return view;
    return onlyGraphs(plots) ? WebGLRenderer::kKey : SvgRenderer::kKey;
}

// Plots -> model for `view`. Primitives the renderer cannot draw are dropped and reported, never fatal.
Built buildModel(const Snapshot& s, const std::string& requested_view, const RenderContext& ctx) {
    Built b;
    b.view_used = resolveView(requested_view, s.plots);
    b.renderer = ViewRegistry::global().get(b.view_used);
    const RendererCaps caps = b.renderer->caps();
    b.model.spec = s.spec;

    // an axis that holds only graphs looks bare unless the caller chose otherwise
    const bool only_graphs = onlyGraphs(s.plots);
    if (only_graphs && !s.grid_set) b.model.spec.grid = b.model.spec.frame = false;
    if (only_graphs && !s.aspect_set) b.model.spec.equalAspect = true;

    std::map<PrimitiveKind, size_t> dropped;
    for (const auto& plot : s.plots) {
        if (auto own = plot.renderFor(b.view_used, ctx)) {  // the plot draws itself in this view
            b.raws.push_back(std::move(*own));
            continue;
        }
        Layer layer;
        layer.label = plot.label();
        layer.style = plot.style();
        layer.colorbar = plot.colorbar();
        auto prims = plot.primitives();

        bool all_ok = true;
        for (const auto& p : *prims) {
            if (!supported(caps, p)) { all_ok = false; break; }
        }
        if (all_ok) {
            layer.prims = prims;
            layer.bounds = plot.bounds();
        } else {
            auto kept = std::make_shared<std::vector<Primitive>>();
            for (const auto& p : *prims) {
                if (supported(caps, p)) kept->push_back(p);
                else ++dropped[kindOf(p)];
            }
            layer.bounds = boundsOf(*kept);
            layer.prims = std::move(kept);
        }
        b.model.bounds.unite(layer.bounds);
        b.model.layers.push_back(std::move(layer));
    }
    for (const auto& [kind, n] : dropped) {
        b.warnings.push_back(httpp::str_cat("view '", b.view_used, "' cannot draw ", n, " primitive(s) of kind ", toString(kind), "; skipped"));
    }
    return b;
}

// --- legacy HTML frame (header + body) -------------------------------------------------------
const std::string& headTemplate() {
    static const std::string tpl = R"(
<div class="axis-header" style="font-weight:700;padding:10px 12px;border-bottom:1px solid var(--head-line,#f0f0f0);background:var(--head-bg,#fafafa);color:var(--fg,#333);">
  {{title}}
</div>
)";
    return tpl;
}

const std::string& bodyTemplate() {
    static const std::string tpl = R"(
<div class="axis-body" style="padding:8px;width:{{width}};height:{{height}};min-height:200px;">
  {{{content}}}
</div>
)";
    return tpl;
}

std::string renderHeadHtml(const std::string& title) {
    if (title.empty()) return {};
    try {
        kainjow::mustache::mustache tpl(headTemplate());
        kainjow::mustache::data data;
        data["title"] = title;
        return tpl.render(data);
    } catch (...) {
        return "<div class=\"axis-header\">[Title Error]</div>";
    }
}

std::string renderBodyHtml(const std::string& width, const std::string& height, const std::string& content) {
    try {
        kainjow::mustache::mustache tpl(bodyTemplate());
        kainjow::mustache::data data;
        data["width"] = width;
        data["height"] = height;
        data["content"] = content;
        return tpl.render(data);
    } catch (...) {
        return httpp::str_cat(R"(<div class="axis-body" style="width:)", width, ";height:", height,
                              R"(;background:#f9f9f9;color:#999;text-align:center;padding:20px;">Render failed</div>)");
    }
}

// srcdoc payload of an isolated axis: assets and init script move inside the frame.
std::string iframeHtml(const std::string& content, const Fragment& f, const RenderContext& ctx, std::vector<std::string>& warnings) {
    std::string doc = "<!doctype html><html><head><meta charset=\"utf-8\"><style>html,body{margin:0;height:100%}</style>";
    for (const auto& a : uniqueAssets(f.assets)) {
        Asset res = a;
        if (!res.data && ctx.assets) {
            if (auto reg = ctx.assets->get(a.key)) res.data = reg->data, res.is_gzip = reg->is_gzip;
        }
        doc += assetTag(res, ctx.assetMode, &warnings);
    }
    doc += "</head><body>" + content;
    if (!f.init_js.empty()) doc += "<script>(function(){try{" + f.init_js + "}catch(e){console.error(e)}})();</script>";
    doc += "</body></html>";
    return "<iframe class=\"gsp-iframe\" style=\"width:100%;height:100%;border:0\" srcdoc=\"" + escapeHtml(doc) + "\"></iframe>";
}

Fragment build(const Snapshot& s, const RenderContext& ctx) {
    Built b = buildModel(s, s.view, ctx);

    Fragment inner;
    if (!b.model.layers.empty()) {
        try {
            inner = b.renderer->render(b.model, ctx);
        } catch (const std::exception& e) {
            b.warnings.push_back(std::string("renderer '") + b.view_used + "' failed: " + e.what());
            inner.html = "<div class=\"gsp-error\" style=\"color:#b91c1c\">render failed</div>";
        }
    }
    Fragment content;
    content.html = inner.html;
    content.assets = inner.assets;
    content.init_js = inner.init_js;
    for (const auto& r : b.raws) {
        content.html += "<div class=\"gsp-raw\">" + r.html + "</div>";
        content.assets.insert(content.assets.end(), r.assets.begin(), r.assets.end());
        if (!r.init_js.empty()) content.init_js += (content.init_js.empty() ? "" : "\n") + r.init_js;
        content.warnings.insert(content.warnings.end(), r.warnings.begin(), r.warnings.end());
    }
    content.warnings.insert(content.warnings.end(), inner.warnings.begin(), inner.warnings.end());
    content.warnings.insert(content.warnings.end(), b.warnings.begin(), b.warnings.end());

    const Isolation iso = s.isolation.value_or(ctx.isolation);
    if (iso == Isolation::ShadowDom) {
        content.warnings.push_back("Isolation::ShadowDom needs gsp.js (not available yet); using Module isolation");
    }

    const std::string head = renderHeadHtml(s.spec.title);

    Fragment out;
    out.warnings = content.warnings;
    std::string body;
    if (iso == Isolation::Iframe) {
        body = renderBodyHtml(s.width, s.height, iframeHtml(content.html, content, ctx, out.warnings));
    } else {
        body = renderBodyHtml(s.width, s.height, content.html);
        out.assets = content.assets;
        out.init_js = content.init_js;
    }
    out.html = head + body;

    auto& log = gsp::logging::getLogger("Axis");
    for (const auto& w : out.warnings) GSP_LOG(log, warning) << "axis '" << ctx.axis_id << "': " << w;
    return out;
}

}  // namespace

// ------------------------
// Implementation (Pimpl)
// ------------------------
struct Axis::Impl {
    struct Cache {
        uint64_t version;
        std::string axis_id;
        AssetMode mode;
        Theme theme;
        Isolation isolation;
        Fragment fragment;
    };

    mutable std::mutex m;
    AxisSpec spec;
    bool grid_set = false, aspect_set = false;
    std::string width = "100%", height = "400px", view = kDefaultView;
    std::optional<Isolation> isolation;
    bool hold = true;
    std::vector<Plot> plots;
    // version() = own_version + sum(plot versions). Removing a plot moves its version into
    // own_version, so version() never decreases.
    uint64_t own_version = 1;
    std::map<std::string, std::vector<std::function<void(const Event&)>>> handlers;
    mutable std::optional<Cache> cache;

    uint64_t versionLocked() const {
        uint64_t v = own_version;
        for (const auto& p : plots) v += p.version();
        return v;
    }
    void bump() { ++own_version; }
    void dropPlotsLocked() {
        for (const auto& p : plots) own_version += p.version();
        plots.clear();
    }

    Snapshot snapshot() const {
        std::lock_guard<std::mutex> g(m);
        Snapshot s;
        s.spec = spec;
        s.grid_set = grid_set;
        s.aspect_set = aspect_set;
        s.width = width;
        s.height = height;
        s.view = view;
        s.isolation = isolation;
        s.plots = plots;
        s.version = versionLocked();
        return s;
    }

    Fragment rendered(const RenderContext& ctx) const {
        const Snapshot s = snapshot();
        const Isolation iso = s.isolation.value_or(ctx.isolation);
        {
            std::lock_guard<std::mutex> g(m);
            if (cache && cache->version == s.version && cache->axis_id == ctx.axis_id && cache->mode == ctx.assetMode &&
                cache->theme == ctx.theme && cache->isolation == iso) {
                return cache->fragment;
            }
        }
        Fragment p = build(s, ctx);  // rendering runs without the lock: plots may be changed meanwhile
        {
            std::lock_guard<std::mutex> g(m);
            cache = Cache{s.version, ctx.axis_id, ctx.assetMode, ctx.theme, iso, p};
        }
        return p;
    }
};

// ------------------------
// Public Methods
// ------------------------

Axis::Axis(const std::string& width, const std::string& height) : _impl(std::make_shared<Impl>()) {
    _impl->width = width;
    _impl->height = height;
}

Axis::~Axis() = default;
Axis::Axis(const Axis&) = default;
Axis& Axis::operator=(const Axis&) = default;

Axis& Axis::setTitle(const std::string& title) {
    std::lock_guard<std::mutex> g(_impl->m);
    _impl->spec.title = title;
    _impl->bump();
    return *this;
}

bool Axis::hasTitle() const {
    std::lock_guard<std::mutex> g(_impl->m);
    return !_impl->spec.title.empty();
}

std::string Axis::title() const {
    std::lock_guard<std::mutex> g(_impl->m);
    return _impl->spec.title;
}

Axis& Axis::setWidth(const std::string& width) {
    if (width.empty()) return *this;
    std::lock_guard<std::mutex> g(_impl->m);
    _impl->width = width;
    _impl->bump();
    return *this;
}

Axis& Axis::setHeight(const std::string& height) {
    if (height.empty()) return *this;
    std::lock_guard<std::mutex> g(_impl->m);
    _impl->height = height;
    _impl->bump();
    return *this;
}

Axis& Axis::setSize(const std::string& width, const std::string& height) {
    setWidth(width);
    setHeight(height);
    return *this;
}

std::string Axis::width() const {
    std::lock_guard<std::mutex> g(_impl->m);
    return _impl->width;
}

std::string Axis::height() const {
    std::lock_guard<std::mutex> g(_impl->m);
    return _impl->height;
}

Axis& Axis::setView(const std::string& key) {
    if (!ViewRegistry::global().has(key)) throw std::invalid_argument("Axis::setView: unknown view '" + key + "'");
    std::lock_guard<std::mutex> g(_impl->m);
    _impl->view = key;
    _impl->bump();
    return *this;
}

std::string Axis::view() const {
    std::lock_guard<std::mutex> g(_impl->m);
    return resolveView(_impl->view, _impl->plots);
}

Axis& Axis::setIsolation(Isolation mode) {
    std::lock_guard<std::mutex> g(_impl->m);
    _impl->isolation = mode;
    _impl->bump();
    return *this;
}

Isolation Axis::isolation() const {
    std::lock_guard<std::mutex> g(_impl->m);
    return _impl->isolation.value_or(Isolation::Module);
}

LinePlot Axis::line(std::vector<double> x, std::vector<double> y, std::vector<double> z) {
    return add<LinePlot>(std::move(x), std::move(y), std::move(z));
}

ScatterPlot Axis::scatter(std::vector<double> x, std::vector<double> y, std::vector<double> z) {
    return add<ScatterPlot>(std::move(x), std::move(y), std::move(z));
}

StemPlot Axis::stem(std::vector<double> x, std::vector<double> y, std::vector<double> z) {
    return add<StemPlot>(std::move(x), std::move(y), std::move(z));
}

GraphPlot Axis::graph(const BaseGraph& graph) { return add<GraphPlot>(graph); }

GraphPlot Axis::graph(const BaseGraph& graph, const Signal<double>& signal) { return add<GraphPlot>(graph, signal); }

Plot Axis::plot(const std::string& type, const PlotRegistry::Config& config) {
    Plot p = PlotRegistry::global().create(type, config);
    attach(p);
    return p;
}

void Axis::attach(Plot p) {
    std::lock_guard<std::mutex> g(_impl->m);
    if (!_impl->hold) _impl->dropPlotsLocked();
    _impl->plots.push_back(std::move(p));
    _impl->bump();
}

Axis& Axis::clear() {
    std::lock_guard<std::mutex> g(_impl->m);
    _impl->dropPlotsLocked();
    _impl->bump();
    return *this;
}

Axis& Axis::hold(bool on) {
    std::lock_guard<std::mutex> g(_impl->m);
    _impl->hold = on;
    return *this;
}

bool Axis::holding() const {
    std::lock_guard<std::mutex> g(_impl->m);
    return _impl->hold;
}

size_t Axis::plotCount() const {
    std::lock_guard<std::mutex> g(_impl->m);
    return _impl->plots.size();
}

Axis& Axis::setSpec(const AxisSpec& spec) {
    std::lock_guard<std::mutex> g(_impl->m);
    _impl->spec = spec;
    _impl->grid_set = _impl->aspect_set = true;
    _impl->bump();
    return *this;
}

AxisSpec Axis::spec() const {
    std::lock_guard<std::mutex> g(_impl->m);
    return _impl->spec;
}

#define GSP_AXIS_SPEC_SETTER(NAME, ...)               \
    {                                                 \
        std::lock_guard<std::mutex> g(_impl->m);      \
        auto& spec_ = _impl->spec;                    \
        __VA_ARGS__;                                  \
        _impl->bump();                                \
        return *this;                                 \
    }

Axis& Axis::setXLabel(const std::string& s) GSP_AXIS_SPEC_SETTER(setXLabel, spec_.x.label = s)
Axis& Axis::setYLabel(const std::string& s) GSP_AXIS_SPEC_SETTER(setYLabel, spec_.y.label = s)
Axis& Axis::setZLabel(const std::string& s) GSP_AXIS_SPEC_SETTER(setZLabel, spec_.z.label = s)
Axis& Axis::setXLim(double lo, double hi) GSP_AXIS_SPEC_SETTER(setXLim, spec_.x.min = lo; spec_.x.max = hi)
Axis& Axis::setYLim(double lo, double hi) GSP_AXIS_SPEC_SETTER(setYLim, spec_.y.min = lo; spec_.y.max = hi)
Axis& Axis::setZLim(double lo, double hi) GSP_AXIS_SPEC_SETTER(setZLim, spec_.z.min = lo; spec_.z.max = hi)
Axis& Axis::setGrid(bool on) GSP_AXIS_SPEC_SETTER(setGrid, spec_.grid = on; _impl->grid_set = true)
Axis& Axis::setEqualAspect(bool on) GSP_AXIS_SPEC_SETTER(setEqualAspect, spec_.equalAspect = on; _impl->aspect_set = true)
Axis& Axis::setCamera(double az, double el) GSP_AXIS_SPEC_SETTER(setCamera, spec_.azimuth = az; spec_.elevation = el)
Axis& Axis::setZoom(double factor) {
    if (!(factor >= 0.25 && factor <= 8.0)) throw std::invalid_argument("Axis::setZoom: the factor must be between 0.25 and 8.");
    std::lock_guard<std::mutex> g(_impl->m);
    _impl->spec.zoom = factor;
    _impl->bump();
    return *this;
}
Axis& Axis::setView(View v) {
    return setView(std::string(v == View::WebGL ? WebGLRenderer::kKey : SvgRenderer::kKey));
}
Axis& Axis::setTheme(Theme t) GSP_AXIS_SPEC_SETTER(setTheme, spec_.theme = t)
Axis& Axis::setToolbar(bool on) GSP_AXIS_SPEC_SETTER(setToolbar, spec_.toolbar = on)
Axis& Axis::setLegend(bool on) GSP_AXIS_SPEC_SETTER(setLegend, spec_.legend = on)
Axis& Axis::setLegendPosition(LegendPosition position) GSP_AXIS_SPEC_SETTER(setLegendPosition, spec_.legendPosition = position)

#undef GSP_AXIS_SPEC_SETTER

Axis& Axis::on(const std::string& eventName, std::function<void(const Event&)> cb) {
    if (!cb) return *this;
    std::lock_guard<std::mutex> g(_impl->m);
    _impl->handlers[eventName].push_back(std::move(cb));
    return *this;
}

void Axis::emit(const Event& e) const {
    std::vector<std::function<void(const Event&)>> cbs;
    {
        std::lock_guard<std::mutex> g(_impl->m);
        auto it = _impl->handlers.find(e.name);
        if (it != _impl->handlers.end()) cbs = it->second;
    }
    for (const auto& cb : cbs) cb(e);  // outside the lock: a callback may call invalidate() or render()
}

uint64_t Axis::version() const {
    std::lock_guard<std::mutex> g(_impl->m);
    return _impl->versionLocked();
}

void Axis::invalidate() {
    std::lock_guard<std::mutex> g(_impl->m);
    _impl->bump();
}

Fragment Axis::render(const RenderContext& ctx) const { return _impl->rendered(ctx); }

void Axis::saveSvg(const std::string& path) const {
    const Snapshot s = _impl->snapshot();
    RenderContext ctx;
    const Built b = buildModel(s, SvgRenderer::kKey, ctx);
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) throw std::runtime_error("Axis::saveSvg: cannot open " + path);
    std::string svg = SvgRenderer::svg(b.model, ctx, true);
    svg.insert(svg.rfind("</svg>"), scene::legendSvg(b.model));
    ofs << svg;
}

}  // namespace gsp
