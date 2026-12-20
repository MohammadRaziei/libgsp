//
// SvgRenderer: static SVG for an AxisModel. No JavaScript, no external assets.
//
// Theme: colors come from CSS variables scoped to the axis class (.gsp-ax-<id>); data-theme on the
// <svg> root selects light / dark / auto (prefers-color-scheme), so the same file works offline.
//

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <sstream>

#include "Scene.h"
#include "libgsp/plotting/Render.h"
#include "templates/gsp_js.h"

namespace gsp {

namespace {

constexpr double kW = 800, kH = 500;
constexpr double kML = 64, kMR = 20, kMT = 16, kMB = 48;
constexpr double kPW = kW - kML - kMR;
constexpr double kPH = kH - kMT - kMB;

std::string num(double v) {
    if (!std::isfinite(v)) return "0";
    v = std::max(-1e6, std::min(1e6, v));  // far outside the viewBox anyway; keeps the text short
    char buf[40];
    std::snprintf(buf, sizeof buf, "%.2f", v);
    std::string s(buf);
    if (s.find('.') != std::string::npos) {
        while (!s.empty() && s.back() == '0') s.pop_back();
        if (!s.empty() && s.back() == '.') s.pop_back();
    }
    if (s == "-0" || s.empty()) s = "0";
    return s;
}

struct Mapper {
    Limits x, y;
    Scale sx = Scale::Linear, sy = Scale::Linear;

    static double unit(double v, const Limits& l, Scale s) {
        if (s == Scale::Log) {
            if (!(v > 0.0)) return std::nan("");
            return (std::log10(v) - std::log10(l.lo)) / (std::log10(l.hi) - std::log10(l.lo));
        }
        return (v - l.lo) / (l.hi - l.lo);
    }
    double px(double v) const { return kML + unit(v, x, sx) * kPW; }
    double py(double v) const { return kMT + kPH - unit(v, y, sy) * kPH; }
};

const char* kLight =
    "--gsp-bg:#ffffff;--gsp-fg:#1f2937;--gsp-grid:#e5e7eb;--gsp-edge:#94a3b8;--gsp-stroke:#334155;--gsp-btn-bg:#ffffff;--gsp-btn-line:#cbd5e1;"
    "--gsp-c0:#2563eb;--gsp-c1:#dc2626;--gsp-c2:#059669;--gsp-c3:#d97706;"
    "--gsp-c4:#7c3aed;--gsp-c5:#0891b2;--gsp-c6:#db2777;--gsp-c7:#4b5563;";
const char* kDark =
    "--gsp-bg:#121212;--gsp-fg:#e6e6e6;--gsp-grid:#2e2e2e;--gsp-edge:#6b6b6b;--gsp-stroke:#d4d4d4;--gsp-btn-bg:#1e1e1e;--gsp-btn-line:#3a3a3a;"
    "--gsp-c0:#60a5fa;--gsp-c1:#f87171;--gsp-c2:#34d399;--gsp-c3:#fbbf24;"
    "--gsp-c4:#a78bfa;--gsp-c5:#22d3ee;--gsp-c6:#f472b6;--gsp-c7:#9ca3af;";

std::string scopedCss(const std::string& cls) {
    const std::string c = "." + cls;
    std::string s;
    s += c + "{" + kLight + "}";
    s += c + "[data-theme=dark]{" + kDark + "}";
    s += "@media (prefers-color-scheme:dark){" + c + "[data-theme=auto]{" + kDark + "}}";
    s += c + " text{font:12px system-ui,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;fill:var(--gsp-fg)}";
    s += c + " .gsp-bg{fill:var(--gsp-bg)}";
    s += c + " .gsp-grid{stroke:var(--gsp-grid);stroke-width:1;fill:none}";
    s += c + " .gsp-frame{fill:none;stroke:var(--gsp-fg);stroke-width:1}";
    s += c + " .gsp-tick{stroke:var(--gsp-fg);stroke-width:1}";
    s += c + " .gsp-seg{fill:none;stroke-linecap:round;stroke-linejoin:round}";
    s += c + " .gsp-pt{stroke:none}";
    return s;
}

std::string layerColor(const Layer& l, size_t index) {
    return l.style.color ? l.style.color->toHex() : "var(--gsp-c" + std::to_string(index % 8) + ")";
}

// CSS text of `c`, or `fallback` (a layer color, which may be a theme variable) when unset.
std::string colorOr(const std::optional<Color>& c, const std::string& fallback) {
    return c ? c->toHex() : fallback;
}

}  // namespace

RendererCaps SvgRenderer::caps() const {
    RendererCaps c;
    c.supports3D = false;
    c.interactive = false;
    c.needsJs = false;
    c.primitives = {PrimitiveKind::Point, PrimitiveKind::Segment, PrimitiveKind::Stem, PrimitiveKind::Text};
    return c;
}

namespace {

// container + scene data + the shared viewer script
Fragment viewer(const AxisModel& model, const RenderContext& ctx, const char* mode, const std::string& initial, const std::string& json,
                const char* stageStyle = "height:400px") {
    Fragment f;
    const std::string id = cssIdent(ctx.axis_id) + "-scene";
    const std::string cls = id + "-t";
    const Theme theme = model.spec.theme != Theme::Auto ? model.spec.theme : ctx.theme;
    // the 2D viewer fills the axis body like the plain SVG does; the toolbar takes its row and the stage the rest
    const std::string boxStyle = std::string(mode) == "svg2d" ? ";height:100%;display:flex;flex-direction:column" : "";
    f.html = "<style>" + scopedCss(cls) + "</style><div id=\"" + id + "\" class=\"gsp-scene " + cls + "\" data-theme=\"" +
             toString(theme) + "\" style=\"min-width:0;contain:inline-size;color:var(--gsp-fg);background:var(--gsp-bg)" + boxStyle + "\" data-mode=\"" + mode + "\">"
             "<div class=\"gsp-stage\" style=\"" + std::string(stageStyle) + "\">" + initial + "</div>"
             "<script type=\"application/json\">" + json + "</script></div>";
    Asset js;
    js.key = "gsp.js";
    js.kind = AssetKind::Script;
    js.mime = "text/javascript";
    js.data = std::make_shared<const std::string>(templates::gsp_js);
    f.assets.push_back(std::move(js));
    f.init_js = "GSP.mount(document.getElementById(\"" + id + "\"));";
    return f;
}

// Full precision, for limits that the browser re-derives ticks from (num() keeps 2 decimals only).
std::string prec(double v) {
    if (!std::isfinite(v)) return "0";
    char buf[40];
    std::snprintf(buf, sizeof buf, "%.9g", v);
    return buf;
}

std::string uiJson(const AxisModel& m) {
    const AxisSpec& spec = m.spec;
    return std::string("{\"toolbar\":\"") + (spec.toolbar ? (*spec.toolbar ? "on" : "off") : "auto") + "\",\"legend\":" +
           (spec.legend ? "true" : "false") + ",\"legendPos\":\"" + toString(spec.legendPosition) + "\",\"entries\":" +
           scene::legendJson(m, false) + "}";
}

RendererCaps sceneCaps() {
    RendererCaps c;
    c.supports3D = true;
    c.interactive = true;
    c.needsJs = true;
    c.primitives = {PrimitiveKind::Point, PrimitiveKind::Segment, PrimitiveKind::Stem};
    return c;
}

}  // namespace

Fragment SvgRenderer::render(const AxisModel& model, const RenderContext& ctx) const {
    if (scene::isScene(model)) return viewer(model, ctx, "svg", svg(model, ctx, false), scene::json(model));
    // A 2D plot gets the toolbar (zoom, pan, save) unless it was switched off; the plot itself is still plain SVG.
    if (model.spec.toolbar.value_or(true)) {
        return viewer(model, ctx, "svg2d", svg(model, ctx, false), "{\"kind\":\"plot2d\",\"ui\":" + uiJson(model) + "}",
                      "flex:1 1 0;min-height:0");
    }
    Fragment f;
    f.html = svg(model, ctx, false);
    return f;
}

Fragment WebGLRenderer::render(const AxisModel& model, const RenderContext& ctx) const {
    return viewer(model, ctx, "webgl", "", scene::json(model));
}
RendererCaps WebGLRenderer::caps() const { return sceneCaps(); }

Fragment HybridRenderer::render(const AxisModel& model, const RenderContext& ctx) const {
    return viewer(model, ctx, "hybrid", SvgRenderer::svg(model, ctx, false), scene::json(model));
}
RendererCaps HybridRenderer::caps() const { return sceneCaps(); }

std::string SvgRenderer::svg(const AxisModel& model, const RenderContext& ctx, bool standalone) {
    const std::string id = cssIdent(ctx.axis_id);
    const std::string cls = "gsp-ax-" + id;
    const Theme theme = model.spec.theme != Theme::Auto ? model.spec.theme : ctx.theme;

    // on_z stems are drawn upwards from their node: make room for the tips
    Bounds bounds = model.bounds;
    bool has_z_stems = false;
    for (const Layer& layer : model.layers) {
        if (!layer.prims) continue;
        for (const Primitive& p : *layer.prims) {
            const auto* s = std::get_if<prim::Stem>(&p);
            if (s && s->on_z) {
                bounds.extend(s->x, s->y + (s->z - s->base), 0.0);
                has_z_stems = true;
            }
        }
    }
    if (has_z_stems && !bounds.empty()) {
        const double pad = 0.12 * std::max(bounds.ymax - bounds.ymin, 0.25 * (bounds.xmax - bounds.xmin));
        bounds.extend(bounds.xmin, bounds.ymin - pad, 0.0);
        bounds.extend(bounds.xmin, bounds.ymax + pad, 0.0);
    }
    const ResolvedLimits lim = model.spec.resolveLimits(bounds, kPW / kPH);
    Mapper m;
    m.x = lim.x;
    m.y = lim.y;
    m.sx = model.spec.x.scale;
    m.sy = model.spec.y.scale;

    std::ostringstream o;
    if (standalone) o << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n";
    o << "<svg xmlns=\"http://www.w3.org/2000/svg\" class=\"" << cls << "\" data-theme=\"" << toString(theme)
      << "\" data-gsp-view=\"svg2d\" viewBox=\"0 0 " << num(kW) << ' ' << num(kH)
      << "\" preserveAspectRatio=\"xMidYMid meet\" role=\"img\"";
    if (!model.spec.title.empty()) o << " aria-label=\"" << escapeHtml(model.spec.title) << '"';
    const bool live = !standalone && !scene::isScene(model) && model.spec.toolbar.value_or(true);  // gets the 2D viewer
    if (live) {
        // what the viewer needs to re-derive the axes after a zoom or pan (see mount2d in gsp.js)
        auto dim = [](const Dim& d, const Limits& l) {
            std::string s = "{\"lo\":" + prec(l.lo) + ",\"hi\":" + prec(l.hi) + ",\"log\":" + (d.scale == Scale::Log ? "true" : "false") + ",\"ticks\":[";
            for (size_t i = 0; i < d.ticks.size(); ++i) s += (i ? "," : "") + prec(d.ticks[i]);
            return s + "]}";
        };
        const std::string meta = "{\"ml\":" + num(kML) + ",\"mt\":" + num(kMT) + ",\"pw\":" + num(kPW) + ",\"ph\":" + num(kPH) +
                                 ",\"grid\":" + (model.spec.grid ? "true" : "false") + ",\"frame\":" + (model.spec.frame ? "true" : "false") +
                                 ",\"x\":" + dim(model.spec.x, lim.x) + ",\"y\":" + dim(model.spec.y, lim.y) + "}";
        o << " data-gsp-plot2d=\"" << escapeHtml(meta) << '"';
    }
    o << " style=\"width:100%;height:100%;display:block\">\n";
    o << "<style>" << scopedCss(cls) << "</style>\n";
    o << "<rect class=\"gsp-bg\" width=\"" << num(kW) << "\" height=\"" << num(kH) << "\"/>\n";

    if (scene::isScene(model)) {
        o << "<g class=\"gsp-scene-g\">" << scene::svgBody(model) << "</g>\n</svg>\n";
        return o.str();
    }

    const auto xt = ticksFor(model.spec.x, lim.x);
    const auto yt = ticksFor(model.spec.y, lim.y);

    // grid
    if (model.spec.grid) {
        std::string d;
        for (double t : xt) {
            const double p = m.px(t);
            if (!std::isfinite(p)) continue;
            d += "M" + num(p) + " " + num(kMT) + "V" + num(kMT + kPH);
        }
        for (double t : yt) {
            const double p = m.py(t);
            if (!std::isfinite(p)) continue;
            d += "M" + num(kML) + " " + num(p) + "H" + num(kML + kPW);
        }
        if (!d.empty()) o << "<path class=\"gsp-grid\" d=\"" << d << "\"/>\n";
    }

    // data
    const std::string clip = id + "-clip";
    o << "<clipPath id=\"" << clip << "\"><rect x=\"" << num(kML) << "\" y=\"" << num(kMT) << "\" width=\"" << num(kPW)
      << "\" height=\"" << num(kPH) << "\"/></clipPath>\n";
    o << "<g clip-path=\"url(#" << clip << ")\">\n";

    for (size_t li = 0; li < model.layers.size(); ++li) {
        const Layer& layer = model.layers[li];
        if (!layer.prims || layer.prims->empty()) continue;
        const std::string lcolor = layerColor(layer, li);

        o << "<g class=\"gsp-layer\" data-i=\"" << li << '"';
        if (!layer.label.empty()) o << " data-label=\"" << escapeHtml(layer.label) << '"';
        if (layer.style.opacity < 1.0) o << " opacity=\"" << num(layer.style.opacity) << '"';
        o << ">\n";

        // Segments and 2D stems share one <path> per (color, width): graphs have thousands of edges.
        std::map<std::pair<std::string, std::string>, std::string> paths;
        std::ostringstream pts, texts;

        for (const Primitive& p : *layer.prims) {
            switch (kindOf(p)) {
                case PrimitiveKind::Segment: {
                    const auto& s = std::get<prim::Segment>(p);
                    const double ax = m.px(s.x0), ay = m.py(s.y0), bx = m.px(s.x1), by = m.py(s.y1);
                    if (!std::isfinite(ax) || !std::isfinite(ay) || !std::isfinite(bx) || !std::isfinite(by)) break;
                    auto& d = paths[{colorOr(s.color, lcolor), num(s.width > 0 ? s.width : layer.style.width)}];
                    d += "M" + num(ax) + " " + num(ay) + "L" + num(bx) + " " + num(by);
                    break;
                }
                case PrimitiveKind::Stem: {
                    const auto& s = std::get<prim::Stem>(p);
                    double ax = m.px(s.x), ay = m.py(s.base), by = m.py(s.y);
                    if (s.on_z) {  // value axis is z: draw it upwards from the node
                        const double node = m.py(s.y), tip = m.py(s.y + (s.z - s.base));
                        const double dir = s.z < s.base ? 1.0 : -1.0;
                        ay = node + dir * s.offset;
                        by = ay + (tip - node);
                        if (std::isfinite(ax) && std::isfinite(by)) {
                            const std::string c = escapeHtml(colorOr(s.color, lcolor));
                            pts << "<circle class=\"gsp-pt\" cx=\"" << num(ax) << "\" cy=\"" << num(by)
                                << "\" r=\"4\" style=\"fill:" << c << "\"/>\n";
                            if (!s.label.empty()) {
                                texts << "<text x=\"" << num(ax) << "\" y=\"" << num(by + dir * 13) << "\" dy=\"0.35em\" "
                                      << "text-anchor=\"middle\" style=\"fill:" << c << "\">" << escapeHtml(s.label) << "</text>\n";
                            }
                        }
                    }
                    if (!std::isfinite(ax) || !std::isfinite(ay) || !std::isfinite(by)) break;
                    auto& d = paths[{colorOr(s.color, lcolor), num(s.width > 0 ? s.width : layer.style.width)}];
                    d += "M" + num(ax) + " " + num(ay) + "L" + num(ax) + " " + num(by);
                    break;
                }
                case PrimitiveKind::Point: {
                    const auto& s = std::get<prim::Point>(p);
                    const double cx = m.px(s.x), cy = m.py(s.y);
                    if (!std::isfinite(cx) || !std::isfinite(cy)) break;
                    pts << "<circle class=\"gsp-pt\" cx=\"" << num(cx) << "\" cy=\"" << num(cy) << "\" r=\""
                        << num(s.size > 0 ? s.size : layer.style.size) << "\" style=\"fill:"
                        << escapeHtml(colorOr(s.color, lcolor)) << '"';
                    if (s.label.empty()) {
                        pts << "/>\n";
                    } else {
                        pts << "><title>" << escapeHtml(s.label) << "</title></circle>\n";
                    }
                    if (!s.text.empty()) {
                        texts << "<text x=\"" << num(cx) << "\" y=\"" << num(cy) << "\" dy=\"0.35em\" text-anchor=\"middle\" "
                              << "style=\"fill:#111827;font-size:15px;pointer-events:none\">" << escapeHtml(s.text) << "</text>\n";
                    }
                    break;
                }
                case PrimitiveKind::Text: {
                    const auto& s = std::get<prim::Text>(p);
                    const double tx = m.px(s.x), ty = m.py(s.y);
                    if (!std::isfinite(tx) || !std::isfinite(ty)) break;
                    texts << "<text x=\"" << num(tx) << "\" y=\"" << num(ty) << "\" style=\"fill:"
                          << escapeHtml(colorOr(s.color, lcolor));
                    if (s.size > 0) texts << ";font-size:" << num(s.size) << "px";
                    texts << "\">" << escapeHtml(s.text) << "</text>\n";
                    break;
                }
                case PrimitiveKind::Custom:
                    break;  // not in caps(): Axis never passes it
            }
        }

        for (const auto& kv : paths) {
            o << "<path class=\"gsp-seg\" d=\"" << kv.second << "\" style=\"stroke:" << escapeHtml(kv.first.first)
              << ";stroke-width:" << kv.first.second << "px";
            if (!layer.style.dash.empty()) o << ";stroke-dasharray:" << escapeHtml(layer.style.dash);
            o << "\"/>\n";
        }
        o << pts.str() << texts.str() << "</g>\n";
    }
    o << "</g>\n";

    // frame, ticks, labels (on top of the data)
    if (model.spec.frame) o << "<rect class=\"gsp-frame\" x=\"" << num(kML) << "\" y=\"" << num(kMT) << "\" width=\"" << num(kPW)
      << "\" height=\"" << num(kPH) << "\"/>\n";
    if (live) o << "<g class=\"gsp-axes\">\n";  // tick marks and labels: the viewer redraws them on zoom
    for (double t : xt) {
        const double p = m.px(t);
        if (!model.spec.frame || !std::isfinite(p)) continue;
        o << "<line class=\"gsp-tick\" x1=\"" << num(p) << "\" y1=\"" << num(kMT + kPH) << "\" x2=\"" << num(p)
          << "\" y2=\"" << num(kMT + kPH + 4) << "\"/>"
          << "<text x=\"" << num(p) << "\" y=\"" << num(kMT + kPH + 18) << "\" text-anchor=\"middle\">"
          << escapeHtml(formatTick(t)) << "</text>\n";
    }
    for (double t : yt) {
        const double p = m.py(t);
        if (!model.spec.frame || !std::isfinite(p)) continue;
        o << "<line class=\"gsp-tick\" x1=\"" << num(kML - 4) << "\" y1=\"" << num(p) << "\" x2=\"" << num(kML)
          << "\" y2=\"" << num(p) << "\"/>"
          << "<text x=\"" << num(kML - 8) << "\" y=\"" << num(p) << "\" dy=\"0.32em\" text-anchor=\"end\">"
          << escapeHtml(formatTick(t)) << "</text>\n";
    }
    if (live) o << "</g>\n";
    if (!model.spec.x.label.empty()) {
        o << "<text x=\"" << num(kML + kPW / 2) << "\" y=\"" << num(kH - 8) << "\" text-anchor=\"middle\">"
          << escapeHtml(model.spec.x.label) << "</text>\n";
    }
    if (!model.spec.y.label.empty()) {
        o << "<text transform=\"rotate(-90)\" x=\"-" << num(kMT + kPH / 2) << "\" y=\"14\" text-anchor=\"middle\">"
          << escapeHtml(model.spec.y.label) << "</text>\n";
    }
    o << "</svg>\n";
    return o.str();
}

}  // namespace gsp
