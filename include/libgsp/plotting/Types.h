//
// Value types shared by the plotting layer (libgsp::core, no HTTP dependency).
//
//   Bounds / Style / Primitive   what a Plot produces
//   Fragment / Asset             what a renderer produces
//   RenderContext / RendererCaps how a render is configured / what a renderer can draw
//
// Nothing in this header may include httpp or any server header: Figure::render(),
// save() and Jupyter output have no HTTP request.
//

#ifndef LIBGSP_PLOTTING_TYPES_H
#define LIBGSP_PLOTTING_TYPES_H
#pragma once

#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <variant>
#include <vector>

#include "libgsp/utils/Color.h"
#include "libgsp/utils/Export.h"

namespace gsp {

// ---------------------------------------------------------------------------
// Bounds: axis-aligned box over x, y, z. Non-finite coordinates are ignored.
// z is always tracked; a box whose z range is exactly {0} is "2D".
// ---------------------------------------------------------------------------
struct Bounds {
    static constexpr double kInf = std::numeric_limits<double>::infinity();
    double xmin = kInf, xmax = -kInf;
    double ymin = kInf, ymax = -kInf;
    double zmin = kInf, zmax = -kInf;

    bool empty() const { return !(xmin <= xmax && ymin <= ymax); }
    bool is3D() const { return !empty() && (zmin != 0.0 || zmax != 0.0); }

    void extend(double x, double y, double z = 0.0) {
        if (!std::isfinite(x) || !std::isfinite(y)) return;
        if (!std::isfinite(z)) z = 0.0;
        if (x < xmin) xmin = x;
        if (x > xmax) xmax = x;
        if (y < ymin) ymin = y;
        if (y > ymax) ymax = y;
        if (z < zmin) zmin = z;
        if (z > zmax) zmax = z;
    }

    void unite(const Bounds& o) {
        if (o.empty()) return;
        if (o.xmin < xmin) xmin = o.xmin;
        if (o.xmax > xmax) xmax = o.xmax;
        if (o.ymin < ymin) ymin = o.ymin;
        if (o.ymax > ymax) ymax = o.ymax;
        if (o.zmin < zmin) zmin = o.zmin;
        if (o.zmax > zmax) zmax = o.zmax;
    }
};

// ---------------------------------------------------------------------------
// Style: `color` is a gsp::Color (parse CSS text with Color::fromString). Unset = take the next
// color of the axis palette. Theme colors (CSS variables such as var(--gsp-fg)) are not Colors:
// the renderers apply them themselves, so a Plot that wants the theme look leaves the color unset.
// ---------------------------------------------------------------------------
struct Style {
    std::optional<Color> color;
    double width = 1.5;    // stroke width in px
    double size = 4.0;     // marker radius in px
    double opacity = 1.0;
    std::string dash;      // SVG stroke-dasharray, e.g. "4 2"
};

// ---------------------------------------------------------------------------
// Primitives: what every renderer understands (backend independent).
// A primitive with an unset `color` / zero `size` / zero `width` inherits the Style of its Plot.
// ---------------------------------------------------------------------------
namespace prim {

struct Point {
    double x = 0, y = 0, z = 0;
    double size = 0;
    std::optional<Color> color;
    std::string label;  // tooltip text
    std::string text;   // drawn inside the marker
    std::optional<Color> tint;  // colour of the value, used by views that hide the stems
    double opacity = -1;        // 0..1 for a graph node; -1 = automatic
};

struct Segment {
    double x0 = 0, y0 = 0, z0 = 0;
    double x1 = 0, y1 = 0, z1 = 0;
    double width = 0;
    std::optional<Color> color;
    // for graph edges: the end nodes, as indices into the Points of the same plot; -1 = not an edge
    int source = -1, target = -1;
    bool directed = false;
};

// A stem runs along the "value axis" from `base` to the tip:
//   on_z == false : (x, base) -> (x, y)          2D stem plot (value axis is y)
//   on_z == true  : (x, y, base) -> (x, y, z)    graph signal (value axis is z); 2D views draw it
//                   upwards on screen, z - base being measured in y data units
struct Stem {
    double x = 0, y = 0, z = 0;
    double base = 0;
    bool on_z = false;
    double width = 0;
    std::optional<Color> color;
    double offset = 0;  // px between the anchor and the start of an on_z stem (2D views)
    std::string label;  // text at the tip of an on_z stem (2D views)
    double dx = 0, dy = 0, dz = 1;  // direction of an on_z stem in scene views; length is z - base
};

struct Text {
    double x = 0, y = 0, z = 0;
    std::string text;
    double size = 0;
    std::optional<Color> color;
};

// Escape hatch for extensions: only renderers that list `kind` in RendererCaps::custom_kinds get it.
struct Custom {
    std::string kind;
    std::string payload;  // opaque to libgsp
    double x = 0, y = 0, z = 0;
};

}  // namespace prim

using Primitive = std::variant<prim::Point, prim::Segment, prim::Stem, prim::Text, prim::Custom>;

// Order matches the alternatives of Primitive (Primitive::index()).
enum class PrimitiveKind { Point = 0, Segment, Stem, Text, Custom };

inline PrimitiveKind kindOf(const Primitive& p) { return static_cast<PrimitiveKind>(p.index()); }

GSP_API const char* toString(PrimitiveKind k);

// Grow `b` so it contains `p`.
GSP_API void extendBounds(Bounds& b, const Primitive& p);
GSP_API Bounds boundsOf(const std::vector<Primitive>& prims);

// ---------------------------------------------------------------------------
// Assets & fragments
// ---------------------------------------------------------------------------
enum class AssetKind { Script, ScriptModule, Style, Other };

struct Asset {
    std::string key;                          // identity: assets with the same key are emitted once per page
    AssetKind kind = AssetKind::Script;
    std::string mime;
    std::string url;                          // Linked mode; empty => "/assets/<key>"
    std::shared_ptr<const std::string> data;  // bytes (needed for Inline mode)
    bool is_gzip = false;                     // `data` is gzip-compressed
};

struct Colorbar {
    double max = 0;                  // the bar spans [-max, max], or [*min, max]
    std::optional<double> min;
    std::vector<Color> stops;        // low to high
};

struct GSP_API Fragment {
    std::string html;
    std::vector<Asset> assets;
    std::string init_js;                  // runs after the DOM is built
    std::vector<std::string> warnings;    // non-fatal problems found while rendering

    void append(const Fragment& other);
};

enum class AssetMode { Linked, Inline };
enum class Isolation { Module, ShadowDom, Iframe };  // ShadowDom needs gsp.js: falls back to Module for now
enum class Theme { Auto, Light, Dark };

GSP_API const char* toString(Theme t);
GSP_API const char* toString(AssetMode m);

class RenderPipeline;
class AssetRegistry;

struct RenderContext {
    std::string axis_id = "a0";  // unique on the page; set by Figure::render()
    AssetMode assetMode = AssetMode::Linked;
    Theme theme = Theme::Auto;
    Isolation isolation = Isolation::Module;
    const RenderPipeline* pipeline = nullptr;  // applied to each axis fragment by Figure::render()
    const AssetRegistry* assets = nullptr;     // resolves Asset::data for Inline mode
    bool navbar = true;                        // false: no panel, whatever the figure says
    std::string home;                          // link from the figure page back to the index; empty: none
};

struct RendererCaps {
    bool supports3D = false;
    bool interactive = false;
    bool needsJs = false;
    std::set<PrimitiveKind> primitives;  // kinds the renderer can draw
    std::set<std::string> custom_kinds;  // prim::Custom::kind values it understands

    bool supports(PrimitiveKind k) const { return primitives.count(k) > 0; }
};

// Something that happened in the browser (drag, click, ...), delivered to Axis::on() callbacks.
struct Event {
    std::string name;
    std::string json;
};

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------
GSP_API std::string escapeHtml(const std::string& s);   // & < > " '
GSP_API std::string cssIdent(const std::string& s);     // keeps [A-Za-z0-9_-], replaces the rest by '_'

// HTML tag that loads `a`. Inline mode embeds `a.data`; gzip data cannot be embedded as text
// (decision still open, see handoff §6) so it falls back to Linked and records a warning.
GSP_API std::string assetTag(const Asset& a, AssetMode mode, std::vector<std::string>* warnings = nullptr);

// Keep the first asset of each key (and its data, or the first non-empty data of a duplicate).
GSP_API std::vector<Asset> uniqueAssets(const std::vector<Asset>& assets);

}  // namespace gsp

#endif  // LIBGSP_PLOTTING_TYPES_H
