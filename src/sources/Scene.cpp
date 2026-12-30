#include "Scene.h"

#include <algorithm>
#include <map>
#include <set>
#include <vector>
#include <cmath>
#include <sstream>

#include "libgsp/plotting/Plot.h"
#include "libgsp/utils/Color.h"

namespace gsp::scene {
namespace {

constexpr double kW = 800, kH = 500, kPi = 3.141592653589793;

Vec3 sub(const Vec3& a, const Vec3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
double dot(const Vec3& a, const Vec3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
Vec3 cross(const Vec3& a, const Vec3& b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
Vec3 unit(const Vec3& a) {
    const double l = std::sqrt(dot(a, a));
    return l > 0 ? Vec3{a[0] / l, a[1] / l, a[2] / l} : Vec3{0, 0, 1};
}

struct Node { Vec3 p; Color color, tint; std::string tip, text; double r; int layer = 0; double opacity = -1; Vec3 at{}; };  // at: the coordinates as given, before the view turns them
struct Edge { Vec3 a, b; int layer = 0; int source = -1, target = -1; bool directed = false; double width = 2; };
struct Stem { Vec3 p, q; Color color; std::string label; double r; int layer = 0; };

struct Scene {
    double zoom = 1;
    std::vector<Node> nodes;
    std::vector<Edge> edges;
    std::vector<Stem> stems;
    std::vector<Color> bar;  // colormap samples, low to high
    double barMax = 0, barMin = 0, az = 0, el = 90;
    bool planar = false;
};

Scene build(const AxisModel& m) {
    Scene s;
    for (size_t li = 0; li < m.layers.size(); ++li) {
        const Layer& l = m.layers[li];
        const int layer = static_cast<int>(li);
        if (!l.prims) continue;
        const int first = static_cast<int>(s.nodes.size());  // edge ends count from the layer's first node
        if (l.colorbar) { s.bar = l.colorbar->stops; s.barMax = l.colorbar->max; s.barMin = l.colorbar->min.value_or(-l.colorbar->max); }
        for (const Primitive& p : *l.prims) {
            if (const auto* n = std::get_if<prim::Point>(&p)) {
                const Color c = n->color.value_or(Color(0x22, 0xb8, 0xd6));
                s.nodes.push_back({{n->x, n->y, n->z}, c, n->tint.value_or(c), n->label, n->text,
                                   n->size > 0 ? n->size : l.style.size, layer, n->opacity});
                s.nodes.back().at = {n->x, n->y, n->z};
            } else if (const auto* e = std::get_if<prim::Segment>(&p)) {
                s.edges.push_back({{e->x0, e->y0, e->z0}, {e->x1, e->y1, e->z1}, layer,
                                   e->source < 0 ? -1 : first + e->source, e->target < 0 ? -1 : first + e->target, e->directed, e->width > 0 ? e->width : 2.0});
            } else if (const auto* t = std::get_if<prim::Stem>(&p)) {
                const Vec3 base{t->x, t->y, t->base};
                const Vec3 d = unit({t->dx, t->dy, t->dz});
                const double len = t->z - t->base;
                s.stems.push_back({base, {base[0] + d[0] * len, base[1] + d[1] * len, base[2] + d[2] * len},
                                   t->color.value_or(Color(0xef, 0x44, 0x44)), t->label, t->offset, layer});
            }
        }
    }

    // centre the data; turn a planar graph so that its plane is x-y
    std::vector<Vec3> pts;
    for (const auto& n : s.nodes) pts.push_back(n.p);
    Vec3 lo{0, 0, 0}, hi{0, 0, 0};
    for (size_t i = 0; i < pts.size(); ++i)
        for (int k = 0; k < 3; ++k) {
            lo[k] = i ? std::min(lo[k], pts[i][k]) : pts[i][k];
            hi[k] = i ? std::max(hi[k], pts[i][k]) : pts[i][k];
        }
    const Vec3 c{(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2};
    Vec3 n{0, 0, 1};
    s.planar = planeNormal(pts, n);
    Vec3 u{1, 0, 0}, v{0, 1, 0}, w{0, 0, 1};
    if (s.planar && std::fabs(n[2]) < 1 - 1e-9) {
        w = n;
        u = unit(cross(std::fabs(n[2]) > 0.9 ? Vec3{0, 1, 0} : Vec3{0, 0, 1}, n));
        v = cross(w, u);
    }
    auto turn = [&](Vec3& p) { const Vec3 q = sub(p, c); p = {dot(q, u), dot(q, v), dot(q, w)}; };
    for (auto& x : s.nodes) turn(x.p);
    for (auto& x : s.edges) { turn(x.a); turn(x.b); }
    for (auto& x : s.stems) { turn(x.p); turn(x.q); }

    const bool tilted = !s.stems.empty() || !s.planar;
    s.zoom = m.spec.zoom.value_or(1.0);
    s.az = m.spec.azimuth.value_or(tilted ? -20.0 : 0.0);
    s.el = m.spec.elevation.value_or(tilted ? 35.0 : 90.0);
    return s;
}

struct P2 { double x, y, depth; };

// A stem along the z axis is drawn upright on the screen (see gsp.js); one with its own direction stays in the scene.
bool upright(const Stem& t) {
    const Vec3 d = sub(t.q, t.p);
    return std::fabs(d[2]) >= 0.999 * std::sqrt(dot(d, d));
}

// the plane drawn under a planar graph: the bounding box of the nodes plus a margin
std::vector<Vec3> planeCorners(const Scene& s) {
    if (s.nodes.empty()) return {};
    Vec3 lo = s.nodes[0].p, hi = lo;
    for (const auto& n : s.nodes)
        for (int i = 0; i < 2; ++i) { lo[i] = std::min(lo[i], n.p[i]); hi[i] = std::max(hi[i], n.p[i]); }
    const double pad = 0.08 * std::max(hi[0] - lo[0], hi[1] - lo[1]);
    return {{lo[0] - pad, lo[1] - pad, 0}, {hi[0] + pad, lo[1] - pad, 0}, {hi[0] + pad, hi[1] + pad, 0}, {lo[0] - pad, hi[1] + pad, 0}};
}

P2 rotate(const Vec3& p, double az, double el) {
    const double a = az * kPi / 180, e = el * kPi / 180;
    const double x = std::cos(a) * p[0] - std::sin(a) * p[1], y = std::sin(a) * p[0] + std::cos(a) * p[1];
    return {x, y * std::sin(e) + p[2] * std::cos(e), p[2] * std::sin(e) - y * std::cos(e)};
}

std::string num(double v) {
    std::ostringstream o;
    o.precision(6);
    o << (std::isfinite(v) && std::fabs(v) > 1e-9 ? v : 0.0);
    return o.str();
}

std::string quote(const std::string& s) {
    static const char* hex = "0123456789abcdef";
    std::string o = "\"";
    for (unsigned char ch : s) {
        if (ch == '"' || ch == '\\') { o += '\\'; o += static_cast<char>(ch); }
        else if (ch < 0x20 || ch == '<' || ch == '>' || ch == '&') { o += "\\u00"; o += hex[ch >> 4]; o += hex[ch & 15]; }
        else o += static_cast<char>(ch);
    }
    return o + '"';
}

std::string vec(const Vec3& p) { return '[' + num(p[0]) + ',' + num(p[1]) + ',' + num(p[2]) + ']'; }

}  // namespace

bool planeNormal(const std::vector<Vec3>& pts, Vec3& n) {
    n = {0, 0, 1};
    if (pts.size() < 3) return true;
    const Vec3 p0 = pts[0];
    Vec3 a{0, 0, 0};
    for (const auto& p : pts) { const Vec3 d = sub(p, p0); if (dot(d, d) > dot(a, a)) a = d; }
    const double scale = std::sqrt(dot(a, a));
    if (scale == 0) return true;
    Vec3 best{0, 0, 0};
    for (const auto& p : pts) { const Vec3 c = cross(a, sub(p, p0)); if (dot(c, c) > dot(best, best)) best = c; }
    if (std::sqrt(dot(best, best)) < 1e-9 * scale * scale) {  // collinear
        n = std::fabs(a[2]) < 1e-9 * scale ? Vec3{0, 0, 1} : unit(cross(a, {0, 1, 0}));
        return true;
    }
    n = unit(best);
    int k = 0;
    for (int i = 1; i < 3; ++i) if (std::fabs(n[i]) > std::fabs(n[k])) k = i;
    if (n[k] < 0) n = {-n[0], -n[1], -n[2]};
    for (const auto& p : pts)
        if (std::fabs(dot(sub(p, p0), n)) > 1e-6 * scale) return false;
    return true;
}

// In a scene, a graph and its signal get one entry each: the graph in its node colour, the signal in the stem colour
// (index -(layer + 1), which hides the stems only).
namespace {
struct LegendEntry { int i; std::string label, color; };
std::vector<LegendEntry> legendList(const AxisModel& m, bool scene, const Scene* drawn) {
    std::vector<LegendEntry> out;
    for (size_t i = 0; i < m.layers.size(); ++i) {
        const Layer& l = m.layers[i];
        if (!l.prims || l.prims->empty()) continue;
        const std::string color = l.style.color ? l.style.color->toHex()
                                  : scene       ? std::string("#22b8d6")
                                                : "var(--gsp-c" + std::to_string(i % 8) + ")";
        const int layer = static_cast<int>(i);
        const bool graph = drawn && std::any_of(drawn->nodes.begin(), drawn->nodes.end(), [&](const Node& n) { return n.layer == layer; });
        out.push_back({layer, !l.label.empty() ? l.label : graph ? std::string("graph") : "plot " + std::to_string(i + 1), color});
        if (!drawn) continue;
        for (const Stem& t : drawn->stems) {
            if (t.layer != layer) continue;
            out.push_back({-(layer + 1), "signal", t.color.toHex()});
            break;
        }
    }
    return out;
}
}  // namespace

static std::string legendEntries(const AxisModel& m, bool scene, const Scene* drawn) {
    std::string o = "[";
    for (const LegendEntry& e : legendList(m, scene, drawn))
        o += std::string(o.size() > 1 ? "," : "") + "{\"i\":" + std::to_string(e.i) + ",\"label\":" + quote(e.label) + ",\"color\":" + quote(e.color) + "}";
    return o + "]";
}

std::string legendSvg(const AxisModel& model) {
    if (!model.spec.legend) return {};
    const bool drawScene = isScene(model);
    const Scene s = drawScene ? build(model) : Scene{};
    const auto entries = legendList(model, drawScene, drawScene ? &s : nullptr);
    if (entries.empty()) return {};
    std::size_t longest = 0;
    for (const auto& e : entries) {  // characters, not bytes: UTF-8 continuation bytes are skipped
        longest = std::max<std::size_t>(longest, std::count_if(e.label.begin(), e.label.end(), [](char c) { return (c & 0xC0) != 0x80; }));
    }
    const std::string pos = toString(model.spec.legendPosition);
    const double w = 44 + 7.0 * static_cast<double>(longest), h = 12 + 20.0 * static_cast<double>(entries.size());
    const double x = pos.find("left") != std::string::npos ? 12 : kW - w - 12;
    const double y = pos.rfind("bottom", 0) == 0 ? kH - h - 12 : 12;
    std::string o = "<g class=\"gsp-legend\" style=\"font-family:system-ui,sans-serif\"><rect x=\"" + num(x) + "\" y=\"" + num(y) + "\" width=\"" + num(w) + "\" height=\"" + num(h) +
                    "\" rx=\"6\" style=\"fill:var(--gsp-bg);stroke:var(--gsp-btn-line)\"/>\n";
    double cy = y + 16;
    for (const auto& e : entries) {
        o += "<line x1=\"" + num(x + 11) + "\" y1=\"" + num(cy) + "\" x2=\"" + num(x + 25) + "\" y2=\"" + num(cy) +
             "\" stroke-width=\"4\" stroke-linecap=\"round\" style=\"stroke:" + escapeHtml(e.color) + "\"/>\n";
        o += "<text x=\"" + num(x + 33) + "\" y=\"" + num(cy) + "\" dy=\"0.35em\">" + escapeHtml(e.label) + "</text>\n";
        cy += 20;
    }
    return o + "</g>\n";
}

std::string legendJson(const AxisModel& model, bool scene) { return legendEntries(model, scene, nullptr); }

namespace {
// How a scene looks.  Used by svgBody() and sent to gsp.js in the scene JSON.
struct Tone { double offset, multiply, add; };
constexpr Tone kBall[] = {{0, 1, 0.45}, {0.45, 1.05, 0}, {1, 0.45, 0}};
constexpr double kBallCx = 0.35, kBallCy = 0.3, kBallR = 0.75;
constexpr double kPlane = 0.05, kGridOpacity = 0.16, kVeil = 0.6;
constexpr int kGrid = 10;

std::string styleJson() {
    std::ostringstream o;
    o << "{\"ball\":{\"cx\":" << num(kBallCx) << ",\"cy\":" << num(kBallCy) << ",\"r\":" << num(kBallR) << ",\"stops\":[";
    for (const Tone& t : kBall) o << (&t == kBall ? "" : ",") << '[' << num(t.offset) << ',' << num(t.multiply) << ',' << num(t.add) << ']';
    o << "]},\"plane\":" << num(kPlane) << ",\"grid\":" << kGrid << ",\"gridOpacity\":" << num(kGridOpacity) << ",\"veil\":" << num(kVeil) << '}';
    return o.str();
}
}  // namespace

std::string json(const AxisModel& model) {
    const Scene s = build(model);
    std::ostringstream o;
    o << "{\"az\":" << num(s.az) << ",\"el\":" << num(s.el) << ",\"zoom\":" << num(s.zoom) << ",\"planar\":" << (s.planar ? "true" : "false") << ",\"nodes\":[";
    for (size_t i = 0; i < s.nodes.size(); ++i) {
        const auto& n = s.nodes[i];
        o << (i ? "," : "") << "{\"p\":" << vec(n.p) << ",\"c\":" << quote(n.color.toHex()) << ",\"t\":" << quote(n.tint.toHex())
          << ",\"tip\":" << quote(n.tip) << ",\"s\":" << quote(n.text) << ",\"r\":" << num(n.r) << ",\"l\":" << n.layer << ",\"op\":" << num(n.opacity) << ",\"at\":" << vec(n.at) << '}';
    }
    o << "],\"edges\":[";
    for (size_t i = 0; i < s.edges.size(); ++i) o << (i ? "," : "") << '[' << vec(s.edges[i].a) << ',' << vec(s.edges[i].b) << ',' << s.edges[i].layer
                                                    << ',' << s.edges[i].source << ',' << s.edges[i].target << ',' << (s.edges[i].directed ? 1 : 0) << ',' << num(s.edges[i].width) << ']';
    o << "],\"stems\":[";
    for (size_t i = 0; i < s.stems.size(); ++i) {
        const auto& t = s.stems[i];
        o << (i ? "," : "") << "{\"p\":" << vec(t.p) << ",\"q\":" << vec(t.q) << ",\"c\":" << quote(t.color.toHex())
          << ",\"s\":" << quote(t.label) << ",\"r\":" << num(t.r) << ",\"l\":" << t.layer << '}';
    }
    o << "],\"style\":" << styleJson() << ",\"barMax\":" << num(s.barMax) << ",\"barMin\":" << num(s.barMin) << ",\"bar\":[";
    for (size_t i = 0; i < s.bar.size(); ++i) o << (i ? "," : "") << quote(s.bar[i].toHex());
    o << "],\"ui\":{\"toolbar\":\"" << (model.spec.toolbar ? (*model.spec.toolbar ? "on" : "off") : "auto") << "\",\"legend\":" << (model.spec.legend ? "true" : "false")
      << ",\"legendPos\":\"" << toString(model.spec.legendPosition) << "\",\"entries\":" << legendEntries(model, true, &s) << "}}";
    return o.str();
}

std::string svgBody(const AxisModel& model) {
    const Scene s = build(model);
    // the same framing as fit() in gsp.js: the pivot stays at the centre and one scale holds the graph at every angle
    const std::vector<Vec3> corners = s.planar && s.el <= 80 ? planeCorners(s) : std::vector<Vec3>();
    std::vector<Vec3> points = corners;
    for (const auto& n : s.nodes) points.push_back(n.p);
    for (const auto& t : s.stems)
        if (!upright(t)) points.push_back(t.q);
    double radius = 1e-9;
    for (const Vec3& p : points) radius = std::max(radius, std::sqrt(dot(p, p)));
    const double dist = 4 * radius;
    auto fitScale = [&](const P2& q) { return dist / std::max(dist - q.depth, 0.25 * dist); };
    double ex = 1e-9, ey = 1e-9;
    for (int az = 0; az < 360; az += 15) {
        for (int el = 0; el <= 90; el += 15) {
            for (const Vec3& p : points) {
                const P2 q = rotate(p, az, el);
                ex = std::max(ex, std::fabs(q.x) * fitScale(q));
                ey = std::max(ey, std::fabs(q.y) * fitScale(q));
            }
            for (const auto& t : s.stems) {  // room for the tips of the upright stems
                if (!upright(t)) continue;
                const P2 q = rotate(t.p, az, el);
                ey = std::max(ey, std::fabs((q.y + t.q[2] - t.p[2]) * fitScale(q)));
            }
        }
    }
    const double right = s.bar.empty() ? 0 : 70;
    const double k = std::min((kW - 60 - right) / (2 * ex), (kH - 50) / (2 * ey));
    // zooming moves the camera towards the pivot (up to 2.8), beyond that it only magnifies
    const double zoomed = dist / std::min(s.zoom, 2.8);
    auto scaleAt = [&](const P2& q) { return s.zoom * zoomed / std::max(zoomed - q.depth, 0.25 * zoomed); };
    auto map = [&](const Vec3& p) {
        P2 q = rotate(p, s.az, s.el);
        const double f = scaleAt(q);
        q.x = (kW - right) / 2 + q.x * f * k;
        q.y = kH / 2 - q.y * f * k;
        return q;
    };
    auto line = [](const P2& a, const P2& b, const std::string& color, double width) {
        return "<line x1=\"" + num(a.x) + "\" y1=\"" + num(a.y) + "\" x2=\"" + num(b.x) + "\" y2=\"" + num(b.y) +
               "\" stroke-linecap=\"round\" stroke-width=\"" + num(width) + "\" style=\"stroke:" + escapeHtml(color) + "\"/>\n";
    };
    auto text = [](double x, double y, const std::string& t, const std::string& color, double size) {
        return "<text x=\"" + num(x) + "\" y=\"" + num(y) + "\" dy=\"0.35em\" text-anchor=\"middle\" style=\"fill:" +
               escapeHtml(color) + ";font-size:" + num(size) + "px;pointer-events:none\">" + escapeHtml(t) + "</text>\n";
    };

    // shaded balls, one radial gradient per colour (the same tones as toSvg in gsp.js)
    std::map<std::string, std::string> balls;
    auto ball = [&](const std::string& hex) {
        std::string id = "gsp-ball-" + hex.substr(1);
        if (!balls.count(id)) {
            auto tone = [&](double mul, double add) {
                std::string rgb = "rgb(";
                for (int i = 0; i < 3; ++i) {
                    const double v = std::stoi(hex.substr(1 + 2 * i, 2), nullptr, 16) / 255.0;
                    rgb += std::to_string(static_cast<int>(std::lround(255 * std::min(1.0, v * mul + add)))) + (i < 2 ? "," : ")");
                }
                return rgb;
            };
            std::string gradient = "<radialGradient id=\"" + id + "\" cx=\"" + num(kBallCx) + "\" cy=\"" + num(kBallCy) + "\" r=\"" + num(kBallR) + "\">";
            for (const Tone& t : kBall) gradient += "<stop offset=\"" + num(t.offset) + "\" stop-color=\"" + tone(t.multiply, t.add) + "\"/>";
            balls[id] = gradient + "</radialGradient>";
        }
        return "url(#" + id + ")";
    };

    std::ostringstream o;
    o << "<g style=\"font-family:system-ui,sans-serif\">";
    // the plane under the stems; without stems it fades out towards the top view
    const double shade = kPlane * (!s.stems.empty() ? 1.0 : std::min(1.0, (90 - s.el) / 30));
    if (s.planar && shade > 0 && !s.nodes.empty()) {
        o << "<polygon style=\"fill:var(--gsp-fg);fill-opacity:" << num(shade) << "\" points=\"";
        for (const Vec3& c : planeCorners(s)) {
            const P2 q = map(c);
            o << num(q.x) << ',' << num(q.y) << ' ';
        }
        o << "\"/>\n";
        // the floor grid, projected with the same camera
        const auto corner = planeCorners(s);
        auto segment = [&](const Vec3& from, const Vec3& to) {
            const P2 a = map(from), b = map(to);
            o << 'M' << num(a.x) << ' ' << num(a.y) << 'L' << num(b.x) << ' ' << num(b.y);
        };
        const double x0 = corner[0][0], y0 = corner[0][1], x1 = corner[2][0], y1 = corner[2][1];
        const double step = std::max(x1 - x0, y1 - y0) / kGrid;  // square cells, as in gsp.js
        o << "<path class=\"gsp-grid\" fill=\"none\" style=\"stroke:var(--gsp-fg);stroke-opacity:" << num(kGridOpacity * shade / kPlane) << "\" d=\"";
        if (step > 0) {
            for (double i = std::ceil(x0 / step); i * step <= x1; ++i) segment({i * step, y0, 0}, {i * step, y1, 0});
            for (double j = std::ceil(y0 / step); j * step <= y1; ++j) segment({x0, j * step, 0}, {x1, j * step, 0});
        }
        o << "\"/>\n";
    }
    // many edges are drawn translucent, so that the graph stays readable (as in gsp.js)
    const double opacity = std::max(0.25, std::min(1.0, std::sqrt(200.0 / std::max<std::size_t>(1, s.edges.size()))));
    o << "<g opacity=\"" << num(opacity) << "\">";
    std::set<std::pair<int, int>> arcs;  // to find the pairs u->v, v->u
    for (const auto& e : s.edges)
        if (e.directed) arcs.emplace(e.source, e.target);
    // arrow heads are depth sorted with the nodes, so that a nearer ball hides them
    std::vector<std::pair<double, std::string>> heads;
    auto arrow = [&](const Vec3& base, const Vec3& tip, double radius3) {
        const Vec3 d = sub(tip, base);
        const double h = std::sqrt(dot(d, d));
        if (h <= 0) return;
        const Vec3 u{d[0] / h, d[1] / h, d[2] / h};
        const double flat = std::hypot(u[0], u[1]);
        const Vec3 e1 = flat > 1e-6 ? Vec3{u[1] / flat, -u[0] / flat, 0}
                                    : Vec3{0, u[2] / std::hypot(u[1], u[2]), -u[1] / std::hypot(u[1], u[2])};
        const Vec3 e2{u[1] * e1[2] - u[2] * e1[1], u[2] * e1[0] - u[0] * e1[2], u[0] * e1[1] - u[1] * e1[0]};
        constexpr int kSides = 14;
        auto radial = [&](double a) {
            return Vec3{e1[0] * std::cos(a) + e2[0] * std::sin(a), e1[1] * std::cos(a) + e2[1] * std::sin(a), e1[2] * std::cos(a) + e2[2] * std::sin(a)};
        };
        auto rim = [&](const Vec3& r) { return Vec3{base[0] + r[0] * radius3, base[1] + r[1] * radius3, base[2] + r[2] * radius3}; };
        std::vector<std::pair<double, std::string>> faces;
        auto face = [&](const Vec3& pa, const Vec3& pb, const Vec3& pc, const Vec3& normal) {
            const P2 a = map(pa), b = map(pb), c = map(pc), n = rotate(normal, s.az, s.el);
            const double nl = std::sqrt(n.x * n.x + n.y * n.y + n.depth * n.depth);
            const double lit = std::max(0.0, (-0.5 * n.x + 0.6 * n.y + 0.62 * n.depth) / (nl > 0 ? nl : 1));
            const std::string points = num(a.x) + "," + num(a.y) + " " + num(b.x) + "," + num(b.y) + " " + num(c.x) + "," + num(c.y);
            auto poly = [&](const char* colour, double alpha) {
                return "<polygon points=\"" + points + "\" style=\"fill:" + colour + ";fill-opacity:" + num(alpha) + "\"/>";
            };
            std::string out = poly("var(--gsp-edge)", opacity) + poly("#000000", 0.55 * (1 - std::min(1.0, lit)) * opacity);
            if (lit > 0.7) out += poly("#ffffff", 0.45 * std::pow(lit, 6) * opacity);
            faces.emplace_back((a.depth + b.depth + c.depth) / 3, std::move(out));
        };
        for (int i = 0; i < kSides; ++i) {
            const double a0 = 2 * kPi * i / kSides, a1 = 2 * kPi * (i + 1) / kSides;
            const Vec3 m = radial((a0 + a1) / 2), p0 = rim(radial(a0)), p1 = rim(radial(a1));
            face(tip, p0, p1, {m[0] * h + u[0] * radius3, m[1] * h + u[1] * radius3, m[2] * h + u[2] * radius3});
            face(base, p1, p0, {-u[0], -u[1], -u[2]});
        }
        std::stable_sort(faces.begin(), faces.end(), [](const auto& x, const auto& y) { return x.first < y.first; });
        std::string cone = "<g class=\"gsp-arrow\">";
        for (const auto& f : faces) cone += f.second;
        const Vec3 middle{(base[0] + tip[0]) / 2, (base[1] + tip[1]) / 2, (base[2] + tip[2]) / 2};
        heads.emplace_back(map(middle).depth + 1e-6, cone + "</g>\n");
    };
    std::map<int, std::vector<std::size_t>> links;  // node -> its edges that are not self loops
    for (std::size_t i = 0; i < s.edges.size(); ++i) {
        const auto& e = s.edges[i];
        if (e.source == e.target) continue;
        links[e.source].push_back(i);
        links[e.target].push_back(i);
    }
    for (const auto& e : s.edges) {
        const P2 a = map(e.a), b = map(e.b);
        if (e.source < 0 || e.source != e.target) {
            // from surface to surface of the balls; u->v and v->u run side by side (as in gsp.js)
            const Vec3 v = sub(e.b, e.a);
            const double len = std::sqrt(dot(v, v));
            if (len <= 0) continue;
            const Vec3 u{v[0] / len, v[1] / len, v[2] / len};
            const double r0 = e.source >= 0 ? s.nodes[e.source].r / k : 0, r1 = e.target >= 0 ? s.nodes[e.target].r / k : 0;
            const double side = e.directed && arcs.count({e.target, e.source}) ? 0.45 * std::min(r0, r1) : 0;
            const double flat = std::hypot(u[0], u[1]);
            const Vec3 across = flat > 1e-6 ? Vec3{u[1] / flat, -u[0] / flat, 0} : Vec3{0, 1, 0};
            double t0 = std::sqrt(std::max(0.0, r0 * r0 - side * side)), t1 = std::sqrt(std::max(0.0, r1 * r1 - side * side));
            if (len <= t0 + t1) t0 = t1 = 0;
            auto along = [&](double t) { return Vec3{e.a[0] + across[0] * side + u[0] * t, e.a[1] + across[1] * side + u[1] * t, e.a[2] + across[2] * side + u[2] * t}; };
            double end = len - t1;
            if (e.directed && e.target >= 0) {
                const double h = std::min(0.875 * r1, 0.45 * std::max(0.0, len - t0 - t1));
                const Vec3 tip = along(end);
                end -= h;
                arrow(along(end), tip, 0.43 * h);
            }
            const P2 from = map(along(t0)), to = map(along(end));
            o << line(from, to, "var(--gsp-edge)", e.width * (scaleAt(from) + scaleAt(to)) / 2);
            continue;
        }
        // a self loop, as in gsp.js: away from the node's other edges
        double ux = 0, uy = 0;
        for (const std::size_t i : links[e.source]) {
            const auto& other = s.edges[i];
            const Vec3 w = sub(other.source == e.source ? other.b : other.a, e.a);
            const double len = std::sqrt(dot(w, w));
            if (len > 0) { ux -= w[0] / len; uy -= w[1] / len; }
        }
        const double ul = std::hypot(ux, uy);
        if (ul > 1e-6) { ux /= ul; uy /= ul; } else { ux = 0; uy = 1; }
        const double R = s.nodes[e.source].r / k;
        auto out = [&](double side, double reach) {  // the direction (u + side * 0.75 * normal), normalised
            const double dx = ux + side * 0.75 * uy, dy = uy - side * 0.75 * ux, l = std::hypot(dx, dy);
            return map({e.a[0] + dx / l * reach * R, e.a[1] + dy / l * reach * R, e.a[2]});
        };
        const P2 p0 = out(1, 1), p1 = out(1, 4.2), p2 = out(-1, 4.2), p3 = out(-1, 1);
        o << "<path fill=\"none\" style=\"stroke:var(--gsp-edge)\" stroke-width=\"" << num(e.width * scaleAt(a)) << "\" d=\"M"
          << num(p0.x) << ' ' << num(p0.y) << 'C' << num(p1.x) << ' ' << num(p1.y) << ' ' << num(p2.x) << ' ' << num(p2.y) << ' '
          << num(p3.x) << ' ' << num(p3.y) << "\"/>\n";
        if (e.directed) {  // the head sits where the loop comes back
            auto point = [&](double side, double reach) {
                const double dx = ux + side * 0.75 * uy, dy = uy - side * 0.75 * ux, l = std::hypot(dx, dy);
                return Vec3{e.a[0] + dx / l * reach * R, e.a[1] + dy / l * reach * R, e.a[2]};
            };
            const Vec3 c0 = point(1, 1), c1 = point(1, 4.2), c2 = point(-1, 4.2), c3 = point(-1, 1);
            auto at = [&](double t) {
                const double m = 1 - t;
                Vec3 p;
                for (int i = 0; i < 3; ++i) p[i] = m * m * m * c0[i] + 3 * m * m * t * c1[i] + 3 * m * t * t * c2[i] + t * t * t * c3[i];
                return p;
            };
            const double h = 0.75 * R;
            double end = 1;
            for (; end > 0.5; end -= 0.01) {
                const Vec3 d = sub(at(end), c3);
                if (std::sqrt(dot(d, d)) >= h) break;
            }
            arrow(at(end), c3, 0.43 * h);
        }
    }
    o << "</g>";

    // nodes and stems, far to near
    struct Item { double depth; std::string svg; };
    std::vector<Item> items;
    for (auto& head : heads) items.push_back({head.first, std::move(head.second)});
    for (const auto& n : s.nodes) {
        const P2 q = map(n.p);
        const double f = scaleAt(q);
        const Color& fill = n.color;
        const double haze = std::max(0.7, std::min(1.0, 1 - (1 - f / s.zoom) * 2));
        const double alpha = haze * (n.opacity >= 0 ? n.opacity : s.stems.empty() ? 1.0 : 0.65);
        std::string g = "<g opacity=\"" + num(alpha) + "\"><circle cx=\"" + num(q.x) + "\" cy=\"" + num(q.y) + "\" r=\"" + num(n.r * f) +
                        "\" style=\"" + "fill:" + ball(fill.toHex()) + "\"><title>" +
                        escapeHtml(n.tip) + "</title></circle>\n";
        // the half of a ball below the floor is veiled (as `cut` in gsp.js)
        const double r = n.r * f, cut = std::sin(s.el * kPi / 180);
        if (s.planar && shade > 0 && std::fabs(n.p[2]) < 0.5 * n.r / k && cut < 0.999) {
            g += "<path d=\"M" + num(q.x - r) + " " + num(q.y) + "A" + num(r) + " " + num(r * cut) + " 0 0 0 " + num(q.x + r) + " " + num(q.y) +
                 "A" + num(r) + " " + num(r) + " 0 0 1 " + num(q.x - r) + " " + num(q.y) + "Z\" style=\"fill:var(--gsp-bg);fill-opacity:" + num(kVeil) + ";pointer-events:none\"/>\n";
        }
        g += "</g>";
        if (!n.text.empty() && n.r * f >= 7) {
            // dark text on light fills, white on dark ones
            g += text(q.x, q.y, n.text, fill.isDark() ? "#ffffff" : "#111827", std::min(n.r * 0.9, 14.0 * std::max(1.0, n.r / 16)) * f);
        }
        items.push_back({q.depth, std::move(g)});
    }
    for (const auto& t : s.stems) {
        const P2 a = map(t.p);
        P2 b = map(t.q);
        if (upright(t)) b = {a.x, a.y - (t.q[2] - t.p[2]) * k * scaleAt(a), a.depth};
        const double dx = b.x - a.x, dy = b.y - a.y, len = std::hypot(dx, dy);
        // from the centre of the node, behind the ball, as in gsp.js
        const double ux = len > 1e-9 ? dx / len : 0, uy = len > 1e-9 ? dy / len : -1;
        const double fa = scaleAt(a), fb = scaleAt(b);
        std::string g = line(a, b, t.color.toHex(), 1.5 * (fa + fb)) + "<circle cx=\"" + num(b.x) + "\" cy=\"" + num(b.y) +
                        "\" r=\"" + num(4 * fb) + "\" style=\"fill:" + ball(t.color.toHex()) + "\"/>\n";
        const std::string pale = "<g opacity=\"" + num(std::max(0.7, std::min(1.0, 1 - (1 - fa / s.zoom) * 2))) + "\">";
        items.push_back({a.depth - 1e-6, pale + g + "</g>"});
        if (t.label.empty()) continue;
        const double reach = std::max(len, t.r * fa) + 14 * fb;
        items.push_back({a.depth + 1e-6, pale + text(a.x + ux * reach, a.y + uy * reach, t.label, t.color.toHex(), 12 * fb) + "</g>"});
    }
    std::stable_sort(items.begin(), items.end(), [](const Item& a, const Item& b) { return a.depth < b.depth; });
    o << "<defs>";
    for (const auto& gradient : balls) o << gradient.second;
    o << "</defs>";
    for (const auto& i : items) o << i.svg;

    if (!s.bar.empty() && (s.stems.empty() || (!s.nodes.empty() && s.nodes[0].color == s.nodes[0].tint))) {
        const double x = kW - 56, y = 130, h = 240, step = h / s.bar.size();
        for (size_t i = 0; i < s.bar.size(); ++i)
            o << "<rect x=\"" << num(x) << "\" y=\"" << num(y + h - (i + 1) * step) << "\" width=\"12\" height=\"" << num(step + 0.5)
              << "\" style=\"fill:" << s.bar[i].toHex() << "\"/>\n";
        const char* fg = "var(--gsp-fg)";
        o << text(x + 6, y - 12, (s.barMin == -s.barMax ? "+" : "") + num(std::round(s.barMax * 1000) / 1000), fg, 11)
          << text(x + 6, y + h + 12, num(std::round(s.barMin * 1000) / 1000), fg, 11);
    }
    o << "</g>";
    return o.str();
}

}  // namespace gsp::scene
