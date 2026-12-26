#include "Scene.h"

#include <algorithm>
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

struct Node { Vec3 p; Color color, tint; std::string tip, text; double r; int layer = 0; double opacity = -1; };
struct Edge { Vec3 a, b; int layer = 0; int source = -1, target = -1; bool directed = false; double width = 2; };
struct Stem { Vec3 p, q; Color color; std::string label; double r; int layer = 0; };

struct Scene {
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
// (entry -(layer + 1), which hides the stems only).
static std::string legendEntries(const AxisModel& m, bool scene, const Scene* drawn) {
    std::string o = "[";
    bool first = true;
    for (size_t i = 0; i < m.layers.size(); ++i) {
        const Layer& l = m.layers[i];
        if (!l.prims || l.prims->empty()) continue;
        const std::string color = l.style.color ? l.style.color->toHex()
                                  : scene       ? std::string("#22b8d6")
                                                : "var(--gsp-c" + std::to_string(i % 8) + ")";
        const int layer = static_cast<int>(i);
        const bool graph = drawn && std::any_of(drawn->nodes.begin(), drawn->nodes.end(), [&](const Node& n) { return n.layer == layer; });
        const std::string label = !l.label.empty() ? l.label : graph ? std::string("graph") : "plot " + std::to_string(i + 1);
        o += std::string(first ? "" : ",") + "{\"i\":" + std::to_string(i) + ",\"label\":" + quote(label) + ",\"color\":" + quote(color) + "}";
        first = false;
        if (!drawn) continue;
        for (const Stem& t : drawn->stems) {
            if (t.layer != layer) continue;
            o += ",{\"i\":" + std::to_string(-(layer + 1)) + ",\"label\":\"signal\",\"color\":" + quote(t.color.toHex()) + "}";
            break;
        }
    }
    return o + "]";
}

std::string legendJson(const AxisModel& model, bool scene) { return legendEntries(model, scene, nullptr); }

std::string json(const AxisModel& model) {
    const Scene s = build(model);
    std::ostringstream o;
    o << "{\"az\":" << num(s.az) << ",\"el\":" << num(s.el) << ",\"planar\":" << (s.planar ? "true" : "false") << ",\"nodes\":[";
    for (size_t i = 0; i < s.nodes.size(); ++i) {
        const auto& n = s.nodes[i];
        o << (i ? "," : "") << "{\"p\":" << vec(n.p) << ",\"c\":" << quote(n.color.toHex()) << ",\"t\":" << quote(n.tint.toHex())
          << ",\"tip\":" << quote(n.tip) << ",\"s\":" << quote(n.text) << ",\"r\":" << num(n.r) << ",\"l\":" << n.layer << ",\"op\":" << num(n.opacity) << '}';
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
    o << "],\"barMax\":" << num(s.barMax) << ",\"barMin\":" << num(s.barMin) << ",\"bar\":[";
    for (size_t i = 0; i < s.bar.size(); ++i) o << (i ? "," : "") << quote(s.bar[i].toHex());
    o << "],\"ui\":{\"toolbar\":\"" << (model.spec.toolbar ? (*model.spec.toolbar ? "on" : "off") : "auto") << "\",\"legend\":" << (model.spec.legend ? "true" : "false")
      << ",\"legendPos\":\"" << toString(model.spec.legendPosition) << "\",\"entries\":" << legendEntries(model, true, &s) << "}}";
    return o.str();
}

std::string svgBody(const AxisModel& model) {
    const Scene s = build(model);
    // fit the projected scene into the viewBox
    double x0 = 0, x1 = 0, y0 = 0, y1 = 0;
    // perspective, as in gsp.js: the camera distance follows the size of the data
    double radius = 1e-9;
    auto reach = [&](const Vec3& p) { radius = std::max(radius, std::sqrt(dot(p, p))); };
    for (const auto& n : s.nodes) reach(n.p);
    for (const auto& t : s.stems)
        if (!upright(t)) reach(t.q);
    if (s.planar && (s.el <= 80 || !s.stems.empty()))
        for (const Vec3& c : planeCorners(s)) reach(c);
    const double dist = 4 * radius;
    auto scaleAt = [&](const P2& q) { return dist / std::max(dist - q.depth, 0.25 * dist); };
    auto view = [&](const Vec3& p) {
        P2 q = rotate(p, s.az, s.el);
        const double f = scaleAt(q);
        q.x *= f;
        q.y *= f;
        return q;
    };
    auto grow = [&](const Vec3& p) {
        const P2 q = view(p);
        x0 = std::min(x0, q.x); x1 = std::max(x1, q.x);
        y0 = std::min(y0, q.y); y1 = std::max(y1, q.y);
    };
    for (const auto& n : s.nodes) grow(n.p);
    for (const auto& t : s.stems) {
        if (!upright(t)) {
            grow(t.q);
            continue;
        }
        const P2 q = view(t.p);  // room for the tip
        const double y = q.y + (t.q[2] - t.p[2]) * scaleAt(rotate(t.p, s.az, s.el));
        y0 = std::min(y0, y);
        y1 = std::max(y1, y);
    }
    if (s.planar && (s.el <= 80 || !s.stems.empty()))
        for (const Vec3& c : planeCorners(s)) grow(c);
    const double right = s.bar.empty() ? 0 : 70;
    const double k = std::min((kW - 120 - right) / std::max(x1 - x0, 1e-9), (kH - 110) / std::max(y1 - y0, 1e-9));
    auto map = [&](const Vec3& p) {
        const P2 q = view(p);
        return P2{(kW - right) / 2 + (q.x - (x0 + x1) / 2) * k, kH / 2 - (q.y - (y0 + y1) / 2) * k, q.depth};
    };
    auto line = [](const P2& a, const P2& b, const std::string& color, double width) {
        return "<line x1=\"" + num(a.x) + "\" y1=\"" + num(a.y) + "\" x2=\"" + num(b.x) + "\" y2=\"" + num(b.y) +
               "\" stroke-linecap=\"round\" stroke-width=\"" + num(width) + "\" style=\"stroke:" + escapeHtml(color) + "\"/>\n";
    };
    auto text = [](double x, double y, const std::string& t, const std::string& color, double size) {
        return "<text x=\"" + num(x) + "\" y=\"" + num(y) + "\" dy=\"0.35em\" text-anchor=\"middle\" style=\"fill:" +
               escapeHtml(color) + ";font-size:" + num(size) + "px;pointer-events:none\">" + escapeHtml(t) + "</text>\n";
    };

    std::ostringstream o;
    // the plane under the stems; without stems it fades out towards the top view
    const double shade = !s.stems.empty() ? 0.05 : 0.05 * std::min(1.0, (90 - s.el) / 30);
    if (s.planar && shade > 0 && !s.nodes.empty()) {
        o << "<polygon style=\"fill:var(--gsp-fg);fill-opacity:" << num(shade) << "\" points=\"";
        for (const Vec3& c : planeCorners(s)) {
            const P2 q = map(c);
            o << num(q.x) << ',' << num(q.y) << ' ';
        }
        o << "\"/>\n";
    }
    // many edges are drawn translucent, so that the graph stays readable (as in gsp.js)
    const double opacity = std::max(0.25, std::min(1.0, std::sqrt(200.0 / std::max<std::size_t>(1, s.edges.size()))));
    o << "<g opacity=\"" << num(opacity) << "\">";
    for (const auto& e : s.edges) {
        const P2 a = map(e.a), b = map(e.b);
        if (e.source < 0 || e.source != e.target) {
            o << line(a, b, "var(--gsp-edge)", e.width * (scaleAt(a) + scaleAt(b)) / 2);
            continue;
        }
        // a self loop, as in gsp.js: away from the node's other edges
        double ux = 0, uy = 0;
        for (const auto& other : s.edges) {
            if (other.source == other.target || (other.source != e.source && other.target != e.source)) continue;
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
    }
    o << "</g>";

    // nodes and stems, far to near
    struct Item { double depth; std::string svg; };
    std::vector<Item> items;
    for (const auto& n : s.nodes) {
        const P2 q = map(n.p);
        const double f = scaleAt(q);
        const Color& fill = n.color;
        std::string g = "<circle cx=\"" + num(q.x) + "\" cy=\"" + num(q.y) + "\" r=\"" + num(n.r * f) +
                        "\" stroke-width=\"1.2\" style=\"stroke:var(--gsp-stroke);" + (n.opacity >= 0 ? "fill-opacity:" + num(n.opacity) + ";" : s.stems.empty() ? std::string() : std::string("fill-opacity:.65;")) + "fill:" + fill.toHex() + "\"><title>" +
                        escapeHtml(n.tip) + "</title></circle>\n";
        if (!n.text.empty()) {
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
                        "\" r=\"" + num(4 * fb) + "\" style=\"fill:" + t.color.toHex() + "\"/>\n";
        items.push_back({a.depth - 1e-6, std::move(g)});
        if (t.label.empty()) continue;
        const double reach = std::max(len, t.r * fa) + 14 * fb;
        items.push_back({a.depth + 1e-6, text(a.x + ux * reach, a.y + uy * reach, t.label, t.color.toHex(), 12 * fb)});
    }
    std::stable_sort(items.begin(), items.end(), [](const Item& a, const Item& b) { return a.depth < b.depth; });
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
    return o.str();
}

}  // namespace gsp::scene
