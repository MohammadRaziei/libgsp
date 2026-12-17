//
// Implementation of include/libgsp/plotting/Types.h
//

#include "libgsp/plotting/Types.h"

#include <algorithm>
#include <cctype>
#include <unordered_map>

namespace gsp {

const char* toString(PrimitiveKind k) {
    switch (k) {
        case PrimitiveKind::Point: return "Point";
        case PrimitiveKind::Segment: return "Segment";
        case PrimitiveKind::Stem: return "Stem";
        case PrimitiveKind::Text: return "Text";
        case PrimitiveKind::Custom: return "Custom";
    }
    return "?";
}

const char* toString(Theme t) {
    switch (t) {
        case Theme::Auto: return "auto";
        case Theme::Light: return "light";
        case Theme::Dark: return "dark";
    }
    return "auto";
}

const char* toString(AssetMode m) { return m == AssetMode::Inline ? "inline" : "linked"; }

void extendBounds(Bounds& b, const Primitive& p) {
    struct V {
        Bounds& b;
        void operator()(const prim::Point& v) const { b.extend(v.x, v.y, v.z); }
        void operator()(const prim::Segment& v) const {
            b.extend(v.x0, v.y0, v.z0);
            b.extend(v.x1, v.y1, v.z1);
        }
        void operator()(const prim::Stem& v) const {
            if (v.on_z) {
                b.extend(v.x, v.y, v.base);
                b.extend(v.x, v.y, v.z);
            } else {
                b.extend(v.x, v.base, v.z);
                b.extend(v.x, v.y, v.z);
            }
        }
        void operator()(const prim::Text& v) const { b.extend(v.x, v.y, v.z); }
        void operator()(const prim::Custom& v) const { b.extend(v.x, v.y, v.z); }
    };
    std::visit(V{b}, p);
}

Bounds boundsOf(const std::vector<Primitive>& prims) {
    Bounds b;
    for (const auto& p : prims) extendBounds(b, p);
    return b;
}

void Fragment::append(const Fragment& o) {
    html += o.html;
    assets.insert(assets.end(), o.assets.begin(), o.assets.end());
    if (!o.init_js.empty()) {
        if (!init_js.empty()) init_js += '\n';
        init_js += o.init_js;
    }
    warnings.insert(warnings.end(), o.warnings.begin(), o.warnings.end());
}

std::string escapeHtml(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '&': out += "&amp;"; break;
            case '<': out += "&lt;"; break;
            case '>': out += "&gt;"; break;
            case '"': out += "&quot;"; break;
            case '\'': out += "&#39;"; break;
            default: out += c;
        }
    }
    return out;
}

std::string cssIdent(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-';
        out += ok ? c : '_';
    }
    if (out.empty()) out = "_";
    return out;
}

namespace {

// Text placed inside <script>/<style> must not be able to close the element.
std::string safeForRawText(const std::string& s, const char* tag) {
    const std::string needle = std::string("</") + tag;
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        bool match = false;
        if (s[i] == '<' && i + needle.size() <= s.size() && s[i + 1] == '/') {
            match = true;
            for (size_t k = 2; k < needle.size(); ++k) {
                if (std::tolower(static_cast<unsigned char>(s[i + k])) != needle[k]) {
                    match = false;
                    break;
                }
            }
        }
        if (match) {
            out += "<\\/";
            i += 2;
        } else {
            out += s[i++];
        }
    }
    return out;
}

}  // namespace

std::string assetTag(const Asset& a, AssetMode mode, std::vector<std::string>* warnings) {
    const bool embed_ok = mode == AssetMode::Inline && a.data && !a.is_gzip;
    if (mode == AssetMode::Inline && !embed_ok && warnings) {
        warnings->push_back("asset '" + a.key +
                            (a.data ? "' is gzip-compressed and cannot be inlined; linked instead"
                                    : "' has no data to inline; linked instead"));
    }
    const std::string url = escapeHtml(a.url.empty() ? "/assets/" + a.key : a.url);
    switch (a.kind) {
        case AssetKind::Script:
        case AssetKind::ScriptModule: {
            const std::string type = a.kind == AssetKind::ScriptModule ? " type=\"module\"" : "";
            if (embed_ok) return "<script" + type + " data-gsp-asset=\"" + escapeHtml(a.key) + "\">" + safeForRawText(*a.data, "script") + "</script>\n";
            return "<script" + type + " src=\"" + url + "\"></script>\n";
        }
        case AssetKind::Style:
            if (embed_ok) return "<style data-gsp-asset=\"" + escapeHtml(a.key) + "\">" + safeForRawText(*a.data, "style") + "</style>\n";
            return "<link rel=\"stylesheet\" href=\"" + url + "\">\n";
        case AssetKind::Other:
            break;
    }
    return {};
}

std::vector<Asset> uniqueAssets(const std::vector<Asset>& assets) {
    std::vector<Asset> out;
    std::unordered_map<std::string, size_t> pos;
    for (const auto& a : assets) {
        auto it = pos.find(a.key);
        if (it == pos.end()) {
            pos.emplace(a.key, out.size());
            out.push_back(a);
        } else if (!out[it->second].data && a.data) {
            out[it->second].data = a.data;
            out[it->second].is_gzip = a.is_gzip;
        }
    }
    return out;
}

}  // namespace gsp
