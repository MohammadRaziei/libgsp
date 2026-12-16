#ifndef LIBGSP_FORMAT_H
#define LIBGSP_FORMAT_H
#pragma once

// gsp::format("x={} y={:.5g}", x, y): the `{}` placeholders of the old fmt calls, on top of std::ostream.
// ponytail: only `{}`, `{{`, `}}` and `{:.<N>g|e|f}` are understood (what libgsp used); anything else is printed as written.
// Upgrade path: a general `httpp::format` in httpp, then drop this header.

#include <iomanip>
#include <sstream>
#include <string>
#include <string_view>

namespace gsp {
namespace detail {

inline void formatRest(std::string& out, std::string_view f) {
    for (size_t i = 0; i < f.size(); ++i) {
        if ((f[i] == '{' || f[i] == '}') && i + 1 < f.size() && f[i + 1] == f[i]) ++i;
        out += f[i];
    }
}

template <class T>
void formatOne(std::string& out, std::string_view spec, const T& v) {
    std::ostringstream os;
    os.imbue(std::locale::classic());
    os << std::boolalpha;
    // spec is what follows ':' -> ".5g"
    if (spec.size() >= 3 && spec[0] == '.' && (spec.back() == 'g' || spec.back() == 'e' || spec.back() == 'f')) {
        os << std::setprecision(std::atoi(std::string(spec.substr(1, spec.size() - 2)).c_str()));
        if (spec.back() == 'e') os << std::scientific;
        else if (spec.back() == 'f') os << std::fixed;
    }
    os << v;
    out += os.str();
}

inline void formatInto(std::string& out, std::string_view f) { formatRest(out, f); }

template <class T, class... R>
void formatInto(std::string& out, std::string_view f, const T& v, const R&... rest) {
    size_t i = 0;
    while (i < f.size()) {
        if (f[i] == '{' && i + 1 < f.size() && f[i + 1] == '{') { out += '{'; i += 2; continue; }
        if (f[i] == '}' && i + 1 < f.size() && f[i + 1] == '}') { out += '}'; i += 2; continue; }
        if (f[i] == '{') {
            const size_t close = f.find('}', i);
            if (close == std::string_view::npos) break;
            std::string_view spec = f.substr(i + 1, close - i - 1);
            if (!spec.empty() && spec[0] == ':') spec.remove_prefix(1);
            formatOne(out, spec, v);
            formatInto(out, f.substr(close + 1), rest...);
            return;
        }
        out += f[i++];
    }
    out.append(f.substr(i));  // more arguments than placeholders: the extra ones are dropped
}

}  // namespace detail

template <class... A>
std::string format(std::string_view f, const A&... args) {
    std::string out;
    out.reserve(f.size() + 16 * sizeof...(A));
    if constexpr (sizeof...(A) == 0) out.assign(f);  // no arguments: the text is taken literally
    else detail::formatInto(out, f, args...);
    return out;
}

// Pads/centers `s` to `width` columns (UTF-8 code points count as one), with `fill` (a UTF-8 string) on the free side(s).
inline size_t displayWidth(std::string_view s) {
    size_t n = 0;
    for (unsigned char c : s) n += (c & 0xC0) != 0x80;
    return n;
}
inline std::string padRight(std::string_view s, size_t width, std::string_view fill = " ") {
    std::string out(s);
    for (size_t w = displayWidth(s); w < width; ++w) out.append(fill);
    return out;
}
inline std::string padLeft(std::string_view s, size_t width, std::string_view fill = " ") {
    std::string out;
    for (size_t w = displayWidth(s); w < width; ++w) out.append(fill);
    return out.append(s);
}
inline std::string center(std::string_view s, size_t width, std::string_view fill = " ") {
    const size_t w = displayWidth(s);
    const size_t free = width > w ? width - w : 0, left = free / 2;
    std::string out;
    for (size_t i = 0; i < left; ++i) out.append(fill);
    out.append(s);
    for (size_t i = 0; i < free - left; ++i) out.append(fill);
    return out;
}

}  // namespace gsp

#endif  // LIBGSP_FORMAT_H
