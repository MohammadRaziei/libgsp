#include "libgsp/utils/Color.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>

#include "CssColors.h"

namespace gsp {
namespace {

// A CSS keyword (all lower case) -> colour, or nullopt. The 148 keywords are in css_colors.hpp.
std::optional<Color> keyword(std::string_view lower) {
    if (lower == "transparent") return Color(0, 0, 0, 0);
    const auto it = std::lower_bound(detail::css_colors.begin(), detail::css_colors.end(), lower,
                                     [](const detail::css_color& e, std::string_view n) { return std::string_view(e.name) < n; });
    if (it == detail::css_colors.end() || std::string_view(it->name) != lower) return std::nullopt;
    return Color(uint8_t(it->rgb >> 16), uint8_t(it->rgb >> 8), uint8_t(it->rgb));
}

bool is_hex_digit(char c) { return std::isxdigit(static_cast<unsigned char>(c)) != 0; }

uint8_t hex_byte(const std::string& digits, std::size_t pos) {
    return static_cast<uint8_t>(std::stoi(digits.substr(pos, 2), nullptr, 16));
}

// ---------------------------------------------------------------- try_parse

bool is_space(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f'; }
bool is_digit(char c) { return c >= '0' && c <= '9'; }
bool is_alpha(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }
char lower_ascii(char c) { return c >= 'A' && c <= 'Z' ? char(c - 'A' + 'a') : c; }

void skip_space(std::string_view s, std::size_t& i) {
    while (i < s.size() && is_space(s[i])) ++i;
}

// One number of a CSS function: 12, -3.5, .5, 1e2, with a '%' or (hue only) a unit after it.
struct CssNumber {
    double value = 0;
    bool percent = false;
    std::string unit;  // lower case, empty if none
};

bool read_number(std::string_view s, std::size_t& i, CssNumber& out, bool allow_unit) {
    std::size_t j = i;
    bool negative = false;
    if (j < s.size() && (s[j] == '+' || s[j] == '-')) negative = s[j++] == '-';
    double mantissa = 0;
    int digits = 0, scale = 0;
    for (; j < s.size() && is_digit(s[j]); ++j, ++digits) mantissa = mantissa * 10 + (s[j] - '0');
    if (j < s.size() && s[j] == '.') {
        ++j;
        for (; j < s.size() && is_digit(s[j]); ++j, ++digits, --scale) mantissa = mantissa * 10 + (s[j] - '0');
    }
    if (digits == 0) return false;
    if (j < s.size() && (s[j] == 'e' || s[j] == 'E')) {  // an exponent only if digits follow (else "e" starts a unit)
        std::size_t k = j + 1;
        bool exp_negative = false;
        if (k < s.size() && (s[k] == '+' || s[k] == '-')) exp_negative = s[k++] == '-';
        if (k < s.size() && is_digit(s[k])) {
            int e = 0;
            for (; k < s.size() && is_digit(s[k]); ++k) e = std::min(e * 10 + (s[k] - '0'), 400);
            scale += exp_negative ? -e : e;
            j = k;
        }
    }
    double v = mantissa;
    if (scale != 0) v *= std::pow(10.0, scale);  // locale-independent, unlike strtod
    if (!std::isfinite(v)) v = 1e300;
    out = CssNumber{negative ? -v : v, false, {}};
    if (j < s.size() && s[j] == '%') {
        out.percent = true;
        ++j;
    } else if (j < s.size() && is_alpha(s[j])) {
        if (!allow_unit) return false;
        while (j < s.size() && is_alpha(s[j])) out.unit += lower_ascii(s[j++]);
    }
    i = j;
    return true;
}

struct CssArgs {
    CssNumber v[4];
    int count = 0;       // 3 or 4
    bool comma = false;  // the comma style (otherwise white space and '/')
};

// "(" already consumed. Reads the components up to and including ')'.
bool read_args(std::string_view s, std::size_t& i, CssArgs& a, bool hue_first) {
    skip_space(s, i);
    if (!read_number(s, i, a.v[0], hue_first)) return false;
    a.count = 1;
    std::size_t before = i;
    skip_space(s, i);
    bool separated = i > before;  // white space after the first value (the space form needs it between values)
    a.comma = i < s.size() && s[i] == ',';
    if (a.comma) {
        while (a.count < 4) {
            skip_space(s, i);
            if (i < s.size() && s[i] == ')') break;
            if (i >= s.size() || s[i] != ',') return false;
            ++i;
            skip_space(s, i);
            if (!read_number(s, i, a.v[a.count], false)) return false;
            ++a.count;
        }
    } else {
        while (a.count < 3) {
            if (a.count > 1) {
                before = i;
                skip_space(s, i);
                separated = i > before;
            }
            if (!separated || i >= s.size() || s[i] == ')' || s[i] == '/') return false;  // needs white space, then a value
            if (!read_number(s, i, a.v[a.count], false)) return false;
            ++a.count;
        }
        skip_space(s, i);
        if (i < s.size() && s[i] == '/') {
            ++i;
            skip_space(s, i);
            if (!read_number(s, i, a.v[3], false)) return false;
            a.count = 4;
        }
    }
    skip_space(s, i);
    if (a.count < 3 || i >= s.size() || s[i] != ')') return false;
    ++i;
    return true;
}

uint8_t to_byte(double v) { return uint8_t(std::floor(std::clamp(v, 0.0, 255.0) + 0.5)); }

uint8_t alpha_byte(const CssNumber& n) { return to_byte((n.percent ? n.value / 100.0 : n.value) * 255.0); }

std::optional<Color> rgb_function(const CssArgs& a) {
    const bool all_percent = a.v[0].percent && a.v[1].percent && a.v[2].percent;
    const bool any_percent = a.v[0].percent || a.v[1].percent || a.v[2].percent;
    if (a.comma && any_percent && !all_percent) return std::nullopt;  // the comma form does not mix
    uint8_t c[3];
    for (int k = 0; k < 3; ++k) c[k] = to_byte(a.v[k].percent ? a.v[k].value * 255.0 / 100.0 : a.v[k].value);  // not * 2.55: 50% must be 127.5
    return Color(c[0], c[1], c[2], a.count == 4 ? alpha_byte(a.v[3]) : uint8_t(255));
}

std::optional<Color> hsl_function(const CssArgs& a) {
    if (!a.v[1].percent || !a.v[2].percent || a.v[1].unit.size() || a.v[2].unit.size()) return std::nullopt;
    constexpr double pi = 3.14159265358979323846;
    double hue = a.v[0].value;
    if (a.v[0].percent) return std::nullopt;
    const std::string& u = a.v[0].unit;
    if (u == "grad") hue *= 0.9;
    else if (u == "rad") hue *= 180.0 / pi;
    else if (u == "turn") hue *= 360.0;
    else if (!u.empty() && u != "deg") return std::nullopt;
    hue = std::fmod(hue, 360.0);
    if (hue < 0) hue += 360.0;
    // The conversion is done in float, as browsers do: a value that is a .5 tie in exact arithmetic then lands on
    // the side the browser's float rounding puts it (hsl(90, 100%, 76.2745098039%) is 194.5 + 1.5e-5 in float,
    // 194.5 - 1e-9 in double, and Chromium paints 195).
    const float h = float(hue);
    const float sat = std::clamp(float(a.v[1].value), 0.0f, 100.0f) / 100.0f;
    const float lig = std::clamp(float(a.v[2].value), 0.0f, 100.0f) / 100.0f;
    const float chroma = sat * std::min(lig, 1.0f - lig);
    auto channel = [&](float n) {
        const float k = std::fmod(n + h / 30.0f, 12.0f);
        return (lig - chroma * std::max(-1.0f, std::min(std::min(k - 3.0f, 9.0f - k), 1.0f))) * 255.0f;
    };
    return Color(to_byte(channel(0.0f)), to_byte(channel(8.0f)), to_byte(channel(4.0f)),
                 a.count == 4 ? alpha_byte(a.v[3]) : uint8_t(255));
}

}  // namespace

Color Color::fromString(const std::string& str) {
    if (str.empty()) throw InvalidColorError("Empty string provided");
    if (str[0] == '#') return fromHex(str);
    if (str.find('(') != std::string::npos) {  // rgb(), rgba(), hsl(), hsla(): the whole string, white space around it allowed
        std::size_t used = 0;
        const std::optional<Color> c = tryParse(str, &used);
        while (c && used < str.size() && is_space(str[used])) ++used;
        if (!c || used != str.size()) throw InvalidColorError("Invalid color '" + str + "'");
        return *c;
    }
    return std::all_of(str.begin(), str.end(), is_hex_digit) ? fromHex("#" + str) : fromName(str);
}

std::optional<Color> Color::tryParse(std::string_view text, std::size_t* used) {
    std::size_t i = 0;
    skip_space(text, i);
    if (i >= text.size()) return std::nullopt;

    if (text[i] == '#') {  // a hash token: every name character belongs to it, so "#ff00zz" is not "#ff00"
        std::size_t j = i + 1;
        while (j < text.size() && (is_digit(text[j]) || is_alpha(text[j]) || text[j] == '_' || text[j] == '-')) ++j;
        const std::size_t n = j - i - 1;
        if (n != 3 && n != 4 && n != 6 && n != 8) return std::nullopt;
        for (std::size_t k = i + 1; k < j; ++k)
            if (!is_hex_digit(text[k])) return std::nullopt;
        const Color c = fromHex(std::string(text.substr(i, j - i)));
        if (used) *used = j;
        return c;
    }
    if (!is_alpha(text[i])) return std::nullopt;

    std::size_t j = i;
    std::string word;  // keywords and function names are short; anything longer is no colour
    while (j < text.size() && (is_alpha(text[j]) || is_digit(text[j]) || text[j] == '-')) {
        if (word.size() >= 32) return std::nullopt;
        word += lower_ascii(text[j++]);
    }
    if (j < text.size() && text[j] == '(') {
        const bool rgb = word == "rgb" || word == "rgba", hsl = word == "hsl" || word == "hsla";
        if (!rgb && !hsl) return std::nullopt;
        CssArgs args;
        std::size_t k = j + 1;
        if (!read_args(text, k, args, /*hue_first=*/hsl)) return std::nullopt;
        const std::optional<Color> c = rgb ? rgb_function(args) : hsl_function(args);
        if (c && used) *used = k;
        return c;
    }
    const std::optional<Color> c = keyword(word);
    if (c && used) *used = j;
    return c;
}

Color Color::fromHex(const std::string& hex_code) {
    if (hex_code.empty() || hex_code[0] != '#') throw InvalidColorError("Hex color string must start with '#'");

    std::string body = hex_code.substr(1);
    const std::size_t n = body.length();
    if (n != 3 && n != 4 && n != 6 && n != 8)
        throw InvalidColorError("Invalid hex color '" + hex_code + "': expected 3, 4, 6 or 8 hex digits after '#'");
    for (char c : body)  // checked first: std::stoi would stop at a bad trailing character
        if (!is_hex_digit(c)) throw InvalidColorError("Invalid hex color '" + hex_code + "': '" + std::string(1, c) + "' is not a hex digit");

    if (n == 3 || n == 4) {  // #RGB -> #RRGGBB, #RGBA -> #RRGGBBAA
        std::string expanded;
        for (char c : body) { expanded += c; expanded += c; }
        body = expanded;
    }
    const uint8_t alpha = body.length() == 8 ? hex_byte(body, 6) : 255;
    return Color(hex_byte(body, 0), hex_byte(body, 2), hex_byte(body, 4), alpha);
}

Color Color::fromName(const std::string& name) {
    std::string lower = name;
    for (char& c : lower) c = lower_ascii(c);
    const std::optional<Color> c = keyword(lower);
    if (!c) throw InvalidColorError("Unknown color name: '" + name + "'");
    return *c;
}

std::string Color::toHex() const {
    char buf[10];
    if (_a == 255) std::snprintf(buf, sizeof buf, "#%02x%02x%02x", _r, _g, _b);
    else std::snprintf(buf, sizeof buf, "#%02x%02x%02x%02x", _r, _g, _b, _a);
    return buf;
}

std::string Color::toCss() const {
    char buf[48];
    if (_a == 255) std::snprintf(buf, sizeof buf, "rgb(%d, %d, %d)", _r, _g, _b);
    else std::snprintf(buf, sizeof buf, "rgba(%d, %d, %d, %.3g)", _r, _g, _b, _a / 255.0);
    return buf;
}

double Color::luminance() const {
    auto lin = [](uint8_t v) {
        const double c = v / 255.0;
        return c <= 0.03928 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4);
    };
    return 0.2126 * lin(_r) + 0.7152 * lin(_g) + 0.0722 * lin(_b);
}

bool Color::isDark() const {
    // white beats black when its contrast ratio is larger: (1.05)/(L+0.05) > (L+0.05)/0.05
    const double l = luminance();
    return 1.05 / (l + 0.05) > (l + 0.05) / 0.05;
}

Color Color::mix(const Color& other, double t) const {
    t = std::clamp(t, 0.0, 1.0);
    auto m = [t](uint8_t x, uint8_t y) { return static_cast<uint8_t>(std::lround(x + (y - x) * t)); };
    return Color(m(_r, other._r), m(_g, other._g), m(_b, other._b), m(_a, other._a));
}

}  // namespace gsp
