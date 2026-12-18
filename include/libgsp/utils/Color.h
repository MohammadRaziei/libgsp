// An RGBA colour of four 8-bit channels, with a parser for CSS colour text.
// Derived from libstb's stb::color (same author, MIT); trimmed to what libgsp needs.
#pragma once

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

#include "libgsp/utils/Export.h"

namespace gsp {

// Thrown by the fromX() factories when the text is no colour. Is a std::invalid_argument.
class GSP_API InvalidColorError : public std::invalid_argument {
   public:
    using std::invalid_argument::invalid_argument;
};

class GSP_API Color {
   public:
    constexpr Color() = default;
    constexpr Color(uint8_t r, uint8_t g, uint8_t b, uint8_t a = 255) : _r(r), _g(g), _b(b), _a(a) {}

    // CSS colour text, white space around it ignored: #rgb #rgba #rrggbb #rrggbbaa, the 148 keywords
    // and "transparent" (case-insensitive), rgb()/rgba() and hsl()/hsla(). Nothing that CSS would
    // reject is accepted (so no hex digits without the '#'). Throws InvalidColorError.
    static Color fromString(const std::string& text);
    static Color fromHex(const std::string& text);    // "#..." only
    static Color fromName(const std::string& name);   // CSS keyword only

    // No exception: nullopt if `text` does not start with a colour. `used` receives the number of
    // characters read (white space before the colour included), so a caller can read a prefix.
    static std::optional<Color> tryParse(std::string_view text, std::size_t* used = nullptr);

    constexpr uint8_t r() const { return _r; }
    constexpr uint8_t g() const { return _g; }
    constexpr uint8_t b() const { return _b; }
    constexpr uint8_t a() const { return _a; }

    // "#rrggbb", or "#rrggbbaa" when not opaque. Same text a browser accepts back.
    std::string toHex() const;
    // "rgb(r, g, b)" or "rgba(r, g, b, a)" with a in 0..1.
    std::string toCss() const;

    // Relative luminance in 0..1 (WCAG 2.x, linear light); alpha is ignored.
    double luminance() const;
    // True when white text reads better on this colour than black text.
    bool isDark() const;

    // Linear mix in sRGB: t = 0 is *this, t = 1 is `other` (t is clamped to 0..1).
    Color mix(const Color& other, double t) const;

    friend constexpr bool operator==(const Color& x, const Color& y) {
        return x._r == y._r && x._g == y._g && x._b == y._b && x._a == y._a;
    }
    friend constexpr bool operator!=(const Color& x, const Color& y) { return !(x == y); }

   private:
    uint8_t _r = 0, _g = 0, _b = 0, _a = 255;
};

}  // namespace gsp
