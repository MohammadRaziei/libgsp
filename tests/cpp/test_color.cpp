#include "conftest.hpp"

#include "libgsp/utils/Color.h"

using gsp::Color;
using gsp::InvalidColorError;

UTEST(ColorTest, DefaultIsOpaqueBlack) {
    const Color c;
    EXPECT_EQ(c, Color(0, 0, 0, 255));
}

UTEST(ColorTest, HexForms) {
    EXPECT_EQ(Color::fromHex("#f00"), Color(255, 0, 0));
    EXPECT_EQ(Color::fromHex("#f008"), Color(255, 0, 0, 0x88));
    EXPECT_EQ(Color::fromHex("#22B8D6"), Color(0x22, 0xb8, 0xd6));
    EXPECT_EQ(Color::fromHex("#22b8d680"), Color(0x22, 0xb8, 0xd6, 0x80));
}

UTEST(ColorTest, HexRejectsBadInput) {
    for (const char* bad : {"#", "#12", "#12345", "#1234567", "#gg0000", "#ff00zz", "ff0000"})
        EXPECT_EXCEPTION_MSG(Color::fromHex(bad), InvalidColorError, message(bad).c_str());
}

UTEST(ColorTest, NamesAreCaseInsensitiveAndComplete) {
    EXPECT_EQ(Color::fromName("AliceBlue"), Color(0xf0, 0xf8, 0xff));   // first keyword
    EXPECT_EQ(Color::fromName("rebeccapurple"), Color(0x66, 0x33, 0x99));
    EXPECT_EQ(Color::fromName("yellowgreen"), Color(0x9a, 0xcd, 0x32));  // last keyword
    EXPECT_EQ(Color::fromName("transparent"), Color(0, 0, 0, 0));
    EXPECT_EXCEPTION(Color::fromName("not-a-colour"), InvalidColorError);
}

UTEST(ColorTest, FunctionsAndFromString) {
    EXPECT_EQ(Color::fromString("rgb(34, 184, 214)"), Color(34, 184, 214));
    EXPECT_EQ(Color::fromString("rgb(50% 0% 100% / 50%)"), Color(128, 0, 255, 128));
    EXPECT_EQ(Color::fromString("hsl(120, 100%, 50%)"), Color(0, 255, 0));
    EXPECT_EQ(Color::fromString("  rgb(0 128 128)  "), Color(0, 128, 128));
    EXPECT_EQ(Color::fromString(" \t Teal\n"), Color(0, 128, 128));  // white space around anything is ignored
    EXPECT_EQ(Color::fromString(" #22b8d6 "), Color(0x22, 0xb8, 0xd6));
    EXPECT_EXCEPTION(Color::fromString("22b8d6"), InvalidColorError);  // not CSS: no '#'
    EXPECT_EXCEPTION(Color::fromString("bad"), InvalidColorError);
    EXPECT_EXCEPTION(Color::fromString("   "), InvalidColorError);
    EXPECT_EXCEPTION(Color::fromString("red blue"), InvalidColorError);
    EXPECT_EXCEPTION(Color::fromString(""), InvalidColorError);
    EXPECT_EXCEPTION(Color::fromString("rgb(1, 2)"), InvalidColorError);
    EXPECT_EXCEPTION(Color::fromString("var(--gsp-fg)"), InvalidColorError);
}

UTEST(ColorTest, TryParseReadsAPrefix) {
    std::size_t used = 0;
    const auto c = Color::tryParse("red;stroke:blue", &used);
    ASSERT_TRUE(c.has_value());
    EXPECT_EQ(*c, Color(255, 0, 0));
    EXPECT_EQ(used, 3u);
    EXPECT_FALSE(Color::tryParse("var(--gsp-fg)").has_value());
    EXPECT_FALSE(Color::tryParse("").has_value());
}

UTEST(ColorTest, TextForms) {
    EXPECT_EQ(Color(34, 184, 214).toHex(), "#22b8d6");
    EXPECT_EQ(Color(34, 184, 214, 128).toHex(), "#22b8d680");
    EXPECT_EQ(Color(34, 184, 214).toCss(), "rgb(34, 184, 214)");
    EXPECT_EQ(Color::fromString(Color(1, 2, 3, 4).toHex()), Color(1, 2, 3, 4));
}

UTEST(ColorTest, LuminanceAndContrast) {
    EXPECT_NEAR(Color(0, 0, 0).luminance(), 0.0, 1e-12);
    EXPECT_NEAR(Color(255, 255, 255).luminance(), 1.0, 1e-12);
    EXPECT_TRUE(Color::fromName("black").isDark());
    EXPECT_TRUE(Color::fromName("navy").isDark());
    EXPECT_FALSE(Color::fromName("white").isDark());
    EXPECT_FALSE(Color::fromName("yellow").isDark());
}

UTEST(ColorTest, Mix) {
    const Color a(0, 0, 0), b(255, 255, 255);
    EXPECT_EQ(a.mix(b, 0.0), a);
    EXPECT_EQ(a.mix(b, 1.0), b);
    EXPECT_EQ(a.mix(b, 0.5), Color(128, 128, 128));
    EXPECT_EQ(a.mix(b, 7.0), b);  // clamped
}
