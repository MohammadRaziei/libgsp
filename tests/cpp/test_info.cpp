//
// Created by Mohammad on 9/26/2025.
//

#include <string>
#include "conftest.hpp"

#include "libgsp/utils/GspInfo.h"
#include <httpp/str_cat.hpp>

using namespace gsp::info;

namespace {

// Snapshot of fields that have public getters
struct InfoSnapshot {
    std::string name;
    std::string author_name;
    std::string author_email;
    std::string site_url;
    std::string version;
    std::string language;
    std::string os;
};

} // namespace

// Test fixture to isolate tests by saving/restoring Info singleton state.
struct InfoTest_State {
    InfoSnapshot snap;

    InfoTest_State() {
        auto& info = GspInfo::instance();
        snap.name = info.name();
        snap.author_name = info.authorName();
        snap.author_email = info.authorEmail();
        snap.site_url     = info.siteUrl();
        snap.version      = info.version();
        snap.language     = info.language();
        snap.os           = info.os();
    }

    ~InfoTest_State() {
        auto& info = GspInfo::instance();
        info.setName(snap.name)
            .setAuthorName(snap.author_name)
            .setAuthorEmail(snap.author_email)
            .setLanguage(snap.language)
            .setVersion(snap.version)
            .setOs(snap.os);
    }
};

struct InfoTest {
    InfoTest_State* state;
};

UTEST_F_SETUP(InfoTest) { utest_fixture->state = new InfoTest_State(); }
UTEST_F_TEARDOWN(InfoTest) { delete utest_fixture->state; }

UTEST_F(InfoTest, SingletonIdentity) {
    auto& a = GspInfo::instance();
    auto& b = GspInfo::instance();
    EXPECT_EQ_MSG(&a, &b, "Info::instance() must return the same object (singleton).");
}

UTEST_F(InfoTest, DefaultsArePopulatedAndSane) {
    auto& info = GspInfo::instance();

    // Version must be provided by build macro and not fall back.
    EXPECT_FALSE_MSG(info.version().empty(), "Version must not be empty.");
    EXPECT_NE_MSG(info.version(), "__dev__", "Version fallback '__dev__' must not be used in tests.");

    // Site/author/email must be provided (from CMake/pyproject injection).
    EXPECT_FALSE_MSG(info.siteUrl().empty(), "Site URL must not be empty.");
    EXPECT_FALSE_MSG(info.authorName().empty(), "Author name must not be empty.");
    EXPECT_FALSE_MSG(info.authorEmail().empty(), "Author email must not be empty.");

    // Language default is hard-coded to cpp.
    EXPECT_EQ_MSG(info.language(), "cpp", "Default language must be 'cpp'.");

    // OS should be detected; unknown means detection failed.
    EXPECT_NE_MSG(info.os(), "unknown", "OS detection returned 'unknown'. Check toolchain macros.");
}

UTEST_F(InfoTest, SettersRoundTrip) {
    auto& info = GspInfo::instance();
    const std::string new_author   = "Unit Test Author";
    const std::string new_email    = "unit@test.example";
    const std::string new_language = "rust";
    const std::string new_os       = "plan9";

    info.setAuthorName(new_author)
        .setAuthorEmail(new_email)
        .setLanguage(new_language)
        .setOs(new_os);
    // .setName("UnitTestLib");  // No getter available in current header to verify.

    EXPECT_EQ(info.authorName(), new_author);
    EXPECT_EQ(info.authorEmail(), new_email);
    EXPECT_EQ(info.language(), new_language);
    EXPECT_EQ(info.os(), new_os);
}

UTEST_F(InfoTest, Chainability) {
    auto& info = GspInfo::instance();

    // Chain a different set of values to ensure fluent API is preserved.
    info.setAuthorName("A")
        .setAuthorEmail("a@example.com")
        .setLanguage("zig")
        .setOs("amiga");

    EXPECT_EQ(info.authorName(), "A");
    EXPECT_EQ(info.authorEmail(), "a@example.com");
    EXPECT_EQ(info.language(), "zig");
    EXPECT_EQ(info.os(), "amiga");
}

UTEST_F(InfoTest, NameSetterWhenGetterIsAvailable) {
    auto& info = GspInfo::instance();
    EXPECT_EQ(info.name(), "libgsp");
}

UTEST_F(InfoTest, TestStrVerbose) {
    auto& info = GspInfo::instance();
    auto st = info.str(true);
    auto sf = info.str(false);
    EXPECT_FALSE(st.empty());
    EXPECT_FALSE(sf.empty());
    EXPECT_TRUE_MSG(st.size() > sf.size(), "Verbose output must be larger than non-verbose.");
}
