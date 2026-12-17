#include "libgsp/utils/GspInfo.h"

#include <regex>
#include <string>

#include <toml++/toml.h>

#include "project/pyproject_toml.h"
#include "project/gitmodules.h"

namespace {
// Pads/centers `s` to `width` columns (UTF-8 code points count as one) with `fill` (a UTF-8 string) on the free side(s).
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

}  // namespace


namespace gsp::info {

GspInfo& GspInfo::instance() {
    static GspInfo inst;
    return inst;
}

void GspInfo::summary(bool verbose) {
    std::fputs(instance().str(verbose).c_str(), stdout);
}

GspInfo::GspInfo()
    : _logger(gsp::logging::getLogger("GSPInfo"))
    , _language("cpp")
    , _os(GspInfo::detectOs()) {
    // defaults
    _name = "libgsp";
    _version = "__dev__";

    parsePyproject();
    parseGitmodules();
}

void GspInfo::parsePyproject() {
    // ---- load project metadata from pyproject.toml ----
    try {
        toml::table root = toml::parse(project::pyproject_toml);

        if (auto proj = root["project"].as_table()) {
            if (auto v = (*proj)["name"].value<std::string>())    _name = *v;
            if (auto v = (*proj)["version"].value<std::string>()) _version = *v;

            if (auto arr = (*proj)["authors"].as_array()) {
                if (!arr->empty()) {
                    if (auto tbl = (*arr)[0].as_table()) {
                        if (auto v = (*tbl)["name"].value<std::string>())  _author_name = *v;
                        if (auto v = (*tbl)["email"].value<std::string>()) _author_email = *v;
                    }
                }
            }

            // read from [project.urls].Document
            if (auto urls = (*proj)["urls"].as_table()) {
                if (auto v = (*urls)["Document"].value<std::string>()) {
                    _site_url = *v;
                } else {
                    _logger->error("Missing 'Document' in [project.urls].");
                }
            } else {
                _logger->error("Missing [project.urls] table in pyproject.toml.");
            }
        } else {
            _logger->error("Missing [project] table in pyproject.toml.");
        }
    } catch (const toml::parse_error& e) {
        HTTPP_LOG(*_logger, error) << "Failed to parse pyproject.toml: " << e.description();
        // keep defaults
    }
}
void GspInfo::parseGitmodules() {
    _deps.clear();

    // 1) Rewrite headers: [submodule "path/to/name"] -> [submodule.name]
    static const std::regex header_re(R"regex(\[\s*submodule\s+"(?:.*/)?([^"/\]]+)"\s*\])regex");
    std::string gitmodules = std::regex_replace(project::gitmodules, header_re, "[submodule.$1]");

    // 2) Quote values for TOML validity on common string keys (path/url/branch)
    static const std::regex need_quote_re(
        R"regex((^|\n)(\s*(?:path|url|branch)\s*=\s*)([^"\r\n][^\r\n]*))regex"
    );
    gitmodules = std::regex_replace(gitmodules, need_quote_re, "$1$2\"$3\"");

    // 3) Parse as TOML using toml++
    try {
        toml::table mods = toml::parse(gitmodules);

        auto classifyPath = [](const std::string& p) {
            if (p.rfind("src/",   0) == 0) return SubmoduleType::Source;
            if (p.rfind("tests/", 0) == 0) return SubmoduleType::Test;
            return SubmoduleType::Unknown;
        };

        // After rewrite, submodules live under the [submodule] table
        if (auto subs = mods["submodule"].as_table()) {
            for (auto&& [name_key, node] : *subs) {
                const std::string name = std::string(name_key.str());
                if (auto tbl = node.as_table()) {
                    Submodule sm;
                    sm.name = name;
                    sm.path = (*tbl)["path"].value_or(std::string{});
                    sm.url  = (*tbl)["url"].value_or(std::string{});
                    sm.type = classifyPath(sm.path);

                    if (!sm.name.empty())
                        _deps[sm.name] = std::move(sm);
                }
            }
        }
    } catch (const toml::parse_error& e) {
        HTTPP_LOG(*_logger, error) << "Failed to parse rewritten .gitmodules as TOML: " << e.description();
    }
}

std::string GspInfo::detectOs() {
#if defined(_WIN32)
    return "windows";
#elif defined(__APPLE__) && defined(__MACH__)
    return "macos";
#elif defined(__linux__)
    return "linux";
#elif defined(__ANDROID__)
    return "android";
#elif defined(__unix__)
    return "unix";
#elif defined(__EMSCRIPTEN__)
    return "emscripten";
#else
    return "unknown";
#endif
}

std::string GspInfo::str(bool verbose) const {
    auto trunc = [](std::string s, std::size_t maxlen) -> std::string {
        if (s.size() <= maxlen) return s;
        if (maxlen <= 3) return s.substr(0, maxlen);
        return s.substr(0, maxlen - 3) + "...";
    };

    auto type_icon = [](SubmoduleType t) -> char {
        switch (t) {
            case SubmoduleType::Source:  return 'S';
            case SubmoduleType::Test:    return 'T';
            default:                     return '?';
        }
    };

    constexpr int width = 98;
    std::string buf;
    auto line = [&](const std::string& l, const std::string& r, const std::string& fill, const std::string& text) {
        buf += l + center(text, width, fill) + r + "\n";
    };
    auto row = [&](std::string_view key, const std::string& value) {
        buf += "║ " + padRight(key, 16) + ": " + padRight(value, width - 20) + " ║\n";
    };

    line("╔", "╗", "═", " G S P  —  Project Info ");
    row("Name", trunc(_name, 57));
    row("Version", trunc(_version, 57));
    row("Language", trunc(_language, 57));
    row("OS", trunc(_os, 57));
    row("Author", httpp::str_cat(trunc(_author_name, 38), " <", trunc(_author_email, width - 38 - 5), ">"));
    row("Website", trunc(_site_url, 57));

    if (verbose) {
        line("╠", "╣", "═", httpp::str_cat(" Dependencies (", _deps.size(), ") "));

        const int url_width = width - 56;
        auto dep = [&](const std::string& n, const std::string& name, const std::string& path, const std::string& url,
                       const std::string& x) {
            buf += "║ " + padLeft(n, 3) + " │ " + padRight(name, 18) + " │ " + padRight(path, 20) + " │ " +
                   padRight(url, url_width) + " │ " + x + " ║\n";
        };
        dep("Num", "Name", "Path", "URL", "X");
        line("╟", "╢", "─", "");

        if (_deps.empty()) {
            buf += "║ " + center("— no dependencies —", width) + " ║\n";
        } else {
            int i = 0;
            for (const auto& kv : _deps) {
                const auto& sm = kv.second;
                dep(std::to_string(++i), trunc(sm.name, 18), trunc(sm.path, 20), trunc(sm.url, url_width),
                    std::string(1, type_icon(sm.type)));
            }
        }
    }

    line("╚", "╝", "═", "");

    return buf;
}



} // namespace gsp::info
