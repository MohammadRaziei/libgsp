//
// Created by mohammad on 9/9/25.
//

#include "libgsp/utils/Logging.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>

namespace fs = std::filesystem;

namespace gsp::logging {
namespace {

constexpr const char* kRoot = "gsp";

// "trace|debug|info|warn|warning|error|critical|off"; anything else keeps `fallback`
level parseLevel(const char* s, level fallback) {
    if (!s) return fallback;
    if (std::strcmp(s, "warn") == 0) return level::warning;
    if (auto lv = httpp::logging::level_from_string(s)) return *lv;
    return fallback;
}

// GSP_LOG_LEVEL, read once, before anything else touches the "gsp" logger.
void applyEnvironment() {
    static const bool applied = [] {
        const char* value = std::getenv("GSP_LOG_LEVEL");
        if (!value) return true;
        const level lv = parseLevel(value, level::notset);
        if (lv == level::notset) {
            std::fprintf(stderr, "libgsp: GSP_LOG_LEVEL=%s is not a log level; ignored\n", value);
            return true;
        }
        auto& root = httpp::logging::get_logger(kRoot);
        root.set_level(lv);
        // below warning nothing would be written without a handler; if the application has one, it is used
        if (lv < level::warning && !root.has_handlers()) root.add_handler(httpp::logging::stream_handler(stderr));
        return true;
    }();
    (void)applied;
}

void configure(level lv, const std::string& pattern, const std::string& logfile) {
    applyEnvironment();
    auto& root = httpp::logging::get_logger(kRoot);
    root.clear_handlers();  // called twice: no duplicate lines
    root.set_propagate(false);
    root.set_level(lv);
    const httpp::logging::formatter fmt(pattern);
    root.add_handler(httpp::logging::stream_handler(stderr)).set_formatter(fmt);
    if (!logfile.empty()) root.add_handler(httpp::logging::file_handler(logfile, /*append=*/false)).set_formatter(fmt);
}

void printHelp(const char* argv0) {
    const std::string exe = argv0 ? fs::path(argv0).filename().string() : "app";
    std::printf(
        "Usage:\n  %s [options]\n\n"
        "Logging options:\n"
        "  --log-level <trace|debug|info|warn|error|critical|off>\n"
        "      Set global log verbosity (default: info)\n\n"
        "  --log-pattern \"<pattern>\"\n"
        "      Set the httpp log pattern\n"
        "      (default: \"%s\")\n\n"
        "  --log-file \"<file>\"\n"
        "      Also write the log to this file (default: console only)\n\n"
        "  -h, --help\n"
        "      Show this help and exit\n\n"
        "Examples:\n"
        "  %s --log-level debug\n"
        "  %s --log-file mylog.log --log-pattern \"%%(levelname)s %%(message)s\"\n",
        exe.c_str(), httpp::logging::formatter::default_pattern, exe.c_str(), exe.c_str());
}

}  // namespace

void basicConfig(level lv, const std::string& pattern, const std::string& logfile) {
    configure(lv, pattern, logfile);
}

// Supported CLI flags: --log-level <level>, --log-pattern "<pattern>", --log-file "<file.log>", -h/--help
void basicConfig(int argc, char** argv, level lv, std::string pattern) {
    const char* argv0 = (argc > 0 && argv) ? argv[0] : nullptr;
    for (int i = 1; i < argc; ++i)
        if (!std::strcmp(argv[i], "--help") || !std::strcmp(argv[i], "-h")) { printHelp(argv0); std::exit(0); }

    std::string logfile;
    // --log-level wins over GSP_LOG_LEVEL, which wins over the program's default
    lv = parseLevel(std::getenv("GSP_LOG_LEVEL"), lv);
    for (int i = 1; i + 1 < argc; ++i) {
        if (!std::strcmp(argv[i], "--log-level")) lv = parseLevel(argv[++i], lv);
        else if (!std::strcmp(argv[i], "--log-pattern")) pattern = argv[++i];
        else if (!std::strcmp(argv[i], "--log-file")) logfile = argv[++i];
    }
    configure(lv, pattern, logfile);
}

Logger getLogger(const std::string& name) {
    applyEnvironment();
    std::string full = kRoot;
    if (name.rfind("libgsp.", 0) == 0) full += name.substr(6);           // old "libgsp.simd" -> "gsp.simd"
    else if (name == kRoot || name.rfind("gsp.", 0) == 0) full = name;
    else if (!name.empty() && name != "root") full += "." + name;
    return httpp::logging::get_logger(full);
}

Logger getLoggerByPath(const std::string& path) {
    return getLogger(fs::path(path).stem().string());
}

}  // namespace gsp::logging
