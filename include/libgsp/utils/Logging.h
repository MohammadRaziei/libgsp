//
// Created by mohammad on 9/9/25.
//

#ifndef LIBGSP_LOGGING_H
#define LIBGSP_LOGGING_H
#pragma once

#include <httpp/logging.hpp>

#include <string>
#include <string_view>

#include "libgsp/utils/Format.h"

#if !defined(__PRETTY_FUNCTION__) && defined(__FUNCSIG__)
#define __PRETTY_FUNCTION__ __FUNCSIG__
#endif

inline std::string _methodName(const std::string& prettyFunction)
{
    size_t colons = prettyFunction.find("::");
    size_t begin = prettyFunction.substr(0,colons).rfind(" ") + 1;
    size_t end = prettyFunction.rfind("(") - begin;

    return prettyFunction.substr(begin,end) + "()";
}

#define __METHOD_NAME__ _methodName(__PRETTY_FUNCTION__)


namespace gsp::logging {

using level = httpp::logging::level;

// Every libgsp logger lives under the tree "gsp" (gsp.Figure, gsp.simd, ...), so one switch sets them all:
// basicConfig() here, or `httpp.bridge_logger("gsp")` from Python (done by `import libgsp`).
// Calls keep the old `{}` style: logger->info("n = {}", n); a lone std::string is logged as it is.
class Logger {
public:
    // The default one is the root of the tree ("gsp"): a member that is never assigned still logs, it does not crash.
    Logger() : l_(&httpp::logging::get_logger("gsp")) {}
    explicit Logger(httpp::logging::logger& l) : l_(&l) {}

    Logger* operator->() { return this; }
    const Logger* operator->() const { return this; }

    httpp::logging::logger& native() const { return *l_; }

    template <class... A> void trace(std::string_view f, const A&... a) const { emit(level::trace, f, a...); }
    template <class... A> void debug(std::string_view f, const A&... a) const { emit(level::debug, f, a...); }
    template <class... A> void info(std::string_view f, const A&... a) const { emit(level::info, f, a...); }
    template <class... A> void warn(std::string_view f, const A&... a) const { emit(level::warning, f, a...); }
    template <class... A> void error(std::string_view f, const A&... a) const { emit(level::error, f, a...); }
    template <class... A> void critical(std::string_view f, const A&... a) const { emit(level::critical, f, a...); }

private:
    template <class... A>
    void emit(level lv, std::string_view f, const A&... a) const {
        if (!l_->enabled(lv)) return;
        l_->log_from(lv, {}, gsp::format(f, a...));
    }
    httpp::logging::logger* l_;
};

// Console (stderr) + file handler on the "gsp" logger; pass an empty `logfile` for console only.
// `pattern` is httpp's: "%(asctime)s [%(levelname)s] %(name)s: %(message)s".
void basicConfig(level lv = level::info,
                 const std::string& pattern = httpp::logging::formatter::default_pattern,
                 const std::string& logfile = "app.log");

void basicConfig(int argc, char** argv, level lv = level::info,
                 std::string pattern = httpp::logging::formatter::default_pattern);

Logger getLogger(const std::string& name = "root");
Logger getLoggerByPath(const std::string& path);
} // namespace gsp::logging

#endif  // LIBGSP_LOGGING_H
