//
// Created by mohammad on 9/9/25.
//

#ifndef LIBGSP_LOGGING_H
#define LIBGSP_LOGGING_H
#pragma once

#include "libgsp/utils/Export.h"
#include <httpp/logging.hpp>

#include <string>
#include <string_view>

#include <httpp/str_cat.hpp>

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

// Plain aliases of httpp::logging, no wrapper. Every libgsp logger lives under the tree "gsp" (gsp.Figure, gsp.simd, ...), so one
// switch sets them all: basicConfig() here, or `httpp.bridge_logger("gsp")` from Python (done by `import libgsp`).
//     GSP_LOG(logger, debug) << "x=" << x;                        // stream form: any type with operator<< (strings, Eigen, ...)
//     GSP_LOGF(logger, info, "n=%zu name=%s", n, name.c_str());   // printf form, checked by the compiler; `trace` works too
//     logger.info("text");                                        // plain text
// Levels are bare names: trace debug info warning error critical. Both macros skip their arguments when the level is off.
// A logger lives as long as the process, and (like in httpp) a class keeps a reference to it.
#define GSP_LOG HTTPP_LOG
#define GSP_LOGF HTTPP_LOGF

using level = httpp::logging::level;
using Logger = httpp::logging::logger&;

// Console (stderr) + file handler on the "gsp" logger; pass an empty `logfile` for console only.
// `pattern` is httpp's: "%(asctime)s [%(levelname)s] %(name)s: %(message)s".
GSP_API void basicConfig(level lv = level::info,
                 const std::string& pattern = httpp::logging::formatter::default_pattern,
                 const std::string& logfile = "app.log");

GSP_API void basicConfig(int argc, char** argv, level lv = level::info,
                 std::string pattern = httpp::logging::formatter::default_pattern);

GSP_API Logger getLogger(const std::string& name = "root");
GSP_API Logger getLoggerByPath(const std::string& path);
} // namespace gsp::logging

#endif  // LIBGSP_LOGGING_H
