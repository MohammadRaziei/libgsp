//
// Created by Mohammad on 8/22/2025.
//

#include "libgsp/plotting/FigureManager.h"

#include <cassert>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>

#include "mustache.hpp"           // for Mustache templating
#include <httpp/str_cat.hpp>

#include "libgsp/utils/String.h"  // for trim()
#include "libgsp/utils/GspInfo.h"

#include "templates/assets/libgsp_logo_svg.h"
#include "templates/index_mustache_html.h"
#include "templates/assets/libgsp_logo_ascii_txt.h"

#include "Templates.h"


namespace fs = std::filesystem;
using namespace kainjow;

// ---------------- Template Rendering Helpers ----------------

/**
 * Renders the index page listing all figures using 'index.mustache.html'.
 */
std::string createHtmlIndex(const gsp::FigureManager& mgr) {
    mustache::data ctx;
    gsp::logging::Logger _logger = gsp::logging::getLogger("FigureManager");

    const size_t n = mgr.count();
    ctx.set("count", std::to_string(n));
    ctx.set("has_figures", n > 0 ? "true" : "");

    const std::string& name = mgr.name().empty() ? std::string("default") : mgr.name();
    ctx.set("figuremanager_name", name);

    ctx.set("logo_svg", templates::assets::libgsp_logo_svg);

    ctx.set("initial_comments", templates::getInitialComments());

    // Add GspInfo meta tags
    const auto& info = gsp::info::GspInfo::instance();
    ctx.set("gsp_name", info.name());
    ctx.set("gsp_version", info.version());
    ctx.set("gsp_author_name", info.authorName());
    ctx.set("gsp_author_email", info.authorEmail());
    ctx.set("gsp_site_url", info.siteUrl());
    ctx.set("gsp_language", info.language());
    ctx.set("gsp_os", info.os());

    mustache::data figures = mustache::list();
    for (size_t i = 0; i < n; ++i) {
        const auto& f = mgr.getFigure(i);
        mustache::data row;
        row.set("index1", std::to_string(i + 1));
        row.set("title",  f.title());
        figures.push_back(row);
    }
    ctx.set("figures", figures);

    mustache::mustache tmpl(templates::index_mustache_html);
    if (!tmpl.is_valid()) { 
        const std::string msg = httpp::str_cat("Template error: ", tmpl.error_message());
        HTTPP_LOG(*_logger, error) << msg;
        return msg;
    }
    return tmpl.render(ctx);
}


// ---------------- FigureManagerServer (httpp) ----------------
#include <httpp/server.hpp>

class FigureManagerServer {
public:
    FigureManagerServer(gsp::FigureManager* mgr, std::mutex& mtx)
        : _mgr(mgr), _mtx(mtx), _logger(gsp::logging::getLogger("FigureManager")) {
        assert(_mgr != nullptr);

        _svr.get("/", [this](const httpp::server_request&, httpp::response& res) { getIndexRoute(res); });
        _svr.get("/status", [this](const httpp::server_request&, httpp::response& res) { getStatusRoute(res); });
        _svr.get("/figure/{id}", [this](const httpp::server_request& req, httpp::response& res) { getFigureRoute(req, res); });
    }

    bool listen(const char* host, const int port) { return _svr.listen(host, port); }
    httpp::server& server() { return _svr; }

private:
    // CORS stays open like before (the figures are meant to be embedded from other pages).
    static void reply(httpp::response& res, int status, std::string body, const char* type) {
        res.status = status;
        res.body = std::move(body);
        res.headers.emplace_back("Content-Type", type);
        res.headers.emplace_back("Access-Control-Allow-Origin", "*");
        res.headers.emplace_back("Access-Control-Allow-Headers", "Content-Type");
    }

    void getIndexRoute(httpp::response& res) const {
        std::lock_guard<std::mutex> g(_mtx);
        _logger->debug("GET Index");
        reply(res, 200, createHtmlIndex(*_mgr), "text/html; charset=utf-8");
    }

    void getStatusRoute(httpp::response& res) const {
        std::lock_guard<std::mutex> g(_mtx);
        _logger->debug("GET Status");

        const auto c = _mgr->count();
        std::string figs;
        figs.reserve(c * 16);
        for (size_t i = 0; i < c; ++i) {
            if (i) figs += ',';
            httpp::str_cat_to(figs, "\"/figure/", i + 1, "\"");
        }
        const std::string inst = _mgr->name().empty() ? "default" : _mgr->name();
        reply(res, 200, httpp::str_cat("{\"ok\":true,\"instance\":\"", inst, "\",\"count\":", c, ",\"figures\":[", figs, "]}"),
              "application/json");
    }

    void getFigureRoute(const httpp::server_request& req, httpp::response& res) const {
        size_t idx1{};
        try {
            idx1 = req.path_param<size_t>("id");  // "/figure/abc" or "/figure/-1" throws
        } catch (...) {
            _logger->error("Invalid figure index");
            reply(res, 400, "Invalid figure index", "text/plain; charset=utf-8");
            return;
        }

        HTTPP_LOG(*_logger, debug) << "GET Figure " << idx1;

        std::lock_guard<std::mutex> g(_mtx);
        if (idx1 == 0 || idx1 > _mgr->count()) {
            HTTPP_LOG(*_logger, error) << "Figure not found, idx must be in [1, " << _mgr->count() << "], got " << idx1;
            reply(res, 404, "Figure not found", "text/plain; charset=utf-8");
            return;
        }
        reply(res, 200, _mgr->getFigure(idx1 - 1).render(), "text/html; charset=utf-8");
    }

private:
    gsp::FigureManager* _mgr;
    std::mutex& _mtx;
    httpp::server _svr;
    gsp::logging::Logger _logger;
};


namespace gsp {

// ---------------- FigureManager Implementation ----------------

FigureManager::FigureManager(const std::string& name) : _name(name),
        _logger(gsp::logging::getLogger("FigureManager")){
    _figures.reserve(4);
}

FigureManager& FigureManager::defaultInstance() {
    static FigureManager inst("default");
    return inst;
}

FigureManager& FigureManager::instance(const std::string& name_ws) {
    std::string name = gsp::utils::trim(name_ws);
    assert(!name.empty());
    if (name == "default") {
        return defaultInstance();
    }

    static std::mutex reg_mtx;
    static std::map<std::string, std::unique_ptr<FigureManager>> registry;

    std::lock_guard<std::mutex> lock(reg_mtx);
    auto it = registry.find(name);
    if (it == registry.end()) {
        auto* raw = new FigureManager(name);
        registry[name] = std::unique_ptr<FigureManager>(raw);
        return *raw;
    }
    return *(it->second);
}

size_t FigureManager::addFigure(const Figure& f) {
    std::lock_guard<std::mutex> lock(_mtx);
    _figures.push_back(f);
    return _figures.size();
}

const Figure& FigureManager::getFigure(size_t i) const {
    return _figures.at(i);
}

size_t FigureManager::count() const {
    return _figures.size();
}

const std::string& FigureManager::name() const {
    return _name;
}

// ---------------- HTTP Server ----------------

void FigureManager::serve(int port) {
    FigureManagerServer server(this, _mtx);

    HTTPP_LOG(*_logger, info) << "Starting server on http://127.0.0.1:" << port << "/";
    _logger->info("routes: /, /figure/{id}, /status");
    if (!server.listen("0.0.0.0", port)) HTTPP_LOG(*_logger, error) << "Cannot listen on port " << port;
}

// ---------------- Static Export ----------------

void FigureManager::save(const std::string& path) {
    std::lock_guard<std::mutex> lock(_mtx);
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) {
        HTTPP_LOG(*_logger, error) << "Cannot open file: " << path;
        return;
    }

    std::string html = createHtmlIndex(*this);
    ofs << html;
    ofs.close();

    HTTPP_LOG(*_logger, info) << "Static index page written to: " << path;
}

} // namespace gsp
