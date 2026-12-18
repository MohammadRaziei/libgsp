//
// Created by Mohammad on 8/22/2025.
//

#include "libgsp/plotting/FigureManager.h"

#include <cassert>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <map>
#include <memory>
#include <mutex>

#include "mustache.hpp"           // for Mustache templating
#include <httpp/str_cat.hpp>

#include "libgsp/utils/String.h"  // for trim()
#include "libgsp/utils/GspInfo.h"

#include "templates/assets/libgsp_logo_svg.h"
#include "templates/gsp_js.h"
#include "templates/index_mustache_html.h"
#include "templates/assets/libgsp_logo_ascii_txt.h"

#include "Templates.h"


namespace fs = std::filesystem;
using namespace kainjow;

// ---------------- Template Rendering Helpers ----------------

/**
 * Renders the index page listing all figures using 'index.mustache.html'.
 */
struct IndexLinks {
    bool is_server = true;
    std::string prefix = "/figure/";  // href of figure N = prefix + N + suffix
    std::string suffix;
};

std::string createHtmlIndex(const gsp::FigureManager& mgr, const IndexLinks& links = {}) {
    mustache::data ctx;
    gsp::logging::Logger _logger = gsp::logging::getLogger("FigureManager");

    const size_t n = mgr.count();
    ctx.set("count", std::to_string(n));
    ctx.set("theme", std::string(gsp::toString(mgr.theme())));
    ctx.set("has_figures", n > 0 ? "true" : "");
    ctx.set("is_server", mustache::data(links.is_server));
    ctx.set("href_prefix", links.prefix);
    ctx.set("href_suffix", links.suffix);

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
        const auto f = mgr.getFigure(i);
        mustache::data row;
        row.set("index1", std::to_string(i + 1));
        row.set("title",  f->title());
        figures.push_back(row);
    }
    ctx.set("figures", figures);

    mustache::mustache tmpl(templates::index_mustache_html);
    if (!tmpl.is_valid()) { 
        const std::string msg = httpp::str_cat("Template error: ", tmpl.error_message());
        GSP_LOG(_logger, error) << msg;
        return msg;
    }
    return tmpl.render(ctx);
}


// ---------------- FigureManagerServer (httpp) ----------------
#include <httpp/server.hpp>

// Does not lock the manager while rendering: FigureManager methods lock themselves, and a render
// can take long (many figures, big graphs).
class FigureManagerServer {
public:
    explicit FigureManagerServer(gsp::FigureManager* mgr)
        : _mgr(mgr), _logger(gsp::logging::getLogger("FigureManager")) {
        assert(_mgr != nullptr);

        _svr.get("/", [this](const httpp::server_request&, httpp::response& res) { getIndexRoute(res); });
        _svr.get("/assets/gsp.js", [](const httpp::server_request&, httpp::response& res) {
            reply(res, 200, templates::gsp_js, "text/javascript; charset=utf-8");
        });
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
        _logger.debug("GET Index");
        reply(res, 200, createHtmlIndex(*_mgr), "text/html; charset=utf-8");
    }

    void getStatusRoute(httpp::response& res) const {
        _logger.debug("GET Status");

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
            _logger.error("Invalid figure index");
            reply(res, 400, "Invalid figure index", "text/plain; charset=utf-8");
            return;
        }

        GSP_LOG(_logger, debug) << "GET Figure " << idx1;

        const size_t n = _mgr->count();
        if (idx1 == 0 || idx1 > n) {
            GSP_LOG(_logger, error) << "Figure not found, idx must be in [1, " << n << "], got " << idx1;
            reply(res, 404, "Figure not found", "text/plain; charset=utf-8");
            return;
        }
        reply(res, 200, _mgr->renderFigure(idx1 - 1), "text/html; charset=utf-8");
    }

private:
    gsp::FigureManager* _mgr;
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

std::shared_ptr<Figure> FigureManager::figure(const std::string& title) {
    auto f = std::make_shared<Figure>(title);
    addFigure(f);
    return f;
}

size_t FigureManager::addFigure(std::shared_ptr<Figure> f) {
    if (!f) throw std::invalid_argument("FigureManager::addFigure: null figure");
    std::lock_guard<std::mutex> lock(_mtx);
    _figures.push_back(std::move(f));
    return _figures.size();
}

size_t FigureManager::addFigure(const Figure& f) {
    return addFigure(std::make_shared<Figure>(f));
}

std::shared_ptr<Figure> FigureManager::getFigure(size_t i) const {
    std::lock_guard<std::mutex> lock(_mtx);
    return _figures.at(i);
}

size_t FigureManager::count() const {
    std::lock_guard<std::mutex> lock(_mtx);
    return _figures.size();
}

const std::string& FigureManager::name() const {
    return _name;
}

FigureManager& FigureManager::useRender(RenderMiddleware mw) {
    _pipeline.use(std::move(mw));
    return *this;
}

FigureManager& FigureManager::setTheme(Theme t) {
    std::lock_guard<std::mutex> g(_mtx);
    _theme = t;
    return *this;
}

Theme FigureManager::theme() const {
    std::lock_guard<std::mutex> g(_mtx);
    return _theme;
}

std::string FigureManager::renderFigure(size_t i, RenderContext ctx) const {
    const auto fig = getFigure(i);
    if (ctx.theme == Theme::Auto) ctx.theme = theme();
    ctx.pipeline = &_pipeline;
    ctx.assets = &_assets;
    return fig->render(ctx);
}

// ---------------- HTTP Server ----------------

void FigureManager::serve(int port, const std::string& host) {
    FigureManagerServer server(this);

    GSP_LOG(_logger, info) << "Starting server on http://" << host << ":" << port << "/";
    _logger.info("routes: /, /figure/{id}, /status");
    if (!server.listen(host.c_str(), port)) GSP_LOG(_logger, error) << "Cannot listen on " << host << ":" << port;
}

// ---------------- Static Export (no server) ----------------

void FigureManager::writeSite(const std::string& dir, const std::string& index_name, const std::string& figure_prefix) {
    std::error_code ec;
    fs::create_directories(dir.empty() ? fs::path(".") : fs::path(dir), ec);
    if (ec) throw std::runtime_error("FigureManager: cannot create directory " + dir + ": " + ec.message());

    const size_t n = count();
    for (size_t i = 0; i < n; ++i) {
        RenderContext ctx;
        ctx.assetMode = AssetMode::Inline;
        const std::string html = renderFigure(i, ctx);
        const fs::path file = fs::path(dir) / (figure_prefix + std::to_string(i + 1) + ".html");
        std::ofstream ofs(file, std::ios::binary);
        if (!ofs) throw std::runtime_error("FigureManager: cannot write " + file.string());
        ofs << html;
    }

    IndexLinks links;
    links.is_server = false;
    links.prefix = figure_prefix;
    links.suffix = ".html";
    const fs::path index = fs::path(dir) / index_name;
    std::ofstream ofs(index, std::ios::binary);
    if (!ofs) throw std::runtime_error("FigureManager: cannot write " + index.string());
    ofs << createHtmlIndex(*this, links);
    GSP_LOG(_logger, info) << "Static site written: " << index.string() << " (" << n << " figure(s))";
}

void FigureManager::saveDir(const std::string& dir) {
    writeSite(dir, "index.html", "figure-");
}

void FigureManager::save(const std::string& path) {
    const fs::path p(path);
    const std::string stem = p.stem().string();
    writeSite(p.parent_path().string(), p.filename().string(), stem + "-figure-");
}

} // namespace gsp
