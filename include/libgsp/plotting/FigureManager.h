//
// Created by Mohammad on 8/22/2025.
//

#ifndef LIBGSP_FIGUREMANAGER_H
#define LIBGSP_FIGUREMANAGER_H
#pragma once

#include <chrono>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "libgsp/plotting/Figure.h"
#include "libgsp/plotting/Registry.h"
#include "libgsp/plotting/Render.h"
#include "libgsp/utils/Export.h"
#include "libgsp/utils/Logging.h"

namespace gsp {

// How the index page lists the figures until the person chooses the other way in the browser.
enum class IndexView { Grid, List };

// Serve `figures` and block until Ctrl+C (SIGINT/SIGTERM), without touching any named manager.
GSP_API void serve(const std::vector<Figure>& figures, int port = 8080, const std::string& host = "127.0.0.1",
                   Theme theme = Theme::Auto, IndexView view = IndexView::Grid);

// A server that runs in the background, so the program can go on changing the figures: open pages follow the
// changes by themselves (over a WebSocket). port 0 takes a free one. The destructor stops it.
class GSP_API FigureServer {
   public:
    explicit FigureServer(const std::vector<Figure>& figures, int port = 8080, const std::string& host = "127.0.0.1",
                          Theme theme = Theme::Auto, IndexView view = IndexView::Grid);
    ~FigureServer();
    FigureServer(const FigureServer&) = delete;
    FigureServer& operator=(const FigureServer&) = delete;

    std::string url() const;
    void stop();  // may be called more than once, from any thread
    void wait() const;                                      // until stop()
    bool waitFor(std::chrono::milliseconds timeout) const;  // true once stopped

   private:
    struct Impl;
    std::unique_ptr<Impl> _impl;
};

// Registry of figures + the render pipeline and assets they share. Thread safe.
class GSP_API FigureManager {
   public:
    FigureManager(const FigureManager&) = delete;
    FigureManager& operator=(const FigureManager&) = delete;

    // --- default instance ---
    static FigureManager& defaultInstance();

    // --- named instance registry ---
    static FigureManager& instance(const std::string& name = "default");

    // --- figures ---
    // Figures are handles: later changes to an added figure are visible to save() and serve().
    Figure figure(const std::string& title = "");  // creates and adds one
    size_t add(const Figure& figure);              // returns the new count
    Figure get(size_t i) const;                    // std::out_of_range if i >= count()

    size_t count() const;
    const std::string& name() const;
    // Theme for the index page and every figure that does not choose its own.
    FigureManager& setTheme(Theme t);
    Theme theme() const;
    FigureManager& setView(IndexView v);
    IndexView view() const;

    // --- rendering ---
    FigureManager& useRender(RenderMiddleware mw);  // onion middleware applied to every axis fragment
    RenderPipeline& pipeline() { return _pipeline; }
    AssetRegistry& assets() { return _assets; }
    // Page of figure `i` (0-based), rendered with this manager's pipeline and assets.
    std::string renderFigure(size_t i, RenderContext ctx = {}) const;

    // --- output ---
    // Blocks until Ctrl+C (SIGINT/SIGTERM); std::runtime_error if the port cannot be bound.
    // It owns the process signal handlers meanwhile, so run one server at a time.
    // HTTP server (httpp). Listens on `host` (default: loopback only).
    void serve(int port = 8080, const std::string& host = "127.0.0.1");
    // No server needed. save(path) writes the index to `path` and the figures next to it
    // as <stem>-figure-N.html; saveDir(dir) writes dir/index.html and dir/figure-N.html.
    void save(const std::string& path);
    void saveDir(const std::string& dir);

   private:
    friend class FigureServer;
    friend GSP_API void serve(const std::vector<Figure>&, int, const std::string&, Theme, IndexView);

    explicit FigureManager(const std::string& name);
    void writeSite(const std::string& dir, const std::string& index_name, const std::string& figure_prefix);

    mutable std::mutex _mtx;
    std::vector<Figure> _figures;
    std::string _name;
    Theme _theme = Theme::Auto;
    IndexView _view = IndexView::Grid;
    RenderPipeline _pipeline;
    AssetRegistry _assets;
    gsp::logging::Logger _logger;
};

}  // namespace gsp

#endif  // LIBGSP_FIGUREMANAGER_H
