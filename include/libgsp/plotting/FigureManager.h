//
// Created by Mohammad on 8/22/2025.
//

#ifndef LIBGSP_FIGUREMANAGER_H
#define LIBGSP_FIGUREMANAGER_H
#pragma once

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
    // Create a figure owned by (shared with) the manager: later changes to it are visible to
    // save() and serve().
    std::shared_ptr<Figure> figure(const std::string& title = "");
    size_t addFigure(std::shared_ptr<Figure> f);  // returns the new count
    // Legacy: stores a COPY of `f` (title and layout changes made to `f` afterwards are not seen;
    // axes are shared). Prefer figure() or addFigure(shared_ptr).
    size_t addFigure(const gsp::Figure& f);
    std::shared_ptr<Figure> getFigure(size_t i) const;  // std::out_of_range if i >= count()

    size_t count() const;
    const std::string& name() const;
    // Theme for the index page and every figure that does not choose its own.
    FigureManager& setTheme(Theme t);
    Theme theme() const;

    // --- rendering ---
    FigureManager& useRender(RenderMiddleware mw);  // onion middleware applied to every axis fragment
    RenderPipeline& pipeline() { return _pipeline; }
    AssetRegistry& assets() { return _assets; }
    // Page of figure `i` (0-based), rendered with this manager's pipeline and assets.
    std::string renderFigure(size_t i, RenderContext ctx = {}) const;

    // --- output ---
    // Blocking HTTP server (httpp). Listens on `host` (default: loopback only).
    void serve(int port = 8080, const std::string& host = "127.0.0.1");
    // No server needed. save(path) writes the index to `path` and the figures next to it
    // as <stem>-figure-N.html; saveDir(dir) writes dir/index.html and dir/figure-N.html.
    void save(const std::string& path);
    void saveDir(const std::string& dir);

   private:
    explicit FigureManager(const std::string& name);
    void writeSite(const std::string& dir, const std::string& index_name, const std::string& figure_prefix);

    mutable std::mutex _mtx;
    std::vector<std::shared_ptr<Figure>> _figures;
    std::string _name;
    Theme _theme = Theme::Auto;
    RenderPipeline _pipeline;
    AssetRegistry _assets;
    gsp::logging::Logger _logger;
};

}  // namespace gsp

#endif  // LIBGSP_FIGUREMANAGER_H
