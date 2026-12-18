//
// Created by Mohammad on 8/23/2025.
//

#ifndef LIBGSP_FIGURE_H
#define LIBGSP_FIGURE_H
#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <vector>

#include "libgsp/plotting/Types.h"
#include "libgsp/utils/Export.h"
#include "libgsp/utils/Logging.h"

namespace gsp {

// Forward declaration
class Axis;

// Layout configuration for the figure grid
struct FigureLayout {
    uint32_t rows = 1;
    uint32_t cols = 1;
    float gap_px = 12.0f;
    std::string css_class;
};

// A page: a rows x cols grid of Axis cells (a cell block can be merged with subplot({..})).
// Thread safe: layout changes and render() may run on different threads.
class GSP_API Figure {
   public:
    // Constructor: creates a 1x1 figure by default
    explicit Figure(const std::string& title = "");
    Figure(const Figure& other);              // axes are shared with `other` (shallow)
    Figure& operator=(const Figure& other);

    // --- Title ---
    Figure& setTitle(const std::string& t);
    // Theme of the page and of every axis in it (an axis may choose its own). Auto: the manager's
    // theme if there is one, else the browser's.
    Figure& setTheme(Theme t);
    Theme theme() const;
    std::string title() const;

    // --- Grid setup ---
    Figure& setSubplot(uint32_t r, uint32_t c);
    Figure& setLayout(FigureLayout l);
    FigureLayout layout() const;

    uint32_t rows() const;
    uint32_t cols() const;
    uint32_t subplotCount() const;  // number of grid cells

    // --- Subplot access (by index or row/col) ---
    Axis& subplot(uint32_t index);
    Axis& subplot(uint32_t r, uint32_t c);
    Axis& subplot(const std::set<uint32_t>& indices);  // merges a rectangular block into one Axis

    // --- Rendering ---
    // Full HTML page. Assets of all axes are collected once (by key); every axis fragment goes
    // through ctx.pipeline when one is set. With the default context the page needs a server for
    // its assets (AssetMode::Linked); saveHtml() uses AssetMode::Inline instead.
    std::string render() const;
    std::string render(const RenderContext& ctx) const;

    // Write a self-contained page (no server needed).
    void saveHtml(const std::string& path) const;

    uint32_t numSubplots() const;  // number of distinct axes (merged blocks count once)

    uint64_t uid() const { return _uid; }

   private:
    Figure& resizeLocked(uint32_t r, uint32_t c);
    void remakeLocked();
    uint32_t idxLocked(uint32_t r, uint32_t c) const;

   private:
    mutable std::mutex _mtx;
    uint64_t _uid;
    std::string _title;
    Theme _theme = Theme::Auto;
    FigureLayout _layout;

    // Managed collection of subplots
    std::vector<std::shared_ptr<Axis>> _axes;

    gsp::logging::Logger _logger;
};

}  // namespace gsp

#endif  // LIBGSP_FIGURE_H
