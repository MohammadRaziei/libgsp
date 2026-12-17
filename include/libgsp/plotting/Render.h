//
// Rendering layer.
//
//   Axis --(Layers of Primitives)--> AxisRenderer (a "View": svg2d, three3d, ...) --> Fragment
//   Fragment --> RenderPipeline (onion middleware: theme, watermark, minify, ...) --> Fragment
//
// The render pipeline is deliberately independent of HTTP: save(), Jupyter and the server all use it.
//

#ifndef LIBGSP_PLOTTING_RENDER_H
#define LIBGSP_PLOTTING_RENDER_H
#pragma once

#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "libgsp/plotting/AxisSpec.h"
#include "libgsp/plotting/Types.h"

namespace gsp {

// One Plot as seen by a renderer. `prims` already contains only what the renderer's caps allow.
struct Layer {
    std::string label;
    Style style;
    Bounds bounds;
    std::shared_ptr<const std::vector<Primitive>> prims;
};

struct AxisModel {
    AxisSpec spec;
    Bounds bounds;  // union of all layers
    std::vector<Layer> layers;
};

class GSP_API AxisRenderer {
   public:
    virtual ~AxisRenderer();
    virtual Fragment render(const AxisModel& model, const RenderContext& ctx) const = 0;
    virtual RendererCaps caps() const = 0;
};

// Static SVG, no JavaScript. Draws Point, Segment, 2D Stem and Text; ignores z.
class GSP_API Svg2DRenderer : public AxisRenderer {
   public:
    static constexpr const char* kKey = "svg2d";

    Fragment render(const AxisModel& model, const RenderContext& ctx) const override;
    RendererCaps caps() const override;

    // The <svg> element only (with its scoped <style> inside). `standalone` adds the XML
    // declaration so the string can be written as a .svg file.
    static std::string svg(const AxisModel& model, const RenderContext& ctx, bool standalone = false);
};

// ---------------------------------------------------------------------------
// Middleware (onion): `next` runs the rest of the chain.
// ---------------------------------------------------------------------------
using RenderNext = std::function<Fragment(Fragment, const RenderContext&)>;
using RenderMiddleware = std::function<Fragment(Fragment, const RenderContext&, const RenderNext&)>;

class GSP_API RenderPipeline {
   public:
    // The first middleware added is the outermost one.
    RenderPipeline& use(RenderMiddleware mw);
    Fragment run(Fragment f, const RenderContext& ctx) const;
    size_t size() const;

   private:
    mutable std::mutex _mtx;
    std::vector<RenderMiddleware> _chain;
};

}  // namespace gsp

#endif  // LIBGSP_PLOTTING_RENDER_H
