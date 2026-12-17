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
#include <optional>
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
    std::optional<Colorbar> colorbar;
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
// Vector view. Graph axes can be rotated in the browser; saveSvg needs no JavaScript.
class GSP_API SvgRenderer : public AxisRenderer {
   public:
    static constexpr const char* kKey = "svg";

    Fragment render(const AxisModel& model, const RenderContext& ctx) const override;
    RendererCaps caps() const override;

    static std::string svg(const AxisModel& model, const RenderContext& ctx, bool standalone = false);
};
using Svg2DRenderer = SvgRenderer;  // previous name

// GPU view of the same scene, for large graphs.
class GSP_API WebGLRenderer : public AxisRenderer {
   public:
    static constexpr const char* kKey = "webgl";
    Fragment render(const AxisModel& model, const RenderContext& ctx) const override;
    RendererCaps caps() const override;
};

// SVG first, with a switch to WebGL that keeps the camera.
class GSP_API HybridRenderer : public AxisRenderer {
   public:
    static constexpr const char* kKey = "hybrid";
    Fragment render(const AxisModel& model, const RenderContext& ctx) const override;
    RendererCaps caps() const override;
};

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
