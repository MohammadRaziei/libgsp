//
// Plot: one data layer of an Axis ("hold on"). A Plot knows its data, not its backend:
// it produces bounds() and a list of Primitives; every View draws those, so a new Plot
// works on every backend without extra code.
//
// Extension point (NVI): derive and override computePrimitives() (and optionally
// computeBounds()). Public bounds()/primitives()/version() are not virtual.
//
// Thread safety: setters of the plots below, bounds(), primitives() and version() may be called
// from different threads. A derived class must change its own state only through mutate().
//

#ifndef LIBGSP_PLOTTING_PLOT_H
#define LIBGSP_PLOTTING_PLOT_H
#pragma once

#include <atomic>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "libgsp/plotting/Types.h"

namespace gsp {

// How a graph signal is shown. Auto: stems for planar graphs, colour otherwise.
enum class SignalStyle { Auto, Color, Stem, Both, None };

class GSP_API Plot {
   public:
    Plot();
    virtual ~Plot();
    Plot(const Plot&) = delete;
    Plot& operator=(const Plot&) = delete;

    Plot& setLabel(const std::string& label);
    std::string label() const;
    Plot& setStyle(const Style& style);
    Style style() const;

    // Cached; recomputed only when version() changed.
    Bounds bounds() const;
    std::shared_ptr<const std::vector<Primitive>> primitives() const;

    // Increases on every change. Axis::version() is built from these.
    uint64_t version() const { return _version.load(std::memory_order_acquire); }

    // Optional: a plot that wants to draw itself in a given view (e.g. RawHtmlPlot) returns its
    // own fragment; its primitives are then NOT given to the renderer.
    virtual std::optional<Fragment> renderFor(const std::string& viewKey, const RenderContext& ctx) const;

    virtual const char* typeName() const { return "plot"; }

   protected:
    virtual std::vector<Primitive> computePrimitives() const = 0;
    // `prims` is the result of computePrimitives(); override for a cheaper or tighter answer.
    virtual std::optional<Colorbar> computeColorbar() const { return std::nullopt; }

   public:
    std::optional<Colorbar> colorbar() const { return computeColorbar(); }

   protected:
    virtual Bounds computeBounds(const std::vector<Primitive>& prims) const;

    // Run `f` (which changes this object's data) under the state lock, then bump version().
    template <class F>
    void mutate(F&& f) {
        {
            std::lock_guard<std::mutex> g(_state_mtx);
            f();
        }
        touch();
    }
    void touch();

    // Run `f` (which reads this object's data) under the state lock and return its result.
    template <class F>
    auto read(F&& f) const -> decltype(f()) {
        std::lock_guard<std::mutex> g(_state_mtx);
        return f();
    }

   private:
    void refresh() const;

    mutable std::mutex _state_mtx;  // guards derived data, label/style and the caches below
    std::string _label;
    Style _style;
    std::atomic<uint64_t> _version{1};

    mutable uint64_t _cached_version = 0;
    mutable Bounds _cached_bounds;
    mutable std::shared_ptr<const std::vector<Primitive>> _cached_prims;
};

// ---------------------------------------------------------------------------
// Ready-made plots
// ---------------------------------------------------------------------------

// Arbitrary primitives, handed over as they are.
class GSP_API PrimitivePlot : public Plot {
   public:
    explicit PrimitivePlot(std::vector<Primitive> prims = {});
    PrimitivePlot& setPrimitives(std::vector<Primitive> prims);
    PrimitivePlot& add(Primitive p);
    const char* typeName() const override { return "primitives"; }

   protected:
    std::vector<Primitive> computePrimitives() const override;

   private:
    std::vector<Primitive> _prims;
};

// HTML that is shown as it is in every view (backward compatible with Axis::setBodyHtml).
class GSP_API RawHtmlPlot : public Plot {
   public:
    explicit RawHtmlPlot(std::string html = {});
    RawHtmlPlot& setHtml(std::string html);
    std::string html() const;
    std::optional<Fragment> renderFor(const std::string& viewKey, const RenderContext& ctx) const override;
    const char* typeName() const override { return "raw_html"; }

   protected:
    std::vector<Primitive> computePrimitives() const override { return {}; }

   private:
    std::string _html;
};

// Shared storage of x/y(/z) samples. z is optional (empty => 2D).
class GSP_API XYPlot : public Plot {
   public:
    // x, y (and z if given) must have the same size, otherwise std::invalid_argument.
    XYPlot& setData(std::vector<double> x, std::vector<double> y, std::vector<double> z = {});
    size_t size() const;

   protected:
    XYPlot() = default;
    std::vector<double> _x, _y, _z;
};

// One marker per sample; non-finite samples are skipped.
class GSP_API ScatterPlot : public XYPlot {
   public:
    ScatterPlot() = default;
    ScatterPlot(std::vector<double> x, std::vector<double> y, std::vector<double> z = {});
    const char* typeName() const override { return "scatter"; }

   protected:
    std::vector<Primitive> computePrimitives() const override;
};

// Samples joined by segments; a non-finite sample leaves a gap.
class GSP_API LinePlot : public XYPlot {
   public:
    LinePlot() = default;
    LinePlot(std::vector<double> x, std::vector<double> y, std::vector<double> z = {});
    const char* typeName() const override { return "line"; }

   protected:
    std::vector<Primitive> computePrimitives() const override;
};

// Vertical stems from `baseline` (default 0) to y (2D); with z given, stems rise along z (3D).
class GSP_API StemPlot : public XYPlot {
   public:
    StemPlot() = default;
    StemPlot(std::vector<double> x, std::vector<double> y, std::vector<double> z = {});
    StemPlot& setBaseline(double base);
    const char* typeName() const override { return "stem"; }

   protected:
    std::vector<Primitive> computePrimitives() const override;

   private:
    double _base = 0.0;
};

}  // namespace gsp

#endif  // LIBGSP_PLOTTING_PLOT_H
