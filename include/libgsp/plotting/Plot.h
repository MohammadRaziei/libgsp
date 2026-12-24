//
// Plot: one data layer of an Axis ("hold on").
//
// Plot and its subclasses are cheap value handles: copies refer to the same plot, which lives
// as long as any handle or axis does. The data is in a PlotModel: it produces bounds() and a list
// of Primitives, and every View draws those, so a new plot works on every backend.
//
// Extension point: derive a PlotModel (override computePrimitives()) and a handle for it:
//   class MyPlot : public PlotHandle<MyPlot> { public: MyPlot() : PlotHandle(std::make_shared<MyModel>()) {} };
//
// Thread safety: setters, bounds(), primitives() and version() may be called from different
// threads. A model must change its own state only through mutate().
//

#ifndef LIBGSP_PLOTTING_PLOT_H
#define LIBGSP_PLOTTING_PLOT_H
#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "libgsp/plotting/Types.h"

namespace gsp {

// How a graph signal is shown. Auto: stems for planar graphs, colour otherwise.
enum class SignalStyle { Auto, Color, Stem, Both, None };

class GSP_API PlotModel {
   public:
    PlotModel();
    virtual ~PlotModel();
    PlotModel(const PlotModel&) = delete;
    PlotModel& operator=(const PlotModel&) = delete;

    void setLabel(const std::string& label);
    std::string label() const;
    void setStyle(const Style& style);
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

class GSP_API Plot {
   public:
    explicit Plot(std::shared_ptr<PlotModel> model);  // std::invalid_argument if null
    // no move operations on purpose: a moved-from handle stays usable
    Plot(const Plot&) = default;
    Plot& operator=(const Plot&) = default;

    Plot& setLabel(const std::string& label);
    std::string label() const;
    Plot& setStyle(const Style& style);
    Style style() const;
    Bounds bounds() const;
    std::shared_ptr<const std::vector<Primitive>> primitives() const;
    uint64_t version() const;
    std::optional<Colorbar> colorbar() const;
    std::optional<Fragment> renderFor(const std::string& viewKey, const RenderContext& ctx) const;
    const char* typeName() const;

   protected:
    template <class M>
    M& model() const {
        return static_cast<M&>(*_model);
    }

   private:
    std::shared_ptr<PlotModel> _model;
};

// Gives the chaining setters the type of the derived handle.
template <class D>
class GSP_API PlotHandle : public Plot {
   public:
    using Plot::Plot;
    D& setLabel(const std::string& label) {
        Plot::setLabel(label);
        return static_cast<D&>(*this);
    }
    D& setStyle(const Style& style) {
        Plot::setStyle(style);
        return static_cast<D&>(*this);
    }
};

// ---------------------------------------------------------------------------
// Ready-made plots
// ---------------------------------------------------------------------------

// Arbitrary primitives, handed over as they are.
class GSP_API PrimitivePlot : public PlotHandle<PrimitivePlot> {
   public:
    explicit PrimitivePlot(std::vector<Primitive> prims = {});
    PrimitivePlot& setPrimitives(std::vector<Primitive> prims);
    PrimitivePlot& add(Primitive p);
};

// HTML that is shown as it is in every view.
class GSP_API RawHtmlPlot : public PlotHandle<RawHtmlPlot> {
   public:
    explicit RawHtmlPlot(std::string html = {});
    RawHtmlPlot& setHtml(std::string html);
    std::string html() const;
};

// x/y(/z) samples. z is optional (empty => 2D).
class GSP_API XYModel : public PlotModel {
   public:
    // x, y (and z if given) must have the same size, otherwise std::invalid_argument.
    void setData(std::vector<double> x, std::vector<double> y, std::vector<double> z);
    size_t size() const;

   protected:
    std::vector<double> _x, _y, _z;
};

template <class D>
class GSP_API XYPlot : public PlotHandle<D> {
   public:
    using PlotHandle<D>::PlotHandle;
    D& setData(std::vector<double> x, std::vector<double> y, std::vector<double> z = {}) {
        this->template model<XYModel>().setData(std::move(x), std::move(y), std::move(z));
        return static_cast<D&>(*this);
    }
    size_t size() const { return this->template model<XYModel>().size(); }
};

// One marker per sample; non-finite samples are skipped.
class GSP_API ScatterPlot : public XYPlot<ScatterPlot> {
   public:
    ScatterPlot(std::vector<double> x = {}, std::vector<double> y = {}, std::vector<double> z = {});
};

// Samples joined by segments; a non-finite sample leaves a gap.
class GSP_API LinePlot : public XYPlot<LinePlot> {
   public:
    LinePlot(std::vector<double> x = {}, std::vector<double> y = {}, std::vector<double> z = {});
};

// Vertical stems from `baseline` (default 0) to y (2D); with z given, stems rise along z (3D).
class GSP_API StemPlot : public XYPlot<StemPlot> {
   public:
    StemPlot(std::vector<double> x = {}, std::vector<double> y = {}, std::vector<double> z = {});
    StemPlot& setBaseline(double base);
};

}  // namespace gsp

#endif  // LIBGSP_PLOTTING_PLOT_H
