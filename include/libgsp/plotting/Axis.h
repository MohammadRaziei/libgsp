//
// Created by Mohammad on 8/24/2025.
//
// Axis = one cell of a Figure = a coordinate system (like matplotlib's Axes):
//   AxisSpec   title, labels, limits, grid, theme        (backend independent)
//   Plots      data layers, "hold on" by default          (backend independent)
//   View       key of the renderer that draws it          ("svg", "webgl", ...)
//
// Everything below is thread safe. Callbacks registered with on() run on the thread that calls
// emit() (a server thread); they should change state and call invalidate(), nothing more.
//

#ifndef LIBGSP_AXIS_H
#define LIBGSP_AXIS_H
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "libgsp/plotting/AxisSpec.h"
#include "libgsp/plotting/Plot.h"
#include "libgsp/plotting/Registry.h"
#include "libgsp/plotting/Types.h"

namespace gsp {

enum class View { Svg, WebGL };

class BaseGraph;
class GraphPlot;
template <typename T>
class Signal;

class GSP_API Axis {
   public:
    // default: width = "100%", height = "400px"
    explicit Axis(const std::string& width = "100%", const std::string& height = "400px");
    ~Axis();
    // Copies share state (shallow), like Figure's cells do.
    Axis(const Axis&);
    Axis& operator=(const Axis&);

    // --- Title ---
    Axis& setTitle(const std::string& title);
    bool hasTitle() const;
    std::string title() const;

    // --- Dimensions (CSS strings) ---
    Axis& setWidth(const std::string& width);
    Axis& setHeight(const std::string& height);
    Axis& setSize(const std::string& width, const std::string& height);
    std::string width() const;
    std::string height() const;

    // --- View (backend) ---
    Axis& setView(View view);
    Axis& setCamera(double azimuth, double elevation);  // degrees; elevation 90 = top view
    Axis& setView(const std::string& key);  // a key of the ViewRegistry; else std::invalid_argument
    std::string view() const;
    Axis& setIsolation(Isolation mode);     // Module (default) | Iframe (ShadowDom falls back to Module)
    Isolation isolation() const;

    // --- Plots (layers) ---
    // hold on (default): plot() adds a layer. hold off: plot() replaces all layers first.
    // The axis owns its plots. The returned reference is valid until clear(), or until the
    // next added plot when holding is off.
    LinePlot& line(std::vector<double> x, std::vector<double> y, std::vector<double> z = {});
    ScatterPlot& scatter(std::vector<double> x, std::vector<double> y, std::vector<double> z = {});
    StemPlot& stem(std::vector<double> x, std::vector<double> y, std::vector<double> z = {});
    GraphPlot& graph(const BaseGraph& graph);
    GraphPlot& graph(const BaseGraph& graph, const Signal<double>& signal);
    // A plot by its PlotRegistry name.
    Plot& plot(const std::string& type, const PlotRegistry::Config& config = {});
    // Any Plot subclass, constructed from `args`.
    template <class P, class... Args>
    P& add(Args&&... args) {
        auto p = std::make_shared<P>(std::forward<Args>(args)...);
        P& ref = *p;
        attach(std::move(p));
        return ref;
    }
    Axis& clear();
    Axis& hold(bool on = true);
    bool holding() const;
    size_t plotCount() const;

    // --- Spec ---
    Axis& setSpec(const AxisSpec& spec);
    AxisSpec spec() const;
    Axis& setXLabel(const std::string& s);
    Axis& setYLabel(const std::string& s);
    Axis& setZLabel(const std::string& s);
    Axis& setXLim(double lo, double hi);
    Axis& setYLim(double lo, double hi);
    Axis& setZLim(double lo, double hi);
    Axis& setGrid(bool on);
    Axis& setEqualAspect(bool on);
    Axis& setTheme(Theme t);
    Axis& setToolbar(bool on);
    Axis& setLegend(bool on);
    Axis& setLegendPosition(LegendPosition position);

    // --- Events from the browser ---
    Axis& on(const std::string& eventName, std::function<void(const Event&)> cb);
    void emit(const Event& e) const;

    // --- Versioning ---
    // Increases when anything that affects the output changes (own state or any plot).
    uint64_t version() const;
    void invalidate();  // bump version() without changing anything (e.g. data changed outside)

    // --- Rendering (cached per version and context) ---
    Fragment render(const RenderContext& ctx) const;
    void saveSvg(const std::string& path) const;  // standalone SVG of the current layers

   private:
    void attach(std::shared_ptr<Plot> p);

    struct Impl;
    std::shared_ptr<Impl> _impl;
};

}  // namespace gsp

#endif  // LIBGSP_AXIS_H
