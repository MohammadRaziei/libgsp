//
// GraphPlot: a graph (nodes, edges) and an optional signal as a Plot.
//
// The constructor copies what it needs (coordinates, edges, signal), so the plot stays valid
// after the graph is changed or destroyed, and can be rendered from the server thread.
// This header does not include Eigen.
//

#ifndef LIBGSP_PLOTTING_GRAPHPLOT_H
#define LIBGSP_PLOTTING_GRAPHPLOT_H
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <tuple>
#include <vector>

#include "libgsp/plotting/Plot.h"

namespace gsp {

class BaseGraph;
template <typename T>
class Signal;

// t in [0, 1] (signal normalised over its range) -> CSS color.
using ColorStrategy = std::function<std::string(double t)>;
// (node index, signal value or 0 when there is no signal, node name or "") -> tooltip text.
using TooltipStrategy = std::function<std::string(uint32_t node, double value, const std::string& name)>;

// Built-in colormaps for ColorStrategy.
GSP_API std::string viridis(double t);
GSP_API std::string coolwarm(double t);

class GSP_API GraphPlot : public Plot {
   public:
    explicit GraphPlot(const BaseGraph& graph);
    GraphPlot(const BaseGraph& graph, const Signal<double>& signal);

    // Signal values per node; size must equal the number of nodes (std::invalid_argument otherwise).
    GraphPlot& setSignal(const std::vector<double>& values);
    GraphPlot& clearSignal();
    GraphPlot& setSignalStyle(SignalStyle style);
    GraphPlot& setStemDirection(double x, double y, double z);  // default: normal of the graph plane, else +z
    GraphPlot& setSignalScale(double scale);   // stem length: value * scale (default: longest = 1/4 of the graph)
    GraphPlot& setShowStems(bool on);          // signal stems and their values (default on)
    GraphPlot& setColormap(ColorStrategy f);   // empty function => one fixed node color
    GraphPlot& setTooltip(TooltipStrategy f);  // empty function => default text

    size_t numNodes() const;
    size_t numEdges() const;  // after dropping self loops and duplicate undirected edges
    const char* typeName() const override { return "graph"; }

   protected:
    std::vector<Primitive> computePrimitives() const override;
    std::optional<Colorbar> computeColorbar() const override;

   private:
    std::vector<std::array<double, 3>> _coords;
    std::vector<std::string> _names;
    std::vector<std::tuple<uint32_t, uint32_t, double>> _edges;
    std::vector<double> _signal;  // empty => no signal
    double _signal_scale = 0.0;  // 0 => automatic
    SignalStyle _style = SignalStyle::Auto;
    std::array<double, 3> _stem_dir{0, 0, 0};  // 0 => automatic
    bool _show_stems = true;
    ColorStrategy _colormap;
    TooltipStrategy _tooltip;
};

}  // namespace gsp

#endif  // LIBGSP_PLOTTING_GRAPHPLOT_H
