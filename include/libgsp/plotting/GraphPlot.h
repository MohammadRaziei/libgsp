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

#include <cstdint>
#include <functional>
#include <memory>
#include <type_traits>
#include <string>
#include <vector>

#include <Eigen/Core>

#include "libgsp/plotting/Channel.h"
#include "libgsp/plotting/Colormap.h"
#include "libgsp/plotting/Plot.h"

namespace gsp {

class BaseGraph;
template <typename T>
class Signal;

// (node index, signal value or 0 when there is no signal, node name or "") -> tooltip text.
using TooltipStrategy = std::function<std::string(uint32_t node, double value, const std::string& name)>;

class GSP_API GraphPlot : public PlotHandle<GraphPlot> {
   public:
    explicit GraphPlot(const BaseGraph& graph);
    GraphPlot(const BaseGraph& graph, const Signal<double>& signal);

    // Signal values per node; size must equal the number of nodes (std::invalid_argument otherwise).
    GraphPlot& setSignal(const std::vector<double>& values);
    // Any Eigen vector or expression (e.g. the result of PageRank), one value per node.
    template <class Derived>
    GraphPlot& setSignal(const Eigen::DenseBase<Derived>& values) {
        const Eigen::VectorXd v = values.template cast<double>();
        return setSignal(std::vector<double>(v.data(), v.data() + v.size()));
    }
    GraphPlot& clearSignal();
    GraphPlot& setSignalStyle(SignalStyle style);
    GraphPlot& setStemDirection(double x, double y, double z);  // default: normal of the graph plane, else +z
    GraphPlot& setSignalScale(double scale);   // stem length: value * scale (default: longest = 1/4 of the graph)
    GraphPlot& setShowStems(bool on);          // signal stems and their values (default on)
    /// Colors of the signal and of the node color channel (a copy is kept).  Default: Coolwarm and Viridis.
    template <class C>
    GraphPlot& setColormap(const C& colormap) {
        static_assert(std::is_base_of_v<gsp::colormap::Colormap, C>, "setColormap: the argument must be a gsp::colormap::Colormap");
        return useColormap(std::make_shared<const C>(colormap));
    }
    GraphPlot& setColorRange(double low, double high);  // signal values at the ends of the colormap (default: -max, max)
    GraphPlot& setTooltip(TooltipStrategy f);  // empty function => default text

    // Data-driven looks (see Channel.h).  The values are read when the setter is called.
    GraphPlot& setNodeSize(const Channel& channel);   // radius 3 .. 12 px, ChannelScale::Sqrt
    // Node radius and edge width are chosen from the size of the graph. The scales multiply that choice (and any size
    // channel or edge widths); setNodeSize(px) gives every node exactly this radius and ignores the node scale.
    GraphPlot& setNodeSize(double px);
    GraphPlot& setNodeScale(double factor);
    // 0 (invisible) to 1 (solid). Without it nodes are solid, and see-through where a signal stem starts inside them.
    GraphPlot& setNodeOpacity(double opacity);
    GraphPlot& setEdgeScale(double factor);
    GraphPlot& setNodeColor(const Channel& channel);  // colormap (default viridis) and its colorbar, ChannelScale::Linear
    // width of an edge (source, target, weight), mapped linearly to [low, high] px
    GraphPlot& setEdgeWidth(const std::function<double(uint32_t, uint32_t, double)>& value, double low = 0.5, double high = 4.0);
    GraphPlot& setEdgeWidthByWeight(double low = 0.5, double high = 4.0);
    GraphPlot& setNodeLabels(const std::vector<std::string>& labels);  // drawn on the nodes, whatever their number

    size_t numNodes() const;
    size_t numEdges() const;  // after dropping self loops and duplicate undirected edges

   private:
    GraphPlot& useColormap(std::shared_ptr<const gsp::colormap::Colormap> colormap);
};

}  // namespace gsp

#endif  // LIBGSP_PLOTTING_GRAPHPLOT_H
