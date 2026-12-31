// Figures and graph plots for Python; `libgsp.plot` names them.
//     fig = plot.Figure("title")
//     gp = fig.subplot(0).set_view("webgl").graph(graph)
//     gp.set_node_size(spectral.pagerank(graph), range=(3, 14))
//     fig.save_html("graph.html")
// A channel (set_node_size, set_node_color) takes a list, a float64 buffer, a Signal or a function of the node.

#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "buffers.hpp"
#include "graph_kinds.hpp"
#include "libgsp/plotting/FigureManager.h"
#include "libgsp/plotting/Axis.h"
#include "libgsp/plotting/Figure.h"
#include "libgsp/plotting/GraphPlot.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace {

using Range = std::optional<std::pair<double, double>>;

// The page of a figure, self-contained, in a frame of its own so that its CSS and scripts stay out of the notebook.
std::string notebook_html(const gsp::Figure& figure) {
    gsp::RenderContext context;
    context.assetMode = gsp::AssetMode::Inline;
    context.navbar = false;  // a notebook cell has no room for the panel
    std::string page;
    for (const char c : figure.render(context)) {
        if (c == '&') page += "&amp;";
        else if (c == '"') page += "&quot;";
        else page += c;
    }
    // the figure title and margins, then one titled card per row; a smaller frame cuts the bottom off
    const auto height = 76 + 460 * figure.rows();
    return "<iframe style=\"width:100%;border:0;height:" + std::to_string(height) + "px\" srcdoc=\"" + page + "\"></iframe>";
}

gsp::Channel channel_of(const nb::object& values, const Range& range, const std::optional<std::string>& scale) {
    auto make = [&]() -> gsp::Channel {
        gsp::Signal<double>* signal = nullptr;
        if (nb::try_cast(values, signal, /*convert=*/false) && signal) return gsp::Channel(*signal);
        if (PyCallable_Check(values.ptr())) {
            return gsp::Channel([values](std::uint32_t i) { return nb::cast<double>(values(i)); });
        }
        if (gsp_py::is_seq(values)) return gsp::Channel(gsp_py::vector_of_list<double>(values));
        gsp_py::vec_view<double> view;
        if (nb::try_cast(values, view, /*convert=*/false)) return gsp::Channel(gsp_py::vector_of<double>(view));
        throw nb::type_error("values is a list, a float64 buffer, a Signal or a function of the node");
    };
    gsp::Channel channel = make();
    if (range) channel.range(range->first, range->second);
    if (scale) {
        if (*scale == "linear") channel.scale(gsp::ChannelScale::Linear);
        else if (*scale == "sqrt") channel.scale(gsp::ChannelScale::Sqrt);
        else if (*scale == "log") channel.scale(gsp::ChannelScale::Log);
        else throw std::invalid_argument("unknown scale \"" + *scale + "\": use linear, sqrt or log");
    }
    return channel;
}

}  // namespace

namespace {

template <class C>
nb::class_<C, gsp::colormap::Colormap> bind_colormap(nb::module_& m, const char* name) {
    return nb::class_<C, gsp::colormap::Colormap>(m, name)
        .def("set_reversed", &C::setReversed, "on"_a, nb::rv_policy::reference)
        .def("set_levels", &C::setLevels, "levels"_a, nb::rv_policy::reference);
}

// GraphPlot keeps a copy of the concrete class, so find which one this is.
template <class... Maps>
gsp::GraphPlot& set_colormap(gsp::GraphPlot& plot, const nb::object& given) {
    // accept the class (colormap.Jet) as well as an instance (colormap.Jet())
    const nb::object map = PyType_Check(given.ptr()) ? nb::object(given()) : given;
    const bool found = ((nb::isinstance<Maps>(map) && (plot.setColormap(nb::cast<const Maps&>(map)), true)) || ...);
    if (!found) throw nb::type_error("colormap is one of libgsp.plot.colormap, e.g. colormap.Jet()");
    return plot;
}

}  // namespace

static gsp::Theme theme_of(const std::string& name) {
    for (gsp::Theme t : {gsp::Theme::Auto, gsp::Theme::Light, gsp::Theme::Dark})
        if (name == gsp::toString(t)) return t;
    throw std::invalid_argument("theme must be 'auto', 'light' or 'dark', not '" + name + "'");
}

void bind_plots(nb::module_& m) {
    using gsp::GraphPlot;
    nb::class_<gsp::Plot>(m, "Plot")
        .def("set_label", &gsp::Plot::setLabel, "label"_a, nb::rv_policy::reference)
        .def("label", &gsp::Plot::label);
    nb::class_<gsp::LinePlot, gsp::Plot>(m, "LinePlot");
    nb::class_<gsp::ScatterPlot, gsp::Plot>(m, "ScatterPlot");
    nb::class_<gsp::StemPlot, gsp::Plot>(m, "StemPlot");

    namespace cm = gsp::colormap;
    auto maps = m.def_submodule("colormap", "Colormaps for GraphPlot.set_colormap");
    nb::class_<cm::Colormap>(maps, "Colormap").def_prop_ro("levels", &cm::Colormap::levels);
    bind_colormap<cm::Coolwarm>(maps, "Coolwarm").def(nb::init<>());
    bind_colormap<cm::Viridis>(maps, "Viridis").def(nb::init<>());
    bind_colormap<cm::Jet>(maps, "Jet").def(nb::init<>());
    bind_colormap<cm::Hot>(maps, "Hot").def(nb::init<>());
    bind_colormap<cm::Gray>(maps, "Gray").def(nb::init<>());
    bind_colormap<cm::Cool>(maps, "Cool").def(nb::init<>());
    bind_colormap<cm::Custom>(maps, "Custom").def("__init__", [](cm::Custom* self, const std::vector<std::array<int, 3>>& rgb) {
        std::vector<gsp::Color> stops;
        for (const auto& c : rgb) {
            for (const int v : c)
                if (v < 0 || v > 255) throw std::invalid_argument("Custom colormap: components are 0..255.");
            stops.emplace_back(static_cast<uint8_t>(c[0]), static_cast<uint8_t>(c[1]), static_cast<uint8_t>(c[2]));
        }
        new (self) cm::Custom(std::move(stops));
    }, "colors"_a);

    nb::enum_<gsp::SignalStyle>(m, "SignalStyle")
        .value("AUTO", gsp::SignalStyle::Auto)
        .value("COLOR", gsp::SignalStyle::Color)
        .value("STEM", gsp::SignalStyle::Stem)
        .value("BOTH", gsp::SignalStyle::Both)
        .value("NONE", gsp::SignalStyle::None);

    nb::class_<GraphPlot, gsp::Plot>(m, "GraphPlot")
        .def("set_signal_style", &GraphPlot::setSignalStyle, "style"_a, nb::rv_policy::reference)
        .def("set_colormap", [](GraphPlot& p, const nb::object& map) -> GraphPlot& {
            return set_colormap<cm::Coolwarm, cm::Viridis, cm::Jet, cm::Hot, cm::Gray, cm::Cool, cm::Custom>(p, map);
        }, "colormap"_a, nb::rv_policy::reference)
        .def("set_color_range", &GraphPlot::setColorRange, "low"_a, "high"_a, nb::rv_policy::reference)
        .def("set_node_size", [](GraphPlot& p, int px) -> GraphPlot& { return p.setNodeSize(static_cast<double>(px)); }, "px"_a,
             nb::rv_policy::reference)
        .def("set_node_size", [](GraphPlot& p, double px) -> GraphPlot& { return p.setNodeSize(px); }, "px"_a,
             nb::rv_policy::reference)
        .def("set_signal", [](GraphPlot& p, const nb::object& v) -> GraphPlot& {
            const gsp::Channel channel = channel_of(v, std::nullopt, std::nullopt);
            return p.setSignal(channel.values(p.numNodes()));
        }, "values"_a, nb::rv_policy::reference)
        .def("set_node_opacity", &GraphPlot::setNodeOpacity, "opacity"_a, nb::rv_policy::reference)
        .def("set_node_scale", &GraphPlot::setNodeScale, "factor"_a, nb::rv_policy::reference)
        .def("set_edge_scale", &GraphPlot::setEdgeScale, "factor"_a, nb::rv_policy::reference)
        .def("set_node_size", [](GraphPlot& p, nb::object v, Range range, std::optional<std::string> scale) -> GraphPlot& {
            return p.setNodeSize(channel_of(v, range, scale));
        }, "values"_a, "range"_a = nb::none(), "scale"_a = nb::none(), nb::rv_policy::reference)
        .def("set_node_color", [](GraphPlot& p, nb::object v, std::optional<std::string> scale) -> GraphPlot& {
            return p.setNodeColor(channel_of(v, std::nullopt, scale));
        }, "values"_a, "scale"_a = nb::none(), nb::rv_policy::reference)
        .def("set_edge_width", [](GraphPlot& p, nb::callable fn, double low, double high) -> GraphPlot& {
            return p.setEdgeWidth([fn](uint32_t u, uint32_t v, double w) { return nb::cast<double>(fn(u, v, w)); }, low, high);
        }, "value"_a, "low"_a = 0.5, "high"_a = 4.0, nb::rv_policy::reference)
        .def("set_edge_width_by_weight", &GraphPlot::setEdgeWidthByWeight, "low"_a = 0.5, "high"_a = 4.0, nb::rv_policy::reference)
        .def("set_node_labels", &GraphPlot::setNodeLabels, "labels"_a, nb::rv_policy::reference);

    using Values = std::vector<double>;
    nb::class_<gsp::Axis>(m, "Axis")
        .def("set_view", [](gsp::Axis& a, const std::string& view) -> gsp::Axis& {
            a.setView(view);
            return a;
        }, "view"_a, nb::rv_policy::reference)
        .def("set_theme", [](gsp::Axis& a, const std::string& theme) -> gsp::Axis& { return a.setTheme(theme_of(theme)); },
             "theme"_a, nb::rv_policy::reference, "'auto' (the figure's), 'light' or 'dark'.")
        .def("set_camera", &gsp::Axis::setCamera, "azimuth"_a, "elevation"_a, nb::rv_policy::reference)
        .def("set_zoom", &gsp::Axis::setZoom, "factor"_a, nb::rv_policy::reference)
        .def("save_svg", &gsp::Axis::saveSvg, "path"_a)
        .def("line", [](gsp::Axis& a, Values x, Values y, Values z) {
            return a.line(std::move(x), std::move(y), std::move(z));
        }, "x"_a, "y"_a, "z"_a = Values{})
        .def("scatter", [](gsp::Axis& a, Values x, Values y, Values z) {
            return a.scatter(std::move(x), std::move(y), std::move(z));
        }, "x"_a, "y"_a, "z"_a = Values{})
        .def("stem", [](gsp::Axis& a, Values x, Values y, Values z) {
            return a.stem(std::move(x), std::move(y), std::move(z));
        }, "x"_a, "y"_a, "z"_a = Values{})
        .def("graph", [](gsp::Axis& a, const gsp::BaseGraph& g, const nb::object& signal) {
            if (signal.is_none()) return a.graph(g);
            if (nb::isinstance<gsp::Signal<double>>(signal)) return a.graph(g, nb::cast<const gsp::Signal<double>&>(signal));
            if (nb::isinstance<gsp::Signal<float>>(signal))
                return a.graph(g, nb::cast<const gsp::Signal<float>&>(signal).astype<double>());
            throw nb::type_error("signal is a SignalFloat or a SignalDouble");
        }, "graph"_a, "signal"_a = nb::none())  // any kind of graph
        .def("set_title", &gsp::Axis::setTitle, "title"_a, nb::rv_policy::reference)
        .def("set_x_label", &gsp::Axis::setXLabel, "label"_a, nb::rv_policy::reference)
        .def("set_y_label", &gsp::Axis::setYLabel, "label"_a, nb::rv_policy::reference)
        .def("set_z_label", &gsp::Axis::setZLabel, "label"_a, nb::rv_policy::reference)
        .def("clear", &gsp::Axis::clear, nb::rv_policy::reference);

    nb::class_<gsp::Figure>(m, "Figure")
        .def(nb::init<const std::string&>(), "title"_a = "")
        .def("subplot", [](gsp::Figure& f, std::uint32_t i) -> gsp::Axis& { return f.subplot(i); }, "index"_a = 0,
             nb::rv_policy::reference_internal)
        .def("subplot", [](gsp::Figure& f, std::uint32_t r, std::uint32_t c) -> gsp::Axis& { return f.subplot(r, c); },
             "row"_a, "col"_a, nb::rv_policy::reference_internal)
        .def("set_title", &gsp::Figure::setTitle, "title"_a, nb::rv_policy::reference)
        .def("set_theme", [](gsp::Figure& f, const std::string& theme) -> gsp::Figure& { return f.setTheme(theme_of(theme)); },
             "theme"_a, nb::rv_policy::reference, "'auto' (the browser's), 'light' or 'dark'.")
        .def("set_navbar", &gsp::Figure::setNavbar, "enabled"_a = true, "menu"_a = true, nb::rv_policy::reference)
        .def("set_subplot", &gsp::Figure::setSubplot, "rows"_a, "cols"_a, nb::rv_policy::reference)
        .def("_repr_html_", &notebook_html)
        .def("render", [](const gsp::Figure& f) { return f.render(); })
        .def("save_html", &gsp::Figure::saveHtml, "path"_a);

    nb::class_<gsp::FigureServer>(m, "FigureServer")
        .def_prop_ro("url", &gsp::FigureServer::url)
        .def("stop", &gsp::FigureServer::stop, nb::call_guard<nb::gil_scoped_release>())
        .def("wait", [](const gsp::FigureServer& server) {
            // in slices, so that Ctrl+C raises KeyboardInterrupt
            for (;;) {
                {
                    nb::gil_scoped_release release;
                    if (server.waitFor(std::chrono::milliseconds(100))) return;
                }
                if (PyErr_CheckSignals() != 0) throw nb::python_error();
            }
        }, "Block until stop() or Ctrl+C.")
        .def("__enter__", [](gsp::FigureServer& server) -> gsp::FigureServer& { return server; }, nb::rv_policy::reference)
        .def("__exit__", [](gsp::FigureServer& server, nb::args) { server.stop(); });

    // Named registry of figures, saved as an index page plus one page per figure. The C++ side owns the instances.
    nb::class_<gsp::FigureManager>(m, "FigureManager")
        .def_static("instance", [](const std::string& name) -> gsp::FigureManager& { return gsp::FigureManager::instance(name); },
                    "name"_a = "default", nb::rv_policy::reference)
        .def("figure", &gsp::FigureManager::figure, "title"_a = "")
        .def("add", &gsp::FigureManager::add, "figure"_a)
        .def("count", &gsp::FigureManager::count)
        .def("save", &gsp::FigureManager::save, "path"_a)
        .def("save_dir", &gsp::FigureManager::saveDir, "dir"_a)
        .def("set_view", [](gsp::FigureManager& m, const std::string& view) -> gsp::FigureManager& {
                 if (view != "grid" && view != "list") throw std::invalid_argument("view must be 'grid' or 'list', not '" + view + "'");
                 return m.setView(view == "list" ? gsp::IndexView::List : gsp::IndexView::Grid);
             }, "view"_a, nb::rv_policy::reference, "How the index page lists the figures: 'grid' or 'list'.");

    m.def("serve", [](const std::vector<gsp::Figure>& figures, int port, const std::string& host, bool block,
                   const std::string& theme, const std::string& view) -> nb::object {
        const gsp::Theme t = theme_of(theme);
        if (view != "grid" && view != "list") throw std::invalid_argument("view must be 'grid' or 'list', not '" + view + "'");
        const gsp::IndexView v = view == "list" ? gsp::IndexView::List : gsp::IndexView::Grid;
        if (block) {
            nb::gil_scoped_release release;
            gsp::serve(figures, port, host, t, v);
            return nb::none();
        }
        return nb::cast(new gsp::FigureServer(figures, port, host, t, v), nb::rv_policy::take_ownership);
    }, "figures"_a, "port"_a = 8080, "host"_a = "127.0.0.1", "block"_a = true, "theme"_a = "auto", "view"_a = "grid",
       "Serve the figures; open pages follow their changes. block=True waits for Ctrl+C, else a FigureServer is returned.");
}
