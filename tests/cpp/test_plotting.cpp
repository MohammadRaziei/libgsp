//
// Tests for the plotting core (libgsp::core): Plot / Axis / Figure / FigureManager,
// registries, render pipeline, SVG renderer, save() without a server.
//

#include "conftest.hpp"

#include <atomic>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <thread>

#include "libgsp/Graph.h"
#include "libgsp/GraphSvg.h"
#include "libgsp/Signal.h"
#include "libgsp/plotting/Axis.h"
#include "libgsp/plotting/Figure.h"
#include "libgsp/plotting/FigureManager.h"
#include "libgsp/plotting/GraphPlot.h"
#include "libgsp/plotting/Plot.h"
#include "libgsp/plotting/Registry.h"
#include "libgsp/plotting/Render.h"

namespace fs = std::filesystem;
using namespace gsp;

namespace {

size_t countOf(const std::string& hay, const std::string& needle) {
    size_t n = 0, pos = 0;
    while ((pos = hay.find(needle, pos)) != std::string::npos) { ++n; pos += needle.size(); }
    return n;
}

bool contains(const std::string& hay, const std::string& needle) { return hay.find(needle) != std::string::npos; }

bool anyWarningContains(const Fragment& f, const std::string& needle) {
    for (const auto& w : f.warnings) if (contains(w, needle)) return true;
    return false;
}

// Renderer that records the model it was given and can emit assets.
class CaptureRenderer : public AxisRenderer {
public:
    mutable AxisModel last;
    mutable int calls = 0;
    std::set<PrimitiveKind> kinds{PrimitiveKind::Point, PrimitiveKind::Segment, PrimitiveKind::Stem, PrimitiveKind::Text};
    std::string asset_key;
    bool do_throw = false;

    Fragment render(const AxisModel& m, const RenderContext&) const override {
        ++calls;
        last = m;
        if (do_throw) throw std::runtime_error("boom");
        Fragment f;
        f.html = "<div class=\"capture\"></div>";
        if (!asset_key.empty()) {
            Asset a;
            a.key = asset_key;
            a.url = "/assets/" + asset_key + ".js";
            f.assets.push_back(a);
        }
        return f;
    }
    RendererCaps caps() const override {
        RendererCaps c;
        c.primitives = kinds;
        return c;
    }
};

std::shared_ptr<CaptureRenderer> registerView(const std::string& key) {
    auto r = std::make_shared<CaptureRenderer>();
    ViewRegistry::global().add(key, r);
    return r;
}

fs::path tempDir(const std::string& name) {
    fs::path p = fs::temp_directory_path() / ("libgsp_test_" + name);
    fs::remove_all(p);
    fs::create_directories(p);
    return p;
}

std::string slurp(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

}  // namespace

// ---------------------------------------------------------------------------
// Bounds / ticks / limits
// ---------------------------------------------------------------------------
UTEST(PlotBounds, IgnoresNonFiniteAndTracksZ) {
    Bounds b;
    EXPECT_TRUE(b.empty());
    b.extend(1, 2);
    b.extend(std::nan(""), 5);
    b.extend(3, std::numeric_limits<double>::infinity());
    EXPECT_EQ(b.xmin, 1);  EXPECT_EQ(b.xmax, 1);
    EXPECT_EQ(b.ymin, 2);  EXPECT_EQ(b.ymax, 2);
    EXPECT_FALSE(b.is3D());
    b.extend(0, 0, 2);     // z range {0, 2}: 3D, and 0 is inside the range
    EXPECT_TRUE(b.is3D());
    EXPECT_EQ(b.zmin, 0);  EXPECT_EQ(b.zmax, 2);
}

UTEST(AxisSpecTest, TicksAndLimits) {
    const auto t = niceTicks(0, 10);
    ASSERT_GE(t.size(), 4u);
    EXPECT_EQ(t.front(), 0.0);
    EXPECT_EQ(t.back(), 10.0);
    EXPECT_TRUE(niceTicks(1, 1).empty());
    EXPECT_TRUE(niceTicks(0, std::nan("")).empty());

    const auto lt = logTicks(1, 1000);
    EXPECT_EQ(lt, (std::vector<double>{1, 10, 100, 1000}));

    AxisSpec spec;
    Bounds b;
    b.extend(0, 0);
    b.extend(10, 5);
    auto lim = spec.resolveLimits(b);
    EXPECT_LT(lim.x.lo, 0);       // padded
    EXPECT_GT(lim.x.hi, 10);

    spec.x.min = 0; spec.x.max = 10;   // fixed: no padding
    lim = spec.resolveLimits(b);
    EXPECT_EQ(lim.x.lo, 0);
    EXPECT_EQ(lim.x.hi, 10);

    Bounds one;                         // single point: never an empty range
    one.extend(3, 3);
    lim = AxisSpec{}.resolveLimits(one);
    EXPECT_LT(lim.x.lo, lim.x.hi);

    lim = AxisSpec{}.resolveLimits(Bounds{});  // no data at all
    EXPECT_LT(lim.x.lo, lim.x.hi);
    EXPECT_TRUE(std::isfinite(lim.y.lo) && std::isfinite(lim.y.hi));

    AxisSpec lg;
    lg.y.scale = Scale::Log;
    Bounds neg;
    neg.extend(0, -5);                  // log axis with non-positive data must not produce NaN
    neg.extend(1, 0);
    lim = lg.resolveLimits(neg);
    EXPECT_GT(lim.y.lo, 0);
    EXPECT_LT(lim.y.lo, lim.y.hi);
}

// ---------------------------------------------------------------------------
// Plots
// ---------------------------------------------------------------------------
UTEST(PlotTest, BoundsCachedAndVersioned) {
    ScatterPlot p({1, 2, 3}, {4, 5, 6});
    const uint64_t v0 = p.version();
    const auto b = p.bounds();
    EXPECT_EQ(b.xmax, 3);
    EXPECT_EQ(p.primitives().get(), p.primitives().get());  // same cached vector
    p.setData({10}, {20});
    EXPECT_GT(p.version(), v0);
    EXPECT_EQ(p.bounds().xmax, 10);
    EXPECT_EXCEPTION(p.setData({1, 2}, {1}), std::invalid_argument);
}

UTEST(PlotTest, LineGapAndScatterSkipNonFinite) {
    const double nan = std::nan("");
    LinePlot line({0, 1, 2, 3}, {0, 1, nan, 3});
    EXPECT_EQ(line.primitives()->size(), 1u);  // only 0-1 survives; 1-2 and 2-3 touch the NaN
    ScatterPlot sc({0, 1, nan}, {0, nan, 2});
    EXPECT_EQ(sc.primitives()->size(), 1u);
}

UTEST(PlotTest, StemIs3DWhenZGiven) {
    StemPlot s2({1, 2}, {3, 4});
    EXPECT_FALSE(s2.bounds().is3D());
    StemPlot s3({1, 2}, {3, 4}, {5, 6});
    EXPECT_TRUE(s3.bounds().is3D());
}

UTEST(PlotTest, SettersAreThreadSafeWithRenders) {
    ScatterPlot p({0}, {0});
    std::atomic<bool> stop{false};
    std::thread writer([&] {
        for (int i = 0; i < 300; ++i) p.setData({double(i)}, {double(i)});
        stop = true;
    });
    std::thread reader([&] {
        while (!stop) {
            const auto b = p.bounds();
            const auto prims = p.primitives();
            ASSERT_EQ(prims->size(), 1u);
            ASSERT_EQ(b.xmin, b.xmax);
        }
    });
    writer.join();
    reader.join();
}

// ---------------------------------------------------------------------------
// Axis
// ---------------------------------------------------------------------------
UTEST(AxisTest, HoldOnUnionsBoundsOfAllLayers) {
    auto cap = registerView("test_capture");
    Axis ax;
    ax.setView("test_capture");
    ax.scatter({0, 1}, {0, 1});
    ax.scatter({10, 20}, {-5, 50});
    EXPECT_EQ(ax.plotCount(), 2u);
    ax.render(RenderContext{});
    ASSERT_EQ(cap->last.layers.size(), 2u);
    EXPECT_EQ(cap->last.bounds.xmin, 0);
    EXPECT_EQ(cap->last.bounds.xmax, 20);
    EXPECT_EQ(cap->last.bounds.ymin, -5);
    EXPECT_EQ(cap->last.bounds.ymax, 50);
}

UTEST(AxisTest, HoldOffReplacesAndClearEmpties) {
    Axis ax;
    ax.scatter({0}, {0});
    ax.hold(false);
    ax.scatter({1}, {1});
    ax.scatter({2}, {2});
    EXPECT_EQ(ax.plotCount(), 1u);
    ax.hold(true);
    ax.scatter({3}, {3});
    EXPECT_EQ(ax.plotCount(), 2u);
    ax.clear();
    EXPECT_EQ(ax.plotCount(), 0u);
    EXPECT_EXCEPTION(ax.plot("nope"), std::invalid_argument);
}

UTEST(AxisTest, VersionNeverDecreasesAndTracksPlots) {
    Axis ax;
    uint64_t v = ax.version();
    auto step = [&](const char* what) {
        const uint64_t nv = ax.version();
        EXPECT_GT_MSG(nv, v, message(what).c_str());
        v = nv;
    };
    ScatterPlot p = ax.scatter({0}, {0});
                    step("plot");
    p.setData({1}, {1});        step("plot data");
    ax.setXLabel("x");          step("spec");
    ax.hold(false);
    ax.scatter({5}, {5}); step("replace plot");   // removing p must not lower the version
    ax.clear();                 step("clear");
    ax.invalidate();            step("invalidate");
}

UTEST(AxisTest, ToolbarAndLegendDefaultsAndSetters) {
    Axis ax;
    EXPECT_FALSE(ax.spec().toolbar.has_value());
    EXPECT_TRUE(ax.spec().legend);
    EXPECT_EQ(ax.spec().legendPosition, LegendPosition::Auto);

    uint64_t v = ax.version();
    ax.setToolbar(false);
    EXPECT_GT(ax.version(), v);
    v = ax.version();
    ax.setLegend(false);
    EXPECT_GT(ax.version(), v);
    v = ax.version();
    ax.setLegendPosition(LegendPosition::BottomLeft);
    EXPECT_GT(ax.version(), v);

    ASSERT_TRUE(ax.spec().toolbar.has_value());
    EXPECT_FALSE(*ax.spec().toolbar);
    EXPECT_FALSE(ax.spec().legend);
    EXPECT_EQ(ax.spec().legendPosition, LegendPosition::BottomLeft);
}

UTEST(AxisTest, ToolbarAndLegendReachTheSceneViewer) {
    Axis ax;
    ax.setView("webgl").setToolbar(false).setLegend(false).setLegendPosition(LegendPosition::TopLeft);
    ax.scatter({0, 1}, {0, 1});
    const std::string html = ax.render(RenderContext{}).html;
    EXPECT_NE(html.find("\"ui\":{\"toolbar\":\"off\",\"legend\":false,\"legendPos\":\"top-left\",\"entries\":"), std::string::npos);
}

UTEST(AxisTest, RenderCacheFollowsChanges) {
    Axis ax;
    ScatterPlot p = ax.scatter({0, 1}, {0, 1});
    const std::string a = ax.render(RenderContext{}).html;
    EXPECT_EQ(a, ax.render(RenderContext{}).html);
    p.setData({0, 1, 2}, {0, 1, 2});
    const std::string b = ax.render(RenderContext{}).html;
    EXPECT_NE(a, b);
    EXPECT_EQ(countOf(b, "<circle"), 3u);
    ax.setTitle("Hello");
    EXPECT_TRUE(contains(ax.render(RenderContext{}).html, "Hello"));
}

UTEST(AxisTest, SizeAndTitleReachTheHtml) {
    Axis ax("50%", "300px");
    ax.setTitle("T");
    const std::string html = ax.render(RenderContext{}).html;
    EXPECT_TRUE(contains(html, "width:50%"));
    EXPECT_TRUE(contains(html, "height:300px"));
    EXPECT_TRUE(contains(html, "T"));
    EXPECT_FALSE(contains(html, "<svg"));  // no plots: no empty frame
}

UTEST(AxisTest, RawHtmlPlotShowsInEveryView) {
    Axis ax;
    ax.add<RawHtmlPlot>("<p id=\"raw\">hi</p>");
    EXPECT_TRUE(contains(ax.render(RenderContext{}).html, "<p id=\"raw\">hi</p>"));
    registerView("test_other");
    ax.setView("test_other");
    EXPECT_TRUE(contains(ax.render(RenderContext{}).html, "<p id=\"raw\">hi</p>"));
}

UTEST(AxisTest, AnUnknownViewThrows) {
    Axis ax;
    EXPECT_EXCEPTION(ax.setView("does_not_exist"), std::invalid_argument);
    EXPECT_EXCEPTION(ax.setView(""), std::invalid_argument);
}

UTEST(AxisTest, UnsupportedPrimitivesAreSkippedNotFatal) {
    auto cap = registerView("test_nostem");
    cap->kinds = {PrimitiveKind::Point};   // cannot draw Stem
    Axis ax;
    ax.setView("test_nostem");
    ax.add<StemPlot>(std::vector<double>{1, 2}, std::vector<double>{3, 4});  // Stem + Point per sample
    Fragment f;
    f = ax.render(RenderContext{});
    EXPECT_TRUE(anyWarningContains(f, "Stem"));
    ASSERT_EQ(cap->last.layers.size(), 1u);
    EXPECT_EQ(cap->last.layers[0].prims->size(), 2u);  // only the two Points reached the renderer
    EXPECT_EQ(cap->last.bounds.ymin, 3);               // bounds follow what is drawn
    EXPECT_EQ(cap->last.bounds.ymax, 4);
}

UTEST(AxisTest, CustomPrimitiveNeedsDeclaredKind) {
    auto cap = registerView("test_custom");
    cap->kinds = {PrimitiveKind::Custom};
    Axis ax;
    ax.setView("test_custom");
    ax.add<PrimitivePlot>(std::vector<Primitive>{prim::Custom{"mine", "{}", 1, 2, 0}, prim::Custom{"other", "{}", 3, 4, 0}});
    Fragment f = ax.render(RenderContext{});   // caps list no custom kinds: both skipped
    EXPECT_EQ(cap->last.layers[0].prims->size(), 0u);
    EXPECT_TRUE(anyWarningContains(f, "Custom"));
}

UTEST(AxisTest, RendererExceptionBecomesWarning) {
    auto cap = registerView("test_throw");
    cap->do_throw = true;
    Axis ax;
    ax.setView("test_throw");
    ax.scatter({0}, {0});
    Fragment f;
    f = ax.render(RenderContext{});
    EXPECT_TRUE(anyWarningContains(f, "boom"));
}

UTEST(AxisTest, EventsReachCallbacksOutsideTheLock) {
    Axis ax;
    int seen = 0;
    std::string payload;
    ax.on("drag", [&](const Event& e) {
        ++seen;
        payload = e.json;
        ax.invalidate();      // re-entering the axis from a callback must not deadlock
    });
    const uint64_t v = ax.version();
    ax.emit({"drag", "{\"i\":3}"});
    ax.emit({"other", "{}"});
    EXPECT_EQ(seen, 1);
    EXPECT_EQ(payload, "{\"i\":3}");
    EXPECT_GT(ax.version(), v);
}

UTEST(AxisTest, IframeIsolationMovesContentIntoSrcdoc) {
    Axis ax;
    ax.setIsolation(Isolation::Iframe);
    ax.scatter({0, 1}, {0, 1});
    const Fragment f = ax.render(RenderContext{});
    EXPECT_TRUE(contains(f.html, "<iframe"));
    EXPECT_TRUE(contains(f.html, "srcdoc="));
    EXPECT_FALSE(contains(f.html, "<svg"));        // escaped inside srcdoc
    EXPECT_TRUE(contains(f.html, "&lt;svg"));
}

// ---------------------------------------------------------------------------
// SVG renderer
// ---------------------------------------------------------------------------
UTEST(Svg2D, ScopedThemeAndEscaping) {
    Axis ax;
    ax.setTitle("<script>alert(1)</script>");
    ax.setXLabel("a & b");
    ax.setTheme(Theme::Dark);
    ax.scatter({0, 1}, {0, 1});
    const std::string html = ax.render(RenderContext{}).html;
    EXPECT_FALSE(contains(html, "<script>alert"));
    EXPECT_TRUE(contains(html, "&lt;script&gt;"));
    EXPECT_TRUE(contains(html, "a &amp; b"));
    EXPECT_TRUE(contains(html, "data-theme=\"dark\""));
    EXPECT_TRUE(contains(html, "--gsp-bg"));
    EXPECT_FALSE(contains(html, "nan"));
    EXPECT_FALSE(contains(html, "inf"));
}

UTEST(Svg2D, TwoAxesDoNotShareIdsOrCss) {
    Axis a, b;
    a.scatter({0}, {0});
    b.scatter({0}, {0});
    RenderContext c1, c2;
    c1.axis_id = "f1a0";
    c2.axis_id = "f1a1";
    const std::string h1 = a.render(c1).html, h2 = b.render(c2).html;
    EXPECT_TRUE(contains(h1, "gsp-ax-f1a0"));
    EXPECT_FALSE(contains(h1, "gsp-ax-f1a1"));
    EXPECT_TRUE(contains(h2, "f1a1-clip"));
    EXPECT_FALSE(contains(h2, "f1a0-clip"));
}

UTEST(Svg2D, LinePlotWithNaNProducesNoNaNText) {
    Axis ax;
    ax.add<LinePlot>(std::vector<double>{0, 1, 2}, std::vector<double>{0, std::nan(""), 2});
    const std::string html = ax.render(RenderContext{}).html;
    EXPECT_FALSE(contains(html, "nan"));
    EXPECT_EQ(countOf(html, "class=\"gsp-seg\""), 0u);  // both segments touch the NaN
}

UTEST(Svg2D, SegmentsShareOnePathPerStyle) {
    std::vector<double> x, y;
    for (int i = 0; i < 100; ++i) { x.push_back(i); y.push_back(i % 7); }
    Axis ax;
    ax.line(x, y);
    EXPECT_EQ(countOf(ax.render(RenderContext{}).html, "class=\"gsp-seg\""), 1u);
}

UTEST(Svg2D, LogScaleDropsNonPositiveSamplesWithoutNaN) {
    Axis ax;
    AxisSpec s;
    s.y.scale = Scale::Log;
    ax.setSpec(s);
    ax.scatter({0, 1, 2}, {-1, 10, 1000});
    const std::string html = ax.render(RenderContext{}).html;
    EXPECT_EQ(countOf(html, "<circle"), 2u);
    EXPECT_FALSE(contains(html, "nan"));
}

UTEST(Svg2D, SaveSvgIsStandalone) {
    const auto dir = tempDir("svg");
    Axis ax;
    ax.setTitle("t");
    ax.scatter({0, 1}, {0, 1});
    ax.saveSvg((dir / "a.svg").string());
    const std::string svg = slurp(dir / "a.svg");
    EXPECT_EQ(svg.rfind("<?xml", 0), 0u);
    EXPECT_TRUE(contains(svg, "xmlns=\"http://www.w3.org/2000/svg\""));
    EXPECT_TRUE(contains(svg, "</svg>"));
    EXPECT_EXCEPTION(ax.saveSvg((dir / "no" / "such" / "dir.svg").string()), std::runtime_error);
}

// ---------------------------------------------------------------------------
// Registries
// ---------------------------------------------------------------------------
UTEST(Registries, BuiltinsUseTheSameApi) {
    EXPECT_TRUE(ViewRegistry::global().has("svg"));
    for (const char* n : {"scatter", "line", "stem", "raw_html"}) EXPECT_TRUE_MSG(PlotRegistry::global().has(n), message(n).c_str());
}

UTEST(Registries, PlotFactoryFromConfig) {
    auto p = PlotRegistry::global().create("scatter", {{"x", "1, 2,3"}, {"y", "4,5,6"}, {"label", "L"}});
    EXPECT_EQ(p.label(), "L");
    EXPECT_EQ(p.primitives()->size(), 3u);
    EXPECT_EXCEPTION(PlotRegistry::global().create("nope"), std::invalid_argument);
    EXPECT_EXCEPTION(PlotRegistry::global().create("line", {{"x", "1,a"}, {"y", "1,2"}}), std::invalid_argument);
    EXPECT_EXCEPTION(PlotRegistry::global().create("line", {{"x", "1,2"}, {"y", "1"}}), std::invalid_argument);

    PlotRegistry::global().add("test_user_plot", [](const PlotRegistry::Config&) { return RawHtmlPlot("<i>u</i>"); });
    EXPECT_EQ(PlotRegistry::global().create("test_user_plot").renderFor("svg", {})->html, "<i>u</i>");
}

UTEST(Registries, AssetRegistry) {
    AssetRegistry r;
    EXPECT_FALSE(r.has("k"));
    r.add("k", "console.log(1)", "text/javascript");
    ASSERT_TRUE(r.get("k").has_value());
    EXPECT_EQ(*r.get("k")->data, "console.log(1)");
    EXPECT_EXCEPTION(r.add("", "x", "t"), std::invalid_argument);
}

// ---------------------------------------------------------------------------
// Pipeline
// ---------------------------------------------------------------------------
UTEST(Pipeline, OnionOrder) {
    RenderPipeline p;
    std::vector<std::string> log;
    p.use([&](Fragment f, const RenderContext& c, const RenderNext& next) {
        log.push_back("A>");
        Fragment r = next(std::move(f), c);
        log.push_back("<A");
        r.html += "A";
        return r;
    });
    p.use([&](Fragment f, const RenderContext& c, const RenderNext& next) {
        log.push_back("B>");
        Fragment r = next(std::move(f), c);
        log.push_back("<B");
        r.html += "B";
        return r;
    });
    Fragment in;
    in.html = "x";
    const Fragment out = p.run(in, RenderContext{});
    EXPECT_EQ(log, (std::vector<std::string>{"A>", "B>", "<B", "<A"}));
    EXPECT_EQ(out.html, "xBA");
    EXPECT_EQ(p.size(), 2u);
}

UTEST(Pipeline, MiddlewareCanShortCircuit) {
    RenderPipeline p;
    p.use([](Fragment f, const RenderContext&, const RenderNext&) { f.html = "stopped"; return f; });
    p.use([](Fragment, const RenderContext&, const RenderNext&) -> Fragment { throw std::logic_error("must not run"); });
    EXPECT_EQ(p.run(Fragment{}, RenderContext{}).html, "stopped");
}

// ---------------------------------------------------------------------------
// Figure
// ---------------------------------------------------------------------------
UTEST(FigureTest, AssetsAreEmittedOnceByKey) {
    auto cap = registerView("test_assets");
    cap->asset_key = "three";
    Figure fig("F");
    fig.setSubplot(1, 3);
    for (uint32_t i = 0; i < 3; ++i) {
        fig.subplot(i).setView("test_assets");
        fig.subplot(i).scatter({0}, {0});
    }
    const std::string html = fig.render();
    EXPECT_EQ(countOf(html, "src=\"/assets/three.js\""), 1u);
    EXPECT_EQ(countOf(html, "class=\"capture\""), 3u);
}

UTEST(FigureTest, InlineModeEmbedsRegistryDataAndFallsBackForGzip) {
    auto cap = registerView("test_inline");
    cap->asset_key = "lib";
    AssetRegistry reg;
    reg.add("lib", "window.libLoaded=1;</script><b>", "text/javascript");
    Figure fig;
    fig.subplot(0).setView("test_inline");
    fig.subplot(0).scatter({0}, {0});

    RenderContext ctx;
    ctx.assetMode = AssetMode::Inline;
    ctx.assets = &reg;
    std::string html = fig.render(ctx);
    EXPECT_TRUE(contains(html, "window.libLoaded=1;"));
    EXPECT_FALSE(contains(html, "src=\"/assets/lib.js\""));
    EXPECT_FALSE(contains(html, "</script><b>"));  // cannot terminate the script early

    AssetRegistry gz;
    gz.add("lib", "\x1f\x8b", "text/javascript", /*is_gzip=*/true);
    ctx.assets = &gz;
    html = fig.render(ctx);
    EXPECT_TRUE(contains(html, "src=\"/assets/lib.js\""));  // gzip bytes cannot be inlined as text
}

UTEST(FigureTest, MergedCellsGetGridSpan) {
    Figure fig;
    fig.setSubplot(2, 2);
    fig.subplot({0, 1}).scatter({0}, {0});
    EXPECT_EQ(fig.numSubplots(), 3u);
    const std::string html = fig.render();
    EXPECT_EQ(countOf(html, "<div class=\"axis\""), 3u);
    EXPECT_TRUE(contains(html, "grid-row:1 / span 1;grid-column:1 / span 2"));
    EXPECT_EXCEPTION(fig.subplot({0, 3}), std::invalid_argument);   // not a rectangle
    EXPECT_EXCEPTION(fig.subplot({9}), std::out_of_range);
    EXPECT_EXCEPTION(fig.subplot(std::set<uint32_t>{}), std::invalid_argument);
}

UTEST(FigureTest, RenderSeesLaterChangesToAxes) {
    Figure fig("T");
    const std::string before = fig.render();
    fig.subplot(0).setTitle("added later");
    EXPECT_NE(fig.render(), before);   // no figure-level cache that could go stale
    EXPECT_TRUE(contains(fig.render(), "added later"));
}

UTEST(FigureTest, TitleIsEscaped) {
    Figure fig("<b>x</b>");
    const std::string html = fig.render();
    EXPECT_TRUE(contains(html, "&lt;b&gt;x&lt;/b&gt;"));
}

UTEST(FigureTest, AxisTitleAppearsOnce) {
    Figure fig;
    fig.subplot(0).setTitle("UniqueAxisTitle");
    EXPECT_EQ(countOf(fig.render(), "UniqueAxisTitle"), 1u);
}

UTEST(FigureTest, PipelineAppliesToEveryAxisFragment) {
    Figure fig;
    fig.setSubplot(1, 2);
    RenderPipeline p;
    p.use([](Fragment f, const RenderContext& c, const RenderNext& next) {
        f = next(std::move(f), c);
        f.html += "<!--wm:" + c.axis_id + "-->";
        return f;
    });
    RenderContext ctx;
    ctx.pipeline = &p;
    const std::string html = fig.render(ctx);
    EXPECT_EQ(countOf(html, "<!--wm:"), 2u);
    EXPECT_NE(html.find("a0-->"), std::string::npos);
    EXPECT_NE(html.find("a1-->"), std::string::npos);
}

// ---------------------------------------------------------------------------
// FigureManager
// ---------------------------------------------------------------------------
UTEST(FigureManagerTest, ManagerSharesTheFigureItCreates) {
    auto& mgr = FigureManager::instance("test_share");
    auto fig = mgr.figure("first");
    fig.setTitle("renamed");
    fig.subplot(0).setTitle("axis");
    EXPECT_EQ(mgr.count(), 1u);
    EXPECT_EQ(mgr.get(0).title(), "renamed");
    EXPECT_EQ(mgr.get(0).uid(), fig.uid());
    EXPECT_EXCEPTION(mgr.get(5), std::out_of_range);
}

UTEST(FigureManagerTest, MiddlewareAndAssetsReachFigures) {
    auto& mgr = FigureManager::instance("test_mgr_pipeline");
    mgr.useRender([](Fragment f, const RenderContext& c, const RenderNext& next) {
        f = next(std::move(f), c);
        f.html += "<!--mgr-mw-->";
        return f;
    });
    auto cap = registerView("test_mgr_assets");
    cap->asset_key = "mgrlib";
    mgr.assets().add("mgrlib", "var m=1;", "text/javascript");
    auto fig = mgr.figure("p");
    fig.subplot(0).setView("test_mgr_assets");
    fig.subplot(0).scatter({0}, {0});

    EXPECT_TRUE(contains(mgr.renderFigure(0), "<!--mgr-mw-->"));
    RenderContext ctx;
    ctx.assetMode = AssetMode::Inline;
    EXPECT_TRUE(contains(mgr.renderFigure(0, ctx), "var m=1;"));
}

UTEST(FigureManagerTest, ConcurrentAddAndRender) {
    auto& mgr = FigureManager::instance("test_concurrent");
    auto fig0 = mgr.figure("seed");
    fig0.subplot(0).scatter({0, 1}, {0, 1});
    std::atomic<bool> stop{false};
    std::vector<std::thread> ts;
    ts.emplace_back([&] {
        for (int i = 0; i < 100; ++i) {
            auto f = mgr.figure("f" + std::to_string(i));
            f.setSubplot(1, 2);
            f.subplot(0).scatter({double(i)}, {1.0});
        }
        stop = true;
    });
    for (int t = 0; t < 2; ++t) {
        ts.emplace_back([&] {
            while (!stop) {
                const size_t n = mgr.count();
                for (size_t i = 0; i < n; ++i) ASSERT_FALSE(mgr.renderFigure(i).empty());
            }
        });
    }
    ts.emplace_back([&] {
        int i = 0;
        while (!stop) fig0.subplot(0).scatter({double(i)}, {double(i++)}), fig0.subplot(0).clear();
    });
    for (auto& t : ts) t.join();
    EXPECT_EQ(mgr.count(), 101u);
}

UTEST(FigureManagerTest, SaveWorksWithoutAServer) {
    const auto dir = tempDir("save");
    FigureManager& mgr = FigureManager::instance("test_save");
    auto f1 = mgr.figure("One");
    f1.subplot(0).scatter({0, 1}, {0, 1});
    auto f2 = mgr.figure("Two");
    f2.setSubplot(1, 2);
    f2.subplot(1).add<LinePlot>(std::vector<double>{0, 1}, std::vector<double>{1, 0});

    mgr.saveDir((dir / "site").string());
    ASSERT_TRUE(fs::exists(dir / "site" / "index.html"));
    ASSERT_TRUE(fs::exists(dir / "site" / "figure-1.html"));
    ASSERT_TRUE(fs::exists(dir / "site" / "figure-2.html"));
    const std::string index = slurp(dir / "site" / "index.html");
    EXPECT_TRUE(contains(index, "figure-1.html"));
    EXPECT_TRUE(contains(index, "figure-2.html"));
    EXPECT_FALSE(contains(index, "/figure/"));      // no server routes in a saved site
    EXPECT_FALSE(contains(index, "/status"));
    EXPECT_TRUE(contains(slurp(dir / "site" / "figure-1.html"), "<svg"));

    mgr.save((dir / "report.html").string());
    EXPECT_TRUE(fs::exists(dir / "report.html"));
    EXPECT_TRUE(fs::exists(dir / "report-figure-2.html"));
    EXPECT_TRUE(contains(slurp(dir / "report.html"), "report-figure-1.html"));

    f1.saveHtml((dir / "one.html").string());
    EXPECT_TRUE(contains(slurp(dir / "one.html"), "<svg"));
    EXPECT_EXCEPTION(f1.saveHtml((dir / "x" / "y" / "z.html").string()), std::runtime_error);
}

// ---------------------------------------------------------------------------
// GraphPlot
// ---------------------------------------------------------------------------
namespace {
struct SmallGraph {
    gsp::DenseGraph graph{4};
    gsp::Signal<double> signal{-0.04, 0.31, 0.06, 0.39};
    SmallGraph() {
        std::vector<gsp::Edge> edges = {{0, 0}, {0, 1, 3}, {0, 2}, {1, 2}, {2, 3}};
        std::vector<gsp::Coord> coords = {{0, 0}, {2, 0}, {1, -1}, {3, -1}};
        graph.setEdges(edges);
        graph.setCoords(coords);
    }
};
}  // namespace

UTEST(GraphPlotTest, PrimitivesFromGraphAndSignal) {
    SmallGraph g;
    GraphPlot gp(g.graph, g.signal);
    EXPECT_EQ(gp.numNodes(), 4u);
    EXPECT_EQ(gp.numEdges(), 5u);   // the self loop {0,0} is kept
    size_t seg = 0, pt = 0, stem = 0;
    for (const auto& p : *gp.primitives()) {
        switch (kindOf(p)) {
            case PrimitiveKind::Segment: ++seg; break;
            case PrimitiveKind::Point: ++pt; break;
            case PrimitiveKind::Stem: ++stem; break;
            default: break;
        }
    }
    EXPECT_EQ(seg, 5u);
    EXPECT_EQ(pt, 4u);
    EXPECT_EQ(stem, 4u);
    EXPECT_TRUE(gp.bounds().is3D());       // stems rise along z
    gp.setShowStems(false);
    EXPECT_FALSE(gp.bounds().is3D());
}

UTEST(GraphPlotTest, SnapshotSurvivesGraphChanges) {
    auto graph = std::make_unique<gsp::DenseGraph>(2);
    graph->setEdges({{0, 1}});
    graph->setCoords(std::vector<gsp::Coord>{{0, 0}, {5, 5}});
    GraphPlot gp(*graph);
    graph.reset();   // the plot must not read the destroyed graph
    EXPECT_EQ(gp.bounds().xmax, 5);
    EXPECT_EQ(gp.primitives()->size(), 3u);   // 1 edge + 2 nodes
}

UTEST(GraphPlotTest, SignalSizeIsChecked) {
    SmallGraph g;
    EXPECT_EXCEPTION(GraphPlot(g.graph, gsp::Signal<double>{1.0, 2.0}), std::invalid_argument);
    GraphPlot gp(g.graph);
    EXPECT_EXCEPTION(gp.setSignal({1, 2}), std::invalid_argument);
    gp.setSignal({1, 2, 3, 4});
}

UTEST(GraphPlotTest, RendersInSvg2DWithoutWarningsAndWithTooltips) {
    SmallGraph g;
    Axis ax;
    GraphPlot gp = ax.graph(g.graph, g.signal);
    gp.setTooltip([](uint32_t i, double v, const std::string&) { return "n" + std::to_string(i) + "=" + std::to_string(int(v * 100)); });
    EXPECT_EQ(ax.view(), "webgl");  // an axis of graphs, without setView
    ax.setView("svg");
    const Fragment f = ax.render(RenderContext{});
    EXPECT_TRUE(f.warnings.empty());
    EXPECT_EQ(countOf(f.html, "<circle"), 8u);  // 4 nodes + 4 stem tips
    EXPECT_TRUE(contains(f.html, "<title>n1=31</title>"));
}

UTEST(GraphPlotTest, ColormapsStayInRange) {
    // out of range and NaN clamp to the ends of the map
    EXPECT_EQ(colormap::Viridis().at(-1.0), colormap::Viridis().at(0.0));
    EXPECT_EQ(colormap::Viridis().at(7.0), colormap::Viridis().at(1.0));
    EXPECT_EQ(colormap::Coolwarm().at(std::nan("")), colormap::Coolwarm().at(0.0));
}

UTEST(GraphPlotTest, ColormapSettings) {
    EXPECT_EQ(colormap::Jet().setReversed(true).at(0.0), colormap::Jet().at(1.0));
    const auto steps = colormap::Gray().setLevels(2);
    EXPECT_EQ(steps.at(0.49), Color(0, 0, 0));
    EXPECT_EQ(steps.at(0.51), Color(255, 255, 255));
    EXPECT_EXCEPTION(colormap::Gray().setLevels(1), std::invalid_argument);
    EXPECT_EXCEPTION(colormap::Custom({Color(0, 0, 0)}), std::invalid_argument);
    SmallGraph g;
    GraphPlot plot(g.graph, g.signal);
    EXPECT_EXCEPTION(plot.setColorRange(1.0, 1.0), std::invalid_argument);
}

UTEST(SceneViewsTest, GraphAxisRendersInEveryView) {
    for (const char* key : {"svg", "webgl"}) {
        SmallGraph g;
        Axis ax;
        ax.add<GraphPlot>(g.graph, g.signal);
        ax.setView(key);
        const Fragment f = ax.render(RenderContext{});
        EXPECT_TRUE_MSG(f.warnings.empty(), message(key).c_str());
        EXPECT_TRUE_MSG(contains(f.html, "gsp-scene"), message(key).c_str());
        bool has_js = false;
        for (const auto& a : f.assets) has_js = has_js || a.key == "gsp.js";
        // both carry the scene: svg shows the C++ picture and reads values from it, webgl draws it
        EXPECT_TRUE_MSG(contains(f.html, "application/json"), message(key).c_str());
        EXPECT_TRUE_MSG(has_js, message(key).c_str());
    }
}

UTEST(SceneViewsTest, TwoDPlotGetsAToolbarUnlessSwitchedOff) {
    Axis on;
    on.scatter({0, 1, 2}, {0, 1, 4});
    const Fragment f = on.render(RenderContext{});
    EXPECT_TRUE(contains(f.html, "data-mode=\"svg2d\""));
    EXPECT_TRUE(contains(f.html, "data-gsp-plot2d"));  // limits and scales for the viewer
    EXPECT_TRUE(contains(f.html, "gsp-axes"));         // ticks the viewer redraws
    bool has_js = false;
    for (const auto& a : f.assets) has_js = has_js || a.key == "gsp.js";
    EXPECT_TRUE(has_js);

    Axis off;
    off.scatter({0, 1, 2}, {0, 1, 4});
    off.setToolbar(false);
    const Fragment g = off.render(RenderContext{});
    EXPECT_TRUE(contains(g.html, "<svg"));
    EXPECT_FALSE(contains(g.html, "gsp-scene"));
    EXPECT_FALSE(contains(g.html, "data-gsp-plot2d"));
    EXPECT_TRUE(g.assets.empty());
}

UTEST(SceneViewsTest, LegendEntriesAndSwitches) {
    Axis ax;
    ax.scatter({0, 1, 2}, {0, 1, 4}).setLabel("speed");
    ax.scatter({0, 1}, {1, 0});
    const std::string html = ax.render(RenderContext{}).html;
    EXPECT_TRUE(contains(html, "\"legend\":true"));
    EXPECT_TRUE(contains(html, "\"label\":\"speed\""));   // the plot's own label
    EXPECT_TRUE(contains(html, "\"label\":\"plot 2\""));  // unlabeled plots are numbered
    EXPECT_TRUE(contains(html, "data-i=\"0\""));           // the viewer hides a plot through its layer index
    EXPECT_TRUE(contains(html, "data-i=\"1\""));

    Axis off;
    off.scatter({0, 1}, {0, 1});
    off.setLegend(false);
    EXPECT_TRUE(contains(off.render(RenderContext{}).html, "\"legend\":false"));
}

UTEST(SceneViewsTest, SvgViewDrawsTheSceneWithoutScript) {
    SmallGraph g;
    Axis ax;
    ax.add<GraphPlot>(g.graph, g.signal);
    const std::string path = "scene_view_test.svg";
    ax.saveSvg(path);
    std::ifstream in(path);
    const std::string svg((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    std::remove(path.c_str());
    EXPECT_TRUE(contains(svg, "gsp-scene-g"));
    EXPECT_FALSE(contains(svg, "<script"));
}

UTEST(SceneViewsTest, SignalStyleColorHasNoStemsAndAColorbar) {
    SmallGraph g;
    GraphPlot gp(g.graph, g.signal);
    gp.setSignalStyle(SignalStyle::Color);
    EXPECT_TRUE(gp.colorbar().has_value());
    size_t stems = 0;
    for (const auto& p : *gp.primitives()) stems += std::holds_alternative<prim::Stem>(p) ? 1 : 0;
    EXPECT_EQ(stems, 0u);
    gp.setSignalStyle(SignalStyle::Both);
    stems = 0;
    for (const auto& p : *gp.primitives()) stems += std::holds_alternative<prim::Stem>(p) ? 1 : 0;
    EXPECT_EQ(stems, 4u);
}

namespace {

std::vector<gsp::prim::Point> pointsOf(const gsp::Plot& plot) {
    std::vector<gsp::prim::Point> out;
    for (const auto& p : *plot.primitives())
        if (const auto* point = std::get_if<gsp::prim::Point>(&p)) out.push_back(*point);
    return out;
}

}  // namespace

UTEST(GraphPlotChannels, NodeSizeFollowsTheValuesWhateverTheirType) {
    SmallGraph g;
    gsp::GraphPlot plot(g.graph);
    const auto n = plot.numNodes();
    std::vector<int> ints(n);
    for (size_t i = 0; i < n; ++i) ints[i] = static_cast<int>(i * i);
    plot.setNodeSize(gsp::Channel(ints).range(2, 10));
    auto points = pointsOf(plot);
    ASSERT_EQ(points.size(), n);
    EXPECT_NEAR(points.front().size, 2.0, ulps(2.0));
    EXPECT_NEAR(points.back().size, 10.0, ulps(10.0));
    EXPECT_NEAR(points[1].size, 2.0 + 8.0 / (n - 1), 1e-12);  // Sqrt: radius grows like the root

    Eigen::VectorXd v = Eigen::VectorXd::LinSpaced(static_cast<Eigen::Index>(n), 0.0, 1.0);
    plot.setNodeSize(gsp::Channel(v).scale(gsp::ChannelScale::Linear));
    points = pointsOf(plot);
    EXPECT_NEAR(points.front().size, 3.0, ulps(3.0));
    EXPECT_NEAR(points.back().size, 12.0, ulps(12.0));

    plot.setNodeSize([](std::uint32_t) { return 7.0; });  // all equal: the middle of the range
    for (const auto& p : pointsOf(plot)) EXPECT_NEAR(p.size, 7.5, ulps(7.5));
}

UTEST(GraphPlotChannels, BadValuesThrow) {
    SmallGraph g;
    gsp::GraphPlot plot(g.graph);
    const auto n = plot.numNodes();
    EXPECT_EXCEPTION(plot.setNodeSize(std::vector<double>(n + 1, 1.0)), std::invalid_argument);
    EXPECT_EXCEPTION(plot.setNodeSize(Eigen::VectorXd::Ones(static_cast<Eigen::Index>(n) - 1)), std::invalid_argument);
    EXPECT_EXCEPTION(plot.setNodeSize(std::vector<double>(n, -1.0)), std::invalid_argument);
    EXPECT_EXCEPTION(plot.setNodeColor(std::vector<double>(n, std::nan(""))), std::invalid_argument);
    EXPECT_EXCEPTION(plot.setNodeLabels({"only one"}), std::invalid_argument);
    EXPECT_EXCEPTION(gsp::Channel(std::vector<double>{1.0}).range(3, 2), std::invalid_argument);
}

UTEST(GraphPlotChannels, NodeColorBringsItsColorbarAndEdgesGetWidths) {
    SmallGraph g;
    Axis ax;
    gsp::GraphPlot plot = ax.graph(g.graph);
    const auto n = plot.numNodes();
    std::vector<double> community(n, 2.0);
    community[0] = 5.0;
    plot.setNodeColor(community);
    const auto bar = plot.colorbar();
    ASSERT_TRUE(bar.has_value());
    EXPECT_EQ(bar->min.value(), 2.0);
    EXPECT_EQ(bar->max, 5.0);
    EXPECT_EQ(pointsOf(plot).front().color.value(), gsp::colormap::Viridis().at(1.0));

    plot.setEdgeWidth([](std::uint32_t u, std::uint32_t v, double) { return double(u + v); }, 1.0, 3.0);
    double low = 100, high = 0;
    for (const auto& p : *plot.primitives())
        if (const auto* s = std::get_if<gsp::prim::Segment>(&p)) {
            low = std::min(low, s->width);
            high = std::max(high, s->width);
        }
    EXPECT_EQ(low, 1.0);
    EXPECT_EQ(high, 3.0);

    for (const char* view : {"svg", "webgl"}) {
        ax.setView(view);
        const auto f = ax.render(RenderContext{});
        EXPECT_TRUE_MSG(f.warnings.empty(), message(view).c_str());
        if (std::string(view) == "webgl") EXPECT_TRUE_MSG(contains(f.html, "\"barMin\":2"), message(view).c_str());
    }
}

UTEST(PlotOwnership, FigureCopiesAndAddedFiguresShareState) {
    Figure fig("a");
    Figure copy = fig;
    Figure moved = std::move(fig);
    copy.setTitle("b");
    EXPECT_EQ(moved.title(), "b");
    EXPECT_EQ(fig.title(), "b");  // a moved-from handle stays usable
    FigureManager& mgr = FigureManager::instance("handles");
    mgr.add(copy);
    copy.subplot(0).line({0, 1}, {1, 0});
    EXPECT_EQ(mgr.get(0).subplot(0).plotCount(), 1u);
}

UTEST(PlotOwnership, AxisCreatesEveryKindOfPlot) {
    SmallGraph g;
    Axis ax;
    EXPECT_STREQ(ax.line({0}, {0}).typeName(), "line");
    EXPECT_STREQ(ax.scatter({0}, {0}).typeName(), "scatter");
    EXPECT_STREQ(ax.stem({0}, {0}).typeName(), "stem");
    EXPECT_STREQ(ax.graph(g.graph).typeName(), "graph");
    EXPECT_STREQ(ax.graph(g.graph, g.signal).typeName(), "graph");
    EXPECT_STREQ(ax.plot("line", {{"x", "1"}, {"y", "2"}}).typeName(), "line");
    EXPECT_EQ(ax.plotCount(), 6u);
}

UTEST(PlotOwnership, HandlesOutliveTheAxis) {
    LinePlot kept = Axis().line({0, 1}, {1, 0});
    Axis ax;
    ScatterPlot dots = ax.scatter({0}, {0}).setLabel("a");
    ax.clear();
    dots.setData({1, 2}, {1, 2});
    EXPECT_EQ(dots.size(), 2u);
    EXPECT_EQ(dots.label(), "a");
    EXPECT_EQ(kept.size(), 2u);
}

UTEST(PlotOwnership, CopiesOfAPlotShareIt) {
    Axis ax;
    LinePlot line = ax.line({0}, {0});
    LinePlot copy = std::move(line);
    const uint64_t before = ax.version();
    copy.setLabel("b");
    EXPECT_EQ(line.label(), "b");  // a moved-from handle stays usable
    EXPECT_NE(ax.version(), before);
}

UTEST(SceneViewsTest, SavedSvgHasTheLegendUnlessSwitchedOff) {
    SmallGraph g;
    Axis ax;
    ax.add<GraphPlot>(g.graph, g.signal);
    const std::string path = "legend_test.svg";
    const auto saved = [&] {
        ax.saveSvg(path);
        std::ifstream in(path);
        std::string svg((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        std::remove(path.c_str());
        return svg;
    };
    EXPECT_TRUE(contains(saved(), ">signal</text>"));
    ax.setLegend(false);
    EXPECT_FALSE(contains(saved(), "class=\"gsp-legend\""));
}

UTEST(SceneViewsTest, SavedSvgDrawsArrowHeadsForADirectedGraph) {
    gsp::DenseGraph graph(3);
    graph.setEdges({{0, 1}, {1, 0}, {1, 2}}, true);
    graph.setCoords(std::vector<gsp::Coord>{{0, 0}, {2, 0}, {1, 1}});
    Axis ax;
    ax.add<GraphPlot>(graph);
    const std::string path = "arrow_test.svg";
    ax.saveSvg(path);
    std::ifstream in(path);
    const std::string svg((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    std::remove(path.c_str());
    size_t heads = 0;
    for (size_t at = svg.find("class=\"gsp-arrow\""); at != std::string::npos; at = svg.find("class=\"gsp-arrow\"", at + 1)) ++heads;
    EXPECT_EQ(heads, 3u);
}

UTEST(SceneViewsTest, SavedSvgHasTheFloorGrid) {
    SmallGraph g;
    Axis ax;
    ax.add<GraphPlot>(g.graph, g.signal);
    const std::string path = "grid_test.svg";
    ax.saveSvg(path);
    std::ifstream in(path);
    const std::string svg((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    std::remove(path.c_str());
    EXPECT_TRUE(contains(svg, "<path class=\"gsp-grid\""));
}

UTEST(SceneViewsTest, ZoomScalesTheSavedPicture) {
    SmallGraph g;
    Axis ax;
    ax.add<GraphPlot>(g.graph, g.signal);
    const std::string path = "zoom_test.svg";
    const auto saved = [&] {
        ax.saveSvg(path);
        std::ifstream in(path);
        std::string svg((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        std::remove(path.c_str());
        return svg;
    };
    const std::string plain = saved();
    ax.setZoom(2.0);
    EXPECT_TRUE(plain != saved());
    ax.setZoom(1.0);
    EXPECT_TRUE(plain == saved());
    EXPECT_EXCEPTION(ax.setZoom(0.0), std::invalid_argument);
}

UTEST(Figure, PageHasThemeButtonAndKeepsItsTheme) {
    Figure fig;
    fig.setTheme(Theme::Dark);
    fig.subplot(0).scatter({0, 1}, {0, 1});
    const std::string html = fig.render();
    EXPECT_TRUE(contains(html, "data-theme=\"dark\""));
    EXPECT_TRUE(contains(html, "gsp-theme-btn"));
}

UTEST(Figure, NavbarCanBeTurnedOff) {
    Figure fig;
    fig.subplot(0).scatter({0, 1}, {0, 1});
    EXPECT_TRUE(contains(fig.render(), "id=\"gsp-nav\" data-menu=\"1\""));
    fig.setNavbar(true, false);
    EXPECT_TRUE(contains(fig.render(), "id=\"gsp-nav\" data-menu=\"\""));
    fig.setNavbar(false);
    EXPECT_FALSE(contains(fig.render(), "id=\"gsp-nav\""));
}

UTEST(FigureManagerTest, IndexViewCanBeSetInCode) {
    const auto dir = tempDir("view");
    FigureManager& mgr = FigureManager::instance("test_view");
    mgr.figure("One").subplot(0).scatter({0, 1}, {0, 1});
    mgr.saveDir((dir / "grid").string());
    EXPECT_TRUE(contains(slurp(dir / "grid" / "index.html"), "data-default-view=\"grid\""));
    mgr.setView(IndexView::List);
    mgr.saveDir((dir / "list").string());
    EXPECT_TRUE(contains(slurp(dir / "list" / "index.html"), "data-default-view=\"list\""));
}
