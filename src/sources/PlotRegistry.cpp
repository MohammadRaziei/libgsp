//
// Implementation of include/libgsp/plotting/Registry.h and the RenderPipeline of Render.h
//

#include "libgsp/plotting/Registry.h"

#include <cstdlib>
#include <sstream>
#include <stdexcept>

namespace gsp {

// ---------------------------------------------------------------------------
// AxisRenderer / RenderPipeline
// ---------------------------------------------------------------------------
AxisRenderer::~AxisRenderer() = default;

RenderPipeline& RenderPipeline::use(RenderMiddleware mw) {
    if (!mw) return *this;
    std::lock_guard<std::mutex> g(_mtx);
    _chain.push_back(std::move(mw));
    return *this;
}

size_t RenderPipeline::size() const {
    std::lock_guard<std::mutex> g(_mtx);
    return _chain.size();
}

Fragment RenderPipeline::run(Fragment f, const RenderContext& ctx) const {
    std::vector<RenderMiddleware> chain;
    {
        std::lock_guard<std::mutex> g(_mtx);
        chain = _chain;  // middleware run outside the lock: they may call use() or render again
    }
    // next(i) = what is left of the chain starting at i
    std::function<Fragment(size_t, Fragment, const RenderContext&)> step;
    step = [&](size_t i, Fragment cur, const RenderContext& c) -> Fragment {
        if (i >= chain.size()) return cur;
        RenderNext next = [&, i](Fragment nf, const RenderContext& nc) { return step(i + 1, std::move(nf), nc); };
        return chain[i](std::move(cur), c, next);
    };
    return step(0, std::move(f), ctx);
}

// ---------------------------------------------------------------------------
// ViewRegistry
// ---------------------------------------------------------------------------
ViewRegistry::ViewRegistry() {
    // built-ins use the public API like any extension
    _map[SvgRenderer::kKey] = std::make_shared<SvgRenderer>();
    _map["svg2d"] = _map[SvgRenderer::kKey];  // previous name
    _map[WebGLRenderer::kKey] = std::make_shared<WebGLRenderer>();
    _map[HybridRenderer::kKey] = std::make_shared<HybridRenderer>();
}

ViewRegistry& ViewRegistry::global() {
    static ViewRegistry inst;
    return inst;
}

void ViewRegistry::add(const std::string& key, std::shared_ptr<const AxisRenderer> renderer) {
    if (key.empty() || !renderer) throw std::invalid_argument("ViewRegistry::add: empty key or null renderer");
    std::lock_guard<std::mutex> g(_mtx);
    _map[key] = std::move(renderer);
}

std::shared_ptr<const AxisRenderer> ViewRegistry::get(const std::string& key) const {
    std::lock_guard<std::mutex> g(_mtx);
    auto it = _map.find(key);
    return it == _map.end() ? nullptr : it->second;
}

bool ViewRegistry::has(const std::string& key) const { return get(key) != nullptr; }

std::vector<std::string> ViewRegistry::keys() const {
    std::lock_guard<std::mutex> g(_mtx);
    std::vector<std::string> out;
    for (const auto& kv : _map) out.push_back(kv.first);
    return out;
}

// ---------------------------------------------------------------------------
// PlotRegistry
// ---------------------------------------------------------------------------
namespace {

std::string cfgGet(const PlotRegistry::Config& c, const std::string& k) {
    auto it = c.find(k);
    return it == c.end() ? std::string() : it->second;
}

std::vector<double> parseNumbers(const std::string& s, const std::string& what) {
    std::vector<double> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        const auto b = tok.find_first_not_of(" \t\r\n");
        if (b == std::string::npos) continue;
        tok = tok.substr(b, tok.find_last_not_of(" \t\r\n") - b + 1);
        char* end = nullptr;
        const double v = std::strtod(tok.c_str(), &end);
        if (end == tok.c_str() || *end != '\0') {
            throw std::invalid_argument("PlotRegistry: '" + what + "' contains a non-number: '" + tok + "'");
        }
        out.push_back(v);
    }
    return out;
}

template <class P>
PlotRegistry::Factory xyFactory() {
    return [](const PlotRegistry::Config& c) -> std::shared_ptr<Plot> {
        auto p = std::make_shared<P>();
        try {
            p->setData(parseNumbers(cfgGet(c, "x"), "x"), parseNumbers(cfgGet(c, "y"), "y"), parseNumbers(cfgGet(c, "z"), "z"));
        } catch (const std::invalid_argument&) {
            throw;
        }
        const std::string label = cfgGet(c, "label");
        if (!label.empty()) p->setLabel(label);
        return p;
    };
}

}  // namespace

PlotRegistry::PlotRegistry() {
    _map["scatter"] = xyFactory<ScatterPlot>();
    _map["line"] = xyFactory<LinePlot>();
    _map["stem"] = xyFactory<StemPlot>();
    _map["raw_html"] = [](const Config& c) -> std::shared_ptr<Plot> {
        return std::make_shared<RawHtmlPlot>(cfgGet(c, "html"));
    };
}

PlotRegistry& PlotRegistry::global() {
    static PlotRegistry inst;
    return inst;
}

void PlotRegistry::add(const std::string& name, Factory factory) {
    if (name.empty() || !factory) throw std::invalid_argument("PlotRegistry::add: empty name or factory");
    std::lock_guard<std::mutex> g(_mtx);
    _map[name] = std::move(factory);
}

std::shared_ptr<Plot> PlotRegistry::create(const std::string& name, const Config& cfg) const {
    Factory f;
    {
        std::lock_guard<std::mutex> g(_mtx);
        auto it = _map.find(name);
        if (it == _map.end()) throw std::invalid_argument("PlotRegistry: unknown plot type '" + name + "'");
        f = it->second;
    }
    auto p = f(cfg);
    if (!p) throw std::invalid_argument("PlotRegistry: factory for '" + name + "' returned null");
    return p;
}

bool PlotRegistry::has(const std::string& name) const {
    std::lock_guard<std::mutex> g(_mtx);
    return _map.count(name) > 0;
}

std::vector<std::string> PlotRegistry::names() const {
    std::lock_guard<std::mutex> g(_mtx);
    std::vector<std::string> out;
    for (const auto& kv : _map) out.push_back(kv.first);
    return out;
}

// ---------------------------------------------------------------------------
// AssetRegistry
// ---------------------------------------------------------------------------
AssetRegistry& AssetRegistry::global() {
    static AssetRegistry inst;
    return inst;
}

void AssetRegistry::add(const std::string& key, std::string bytes, const std::string& mime, bool is_gzip, AssetKind kind) {
    if (key.empty()) throw std::invalid_argument("AssetRegistry::add: empty key");
    Asset a;
    a.key = key;
    a.kind = kind;
    a.mime = mime;
    a.is_gzip = is_gzip;
    a.data = std::make_shared<const std::string>(std::move(bytes));
    std::lock_guard<std::mutex> g(_mtx);
    _map[key] = std::move(a);
}

std::optional<Asset> AssetRegistry::get(const std::string& key) const {
    std::lock_guard<std::mutex> g(_mtx);
    auto it = _map.find(key);
    if (it == _map.end()) return std::nullopt;
    return it->second;
}

bool AssetRegistry::has(const std::string& key) const { return get(key).has_value(); }

}  // namespace gsp
