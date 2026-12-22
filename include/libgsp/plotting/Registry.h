//
// Registries: look things up by name so that extensions, TOML and Python can add to them.
// The built-ins are registered through the same API (ViewRegistry: "svg", "webgl";
// PlotRegistry: "scatter", "line", "stem", "raw_html").
//

#ifndef LIBGSP_PLOTTING_REGISTRY_H
#define LIBGSP_PLOTTING_REGISTRY_H
#pragma once

#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "libgsp/plotting/Plot.h"
#include "libgsp/plotting/Render.h"
#include "libgsp/plotting/Types.h"

namespace gsp {

// View key (string, not an enum, so extensions can add names) -> renderer.
class GSP_API ViewRegistry {
   public:
    static ViewRegistry& global();

    void add(const std::string& key, std::shared_ptr<const AxisRenderer> renderer);
    std::shared_ptr<const AxisRenderer> get(const std::string& key) const;  // nullptr if unknown
    bool has(const std::string& key) const;
    std::vector<std::string> keys() const;

   private:
    ViewRegistry();
    mutable std::mutex _mtx;
    std::map<std::string, std::shared_ptr<const AxisRenderer>> _map;
};

// Name + string config -> Plot (for TOML / Python). Numeric arrays are comma separated: "x" = "1,2,3".
class GSP_API PlotRegistry {
   public:
    using Config = std::map<std::string, std::string>;
    using Factory = std::function<std::shared_ptr<Plot>(const Config&)>;

    static PlotRegistry& global();

    void add(const std::string& name, Factory factory);
    // std::invalid_argument for an unknown name or a malformed config.
    std::shared_ptr<Plot> create(const std::string& name, const Config& cfg = {}) const;
    bool has(const std::string& name) const;
    std::vector<std::string> names() const;

   private:
    PlotRegistry();
    mutable std::mutex _mtx;
    std::map<std::string, Factory> _map;
};

// Static files that fragments refer to by key (three.js, gsp.js, ...).
class GSP_API AssetRegistry {
   public:
    static AssetRegistry& global();
    AssetRegistry() = default;

    void add(const std::string& key, std::string bytes, const std::string& mime,
             bool is_gzip = false, AssetKind kind = AssetKind::Script);
    std::optional<Asset> get(const std::string& key) const;
    bool has(const std::string& key) const;

   private:
    mutable std::mutex _mtx;
    std::map<std::string, Asset> _map;
};

}  // namespace gsp

#endif  // LIBGSP_PLOTTING_REGISTRY_H
