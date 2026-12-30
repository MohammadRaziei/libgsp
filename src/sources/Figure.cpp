//
// Created by Mohammad on 8/23/2025.
//

#include "libgsp/utils/Logging.h"
#include "libgsp/plotting/Figure.h"

#include <atomic>
#include <filesystem>
#include <fstream>
#include <map>
#include <mustache.hpp>
#include <set>
#include <stdexcept>

#include "Templates.h"
#include "libgsp/io/File.h"
#include "libgsp/plotting/Axis.h"
#include "libgsp/plotting/Registry.h"
#include "libgsp/plotting/Render.h"
#include "libgsp/utils/GspInfo.h"
#include "templates/figure_mustache_html.h"
#include "templates/theme_js.h"
#include "templates/navbar_js.h"

namespace fs = std::filesystem;
using namespace kainjow;

namespace gsp {

namespace {
std::atomic<uint64_t> g_next_uid{1};

struct Cell {
    std::shared_ptr<Axis> axis;
    uint32_t r0, c0, r1, c1;  // inclusive grid rectangle
};
}  // namespace

struct Figure::Impl {
    mutable std::mutex mtx;
    const uint64_t uid = g_next_uid.fetch_add(1);
    std::string title;
    Theme theme = Theme::Auto;
    bool navbar = true, menu = true;
    FigureLayout layout;
    std::vector<std::shared_ptr<Axis>> axes;
    gsp::logging::Logger logger = gsp::logging::getLogger("Figure");

    // all of these need `mtx` to be held
    void remake() {
        axes.clear();
        axes.reserve(static_cast<size_t>(layout.rows) * layout.cols);
        for (uint32_t i = 0; i < layout.rows * layout.cols; ++i) axes.push_back(std::make_shared<Axis>());
    }
    void resize(uint32_t r, uint32_t c) {
        if (r == 0 || c == 0) throw std::invalid_argument("rows and cols must be at least 1");
        layout.rows = r;
        layout.cols = c;
        remake();
    }
    uint32_t index(uint32_t r, uint32_t c) const {
        if (r >= layout.rows || c >= layout.cols) throw std::out_of_range("subplot index (row, col) out of range");
        return r * layout.cols + c;
    }
};

// --- Constructor ---
Figure::Figure(const std::string& title) : _impl(std::make_shared<Impl>()) {
    _impl->title = title;
    _impl->resize(1, 1);
}

uint64_t Figure::uid() const { return _impl->uid; }

uint64_t Figure::version() const {
    std::string title;
    Theme theme;
    FigureLayout layout;
    std::vector<std::shared_ptr<Axis>> axes;
    {
        std::lock_guard<std::mutex> g(_impl->mtx);
        title = _impl->title;
        theme = _impl->theme;
        layout = _impl->layout;
        axes = _impl->axes;
    }
    // a hash of everything a page shows: it differs after any change (it does not grow)
    uint64_t h = std::hash<std::string>{}(title + '\n' + layout.css_class + '\n' + std::to_string(layout.gap_px));
    const auto mix = [&h](uint64_t v) { h = h * 1000003u ^ v; };
    mix(static_cast<uint64_t>(theme));
    mix(static_cast<uint64_t>(_impl->navbar) * 2 + static_cast<uint64_t>(_impl->menu));
    mix(layout.rows);
    mix(layout.cols);
    for (const auto& axis : axes) mix(axis->version());
    return h;
}

// --- Title ---
Figure& Figure::setTheme(Theme t) {
    std::lock_guard<std::mutex> g(_impl->mtx);
    _impl->theme = t;
    return *this;
}

Figure& Figure::setNavbar(bool enabled, bool menu) {
    {
        std::lock_guard<std::mutex> g(_impl->mtx);
        _impl->navbar = enabled;
        _impl->menu = menu;
    }
    return *this;
}

Theme Figure::theme() const {
    std::lock_guard<std::mutex> g(_impl->mtx);
    return _impl->theme;
}

Figure& Figure::setTitle(const std::string& t) {
    std::lock_guard<std::mutex> g(_impl->mtx);
    _impl->title = t;
    return *this;
}

std::string Figure::title() const {
    std::lock_guard<std::mutex> g(_impl->mtx);
    return _impl->title;
}

// --- Layout ---
Figure& Figure::setSubplot(uint32_t r, uint32_t c) {
    std::lock_guard<std::mutex> g(_impl->mtx);
    _impl->resize(r, c);
    return *this;
}

Figure& Figure::setLayout(FigureLayout l) {
    if (l.rows == 0 || l.cols == 0) throw std::invalid_argument("rows and cols must be at least 1");
    std::lock_guard<std::mutex> g(_impl->mtx);
    _impl->layout = std::move(l);
    _impl->remake();
    return *this;
}

FigureLayout Figure::layout() const {
    std::lock_guard<std::mutex> g(_impl->mtx);
    return _impl->layout;
}

uint32_t Figure::rows() const {
    std::lock_guard<std::mutex> g(_impl->mtx);
    return _impl->layout.rows;
}

uint32_t Figure::cols() const {
    std::lock_guard<std::mutex> g(_impl->mtx);
    return _impl->layout.cols;
}

uint32_t Figure::subplotCount() const {
    std::lock_guard<std::mutex> g(_impl->mtx);
    return static_cast<uint32_t>(_impl->axes.size());
}

// --- Subplot access ---
Axis& Figure::subplot(uint32_t i) {
    std::lock_guard<std::mutex> g(_impl->mtx);
    if (i >= _impl->axes.size()) {
        throw std::out_of_range("subplot index out of range");
    }
    return *_impl->axes[i];
}

Axis& Figure::subplot(uint32_t r, uint32_t c) {
    std::lock_guard<std::mutex> g(_impl->mtx);
    return *_impl->axes.at(_impl->index(r, c));
}

Axis& Figure::subplot(const std::set<uint32_t>& indices) {
    if (indices.empty()) {
        throw std::invalid_argument("Subplot indices set is empty.");
    }
    std::lock_guard<std::mutex> g(_impl->mtx);

    const uint32_t total = static_cast<uint32_t>(_impl->axes.size());
    const uint32_t grid_cols = _impl->layout.cols;

    // Validate all indices are in range
    for (uint32_t i : indices) {
        if (i >= total) {
            throw std::out_of_range("Subplot index " + std::to_string(i) + " out of range [0, " + std::to_string(total - 1) + "]");
        }
    }

    // indices is already sorted and unique (property of std::set)
    uint32_t min_r = UINT32_MAX, max_r = 0;
    uint32_t min_c = UINT32_MAX, max_c = 0;
    for (uint32_t idx : indices) {
        const uint32_t r = idx / grid_cols;
        const uint32_t c = idx % grid_cols;
        min_r = std::min(min_r, r);
        max_r = std::max(max_r, r);
        min_c = std::min(min_c, c);
        max_c = std::max(max_c, c);
    }

    const uint32_t expected = (max_r - min_r + 1) * (max_c - min_c + 1);
    if (indices.size() != expected) {
        throw std::invalid_argument("Indices do not form a contiguous rectangular block.");
    }

    auto shared_axis = _impl->axes[*indices.begin()];

    // Point all indices in the block to this shared axis
    for (uint32_t idx : indices) {
        _impl->axes[idx] = shared_axis;
    }
    return *shared_axis;
}

// --- Rendering ---
std::string Figure::render() const { return render(RenderContext{}); }

std::string Figure::render(const RenderContext& base) const {
    std::string title;
    Theme theme = Theme::Auto;
    FigureLayout layout;
    std::vector<std::shared_ptr<Axis>> axes;
    {
        std::lock_guard<std::mutex> g(_impl->mtx);
        title = _impl->title;
        theme = _impl->theme != Theme::Auto ? _impl->theme : base.theme;
        layout = _impl->layout;
        axes = _impl->axes;
    }

    // distinct axes in grid order, each with the rectangle of cells it covers
    std::vector<Cell> cells;
    std::map<const Axis*, size_t> pos;
    for (uint32_t i = 0; i < axes.size(); ++i) {
        const uint32_t r = i / layout.cols, c = i % layout.cols;
        auto it = pos.find(axes[i].get());
        if (it == pos.end()) {
            pos.emplace(axes[i].get(), cells.size());
            cells.push_back({axes[i], r, c, r, c});
        } else {
            Cell& cell = cells[it->second];
            cell.r1 = std::max(cell.r1, r);
            cell.c1 = std::max(cell.c1, c);
        }
    }

    std::vector<Asset> all_assets;
    std::vector<std::string> warnings;
    std::string init_html;
    mustache::data axes_list(mustache::data::type::list);

    for (size_t k = 0; k < cells.size(); ++k) {
        RenderContext ctx = base;
        ctx.theme = theme;
        ctx.axis_id = "f" + std::to_string(_impl->uid) + "a" + std::to_string(k);
        Fragment f = cells[k].axis->render(ctx);
        if (base.pipeline) f = base.pipeline->run(std::move(f), ctx);

        all_assets.insert(all_assets.end(), f.assets.begin(), f.assets.end());
        warnings.insert(warnings.end(), f.warnings.begin(), f.warnings.end());
        if (!f.init_js.empty()) {
            init_html += "<script>(function(){try{\n" + f.init_js + "\n}catch(e){console.error(e)}})();</script>\n";
        }

        mustache::data axis_data;
        axis_data["inner_html"] = f.html;
        axis_data["cell_style"] = "grid-row:" + std::to_string(cells[k].r0 + 1) + " / span " + std::to_string(cells[k].r1 - cells[k].r0 + 1) +
                                  ";grid-column:" + std::to_string(cells[k].c0 + 1) + " / span " + std::to_string(cells[k].c1 - cells[k].c0 + 1);
        axes_list.push_back(axis_data);
    }

    std::string assets_html;
    for (Asset a : uniqueAssets(all_assets)) {
        if (!a.data && base.assets) {
            if (auto reg = base.assets->get(a.key)) {
                a.data = reg->data;
                a.is_gzip = reg->is_gzip;
            }
        }
        assets_html += assetTag(a, base.assetMode, &warnings);
    }
    for (const auto& w : warnings) GSP_LOG(_impl->logger, warning) << "figure '" << title << "': " << w;

    mustache::data view;
    view["title"] = title;
    view["theme"] = std::string(toString(theme));
    view["initial_comments"] = templates::getInitialComments();
    view["rows"] = static_cast<long long>(layout.rows);
    view["cols"] = static_cast<long long>(layout.cols);
    view["gap_px"] = layout.gap_px;
    if (!layout.css_class.empty()) {
        view["css_class"] = layout.css_class;
    }
    view["assets_html"] = assets_html;
    view["theme_js"] = std::string(templates::theme_js);
    bool navbar, menu;
    {
        std::lock_guard<std::mutex> g(_impl->mtx);
        navbar = _impl->navbar && base.navbar;
        menu = _impl->menu;
    }
    if (navbar) {
        view["navbar"] = mustache::data(true);
        view["navbar_js"] = std::string(templates::navbar_js);
        view["menu"] = menu ? "1" : "";
        view["home"] = base.home;
    }
    view["init_html"] = init_html;

    // Add GspInfo meta tags
    const auto& info = gsp::info::GspInfo::instance();
    view["gsp_name"] = info.name();
    view["gsp_version"] = info.version();
    view["gsp_author_name"] = info.authorName();
    view["gsp_author_email"] = info.authorEmail();
    view["gsp_site_url"] = info.siteUrl();
    view["gsp_language"] = info.language();
    view["gsp_os"] = info.os();
    view.set("axes", axes_list);

    try {
        mustache::mustache tpl(templates::figure_mustache_html);
        return tpl.render(view);
    } catch (const std::exception&) {
        return "<h3>template error: invalid mustache</h3>";
    }
}

void Figure::saveHtml(const std::string& path) const {
    RenderContext ctx;
    ctx.assetMode = AssetMode::Inline;
    const std::string html = render(ctx);
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) throw std::runtime_error("Figure::saveHtml: cannot open " + path);
    ofs << html;
    if (!ofs.flush()) throw std::runtime_error("Figure::saveHtml: cannot write " + path);
    GSP_LOG(gsp::logging::getLogger("Figure"), info) << "wrote " << path << " (" << html.size() / 1024 << " KiB)";
}

uint32_t Figure::numSubplots() const {
    std::lock_guard<std::mutex> g(_impl->mtx);
    std::set<const Axis*> distinct;
    for (const auto& a : _impl->axes) distinct.insert(a.get());
    return static_cast<uint32_t>(distinct.size());
}

}  // namespace gsp
