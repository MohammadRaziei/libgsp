#include <algorithm>
#include <cctype>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <system_error>
#include <unordered_set>

#include "GraphIODetail.h"
#include "libgsp/iterators/EdgeGenerator.h"

namespace fs = std::filesystem;

namespace {

bool isGsp(const fs::path& path) {
    std::string extension = path.extension().string();
    std::transform(extension.begin(), extension.end(), extension.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (extension == ".gsp") return true;
    if (extension == ".graphml") return false;
    throw std::invalid_argument("Unknown graph format '" + extension + "': use .graphml or .gsp");
}

}  // namespace

void gsp::io::write(const gsp::BaseGraph& graph, const fs::path& path, const std::vector<StoredSignal>& signals) {
    const bool binary = isGsp(path);
    std::unordered_set<std::string> names;
    for (const auto& s : signals) {
        if (s.signal.size() != graph.numNodes())
            throw std::invalid_argument("Signal '" + s.name + "' does not have one value per node");
        if (!names.insert(s.name).second) throw std::invalid_argument("Duplicate signal name " + s.name);
    }
    fs::path temporary = path;
    temporary += ".tmp";
    try {
        std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
        if (!out) throw std::runtime_error("Cannot write " + path.string());
        if (binary) detail::writeGsp(out, graph, signals);
        else detail::writeGraphml(out, graph, signals);
        out.close();
        if (!out) throw std::runtime_error("Cannot write " + path.string());
        fs::rename(temporary, path);
    } catch (...) {
        std::error_code ignored;
        fs::remove(temporary, ignored);
        throw;
    }
}

gsp::io::GraphData gsp::io::read(const fs::path& path) {
    const bool binary = isGsp(path);
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open " + path.string());
    const std::string bytes{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    return binary ? detail::readGsp(bytes) : detail::readGraphml(bytes);
}
