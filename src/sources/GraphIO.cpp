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

void checkSignals(const std::vector<gsp::io::StoredSignal>& signals, std::size_t length) {
    std::unordered_set<std::string> names;
    for (const auto& s : signals) {
        if (s.signal.size() != length)
            throw std::invalid_argument("Signal '" + s.name + "' does not have " + std::to_string(length) + " values");
        if (!names.insert(s.name).second) throw std::invalid_argument("Duplicate signal name " + s.name);
    }
}

// written to a temporary file first, so a failure leaves an existing file as it was
template <class Writer>
void replaceFile(const fs::path& path, Writer writer) {
    fs::path temporary = path;
    temporary += ".tmp";
    try {
        std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
        if (!out) throw std::runtime_error("Cannot write " + path.string());
        writer(out);
        out.close();
        if (!out) throw std::runtime_error("Cannot write " + path.string());
        fs::rename(temporary, path);
    } catch (...) {
        std::error_code ignored;
        fs::remove(temporary, ignored);
        throw;
    }
}

std::string readFile(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open " + path.string());
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

}  // namespace

void gsp::io::write(const gsp::BaseGraph& graph, const fs::path& path, const std::vector<StoredSignal>& signals) {
    const bool binary = isGsp(path);
    checkSignals(signals, graph.numNodes());
    replaceFile(path, [&](std::ostream& out) {
        if (binary) detail::writeGsp(out, &graph, signals);
        else detail::writeGraphml(out, graph, signals);
    });
}

void gsp::io::writeSignals(const fs::path& path, const std::vector<StoredSignal>& signals) {
    if (!isGsp(path)) throw std::invalid_argument("Signals without a graph are saved as .gsp");
    checkSignals(signals, signals.empty() ? 0 : signals.front().signal.size());
    replaceFile(path, [&](std::ostream& out) { detail::writeGsp(out, nullptr, signals); });
}

gsp::io::GraphData gsp::io::read(const fs::path& path) {
    if (!isGsp(path)) return detail::readGraphml(readFile(path));
    auto file = detail::readGsp(readFile(path));
    if (!file.has_graph) throw std::invalid_argument(path.string() + " holds signals only, no graph: use loadSignals");
    return std::move(file.data);
}

std::vector<gsp::io::StoredSignal> gsp::io::readStoredSignals(const fs::path& path) {
    if (!isGsp(path)) return detail::readGraphml(readFile(path)).signals;
    return detail::readGsp(readFile(path)).data.signals;
}
