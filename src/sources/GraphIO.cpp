#include <algorithm>
#include <cctype>
#include <fstream>
#include <limits>
#include <random>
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
    // a name of its own, so two writers of one path never share a temporary file
    std::random_device random;
    fs::path temporary = path;
    temporary += ".tmp-" + std::to_string(random()) + std::to_string(random());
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
    std::string bytes(static_cast<std::size_t>(fs::file_size(path)), '\0');
    in.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    if (!in) throw std::runtime_error("Cannot read " + path.string());
    return bytes;
}

// The weight matrix straight from the stored rows. False for what needs the rules of setEdges (an edge listed
// twice) or does not fit the index type; our writer produces neither.
bool toMatrix(const gsp::io::detail::GspData& file, Eigen::SparseMatrix<double>& matrix) {
    const auto n = static_cast<Eigen::Index>(file.data.num_nodes);
    const std::size_t nnz = file.indices.size();
    if (nnz > static_cast<std::size_t>(std::numeric_limits<int>::max() / 2) || n >= std::numeric_limits<int>::max())
        return false;

    std::vector<int> start(static_cast<std::size_t>(n) + 1, 0);
    for (std::size_t k = 0; k < nnz; ++k)
        if (file.weights[k] != 0.0) ++start[file.indices[k] + 1];
    for (Eigen::Index j = 0; j < n; ++j) start[j + 1] += start[j];

    matrix.resize(n, n);
    matrix.resizeNonZeros(start[n]);
    std::copy(start.begin(), start.end(), matrix.outerIndexPtr());
    // rows are visited in order, so each column is filled sorted and a repeated edge shows up next to itself
    for (Eigen::Index i = 0; i < n; ++i)
        for (auto k = static_cast<std::size_t>(file.indptr[i]); k < file.indptr[i + 1]; ++k) {
            if (file.weights[k] == 0.0) continue;
            const uint32_t j = file.indices[k];
            const int at = start[j]++;
            if (at > matrix.outerIndexPtr()[j] && matrix.innerIndexPtr()[at - 1] == i) return false;
            matrix.innerIndexPtr()[at] = static_cast<int>(i);
            matrix.valuePtr()[at] = file.weights[k];
        }
    if (file.data.directed) return true;

    // an undirected edge is stored once: add the mirror of each, the diagonal once
    Eigen::SparseMatrix<double> mirror = matrix.transpose();
    mirror.prune([](Eigen::Index row, Eigen::Index col, double) { return row != col; });
    const Eigen::SparseMatrix<double> both = matrix + mirror;
    if (both.nonZeros() != matrix.nonZeros() + mirror.nonZeros()) return false;
    matrix = both;
    return true;
}

}  // namespace

gsp::SparseGraph gsp::io::loadSparse(const fs::path& path) {
    GraphData data;
    Eigen::SparseMatrix<double> matrix;
    bool direct = false;
    if (isGsp(path)) {
        auto file = detail::readGsp(readFile(path), false);
        if (!file.has_graph) throw std::invalid_argument(path.string() + " holds signals only, no graph: use loadSignals");
        direct = toMatrix(file, matrix);
        if (direct) data = std::move(file.data);
    }
    if (!direct) data = read(path);

    gsp::SparseGraph graph(data.num_nodes);
    if (direct) graph.setWeights(gsp::sparsematrix(matrix.cast<gsp::sparsematrix::Scalar>()), data.directed);
    else graph.setEdges(data.edges, data.directed);
    if (!data.names.empty()) graph.setNames(data.names);
    if (data.coords.rows() > 0) graph.setCoords(data.coords);
    return graph;
}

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
