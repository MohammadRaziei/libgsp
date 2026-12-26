// The .gsp format, version 1. Everything is little-endian.
//
//   header         "GSP\0" | u32 version | u32 section_count | u32 reserved
//   section table  section_count x { char name[16] | u64 offset | u64 size_in_bytes }
//   data           each section starts at a multiple of 64 bytes
//
// Sections:  meta       u64[2]     num_nodes, directed
//            indptr     u64[n+1]   CSR row pointers, one row per source
//            indices    u32[nnz]   targets
//            weights    f64[nnz]
//            coords     f64[n*3]   optional, row by row
//            name_ptr   u64[n+1]   optional, with name_data (UTF-8 bytes)
//            signals    optional: per signal u32 dtype (4 or 8 bytes), u32 name length, name bytes
//            s<k>.val   f32[n] or f64[n], all values of signal k
//            s<k>.miss  u32[m], the nodes its mask takes out
// An undirected edge is stored once. A reader skips sections it does not know.

#include <cstring>
#include <ostream>
#include <stdexcept>
#include <unordered_map>

#include "GraphIODetail.h"
#include "libgsp/iterators/EdgeGenerator.h"

namespace {

constexpr char kMagic[4] = {'G', 'S', 'P', '\0'};
constexpr uint32_t kVersion = 1;
constexpr std::size_t kHeader = 16, kEntry = 32, kName = 16, kAlign = 64;

void requireLittleEndian() {
    const uint16_t probe = 1;
    if (*reinterpret_cast<const unsigned char*>(&probe) != 1) throw std::runtime_error(".gsp needs a little-endian machine");
}

struct Section {
    const char* name;
    const void* data;
    uint64_t size;
};

template <class T>
Section section(const char* name, const std::vector<T>& v) {
    return {name, v.data(), static_cast<uint64_t>(v.size() * sizeof(T))};
}

uint64_t aligned(uint64_t offset) { return (offset + kAlign - 1) / kAlign * kAlign; }

[[noreturn]] void malformed(const std::string& what) { throw std::invalid_argument("Malformed .gsp file: " + what); }

template <class T>
T scalar(const std::string& bytes, std::size_t offset) {
    T value;
    std::memcpy(&value, bytes.data() + offset, sizeof(T));
    return value;
}

}  // namespace

void gsp::io::detail::writeGsp(std::ostream& out, const gsp::BaseGraph& graph, const std::vector<StoredSignal>& signals) {
    requireLittleEndian();
    const uint32_t n = graph.numNodes();
    const std::vector<gsp::Edge> edges = graph.edges();

    // counting sort by source: the order of the edges of a graph type is not assumed
    std::vector<uint64_t> meta{n, graph.isDirected() ? 1u : 0u};
    std::vector<uint64_t> indptr(static_cast<std::size_t>(n) + 1, 0);
    for (const auto& e : edges) ++indptr[e.source() + 1];
    for (uint32_t i = 0; i < n; ++i) indptr[i + 1] += indptr[i];
    std::vector<uint32_t> indices(edges.size());
    std::vector<double> weights(edges.size());
    std::vector<uint64_t> next = indptr;
    for (const auto& e : edges) {
        const auto k = static_cast<std::size_t>(next[e.source()]++);
        indices[k] = e.target();
        weights[k] = e.weight();
    }

    std::vector<Section> sections{section("meta", meta), section("indptr", indptr), section("indices", indices),
                                  section("weights", weights)};
    if (n > 0 && graph.coords().rows() == static_cast<Eigen::Index>(n))  // CoordMat is row-major
        sections.push_back({"coords", graph.coords().data(), static_cast<uint64_t>(n) * 3 * sizeof(double)});
    std::vector<uint64_t> name_ptr{0};
    std::vector<char> name_data;
    if (!graph.names().empty()) {
        for (const auto& name : graph.names()) {
            name_data.insert(name_data.end(), name.begin(), name.end());
            name_ptr.push_back(name_data.size());
        }
        sections.push_back(section("name_ptr", name_ptr));
        sections.push_back(section("name_data", name_data));
    }

    // the buffers must stay where they are until written: all are sized before a section points at them
    std::string signal_table;
    std::vector<std::string> labels;
    std::vector<std::vector<float>> singles(signals.size());
    std::vector<std::vector<uint32_t>> missing(signals.size());
    for (std::size_t k = 0; k < signals.size(); ++k) {
        labels.push_back("s" + std::to_string(k) + ".val");
        labels.push_back("s" + std::to_string(k) + ".miss");
    }
    for (std::size_t k = 0; k < signals.size(); ++k) {
        const auto& s = signals[k];
        const uint32_t item = s.single ? 4 : 8, length = static_cast<uint32_t>(s.name.size());
        signal_table.append(reinterpret_cast<const char*>(&item), 4);
        signal_table.append(reinterpret_cast<const char*>(&length), 4);
        signal_table += s.name;
        for (uint32_t i = 0; i < n; ++i)
            if (!s.signal.mask(i)) missing[k].push_back(i);
        if (s.single) {
            singles[k].resize(n);
            for (uint32_t i = 0; i < n; ++i) singles[k][i] = static_cast<float>(s.signal[i]);
            sections.push_back(section(labels[2 * k].c_str(), singles[k]));
        } else {
            sections.push_back({labels[2 * k].c_str(), s.signal.signal().data(), static_cast<uint64_t>(n) * 8});
        }
        sections.push_back(section(labels[2 * k + 1].c_str(), missing[k]));
    }
    if (!signals.empty()) sections.push_back({"signals", signal_table.data(), signal_table.size()});

    const auto put = [&out](const void* data, uint64_t size) {
        if (size > 0) out.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
    };
    const uint32_t count = static_cast<uint32_t>(sections.size()), reserved = 0;
    put(kMagic, 4);
    put(&kVersion, 4);
    put(&count, 4);
    put(&reserved, 4);
    uint64_t offset = kHeader + kEntry * sections.size();
    for (const auto& s : sections) {
        offset = aligned(offset);
        char name[kName] = {};
        std::memcpy(name, s.name, std::strlen(s.name));
        put(name, kName);
        put(&offset, 8);
        put(&s.size, 8);
        offset += s.size;
    }
    uint64_t position = kHeader + kEntry * sections.size();
    const char zeros[kAlign] = {};
    for (const auto& s : sections) {
        put(zeros, aligned(position) - position);
        put(s.data, s.size);
        position = aligned(position) + s.size;
    }
}

gsp::io::GraphData gsp::io::detail::readGsp(const std::string& bytes) {
    requireLittleEndian();
    if (bytes.size() < kHeader || std::memcmp(bytes.data(), kMagic, 4) != 0) malformed("not a .gsp file");
    if (scalar<uint32_t>(bytes, 4) != kVersion) malformed("unsupported version");
    const uint32_t count = scalar<uint32_t>(bytes, 8);
    if (count > (bytes.size() - kHeader) / kEntry) malformed("truncated section table");

    std::unordered_map<std::string, std::pair<uint64_t, uint64_t>> table;  // name -> offset, size
    for (uint32_t i = 0; i < count; ++i) {
        const std::size_t at = kHeader + kEntry * i;
        const std::string name = std::string(bytes.data() + at, kName).c_str();
        const auto offset = scalar<uint64_t>(bytes, at + kName);
        const auto size = scalar<uint64_t>(bytes, at + kName + 8);
        if (offset > bytes.size() || size > bytes.size() - offset) malformed("section '" + name + "' is out of the file");
        table[name] = {offset, size};
    }

    // a whole section as a vector of T, of exactly `length` items
    const auto load = [&](const char* name, auto item, uint64_t length) {
        using T = decltype(item);
        const auto found = table.find(name);
        if (found == table.end()) malformed(std::string("missing section ") + name);
        const auto [offset, size] = found->second;
        if (size % sizeof(T) != 0 || size / sizeof(T) != length) malformed(std::string("wrong size of section ") + name);
        std::vector<T> values(static_cast<std::size_t>(length));
        if (size > 0) std::memcpy(values.data(), bytes.data() + offset, static_cast<std::size_t>(size));
        return values;
    };

    const auto meta = load("meta", uint64_t{}, 2);
    if (meta[0] > UINT32_MAX) malformed("too many nodes");
    GraphData data;
    data.num_nodes = static_cast<uint32_t>(meta[0]);
    data.directed = meta[1] != 0;
    const uint64_t n = meta[0];

    const auto indptr = load("indptr", uint64_t{}, n + 1);
    const uint64_t nnz = indptr.back();
    const auto indices = load("indices", uint32_t{}, nnz);
    const auto weights = load("weights", double{}, nnz);
    if (indptr.front() != 0) malformed("indptr does not start at 0");
    for (uint64_t i = 0; i < n; ++i)
        if (indptr[i] > indptr[i + 1] || indptr[i + 1] > nnz) malformed("indptr is not increasing");
    data.edges.reserve(static_cast<std::size_t>(nnz));
    for (uint64_t i = 0; i < n; ++i)
        for (uint64_t k = indptr[i]; k < indptr[i + 1]; ++k) {
            if (indices[k] >= n) malformed("an edge end is out of range");
            data.edges.emplace_back(static_cast<uint32_t>(i), indices[k], weights[k]);
        }

    if (table.count("coords")) {
        const auto xyz = load("coords", double{}, n * 3);
        data.coords = Eigen::Map<const gsp::VertexGraph::CoordMat>(xyz.data(), static_cast<Eigen::Index>(n), 3);
    }
    if (table.count("name_ptr")) {
        const auto ptr = load("name_ptr", uint64_t{}, n + 1);
        const auto chars = load("name_data", char{}, ptr.back());
        for (uint64_t i = 0; i < n; ++i) {
            if (ptr[i] > ptr[i + 1] || ptr[i + 1] > ptr.back()) malformed("name_ptr is not increasing");
            data.names.emplace_back(chars.data() + ptr[i], chars.data() + ptr[i + 1]);
        }
    }
    if (const auto found = table.find("signals"); found != table.end()) {
        const auto [offset, size] = found->second;
        const auto info = load("signals", char{}, size);
        std::size_t at = 0;
        for (std::size_t k = 0; at < info.size(); ++k) {
            uint32_t item = 0, length = 0;
            if (info.size() - at < 8) malformed("truncated signal table");
            std::memcpy(&item, info.data() + at, 4);
            std::memcpy(&length, info.data() + at + 4, 4);
            at += 8;
            if (length > info.size() - at || (item != 4 && item != 8)) malformed("bad signal table");
            const std::string name(info.data() + at, length);
            at += length;
            const std::string prefix = "s" + std::to_string(k);
            typename gsp::Signal<double>::VectorT vector(static_cast<Eigen::Index>(n));
            if (item == 4) {
                const auto v = load((prefix + ".val").c_str(), float{}, n);
                for (uint64_t i = 0; i < n; ++i) vector(static_cast<Eigen::Index>(i)) = v[i];
            } else {
                const auto v = load((prefix + ".val").c_str(), double{}, n);
                for (uint64_t i = 0; i < n; ++i) vector(static_cast<Eigen::Index>(i)) = v[i];
            }
            gsp::Signal<double> signal(vector);
            const auto entry = table.find(prefix + ".miss");
            if (entry == table.end()) malformed("missing mask of a signal");
            for (const uint32_t i : load((prefix + ".miss").c_str(), uint32_t{}, entry->second.second / 4)) {
                if (i >= n) malformed("a masked node is out of range");
                signal.setMask(i, false);
            }
            data.signals.push_back({name, std::move(signal), item == 4});
        }
    }
    return data;
}
