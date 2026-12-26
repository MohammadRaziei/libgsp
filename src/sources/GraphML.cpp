// GraphML: written as a stream, read with pugixml. Numbers use '.' whatever the C locale is.

#include <algorithm>
#include <clocale>
#include <cstdio>
#include <cstdlib>
#include <ostream>
#include <stdexcept>
#include <unordered_map>

#include <pugixml.hpp>

#include "GraphIODetail.h"
#include "libgsp/iterators/EdgeGenerator.h"

namespace {

std::string number(double value) {
    char buffer[40];
    std::snprintf(buffer, sizeof buffer, "%.17g", value);
    std::string text = buffer;
    std::replace(text.begin(), text.end(), *std::localeconv()->decimal_point, '.');
    return text;
}

double parseNumber(std::string text) {
    std::replace(text.begin(), text.end(), '.', *std::localeconv()->decimal_point);
    char* end = nullptr;
    const double value = std::strtod(text.c_str(), &end);
    if (end == text.c_str() || text.find_first_not_of(" \t\r\n", end - text.c_str()) != std::string::npos)
        throw std::invalid_argument("GraphML: not a number: '" + text + "'");
    return value;
}

std::string escape(const std::string& text) {
    std::string out;
    out.reserve(text.size());
    for (const char c : text) {
        if (c == '&') out += "&amp;";
        else if (c == '<') out += "&lt;";
        else if (c == '>') out += "&gt;";
        else if (c == '"') out += "&quot;";
        else if (c == '\r') out += "&#13;";
        else if (static_cast<unsigned char>(c) < 0x20 && c != '\t' && c != '\n')
            throw std::invalid_argument("GraphML: a node name has a control character that XML cannot hold");
        else out += c;
    }
    return out;
}

}  // namespace

void gsp::io::detail::writeGraphml(std::ostream& out, const gsp::BaseGraph& graph, const std::vector<StoredSignal>& signals) {
    const uint32_t n = graph.numNodes();
    const bool has_names = !graph.names().empty();
    const bool has_coords = n > 0 && graph.coords().rows() == static_cast<Eigen::Index>(n);
    const std::string prefix = "n";
    const auto id = [&prefix](uint32_t i) { return prefix + std::to_string(i); };

    out << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<graphml xmlns=\"http://graphml.graphdrawing.org/xmlns\">\n";
    if (has_names) out << "  <key id=\"name\" for=\"node\" attr.name=\"name\" attr.type=\"string\"/>\n";
    if (has_coords)
        for (const char* axis : {"x", "y", "z"})
            out << "  <key id=\"" << axis << "\" for=\"node\" attr.name=\"" << axis << "\" attr.type=\"double\"/>\n";
    for (std::size_t k = 0; k < signals.size(); ++k) {
        const std::string& name = signals[k].name;
        if (name == "name" || name == "x" || name == "y" || name == "z")
            throw std::invalid_argument("GraphML: '" + name + "' is taken by the node data, rename the signal");
        out << "  <key id=\"s" << k << "\" for=\"node\" attr.name=\"" << escape(name) << "\" attr.type=\""
            << (signals[k].single ? "float" : "double") << "\"/>\n";
    }
    out << "  <key id=\"weight\" for=\"edge\" attr.name=\"weight\" attr.type=\"double\"/>\n";
    out << "  <graph edgedefault=\"" << (graph.isDirected() ? "directed" : "undirected") << "\">\n";

    for (uint32_t i = 0; i < n; ++i) {
        if (!has_names && !has_coords && signals.empty()) {
            out << "    <node id=\"" << id(i) << "\"/>\n";
            continue;
        }
        out << "    <node id=\"" << id(i) << "\">";
        if (has_names) out << "<data key=\"name\">" << escape(graph.names()[i]) << "</data>";
        if (has_coords)
            for (int axis = 0; axis < 3; ++axis)
                out << "<data key=\"" << "xyz"[axis] << "\">" << number(graph.coords()(i, axis)) << "</data>";
        for (std::size_t k = 0; k < signals.size(); ++k)
            if (signals[k].signal.mask(i))
                out << "<data key=\"s" << k << "\">" << number(signals[k].signal[i]) << "</data>";
        out << "</node>\n";
    }
    auto edges = graph.iterEdges();
    while (const auto e = edges.next())
        out << "    <edge source=\"" << id(e->source()) << "\" target=\"" << id(e->target()) << "\"><data key=\"weight\">"
            << number(e->weight()) << "</data></edge>\n";
    out << "  </graph>\n</graphml>\n";
}

gsp::io::GraphData gsp::io::detail::readGraphml(const std::string& bytes) {
    pugi::xml_document document;
    const auto result = document.load_buffer(bytes.data(), bytes.size(), pugi::parse_default | pugi::parse_ws_pcdata_single);
    if (!result) throw std::invalid_argument(std::string("GraphML: ") + result.description());
    const auto root = document.child("graphml");
    const auto graph = root.child("graph");
    if (!graph) throw std::invalid_argument("GraphML: no <graph> element");

    // key id -> attribute name, separately for nodes and edges
    std::unordered_map<std::string, std::string> node_keys, edge_keys;
    double default_weight = 1.0;
    // numeric node attributes other than the coordinates are signals, in the order of their keys
    std::vector<std::string> signal_keys, signal_names;
    std::vector<bool> signal_single;
    for (const auto key : root.children("key")) {
        const std::string target = key.attribute("for").as_string("all");
        const std::string id = key.attribute("id").value();
        const std::string name = key.attribute("attr.name").value();
        if (target == "node" || target == "all") node_keys[id] = name;
        const std::string type = key.attribute("attr.type").value();
        if (target == "node" && name != "x" && name != "y" && name != "z" && name != "name" &&
            (type == "float" || type == "double" || type == "int" || type == "long")) {
            signal_keys.push_back(id);
            signal_names.push_back(name);
            signal_single.push_back(type == "float");
        }
        if (target == "edge" || target == "all") {
            edge_keys[id] = name;
            if (name == "weight" && key.child("default")) default_weight = parseNumber(key.child_value("default"));
        }
    }

    GraphData data;
    const std::string edge_default = graph.attribute("edgedefault").as_string("directed");
    data.directed = edge_default != "undirected";

    std::unordered_map<std::string, uint32_t> index;
    std::vector<std::string> ids, names;
    std::vector<double> xyz;
    bool has_names = false, has_coords = false, own_ids = true;
    std::vector<std::unordered_map<uint32_t, double>> values(signal_keys.size());
    for (const auto node : graph.children("node")) {
        const std::string id = node.attribute("id").value();
        if (!index.emplace(id, data.num_nodes).second) throw std::invalid_argument("GraphML: duplicate node id " + id);
        own_ids = own_ids && id == "n" + std::to_string(data.num_nodes);
        std::string name = id;
        double coord[3] = {0.0, 0.0, 0.0};
        for (const auto item : node.children("data")) {
            const std::string key = item.attribute("key").value();
            const std::string attribute = node_keys[key];
            for (std::size_t k = 0; k < signal_keys.size(); ++k)
                if (signal_keys[k] == key) values[k][data.num_nodes] = parseNumber(item.child_value());
            if (attribute == "name") {
                name = item.child_value();
                has_names = true;
            } else if (attribute == "x" || attribute == "y" || attribute == "z") {
                coord[attribute[0] - 'x'] = parseNumber(item.child_value());
                has_coords = true;
            }
        }
        ids.push_back(id);
        names.push_back(std::move(name));
        xyz.insert(xyz.end(), coord, coord + 3);
        ++data.num_nodes;
    }
    // files of other tools use the node id as the label
    if (has_names || !own_ids) data.names = std::move(names);
    if (has_coords)
        data.coords = Eigen::Map<const gsp::VertexGraph::CoordMat>(xyz.data(), data.num_nodes, 3);

    for (std::size_t k = 0; k < signal_keys.size(); ++k) {
        gsp::Signal<double> signal(static_cast<int>(data.num_nodes));
        for (uint32_t i = 0; i < data.num_nodes; ++i) {
            const auto found = values[k].find(i);
            if (found == values[k].end()) signal.setMask(i, false);
            else signal[i] = found->second;
        }
        data.signals.push_back({signal_names[k], std::move(signal), signal_single[k]});
    }

    for (const auto edge : graph.children("edge")) {
        const auto source = index.find(edge.attribute("source").value());
        const auto target = index.find(edge.attribute("target").value());
        if (source == index.end() || target == index.end()) throw std::invalid_argument("GraphML: an edge names an unknown node");
        if (edge.attribute("directed") && edge.attribute("directed").as_bool() != data.directed)
            throw std::invalid_argument("GraphML: mixed directed and undirected edges are not supported");
        double weight = default_weight;
        for (const auto item : edge.children("data"))
            if (edge_keys[item.attribute("key").value()] == "weight") weight = parseNumber(item.child_value());
        data.edges.emplace_back(source->second, target->second, weight);
    }
    return data;
}
