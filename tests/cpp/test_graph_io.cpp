#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <thread>
#include <stdexcept>

#include "conftest.hpp"
#include "libgsp/EdgeGraph.h"
#include "libgsp/Graph.h"
#include "libgsp/SignalSet.h"
#include "libgsp/io/GraphIO.h"
#include "libgsp/iterators/EdgeGenerator.h"

namespace fs = std::filesystem;

namespace {

fs::path temp(const char* name) { return fs::temp_directory_path() / name; }

bool sameEdges(const gsp::BaseGraph& a, const gsp::BaseGraph& b) {
    const auto x = a.edges(), y = b.edges();
    if (x.size() != y.size()) return false;
    for (std::size_t i = 0; i < x.size(); ++i)
        if (x[i].source() != y[i].source() || x[i].target() != y[i].target() || x[i].weight() != y[i].weight()) return false;
    return true;
}

bool roundTrip(const char* file, bool directed) {
    gsp::SparseGraph g(4);  // node 3 has no edge
    g.setEdges({{0, 1, 0.1}, {1, 2, 1.0 / 3}, {2, 2, -5e-300}}, directed);
    g.setNames({"a", "<b & \"c\">", "  ", ""});
    g.setCoord(1, 1.5, -2.0, 1.0 / 7);
    gsp::io::save(g, temp(file));
    const auto h = gsp::io::load<gsp::SparseGraph>(temp(file));
    const bool same = h.numNodes() == 4 && h.isDirected() == directed && sameEdges(g, h) && h.names() == g.names() &&
                      h.coords() == g.coords();
    fs::remove(temp(file));
    return same;
}

template <class F>
bool throwsInvalid(F f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

}  // namespace

UTEST(GraphIO, GraphmlRoundTrip) {
    ASSERT_TRUE(roundTrip("gsp_io.graphml", true));
    ASSERT_TRUE(roundTrip("gsp_io.graphml", false));
}

UTEST(GraphIO, GspRoundTrip) {
    ASSERT_TRUE(roundTrip("gsp_io.gsp", true));
    ASSERT_TRUE(roundTrip("gsp_io.gsp", false));
}

UTEST(GraphIO, OtherGraphKinds) {
    gsp::EdgeGraph g(3);
    g.setEdges({{0, 1, 2.0}, {1, 2, 3.0}}, false);
    gsp::io::save(g, temp("gsp_kinds.gsp"));
    ASSERT_TRUE(sameEdges(g, gsp::io::load<gsp::EdgeGraph>(temp("gsp_kinds.gsp"))));
    ASSERT_EQ(gsp::io::load<gsp::DenseGraph>(temp("gsp_kinds.gsp")).weights()(2, 1), 3.0);
    fs::remove(temp("gsp_kinds.gsp"));
}

UTEST(GraphIO, ForeignGraphml) {
    std::ofstream(temp("gsp_foreign.graphml")) << "<graphml><graph edgedefault='undirected'>"
                                                  "<node id='u'/><node id='v'/><edge source='u' target='v'/></graph></graphml>";
    const auto data = gsp::io::read(temp("gsp_foreign.graphml"));
    ASSERT_FALSE(data.directed);
    ASSERT_EQ(data.names[1], std::string("v"));
    ASSERT_EQ(data.edges[0].weight(), 1.0);
    fs::remove(temp("gsp_foreign.graphml"));
}

UTEST(GraphIO, BadInput) {
    gsp::SparseGraph g(2);
    g.setEdges({{0, 1, 1.0}}, true);
    ASSERT_TRUE(throwsInvalid([&] { gsp::io::save(g, temp("gsp_bad.txt")); }));
    gsp::io::save(g, temp("gsp_bad.gsp"));
    fs::resize_file(temp("gsp_bad.gsp"), fs::file_size(temp("gsp_bad.gsp")) - 4);
    ASSERT_TRUE(throwsInvalid([&] { gsp::io::read(temp("gsp_bad.gsp")); }));
    fs::remove(temp("gsp_bad.gsp"));
}

UTEST(GraphIO, Signals) {
    gsp::SparseGraph g(3);
    gsp::Signal<double> x({1.0, 2.0, 1.0 / 3}), y({4.0, 5.0, 6.0});
    x.setMask(1, false);  // the value behind the mask stays in the signal
    for (const char* file : {"gsp_sig.gsp", "gsp_sig.graphml"}) {
        const bool binary = std::string(file).find(".gsp") != std::string::npos;
        gsp::io::save(g, temp(file), {x, y});
        const auto set = gsp::io::loadSignals(temp(file));
        ASSERT_EQ(set.size(), std::size_t(2));
        ASSERT_EQ(set.name(1), std::string("s1"));
        ASSERT_FALSE(set[0].mask(1));
        ASSERT_EQ(set["s0"][1], binary ? 2.0 : 0.0);
        ASSERT_EQ(set["s0"][2], 1.0 / 3);
        gsp::io::save(g, temp(file), {{"noisy", x}, {"clean", y}});
        ASSERT_EQ(gsp::io::loadSignals<float>(temp(file))["clean"][2], 6.0f);
        gsp::io::save(g, temp(file), gsp::SignalSet<float>{x.astype<float>()});
        ASSERT_TRUE(gsp::io::read(temp(file)).signals[0].single);
        fs::remove(temp(file));
    }
}

UTEST(GraphIO, SignalSizeMustMatch) {
    gsp::SparseGraph g(3);
    ASSERT_TRUE(throwsInvalid([&] { gsp::io::save(g, temp("gsp_sig_bad.gsp"), {gsp::Signal<double>({1.0})}); }));
}

UTEST(GraphIO, SignalsWithoutGraph) {
    const gsp::Signal<double> x({1.0, 2.0}), y({3.0, 4.0});
    gsp::io::saveSignals(temp("gsp_only.gsp"), {x, y});
    ASSERT_EQ(gsp::io::loadSignals(temp("gsp_only.gsp"))["s1"][1], 4.0);
    ASSERT_TRUE(throwsInvalid([] { gsp::io::read(temp("gsp_only.gsp")); }));
    gsp::io::saveSignals(temp("gsp_only.gsp"), gsp::SignalSet<double>{});
    ASSERT_TRUE(gsp::io::loadSignals(temp("gsp_only.gsp")).empty());
    fs::remove(temp("gsp_only.gsp"));
}

// the direct load of a SparseGraph gives the matrix that setEdges gives
UTEST(GraphIO, SparseDirectLoad) {
    for (const bool directed : {true, false}) {
        gsp::SparseGraph g(50);
        std::vector<gsp::Edge> edges;
        for (uint32_t i = 0; i < 50; ++i) {
            edges.emplace_back(i, (i * 7 + 3) % 50, 1.0 + i);
            if (i % 5 == 0) edges.emplace_back(i, i, 0.5);
        }
        if (directed) g.setEdges(edges, true);
        else g.setEdges({{4, 1, 2.0}, {0, 3, 1.0}, {3, 2, 5.0}, {2, 2, 4.0}, {49, 0, 7.0}}, false);
        gsp::io::save(g, temp("gsp_direct.gsp"));
        const auto h = gsp::io::load<gsp::SparseGraph>(temp("gsp_direct.gsp"));
        ASSERT_EQ(h.isDirected(), directed);
        ASSERT_EQ(h.weights().nonZeros(), g.weights().nonZeros());
        ASSERT_EQ((h.weights() - g.weights()).norm(), 0.0);
        fs::remove(temp("gsp_direct.gsp"));
    }
}

// Damaged files are refused with an exception (or still read as some graph): never a crash
UTEST(GraphIO, DamagedFiles) {
    gsp::SparseGraph g(6);
    g.setEdges({{0, 1, 2.0}, {1, 2, 3.0}, {5, 5, 1.0}}, false);
    g.setNames({"a", "b", "c", "d", "e", "f"});
    g.setCoord(1, 1.0, 2.0, 3.0);
    const gsp::Signal<double> x({1.0, 2.0, 3.0, 4.0, 5.0, 6.0});
    std::mt19937 random(7);
    for (const char* file : {"gsp_fuzz.gsp", "gsp_fuzz.graphml"}) {
        const auto path = temp(file);
        gsp::io::save(g, path, {x});
        std::ifstream in(path, std::ios::binary);
        const std::string good{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
        in.close();
        for (int round = 0; round < 1500; ++round) {
            std::string bad = good;
            if (round % 5 == 0) bad.resize(random() % bad.size());
            for (uint32_t k = 0, flips = 1 + random() % 4; k < flips && !bad.empty(); ++k)
                // half of the changes hit the header and the section table
                bad[random() % (round % 2 ? std::min<std::size_t>(bad.size(), 400) : bad.size())] =
                    static_cast<char>(random() % 2 ? random() : 0xFF);
            std::ofstream(path, std::ios::binary | std::ios::trunc) << bad;
            try {
                gsp::io::load<gsp::SparseGraph>(path);
                gsp::io::load<gsp::DenseGraph>(path);
                gsp::io::loadSignals(path);
            } catch (const std::invalid_argument&) {
            } catch (const std::out_of_range&) {
            }
        }
        fs::remove(path);
    }
}

UTEST(GraphIO, ConcurrentWriters) {
    gsp::SparseGraph g(2000);
    std::vector<gsp::Edge> edges;
    for (uint32_t i = 0; i + 1 < 2000; ++i) edges.emplace_back(i, i + 1, 1.0);
    g.setEdges(edges, true);
    const auto path = temp("gsp_concurrent.gsp");
    std::vector<std::thread> writers;
    for (int t = 0; t < 4; ++t)
        writers.emplace_back([&] {
            for (int k = 0; k < 20; ++k) try {
                    gsp::io::save(g, path);
                } catch (const std::runtime_error&) {  // Windows may refuse to replace a file in use
                }
        });
    for (auto& w : writers) w.join();
    ASSERT_EQ(gsp::io::load<gsp::SparseGraph>(path).weights().nonZeros(), g.weights().nonZeros());
    fs::remove(path);
}
