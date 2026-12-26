// Benchmark of saving and loading a graph.
//   bench_graph_io [n=200000] [degree=10]
// Prints per format: file size, save time, load time into a SparseGraph.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>

#include "libgsp/Graph.h"
#include "libgsp/io/GraphIO.h"

int main(int argc, char** argv) {
    const int n = argc > 1 ? std::atoi(argv[1]) : 200000;
    const int degree = argc > 2 ? std::atoi(argv[2]) : 10;

    gsp::SparseGraph g(n, true);
    std::vector<gsp::Edge> edges;
    for (int i = 0; i < n; ++i)
        for (int k = 1; k <= degree; ++k) edges.emplace_back(i, (i + k * 7919) % n, 1.0 / (i + k));
    g.setEdges(edges, true);

    auto now = [] { return std::chrono::steady_clock::now(); };
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };

    for (const char* name : {"bench_graph_io.gsp", "bench_graph_io.graphml"}) {
        const auto path = std::filesystem::temp_directory_path() / name;
        const auto t0 = now();
        gsp::io::save(g, path);
        const auto t1 = now();
        const auto loaded = gsp::io::load<gsp::SparseGraph>(path);
        const auto t2 = now();
        const bool same = (loaded.weights() - g.weights()).norm() == 0.0;
        std::printf("%-24s n=%d nnz=%zu | %.1f MB | save %.0f ms | load %.0f ms | %s\n", name, n,
                    static_cast<std::size_t>(g.weights().nonZeros()), std::filesystem::file_size(path) / 1e6, ms(t0, t1),
                    ms(t1, t2), same ? "ok" : "MISMATCH");
        std::filesystem::remove(path);
        if (!same) return 1;
    }
    return 0;
}
