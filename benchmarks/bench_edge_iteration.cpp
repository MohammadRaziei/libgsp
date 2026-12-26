// Benchmark of edge iteration and write-through on a graph.
//   bench_edge_iteration <sparse|dense> <n> [degree=4]
// Prints: mode n edges | const_iter_ms | write_iter_ms (one write per edge through the EdgeRef)
#include "libgsp/Graph.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

template <class G>
void run(int n, int degree) {
    G g(n);
    g.setDirected(false);
    std::vector<gsp::Edge> edges;
    for (int i = 0; i < n; ++i)
        for (int k = 1; k <= degree; ++k) edges.emplace_back(i, (i + k) % n, 1.0 + k);
    g.setEdges(edges, false);

    auto now = [] { return std::chrono::steady_clock::now(); };
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };

    double sum = 0.0;
    size_t count = 0;
    const auto& cg = g;
    auto t0 = now();
    { auto gen = cg.iterEdges(); while (auto e = gen.next()) { sum += e->weight(); ++count; } }
    auto t1 = now();
    { auto gen = g.iterEdges(); while (auto e = gen.next()) { *e = e->weight() * 2.0; } }
    auto t2 = now();
    std::printf("n=%d edges=%zu | const_iter %.1f ms | write_iter %.1f ms | check %.0f\n", n, count, ms(t0, t1), ms(t1, t2), sum);
}

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: %s <sparse|dense> <n> [degree]\n", argv[0]); return 2; }
    const int n = std::atoi(argv[2]);
    const int degree = argc > 3 ? std::atoi(argv[3]) : 4;
    if (std::strcmp(argv[1], "dense") == 0) run<gsp::DenseGraph>(n, degree);
    else run<gsp::SparseGraph>(n, degree);
}
