// Benchmark of gsp::GraphLearner on uniform random points in the unit square.
//   bench_learn_graph <dense|knn> <n> [k=4] [max_iterations=200] [knn=2k]
// Prints one line: mode n k knn iterations seconds(solver) seconds(total) avg_degree
// Run under `/usr/bin/time -v` for peak memory. The iteration count is capped so runs are
// comparable across implementations; use a large cap and the default tolerance to time a full solve.
#include "libgsp/learning/GraphLearner.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: %s <dense|knn> <n> [k] [max_iterations] [knn]\n", argv[0]); return 2; }
    const bool dense = std::strcmp(argv[1], "dense") == 0;
    const int n = std::atoi(argv[2]);
    const int k = argc > 3 ? std::atoi(argv[3]) : 4;
    const int maxit = argc > 4 ? std::atoi(argv[4]) : 200;
    const int knn = dense ? 0 : (argc > 5 ? std::atoi(argv[5]) : 2 * k);

    std::mt19937 rng(1);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    Eigen::MatrixXd X(n, 2);
    for (int i = 0; i < n; ++i) { X(i, 0) = u(rng); X(i, 1) = u(rng); }

    gsp::GraphLearner learner;
    learner.setK(k).setKnn(knn).setMaxIterations(maxit).setTolerance(1e-5);

    gsp::LearnGraphInfo info;
    const auto t0 = std::chrono::steady_clock::now();
    const auto g = learner.learn(X, &info);
    const double total = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("%s n=%d k=%d knn=%d iterations=%d solver_s=%.3f total_s=%.3f avg_degree=%.3f nodes=%zu\n",
                argv[1], n, k, knn, info.iterations, info.seconds, total, info.average_degree, static_cast<size_t>(g.numNodes()));
    return 0;
}
