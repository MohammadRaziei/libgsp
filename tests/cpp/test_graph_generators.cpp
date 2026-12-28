#include "conftest.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <set>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "libgsp/graphs/Generators.h"

namespace {

namespace gg = gsp::graphs;

// Dense copy of the weight matrix, whatever the storage of the graph is.
template <class Graph>
Eigen::MatrixXd denseWeights(const Graph& g) {
    return Eigen::MatrixXd(g.weights());
}

// Number of undirected edges (nonzero entries above the diagonal).
Eigen::Index countEdges(const Eigen::MatrixXd& w) {
    Eigen::Index m = 0;
    for (Eigen::Index i = 0; i < w.rows(); ++i)
        for (Eigen::Index j = i + 1; j < w.cols(); ++j) m += (w(i, j) != 0.0);
    return m;
}

// Number of neighbours of every node.
std::vector<int> degreesOf(const Eigen::MatrixXd& w) {
    std::vector<int> d(w.rows(), 0);
    for (Eigen::Index i = 0; i < w.rows(); ++i)
        for (Eigen::Index j = 0; j < w.cols(); ++j) d[i] += (w(i, j) != 0.0);
    return d;
}

bool isSimpleUndirected(const Eigen::MatrixXd& w) {
    return w.isApprox(w.transpose(), 0.0) && w.diagonal().isZero(0.0) && (w.array() >= 0.0).all();
}

// Number of nodes reachable from `start`, and the largest distance to any of them (breadth-first search).
std::pair<int, int> reachFrom(const Eigen::MatrixXd& w, int start) {
    std::vector<int> dist(w.rows(), -1);
    std::vector<int> queue{start};
    dist[start] = 0;
    int farthest = 0;
    for (std::size_t head = 0; head < queue.size(); ++head) {
        const int u = queue[head];
        for (int v = 0; v < w.cols(); ++v) {
            if (w(u, v) != 0.0 && dist[v] < 0) {
                dist[v] = dist[u] + 1;
                farthest = std::max(farthest, dist[v]);
                queue.push_back(v);
            }
        }
    }
    return {static_cast<int>(queue.size()), farthest};
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
// Deterministic families
// ---------------------------------------------------------------------------------------------------------------

template <class TypeParam>
static void GraphGeneratorsTest_Complete(int* utest_result) {
    auto g = gg::Complete(6).build<gsp::Graph<TypeParam>>();
    const Eigen::MatrixXd w = denseWeights(g);
    EXPECT_EQ(g.numNodes(), 6u);
    EXPECT_FALSE(g.isDirected());
    EXPECT_TRUE(isSimpleUndirected(w));
    EXPECT_EQ(countEdges(w), 15);
    for (int d : degreesOf(w)) EXPECT_EQ(d, 5);
}
UTEST(GraphGeneratorsTest, Complete_sparsematrix) { GraphGeneratorsTest_Complete<gsp::sparsematrix>(utest_result); }
UTEST(GraphGeneratorsTest, Complete_densematrix) { GraphGeneratorsTest_Complete<gsp::densematrix>(utest_result); }

template <class TypeParam>
static void GraphGeneratorsTest_Path(int* utest_result) {
    auto g = gg::Path(6).build<gsp::Graph<TypeParam>>();
    const Eigen::MatrixXd w = denseWeights(g);
    EXPECT_TRUE(isSimpleUndirected(w));
    EXPECT_EQ(countEdges(w), 5);
    EXPECT_EQ(degreesOf(w), (std::vector<int>{1, 2, 2, 2, 2, 1}));
    EXPECT_NEAR(g.coord(4).x(), 4.0, ulps(4.0));
    EXPECT_NEAR(g.coord(4).y(), 0.0, ulps(0.0));
}
UTEST(GraphGeneratorsTest, Path_sparsematrix) { GraphGeneratorsTest_Path<gsp::sparsematrix>(utest_result); }
UTEST(GraphGeneratorsTest, Path_densematrix) { GraphGeneratorsTest_Path<gsp::densematrix>(utest_result); }

template <class TypeParam>
static void GraphGeneratorsTest_Ring(int* utest_result) {
    auto g = gg::Ring(8).build<gsp::Graph<TypeParam>>();
    Eigen::MatrixXd w = denseWeights(g);
    EXPECT_TRUE(isSimpleUndirected(w));
    EXPECT_EQ(countEdges(w), 8);
    for (int d : degreesOf(w)) EXPECT_EQ(d, 2);
    EXPECT_NEAR(w(0, 7), 1.0, ulps(1.0));

    // k neighbours on each side
    w = denseWeights(gg::Ring(10, 2).build<gsp::Graph<TypeParam>>());
    EXPECT_EQ(countEdges(w), 20);
    for (int d : degreesOf(w)) EXPECT_EQ(d, 4);

    // unit circle layout
    EXPECT_NEAR(g.coord(2).x(), 0.0, 1e-12);
    EXPECT_NEAR(g.coord(2).y(), 1.0, 1e-12);

    // too many neighbours collapse to the complete graph, never to duplicate edges
    w = denseWeights(gg::Ring(5, 10).build<gsp::Graph<TypeParam>>());
    EXPECT_EQ(countEdges(w), 10);
    EXPECT_NEAR(w.maxCoeff(), 1.0, ulps(1.0));
}
UTEST(GraphGeneratorsTest, Ring_sparsematrix) { GraphGeneratorsTest_Ring<gsp::sparsematrix>(utest_result); }
UTEST(GraphGeneratorsTest, Ring_densematrix) { GraphGeneratorsTest_Ring<gsp::densematrix>(utest_result); }

template <class TypeParam>
static void GraphGeneratorsTest_Star(int* utest_result) {
    auto g = gg::Star(7).build<gsp::Graph<TypeParam>>();
    const Eigen::MatrixXd w = denseWeights(g);
    EXPECT_EQ(countEdges(w), 6);
    const auto d = degreesOf(w);
    EXPECT_EQ(d[0], 6);
    for (std::size_t i = 1; i < d.size(); ++i) EXPECT_EQ(d[i], 1);
}
UTEST(GraphGeneratorsTest, Star_sparsematrix) { GraphGeneratorsTest_Star<gsp::sparsematrix>(utest_result); }
UTEST(GraphGeneratorsTest, Star_densematrix) { GraphGeneratorsTest_Star<gsp::densematrix>(utest_result); }

template <class TypeParam>
static void GraphGeneratorsTest_Grid2d(int* utest_result) {
    auto g = gg::Grid2d(3, 4).build<gsp::Graph<TypeParam>>();
    const Eigen::MatrixXd w = denseWeights(g);
    EXPECT_EQ(g.numNodes(), 12u);
    EXPECT_TRUE(isSimpleUndirected(w));
    EXPECT_EQ(countEdges(w), 3 * 3 + 2 * 4);

    const auto d = degreesOf(w);
    EXPECT_EQ(d[0], 2);          // corner
    EXPECT_EQ(d[1], 3);          // border
    EXPECT_EQ(d[1 * 4 + 1], 4);  // inside

    // node (r, c) is at index r * cols + c and at coordinates (c, r)
    EXPECT_NEAR(g.coord(2 * 4 + 3).x(), 3.0, ulps(3.0));
    EXPECT_NEAR(g.coord(2 * 4 + 3).y(), 2.0, ulps(2.0));
    EXPECT_NEAR(w(0, 1), 1.0, ulps(1.0));
    EXPECT_NEAR(w(0, 4), 1.0, ulps(1.0));
}
UTEST(GraphGeneratorsTest, Grid2d_sparsematrix) { GraphGeneratorsTest_Grid2d<gsp::sparsematrix>(utest_result); }
UTEST(GraphGeneratorsTest, Grid2d_densematrix) { GraphGeneratorsTest_Grid2d<gsp::densematrix>(utest_result); }

template <class TypeParam>
static void GraphGeneratorsTest_Torus(int* utest_result) {
    auto g = gg::Torus(3, 4).build<gsp::Graph<TypeParam>>();
    const Eigen::MatrixXd w = denseWeights(g);
    EXPECT_TRUE(isSimpleUndirected(w));
    EXPECT_EQ(countEdges(w), 24);
    for (int d : degreesOf(w)) EXPECT_EQ(d, 4);

    // degenerate sizes: no self loops and no double edges
    const Eigen::MatrixXd small = denseWeights(gg::Torus(2, 2).build<gsp::Graph<TypeParam>>());
    EXPECT_TRUE(isSimpleUndirected(small));
    EXPECT_EQ(countEdges(small), 4);
}
UTEST(GraphGeneratorsTest, Torus_sparsematrix) { GraphGeneratorsTest_Torus<gsp::sparsematrix>(utest_result); }
UTEST(GraphGeneratorsTest, Torus_densematrix) { GraphGeneratorsTest_Torus<gsp::densematrix>(utest_result); }

template <class TypeParam>
static void GraphGeneratorsTest_BalancedTree(int* utest_result) {
    auto g = gg::BalancedTree(2, 3).build<gsp::Graph<TypeParam>>();
    const Eigen::MatrixXd w = denseWeights(g);
    EXPECT_EQ(g.numNodes(), 15u);
    EXPECT_EQ(countEdges(w), 14);
    const auto d = degreesOf(w);
    EXPECT_EQ(d[0], 2);
    EXPECT_EQ(d[1], 3);
    EXPECT_EQ(d[14], 1);
    EXPECT_NEAR(w(0, 1), 1.0, ulps(1.0));
    EXPECT_NEAR(w(0, 2), 1.0, ulps(1.0));
    EXPECT_NEAR(w(2, 6), 1.0, ulps(1.0));

    EXPECT_EQ(gg::BalancedTree(3, 2).build<gsp::Graph<TypeParam>>().numNodes(), 13u);
    EXPECT_EQ(gg::BalancedTree(1, 4).build<gsp::Graph<TypeParam>>().numNodes(), 5u);  // a path
    EXPECT_EQ(gg::BalancedTree(2, 0).build<gsp::Graph<TypeParam>>().numNodes(), 1u);  // a single root
}
UTEST(GraphGeneratorsTest, BalancedTree_sparsematrix) { GraphGeneratorsTest_BalancedTree<gsp::sparsematrix>(utest_result); }
UTEST(GraphGeneratorsTest, BalancedTree_densematrix) { GraphGeneratorsTest_BalancedTree<gsp::densematrix>(utest_result); }

// ---------------------------------------------------------------------------------------------------------------
// Random models
// ---------------------------------------------------------------------------------------------------------------

template <class TypeParam>
static void GraphGeneratorsTest_ErdosRenyi(int* utest_result) {
    EXPECT_EQ(countEdges(denseWeights(gg::ErdosRenyi(30, 0.0).setSeed(1).build<gsp::Graph<TypeParam>>())), 0);
    EXPECT_EQ(countEdges(denseWeights(gg::ErdosRenyi(30, 1.0).setSeed(1).build<gsp::Graph<TypeParam>>())), 30 * 29 / 2);

    const std::uint32_t n = 400;
    const double p = 0.05;
    const Eigen::MatrixXd w = denseWeights(gg::ErdosRenyi(n, p).setSeed(11).build<gsp::Graph<TypeParam>>());
    EXPECT_TRUE(isSimpleUndirected(w));

    const double pairs = n * (n - 1) / 2.0;
    const double mean = pairs * p, sd = std::sqrt(pairs * p * (1 - p));
    EXPECT_NEAR(static_cast<double>(countEdges(w)), mean, 6 * sd);

    // reproducible for a seed, different for another one
    EXPECT_EQ(w, denseWeights(gg::ErdosRenyi(n, p).setSeed(11).build<gsp::Graph<TypeParam>>()));
    EXPECT_NE(w, denseWeights(gg::ErdosRenyi(n, p).setSeed(12).build<gsp::Graph<TypeParam>>()));
}
UTEST(GraphGeneratorsTest, ErdosRenyi_sparsematrix) { GraphGeneratorsTest_ErdosRenyi<gsp::sparsematrix>(utest_result); }
UTEST(GraphGeneratorsTest, ErdosRenyi_densematrix) { GraphGeneratorsTest_ErdosRenyi<gsp::densematrix>(utest_result); }

template <class TypeParam>
static void GraphGeneratorsTest_BarabasiAlbert(int* utest_result) {
    const std::uint32_t n = 100, m = 3;
    const Eigen::MatrixXd w = denseWeights(gg::BarabasiAlbert(n, m).setSeed(5).build<gsp::Graph<TypeParam>>());
    EXPECT_TRUE(isSimpleUndirected(w));
    EXPECT_EQ(countEdges(w), m + (n - m - 1) * m);  // initial star + m edges per new node
    for (int d : degreesOf(w)) EXPECT_GE(d, 1);
    EXPECT_EQ(w, denseWeights(gg::BarabasiAlbert(n, m).setSeed(5).build<gsp::Graph<TypeParam>>()));

    // the hubs are much larger than m: the degree distribution is heavy tailed
    const auto d = degreesOf(w);
    EXPECT_GT(*std::max_element(d.begin(), d.end()), static_cast<int>(2 * m));

    // attach = n - 1: only the initial star
    EXPECT_EQ(countEdges(denseWeights(gg::BarabasiAlbert(4, 3).build<gsp::Graph<TypeParam>>())), 3);
}
UTEST(GraphGeneratorsTest, BarabasiAlbert_sparsematrix) { GraphGeneratorsTest_BarabasiAlbert<gsp::sparsematrix>(utest_result); }
UTEST(GraphGeneratorsTest, BarabasiAlbert_densematrix) { GraphGeneratorsTest_BarabasiAlbert<gsp::densematrix>(utest_result); }

template <class TypeParam>
static void GraphGeneratorsTest_RandomRegular(int* utest_result) {
    for (std::uint32_t d : {0u, 1u, 3u, 4u}) {
        const Eigen::MatrixXd w = denseWeights(gg::RandomRegular(50, d).setSeed(3).build<gsp::Graph<TypeParam>>());
        EXPECT_TRUE_MSG(isSimpleUndirected(w), message("degree ", d).c_str());
        for (int deg : degreesOf(w)) EXPECT_EQ(deg, static_cast<int>(d));
    }

    // dense degrees are sampled through the complement
    for (std::uint32_t d : {7u, 9u, 11u}) {  // 11 = n - 1: the complete graph
        const Eigen::MatrixXd w = denseWeights(gg::RandomRegular(12, d).setSeed(8).build<gsp::Graph<TypeParam>>());
        EXPECT_TRUE_MSG(isSimpleUndirected(w), message("degree ", d).c_str());
        for (int deg : degreesOf(w)) EXPECT_EQ(deg, static_cast<int>(d));
    }

    EXPECT_EQ(denseWeights(gg::RandomRegular(40, 5).setSeed(9).build<gsp::Graph<TypeParam>>()), denseWeights(gg::RandomRegular(40, 5).setSeed(9).build<gsp::Graph<TypeParam>>()));
}
UTEST(GraphGeneratorsTest, RandomRegular_sparsematrix) { GraphGeneratorsTest_RandomRegular<gsp::sparsematrix>(utest_result); }
UTEST(GraphGeneratorsTest, RandomRegular_densematrix) { GraphGeneratorsTest_RandomRegular<gsp::densematrix>(utest_result); }

template <class TypeParam>
static void GraphGeneratorsTest_StochasticBlockModel(int* utest_result) {
    // two cliques
    Eigen::MatrixXd w = denseWeights(
        gg::StochasticBlockModel(std::vector<std::uint32_t>{30, 30}, 1.0, 0.0).build<gsp::Graph<TypeParam>>());
    EXPECT_EQ(countEdges(w), 2 * (30 * 29 / 2));
    for (int d : degreesOf(w)) EXPECT_EQ(d, 29);
    EXPECT_NEAR(w.block(0, 30, 30, 30).sum(), 0.0, ulps(0.0));

    // complete bipartite
    w = denseWeights(gg::StochasticBlockModel(std::vector<std::uint32_t>{20, 10}, 0.0, 1.0).build<gsp::Graph<TypeParam>>());
    EXPECT_EQ(countEdges(w), 200);
    EXPECT_NEAR(w.block(0, 0, 20, 20).sum(), 0.0, ulps(0.0));

    // balanced block sizes: 7 nodes in 3 blocks -> 3, 2, 2
    auto g = gg::StochasticBlockModel(7, 3, 1.0, 0.0).build<gsp::Graph<TypeParam>>();
    EXPECT_EQ(g.numNodes(), 7u);
    EXPECT_EQ(countEdges(denseWeights(g)), 3 + 1 + 1);

    // mixed probabilities: communities are denser inside than across
    w = denseWeights(gg::StochasticBlockModel(200, 2, 0.3, 0.02).setSeed(4).build<gsp::Graph<TypeParam>>());
    EXPECT_TRUE(isSimpleUndirected(w));
    const double inside = w.block(0, 0, 100, 100).sum() + w.block(100, 100, 100, 100).sum();
    const double across = 2 * w.block(0, 100, 100, 100).sum();
    EXPECT_GT(inside / (2 * 100.0 * 99.0), 5 * across / (2 * 100.0 * 100.0));
}
UTEST(GraphGeneratorsTest, StochasticBlockModel_sparsematrix) { GraphGeneratorsTest_StochasticBlockModel<gsp::sparsematrix>(utest_result); }
UTEST(GraphGeneratorsTest, StochasticBlockModel_densematrix) { GraphGeneratorsTest_StochasticBlockModel<gsp::densematrix>(utest_result); }

// ---------------------------------------------------------------------------------------------------------------
// Point clouds
// ---------------------------------------------------------------------------------------------------------------

template <class TypeParam>
static void GraphGeneratorsTest_NearestNeighborsOnALine(int* utest_result) {
    Eigen::MatrixXd points(10, 1);
    for (int i = 0; i < 10; ++i) points(i, 0) = i;

    gg::NearestNeighbors generator(points);
    generator.setNeighbors(2).setWeighted(false);

    // either endpoint: the path plus {0, 2} and {7, 9}
    Eigen::MatrixXd w = denseWeights(generator.build<gsp::Graph<TypeParam>>());
    EXPECT_TRUE(isSimpleUndirected(w));
    EXPECT_EQ(countEdges(w), 9 + 2);
    EXPECT_NEAR(w(0, 2), 1.0, ulps(1.0));
    EXPECT_NEAR(w(7, 9), 1.0, ulps(1.0));

    // both endpoints: only the path survives
    generator.setMutual(true);
    w = denseWeights(generator.build<gsp::Graph<TypeParam>>());
    EXPECT_EQ(countEdges(w), 9);
    EXPECT_NEAR(w(0, 2), 0.0, ulps(0.0));

    // the points become the layout
    auto g = generator.build<gsp::Graph<TypeParam>>();
    EXPECT_NEAR(g.coord(6).x(), 6.0, ulps(6.0));
    EXPECT_NEAR(g.coord(6).y(), 0.0, ulps(0.0));
}
UTEST(GraphGeneratorsTest, NearestNeighborsOnALine_sparsematrix) { GraphGeneratorsTest_NearestNeighborsOnALine<gsp::sparsematrix>(utest_result); }
UTEST(GraphGeneratorsTest, NearestNeighborsOnALine_densematrix) { GraphGeneratorsTest_NearestNeighborsOnALine<gsp::densematrix>(utest_result); }

template <class TypeParam>
static void GraphGeneratorsTest_NearestNeighborsKernelWeights(int* utest_result) {
    Eigen::MatrixXd points(3, 1);
    points << 0.0, 1.0, 3.0;

    gg::NearestNeighbors generator(points);
    generator.setNeighbors(1).setSigma(2.0);
    const Eigen::MatrixXd w = denseWeights(generator.build<gsp::Graph<TypeParam>>());

    EXPECT_TRUE(isSimpleUndirected(w));
    EXPECT_NEAR(w(0, 1), std::exp(-1.0 / 8.0), 1e-12);  // exp(-d^2 / (2 sigma^2)), d = 1
    EXPECT_NEAR(w(1, 2), std::exp(-4.0 / 8.0), 1e-12);  // 2 is closest to 1 (d = 2)
    EXPECT_NEAR(w(0, 2), 0.0, ulps(0.0));

    // k larger than the number of other points is clamped
    generator.setNeighbors(50);
    EXPECT_EQ(countEdges(denseWeights(generator.build<gsp::Graph<TypeParam>>())), 3);
}
UTEST(GraphGeneratorsTest, NearestNeighborsKernelWeights_sparsematrix) { GraphGeneratorsTest_NearestNeighborsKernelWeights<gsp::sparsematrix>(utest_result); }
UTEST(GraphGeneratorsTest, NearestNeighborsKernelWeights_densematrix) { GraphGeneratorsTest_NearestNeighborsKernelWeights<gsp::densematrix>(utest_result); }

template <class TypeParam>
static void GraphGeneratorsTest_NearestNeighborsDuplicatePoints(int* utest_result) {
    gg::NearestNeighbors generator(Eigen::MatrixXd::Zero(6, 2));  // all the same point
    generator.setNeighbors(2);
    const Eigen::MatrixXd w = denseWeights(generator.build<gsp::Graph<TypeParam>>());
    EXPECT_TRUE(isSimpleUndirected(w));
    for (int d : degreesOf(w)) EXPECT_GE(d, 2);
}
UTEST(GraphGeneratorsTest, NearestNeighborsDuplicatePoints_sparsematrix) { GraphGeneratorsTest_NearestNeighborsDuplicatePoints<gsp::sparsematrix>(utest_result); }
UTEST(GraphGeneratorsTest, NearestNeighborsDuplicatePoints_densematrix) { GraphGeneratorsTest_NearestNeighborsDuplicatePoints<gsp::densematrix>(utest_result); }

template <class TypeParam>
static void GraphGeneratorsTest_Sensor(int* utest_result) {
    auto g = gg::Sensor(64).setSeed(2).build<gsp::Graph<TypeParam>>();
    const Eigen::MatrixXd w = denseWeights(g);
    EXPECT_EQ(g.numNodes(), 64u);
    EXPECT_TRUE(isSimpleUndirected(w));
    EXPECT_GT(w.sum(), 0.0);
    EXPECT_LE(w.maxCoeff(), 1.0);
    for (int d : degreesOf(w)) EXPECT_GE(d, 6);

    for (std::uint32_t i = 0; i < 64; ++i) {
        EXPECT_GE(g.coord(i).x(), 0.0);
        EXPECT_LT(g.coord(i).x(), 1.0);
        EXPECT_GE(g.coord(i).y(), 0.0);
        EXPECT_LT(g.coord(i).y(), 1.0);
    }
    EXPECT_EQ(w, denseWeights(gg::Sensor(64).setSeed(2).build<gsp::Graph<TypeParam>>()));
    EXPECT_NE(w, denseWeights(gg::Sensor(64).setSeed(3).build<gsp::Graph<TypeParam>>()));
}
UTEST(GraphGeneratorsTest, Sensor_sparsematrix) { GraphGeneratorsTest_Sensor<gsp::sparsematrix>(utest_result); }
UTEST(GraphGeneratorsTest, Sensor_densematrix) { GraphGeneratorsTest_Sensor<gsp::densematrix>(utest_result); }

template <class TypeParam>
static void GraphGeneratorsTest_SwissRollTwoMoonsSphere(int* utest_result) {
    auto roll = gg::SwissRoll(150).setNoise(0.1).setSeed(1).build<gsp::Graph<TypeParam>>();
    EXPECT_EQ(roll.numNodes(), 150u);
    EXPECT_TRUE(isSimpleUndirected(denseWeights(roll)));

    auto moons = gg::TwoMoons(101).setSeed(1).build<gsp::Graph<TypeParam>>();
    EXPECT_EQ(moons.numNodes(), 101u);
    EXPECT_TRUE(isSimpleUndirected(denseWeights(moons)));

    // without noise the two moons are far enough apart for a 3-nearest-neighbour graph to keep them separate
    const Eigen::MatrixXd clean = denseWeights(gg::TwoMoons(200).setNoise(0.0).setNeighbors(3).setSeed(1).build<gsp::Graph<TypeParam>>());
    EXPECT_NEAR(clean.block(0, 100, 100, 100).sum(), 0.0, ulps(0.0));

    auto ball = gg::Sphere(120).setSeed(1).build<gsp::Graph<TypeParam>>();
    EXPECT_TRUE(isSimpleUndirected(denseWeights(ball)));
    for (std::uint32_t i = 0; i < ball.numNodes(); ++i) {
        const auto c = ball.coord(i);
        EXPECT_NEAR(std::sqrt(c.x() * c.x() + c.y() * c.y() + c.z() * c.z()), 1.0, 1e-12);
    }
}
UTEST(GraphGeneratorsTest, SwissRollTwoMoonsSphere_sparsematrix) { GraphGeneratorsTest_SwissRollTwoMoonsSphere<gsp::sparsematrix>(utest_result); }
UTEST(GraphGeneratorsTest, SwissRollTwoMoonsSphere_densematrix) { GraphGeneratorsTest_SwissRollTwoMoonsSphere<gsp::densematrix>(utest_result); }

// ---------------------------------------------------------------------------------------------------------------
// More deterministic families
// ---------------------------------------------------------------------------------------------------------------

template <class TypeParam>
static void GraphGeneratorsTest_Wheel(int* utest_result) {
    auto g = gg::Wheel(6).build<gsp::Graph<TypeParam>>();
    const Eigen::MatrixXd w = denseWeights(g);
    EXPECT_TRUE(isSimpleUndirected(w));
    EXPECT_EQ(countEdges(w), 10);  // 5 spokes + 5 rim edges
    const auto d = degreesOf(w);
    EXPECT_EQ(d[0], 5);
    for (std::size_t i = 1; i < d.size(); ++i) EXPECT_EQ(d[i], 3);
    EXPECT_NEAR(w(1, 5), 1.0, ulps(1.0));  // the rim closes

    EXPECT_EQ(countEdges(denseWeights(gg::Wheel(4).build<gsp::Graph<TypeParam>>())), 6);  // K4
    EXPECT_EQ(countEdges(denseWeights(gg::Wheel(3).build<gsp::Graph<TypeParam>>())), 3);  // a triangle
    EXPECT_EQ(countEdges(denseWeights(gg::Wheel(2).build<gsp::Graph<TypeParam>>())), 1);
    EXPECT_EQ(countEdges(denseWeights(gg::Wheel(1).build<gsp::Graph<TypeParam>>())), 0);
}
UTEST(GraphGeneratorsTest, Wheel_sparsematrix) { GraphGeneratorsTest_Wheel<gsp::sparsematrix>(utest_result); }
UTEST(GraphGeneratorsTest, Wheel_densematrix) { GraphGeneratorsTest_Wheel<gsp::densematrix>(utest_result); }

template <class TypeParam>
static void GraphGeneratorsTest_CompleteBipartite(int* utest_result) {
    auto g = gg::CompleteBipartite(3, 4).build<gsp::Graph<TypeParam>>();
    const Eigen::MatrixXd w = denseWeights(g);
    EXPECT_EQ(g.numNodes(), 7u);
    EXPECT_TRUE(isSimpleUndirected(w));
    EXPECT_EQ(countEdges(w), 12);
    const auto d = degreesOf(w);
    for (int i = 0; i < 3; ++i) EXPECT_EQ(d[i], 4);
    for (int i = 3; i < 7; ++i) EXPECT_EQ(d[i], 3);
    EXPECT_NEAR(w.block(0, 0, 3, 3).sum(), 0.0, ulps(0.0));
    EXPECT_NEAR(w.block(3, 3, 4, 4).sum(), 0.0, ulps(0.0));

    EXPECT_EQ(countEdges(denseWeights(gg::CompleteBipartite(0, 5).build<gsp::Graph<TypeParam>>())), 0);
}
UTEST(GraphGeneratorsTest, CompleteBipartite_sparsematrix) { GraphGeneratorsTest_CompleteBipartite<gsp::sparsematrix>(utest_result); }
UTEST(GraphGeneratorsTest, CompleteBipartite_densematrix) { GraphGeneratorsTest_CompleteBipartite<gsp::densematrix>(utest_result); }

namespace {
struct Custom : gg::GraphGenerator {
    gg::Topology t;
    explicit Custom(gg::Topology topology) : t(std::move(topology)) {}
    gg::Topology topology() const override { return t; }
};
}  // namespace

UTEST(GraphGeneratorsTest, CustomGenerator) {
    const auto g = Custom({3, {{2, 0, 0.5}, {1, 0, 1.0}, {0, 2, 0.5}}, {}}).clearLayout().build<gsp::DenseGraph>();
    const Eigen::MatrixXd w = denseWeights(g);
    EXPECT_TRUE(isSimpleUndirected(w));
    EXPECT_EQ(countEdges(w), 2);
    EXPECT_NEAR(w(0, 2), 0.5, ulps(0.5));
    EXPECT_EXCEPTION((void)(Custom({2, {{0, 2, 1.0}}, {}}).build()), std::invalid_argument);
    EXPECT_EXCEPTION((void)(Custom({2, {{1, 1, 1.0}}, {}}).build()), std::invalid_argument);
}

UTEST(GraphGeneratorsTest, FullyConnected) {
    const auto g = gg::FullyConnected({3, 4, 2}).build();
    const Eigen::MatrixXd w = denseWeights(g);
    EXPECT_EQ(g.numNodes(), 9u);
    EXPECT_TRUE(isSimpleUndirected(w));
    EXPECT_EQ(countEdges(w), 3 * 4 + 4 * 2);
    EXPECT_NEAR(w.block(0, 7, 3, 2).sum(), 0.0, ulps(0.0));  // no edge skips a layer
    EXPECT_EQ(countEdges(denseWeights(gg::FullyConnected({5}).build())), 0);
    EXPECT_EXCEPTION(gg::FullyConnected({}), std::invalid_argument);
}

template <class TypeParam>
static void GraphGeneratorsTest_Grid3d(int* utest_result) {
    auto g = gg::Grid3d(2, 3, 4).build<gsp::Graph<TypeParam>>();
    const Eigen::MatrixXd w = denseWeights(g);
    EXPECT_EQ(g.numNodes(), 24u);
    EXPECT_TRUE(isSimpleUndirected(w));
    EXPECT_EQ(countEdges(w), 18 + 16 + 12);  // along columns, rows, layers

    const auto d = degreesOf(w);
    EXPECT_EQ(d[0], 3);  // corner
    const int inside = (0 * 3 + 1) * 4 + 1;
    EXPECT_EQ(d[inside], 5);  // inner node of a layer, one layer neighbour

    // node (l, r, c) has index (l * rows + r) * cols + c and coordinates (c, r, l)
    const std::uint32_t id = (1 * 3 + 2) * 4 + 3;
    EXPECT_NEAR(g.coord(id).x(), 3.0, ulps(3.0));
    EXPECT_NEAR(g.coord(id).y(), 2.0, ulps(2.0));
    EXPECT_NEAR(g.coord(id).z(), 1.0, ulps(1.0));
    EXPECT_NEAR(w(0, 12), 1.0, ulps(1.0));  // layer neighbour
}
UTEST(GraphGeneratorsTest, Grid3d_sparsematrix) { GraphGeneratorsTest_Grid3d<gsp::sparsematrix>(utest_result); }
UTEST(GraphGeneratorsTest, Grid3d_densematrix) { GraphGeneratorsTest_Grid3d<gsp::densematrix>(utest_result); }

template <class TypeParam>
static void GraphGeneratorsTest_Hypercube(int* utest_result) {
    auto g = gg::Hypercube(4).build<gsp::Graph<TypeParam>>();
    const Eigen::MatrixXd w = denseWeights(g);
    EXPECT_EQ(g.numNodes(), 16u);
    EXPECT_TRUE(isSimpleUndirected(w));
    EXPECT_EQ(countEdges(w), 32);
    for (int d : degreesOf(w)) EXPECT_EQ(d, 4);
    EXPECT_NEAR(w(0b0101, 0b0111), 1.0, ulps(1.0));  // differ in one bit
    EXPECT_NEAR(w(0b0101, 0b0110), 0.0, ulps(0.0));  // differ in two bits

    EXPECT_EQ(gg::Hypercube(0).build<gsp::Graph<TypeParam>>().numNodes(), 1u);
    EXPECT_EQ(countEdges(denseWeights(gg::Hypercube(1).build<gsp::Graph<TypeParam>>())), 1);
    EXPECT_EQ(countEdges(denseWeights(gg::Hypercube(3).build<gsp::Graph<TypeParam>>())), 12);

    // all the layout positions are different
    std::set<std::pair<double, double>> positions;
    for (std::uint32_t i = 0; i < g.numNodes(); ++i) positions.insert({g.coord(i).x(), g.coord(i).y()});
    EXPECT_EQ(positions.size(), 16u);
}
UTEST(GraphGeneratorsTest, Hypercube_sparsematrix) { GraphGeneratorsTest_Hypercube<gsp::sparsematrix>(utest_result); }
UTEST(GraphGeneratorsTest, Hypercube_densematrix) { GraphGeneratorsTest_Hypercube<gsp::densematrix>(utest_result); }

template <class TypeParam>
static void GraphGeneratorsTest_RingOfCliques(int* utest_result) {
    auto g = gg::RingOfCliques(4, 5).build<gsp::Graph<TypeParam>>();
    const Eigen::MatrixXd w = denseWeights(g);
    EXPECT_EQ(g.numNodes(), 20u);
    EXPECT_TRUE(isSimpleUndirected(w));
    EXPECT_EQ(countEdges(w), 4 * 10 + 4);  // four K5 and four bridges
    const auto d = degreesOf(w);
    EXPECT_EQ(d[0], 5);   // first node of a clique: bridge to the previous one
    EXPECT_EQ(d[4], 5);   // last node: bridge to the next one
    EXPECT_EQ(d[2], 4);
    EXPECT_NEAR(w(4, 5), 1.0, ulps(1.0));    // clique 0 -> clique 1
    EXPECT_NEAR(w(19, 0), 1.0, ulps(1.0));   // the ring closes
    EXPECT_EQ(reachFrom(w, 0).first, 20);

    EXPECT_EQ(countEdges(denseWeights(gg::RingOfCliques(5, 1).build<gsp::Graph<TypeParam>>())), 5);   // a cycle
    EXPECT_EQ(countEdges(denseWeights(gg::RingOfCliques(1, 4).build<gsp::Graph<TypeParam>>())), 6);   // one K4
    EXPECT_EQ(countEdges(denseWeights(gg::RingOfCliques(2, 3).build<gsp::Graph<TypeParam>>())), 8);   // 3 + 3 + 2 bridges
}
UTEST(GraphGeneratorsTest, RingOfCliques_sparsematrix) { GraphGeneratorsTest_RingOfCliques<gsp::sparsematrix>(utest_result); }
UTEST(GraphGeneratorsTest, RingOfCliques_densematrix) { GraphGeneratorsTest_RingOfCliques<gsp::densematrix>(utest_result); }

template <class TypeParam>
static void GraphGeneratorsTest_Petersen(int* utest_result) {
    auto g = gg::Petersen().build<gsp::Graph<TypeParam>>();
    const Eigen::MatrixXd a = denseWeights(g);
    EXPECT_EQ(g.numNodes(), 10u);
    EXPECT_TRUE(isSimpleUndirected(a));
    EXPECT_EQ(countEdges(a), 15);
    for (int d : degreesOf(a)) EXPECT_EQ(d, 3);

    // strongly regular srg(10, 3, 0, 1): adjacent nodes have no common neighbour (girth 5),
    // non-adjacent ones exactly one (diameter 2)
    const Eigen::MatrixXd ones = Eigen::MatrixXd::Ones(10, 10), identity = Eigen::MatrixXd::Identity(10, 10);
    EXPECT_EQ(a * a, 3 * identity + (ones - identity - a));
    EXPECT_EQ(reachFrom(a, 0).second, 2);

    // outer pentagon 0..4, inner pentagram 5..9, spokes i - (i + 5)
    EXPECT_NEAR(a(0, 1), 1.0, ulps(1.0));
    EXPECT_NEAR(a(4, 0), 1.0, ulps(1.0));
    EXPECT_NEAR(a(2, 7), 1.0, ulps(1.0));
    EXPECT_NEAR(a(5, 7), 1.0, ulps(1.0));
    EXPECT_NEAR(a(5, 6), 0.0, ulps(0.0));
}
UTEST(GraphGeneratorsTest, Petersen_sparsematrix) { GraphGeneratorsTest_Petersen<gsp::sparsematrix>(utest_result); }
UTEST(GraphGeneratorsTest, Petersen_densematrix) { GraphGeneratorsTest_Petersen<gsp::densematrix>(utest_result); }

template <class TypeParam>
static void GraphGeneratorsTest_GeneralizedPetersen(int* utest_result) {
    EXPECT_EQ(denseWeights(gg::GeneralizedPetersen(5, 2).build<gsp::Graph<TypeParam>>()), denseWeights(gg::Petersen().build<gsp::Graph<TypeParam>>()));

    for (auto [n, k] : {std::pair<std::uint32_t, std::uint32_t>{6, 1}, {8, 3}, {7, 2}, {12, 5}}) {
        auto g = gg::GeneralizedPetersen(n, k).build<gsp::Graph<TypeParam>>();
        const Eigen::MatrixXd w = denseWeights(g);
        EXPECT_EQ_MSG(g.numNodes(), 2 * n, message(n, ",", k).c_str());
        EXPECT_TRUE_MSG(isSimpleUndirected(w), message(n, ",", k).c_str());
        EXPECT_EQ_MSG(countEdges(w), 3 * static_cast<Eigen::Index>(n), message(n, ",", k).c_str());  // cubic
        for (int d : degreesOf(w)) EXPECT_EQ_MSG(d, 3, message(n, ",", k).c_str());
    }
}
UTEST(GraphGeneratorsTest, GeneralizedPetersen_sparsematrix) { GraphGeneratorsTest_GeneralizedPetersen<gsp::sparsematrix>(utest_result); }
UTEST(GraphGeneratorsTest, GeneralizedPetersen_densematrix) { GraphGeneratorsTest_GeneralizedPetersen<gsp::densematrix>(utest_result); }

template <class TypeParam>
static void GraphGeneratorsTest_Rook(int* utest_result) {
    auto g = gg::Rook(3, 4).build<gsp::Graph<TypeParam>>();
    const Eigen::MatrixXd w = denseWeights(g);
    EXPECT_EQ(g.numNodes(), 12u);
    EXPECT_TRUE(isSimpleUndirected(w));
    for (int d : degreesOf(w)) EXPECT_EQ(d, (4 - 1) + (3 - 1));
    EXPECT_EQ(countEdges(w), 3 * (4 * 3 / 2) + 4 * (3 * 2 / 2));  // rows * C(cols, 2) + cols * C(rows, 2)
    EXPECT_NEAR(w(0, 3), 1.0, ulps(1.0));  // same row
    EXPECT_NEAR(w(0, 8), 1.0, ulps(1.0));  // same column
    EXPECT_NEAR(w(0, 5), 0.0, ulps(0.0));  // a diagonal move
    EXPECT_NEAR(g.coord(7).x(), 3.0, ulps(3.0));
    EXPECT_NEAR(g.coord(7).y(), 1.0, ulps(1.0));

    EXPECT_EQ(countEdges(denseWeights(gg::Rook(1, 5).build<gsp::Graph<TypeParam>>())), 10);  // K5
    EXPECT_EQ(countEdges(denseWeights(gg::Rook(2, 2).build<gsp::Graph<TypeParam>>())), 4);   // a 4-cycle
    for (int d : degreesOf(denseWeights(gg::Rook(8, 8).build<gsp::Graph<TypeParam>>()))) EXPECT_EQ(d, 14);  // the chessboard
}
UTEST(GraphGeneratorsTest, Rook_sparsematrix) { GraphGeneratorsTest_Rook<gsp::sparsematrix>(utest_result); }
UTEST(GraphGeneratorsTest, Rook_densematrix) { GraphGeneratorsTest_Rook<gsp::densematrix>(utest_result); }

template <class TypeParam>
static void GraphGeneratorsTest_Circulant(int* utest_result) {
    auto g = gg::Circulant(10, {1, 3}).build<gsp::Graph<TypeParam>>();
    const Eigen::MatrixXd w = denseWeights(g);
    EXPECT_TRUE(isSimpleUndirected(w));
    EXPECT_EQ(countEdges(w), 20);
    for (int d : degreesOf(w)) EXPECT_EQ(d, 4);
    for (int j : {1, 3, 7, 9}) EXPECT_NEAR_MSG(w(0, j), 1.0, ulps(1.0), message(j).c_str());
    for (int j : {2, 4, 5, 6, 8}) EXPECT_NEAR_MSG(w(0, j), 0.0, ulps(0.0), message(j).c_str());

    // offsets d and n - d are the same; ring = consecutive offsets
    EXPECT_EQ(denseWeights(gg::Circulant(10, {9}).build<gsp::Graph<TypeParam>>()), denseWeights(gg::Ring(10).build<gsp::Graph<TypeParam>>()));
    EXPECT_EQ(denseWeights(gg::Circulant(12, {1, 2, 3}).build<gsp::Graph<TypeParam>>()), denseWeights(gg::Ring(12, 3).build<gsp::Graph<TypeParam>>()));
    EXPECT_EQ(denseWeights(gg::Circulant(10, {2, 2, 8}).build<gsp::Graph<TypeParam>>()), denseWeights(gg::Circulant(10, {2}).build<gsp::Graph<TypeParam>>()));

    // the diameter n / 2 is a perfect matching
    const Eigen::MatrixXd matching = denseWeights(gg::Circulant(8, {4}).build<gsp::Graph<TypeParam>>());
    EXPECT_EQ(countEdges(matching), 4);
    for (int d : degreesOf(matching)) EXPECT_EQ(d, 1);

    EXPECT_EQ(countEdges(denseWeights(gg::Circulant(7, {}).build<gsp::Graph<TypeParam>>())), 0);
}
UTEST(GraphGeneratorsTest, Circulant_sparsematrix) { GraphGeneratorsTest_Circulant<gsp::sparsematrix>(utest_result); }
UTEST(GraphGeneratorsTest, Circulant_densematrix) { GraphGeneratorsTest_Circulant<gsp::densematrix>(utest_result); }

template <class TypeParam>
static void GraphGeneratorsTest_Harary(int* utest_result) {
    const std::vector<std::pair<std::uint32_t, std::uint32_t>> cases = {{10, 4}, {10, 3}, {11, 4}, {11, 2}, {12, 5},
                                                                        {7, 6},  {12, 11}, {10, 1}, {10, 0}, {9, 8}};
    for (auto [n, k] : cases) {
        const Eigen::MatrixXd w = denseWeights(gg::Harary(n, k).build<gsp::Graph<TypeParam>>());
        EXPECT_TRUE_MSG(isSimpleUndirected(w), message(n, ",", k).c_str());
        EXPECT_EQ_MSG(countEdges(w), static_cast<Eigen::Index>(n) * k / 2, message(n, ",", k).c_str());
        for (int d : degreesOf(w)) EXPECT_EQ_MSG(d, static_cast<int>(k), message(n, ",", k).c_str());
    }

    // even degree: the ring with k / 2 neighbours on each side; odd degree: plus the diameters
    EXPECT_EQ(denseWeights(gg::Harary(20, 6).build<gsp::Graph<TypeParam>>()), denseWeights(gg::Ring(20, 3).build<gsp::Graph<TypeParam>>()));
    const Eigen::MatrixXd odd = denseWeights(gg::Harary(10, 3).build<gsp::Graph<TypeParam>>());
    EXPECT_NEAR(odd(0, 5), 1.0, ulps(1.0));
    EXPECT_NEAR(odd(3, 8), 1.0, ulps(1.0));
    EXPECT_NEAR(odd(0, 1), 1.0, ulps(1.0));
    EXPECT_NEAR(odd(0, 2), 0.0, ulps(0.0));

    // k = n - 1 is the complete graph
    EXPECT_EQ(denseWeights(gg::Harary(12, 11).build<gsp::Graph<TypeParam>>()), denseWeights(gg::Complete(12).build<gsp::Graph<TypeParam>>()));
    EXPECT_EQ(gg::Harary(0, 0).build<gsp::Graph<TypeParam>>().numNodes(), 0u);
}
UTEST(GraphGeneratorsTest, Harary_sparsematrix) { GraphGeneratorsTest_Harary<gsp::sparsematrix>(utest_result); }
UTEST(GraphGeneratorsTest, Harary_densematrix) { GraphGeneratorsTest_Harary<gsp::densematrix>(utest_result); }

// ---------------------------------------------------------------------------------------------------------------
// Small-world graphs, random trees, random geometric graphs
// ---------------------------------------------------------------------------------------------------------------

template <class TypeParam>
static void GraphGeneratorsTest_WattsStrogatzWithoutRewiringIsTheLattice(int* utest_result) {
    const Eigen::MatrixXd w = denseWeights(gg::WattsStrogatz(100, 4, 0.0).build<gsp::Graph<TypeParam>>());
    EXPECT_EQ(w, denseWeights(gg::Ring(100, 2).build<gsp::Graph<TypeParam>>()));
}
UTEST(GraphGeneratorsTest, WattsStrogatzWithoutRewiringIsTheLattice_sparsematrix) { GraphGeneratorsTest_WattsStrogatzWithoutRewiringIsTheLattice<gsp::sparsematrix>(utest_result); }
UTEST(GraphGeneratorsTest, WattsStrogatzWithoutRewiringIsTheLattice_densematrix) { GraphGeneratorsTest_WattsStrogatzWithoutRewiringIsTheLattice<gsp::densematrix>(utest_result); }

template <class TypeParam>
static void GraphGeneratorsTest_WattsStrogatzRewiring(int* utest_result) {
    const std::uint32_t n = 100, k = 4;
    for (double p : {0.1, 0.5, 1.0}) {
        const Eigen::MatrixXd w = denseWeights(gg::WattsStrogatz(n, k, p).setSeed(3).build<gsp::Graph<TypeParam>>());
        EXPECT_TRUE_MSG(isSimpleUndirected(w), message("p = ", p).c_str());
        EXPECT_EQ_MSG(countEdges(w), n * k / 2, message("p = ", p).c_str());  // rewiring keeps the number of edges
        EXPECT_EQ(w, denseWeights(gg::WattsStrogatz(n, k, p).setSeed(3).build<gsp::Graph<TypeParam>>()));
    }
    EXPECT_NE(denseWeights(gg::WattsStrogatz(n, k, 0.5).setSeed(3).build<gsp::Graph<TypeParam>>()), denseWeights(gg::WattsStrogatz(n, k, 0.5).setSeed(4).build<gsp::Graph<TypeParam>>()));

    // the lattice edges that survive: with p = 0.1 about 90 % of them
    const Eigen::MatrixXd lattice = denseWeights(gg::Ring(n, k / 2).build<gsp::Graph<TypeParam>>());
    const Eigen::MatrixXd w = denseWeights(gg::WattsStrogatz(n, k, 0.1).setSeed(3).build<gsp::Graph<TypeParam>>());
    const double kept = (lattice.array() * w.array()).sum() / 2.0;
    EXPECT_GT(kept, 0.75 * n * k / 2);
    EXPECT_LT(kept, n * k / 2.0);

    // a node that is adjacent to all the others cannot be rewired: for k = n - 1 the complete graph stays complete
    EXPECT_EQ(countEdges(denseWeights(gg::WattsStrogatz(7, 6, 1.0).build<gsp::Graph<TypeParam>>())), 21);
}
UTEST(GraphGeneratorsTest, WattsStrogatzRewiring_sparsematrix) { GraphGeneratorsTest_WattsStrogatzRewiring<gsp::sparsematrix>(utest_result); }
UTEST(GraphGeneratorsTest, WattsStrogatzRewiring_densematrix) { GraphGeneratorsTest_WattsStrogatzRewiring<gsp::densematrix>(utest_result); }

template <class TypeParam>
static void GraphGeneratorsTest_WattsStrogatzIsASmallWorld(int* utest_result) {
    // a lattice of 200 nodes with 2 neighbours on each side has diameter 50; a few shortcuts make it tiny
    const Eigen::MatrixXd lattice = denseWeights(gg::WattsStrogatz(200, 4, 0.0).build<gsp::Graph<TypeParam>>());
    const Eigen::MatrixXd small_world = denseWeights(gg::WattsStrogatz(200, 4, 0.2).setSeed(1).build<gsp::Graph<TypeParam>>());
    EXPECT_EQ(reachFrom(lattice, 0).second, 50);
    const auto reach = reachFrom(small_world, 0);
    EXPECT_EQ(reach.first, 200);
    EXPECT_LT(reach.second, 25);
}
UTEST(GraphGeneratorsTest, WattsStrogatzIsASmallWorld_sparsematrix) { GraphGeneratorsTest_WattsStrogatzIsASmallWorld<gsp::sparsematrix>(utest_result); }
UTEST(GraphGeneratorsTest, WattsStrogatzIsASmallWorld_densematrix) { GraphGeneratorsTest_WattsStrogatzIsASmallWorld<gsp::densematrix>(utest_result); }

template <class TypeParam>
static void GraphGeneratorsTest_NewmanWattsStrogatz(int* utest_result) {
    const std::uint32_t n = 100, k = 4;
    EXPECT_EQ(denseWeights(gg::NewmanWattsStrogatz(n, k, 0.0).build<gsp::Graph<TypeParam>>()), denseWeights(gg::Ring(n, k / 2).build<gsp::Graph<TypeParam>>()));

    const Eigen::MatrixXd lattice = denseWeights(gg::Ring(n, k / 2).build<gsp::Graph<TypeParam>>());
    const Eigen::MatrixXd w = denseWeights(gg::NewmanWattsStrogatz(n, k, 0.5).setSeed(2).build<gsp::Graph<TypeParam>>());
    EXPECT_TRUE(isSimpleUndirected(w));
    EXPECT_TRUE(((w - lattice).array() >= 0.0).all());  // no lattice edge is removed
    const Eigen::Index added = countEdges(w) - countEdges(lattice);
    // every one of the n * k / 2 = 200 lattice edges adds a shortcut with probability 1/2 (a draw that hits an
    // existing edge is repeated, not dropped), so about 100 +- 7 of them are added: stay within 6 standard deviations
    const double shortcuts = n * k / 2.0, sd = std::sqrt(shortcuts * 0.5 * 0.5);
    EXPECT_NEAR(static_cast<double>(added), shortcuts * 0.5, 6 * sd);
    EXPECT_EQ(w, denseWeights(gg::NewmanWattsStrogatz(n, k, 0.5).setSeed(2).build<gsp::Graph<TypeParam>>()));

    // all shortcuts: still simple (never a self loop or a duplicate)
    EXPECT_TRUE(isSimpleUndirected(denseWeights(gg::NewmanWattsStrogatz(20, 4, 1.0).build<gsp::Graph<TypeParam>>())));
}
UTEST(GraphGeneratorsTest, NewmanWattsStrogatz_sparsematrix) { GraphGeneratorsTest_NewmanWattsStrogatz<gsp::sparsematrix>(utest_result); }
UTEST(GraphGeneratorsTest, NewmanWattsStrogatz_densematrix) { GraphGeneratorsTest_NewmanWattsStrogatz<gsp::densematrix>(utest_result); }

template <class TypeParam>
static void GraphGeneratorsTest_RandomTree(int* utest_result) {
    for (std::uint32_t n : {1u, 2u, 3u, 10u, 200u}) {
        const Eigen::MatrixXd w = denseWeights(gg::RandomTree(n).setSeed(n).build<gsp::Graph<TypeParam>>());
        EXPECT_TRUE_MSG(isSimpleUndirected(w), message(n).c_str());
        EXPECT_EQ_MSG(countEdges(w), static_cast<Eigen::Index>(n) - 1, message(n).c_str());
        EXPECT_EQ_MSG(reachFrom(w, 0).first, static_cast<int>(n), message(n).c_str());  // connected: a tree
    }
    EXPECT_EQ(gg::RandomTree(0).build<gsp::Graph<TypeParam>>().numNodes(), 0u);

    const Eigen::MatrixXd w = denseWeights(gg::RandomTree(50).setSeed(1).build<gsp::Graph<TypeParam>>());
    EXPECT_EQ(w, denseWeights(gg::RandomTree(50).setSeed(1).build<gsp::Graph<TypeParam>>()));
    EXPECT_NE(w, denseWeights(gg::RandomTree(50).setSeed(2).build<gsp::Graph<TypeParam>>()));
}
UTEST(GraphGeneratorsTest, RandomTree_sparsematrix) { GraphGeneratorsTest_RandomTree<gsp::sparsematrix>(utest_result); }
UTEST(GraphGeneratorsTest, RandomTree_densematrix) { GraphGeneratorsTest_RandomTree<gsp::densematrix>(utest_result); }

template <class TypeParam>
static void GraphGeneratorsTest_RandomGeometricMatchesBruteForce(int* utest_result) {
    for (std::uint32_t dimension : {1u, 2u, 3u}) {
        const double radius = dimension == 1 ? 0.02 : (dimension == 2 ? 0.12 : 0.25);
        auto g = gg::RandomGeometric(300, radius).setDimension(dimension).setSeed(dimension).build<gsp::Graph<TypeParam>>();
        const Eigen::MatrixXd w = denseWeights(g);
        EXPECT_TRUE(isSimpleUndirected(w));

        Eigen::Index expected = 0;
        for (std::uint32_t i = 0; i < 300; ++i) {
            for (std::uint32_t j = i + 1; j < 300; ++j) {
                const double dx = g.coord(i).x() - g.coord(j).x();
                const double dy = g.coord(i).y() - g.coord(j).y();
                const double dz = g.coord(i).z() - g.coord(j).z();
                const bool close = dx * dx + dy * dy + dz * dz <= radius * radius;
                EXPECT_EQ_MSG(w(i, j) != 0.0, close, message("dimension ", dimension, ", pair ", i, ", ", j).c_str());
                expected += close;
            }
        }
        EXPECT_GT_MSG(expected, 0, message("dimension ", dimension).c_str());  // the test is not vacuous
        EXPECT_EQ(countEdges(w), expected);
    }
}
UTEST(GraphGeneratorsTest, RandomGeometricMatchesBruteForce_sparsematrix) { GraphGeneratorsTest_RandomGeometricMatchesBruteForce<gsp::sparsematrix>(utest_result); }
UTEST(GraphGeneratorsTest, RandomGeometricMatchesBruteForce_densematrix) { GraphGeneratorsTest_RandomGeometricMatchesBruteForce<gsp::densematrix>(utest_result); }

template <class TypeParam>
static void GraphGeneratorsTest_RandomGeometricLimits(int* utest_result) {
    EXPECT_EQ(countEdges(denseWeights(gg::RandomGeometric(40, 0.0).build<gsp::Graph<TypeParam>>())), 0);
    EXPECT_EQ(countEdges(denseWeights(gg::RandomGeometric(40, 2.0).build<gsp::Graph<TypeParam>>())), 40 * 39 / 2);  // diagonal < 2

    auto g = gg::RandomGeometric(30, 0.2).setDimension(2).setSeed(5).build<gsp::Graph<TypeParam>>();
    for (std::uint32_t i = 0; i < 30; ++i) {
        EXPECT_GE(g.coord(i).x(), 0.0);
        EXPECT_LT(g.coord(i).x(), 1.0);
        EXPECT_NEAR(g.coord(i).z(), 0.0, ulps(0.0));  // two-dimensional: no third coordinate
    }
    EXPECT_EQ(denseWeights(g), denseWeights(gg::RandomGeometric(30, 0.2).setSeed(5).build<gsp::Graph<TypeParam>>()));
}
UTEST(GraphGeneratorsTest, RandomGeometricLimits_sparsematrix) { GraphGeneratorsTest_RandomGeometricLimits<gsp::sparsematrix>(utest_result); }
UTEST(GraphGeneratorsTest, RandomGeometricLimits_densematrix) { GraphGeneratorsTest_RandomGeometricLimits<gsp::densematrix>(utest_result); }

// ---------------------------------------------------------------------------------------------------------------
// The builder interface
// ---------------------------------------------------------------------------------------------------------------

UTEST(GraphGenerators, BuildDefaultsToSparseAndBuildDenseToDense) {
    static_assert(std::is_same_v<decltype(gg::Ring(5).build()), gsp::SparseGraph>);
    static_assert(std::is_same_v<decltype(gg::Ring(5).build<gsp::SparseGraph>()), gsp::SparseGraph>);
    static_assert(std::is_same_v<decltype(gg::Ring(5).build<gsp::DenseGraph>()), gsp::DenseGraph>);
    static_assert(std::is_same_v<decltype(gg::Ring(5).build<gsp::DenseGraph>()), gsp::DenseGraph>);

    const gsp::SparseGraph sparse = gg::Grid2d(4, 5).build();
    const gsp::DenseGraph dense = gg::Grid2d(4, 5).build<gsp::DenseGraph>();
    EXPECT_EQ(denseWeights(sparse), denseWeights(dense));
}

UTEST(GraphGenerators, SettersChainInAnyOrderAndReturnTheGenerator) {
    // every setter returns the concrete generator, whichever mixin it comes from
    static_assert(std::is_same_v<decltype(gg::Sensor(8).setSeed(1)), gg::Sensor&>);
    static_assert(std::is_same_v<decltype(gg::Sensor(8).setNeighbors(3)), gg::Sensor&>);
    static_assert(std::is_same_v<decltype(gg::TwoMoons(8).setNoise(0.1)), gg::TwoMoons&>);
    static_assert(std::is_same_v<decltype(gg::ErdosRenyi(8, 0.5).setSeed(1)), gg::ErdosRenyi&>);
    static_assert(std::is_same_v<decltype(gg::NearestNeighbors(Eigen::MatrixXd(3, 1)).setMutual(true)),
                                 gg::NearestNeighbors&>);

    const auto a = gg::TwoMoons(100).setNoise(0.1).setNeighbors(8).setSeed(3).setSigma(0.5).build();
    const auto b = gg::TwoMoons(100).setSigma(0.5).setSeed(3).setNeighbors(8).setNoise(0.1).build();
    EXPECT_EQ(denseWeights(a), denseWeights(b));
}

UTEST(GraphGenerators, GeneratorsAreReusableAndKeepTheirSettings) {
    gg::BarabasiAlbert ba(200, 2);
    EXPECT_EQ(ba.seed(), 0u);

    const auto first = ba.build();
    EXPECT_EQ(denseWeights(first), denseWeights(ba.build()));  // building does not consume the generator

    const auto seeded = ba.setSeed(7).build();
    EXPECT_EQ(ba.seed(), 7u);
    EXPECT_NE(denseWeights(first), denseWeights(seeded));
    EXPECT_EQ(denseWeights(seeded), denseWeights(gg::BarabasiAlbert(200, 2).setSeed(7).build()));

    gg::Sensor sensor(30);
    sensor.setNeighbors(4).setSigma(0.25).setWeighted(false).setMutual(true);
    EXPECT_EQ(sensor.neighbors(), 4u);
    EXPECT_NEAR(sensor.sigma(), 0.25, ulps(0.25));
    EXPECT_FALSE(sensor.weighted());
    EXPECT_TRUE(sensor.mutual());

    gg::TwoMoons moons(10);
    EXPECT_NEAR(moons.noise(), 0.05, ulps(0.05));
    EXPECT_NEAR(gg::SwissRoll(10).noise(), 0.0, ulps(0.0));

    // generators are values: copies build the same graph
    const gg::ErdosRenyi original = gg::ErdosRenyi(100, 0.1).setSeed(5);
    const gg::ErdosRenyi copy = original;
    EXPECT_EQ(denseWeights(original.build()), denseWeights(copy.build()));
}

UTEST(GraphGenerators, GeneratorsWorkThroughTheBaseClass) {
    std::vector<std::unique_ptr<gg::GraphGenerator>> generators;
    generators.push_back(std::make_unique<gg::Path>(5));
    generators.push_back(std::make_unique<gg::ErdosRenyi>(20, 0.3));
    generators.push_back(std::make_unique<gg::Sensor>(20));
    generators.push_back(std::make_unique<gg::WattsStrogatz>(20, 4, 0.1));
    generators.push_back(std::make_unique<gg::Hypercube>(4));
    generators.push_back(std::make_unique<gg::Petersen>());

    const std::vector<std::uint32_t> sizes = {5, 20, 20, 20, 16, 10};
    for (std::size_t i = 0; i < generators.size(); ++i) {
        EXPECT_EQ(generators[i]->build().numNodes(), sizes[i]);
        EXPECT_EQ(generators[i]->template build<gsp::DenseGraph>().numNodes(), sizes[i]);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Edge cases and invalid arguments
// ---------------------------------------------------------------------------------------------------------------

UTEST(GraphGenerators, TinySizes) {
    EXPECT_EQ(gg::Complete(0).build().numNodes(), 0u);
    EXPECT_EQ(gg::Complete(1).build().numNodes(), 1u);
    EXPECT_EQ(countEdges(denseWeights(gg::Path(1).build())), 0);
    EXPECT_EQ(countEdges(denseWeights(gg::Ring(2).build())), 1);
    EXPECT_EQ(countEdges(denseWeights(gg::Star(1).build())), 0);
    EXPECT_EQ(gg::Grid2d(0, 5).build().numNodes(), 0u);
    EXPECT_EQ(gg::ErdosRenyi(0, 0.5).build().numNodes(), 0u);
    EXPECT_EQ(gg::RandomRegular(0, 0).build().numNodes(), 0u);
    EXPECT_EQ(gg::Sensor(1).build().numNodes(), 1u);
    EXPECT_EQ(gg::NearestNeighbors(Eigen::MatrixXd(0, 2)).build().numNodes(), 0u);
}

UTEST(GraphGenerators, LargeSparseGraphsStaySparse) {
    auto g = gg::Ring(200000).build();
    EXPECT_EQ(g.numNodes(), 200000u);
    EXPECT_EQ(g.weights().nonZeros(), 400000);

    auto r = gg::ErdosRenyi(50000, 1e-4).setSeed(1).build();  // about 125000 edges, found without visiting 1.25e9 pairs
    const double expected = 2.0 * 1e-4 * 50000.0 * 49999.0 / 2.0;
    EXPECT_NEAR(static_cast<double>(r.weights().nonZeros()), expected, 6 * std::sqrt(expected));
}

UTEST(GraphGenerators, InvalidArgumentsThrowFromTheConstructor) {
    EXPECT_EXCEPTION(gg::Ring(5, 0), std::invalid_argument);
    EXPECT_EXCEPTION(gg::BalancedTree(0, 3), std::invalid_argument);
    EXPECT_EXCEPTION(gg::BalancedTree(10, 40), std::invalid_argument);  // more nodes than can be indexed
    EXPECT_EXCEPTION(gg::Grid2d(100000, 100000), std::invalid_argument);
    EXPECT_EXCEPTION(gg::ErdosRenyi(10, -0.1), std::invalid_argument);
    EXPECT_EXCEPTION(gg::ErdosRenyi(10, 1.5), std::invalid_argument);
    EXPECT_EXCEPTION(gg::BarabasiAlbert(10, 0), std::invalid_argument);
    EXPECT_EXCEPTION(gg::BarabasiAlbert(10, 10), std::invalid_argument);
    EXPECT_EXCEPTION(gg::RandomRegular(10, 10), std::invalid_argument);
    EXPECT_EXCEPTION(gg::RandomRegular(7, 3), std::invalid_argument);  // 21 stubs: odd
    EXPECT_EXCEPTION(gg::StochasticBlockModel(10, 0, 0.5, 0.1), std::invalid_argument);
    EXPECT_EXCEPTION(gg::StochasticBlockModel(10, 2, 2.0, 0.1), std::invalid_argument);
    EXPECT_EXCEPTION(gg::StochasticBlockModel(std::vector<std::uint32_t>{3, 4}, 0.5, -0.1), std::invalid_argument);

    EXPECT_EXCEPTION(gg::WattsStrogatz(10, 3, 0.1), std::invalid_argument);   // k odd
    EXPECT_EXCEPTION(gg::WattsStrogatz(10, 10, 0.1), std::invalid_argument);  // k >= n
    EXPECT_EXCEPTION(gg::WattsStrogatz(10, 4, 1.5), std::invalid_argument);
    EXPECT_EXCEPTION(gg::NewmanWattsStrogatz(10, 5, 0.1), std::invalid_argument);
    EXPECT_EXCEPTION(gg::NewmanWattsStrogatz(10, 4, -0.1), std::invalid_argument);
    EXPECT_EXCEPTION(gg::Hypercube(31), std::invalid_argument);   // 2^31 nodes
    EXPECT_EXCEPTION(gg::Hypercube(100), std::invalid_argument);
    EXPECT_EXCEPTION(gg::Grid3d(2000, 2000, 2000), std::invalid_argument);
    EXPECT_EXCEPTION(gg::RingOfCliques(0, 3), std::invalid_argument);
    EXPECT_EXCEPTION(gg::RingOfCliques(3, 0), std::invalid_argument);
    EXPECT_EXCEPTION(gg::RandomGeometric(10, -0.1), std::invalid_argument);

    EXPECT_EXCEPTION(gg::Circulant(10, {0}), std::invalid_argument);
    EXPECT_EXCEPTION(gg::Circulant(10, {1, 10}), std::invalid_argument);
    EXPECT_EXCEPTION(gg::Circulant(0, {1}), std::invalid_argument);
    EXPECT_EXCEPTION(gg::Harary(10, 10), std::invalid_argument);
    EXPECT_EXCEPTION(gg::Harary(7, 3), std::invalid_argument);  // n * k odd
    EXPECT_EXCEPTION(gg::GeneralizedPetersen(5, 0), std::invalid_argument);
    EXPECT_EXCEPTION(gg::GeneralizedPetersen(6, 3), std::invalid_argument);  // 2k = n
    EXPECT_EXCEPTION(gg::GeneralizedPetersen(2, 1), std::invalid_argument);
    EXPECT_EXCEPTION(gg::Rook(100000, 100000), std::invalid_argument);
}

UTEST(GraphGenerators, InvalidSettingsThrowFromTheSetter) {
    EXPECT_EXCEPTION(gg::Sensor(10).setNeighbors(0), std::invalid_argument);
    EXPECT_EXCEPTION(gg::Sensor(10).setSigma(-1.0), std::invalid_argument);
    EXPECT_EXCEPTION(gg::TwoMoons(10).setNoise(-1.0), std::invalid_argument);
    EXPECT_EXCEPTION(gg::SwissRoll(10).setNoise(-0.5), std::invalid_argument);
    EXPECT_EXCEPTION(gg::NearestNeighbors(Eigen::MatrixXd(5, 0)), std::invalid_argument);
    EXPECT_EXCEPTION(gg::RandomGeometric(10, 0.1).setDimension(0), std::invalid_argument);
    EXPECT_EXCEPTION(gg::RandomGeometric(10, 0.1).setDimension(4), std::invalid_argument);

    // a rejected setting leaves the generator unchanged
    gg::Sensor sensor(10);
    EXPECT_EXCEPTION(sensor.setNeighbors(0), std::invalid_argument);
    EXPECT_EQ(sensor.neighbors(), 6u);
}
