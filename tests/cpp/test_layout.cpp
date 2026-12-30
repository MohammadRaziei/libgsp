#include "conftest.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <set>
#include <stdexcept>
#include <vector>

#include "libgsp/graphs/Generators.h"
#include "libgsp/layout/Layout.h"
#include "libgsp/utils/Parallel.h"

namespace {

namespace gl = gsp::layout;
namespace gg = gsp::graphs;

// A path 0 - 1 - ... - (n - 1).
gl::EdgeList pathEdges(int n) {
    gl::EdgeList edges;
    for (int i = 0; i + 1 < n; ++i) edges.emplace_back(i, i + 1, 1.0);
    return edges;
}

double distance(const Eigen::MatrixXd& p, int i, int j) { return (p.row(i) - p.row(j)).norm(); }

// Mean length of the edges of a path, and mean distance over all pairs of nodes.
std::pair<double, double> pathStatistics(const Eigen::MatrixXd& p) {
    const int n = static_cast<int>(p.rows());
    double edge = 0.0, all = 0.0;
    int pairs = 0;
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            all += distance(p, i, j);
            ++pairs;
        }
        if (i + 1 < n) edge += distance(p, i, i + 1);
    }
    return {edge / (n - 1), all / pairs};
}

}  // namespace

UTEST(Layout, CircularPlacesNodesOnTheCircle) {
    const Eigen::MatrixXd p = gl::Circular().setDim(2).setRadius(2.0).compute(8, {});
    ASSERT_EQ(p.rows(), 8);
    ASSERT_EQ(p.cols(), 3);
    for (int i = 0; i < 8; ++i) {
        EXPECT_NEAR(p.row(i).norm(), 2.0, 1e-12);
        EXPECT_EQ(p(i, 2), 0.0);
    }
    EXPECT_NEAR(p(0, 0), 2.0, 1e-12);
    EXPECT_NEAR(p(2, 1), 2.0, 1e-12);  // a quarter of the way round
}

UTEST(Layout, EmptyGraphGivesNoRows) {
    EXPECT_EQ(gl::Spring().setDim(2).compute(0, {}).rows(), 0);
    EXPECT_EQ(gl::Circular().setDim(2).compute(0, {}).rows(), 0);
    EXPECT_EQ(gl::Random().setDim(2).compute(0, {}).rows(), 0);
    const Eigen::MatrixXd one = gl::Spring().setDim(2).compute(1, {});
    ASSERT_EQ(one.rows(), 1);
    EXPECT_TRUE(one.allFinite());
}

UTEST(Layout, RandomIsUniformDeterministicAndSeeded) {
    const Eigen::MatrixXd a = gl::Random().setDim(2).setSeed(3).compute(200, {});
    const Eigen::MatrixXd b = gl::Random().setDim(2).setSeed(3).compute(200, {});
    const Eigen::MatrixXd c = gl::Random().setDim(2).setSeed(4).compute(200, {});
    EXPECT_EQ(a, b);
    EXPECT_NE(a, c);
    EXPECT_GE(a.minCoeff(), 0.0);
    EXPECT_LT(a.maxCoeff(), 1.0);
    EXPECT_EQ(a.col(2).norm(), 0.0);
    EXPECT_GT(gl::Random().setDim(3).compute(200, {}).col(2).norm(), 0.0);
}

UTEST(Layout, SpringHasTheRightShapeAndIsCenteredAndScaled) {
    const Eigen::MatrixXd p = gl::Spring().setDim(2).setScale(2.5).compute(30, pathEdges(30));
    ASSERT_EQ(p.rows(), 30);
    ASSERT_EQ(p.cols(), 3);
    ASSERT_TRUE(p.allFinite());
    EXPECT_EQ(p.col(2).norm(), 0.0);
    EXPECT_NEAR(p.col(0).mean(), 0.0, 1e-12);
    EXPECT_NEAR(p.col(1).mean(), 0.0, 1e-12);
    EXPECT_NEAR(p.cwiseAbs().maxCoeff(), 2.5, 1e-12);
}

UTEST(Layout, SpringIsDeterministicAndDependsOnTheSeed) {
    const auto edges = pathEdges(40);
    const Eigen::MatrixXd a = gl::Spring().setDim(2).setSeed(1).compute(40, edges);
    const Eigen::MatrixXd b = gl::Spring().setDim(2).setSeed(1).compute(40, edges);
    const Eigen::MatrixXd c = gl::Spring().setDim(2).setSeed(2).compute(40, edges);
    EXPECT_EQ(a, b);
    EXPECT_GT((a - c).norm(), 1e-6);
}

UTEST(Layout, SpringKeepsNeighboursCloserThanStrangers) {
    for (std::uint64_t seed : {0u, 1u, 2u}) {
        const auto [edge, all] = pathStatistics(gl::Spring().setDim(2).setSeed(seed).setIterations(200).compute(25, pathEdges(25)));
        EXPECT_LT_MSG(edge, 0.5 * all, message("seed ", seed).c_str());
    }
}

UTEST(Layout, SpringInThreeDimensionsUsesTheZColumn) {
    const Eigen::MatrixXd p = gl::Spring().setDim(3).compute(30, pathEdges(30));
    EXPECT_GT(p.col(2).norm(), 1e-3);
    EXPECT_TRUE(p.allFinite());
}

UTEST(Layout, SpringWithZeroIterationsReturnsTheScaledStart) {
    Eigen::MatrixXd start(4, 2);
    start << 0, 0, 2, 0, 2, 2, 0, 2;
    const Eigen::MatrixXd p = gl::Spring().setDim(2).setInitial(start).setIterations(0).compute(4, pathEdges(4));
    // centred at the origin, largest coordinate 1
    EXPECT_NEAR(p(0, 0), -1.0, 1e-12);
    EXPECT_NEAR(p(2, 1), 1.0, 1e-12);
}

UTEST(Layout, SpringFixedNodesDoNotMove) {
    Eigen::MatrixXd start = Eigen::MatrixXd::Random(20, 2);
    const Eigen::MatrixXd p = gl::Spring().setDim(2).setInitial(start).setFixed({0, 7}).compute(20, pathEdges(20));
    EXPECT_EQ(p.row(0).head(2), start.row(0));
    EXPECT_EQ(p.row(7).head(2), start.row(7));
    EXPECT_GT((p.row(5).head(2) - start.row(5)).norm(), 0.0);
}

UTEST(Layout, EdgeListIsTreatedAsUndirectedAndTolerant) {
    const gl::EdgeList once = {{0, 1, 1.0}, {1, 2, 1.0}};
    const gl::EdgeList messy = {{1, 0, 1.0}, {0, 1, 1.0}, {2, 1, 1.0}, {1, 1, 5.0}};  // mirrored, repeated, a loop
    EXPECT_EQ(gl::Spring().setDim(2).compute(3, once), gl::Spring().setDim(2).compute(3, messy));
}

UTEST(Layout, InvalidArgumentsThrow) {
    EXPECT_EXCEPTION(gl::Spring().setDim(2).setIterations(-1), std::invalid_argument);
    EXPECT_EXCEPTION(gl::Spring().setDim(2).setK(-1.0), std::invalid_argument);
    EXPECT_EXCEPTION(gl::Spring().setDim(2).setScale(0.0), std::invalid_argument);
    EXPECT_EXCEPTION(gl::Spring().setDim(2).setThreshold(-1.0), std::invalid_argument);
    EXPECT_EXCEPTION(gl::Circular().setDim(2).setRadius(-1.0), std::invalid_argument);
    EXPECT_EXCEPTION((void)gl::Spring().setDim(2).compute(3, {{0, 5, 1.0}}), std::invalid_argument);
    EXPECT_EXCEPTION((void)gl::Spring().setDim(2).setFixed({0}).compute(3, {}), std::invalid_argument);            // no start positions
    EXPECT_EXCEPTION((void)gl::Spring().setDim(2).setInitial(Eigen::MatrixXd::Zero(2, 2)).compute(3, {}), std::invalid_argument);
    Eigen::MatrixXd start = Eigen::MatrixXd::Zero(3, 2);
    EXPECT_EXCEPTION((void)gl::Spring().setDim(2).setInitial(start).setFixed({3}).compute(3, {}), std::invalid_argument);
}

UTEST(Layout, ComputeOnAGraphMatchesComputeOnItsEdges) {
    const auto g = gg::ErdosRenyi(60, 0.1).setSeed(5).build();
    const gl::Spring spring = gl::Spring().setDim(2).setSeed(9);
    gl::EdgeList edges;
    for (const auto& e : g.edges()) edges.emplace_back(static_cast<int>(e.source()), static_cast<int>(e.target()), e.weight());
    EXPECT_EQ(spring.compute(g), spring.compute(60, edges));
}

namespace {

// --- dimensions ------------------------------------------------------------------------------------------------

// Runs `check(layout)` for every layout, each in its default state.
template <class F>
void forEachLayout(F&& check) {
    check(gl::Spring());
    check(gl::Stress());
    check(gl::SparseStress());
    check(gl::ForceAtlas2());
    check(gl::Radial());
    check(gl::Shell());
    check(gl::Circular());
    check(gl::Random());
}

}  // namespace

UTEST(LayoutDimensions, TheDefaultIsAutomaticWhichMeansThreeDimensions) {
    const auto edges = pathEdges(40);
    forEachLayout([&](auto layout) {
        EXPECT_EQ(layout.dim(), 0);
        EXPECT_EQ(layout.effectiveDim(), 3);
        const Eigen::MatrixXd space = layout.compute(40, edges);
        ASSERT_EQ(space.rows(), 40);
        ASSERT_EQ(space.cols(), 3);
        EXPECT_TRUE(space.allFinite());
        EXPECT_GT(space.col(2).norm(), 1e-3);
        EXPECT_EQ(space, layout.setDim(3).compute(40, edges));  // automatic is the same as 3

        layout.setDim(2);
        EXPECT_EQ(layout.dim(), 2);
        EXPECT_EQ(layout.effectiveDim(), 2);
        const Eigen::MatrixXd flat = layout.compute(40, edges);
        EXPECT_TRUE(flat.allFinite());
        EXPECT_EQ(flat.col(2).norm(), 0.0);

        layout.setDim(0);  // and back to automatic
        EXPECT_EQ(layout.compute(40, edges), space);
    });
}

UTEST(LayoutDimensions, OnlyZeroTwoAndThreeAreDimensions) {
    forEachLayout([&](auto layout) {
        EXPECT_EXCEPTION(layout.setDim(1), std::invalid_argument);
        EXPECT_EXCEPTION(layout.setDim(4), std::invalid_argument);
        EXPECT_EXCEPTION(layout.setDim(-3), std::invalid_argument);
    });
}

UTEST(LayoutDimensions, ThreeDimensionalLayoutsAreDeterministic) {
    const auto edges = pathEdges(40);
    forEachLayout([&](auto layout) {
        layout.setDim(3);
        EXPECT_EQ(layout.compute(40, edges), layout.compute(40, edges));
    });
}

UTEST(LayoutDimensions, CircularAndShellUseSpheresInThreeDimensions) {
    const Eigen::MatrixXd c = gl::Circular().setDim(3).setRadius(3.0).compute(50, {});
    for (int i = 0; i < 50; ++i) EXPECT_NEAR(c.row(i).norm(), 3.0, 1e-12);
    EXPECT_GT(c(0, 2), 2.9);   // from the north pole ...
    EXPECT_LT(c(49, 2), -2.9);  // ... to the south pole

    const auto g = gg::BarabasiAlbert(100, 2).setSeed(1).build();
    const Eigen::MatrixXd s = gl::Shell().setDim(3).setShells(3).compute(g);
    std::set<long> radii;
    for (int i = 0; i < 100; ++i) radii.insert(std::lround(s.row(i).norm() * 1e6));
    EXPECT_EQ(radii.size(), 3u);
}

namespace {

// --- Shell -----------------------------------------------------------------------------------------------------

std::vector<int> degreesOf(const gsp::BaseGraph& g) {
    std::vector<int> degree(g.numNodes(), 0);
    for (const auto& e : g.edges()) {
        if (e.source() < e.target()) {
            ++degree[e.source()];
            ++degree[e.target()];
        }
    }
    return degree;
}

}  // namespace

UTEST(LayoutShell, HubsLieInsideAndTheOutermostRingHasTheRadius) {
    const auto g = gg::BarabasiAlbert(300, 2).setSeed(1).build();
    const std::vector<int> degree = degreesOf(g);
    const Eigen::MatrixXd p = gl::Shell().setDim(2).setRadius(2.0).compute(g);
    double widest = 0.0;
    for (int u = 0; u < 300; ++u) {
        widest = std::max(widest, p.row(u).norm());
        for (int v = 0; v < 300; ++v) {
            if (degree[u] >= 2 * degree[v]) EXPECT_LT(p.row(u).norm(), p.row(v).norm() + 1e-12);
        }
    }
    EXPECT_NEAR(widest, 2.0, 1e-12);
}

UTEST(LayoutShell, ARegularGraphIsOneRingAndSetShellsCutsInRings) {
    gl::EdgeList cycle = pathEdges(12);
    cycle.emplace_back(11, 0, 1.0);
    const Eigen::MatrixXd one = gl::Shell().setDim(2).compute(12, cycle);
    for (int i = 0; i < 12; ++i) EXPECT_NEAR(one.row(i).norm(), 1.0, 1e-12);

    const Eigen::MatrixXd four = gl::Shell().setDim(2).setShells(4).compute(200, {});
    std::set<long> radii;
    for (int i = 0; i < 200; ++i) radii.insert(std::lround(four.row(i).norm() * 1e9));
    EXPECT_EQ(radii.size(), 4u);
}

// --- Radial ----------------------------------------------------------------------------------------------------

UTEST(LayoutRadial, ThePathFromTheRootLiesOnRingsOfEqualSpacing) {
    const Eigen::MatrixXd p = gl::Radial().setDim(2).setRoot(0).setRadius(5.0).compute(6, pathEdges(6));
    EXPECT_NEAR(p.row(0).norm(), 0.0, 1e-12);
    for (int i = 0; i < 6; ++i) EXPECT_NEAR(p.row(i).norm(), i, 1e-12);  // 5.0 / 5 rings = 1 per ring
}

UTEST(LayoutRadial, TheDefaultRootIsTheBiggestHubAndSiblingsGetDistinctAngles) {
    gl::EdgeList star;
    for (int leaf = 1; leaf <= 8; ++leaf) star.emplace_back(0, leaf, 1.0);
    const Eigen::MatrixXd p = gl::Radial().setDim(2).compute(9, star);
    EXPECT_NEAR(p.row(0).norm(), 0.0, 1e-12);
    for (int i = 1; i <= 8; ++i) {
        EXPECT_NEAR(p.row(i).norm(), 1.0, 1e-12);
        for (int j = i + 1; j <= 8; ++j) EXPECT_GT(distance(p, i, j), 0.1);
    }
    // a leaf as the root: the former hub is on ring 1, the other leaves on ring 2
    const Eigen::MatrixXd q = gl::Radial().setDim(2).setRoot(3).compute(9, star);
    EXPECT_NEAR(q.row(3).norm(), 0.0, 1e-12);
    EXPECT_NEAR(q.row(0).norm(), 0.5, 1e-12);
    EXPECT_NEAR(q.row(5).norm(), 1.0, 1e-12);
}

UTEST(LayoutRadial, NodesTheRootCannotReachLieOnTheOutermostRing) {
    const gl::EdgeList path = {{0, 1, 1.0}, {1, 2, 1.0}};
    const Eigen::MatrixXd p = gl::Radial().setDim(2).compute(5, path);  // 3 and 4 are isolated; the root is node 1
    EXPECT_NEAR(p.row(1).norm(), 0.0, 1e-12);
    EXPECT_NEAR(p.row(0).norm(), 0.5, 1e-12);
    EXPECT_NEAR(p.row(3).norm(), 1.0, 1e-12);
    EXPECT_NEAR(p.row(4).norm(), 1.0, 1e-12);
    EXPECT_GT(distance(p, 3, 4), 0.1);
}

UTEST(LayoutRadial, ThreeDimensionalRingsAreSpheres) {
    const Eigen::MatrixXd p = gl::Radial().setRoot(0).setDim(3).setRadius(5.0).compute(6, pathEdges(6));
    for (int i = 0; i < 6; ++i) EXPECT_NEAR(p.row(i).norm(), i, 1e-12);
    const auto g = gg::BarabasiAlbert(200, 2).setSeed(3).build();
    const Eigen::MatrixXd q = gl::Radial().setDim(3).compute(g);
    ASSERT_TRUE(q.allFinite());
    for (int u = 0; u < 200; ++u)
        for (int v = u + 1; v < 200; ++v) ASSERT_GT_MSG(distance(q, u, v), 1e-9, message(u, " ", v).c_str());  // no two nodes coincide
}

UTEST(LayoutRadial, ARootOutsideTheGraphThrows) {
    EXPECT_EXCEPTION((void)gl::Radial().setDim(2).setRoot(9).compute(5, pathEdges(5)), std::invalid_argument);
    EXPECT_EXCEPTION(gl::Radial().setDim(2).setRadius(0.0), std::invalid_argument);
    EXPECT_EXCEPTION(gl::Shell().setDim(2).setShells(-1), std::invalid_argument);
    EXPECT_EXCEPTION(gl::Shell().setDim(2).setRadius(-1.0), std::invalid_argument);
}

// --- Stress ----------------------------------------------------------------------------------------------------

UTEST(LayoutStress, APathBecomesAStraightLineWithEvenSteps) {
    const Eigen::MatrixXd p = gl::Stress().setDim(2).compute(20, pathEdges(20));
    double lo = 1e9, hi = 0.0, mean = 0.0;
    for (int i = 0; i + 1 < 20; ++i) {
        const double len = distance(p, i, i + 1);
        lo = std::min(lo, len);
        hi = std::max(hi, len);
        mean += len / 19.0;
    }
    EXPECT_LT(hi - lo, 0.1 * mean);
    EXPECT_NEAR(distance(p, 0, 19), 19.0 * mean, 0.1 * 19.0 * mean);
}

UTEST(LayoutStress, ADisconnectedGraphStaysFiniteAndTheComponentsApart) {
    gl::EdgeList two = pathEdges(5);
    for (int i = 5; i + 1 < 10; ++i) two.emplace_back(i, i + 1, 1.0);
    const Eigen::MatrixXd p = gl::Stress().setDim(2).compute(10, two);
    ASSERT_TRUE(p.allFinite());
    EXPECT_GT(distance(p, 0, 9), distance(p, 0, 4));
}

UTEST(LayoutStress, IsDeterministicAndHonoursItsOptions) {
    const auto edges = pathEdges(15);
    EXPECT_EQ(gl::Stress().setDim(2).setSeed(1).compute(15, edges), gl::Stress().setDim(2).setSeed(1).compute(15, edges));
    EXPECT_GT((gl::Stress().setDim(2).setSeed(1).compute(15, edges) - gl::Stress().setDim(2).setSeed(2).compute(15, edges)).norm(), 0.0);
    EXPECT_NEAR(gl::Stress().setDim(2).setScale(4.0).compute(15, edges).cwiseAbs().maxCoeff(), 4.0, 1e-12);
    EXPECT_EQ(gl::Stress().setDim(2).compute(1, {}).rows(), 1);
    EXPECT_EQ(gl::Stress().setDim(2).compute(0, {}).rows(), 0);
    // iterations 0: the start, scaled
    Eigen::MatrixXd start(3, 2);
    start << 0, 0, 1, 0, 2, 0;
    const Eigen::MatrixXd p = gl::Stress().setDim(2).setInitial(start).setIterations(0).compute(3, pathEdges(3));
    EXPECT_NEAR(p(0, 0), -1.0, 1e-12);
    EXPECT_NEAR(p(2, 0), 1.0, 1e-12);
    EXPECT_EXCEPTION(gl::Stress().setDim(2).setIterations(-1), std::invalid_argument);
    EXPECT_EXCEPTION(gl::Stress().setDim(2).setTolerance(-1.0), std::invalid_argument);
    EXPECT_EXCEPTION(gl::Stress().setDim(2).setScale(0.0), std::invalid_argument);
    EXPECT_EXCEPTION((void)gl::Stress().setDim(2).setInitial(Eigen::MatrixXd::Zero(2, 2)).compute(3, {}), std::invalid_argument);
}

// --- ForceAtlas2 -----------------------------------------------------------------------------------------------

UTEST(LayoutForceAtlas2, HasTheRightShapeIsDeterministicAndDependsOnTheSeed) {
    const auto edges = pathEdges(40);
    const Eigen::MatrixXd a = gl::ForceAtlas2().setDim(2).setSeed(1).compute(40, edges);
    ASSERT_EQ(a.rows(), 40);
    ASSERT_EQ(a.cols(), 3);
    ASSERT_TRUE(a.allFinite());
    EXPECT_EQ(a, gl::ForceAtlas2().setDim(2).setSeed(1).compute(40, edges));
    EXPECT_GT((a - gl::ForceAtlas2().setDim(2).setSeed(2).compute(40, edges)).norm(), 1e-6);
    EXPECT_NEAR(a.cwiseAbs().maxCoeff(), 1.0, 1e-12);
    EXPECT_EQ(gl::ForceAtlas2().setDim(2).compute(1, {}).rows(), 1);
    EXPECT_EQ(gl::ForceAtlas2().setDim(2).compute(0, {}).rows(), 0);
}

UTEST(LayoutForceAtlas2, KeepsNeighboursCloserThanStrangers) {
    for (std::uint64_t seed : {0u, 1u, 2u}) {
        const auto [edge, all] = pathStatistics(gl::ForceAtlas2().setDim(2).setSeed(seed).compute(25, pathEdges(25)));
        EXPECT_LT_MSG(edge, 0.5 * all, message("seed ", seed).c_str());
    }
}

UTEST(LayoutForceAtlas2, BarnesHutAgreesWithTheExactRepulsion) {
    const auto g = gg::BarabasiAlbert(300, 2).setSeed(1).build();
    for (int dims = 2; dims <= 3; ++dims) {
        const bool flat = dims == 2;
        const Eigen::MatrixXd exact = gl::ForceAtlas2().setDim(flat ? 2 : 3).setTheta(0.0).setIterations(1).compute(g);
        const Eigen::MatrixXd tree = gl::ForceAtlas2().setDim(flat ? 2 : 3).setTheta(0.3).setIterations(1).compute(g);
        EXPECT_LT_MSG((exact - tree).cwiseAbs().maxCoeff(), 0.02, message(dims, "D").c_str());
    }
}

UTEST(LayoutForceAtlas2, HubsEndUpNearTheCentreOfAScaleFreeGraph) {
    const auto g = gg::BarabasiAlbert(200, 2).setSeed(1).build();
    const std::vector<int> degree = degreesOf(g);
    const Eigen::MatrixXd p = gl::ForceAtlas2().setDim(2).compute(g);
    std::vector<double> radius;
    for (int i = 0; i < 200; ++i) radius.push_back(p.row(i).norm());
    const int hub = static_cast<int>(std::max_element(degree.begin(), degree.end()) - degree.begin());
    std::nth_element(radius.begin(), radius.begin() + 100, radius.end());
    EXPECT_LT(p.row(hub).norm(), radius[100]);
}

UTEST(LayoutForceAtlas2, OptionsChangeTheResultAndBadOnesThrow) {
    const auto edges = pathEdges(30);
    const Eigen::MatrixXd base = gl::ForceAtlas2().setDim(2).compute(30, edges);
    EXPECT_GT((base - gl::ForceAtlas2().setDim(2).setLinLog(true).compute(30, edges)).norm(), 1e-6);
    EXPECT_GT((base - gl::ForceAtlas2().setDim(2).setStrongGravity(true).compute(30, edges)).norm(), 1e-6);
    EXPECT_GT((base - gl::ForceAtlas2().setDim(2).setScalingRatio(10.0).compute(30, edges)).norm(), 1e-6);
    EXPECT_TRUE(gl::ForceAtlas2().setDim(2).setGravity(0.0).compute(30, edges).allFinite());
    EXPECT_EXCEPTION(gl::ForceAtlas2().setDim(2).setIterations(-1), std::invalid_argument);
    EXPECT_EXCEPTION(gl::ForceAtlas2().setDim(2).setScalingRatio(0.0), std::invalid_argument);
    EXPECT_EXCEPTION(gl::ForceAtlas2().setDim(2).setGravity(-1.0), std::invalid_argument);
    EXPECT_EXCEPTION(gl::ForceAtlas2().setDim(2).setEdgeWeightInfluence(-1.0), std::invalid_argument);
    EXPECT_EXCEPTION(gl::ForceAtlas2().setDim(2).setTheta(-1.0), std::invalid_argument);
    EXPECT_EXCEPTION(gl::ForceAtlas2().setDim(2).setScale(0.0), std::invalid_argument);
}

// --- generators ------------------------------------------------------------------------------------------------

UTEST(LayoutGenerators, SetLayoutGivesAGeneratorWithoutCoordinatesTheLayout) {
    const auto plain = gg::ErdosRenyi(80, 0.05).setSeed(2).clearLayout().build();
    EXPECT_NE(plain.coords().rows(), 80);  // no natural layout

    const auto g = gg::ErdosRenyi(80, 0.05).setSeed(2).setLayout(gl::Spring().setDim(2).setSeed(4)).build();
    ASSERT_EQ(g.coords().rows(), 80);
    ASSERT_EQ(g.coords().cols(), 3);
    EXPECT_EQ(Eigen::MatrixXd(g.coords()), gl::Spring().setDim(2).setSeed(4).compute(g));
}

UTEST(LayoutGenerators, SetLayoutReplacesTheNaturalLayoutAndClearLayoutDropsIt) {
    const auto natural = gg::Complete(6).build();
    ASSERT_EQ(natural.coords().rows(), 6);

    const auto random = gg::Complete(6).setLayout(gl::Random().setDim(2).setSeed(1)).build();
    EXPECT_EQ(Eigen::MatrixXd(random.coords()), gl::Random().setDim(2).setSeed(1).compute(6, {}));

    const auto none = gg::Complete(6).clearLayout().build();
    EXPECT_NE(none.coords().rows(), 6);

    // setLayout after clearLayout wins, and the other way round
    EXPECT_EQ(gg::Complete(6).clearLayout().setLayout(gl::Circular().setDim(2)).build().coords().rows(), 6);
    EXPECT_NE(gg::Complete(6).setLayout(gl::Circular().setDim(2)).clearLayout().build().coords().rows(), 6);
}

UTEST(LayoutGenerators, EveryLayoutWorksAsAGeneratorOption) {
    forEachLayout([&](auto layout) {
        layout.setDim(3);
        const auto g = gg::BarabasiAlbert(60, 2).setSeed(1).setLayout(layout).build();
        ASSERT_EQ(g.coords().rows(), 60);
        EXPECT_EQ(Eigen::MatrixXd(g.coords()), layout.compute(g));
    });
}

UTEST(LayoutGenerators, ALayoutSurvivesCopyingTheGeneratorAndDenseBuilds) {
    gg::ErdosRenyi a(50, 0.1);
    a.setSeed(1);
    a.setLayout(gl::Spring().setDim(2));
    gg::ErdosRenyi b = a;
    EXPECT_EQ(Eigen::MatrixXd(a.build().coords()), Eigen::MatrixXd(b.build().coords()));
    EXPECT_EQ(b.build<gsp::DenseGraph>().coords().rows(), 50);
}

// --- Auto ------------------------------------------------------------------------------------------------------

UTEST(LayoutAuto, GeneratorsWithoutANaturalLayoutChooseOneByDefault) {
    // the layout is computed with the seed of the generator, in 3D (automatic dimension)
    const auto er = gg::ErdosRenyi(80, 0.05).setSeed(2).build();
    ASSERT_EQ(er.coords().rows(), 80);
    ASSERT_EQ(er.coords().cols(), 3);
    EXPECT_EQ(Eigen::MatrixXd(er.coords()), gl::Spring().setSeed(2).compute(er));

    const auto rr = gg::RandomRegular(60, 4).setSeed(3).build();
    EXPECT_EQ(Eigen::MatrixXd(rr.coords()), gl::Spring().setSeed(3).compute(rr));

    const auto sbm = gg::StochasticBlockModel(60, 3, 0.4, 0.02).setSeed(5).build();
    EXPECT_EQ(Eigen::MatrixXd(sbm.coords()), gl::Spring().setSeed(5).compute(sbm));

    const auto ba = gg::BarabasiAlbert(100, 2).setSeed(4).build();
    EXPECT_EQ(Eigen::MatrixXd(ba.coords()), gl::ForceAtlas2().setSeed(4).compute(ba));

    const auto tree = gg::RandomTree(50).setSeed(1).build();
    EXPECT_EQ(Eigen::MatrixXd(tree.coords()), gl::Radial().compute(tree));
}

UTEST(LayoutAuto, SetLayoutAutoSetsTheDimensionAndTheSeed) {
    const auto flat = gg::ErdosRenyi(80, 0.05).setSeed(2).setLayout(gl::Auto().setDim(2)).build();
    ASSERT_EQ(flat.coords().rows(), 80);
    EXPECT_EQ(flat.coords().col(2).norm(), 0.0);
    EXPECT_EQ(Eigen::MatrixXd(flat.coords()), gl::Spring().setDim(2).setSeed(2).compute(flat));

    const auto seeded = gg::ErdosRenyi(80, 0.05).setSeed(2).setLayout(gl::Auto().setDim(2).setSeed(9)).build();
    EXPECT_EQ(Eigen::MatrixXd(seeded.coords()), gl::Spring().setDim(2).setSeed(9).compute(seeded));
    EXPECT_NE(Eigen::MatrixXd(seeded.coords()), Eigen::MatrixXd(flat.coords()));

    // the same graph, whatever the layout seed
    EXPECT_EQ(Eigen::MatrixXd(seeded.weights()), Eigen::MatrixXd(flat.weights()));
}

UTEST(LayoutAuto, FamiliesWithANaturalLayoutKeepIt) {
    const Eigen::MatrixXd natural = gg::Grid2d(4, 5).build().coords();
    ASSERT_EQ(natural.rows(), 20);
    EXPECT_EQ(Eigen::MatrixXd(gg::Grid2d(4, 5).setLayout(gl::Auto().setDim(3)).build().coords()), natural);
    EXPECT_EQ(Eigen::MatrixXd(gg::WattsStrogatz(30, 4, 0.1).setSeed(1).build().coords()), Eigen::MatrixXd(gg::WattsStrogatz(30, 4, 0.1).setSeed(1).setLayout(gl::Auto()).build().coords()));
}

UTEST(LayoutAuto, ClearLayoutDropsItAndSetLayoutAutoBringsItBack) {
    EXPECT_NE(gg::ErdosRenyi(40, 0.1).clearLayout().build().coords().rows(), 40);
    EXPECT_EQ(gg::ErdosRenyi(40, 0.1).clearLayout().setLayout(gl::Auto()).build().coords().rows(), 40);
    EXPECT_NE(gg::ErdosRenyi(40, 0.1).setLayout(gl::Auto()).clearLayout().build().coords().rows(), 40);
    // Auto after another layout replaces it
    const auto g = gg::ErdosRenyi(40, 0.1).setLayout(gl::Circular().setDim(2)).setLayout(gl::Auto().setDim(2)).build();
    EXPECT_EQ(Eigen::MatrixXd(g.coords()), gl::Spring().setDim(2).compute(g));
}

UTEST(LayoutAuto, ABigGraphHasNoDefaultLayoutButAnExplicitAutoStillLaysItOut) {
    constexpr std::uint32_t limit = gl::Auto::maxSpringNodes();
    const auto big = static_cast<Eigen::Index>(limit + 1);
    EXPECT_NE(gg::RandomTree(limit + 1).setSeed(1).build().coords().rows(), big);
    EXPECT_EQ(gg::RandomTree(limit + 1).setSeed(1).setLayout(gl::Auto()).build().coords().rows(), big);
    EXPECT_EQ(gg::RandomTree(limit).setSeed(1).build().coords().rows(), static_cast<Eigen::Index>(limit));
}

UTEST(LayoutAuto, StandaloneItGuessesFromTheShapeOfTheGraph) {
    const auto tree = gg::RandomTree(60).setSeed(2).clearLayout().build();
    EXPECT_EQ(gl::Auto().compute(tree), gl::Radial().compute(tree));

    const auto hubs = gg::BarabasiAlbert(200, 2).setSeed(3).clearLayout().build();
    EXPECT_EQ(gl::Auto().setSeed(7).compute(hubs), gl::ForceAtlas2().setSeed(7).compute(hubs));

    const auto ring = gg::Ring(50).clearLayout().build();
    EXPECT_EQ(gl::Auto().setDim(2).compute(ring), gl::Spring().setDim(2).compute(ring));

    const auto bigring = gg::Ring(gl::Auto::maxSpringNodes() + 1).clearLayout().build();
    EXPECT_EQ(gl::Auto().setDim(2).compute(bigring), gl::SparseStress().setDim(2).compute(bigring));

    const Eigen::MatrixXd empty = gl::Auto().compute(0, {});
    EXPECT_EQ(empty.rows(), 0);
    const Eigen::MatrixXd one = gl::Auto().compute(1, {});
    EXPECT_EQ(one.rows(), 1);
    EXPECT_TRUE(one.allFinite());
}

UTEST(LayoutAuto, DimensionsAndSettersFollowTheOtherLayouts) {
    EXPECT_EQ(gl::Auto().dim(), 0);
    EXPECT_EQ(gl::Auto().effectiveDim(), 3);
    EXPECT_EXCEPTION(gl::Auto().setDim(1), std::invalid_argument);
    EXPECT_FALSE(gl::Auto().hasSeed());
    EXPECT_EQ(gl::Auto().seedOr(5), 5u);
    EXPECT_EQ(gl::Auto().setSeed(0).seedOr(5), 0u);
    const auto edges = pathEdges(40);
    const Eigen::MatrixXd flat = gl::Auto().setDim(2).compute(40, edges);
    EXPECT_TRUE(flat.allFinite());
    EXPECT_EQ(flat.col(2).norm(), 0.0);
}

namespace {

// --- SparseStress ----------------------------------------------------------------------------------------------

// Full stress of a drawing, after the best uniform scaling.
double fullStress(const gsp::BaseGraph& graph, const Eigen::MatrixXd& x) {
    const auto n = static_cast<int>(x.rows());
    Eigen::MatrixXd d = Eigen::MatrixXd::Constant(n, n, 1e9);
    for (const auto& e : graph.edges()) d(e.source(), e.target()) = d(e.target(), e.source()) = 1.0;
    for (int m = 0; m < n; ++m)
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) d(i, j) = std::min(d(i, j), d(i, m) + d(m, j));
    double num = 0.0, den = 0.0;
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j) {
            const double r = (x.row(i) - x.row(j)).norm() / d(i, j);
            num += r;
            den += r * r;
        }
    const double pairs = 0.5 * n * (n - 1.0);
    return (pairs - num * num / den) / pairs;
}

}  // namespace

UTEST(LayoutSparseStress, IsCloseToTheFullStressLayout) {
    const auto grid = gg::Grid2d(20, 20).build();
    const auto tree = gg::RandomTree(400).setSeed(1).clearLayout().build();
    const auto ba = gg::BarabasiAlbert(400, 2).setSeed(1).clearLayout().build();
    for (const gsp::BaseGraph* g : {static_cast<const gsp::BaseGraph*>(&grid), static_cast<const gsp::BaseGraph*>(&tree),
                                    static_cast<const gsp::BaseGraph*>(&ba)}) {
        const double exact = fullStress(*g, gl::Stress().setDim(2).compute(*g));
        const double sparse = fullStress(*g, gl::SparseStress().setDim(2).compute(*g));
        const double few = fullStress(*g, gl::SparseStress().setDim(2).setPivots(20).compute(*g));
        std::cout << "stress exact=" << exact << " sparse100=" << sparse << " sparse20=" << few << std::endl;
        EXPECT_LT(sparse, 1.5 * exact + 0.01);
    }
}

UTEST(LayoutSparseStress, HandlesSmallDisconnectedAndBigGraphs) {
    EXPECT_EQ(gl::SparseStress().compute(0, {}).rows(), 0);
    EXPECT_EQ(gl::SparseStress().compute(1, {}).rows(), 1);
    EXPECT_TRUE(gl::SparseStress().compute(5, {}).allFinite());
    EXPECT_TRUE(gl::SparseStress().setPivots(2).compute(300, {}).allFinite());
    const auto ring = gg::Ring(20000).clearLayout().build();
    EXPECT_TRUE(gl::SparseStress().setIterations(5).compute(ring).allFinite());
    EXPECT_EXCEPTION(gl::SparseStress().setPivots(-1), std::invalid_argument);
    EXPECT_EXCEPTION(gl::SparseStress().setIterations(-1), std::invalid_argument);
    EXPECT_EXCEPTION(gl::SparseStress().setScale(0.0), std::invalid_argument);
}

// --- Spring with Barnes-Hut ------------------------------------------------------------------------------------

UTEST(LayoutSpringTheta, TheDefaultApproximationIsAsGoodAsTheExactRepulsion) {
    EXPECT_EQ(gl::Spring().theta(), 1.2);
    const auto grid = gg::Grid2d(20, 20).build();
    const double exact = fullStress(grid, gl::Spring().setDim(2).setTheta(0).compute(grid));
    const double fast = fullStress(grid, gl::Spring().setDim(2).compute(grid));
    EXPECT_LT(fast, 1.2 * exact + 0.01);
}

UTEST(LayoutSpringTheta, IsDeterministicAndValidated) {
    const auto edges = pathEdges(300);
    for (int dim : {2, 3}) EXPECT_EQ(gl::Spring().setDim(dim).compute(300, edges), gl::Spring().setDim(dim).compute(300, edges));
    EXPECT_TRUE(gl::Spring().setTheta(0.5).compute(300, {}).allFinite());
    EXPECT_EXCEPTION(gl::Spring().setTheta(-1.0), std::invalid_argument);
}

UTEST(LayoutThreads, TheCoordinatesDoNotDependOnTheNumberOfThreads) {
    const auto g = gg::BarabasiAlbert(1500, 2).setSeed(1).clearLayout().build();
    const auto check = [&](const gl::Layout& layout) {
        Eigen::MatrixXd one, four;
        {
            gsp::thread_scope scope(1);
            one = layout.compute(g);
        }
        const auto runs = gsp::detail::parallel_runs();
        {
            gsp::thread_scope scope(4);
            four = layout.compute(g);
        }
        EXPECT_GT(gsp::detail::parallel_runs(), runs);  // it did use threads
        EXPECT_EQ(one, four);
    };
    check(gl::Spring().setDim(2).setIterations(10));
    check(gl::Spring().setDim(3).setIterations(10));
    check(gl::ForceAtlas2().setDim(2).setIterations(10));
}

UTEST(LayoutAuto, BigGraphsGetSparseStressFromGeneratorsAndStandalone) {
    const std::uint32_t n = gl::Auto::maxForceAtlasNodes() + 1;
    const auto ba = gg::BarabasiAlbert(n, 2).setSeed(4).setLayout(gl::Auto().setDim(2)).build();
    EXPECT_EQ(Eigen::MatrixXd(ba.coords()), gl::SparseStress().setDim(2).setSeed(4).compute(ba));
    EXPECT_EQ(gl::Auto().setDim(2).setSeed(4).compute(ba), Eigen::MatrixXd(ba.coords()));
}

UTEST(GeneratorsEdgeGraph, BuildsTheSameGraphWithoutAMatrix) {
    auto generator = gg::BarabasiAlbert(80, 2);
    generator.setSeed(3);
    const auto sparse = generator.build();
    const gsp::EdgeGraph edges = generator.build<gsp::EdgeGraph>();
    static_assert(std::is_same_v<decltype(generator.build<gsp::EdgeGraph>()), gsp::EdgeGraph>);
    ASSERT_EQ(edges.numNodes(), 80u);
    EXPECT_EQ(Eigen::MatrixXd(edges.to<gsp::densematrix>().weights()), Eigen::MatrixXd(sparse.weights()));
    EXPECT_EQ(Eigen::MatrixXd(edges.coords()), Eigen::MatrixXd(sparse.coords()));
    EXPECT_EQ(gg::Ring(0).build<gsp::EdgeGraph>().numNodes(), 0u);
}

UTEST(LayoutComponents, AnIsolatedNodeStaysCloseToTheRest) {
    // a ring of 30 nodes and one node without edges
    gl::EdgeList edges;
    for (int i = 0; i < 30; ++i) edges.emplace_back(i, (i + 1) % 30, 1.0);
    const auto check = [&](const gl::Layout& layout) {
        const Eigen::MatrixXd x = layout.compute(31, edges);
        ASSERT_TRUE(x.allFinite());
        const Eigen::MatrixXd ring = x.topRows(30);
        const Eigen::RowVectorXd lo = ring.colwise().minCoeff(), hi = ring.colwise().maxCoeff();
        const double width = (hi - lo).maxCoeff();
        const double gap = (x.row(30) - x.row(30).cwiseMax(lo).cwiseMin(hi)).norm();
        EXPECT_GT(gap, 0.0);
        EXPECT_LT(gap, 0.5 * width);
        EXPECT_EQ(x, layout.compute(31, edges));
    };
    check(gl::Spring().setDim(2));
    check(gl::ForceAtlas2().setDim(2));
    check(gl::Stress().setDim(2));
    check(gl::SparseStress().setDim(2));
}

UTEST(LayoutComponents, NodesWithoutEdgesDoNotOverlap) {
    const Eigen::MatrixXd x = gl::Spring().setDim(2).compute(9, gl::EdgeList{});
    for (int i = 0; i < 9; ++i)
        for (int j = i + 1; j < 9; ++j) EXPECT_GT((x.row(i) - x.row(j)).norm(), 0.1);
    EXPECT_NEAR(x.cwiseAbs().maxCoeff(), 1.0, 1e-9);
}
