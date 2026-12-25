#include <cstdint>
#include <random>
#include <set>
#include <utility>
#include <vector>

#include <Eigen/Geometry>

#include "conftest.hpp"

#include "libgsp/Graph.h"
#include "libgsp/algorithms/ConvexHull.h"

namespace {

using gsp::algorithms::convexHull;
using Vertices = std::vector<std::uint32_t>;

gsp::SparseGraph withPoints(const Eigen::MatrixXd& xyz) {
    gsp::SparseGraph g(static_cast<std::uint32_t>(xyz.rows()));
    g.setCoords(xyz);
    return g;
}

// closed, outward oriented, and no point above any face
bool isHullOf(const gsp::algorithms::ConvexHull& h, const Eigen::MatrixXd& xyz) {
    std::set<std::pair<std::uint32_t, std::uint32_t>> edges;
    for (const auto& f : h.faces) {
        const Eigen::Vector3d a = xyz.row(f[0]), b = xyz.row(f[1]), c = xyz.row(f[2]);
        const Eigen::Vector3d n = (b - a).cross(c - a).normalized();
        for (Eigen::Index i = 0; i < xyz.rows(); ++i) {
            if (n.dot(Eigen::Vector3d(xyz.row(i)) - a) > 1e-7) return false;
        }
        for (int e = 0; e < 3; ++e) {
            if (!edges.insert({f[e], f[(e + 1) % 3]}).second) return false;
        }
    }
    for (const auto& [from, to] : edges) {
        if (!edges.count({to, from})) return false;
    }
    // Euler: V - E + F = 2
    return h.vertices.size() + h.faces.size() == edges.size() / 2 + 2;
}

}  // namespace

TEST(ConvexHull, SquareIsCounterClockwiseWithoutInnerPoints) {
    Eigen::MatrixXd p(7, 3);
    p << 0, 0, 0, 2, 2, 0, 2, 0, 0, 0, 2, 0, 1, 1, 0, 1, 0, 0, 2, 2, 0;
    const auto h = convexHull(withPoints(p));
    EXPECT_EQ(h.dimension, 2);
    EXPECT_TRUE(h.vertices == (Vertices{0, 2, 1, 3}) || h.vertices == (Vertices{0, 2, 6, 3}));
}

TEST(ConvexHull, Degenerate) {
    Eigen::MatrixXd line(4, 3);
    line << 1, 1, 1, 3, 3, 3, 0, 0, 0, 2, 2, 2;
    const auto h = convexHull(withPoints(line));
    EXPECT_EQ(h.dimension, 1);
    EXPECT_TRUE(h.vertices == (Vertices{1, 2}));
    EXPECT_EQ(convexHull(withPoints(Eigen::MatrixXd::Ones(3, 3))).dimension, 0);
    EXPECT_EQ(convexHull(withPoints(line), Vertices{}).dimension, -1);
    EXPECT_THROW(convexHull(withPoints(line), Vertices{9}), std::out_of_range);
    EXPECT_THROW(convexHull(gsp::SparseGraph(2)), std::invalid_argument);
}

TEST(ConvexHull, CubeGridKeepsOnlyCorners) {
    Eigen::MatrixXd p(125, 3);
    for (int i = 0; i < 125; ++i) p.row(i) << i % 5, (i / 5) % 5, i / 25;
    const auto h = convexHull(withPoints(p));
    EXPECT_EQ(h.dimension, 3);
    EXPECT_EQ(h.vertices.size(), 8u);
    EXPECT_EQ(h.faces.size(), 12u);
    EXPECT_TRUE(isHullOf(h, p));
}

TEST(ConvexHull, RandomPointsInBallSphereAndLattice) {
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> real(-1.0, 1.0);
    std::uniform_int_distribution<int> lattice(0, 3);
    bool ok = true;
    for (int trial = 0; trial < 300; ++trial) {
        const int n = 8 + trial % 90, kind = trial % 3;
        Eigen::MatrixXd p(n, 3);
        for (int i = 0; i < n; ++i) {
            for (int k = 0; k < 3; ++k) p(i, k) = kind == 2 ? lattice(rng) : real(rng);
            if (kind == 1) p.row(i).normalize();
        }
        const auto h = convexHull(withPoints(p));
        if (h.dimension == 3) ok = ok && isHullOf(h, p);
    }
    EXPECT_TRUE(ok);
}
