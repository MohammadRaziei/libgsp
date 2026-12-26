#include <cstdint>
#include <random>
#include <set>
#include <utility>
#include <vector>

#include <Eigen/Geometry>

#include "conftest.hpp"

#include "libgsp/geometry/BoundingBox.h"
#include "libgsp/geometry/ConvexHull.h"
#include "libgsp/geometry/Delaunay.h"

namespace {

using namespace gsp::geometry;
using Vertices = std::vector<std::uint32_t>;

// closed, outward oriented, and no point above any face
bool isHullOf(const gsp::geometry::ConvexHull& h, const Eigen::MatrixXd& xyz) {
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

UTEST(ConvexHull, SquareIsCounterClockwiseWithoutInnerPoints) {
    Eigen::MatrixXd p(7, 3);
    p << 0, 0, 0, 2, 2, 0, 2, 0, 0, 0, 2, 0, 1, 1, 0, 1, 0, 0, 2, 2, 0;
    const auto h = convexHull(p);
    EXPECT_EQ(h.dimension, 2);
    EXPECT_TRUE(h.vertices == (Vertices{0, 2, 1, 3}) || h.vertices == (Vertices{0, 2, 6, 3}));
}

UTEST(ConvexHull, Degenerate) {
    Eigen::MatrixXd line(4, 3);
    line << 1, 1, 1, 3, 3, 3, 0, 0, 0, 2, 2, 2;
    const auto h = convexHull(line);
    EXPECT_EQ(h.dimension, 1);
    EXPECT_TRUE(h.vertices == (Vertices{1, 2}));
    EXPECT_EQ(convexHull(Eigen::MatrixXd::Ones(3, 3)).dimension, 0);
    EXPECT_EQ(convexHull(PointMat(0, 3)).dimension, -1);
}

UTEST(ConvexHull, CubeGridKeepsOnlyCorners) {
    Eigen::MatrixXd p(125, 3);
    for (int i = 0; i < 125; ++i) p.row(i) << i % 5, (i / 5) % 5, i / 25;
    const auto h = convexHull(p);
    EXPECT_EQ(h.dimension, 3);
    EXPECT_EQ(h.vertices.size(), 8u);
    EXPECT_EQ(h.faces.size(), 12u);
    EXPECT_TRUE(isHullOf(h, p));
    EXPECT_NEAR(h.volume, 64.0, 1e-9);
    EXPECT_NEAR(h.area, 96.0, 1e-9);
}

UTEST(ConvexHull, RandomPointsInBallSphereAndLattice) {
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
        const auto h = convexHull(p);
        if (h.dimension == 3) ok = ok && isHullOf(h, p);
    }
    EXPECT_TRUE(ok);
}

UTEST(ConvexHull, SquareMeasuresAndBoundingBox) {
    Eigen::MatrixXd p(4, 3);
    p << 1, 1, 0, 3, 1, 0, 3, 4, 0, 1, 4, 0;
    const auto h = convexHull(p);
    EXPECT_NEAR(h.area, 6.0, 1e-12);
    EXPECT_NEAR(h.length, 10.0, 1e-12);
    const auto box = boundingBox(p);
    EXPECT_TRUE(box.size().isApprox(Eigen::Vector3d(2, 3, 0)));
    EXPECT_EXCEPTION(boundingBox(PointMat(0, 3)), std::invalid_argument);
}

UTEST(Delaunay, EmptyCirclesAndFullCover) {
    std::mt19937 rng(11);
    std::uniform_real_distribution<double> real(-1.0, 1.0);
    std::uniform_int_distribution<int> lattice(0, 5);
    bool ok = true;
    for (int trial = 0; trial < 400; ++trial) {
        const int n = 3 + trial % 80;
        Eigen::MatrixXd p = Eigen::MatrixXd::Zero(n, 3);
        for (int i = 0; i < n; ++i)
            for (int k = 0; k < 2; ++k) p(i, k) = trial % 2 ? lattice(rng) : real(rng);
        const auto d = delaunay(p);
        const auto h = convexHull(p);
        double area = 0;
        for (const auto& f : d.triangles) {
            const Eigen::Vector3d a = p.row(f[0]), b = p.row(f[1]), c = p.row(f[2]);
            const Eigen::Vector3d u = b - a, v = c - a;
            const double twice = u.x() * v.y() - u.y() * v.x();
            ok = ok && twice > 0;
            area += 0.5 * twice;
            const Eigen::Vector3d o = a + Eigen::Vector3d(v.y() * u.squaredNorm() - u.y() * v.squaredNorm(),
                                                          u.x() * v.squaredNorm() - v.x() * u.squaredNorm(), 0) / (2 * twice);
            for (int i = 0; i < n; ++i)
                ok = ok && (Eigen::Vector3d(p.row(i)) - o).norm() >= (a - o).norm() * (1 - 1e-7);
        }
        ok = ok && std::abs(area - h.area) < 1e-7;
    }
    EXPECT_TRUE(ok);
}

UTEST(Delaunay, LineAndNonPlanar) {
    Eigen::MatrixXd line(3, 3);
    line << 2, 2, 0, 0, 0, 0, 1, 1, 0;
    const auto d = delaunay(line);
    EXPECT_TRUE(d.triangles.empty());
    EXPECT_EQ(d.edges.size(), 2u);
    Eigen::MatrixXd solid(4, 3);
    solid << 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1;
    EXPECT_EXCEPTION(delaunay(solid), std::invalid_argument);
}
