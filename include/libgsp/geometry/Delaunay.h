// 2D Delaunay triangulation of coplanar points: a sweep triangulation followed by Lawson edge flips.
// Tolerance based (no exact predicates). Worst case O(n^2).
#ifndef LIBGSP_GEOMETRY_DELAUNAY_H
#define LIBGSP_GEOMETRY_DELAUNAY_H
#pragma once

#include <algorithm>
#include <array>
#include <numeric>
#include <set>
#include <unordered_map>
#include <utility>

#include "libgsp/geometry/Points.h"

namespace gsp::geometry {

struct Delaunay {
    /// Counter-clockwise. Empty when all points are on one line.
    std::vector<std::array<std::uint32_t, 3>> triangles;
    /// Unique pairs (i < j), sorted: the edges of the graph. For points on a line, the chain along it.
    std::vector<std::pair<std::uint32_t, std::uint32_t>> edges;
};

/// Of points that coincide only one is used. Throws std::invalid_argument for points that are not in one plane.
inline Delaunay delaunay(const Eigen::Ref<const PointMat>& points) {
    const auto p = detail::toPoints(points);
    Delaunay result;
    if (p.size() < 2) return result;

    const Eigen::Vector3d low = points.colwise().minCoeff(), high = points.colwise().maxCoeff();
    const double eps = 1e-10 * (high - low).norm();

    // the plane of the points
    std::size_t far = 0, off = 0;
    for (std::size_t i = 1; i < p.size(); ++i)
        if ((p[i] - p[0]).norm() > (p[far] - p[0]).norm()) far = i;
    if ((p[far] - p[0]).norm() <= eps) return result;
    const Eigen::Vector3d u = (p[far] - p[0]).normalized();
    for (std::size_t i = 1; i < p.size(); ++i)
        if ((p[i] - p[0]).cross(u).norm() > (p[off] - p[0]).cross(u).norm()) off = i;
    Eigen::Vector3d x = u, y = Eigen::Vector3d::Zero();
    if ((p[off] - p[0]).cross(u).norm() > eps) {
        const Eigen::Vector3d normal = u.cross(p[off] - p[0]).normalized();
        for (const auto& point : p)
            if (std::abs(normal.dot(point - p[0])) > eps)
                throw std::invalid_argument("delaunay: only points in one plane are supported");
        detail::planeAxes(normal, x, y);
    }

    std::vector<Eigen::Vector2d> q(p.size());
    for (std::size_t i = 0; i < p.size(); ++i) q[i] = {x.dot(p[i] - p[0]), y.dot(p[i] - p[0])};
    std::vector<std::uint32_t> order(p.size());
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](std::uint32_t i, std::uint32_t j) {
        return q[i].x() != q[j].x() ? q[i].x() < q[j].x() : q[i].y() < q[j].y();
    });
    std::vector<std::uint32_t> s;  // without coincident points
    for (const auto i : order) {
        bool seen = false;
        for (auto it = s.rbegin(); !seen && it != s.rend() && q[i].x() - q[*it].x() <= eps; ++it)
            seen = (q[i] - q[*it]).norm() <= eps;
        if (!seen) s.push_back(i);
    }

    // signed distance of c from the line a -> b, positive on the left
    const auto side = [&](std::uint32_t a, std::uint32_t b, std::uint32_t c) {
        const Eigen::Vector2d ab = q[b] - q[a], ac = q[c] - q[a];
        return (ab.x() * ac.y() - ab.y() * ac.x()) / ab.norm();
    };

    std::size_t k = 2;
    while (k < s.size() && std::abs(side(s[0], s[1], s[k])) <= eps) ++k;
    if (k >= s.size()) {  // all on a line
        for (std::size_t i = 0; i + 1 < s.size(); ++i) result.edges.emplace_back(std::minmax(s[i], s[i + 1]));
        std::sort(result.edges.begin(), result.edges.end());
        return result;
    }

    auto& t = result.triangles;
    std::unordered_map<std::uint64_t, std::size_t> owner;  // directed edge -> triangle
    const auto key = [](std::uint32_t a, std::uint32_t b) { return (static_cast<std::uint64_t>(a) << 32) | b; };
    const auto setTriangle = [&](std::size_t f, std::uint32_t a, std::uint32_t b, std::uint32_t c) {
        t[f] = {a, b, c};
        owner[key(a, b)] = owner[key(b, c)] = owner[key(c, a)] = f;
    };
    const auto add = [&](std::uint32_t a, std::uint32_t b, std::uint32_t c) {
        t.emplace_back();
        setTriangle(t.size() - 1, a, b, c);
    };

    // the hull as a counter-clockwise ring
    std::vector<std::uint32_t> next(p.size()), prev(p.size());
    const auto link = [&](std::uint32_t a, std::uint32_t b) { next[a] = b, prev[b] = a; };

    // first fan: the collinear prefix s[0..k) and s[k]
    const bool left = side(s[0], s[1], s[k]) > 0;
    for (std::size_t i = 0; i + 1 < k; ++i) {
        if (left) add(s[i], s[i + 1], s[k]), link(s[i], s[i + 1]);
        else add(s[i + 1], s[i], s[k]), link(s[i + 1], s[i]);
    }
    if (left) link(s[k - 1], s[k]), link(s[k], s[0]);
    else link(s[0], s[k]), link(s[k], s[k - 1]);

    // every later point is outside the hull and sees the edges around the previous one
    std::uint32_t last = s[k];
    for (std::size_t i = k + 1; i < s.size(); ++i) {
        const std::uint32_t point = s[i];
        std::uint32_t end = last, begin = last;
        while (side(end, next[end], point) < -eps) add(end, point, next[end]), end = next[end];
        while (side(prev[begin], begin, point) < -eps) add(prev[begin], point, begin), begin = prev[begin];
        link(begin, point);
        link(point, end);
        last = point;
    }

    // Lawson: flip every edge whose opposite vertex is inside the circumcircle
    const auto inCircle = [&](std::uint32_t a, std::uint32_t b, std::uint32_t c, std::uint32_t d) {
        const Eigen::Vector2d u1 = q[a] - q[d], u2 = q[b] - q[d], u3 = q[c] - q[d];
        const double t1 = u1.squaredNorm() * (u2.x() * u3.y() - u2.y() * u3.x());
        const double t2 = u2.squaredNorm() * (u3.x() * u1.y() - u3.y() * u1.x());
        const double t3 = u3.squaredNorm() * (u1.x() * u2.y() - u1.y() * u2.x());
        return t1 + t2 + t3 > 1e-12 * (std::abs(t1) + std::abs(t2) + std::abs(t3));
    };
    std::vector<std::pair<std::uint32_t, std::uint32_t>> stack;
    for (const auto& f : t)
        for (int e = 0; e < 3; ++e) stack.emplace_back(f[e], f[(e + 1) % 3]);
    while (!stack.empty()) {
        const auto [a, b] = stack.back();
        stack.pop_back();
        const auto one = owner.find(key(a, b)), two = owner.find(key(b, a));
        if (one == owner.end() || two == owner.end()) continue;  // flipped away, or on the hull
        const std::size_t f = one->second, g = two->second;
        const auto opposite = [&](std::size_t face, std::uint32_t from) {
            for (int e = 0; e < 3; ++e)
                if (t[face][e] == from) return t[face][(e + 2) % 3];
            return from;
        };
        const std::uint32_t c = opposite(f, a), d = opposite(g, b);
        if (!inCircle(a, b, c, d) || side(c, d, b) <= eps || side(d, c, a) <= eps) continue;
        owner.erase(key(a, b));
        owner.erase(key(b, a));
        setTriangle(f, c, a, d);
        setTriangle(g, d, b, c);
        stack.insert(stack.end(), {{c, a}, {a, d}, {d, b}, {b, c}});
    }

    std::set<std::pair<std::uint32_t, std::uint32_t>> edges;
    for (const auto& f : t)
        for (int e = 0; e < 3; ++e) edges.insert(std::minmax(f[e], f[(e + 1) % 3]));
    result.edges.assign(edges.begin(), edges.end());
    return result;
}

}  // namespace gsp::geometry

#endif  // LIBGSP_GEOMETRY_DELAUNAY_H
