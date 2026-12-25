// Convex hull of the vertex coordinates of a graph: monotone chain in a plane, quickhull in space.
#ifndef LIBGSP_ALGORITHMS_CONVEXHULL_H
#define LIBGSP_ALGORITHMS_CONVEXHULL_H
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include <Eigen/Geometry>

#include "libgsp/BaseGraph.h"

namespace gsp::algorithms {

struct ConvexHull {
    /// Affine dimension of the points: -1 (none), 0 (one point), 1 (segment), 2 (polygon), 3 (polyhedron).
    int dimension = -1;
    /// Vertices on the hull. A polygon is listed counter-clockwise (seen from +z, or +y / +x for a vertical plane);
    /// otherwise the indices are in increasing order.
    std::vector<std::uint32_t> vertices;
    /// dimension 3 only: triangles, counter-clockwise seen from outside. A flat side is split into several.
    std::vector<std::array<std::uint32_t, 3>> faces;
};

namespace detail {

using Ids = std::vector<std::uint32_t>;

class HullBuilder {
public:
    HullBuilder(std::vector<Eigen::Vector3d> points, Ids ids) : p_(std::move(points)), ids_(std::move(ids)) {}

    ConvexHull build() {
        ConvexHull hull;
        const std::uint32_t n = static_cast<std::uint32_t>(p_.size());
        if (n == 0) return hull;

        std::uint32_t a = 0;
        Eigen::Vector3d low = p_[0], high = p_[0];
        for (std::uint32_t i = 1; i < n; ++i) {
            if (less(i, a)) a = i;
            low = low.cwiseMin(p_[i]);
            high = high.cwiseMax(p_[i]);
        }
        eps_ = 1e-10 * (high - low).norm();

        const std::uint32_t b = farthest([&](std::uint32_t i) { return (p_[i] - p_[a]).norm(); });
        if ((p_[b] - p_[a]).norm() <= eps_) return finish(hull, 0, {a});

        const Eigen::Vector3d u = (p_[b] - p_[a]).normalized();
        const auto fromLine = [&](std::uint32_t i) { return (p_[i] - p_[a]).cross(u).norm(); };
        const std::uint32_t c = farthest(fromLine);
        if (fromLine(c) <= eps_) return finish(hull, 1, {a, b});

        Eigen::Vector3d normal = u.cross(p_[c] - p_[a]).normalized();
        const auto fromPlane = [&](std::uint32_t i) { return std::abs(normal.dot(p_[i] - p_[a])); };
        const std::uint32_t d = farthest(fromPlane);
        if (fromPlane(d) <= eps_) return polygon(hull, a, normal);

        polyhedron(hull, {a, b, c, d});
        return hull;
    }

private:
    struct Face {
        std::array<std::uint32_t, 3> v;
        Eigen::Vector3d normal;
        Ids outside;
        bool alive = true;
    };

    bool less(std::uint32_t i, std::uint32_t j) const {
        return std::lexicographical_compare(p_[i].data(), p_[i].data() + 3, p_[j].data(), p_[j].data() + 3);
    }

    // The point of largest score. Ties go to the lexicographically smallest one, which is a corner of the tied set,
    // so points inside a flat side or an edge are not picked.
    template <class Score>
    std::uint32_t farthest(Score&& score, const Ids* among = nullptr) const {
        const std::size_t count = among ? among->size() : p_.size();
        double best = -std::numeric_limits<double>::infinity();
        for (std::size_t k = 0; k < count; ++k) best = std::max(best, score(among ? (*among)[k] : static_cast<std::uint32_t>(k)));
        std::optional<std::uint32_t> out;
        for (std::size_t k = 0; k < count; ++k) {
            const std::uint32_t i = among ? (*among)[k] : static_cast<std::uint32_t>(k);
            if (score(i) >= best - eps_ && (!out || less(i, *out))) out = i;
        }
        return *out;
    }

    ConvexHull finish(ConvexHull& hull, int dimension, const Ids& local) const {
        hull.dimension = dimension;
        for (const auto i : local) hull.vertices.push_back(ids_[i]);
        std::sort(hull.vertices.begin(), hull.vertices.end());
        return hull;
    }

    // Andrew's monotone chain on the points projected to their plane.
    ConvexHull polygon(ConvexHull& hull, std::uint32_t origin, Eigen::Vector3d normal) const {
        for (int axis = 2; axis >= 0; --axis) {
            if (std::abs(normal[axis]) > 1e-9) {
                if (normal[axis] < 0) normal = -normal;
                break;
            }
        }
        Eigen::Vector3d x = Eigen::Vector3d::UnitX() - normal.x() * normal;
        if (x.norm() < 1e-6) x = Eigen::Vector3d::UnitY() - normal.y() * normal;
        x.normalize();
        const Eigen::Vector3d y = normal.cross(x);

        std::vector<Eigen::Vector2d> q(p_.size());
        for (std::size_t i = 0; i < p_.size(); ++i) q[i] = {x.dot(p_[i] - p_[origin]), y.dot(p_[i] - p_[origin])};
        Ids order(p_.size());
        std::iota(order.begin(), order.end(), 0u);
        std::sort(order.begin(), order.end(), [&](std::uint32_t i, std::uint32_t j) {
            return q[i].x() != q[j].x() ? q[i].x() < q[j].x() : q[i].y() < q[j].y();
        });

        // true if b is left of the chord o-c, or on it (then b is not a corner)
        const auto redundant = [&](std::uint32_t o, std::uint32_t b, std::uint32_t c) {
            const Eigen::Vector2d ob = q[b] - q[o], oc = q[c] - q[o];
            return ob.x() * oc.y() - ob.y() * oc.x() <= eps_ * oc.norm();
        };
        Ids chain;
        const auto half = [&](auto first, auto last) {
            const std::size_t base = chain.size();
            for (auto it = first; it != last; ++it) {
                while (chain.size() >= base + 2 && redundant(chain[chain.size() - 2], chain.back(), *it)) chain.pop_back();
                chain.push_back(*it);
            }
            chain.pop_back();  // the first point of the other half
        };
        half(order.begin(), order.end());
        half(order.rbegin(), order.rend());

        hull.dimension = 2;
        for (const auto i : chain) hull.vertices.push_back(ids_[i]);
        return hull;
    }

    static std::uint64_t key(std::uint32_t from, std::uint32_t to) {
        return (static_cast<std::uint64_t>(from) << 32) | to;
    }

    double height(const Face& f, std::uint32_t i) const { return f.normal.dot(p_[i] - p_[f.v[0]]); }

    std::size_t addFace(std::uint32_t a, std::uint32_t b, std::uint32_t c) {
        Face f{{a, b, c}, (p_[b] - p_[a]).cross(p_[c] - p_[a]).normalized(), {}, true};
        const std::size_t index = faces_.size();
        faces_.push_back(std::move(f));
        owner_[key(a, b)] = owner_[key(b, c)] = owner_[key(c, a)] = index;
        return index;
    }

    void assign(const Ids& points, std::size_t firstFace) {
        for (const auto i : points) {
            for (std::size_t f = firstFace; f < faces_.size(); ++f) {
                if (faces_[f].alive && height(faces_[f], i) > eps_) {
                    faces_[f].outside.push_back(i);
                    break;
                }
            }
        }
    }

    void polyhedron(ConvexHull& hull, std::array<std::uint32_t, 4> s) {
        // orient the first tetrahedron so that s[3] is below (s0, s1, s2)
        if ((p_[s[1]] - p_[s[0]]).cross(p_[s[2]] - p_[s[0]]).dot(p_[s[3]] - p_[s[0]]) > 0) std::swap(s[1], s[2]);
        addFace(s[0], s[1], s[2]);
        addFace(s[0], s[3], s[1]);
        addFace(s[1], s[3], s[2]);
        addFace(s[2], s[3], s[0]);
        Ids all(p_.size());
        std::iota(all.begin(), all.end(), 0u);
        assign(all, 0);

        // faces_ grows while it is walked: new faces come after the current one
        for (std::size_t current = 0; current < faces_.size(); ++current) {
            if (!faces_[current].alive || faces_[current].outside.empty()) continue;
            const Face& base = faces_[current];
            const std::uint32_t apex = farthest([&](std::uint32_t i) { return height(base, i); }, &base.outside);

            // flood the faces the apex sees; the edges where the flood stops are the horizon
            std::vector<std::size_t> stack{current};
            std::vector<std::pair<std::uint32_t, std::uint32_t>> horizon;
            Ids orphans;
            faces_[current].alive = false;
            while (!stack.empty()) {
                const std::size_t f = stack.back();
                stack.pop_back();
                orphans.insert(orphans.end(), faces_[f].outside.begin(), faces_[f].outside.end());
                faces_[f].outside.clear();
                for (int e = 0; e < 3; ++e) {
                    const std::uint32_t from = faces_[f].v[e], to = faces_[f].v[(e + 1) % 3];
                    const std::size_t next = owner_.at(key(to, from));
                    // a face already removed in this round still owns its edges
                    if (!faces_[next].alive) continue;
                    if (height(faces_[next], apex) > eps_) {
                        faces_[next].alive = false;
                        stack.push_back(next);
                    } else {
                        horizon.emplace_back(from, to);
                    }
                }
            }
            const std::size_t first = faces_.size();
            for (const auto& [from, to] : horizon) addFace(from, to, apex);
            orphans.erase(std::remove(orphans.begin(), orphans.end(), apex), orphans.end());
            assign(orphans, first);
        }

        hull.dimension = 3;
        std::vector<char> used(p_.size(), 0);
        for (const auto& f : faces_) {
            if (!f.alive) continue;
            hull.faces.push_back({ids_[f.v[0]], ids_[f.v[1]], ids_[f.v[2]]});
            for (const auto i : f.v) used[i] = 1;
        }
        for (std::size_t i = 0; i < p_.size(); ++i) {
            if (used[i]) hull.vertices.push_back(ids_[i]);
        }
        std::sort(hull.vertices.begin(), hull.vertices.end());
    }

    std::vector<Eigen::Vector3d> p_;
    Ids ids_;
    double eps_ = 0.0;
    std::vector<Face> faces_;
    std::unordered_map<std::uint64_t, std::size_t> owner_;  // directed edge -> the face it belongs to
};

}  // namespace detail

/// Hull of the coordinates of `nodes` (all vertices if not given). Throws std::invalid_argument when the graph has no
/// coordinates or they are not finite, std::out_of_range for a vertex that does not exist.
inline ConvexHull convexHull(const BaseGraph& graph, const std::optional<std::vector<std::uint32_t>>& nodes = std::nullopt) {
    const auto& coords = graph.coords();
    if (graph.numNodes() > 0 && coords.rows() != static_cast<Eigen::Index>(graph.numNodes()))
        throw std::invalid_argument("convex hull: the graph has no coordinates");

    detail::Ids ids;
    if (nodes) {
        ids = *nodes;
    } else {
        ids.resize(graph.numNodes());
        std::iota(ids.begin(), ids.end(), 0u);
    }
    std::vector<Eigen::Vector3d> points;
    points.reserve(ids.size());
    for (const auto i : ids) {
        if (i >= graph.numNodes()) throw std::out_of_range("convex hull: vertex out of range");
        points.emplace_back(coords(i, 0), coords(i, 1), coords(i, 2));
        if (!points.back().allFinite()) throw std::invalid_argument("convex hull: coordinates must be finite");
    }
    return detail::HullBuilder(std::move(points), std::move(ids)).build();
}

}  // namespace gsp::algorithms

#endif  // LIBGSP_ALGORITHMS_CONVEXHULL_H
