//
// Barnes-Hut tree shared by the force-directed layouts (Spring, ForceAtlas2).  Not part of the public interface.
//

#ifndef LIBGSP_SOURCES_LAYOUTBARNESHUT_H
#define LIBGSP_SOURCES_LAYOUTBARNESHUT_H
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace gsp::layout::detail {

/// A floor of the time one core needs for the repulsion on one node, for gsp::utils::parallel_for.
inline constexpr double kBarnesHutNsPerNode = 500.0;

// Barnes-Hut tree over weighted points in D dimensions (a quadtree for 2, an octree for 3).  A cell keeps the total
// mass and the centre of mass of its points; a leaf holds one point (points that coincide share a leaf).
template <int D>
class Tree {
public:
    void build(const std::vector<double>& pos, const std::vector<double>& mass) {
        pos_ = &pos;
        mass_ = &mass;
        const std::size_t n = mass.size();
        double lo[D], hi[D];
        for (int d = 0; d < D; ++d) lo[d] = hi[d] = pos[d];
        for (std::size_t i = 1; i < n; ++i) {
            for (int d = 0; d < D; ++d) {
                lo[d] = std::min(lo[d], pos[i * D + d]);
                hi[d] = std::max(hi[d], pos[i * D + d]);
            }
        }
        double extent = 1e-9;
        for (int d = 0; d < D; ++d) extent = std::max(extent, hi[d] - lo[d]);
        double centre[D];
        for (int d = 0; d < D; ++d) centre[d] = 0.5 * (lo[d] + hi[d]);
        cells_.clear();
        cells_.reserve(2 * n + 1);
        newCell(centre, 0.5 * extent * 1.000001);
        for (std::size_t i = 0; i < n; ++i) insert(static_cast<int>(i));
    }

    // Repulsion on point `i`, added to f[0..D-1]: kr * m_i * m_cell / d, away from the cell.  A distance below
    // `min_distance` counts as `min_distance` in the strength of the force.
    void repulsion(int i, double kr, double theta, double* f, double min_distance = 0.0) const {
        const double* p = &(*pos_)[static_cast<std::size_t>(i) * D];
        const double mi = (*mass_)[i], theta2 = theta * theta;
        int stack[1024];
        int top = 0;
        stack[top++] = 0;
        while (top > 0) {
            const Cell& c = cells_[stack[--top]];
            if (c.mass <= 0.0) continue;
            if (c.isLeaf() && c.body == i) continue;  // the point itself
            double delta[D], d2 = 0.0;
            bool holds_point = true;
            for (int d = 0; d < D; ++d) {
                delta[d] = p[d] - c.com[d];
                d2 += delta[d] * delta[d];
                holds_point = holds_point && std::abs(p[d] - c.centre[d]) <= c.half;
            }
            // a cell is opened when it holds the point (its centre of mass includes the point) or is too close
            if (!c.isLeaf() && (holds_point || 4.0 * c.half * c.half >= theta2 * d2)) {
                for (int q = 0; q < kChildren; ++q)
                    if (c.child[q] >= 0 && top < 1024) stack[top++] = c.child[q];
                continue;
            }
            if (d2 < 1e-18) continue;  // points that coincide exert no force on each other
            const double force = kr * mi * c.mass / std::max(d2, min_distance * min_distance);
            for (int d = 0; d < D; ++d) f[d] += force * delta[d];
        }
    }

private:
    static constexpr int kChildren = 1 << D;

    struct Cell {
        double centre[D];
        double half;      // half width of the cube
        double com[D];    // centre of mass
        double mass = 0.0;
        int child[kChildren];
        int body = -1;  // the point of a leaf
        Cell() {
            for (auto& c : child) c = -1;
            for (auto& c : com) c = 0.0;
        }
        [[nodiscard]] bool isLeaf() const {
            for (int c : child)
                if (c >= 0) return false;
            return true;
        }
    };

    int newCell(const double* centre, double half) {
        Cell c;
        for (int d = 0; d < D; ++d) c.centre[d] = centre[d];
        c.half = half;
        cells_.push_back(c);
        return static_cast<int>(cells_.size()) - 1;
    }

    static int octant(const Cell& c, const double* p) {
        int q = 0;
        for (int d = 0; d < D; ++d)
            if (p[d] >= c.centre[d]) q |= 1 << d;
        return q;
    }

    int childFor(int cell, int q) {
        if (cells_[cell].child[q] >= 0) return cells_[cell].child[q];
        const double h = 0.5 * cells_[cell].half;
        double centre[D];
        for (int d = 0; d < D; ++d) centre[d] = cells_[cell].centre[d] + ((q >> d) & 1 ? h : -h);
        const int id = newCell(centre, h);
        cells_[cell].child[q] = id;
        return id;
    }

    static void addMass(Cell& c, const double* p, double m) {
        const double total = c.mass + m;
        for (int d = 0; d < D; ++d) c.com[d] = (c.com[d] * c.mass + p[d] * m) / total;
        c.mass = total;
    }

    void insert(int i) {
        const double* p = &(*pos_)[static_cast<std::size_t>(i) * D];
        const double m = (*mass_)[i];
        int cur = 0;
        for (;;) {
            const bool was_empty = cells_[cur].mass <= 0.0;
            addMass(cells_[cur], p, m);
            if (cells_[cur].isLeaf()) {
                if (was_empty) {
                    cells_[cur].body = i;
                    return;
                }
                // occupied leaf: points that (almost) coincide, or a cell too small to split, share the leaf
                const int other = cells_[cur].body;
                const double* po = &(*pos_)[static_cast<std::size_t>(other) * D];
                bool same = other >= 0;
                for (int d = 0; d < D && same; ++d) same = std::abs(po[d] - p[d]) < 1e-12;
                if (same || cells_[cur].half < 1e-12) return;
                // split: the old point moves into a child, then the new one descends
                cells_[cur].body = -1;
                const int moved = childFor(cur, octant(cells_[cur], po));
                cells_[moved].body = other;
                cells_[moved].mass = (*mass_)[other];
                for (int d = 0; d < D; ++d) cells_[moved].com[d] = po[d];
            }
            cur = childFor(cur, octant(cells_[cur], p));
        }
    }

    const std::vector<double>* pos_ = nullptr;
    const std::vector<double>* mass_ = nullptr;
    std::vector<Cell> cells_;
};

}  // namespace gsp::layout::detail

#endif  // LIBGSP_SOURCES_LAYOUTBARNESHUT_H
