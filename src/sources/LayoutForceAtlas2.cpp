// ForceAtlas2 layout (gsp::layout::ForceAtlas2), see include/libgsp/layout/Layout.h.
//
// Jacomy, Venturini, Heymann, Bastian: "ForceAtlas2, a Continuous Graph Layout Algorithm for Handy Network
// Visualization Designed for the Gephi Software", PLoS ONE 9(6), 2014.

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "LayoutDetail.h"
#include "libgsp/layout/Layout.h"
#include "libgsp/utils/Random.h"

namespace gsp::layout {

namespace {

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

    // Repulsion on point `i`, added to f[0..D-1]: kr * m_i * m_cell / d, away from the cell.
    void repulsion(int i, double kr, double theta, double* f) const {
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
            const double force = kr * mi * c.mass / d2;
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

template <int D>
std::vector<double> run(std::uint32_t n, const std::vector<detail::Edge>& edges, const ForceAtlas2& cfg) {
    // masses: degree + 1; edge strengths w^delta (a non-positive weight pulls with nothing)
    std::vector<double> mass(n, 1.0), strength(edges.size());
    for (const auto& e : edges) {
        mass[e.a] += 1.0;
        mass[e.b] += 1.0;
    }
    for (std::size_t k = 0; k < edges.size(); ++k) {
        const double w = edges[k].w, delta = cfg.edgeWeightInfluence();
        strength[k] = delta == 1.0 ? std::max(w, 0.0) : (w > 0.0 ? std::pow(w, delta) : 0.0);
    }

    // start: uniform in a cube whose volume grows with the number of nodes
    const std::size_t total = static_cast<std::size_t>(n) * D;
    std::vector<double> pos(total), force(total), old_force(total, 0.0);
    {
        DeterministicRandom rng({cfg.seed()});
        const double side = 2.0 * std::pow(static_cast<double>(n), 1.0 / D);
        for (auto& x : pos) x = (rng.uniform() - 0.5) * side;
    }

    Tree<D> tree;
    double speed = 1.0, speed_efficiency = 1.0;
    constexpr double kJitterTolerance = 1.0, kMinSpeedEfficiency = 0.05, kMaxRise = 0.5, kMaxJitter = 10.0;
    const double kr = cfg.scalingRatio(), theta = cfg.theta();

    for (int it = 0; it < cfg.iterations(); ++it) {
        std::fill(force.begin(), force.end(), 0.0);

        // repulsion
        if (theta > 0.0) {
            tree.build(pos, mass);
            for (std::uint32_t i = 0; i < n; ++i) tree.repulsion(static_cast<int>(i), kr, theta, &force[static_cast<std::size_t>(i) * D]);
        } else {
            for (std::uint32_t i = 0; i < n; ++i) {
                for (std::uint32_t j = i + 1; j < n; ++j) {
                    double delta[D], d2 = 0.0;
                    for (int d = 0; d < D; ++d) {
                        delta[d] = pos[i * D + d] - pos[j * D + d];
                        d2 += delta[d] * delta[d];
                    }
                    if (d2 <= 0.0) continue;
                    const double f = kr * mass[i] * mass[j] / d2;
                    for (int d = 0; d < D; ++d) {
                        force[i * D + d] += f * delta[d];
                        force[j * D + d] -= f * delta[d];
                    }
                }
            }
        }

        // attraction along the edges
        for (std::size_t k = 0; k < edges.size(); ++k) {
            const auto& e = edges[k];
            double delta[D], d2 = 0.0;
            for (int d = 0; d < D; ++d) {
                delta[d] = pos[e.a * D + d] - pos[e.b * D + d];
                d2 += delta[d] * delta[d];
            }
            double f = strength[k];
            if (cfg.linLog()) {
                const double dist = std::sqrt(d2);
                f *= dist > 0.0 ? std::log1p(dist) / dist : 0.0;
            }
            for (int d = 0; d < D; ++d) {
                force[e.a * D + d] -= f * delta[d];
                force[e.b * D + d] += f * delta[d];
            }
        }

        // gravity towards the origin
        if (cfg.gravity() > 0.0) {
            for (std::uint32_t i = 0; i < n; ++i) {
                double d2 = 0.0;
                for (int d = 0; d < D; ++d) d2 += pos[i * D + d] * pos[i * D + d];
                const double dist = std::sqrt(d2);
                if (dist <= 0.0) continue;
                const double f = cfg.strongGravity() ? cfg.gravity() * mass[i] : cfg.gravity() * mass[i] / dist;
                for (int d = 0; d < D; ++d) force[i * D + d] -= f * pos[i * D + d];
            }
        }

        // adaptive global speed, from how much the nodes swing (force changes) against how much they pull together
        double total_swinging = 0.0, total_traction = 0.0;
        for (std::uint32_t i = 0; i < n; ++i) {
            double swing2 = 0.0, traction2 = 0.0;
            for (int d = 0; d < D; ++d) {
                const double o = old_force[i * D + d], f = force[i * D + d];
                swing2 += (o - f) * (o - f);
                traction2 += (o + f) * (o + f);
            }
            total_swinging += mass[i] * std::sqrt(swing2);
            total_traction += 0.5 * mass[i] * std::sqrt(traction2);
        }
        const double estimated = 0.05 * std::sqrt(static_cast<double>(n));
        const double min_jitter = std::sqrt(estimated);
        double jitter = kJitterTolerance * std::max(min_jitter, std::min(kMaxJitter, estimated * total_traction / (static_cast<double>(n) * n)));
        if (total_swinging > 0.0 && total_swinging / std::max(total_traction, 1e-300) > 2.0) {
            if (speed_efficiency > kMinSpeedEfficiency) speed_efficiency *= 0.5;
            jitter = std::max(jitter, kJitterTolerance);
        }
        const double target_speed = total_swinging > 0.0 ? jitter * speed_efficiency * total_traction / total_swinging : 1e30;
        if (total_swinging > jitter * total_traction) {
            if (speed_efficiency > kMinSpeedEfficiency) speed_efficiency *= 0.7;
        } else if (speed < 1000.0) {
            speed_efficiency *= 1.3;
        }
        speed += std::min(target_speed - speed, kMaxRise * speed);

        // move
        for (std::uint32_t i = 0; i < n; ++i) {
            double swing2 = 0.0;
            for (int d = 0; d < D; ++d) {
                const double diff = old_force[i * D + d] - force[i * D + d];
                swing2 += diff * diff;
            }
            const double swinging = mass[i] * std::sqrt(swing2);
            const double factor = speed / (1.0 + std::sqrt(speed * swinging));
            for (int d = 0; d < D; ++d) pos[i * D + d] += force[i * D + d] * factor;
        }
        old_force = force;
    }
    return pos;
}

}  // namespace

ForceAtlas2& ForceAtlas2::setSeed(std::uint64_t seed) {
    seed_ = seed;
    return *this;
}

ForceAtlas2& ForceAtlas2::setIterations(int iterations) {
    if (iterations < 0) throw std::invalid_argument("ForceAtlas2::setIterations: iterations must be non-negative");
    iterations_ = iterations;
    return *this;
}

ForceAtlas2& ForceAtlas2::setScalingRatio(double scaling_ratio) {
    if (!(scaling_ratio > 0.0) || !std::isfinite(scaling_ratio)) throw std::invalid_argument("ForceAtlas2::setScalingRatio: must be positive");
    scaling_ratio_ = scaling_ratio;
    return *this;
}

ForceAtlas2& ForceAtlas2::setGravity(double gravity) {
    if (!(gravity >= 0.0) || !std::isfinite(gravity)) throw std::invalid_argument("ForceAtlas2::setGravity: must be non-negative");
    gravity_ = gravity;
    return *this;
}

ForceAtlas2& ForceAtlas2::setStrongGravity(bool strong) {
    strong_gravity_ = strong;
    return *this;
}

ForceAtlas2& ForceAtlas2::setLinLog(bool lin_log) {
    lin_log_ = lin_log;
    return *this;
}

ForceAtlas2& ForceAtlas2::setEdgeWeightInfluence(double delta) {
    if (!(delta >= 0.0) || !std::isfinite(delta)) throw std::invalid_argument("ForceAtlas2::setEdgeWeightInfluence: must be non-negative");
    edge_weight_influence_ = delta;
    return *this;
}

ForceAtlas2& ForceAtlas2::setTheta(double theta) {
    if (!(theta >= 0.0) || !std::isfinite(theta)) throw std::invalid_argument("ForceAtlas2::setTheta: must be non-negative (0 = exact)");
    theta_ = theta;
    return *this;
}

ForceAtlas2& ForceAtlas2::setScale(double scale) {
    if (!(scale > 0.0) || !std::isfinite(scale)) throw std::invalid_argument("ForceAtlas2::setScale: scale must be positive");
    scale_ = scale;
    return *this;
}

Eigen::MatrixXd ForceAtlas2::compute(std::uint32_t num_nodes, const EdgeList& edge_list) const {
    const std::uint32_t n = num_nodes;
    const std::vector<detail::Edge> edges = detail::normalizedEdges(n, edge_list);
    if (n == 0) return Eigen::MatrixXd::Zero(0, 3);

    const int dim = effectiveDim();
    std::vector<double> pos = dim == 2 ? run<2>(n, edges, *this) : run<3>(n, edges, *this);
    detail::centerAndScale(pos, n, dim, scale_);
    return detail::toMatrix(pos, n, dim);
}

}  // namespace gsp::layout
