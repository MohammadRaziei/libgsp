// ForceAtlas2 layout (gsp::layout::ForceAtlas2), see include/libgsp/layout/Layout.h.
//
// Jacomy, Venturini, Heymann, Bastian: "ForceAtlas2, a Continuous Graph Layout Algorithm for Handy Network
// Visualization Designed for the Gephi Software", PLoS ONE 9(6), 2014.

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "LayoutBarnesHut.h"
#include "LayoutDetail.h"
#include "libgsp/layout/Layout.h"
#include "libgsp/utils/Parallel.h"
#include "libgsp/utils/Random.h"

namespace gsp::layout {

namespace {

using detail::Tree;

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
            utils::parallel_for(n, detail::kBarnesHutNsPerNode, [&](std::size_t begin, std::size_t end) {
                for (std::size_t i = begin; i < end; ++i) tree.repulsion(static_cast<int>(i), kr, theta, &force[i * D]);
            });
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
    if (auto packed = detail::packComponents(*this, n, edges, dim, scale_)) return *packed;
    std::vector<double> pos = dim == 2 ? run<2>(n, edges, *this) : run<3>(n, edges, *this);
    detail::centerAndScale(pos, n, dim, scale_);
    return detail::toMatrix(pos, n, dim);
}

}  // namespace gsp::layout
