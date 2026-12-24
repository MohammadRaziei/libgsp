// Stress majorization layout (gsp::layout::Stress), see include/libgsp/layout/Layout.h.

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

#include "LayoutDetail.h"
#include "libgsp/layout/Layout.h"

namespace gsp::layout {

namespace {

// Hop distances between all pairs of nodes (row-major n x n); pairs in different components get the longest distance + 1.
std::vector<float> hopDistances(std::uint32_t n, const detail::Adjacency& adj) {
    std::vector<float> dist(static_cast<std::size_t>(n) * n, -1.0f);
    std::vector<std::uint32_t> queue(n);
    float longest = 0.0f;
    for (std::uint32_t s = 0; s < n; ++s) {
        float* row = dist.data() + static_cast<std::size_t>(s) * n;
        std::size_t head = 0, tail = 0;
        queue[tail++] = s;
        row[s] = 0.0f;
        while (head < tail) {
            const std::uint32_t v = queue[head++];
            for (std::uint32_t k = adj.start[v]; k < adj.start[v + 1]; ++k) {
                const std::uint32_t u = adj.neighbor[k];
                if (row[u] >= 0.0f) continue;
                row[u] = row[v] + 1.0f;
                longest = std::max(longest, row[u]);
                queue[tail++] = u;
            }
        }
    }
    for (auto& d : dist)
        if (d < 0.0f) d = longest + 1.0f;
    return dist;
}

// sum over pairs i < j of (|x_i - x_j| - d_ij)^2 / d_ij^2
template <int D>
double stressOf(const std::vector<double>& pos, std::uint32_t n, const std::vector<float>& dist) {
    double total = 0.0;
    for (std::uint32_t i = 0; i < n; ++i) {
        const float* row = dist.data() + static_cast<std::size_t>(i) * n;
        for (std::uint32_t j = i + 1; j < n; ++j) {
            double d2 = 0.0;
            for (int d = 0; d < D; ++d) {
                const double delta = pos[i * D + d] - pos[j * D + d];
                d2 += delta * delta;
            }
            const double target = row[j], diff = std::sqrt(d2) - target;
            total += diff * diff / (target * target);
        }
    }
    return total;
}

template <int D>
void stressMajorization(std::vector<double>& pos, std::uint32_t n, const std::vector<float>& dist, int iterations, double tolerance) {
    // the scale of the start: the factor s that minimises the stress of s * pos
    {
        double num = 0.0, den = 0.0;
        for (std::uint32_t i = 0; i < n; ++i) {
            const float* row = dist.data() + static_cast<std::size_t>(i) * n;
            for (std::uint32_t j = i + 1; j < n; ++j) {
                double d2 = 0.0;
                for (int d = 0; d < D; ++d) {
                    const double delta = pos[i * D + d] - pos[j * D + d];
                    d2 += delta * delta;
                }
                const double target = row[j];
                num += std::sqrt(d2) / target;
                den += d2 / (target * target);
            }
        }
        if (den > 0.0 && num > 0.0) {
            const double s = num / den;
            for (auto& x : pos) x *= s;
        }
    }

    double previous = stressOf<D>(pos, n, dist);
    for (int it = 0; it < iterations && previous > 0.0; ++it) {
        for (std::uint32_t i = 0; i < n; ++i) {
            const float* row = dist.data() + static_cast<std::size_t>(i) * n;
            double sum[D] = {};
            double weight_sum = 0.0;
            for (std::uint32_t j = 0; j < n; ++j) {
                if (j == i) continue;
                const double target = row[j], w = 1.0 / (target * target);
                double delta[D], d2 = 0.0;
                for (int d = 0; d < D; ++d) {
                    delta[d] = pos[i * D + d] - pos[j * D + d];
                    d2 += delta[d] * delta[d];
                }
                const double dist_ij = std::sqrt(d2);
                const double pull = dist_ij > 1e-9 ? target / dist_ij : 0.0;  // coincident nodes: no direction
                for (int d = 0; d < D; ++d) sum[d] += w * (pos[j * D + d] + pull * delta[d]);
                weight_sum += w;
            }
            if (weight_sum > 0.0)
                for (int d = 0; d < D; ++d) pos[i * D + d] = sum[d] / weight_sum;
        }
        const double current = stressOf<D>(pos, n, dist);
        const bool converged = previous - current < tolerance * previous;
        previous = current;
        if (converged) break;
    }
}

}  // namespace

Stress& Stress::setSeed(std::uint64_t seed) {
    seed_ = seed;
    return *this;
}

Stress& Stress::setIterations(int iterations) {
    if (iterations < 0) throw std::invalid_argument("Stress::setIterations: iterations must be non-negative");
    iterations_ = iterations;
    return *this;
}

Stress& Stress::setTolerance(double tolerance) {
    if (!(tolerance >= 0.0)) throw std::invalid_argument("Stress::setTolerance: tolerance must be non-negative");
    tolerance_ = tolerance;
    return *this;
}

Stress& Stress::setScale(double scale) {
    if (!(scale > 0.0) || !std::isfinite(scale)) throw std::invalid_argument("Stress::setScale: scale must be positive");
    scale_ = scale;
    return *this;
}

Stress& Stress::setInitial(const Eigen::MatrixXd& positions) {
    initial_ = positions;
    return *this;
}

Eigen::MatrixXd Stress::compute(std::uint32_t num_nodes, const EdgeList& edge_list) const {
    const std::uint32_t n = num_nodes;
    const int dim = effectiveDim();
    const bool has_initial = initial_.size() > 0;
    if (has_initial) {
        if (initial_.rows() != static_cast<Eigen::Index>(n) || initial_.cols() < dim) {
            throw std::invalid_argument("Stress: the initial positions need num_nodes rows and at least dim columns");
        }
        if (!initial_.allFinite()) throw std::invalid_argument("Stress: the initial positions must be finite");
    }

    const std::vector<detail::Edge> edges = detail::normalizedEdges(n, edge_list);
    if (n == 0) return Eigen::MatrixXd::Zero(0, 3);
    if (!has_initial) {
        if (auto packed = detail::packComponents(*this, n, edges, dim, scale_)) return *packed;
    }
    if (n == 1) return Eigen::MatrixXd::Zero(1, 3);

    std::vector<double> pos(static_cast<std::size_t>(n) * dim);
    if (has_initial) {
        for (std::uint32_t i = 0; i < n; ++i)
            for (int d = 0; d < dim; ++d) pos[static_cast<std::size_t>(i) * dim + d] = initial_(i, d);
    } else {
        const Eigen::MatrixXd start = Spring().setSeed(seed_).setDim(effectiveDim()).setIterations(50).compute(n, edge_list);
        for (std::uint32_t i = 0; i < n; ++i)
            for (int d = 0; d < dim; ++d) pos[static_cast<std::size_t>(i) * dim + d] = start(i, d);
    }

    const std::vector<float> dist = hopDistances(n, detail::buildAdjacency(n, edges));
    if (dim == 2) {
        stressMajorization<2>(pos, n, dist, iterations_, tolerance_);
    } else {
        stressMajorization<3>(pos, n, dist, iterations_, tolerance_);
    }

    detail::centerAndScale(pos, n, dim, scale_);
    return detail::toMatrix(pos, n, dim);
}

}  // namespace gsp::layout
