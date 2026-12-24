//
// Sparse stress model (Ortmann, Klammler and Brandes, 2016) started from PivotMDS (Brandes and Pich, 2007).
// Memory O(k n + edges) for k pivots, instead of the n x n distance matrix of Stress.
//

#include "libgsp/layout/Layout.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include <Eigen/Eigenvalues>

#include "LayoutDetail.h"
#include "libgsp/utils/Random.h"

namespace gsp::layout {

SparseStress& SparseStress::setSeed(std::uint64_t seed) {
    seed_ = seed;
    return *this;
}

SparseStress& SparseStress::setPivots(int pivots) {
    if (pivots < 0) throw std::invalid_argument("SparseStress setPivots: the number of pivots must not be negative");
    pivots_ = pivots;
    return *this;
}

SparseStress& SparseStress::setIterations(int iterations) {
    if (iterations < 0) throw std::invalid_argument("SparseStress setIterations: iterations must not be negative");
    iterations_ = iterations;
    return *this;
}

SparseStress& SparseStress::setTolerance(double tolerance) {
    if (!(tolerance >= 0.0)) throw std::invalid_argument("SparseStress setTolerance: the tolerance must not be negative");
    tolerance_ = tolerance;
    return *this;
}

SparseStress& SparseStress::setScale(double scale) {
    if (!(scale > 0.0)) throw std::invalid_argument("SparseStress setScale: the scale must be positive");
    scale_ = scale;
    return *this;
}

namespace {

constexpr std::uint32_t kUnreached = std::numeric_limits<std::uint32_t>::max();

// Hop distances from `source` into out[0 .. n - 1]; kUnreached for the other components.
void bfs(const detail::Adjacency& adj, std::uint32_t source, std::uint32_t* out, std::uint32_t n,
         std::vector<std::uint32_t>& queue) {
    std::fill(out, out + n, kUnreached);
    out[source] = 0;
    queue.assign(1, source);
    for (std::size_t head = 0; head < queue.size(); ++head) {
        const std::uint32_t v = queue[head];
        for (std::uint32_t e = adj.start[v]; e < adj.start[v + 1]; ++e) {
            const std::uint32_t u = adj.neighbor[e];
            if (out[u] != kUnreached) continue;
            out[u] = out[v] + 1;
            queue.push_back(u);
        }
    }
}

}  // namespace

Eigen::MatrixXd SparseStress::compute(std::uint32_t num_nodes, const EdgeList& edge_list) const {
    const std::uint32_t n = num_nodes;
    const int dim = effectiveDim();
    const auto edges = detail::normalizedEdges(n, edge_list);
    if (n == 0) return Eigen::MatrixXd::Zero(0, 3);
    if (n == 1) return Eigen::MatrixXd::Zero(1, 3);
    if (auto packed = detail::packComponents(*this, n, edges, dim, scale_)) return *packed;
    const auto adj = detail::buildAdjacency(n, edges);
    const std::uint32_t k = std::min<std::uint32_t>(pivots_ == 0 ? 100u : static_cast<std::uint32_t>(pivots_), n);

    // pivots by max-min: the first one at random, then always the node farthest from the pivots chosen so far
    gsp::DeterministicRandom rng({seed_});
    std::vector<std::uint32_t> pivot(k), dist(static_cast<std::size_t>(k) * n), queue;
    std::vector<std::uint32_t> nearest(n, kUnreached), region(n, 0);
    std::uint32_t next = std::min<std::uint32_t>(static_cast<std::uint32_t>(rng.uniform() * n), n - 1);
    std::uint32_t longest = 0;
    for (std::uint32_t p = 0; p < k; ++p) {
        pivot[p] = next;
        std::uint32_t* d = dist.data() + static_cast<std::size_t>(p) * n;
        bfs(adj, next, d, n, queue);
        for (std::uint32_t i = 0; i < n; ++i) {
            if (d[i] != kUnreached) longest = std::max(longest, d[i]);
            if (d[i] < nearest[i]) {
                nearest[i] = d[i];
                region[i] = p;
            }
        }
        next = static_cast<std::uint32_t>(std::max_element(nearest.begin(), nearest.end()) - nearest.begin());
    }
    // nodes of different components are put a longest path apart
    for (auto& d : dist)
        if (d == kUnreached) d = longest + 1;

    // weight of the term (i, pivot p): s / d^2, s = nodes of the region of p that are at most d / 2 from p
    std::vector<std::vector<std::uint32_t>> members(k);
    for (std::uint32_t i = 0; i < n; ++i) members[region[i]].push_back(dist[static_cast<std::size_t>(region[i]) * n + i]);
    for (auto& m : members) std::sort(m.begin(), m.end());
    std::vector<float> weight(static_cast<std::size_t>(k) * n, 0.0f);
    for (std::uint32_t p = 0; p < k; ++p) {
        for (std::uint32_t i = 0; i < n; ++i) {
            const std::size_t at = static_cast<std::size_t>(p) * n + i;
            const std::uint32_t d = dist[at];
            if (d <= 1) continue;  // the pivot itself, or a neighbour: the edge term covers it
            const auto s = std::upper_bound(members[p].begin(), members[p].end(), d / 2) - members[p].begin();
            weight[at] = static_cast<float>(static_cast<double>(std::max<std::ptrdiff_t>(s, 1)) / (static_cast<double>(d) * d));
        }
    }

    // PivotMDS: classical scaling of the n x k distances to the pivots
    Eigen::MatrixXd c(n, k);
    for (std::uint32_t p = 0; p < k; ++p)
        for (std::uint32_t i = 0; i < n; ++i) {
            const double d = dist[static_cast<std::size_t>(p) * n + i];
            c(i, p) = d * d;
        }
    const Eigen::VectorXd row_mean = c.rowwise().mean();
    const Eigen::RowVectorXd col_mean = c.colwise().mean();
    const double total = col_mean.mean();
    c.colwise() -= row_mean;
    c.rowwise() -= col_mean;
    c.array() += total;
    c *= -0.5;
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(c.transpose() * c);  // eigenvalues increasing
    const int axes = std::min<int>(dim, static_cast<int>(k));
    const Eigen::MatrixXd start = c * solver.eigenvectors().rightCols(axes).rowwise().reverse();

    std::vector<double> pos(static_cast<std::size_t>(n) * dim, 0.0);
    double extent = start.cwiseAbs().maxCoeff();
    if (!(extent > 0.0)) extent = 1.0;
    for (std::uint32_t i = 0; i < n; ++i)
        for (int a = 0; a < dim; ++a) {
            // unit span times the longest distance, plus a jitter that separates nodes with equal distances
            const double base = a < axes ? start(i, a) / extent * 0.5 * (longest + 1.0) : 0.0;
            pos[static_cast<std::size_t>(i) * dim + a] = base + 0.1 * (rng.uniform() - 0.5);
        }

    // majorization, one node at a time, over its edges and its pivot terms
    std::vector<double> sum(dim);
    double diff[3] = {0.0, 0.0, 0.0};
    for (int it = 0; it < iterations_; ++it) {
        double moved = 0.0;
        for (std::uint32_t i = 0; i < n; ++i) {
            double* x = pos.data() + static_cast<std::size_t>(i) * dim;
            double total_weight = 0.0;
            std::fill(sum.begin(), sum.end(), 0.0);
            auto pull = [&](std::uint32_t j, double d, double w) {
                const double* y = pos.data() + static_cast<std::size_t>(j) * dim;
                double length2 = 0.0;
                for (int a = 0; a < dim; ++a) {
                    diff[a] = x[a] - y[a];
                    length2 += diff[a] * diff[a];
                }
                const double step = length2 > 1e-18 ? d / std::sqrt(length2) : 0.0;
                for (int a = 0; a < dim; ++a) sum[a] += w * (y[a] + step * diff[a]);
                total_weight += w;
            };
            for (std::uint32_t e = adj.start[i]; e < adj.start[i + 1]; ++e) pull(adj.neighbor[e], 1.0, 1.0);
            for (std::uint32_t p = 0; p < k; ++p) {
                const std::size_t at = static_cast<std::size_t>(p) * n + i;
                if (weight[at] > 0.0f) pull(pivot[p], dist[at], weight[at]);
            }
            if (total_weight == 0.0) continue;
            double step2 = 0.0;
            for (int a = 0; a < dim; ++a) {
                const double value = sum[a] / total_weight;
                step2 += (value - x[a]) * (value - x[a]);
                x[a] = value;
            }
            moved += std::sqrt(step2);
        }
        // distances are hop counts, so the mean movement is measured in edge lengths
        if (moved / n < tolerance_ * 10.0) break;
    }

    detail::centerAndScale(pos, n, dim, scale_);
    return detail::toMatrix(pos, n, dim);
}

}  // namespace gsp::layout
