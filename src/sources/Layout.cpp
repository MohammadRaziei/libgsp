#include "libgsp/layout/Layout.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

#include "LayoutBarnesHut.h"
#include "LayoutDetail.h"
#include "libgsp/BaseGraph.h"
#include "libgsp/utils/Constants.h"
#include "libgsp/utils/Logging.h"
#include "libgsp/utils/Parallel.h"
#include "libgsp/utils/Random.h"

namespace gsp::layout {

namespace detail {

std::vector<Edge> normalizedEdges(std::uint32_t n, const EdgeList& edges) {
    std::vector<Edge> out;
    out.reserve(edges.size());
    for (const auto& t : edges) {
        if (t.row() < 0 || t.col() < 0 || static_cast<std::uint64_t>(t.row()) >= n ||
            static_cast<std::uint64_t>(t.col()) >= n) {
            throw std::invalid_argument("layout: an edge has an end outside 0 .. num_nodes - 1");
        }
        auto a = static_cast<std::uint32_t>(t.row()), b = static_cast<std::uint32_t>(t.col());
        if (a == b) continue;
        if (a > b) std::swap(a, b);
        out.push_back({a, b, t.value()});
    }
    std::sort(out.begin(), out.end(), [](const Edge& x, const Edge& y) { return std::tie(x.a, x.b) < std::tie(y.a, y.b); });
    std::size_t kept = 0;
    for (std::size_t i = 0; i < out.size(); ++i) {
        if (kept > 0 && out[kept - 1].a == out[i].a && out[kept - 1].b == out[i].b) {
            out[kept - 1].w = std::max(out[kept - 1].w, out[i].w);
        } else {
            out[kept++] = out[i];
        }
    }
    out.resize(kept);
    return out;
}

Adjacency buildAdjacency(std::uint32_t n, const std::vector<Edge>& edges) {
    Adjacency adj;
    adj.start.assign(static_cast<std::size_t>(n) + 1, 0);
    for (const auto& e : edges) {
        ++adj.start[e.a + 1];
        ++adj.start[e.b + 1];
    }
    for (std::uint32_t v = 0; v < n; ++v) adj.start[v + 1] += adj.start[v];
    adj.neighbor.resize(adj.start[n]);
    adj.weight.resize(adj.start[n]);
    std::vector<std::uint32_t> fill(adj.start.begin(), adj.start.end() - 1);
    for (const auto& e : edges) {  // sorted by (a, b), so every row comes out sorted
        adj.neighbor[fill[e.a]] = e.b;
        adj.weight[fill[e.a]++] = e.w;
        adj.neighbor[fill[e.b]] = e.a;
        adj.weight[fill[e.b]++] = e.w;
    }
    return adj;
}

void checkDim(int dim, const char* who) {
    if (dim != 2 && dim != 3) throw std::invalid_argument(std::string(who) + ": dim must be 2 or 3");
}

std::vector<std::uint32_t> componentLabels(std::uint32_t n, const std::vector<Edge>& edges, std::uint32_t& count) {
    std::vector<std::uint32_t> parent(n);
    std::iota(parent.begin(), parent.end(), 0u);
    const auto find = [&parent](std::uint32_t v) {
        while (parent[v] != v) v = parent[v] = parent[parent[v]];
        return v;
    };
    for (const Edge& e : edges) {
        const std::uint32_t a = find(e.a), b = find(e.b);
        if (a != b) parent[std::max(a, b)] = std::min(a, b);  // the root is the smallest node
    }
    std::vector<std::uint32_t> label(n);
    count = 0;
    for (std::uint32_t v = 0; v < n; ++v) {
        const std::uint32_t root = find(v);
        label[v] = root == v ? count++ : label[root];
    }
    return label;
}

Eigen::MatrixXd packBoxes(const std::vector<std::uint32_t>& label, std::vector<Eigen::MatrixXd> parts, int dim,
                          double scale) {
    const std::size_t count = parts.size();
    GSP_LOG(gsp::logging::getLogger("layout"), debug) << "disconnected graph: " << count << " components laid out apart and packed";
    constexpr double kGap = 1.0;
    std::vector<double> width(count), height(count);
    double area = 0.0, widest = 0.0;
    for (std::size_t c = 0; c < count; ++c) {
        Eigen::MatrixXd& p = parts[c];
        const Eigen::RowVectorXd mid = (p.colwise().minCoeff() + p.colwise().maxCoeff()) / 2.0;
        p.rowwise() -= mid;
        // every component gets a size that follows its node count, so the node spacing is about the same everywhere
        const double extent = p.cwiseAbs().maxCoeff();
        if (extent > 0.0) p *= 0.8 * std::pow(static_cast<double>(p.rows()), 1.0 / dim) / extent;
        width[c] = p.col(0).maxCoeff() - p.col(0).minCoeff() + kGap;
        height[c] = p.col(1).maxCoeff() - p.col(1).minCoeff() + kGap;
        area += width[c] * height[c];
        widest = std::max(widest, width[c]);
    }

    std::vector<std::size_t> order(count);
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return height[a] > height[b]; });

    const double row_width = std::max(widest, 1.4 * std::sqrt(area));  // wider than tall, like a plot
    std::vector<Eigen::RowVector3d> centre(count, Eigen::RowVector3d::Zero());
    double x = 0.0, y = 0.0, row_height = 0.0;
    for (std::size_t c : order) {
        if (x > 0.0 && x + width[c] > row_width) {
            x = 0.0;
            y -= row_height;
            row_height = 0.0;
        }
        centre[c] << x + width[c] / 2.0, y - height[c] / 2.0, 0.0;
        x += width[c];
        row_height = std::max(row_height, height[c]);
    }

    const std::uint32_t n = static_cast<std::uint32_t>(label.size());
    std::vector<Eigen::Index> next(count, 0);
    std::vector<double> pos(static_cast<std::size_t>(n) * dim);
    for (std::uint32_t v = 0; v < n; ++v) {
        const std::uint32_t c = label[v];
        const Eigen::Index row = next[c]++;
        for (int d = 0; d < dim; ++d) pos[static_cast<std::size_t>(v) * dim + d] = parts[c](row, d) + centre[c](d);
    }
    centerAndScale(pos, n, dim, scale);
    return toMatrix(pos, n, dim);
}

void centerAndScale(std::vector<double>& pos, std::uint32_t n, int dim, double scale) {
    if (n == 0) return;
    for (int d = 0; d < dim; ++d) {
        double mean = 0.0;
        for (std::uint32_t i = 0; i < n; ++i) mean += pos[static_cast<std::size_t>(i) * dim + d];
        mean /= n;
        for (std::uint32_t i = 0; i < n; ++i) pos[static_cast<std::size_t>(i) * dim + d] -= mean;
    }
    double lim = 0.0;
    for (double x : pos) lim = std::max(lim, std::abs(x));
    if (lim > 0.0) {
        for (auto& x : pos) x *= scale / lim;
    }
}

void fibonacciSphere(std::uint32_t count, std::uint32_t index, double radius, double* out) {
    const double golden_angle = constants::pi * (3.0 - std::sqrt(5.0));
    const double z = 1.0 - 2.0 * (index + 0.5) / count;
    const double ring = std::sqrt(std::max(0.0, 1.0 - z * z));
    const double phi = golden_angle * index;
    out[0] = radius * ring * std::cos(phi);
    out[1] = radius * ring * std::sin(phi);
    out[2] = radius * z;
}

Eigen::MatrixXd toMatrix(const std::vector<double>& pos, std::uint32_t n, int dim) {
    Eigen::MatrixXd result = Eigen::MatrixXd::Zero(n, 3);
    for (std::uint32_t i = 0; i < n; ++i)
        for (int d = 0; d < dim; ++d) result(i, d) = pos[static_cast<std::size_t>(i) * dim + d];
    return result;
}

}  // namespace detail

namespace {

using detail::Edge;
using detail::checkDim;
using detail::normalizedEdges;

constexpr double kMinDistance = 0.01;

// Fruchterman-Reingold on `positions` (n x D, row-major, changed in place).
template <int D>
void fruchtermanReingold(std::vector<double>& pos, std::uint32_t n, const std::vector<Edge>& edges,
                         const std::vector<char>& fixed, double k, int iterations, double threshold, double theta) {
    const double k2 = k * k;
    std::vector<double> disp(static_cast<std::size_t>(n) * D);

    // initial temperature: a tenth of the largest extent of the start positions
    double extent = 0.0;
    for (int d = 0; d < D; ++d) {
        double lo = pos[d], hi = pos[d];
        for (std::uint32_t i = 1; i < n; ++i) {
            lo = std::min(lo, pos[i * D + d]);
            hi = std::max(hi, pos[i * D + d]);
        }
        extent = std::max(extent, hi - lo);
    }
    double t = extent * 0.1;
    const double dt = t / (iterations + 1);

    const std::vector<double> mass(theta > 0.0 ? n : 0, 1.0);
    detail::Tree<D> tree;

    for (int it = 0; it < iterations; ++it) {
        std::fill(disp.begin(), disp.end(), 0.0);

        // repulsion: with Barnes-Hut, or between every pair of nodes (theta = 0)
        if (theta > 0.0) {
            tree.build(pos, mass);
            // every node only reads the tree and writes its own force: the result does not depend on the threads
            utils::parallel_for(n, detail::kBarnesHutNsPerNode, [&](std::size_t begin, std::size_t end) {
                for (std::size_t i = begin; i < end; ++i) tree.repulsion(static_cast<int>(i), k2, theta, &disp[i * D], kMinDistance);
            });
        }
        for (std::uint32_t i = 0; theta <= 0.0 && i < n; ++i) {
            for (std::uint32_t j = i + 1; j < n; ++j) {
                double delta[D], d2 = 0.0;
                for (int d = 0; d < D; ++d) {
                    delta[d] = pos[i * D + d] - pos[j * D + d];
                    d2 += delta[d] * delta[d];
                }
                const double dist = std::max(std::sqrt(d2), kMinDistance);
                const double f = k2 / (dist * dist);
                for (int d = 0; d < D; ++d) {
                    disp[i * D + d] += delta[d] * f;
                    disp[j * D + d] -= delta[d] * f;
                }
            }
        }

        // attraction along the edges
        for (const auto& e : edges) {
            double delta[D], d2 = 0.0;
            for (int d = 0; d < D; ++d) {
                delta[d] = pos[e.a * D + d] - pos[e.b * D + d];
                d2 += delta[d] * delta[d];
            }
            const double dist = std::max(std::sqrt(d2), kMinDistance);
            const double f = e.w * dist / k;
            for (int d = 0; d < D; ++d) {
                disp[e.a * D + d] -= delta[d] * f;
                disp[e.b * D + d] += delta[d] * f;
            }
        }

        // move every node along its force, by at most the temperature
        double moved2 = 0.0;
        for (std::uint32_t i = 0; i < n; ++i) {
            if (fixed[i]) continue;
            double len2 = 0.0;
            for (int d = 0; d < D; ++d) len2 += disp[i * D + d] * disp[i * D + d];
            const double step = t / std::max(std::sqrt(len2), kMinDistance);
            for (int d = 0; d < D; ++d) {
                const double move = disp[i * D + d] * step;
                pos[i * D + d] += move;
                moved2 += move * move;
            }
        }
        t -= dt;
        if (std::sqrt(moved2) / n < threshold) break;
    }
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
Eigen::MatrixXd Layout::compute(const gsp::BaseGraph& graph) const {
    EdgeList edges;
    for (const auto& e : graph.edges()) edges.emplace_back(static_cast<int>(e.source()), static_cast<int>(e.target()), e.weight());
    return compute(graph.numNodes(), edges);
}

// ---------------------------------------------------------------------------------------------------------------
Spring& Spring::setSeed(std::uint64_t seed) {
    seed_ = seed;
    return *this;
}

Spring& Spring::setTheta(double theta) {
    if (!(theta >= 0.0) || !std::isfinite(theta)) throw std::invalid_argument("Spring::setTheta: must be non-negative (0 = exact)");
    theta_ = theta;
    return *this;
}

Spring& Spring::setIterations(int iterations) {
    if (iterations < 0) throw std::invalid_argument("Spring::setIterations: iterations must be non-negative");
    iterations_ = iterations;
    return *this;
}

Spring& Spring::setK(double k) {
    if (!(k >= 0.0) || !std::isfinite(k)) throw std::invalid_argument("Spring::setK: k must be non-negative (0 = automatic)");
    k_ = k;
    return *this;
}

Spring& Spring::setScale(double scale) {
    if (!(scale > 0.0) || !std::isfinite(scale)) throw std::invalid_argument("Spring::setScale: scale must be positive");
    scale_ = scale;
    return *this;
}

Spring& Spring::setThreshold(double threshold) {
    if (!(threshold >= 0.0)) throw std::invalid_argument("Spring::setThreshold: threshold must be non-negative");
    threshold_ = threshold;
    return *this;
}

Spring& Spring::setInitial(const Eigen::MatrixXd& positions) {
    initial_ = positions;
    return *this;
}

Spring& Spring::setFixed(std::vector<std::uint32_t> nodes) {
    fixed_ = std::move(nodes);
    return *this;
}

Eigen::MatrixXd Spring::compute(std::uint32_t num_nodes, const EdgeList& edge_list) const {
    const std::uint32_t n = num_nodes;
    const int dim = effectiveDim();
    const bool has_initial = initial_.size() > 0;

    if (has_initial) {
        if (initial_.rows() != static_cast<Eigen::Index>(n) || initial_.cols() < dim) {
            throw std::invalid_argument("Spring: the initial positions need num_nodes rows and at least dim columns");
        }
        if (!initial_.allFinite()) throw std::invalid_argument("Spring: the initial positions must be finite");
    }
    if (!fixed_.empty() && !has_initial) throw std::invalid_argument("Spring: fixed nodes need initial positions");
    std::vector<char> fixed(n, 0);
    for (std::uint32_t v : fixed_) {
        if (v >= n) throw std::invalid_argument("Spring: a fixed node is outside 0 .. num_nodes - 1");
        fixed[v] = 1;
    }

    const std::vector<Edge> edges = normalizedEdges(n, edge_list);
    Eigen::MatrixXd result = Eigen::MatrixXd::Zero(n, 3);
    if (n == 0) return result;
    // positions given by the caller are kept: no packing then
    if (!has_initial) {
        if (auto packed = detail::packComponents(*this, n, edges, dim, scale_)) return *packed;
    }

    // start positions
    std::vector<double> pos(static_cast<std::size_t>(n) * dim);
    double dom_size = 1.0;
    if (has_initial) {
        for (std::uint32_t i = 0; i < n; ++i)
            for (int d = 0; d < dim; ++d) pos[i * dim + d] = initial_(i, d);
        double extent = 0.0;
        for (int d = 0; d < dim; ++d) extent = std::max(extent, initial_.col(d).maxCoeff() - initial_.col(d).minCoeff());
        if (extent > 0.0) dom_size = extent;
    } else {
        DeterministicRandom rng({seed_});
        for (auto& x : pos) x = rng.uniform();
    }

    double k = k_;
    if (k <= 0.0) k = (fixed_.empty() ? 1.0 : dom_size) / std::sqrt(static_cast<double>(n));

    if (dim == 2) {
        fruchtermanReingold<2>(pos, n, edges, fixed, k, iterations_, threshold_, theta_);
    } else {
        fruchtermanReingold<3>(pos, n, edges, fixed, k, iterations_, threshold_, theta_);
    }

    // centre on the origin and scale (not with fixed nodes: they must stay where they were put)
    if (fixed_.empty()) detail::centerAndScale(pos, n, dim, scale_);

    for (std::uint32_t i = 0; i < n; ++i)
        for (int d = 0; d < dim; ++d) result(i, d) = pos[i * dim + d];
    return result;
}

// ---------------------------------------------------------------------------------------------------------------
Circular& Circular::setRadius(double radius) {
    if (!(radius > 0.0) || !std::isfinite(radius)) throw std::invalid_argument("Circular::setRadius: radius must be positive");
    radius_ = radius;
    return *this;
}

Eigen::MatrixXd Circular::compute(std::uint32_t num_nodes, const EdgeList&) const {
    Eigen::MatrixXd result = Eigen::MatrixXd::Zero(num_nodes, 3);
    for (std::uint32_t i = 0; i < num_nodes; ++i) {
        if (effectiveDim() == 2) {
            const double angle = 2.0 * constants::pi * static_cast<double>(i) / static_cast<double>(num_nodes);
            result(i, 0) = radius_ * std::cos(angle);
            result(i, 1) = radius_ * std::sin(angle);
        } else {
            double p[3];
            detail::fibonacciSphere(num_nodes, i, radius_, p);
            result.row(i) << p[0], p[1], p[2];
        }
    }
    return result;
}

// ---------------------------------------------------------------------------------------------------------------
Random& Random::setSeed(std::uint64_t seed) {
    seed_ = seed;
    return *this;
}

Eigen::MatrixXd Random::compute(std::uint32_t num_nodes, const EdgeList&) const {
    Eigen::MatrixXd result = Eigen::MatrixXd::Zero(num_nodes, 3);
    DeterministicRandom rng({seed_});
    const int dim = effectiveDim();
    for (std::uint32_t i = 0; i < num_nodes; ++i)
        for (int d = 0; d < dim; ++d) result(i, d) = rng.uniform();
    return result;
}

// ---------------------------------------------------------------------------------------------------------------
Radial& Radial::setRoot(std::uint32_t root) {
    root_ = root;
    has_root_ = true;
    return *this;
}

Radial& Radial::setRadius(double radius) {
    if (!(radius > 0.0) || !std::isfinite(radius)) throw std::invalid_argument("Radial::setRadius: radius must be positive");
    radius_ = radius;
    return *this;
}

Eigen::MatrixXd Radial::compute(std::uint32_t num_nodes, const EdgeList& edge_list) const {
    const std::uint32_t n = num_nodes;
    if (has_root_ && n > 0 && root_ >= n) throw std::invalid_argument("Radial: the root is outside 0 .. num_nodes - 1");
    const detail::Adjacency adj = detail::buildAdjacency(n, normalizedEdges(n, edge_list));
    Eigen::MatrixXd result = Eigen::MatrixXd::Zero(n, 3);
    if (n == 0) return result;

    std::uint32_t root = root_;
    if (!has_root_) {
        root = 0;
        for (std::uint32_t v = 1; v < n; ++v)
            if (adj.degree(v) > adj.degree(root)) root = v;
    }

    // breadth-first search: the children of a node are contiguous in `order`
    constexpr std::uint32_t kNone = 0xFFFFFFFFu;
    std::vector<std::uint32_t> order, parent(n, kNone), depth(n, 0), first_child(n, 0), last_child(n, 0);
    std::vector<char> seen(n, 0);
    order.reserve(n);
    order.push_back(root);
    seen[root] = 1;
    for (std::size_t head = 0; head < order.size(); ++head) {
        const std::uint32_t v = order[head];
        first_child[v] = static_cast<std::uint32_t>(order.size());
        for (std::uint32_t k = adj.start[v]; k < adj.start[v + 1]; ++k) {
            const std::uint32_t u = adj.neighbor[k];
            if (seen[u]) continue;
            seen[u] = 1;
            parent[u] = v;
            depth[u] = depth[v] + 1;
            order.push_back(u);
        }
        last_child[v] = static_cast<std::uint32_t>(order.size());
    }

    // number of nodes below every node, itself included
    std::vector<std::uint32_t> size(n, 1);
    for (std::size_t i = order.size(); i-- > 1;) size[parent[order[i]]] += size[order[i]];

    std::uint32_t max_depth = 0;
    for (std::uint32_t v : order) max_depth = std::max(max_depth, depth[v]);
    const bool has_unreached = order.size() < n;
    const std::uint32_t rings = max_depth + (has_unreached ? 1 : 0);
    if (rings == 0) return result;  // a single node
    const double spacing = radius_ / rings;

    const double two_pi = 2.0 * constants::pi;
    if (effectiveDim() == 2) {
        // wedges: a node's wedge is cut among its children in proportion to their sizes
        std::vector<double> lo(n, 0.0), hi(n, 0.0);
        lo[root] = 0.0;
        hi[root] = two_pi;
        for (std::uint32_t v : order) {
            const double span = hi[v] - lo[v];
            double cursor = lo[v];
            for (std::uint32_t i = first_child[v]; i < last_child[v]; ++i) {
                const std::uint32_t u = order[i];
                const double share = span * size[u] / (size[v] - 1);
                lo[u] = cursor;
                hi[u] = cursor + share;
                cursor += share;
                const double angle = 0.5 * (lo[u] + hi[u]), r = spacing * depth[u];
                result(u, 0) = r * std::cos(angle);
                result(u, 1) = r * std::sin(angle);
            }
        }
        if (has_unreached) {
            const std::uint32_t count = n - static_cast<std::uint32_t>(order.size());
            std::uint32_t k = 0;
            for (std::uint32_t v = 0; v < n; ++v) {
                if (seen[v]) continue;
                const double angle = two_pi * k++ / count;
                result(v, 0) = radius_ * std::cos(angle);
                result(v, 1) = radius_ * std::sin(angle);
            }
        }
    } else {
        // spheres: the nodes of a sphere follow the preorder of the search tree, spread along a Fibonacci spiral
        std::vector<std::uint32_t> preorder, stack{root};
        preorder.reserve(order.size());
        while (!stack.empty()) {
            const std::uint32_t v = stack.back();
            stack.pop_back();
            preorder.push_back(v);
            for (std::uint32_t i = last_child[v]; i-- > first_child[v];) stack.push_back(order[i]);
        }
        std::vector<std::uint32_t> count(max_depth + 1, 0), next(max_depth + 1, 0);
        for (std::uint32_t v : preorder) ++count[depth[v]];
        for (std::uint32_t v : preorder) {
            if (v == root) continue;
            double p[3];
            detail::fibonacciSphere(count[depth[v]], next[depth[v]]++, spacing * depth[v], p);
            result.row(v) << p[0], p[1], p[2];
        }
        if (has_unreached) {
            const std::uint32_t unreached = n - static_cast<std::uint32_t>(order.size());
            std::uint32_t k = 0;
            for (std::uint32_t v = 0; v < n; ++v) {
                if (seen[v]) continue;
                double p[3];
                detail::fibonacciSphere(unreached, k++, radius_, p);
                result.row(v) << p[0], p[1], p[2];
            }
        }
    }
    return result;
}

// ---------------------------------------------------------------------------------------------------------------
Shell& Shell::setShells(int shells) {
    if (shells < 0) throw std::invalid_argument("Shell::setShells: shells must be non-negative (0 = by powers of two)");
    shells_ = shells;
    return *this;
}

Shell& Shell::setRadius(double radius) {
    if (!(radius > 0.0) || !std::isfinite(radius)) throw std::invalid_argument("Shell::setRadius: radius must be positive");
    radius_ = radius;
    return *this;
}

Eigen::MatrixXd Shell::compute(std::uint32_t num_nodes, const EdgeList& edge_list) const {
    const std::uint32_t n = num_nodes;
    const detail::Adjacency adj = detail::buildAdjacency(n, normalizedEdges(n, edge_list));
    Eigen::MatrixXd result = Eigen::MatrixXd::Zero(n, 3);
    if (n == 0) return result;

    // nodes by decreasing degree, then increasing index
    std::vector<std::uint32_t> order(n);
    std::iota(order.begin(), order.end(), 0u);
    std::stable_sort(order.begin(), order.end(), [&](std::uint32_t x, std::uint32_t y) { return adj.degree(x) > adj.degree(y); });

    // ring of every position in `order`, 0 = innermost
    std::vector<std::uint32_t> ring(n, 0);
    std::uint32_t rings = 1;
    if (shells_ > 0) {
        // k rings of equal density: the ring r (from the inside) holds the nodes between the fractions (r/k)^2 and ((r+1)/k)^2
        const std::uint32_t k = std::min<std::uint32_t>(static_cast<std::uint32_t>(shells_), n);
        std::uint32_t r = 0;
        for (std::uint32_t i = 0; i < n; ++i) {
            while (r + 1 < k && static_cast<double>(i) >= static_cast<double>(n) * (r + 1.0) * (r + 1.0) / (static_cast<double>(k) * k)) ++r;
            ring[i] = r;
        }
        rings = r + 1;
    } else {
        // powers of two of the degree, the largest degrees innermost; nodes without neighbours form the last ring
        auto tier = [&](std::uint32_t v) -> int {
            const std::uint32_t d = adj.degree(v);
            if (d == 0) return -1;
            int t = 0;
            for (std::uint32_t x = d; x > 1; x >>= 1) ++t;
            return t;
        };
        std::uint32_t r = 0;
        int previous = tier(order[0]);
        for (std::uint32_t i = 0; i < n; ++i) {
            const int t = tier(order[i]);
            if (t != previous) {
                ++r;
                previous = t;
            }
            ring[i] = r;
        }
        rings = r + 1;
    }

    // nodes of each ring, spread evenly over the circle
    std::vector<std::uint32_t> count(rings, 0), seen(rings, 0);
    for (std::uint32_t i = 0; i < n; ++i) ++count[ring[i]];
    for (std::uint32_t i = 0; i < n; ++i) {
        const std::uint32_t r = ring[i];
        const double radius = radius_ * (r + 1.0) / rings;
        const std::uint32_t k = seen[r]++;
        if (effectiveDim() == 2) {
            const double angle = 2.0 * constants::pi * k / count[r];
            result(order[i], 0) = radius * std::cos(angle);
            result(order[i], 1) = radius * std::sin(angle);
        } else {
            double p[3];
            detail::fibonacciSphere(count[r], k, radius, p);
            result.row(order[i]) << p[0], p[1], p[2];
        }
    }
    return result;
}

// ---------------------------------------------------------------------------------------------------------------
Eigen::MatrixXd Auto::compute(std::uint32_t num_nodes, const EdgeList& edge_list) const {
    const std::uint32_t n = num_nodes;
    const auto edges = detail::normalizedEdges(n, edge_list);
    const auto adj = detail::buildAdjacency(n, edges);

    // a tree: connected with n - 1 edges
    bool tree = false;
    if (n >= 2 && edges.size() == static_cast<std::size_t>(n) - 1) {
        std::vector<std::uint32_t> parent(n);
        std::iota(parent.begin(), parent.end(), 0u);
        auto find = [&](std::uint32_t v) {
            while (parent[v] != v) v = parent[v] = parent[parent[v]];
            return v;
        };
        std::size_t joined = 0;
        for (const auto& e : edges) {
            const std::uint32_t a = find(e.a), b = find(e.b);
            if (a != b) {
                parent[a] = b;
                ++joined;
            }
        }
        tree = joined == edges.size();
    }
    if (tree) return Radial().setDim(dim_).compute(n, edge_list);

    // big: a force-directed layout would take too long
    if (n > maxSpringNodes()) return SparseStress().setDim(dim_).setSeed(seed_).compute(n, edge_list);

    // hubs: the most connected node has at least 10 neighbours and 5 times the mean degree
    std::uint32_t max_degree = 0;
    for (std::uint32_t v = 0; v < n; ++v) max_degree = std::max(max_degree, adj.degree(v));
    const double mean_degree = n > 0 ? 2.0 * static_cast<double>(edges.size()) / n : 0.0;
    if (max_degree >= 10 && max_degree >= 5.0 * mean_degree) {
        if (n > maxForceAtlasNodes()) return SparseStress().setDim(dim_).setSeed(seed_).compute(n, edge_list);
        return ForceAtlas2().setDim(dim_).setSeed(seed_).compute(n, edge_list);
    }

    return Spring().setDim(dim_).setSeed(seed_).compute(n, edge_list);
}

}  // namespace gsp::layout
