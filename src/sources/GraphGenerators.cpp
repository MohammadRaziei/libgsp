//
// Graph generators (see libgsp/graphs/Generators.h).
//

#include "libgsp/graphs/Generators.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>

#include <nanoflann.hpp>

#include "libgsp/utils/Constants.h"
#include "libgsp/utils/Random.h"

namespace gsp::graphs {

namespace {

using Triplets = std::vector<Eigen::Triplet<double>>;
using PointMatrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using KdTree = nanoflann::KDTreeEigenMatrixAdaptor<PointMatrix, -1, nanoflann::metric_L2, true>;

constexpr std::uint64_t kMaxNodes = static_cast<std::uint64_t>(std::numeric_limits<int>::max());

// Every random generator has its own tag, so the same seed gives unrelated streams in different generators.
enum : std::uint64_t {
    kTagErdosRenyi = 0x4552,
    kTagBarabasiAlbert = 0x4241,
    kTagRandomRegular = 0x5252,
    kTagBlockModel = 0x5342,
    kTagSensor = 0x534e,
    kTagSwissRoll = 0x5352,
    kTagTwoMoons = 0x544d,
    kTagSphere = 0x5350,
    kTagWattsStrogatz = 0x5753,
    kTagNewmanWatts = 0x4e57,
    kTagRandomTree = 0x5254,
    kTagGeometric = 0x4752,
    kTagSpiral = 0x5350,
};

[[noreturn]] void invalid(const std::string& message) { throw std::invalid_argument(message); }

void requireNodeCount(std::uint64_t n, const char* who) {
    if (n > kMaxNodes) invalid(std::string(who) + ": too many nodes (" + std::to_string(n) + ")");
}

void requireProbability(double p, const char* who, const char* name) {
    if (!(p >= 0.0 && p <= 1.0)) invalid(std::string(who) + ": " + name + " must be in [0, 1]");
}

void requireNonNegative(double x, const char* who, const char* name) {
    if (!(x >= 0.0)) invalid(std::string(who) + ": " + name + " must be non-negative");
}

// ---------------------------------------------------------------------------------------------------------------
// Edge lists
// ---------------------------------------------------------------------------------------------------------------

// Adds the undirected edge {a, b} with weight 1; self loops are ignored.
void addEdge(Triplets& edges, std::uint32_t a, std::uint32_t b) {
    if (a == b) return;
    if (a > b) std::swap(a, b);
    edges.emplace_back(static_cast<int>(a), static_cast<int>(b), 1.0);
}

// Sorts the edges and drops duplicates, which is what Topology promises.
Topology finish(std::uint32_t num_nodes, Triplets edges, Eigen::MatrixXd coords = Eigen::MatrixXd()) {
    Topology topology;
    topology.num_nodes = num_nodes;
    topology.edges = std::move(edges);
    topology.coords = std::move(coords);
    topology.normalize();
    return topology;
}

// ---------------------------------------------------------------------------------------------------------------
// Layouts
// ---------------------------------------------------------------------------------------------------------------

// n points on the unit circle, the first one at angle 0.
Eigen::MatrixXd circleCoords(std::uint32_t n) {
    Eigen::MatrixXd coords = Eigen::MatrixXd::Zero(n, 3);
    for (std::uint32_t i = 0; i < n; ++i) {
        const double angle = 2.0 * constants::pi * static_cast<double>(i) / static_cast<double>(n);
        coords(i, 0) = std::cos(angle);
        coords(i, 1) = std::sin(angle);
    }
    return coords;
}

// Rows of `points` (any dimension) as an n x 3 layout, zero padded; empty when the dimension exceeds 3.
Eigen::MatrixXd layoutOf(const Eigen::MatrixXd& points) {
    if (points.cols() > 3) return Eigen::MatrixXd();
    Eigen::MatrixXd coords = Eigen::MatrixXd::Zero(points.rows(), 3);
    coords.leftCols(points.cols()) = points;
    return coords;
}

// ---------------------------------------------------------------------------------------------------------------
// Bernoulli sampling by geometric skipping: O(number of selected pairs) instead of O(number of pairs)
// ---------------------------------------------------------------------------------------------------------------

// Number of pairs to skip before the next success of an independent coin flip with success probability p
// (0 < p < 1, log_q = log(1 - p)).  Capped, so that it can never overflow.
double geometricSkip(DeterministicRandom& rng, double log_q) {
    const double skip = std::floor(std::log1p(-rng.uniform()) / log_q);
    return std::min(skip, 4.0e18);
}

// Calls f(v, w) with 0 <= w < v < n for every pair of the triangle that survives the coin flip (Batagelj-Brandes).
template <class F>
void sampleTriangle(std::uint64_t n, double p, DeterministicRandom& rng, F&& f) {
    if (n < 2 || p <= 0.0) return;
    if (p >= 1.0) {
        for (std::uint64_t v = 1; v < n; ++v)
            for (std::uint64_t w = 0; w < v; ++w) f(v, w);
        return;
    }
    const double log_q = std::log1p(-p);
    std::int64_t v = 1, w = -1;
    const auto last = static_cast<std::int64_t>(n);
    while (v < last) {
        w += 1 + static_cast<std::int64_t>(geometricSkip(rng, log_q));
        while (w >= v && v < last) {
            w -= v;
            ++v;
        }
        if (v < last) f(static_cast<std::uint64_t>(v), static_cast<std::uint64_t>(w));
    }
}

// Calls f(r, c) with 0 <= r < rows, 0 <= c < cols for every cell of the rectangle that survives the coin flip.
template <class F>
void sampleRectangle(std::uint64_t rows, std::uint64_t cols, double p, DeterministicRandom& rng, F&& f) {
    if (rows == 0 || cols == 0 || p <= 0.0) return;
    const std::uint64_t cells = rows * cols;
    if (p >= 1.0) {
        for (std::uint64_t idx = 0; idx < cells; ++idx) f(idx / cols, idx % cols);
        return;
    }
    const double log_q = std::log1p(-p);
    double idx = -1.0;
    while (true) {
        idx += 1.0 + geometricSkip(rng, log_q);
        if (idx >= static_cast<double>(cells)) break;
        const auto cell = static_cast<std::uint64_t>(idx);
        f(cell / cols, cell % cols);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Random regular graphs
// ---------------------------------------------------------------------------------------------------------------

// One run of the Steger-Wormald pairing: repeatedly joins two random free stubs that belong to different nodes
// that are not adjacent yet.  Returns false when it gets stuck (the caller starts over).
bool pairStubs(std::uint32_t n, std::uint32_t d, DeterministicRandom& rng, Triplets& edges) {
    constexpr int kTries = 100;

    std::vector<std::uint32_t> stubs(static_cast<std::size_t>(n) * d);
    for (std::size_t k = 0; k < stubs.size(); ++k) stubs[k] = static_cast<std::uint32_t>(k / d);

    std::unordered_set<std::uint64_t> adjacent;
    adjacent.reserve(stubs.size());
    edges.clear();
    edges.reserve(stubs.size() / 2);

    while (!stubs.empty()) {
        bool joined = false;
        for (int attempt = 0; attempt < kTries && !joined; ++attempt) {
            std::size_t a = rng.next() % stubs.size();
            std::size_t b = rng.next() % stubs.size();
            if (a == b) continue;

            const std::uint32_t u = std::min(stubs[a], stubs[b]);
            const std::uint32_t v = std::max(stubs[a], stubs[b]);
            if (u == v) continue;
            if (!adjacent.insert((static_cast<std::uint64_t>(u) << 32) | v).second) continue;

            edges.emplace_back(static_cast<int>(u), static_cast<int>(v), 1.0);
            if (a < b) std::swap(a, b);  // remove the larger position first
            stubs[a] = stubs.back();
            stubs.pop_back();
            stubs[b] = stubs.back();
            stubs.pop_back();
            joined = true;
        }
        if (!joined) return false;
    }
    return true;
}

// Edges of the complement of the graph given by `sorted_edges` (sorted, without duplicates).
Triplets complementOf(std::uint32_t n, const Triplets& sorted_edges) {
    Triplets out;
    std::size_t next = 0;
    for (std::uint32_t i = 0; i < n; ++i) {
        for (std::uint32_t j = i + 1; j < n; ++j) {
            if (next < sorted_edges.size() && sorted_edges[next].row() == static_cast<int>(i) &&
                sorted_edges[next].col() == static_cast<int>(j)) {
                ++next;
            } else {
                out.emplace_back(static_cast<int>(i), static_cast<int>(j), 1.0);
            }
        }
    }
    return out;
}

// ---------------------------------------------------------------------------------------------------------------
// Trees
// ---------------------------------------------------------------------------------------------------------------

// Number of nodes of the balanced tree; throws when it cannot be indexed.
std::uint64_t balancedTreeSize(std::uint32_t branching, std::uint32_t height) {
    std::uint64_t total = 0, level_size = 1;
    for (std::uint32_t level = 0; level <= height; ++level) {
        total += level_size;
        requireNodeCount(total, "BalancedTree");
        level_size *= branching;
    }
    return total;
}

// ---------------------------------------------------------------------------------------------------------------
// Point clouds
// ---------------------------------------------------------------------------------------------------------------

struct Neighbor {
    std::uint32_t a, b;  // a < b
    double dist2;
};

// The nearest-neighbour graph of the rows of `points`.
Topology neighborTopology(const Eigen::MatrixXd& points, const detail::NeighborOptions& options) {
    const auto n = static_cast<std::uint32_t>(points.rows());
    Eigen::MatrixXd layout = layoutOf(points);
    if (n < 2) return finish(n, {}, std::move(layout));

    const PointMatrix cloud = points;
    const auto k = static_cast<std::size_t>(std::min<std::uint64_t>(options.k, n - 1));
    const auto dimension = static_cast<KdTree::Dimension>(cloud.cols());
    KdTree tree(dimension, std::cref(cloud), 10);

    // k nearest neighbours of every point (the point itself is among the k + 1 closest, unless duplicates push it out)
    std::vector<Neighbor> found;
    found.reserve(static_cast<std::size_t>(n) * k);
    std::vector<Eigen::Index> indices(k + 1);
    std::vector<double> dist2(k + 1);
    double kth_distance_sum = 0.0;
    for (std::uint32_t i = 0; i < n; ++i) {
        tree.query(cloud.row(i).data(), k + 1, indices.data(), dist2.data());

        std::size_t taken = 0;
        for (std::size_t m = 0; m < k + 1 && taken < k; ++m) {
            const auto j = static_cast<std::uint32_t>(indices[m]);
            if (j == i) continue;
            found.push_back({std::min(i, j), std::max(i, j), dist2[m]});
            kth_distance_sum += (++taken == k) ? std::sqrt(dist2[m]) : 0.0;
        }
    }

    // Symmetrise: a pair found from both sides appears twice after sorting.
    std::sort(found.begin(), found.end(), [](const Neighbor& x, const Neighbor& y) {
        return x.a != y.a ? x.a < y.a : x.b < y.b;
    });

    double sigma = options.sigma;
    if (sigma == 0.0) {
        sigma = kth_distance_sum / static_cast<double>(n);
        if (!(sigma > 0.0)) sigma = 1.0;
    }
    const double two_sigma2 = 2.0 * sigma * sigma;

    Triplets edges;
    edges.reserve(found.size());
    for (std::size_t first = 0; first < found.size();) {
        std::size_t last = first + 1;
        while (last < found.size() && found[last].a == found[first].a && found[last].b == found[first].b) ++last;

        if (!options.mutual || last - first > 1) {
            const double weight = options.weighted ? std::exp(-found[first].dist2 / two_sigma2) : 1.0;
            edges.emplace_back(static_cast<int>(found[first].a), static_cast<int>(found[first].b), weight);
        }
        first = last;
    }
    return finish(n, std::move(edges), std::move(layout));
}

// ---------------------------------------------------------------------------------------------------------------
// Small-world graphs
// ---------------------------------------------------------------------------------------------------------------

using Adjacency = std::vector<std::vector<std::uint32_t>>;

// Ring lattice: every node is joined to the k / 2 nodes on each side.
Adjacency ringLattice(std::uint32_t n, std::uint32_t k) {
    Adjacency adjacency(n);
    for (std::uint32_t u = 0; u < n; ++u) {
        for (std::uint32_t j = 1; j <= k / 2; ++j) {
            const auto v = static_cast<std::uint32_t>((static_cast<std::uint64_t>(u) + j) % n);
            adjacency[u].push_back(v);
            adjacency[v].push_back(u);
        }
    }
    return adjacency;
}

bool isNeighbor(const std::vector<std::uint32_t>& list, std::uint32_t node) {
    return std::find(list.begin(), list.end(), node) != list.end();
}

void eraseNeighbor(std::vector<std::uint32_t>& list, std::uint32_t node) {
    list.erase(std::find(list.begin(), list.end(), node));
}

// A uniformly random node that is neither u nor a neighbour of u (u must have fewer than n - 1 neighbours).
std::uint32_t randomNonNeighbor(const Adjacency& adjacency, std::uint32_t u, DeterministicRandom& rng) {
    const auto n = static_cast<std::uint64_t>(adjacency.size());
    while (true) {
        const auto w = static_cast<std::uint32_t>(rng.next() % n);
        if (w != u && !isNeighbor(adjacency[u], w)) return w;
    }
}

Topology fromAdjacency(const Adjacency& adjacency, Eigen::MatrixXd coords) {
    Triplets edges;
    for (std::uint32_t u = 0; u < adjacency.size(); ++u)
        for (std::uint32_t v : adjacency[u])
            if (u < v) addEdge(edges, u, v);
    return finish(static_cast<std::uint32_t>(adjacency.size()), std::move(edges), std::move(coords));
}

void requireLattice(std::uint32_t n, std::uint32_t k, double p, const char* who) {
    requireNodeCount(n, who);
    if (k % 2 != 0) invalid(std::string(who) + ": k must be even");
    if (n > 0 && k >= n) invalid(std::string(who) + ": k must be smaller than num_nodes");
    requireProbability(p, who, "p");
}

// ---------------------------------------------------------------------------------------------------------------
// Generalized Petersen graphs
// ---------------------------------------------------------------------------------------------------------------

Topology generalizedPetersenTopology(std::uint32_t n, std::uint32_t k) {
    Triplets edges;
    Eigen::MatrixXd coords = Eigen::MatrixXd::Zero(2 * n, 3);
    for (std::uint32_t i = 0; i < n; ++i) {
        addEdge(edges, i, (i + 1) % n);          // outer cycle
        addEdge(edges, i, n + i);                // spoke
        addEdge(edges, n + i, n + (i + k) % n);  // inner star polygon

        const double angle = constants::pi / 2.0 + 2.0 * constants::pi * static_cast<double>(i) / static_cast<double>(n);
        coords(i, 0) = std::cos(angle);
        coords(i, 1) = std::sin(angle);
        coords(n + i, 0) = 0.5 * std::cos(angle);
        coords(n + i, 1) = 0.5 * std::sin(angle);
    }
    return finish(2 * n, std::move(edges), std::move(coords));
}

// Consecutive layers completely joined; layer l is the column x = l, centred on y = 0.
Topology layeredTopology(const std::vector<std::uint32_t>& sizes) {
    std::uint32_t n = 0;
    for (const auto size : sizes) n += size;

    Triplets edges;
    Eigen::MatrixXd coords = Eigen::MatrixXd::Zero(n, 3);
    std::uint32_t first = 0;
    for (std::size_t l = 0; l < sizes.size(); ++l) {
        const std::uint32_t next = first + sizes[l];
        for (std::uint32_t i = first; i < next; ++i) {
            coords(i, 0) = static_cast<double>(l);
            coords(i, 1) = static_cast<double>(i - first) - 0.5 * (sizes[l] - 1.0);
            if (l + 1 < sizes.size())
                for (std::uint32_t j = 0; j < sizes[l + 1]; ++j) addEdge(edges, i, next + j);
        }
        first = next;
    }
    return finish(n, std::move(edges), std::move(coords));
}

}  // namespace

// ===============================================================================================================
// Deterministic families
// ===============================================================================================================

Complete::Complete(std::uint32_t num_nodes) : num_nodes_(num_nodes) { requireNodeCount(num_nodes, "Complete"); }

Topology Complete::topology() const {
    Triplets edges;
    edges.reserve(static_cast<std::size_t>(num_nodes_) * (num_nodes_ > 0 ? num_nodes_ - 1 : 0) / 2);
    for (std::uint32_t i = 0; i < num_nodes_; ++i)
        for (std::uint32_t j = i + 1; j < num_nodes_; ++j) addEdge(edges, i, j);
    return finish(num_nodes_, std::move(edges), circleCoords(num_nodes_));
}

Path::Path(std::uint32_t num_nodes) : num_nodes_(num_nodes) { requireNodeCount(num_nodes, "Path"); }

Topology Path::topology() const {
    Triplets edges;
    for (std::uint32_t i = 0; i + 1 < num_nodes_; ++i) addEdge(edges, i, i + 1);

    Eigen::MatrixXd coords = Eigen::MatrixXd::Zero(num_nodes_, 3);
    for (std::uint32_t i = 0; i < num_nodes_; ++i) coords(i, 0) = static_cast<double>(i);
    return finish(num_nodes_, std::move(edges), std::move(coords));
}

Ring::Ring(std::uint32_t num_nodes, std::uint32_t neighbors) : num_nodes_(num_nodes), neighbors_(neighbors) {
    requireNodeCount(num_nodes, "Ring");
    if (neighbors == 0) invalid("Ring: neighbors must be at least 1");
}

Topology Ring::topology() const {
    Triplets edges;
    for (std::uint32_t i = 0; i < num_nodes_; ++i) {
        for (std::uint32_t step = 1; step <= neighbors_; ++step) {
            const auto j = static_cast<std::uint32_t>((static_cast<std::uint64_t>(i) + step) % num_nodes_);
            addEdge(edges, i, j);
        }
    }
    return finish(num_nodes_, std::move(edges), circleCoords(num_nodes_));
}

Star::Star(std::uint32_t num_nodes) : num_nodes_(num_nodes) { requireNodeCount(num_nodes, "Star"); }

Topology Star::topology() const {
    Triplets edges;
    for (std::uint32_t i = 1; i < num_nodes_; ++i) addEdge(edges, 0, i);

    Eigen::MatrixXd coords = Eigen::MatrixXd::Zero(num_nodes_, 3);
    for (std::uint32_t i = 1; i < num_nodes_; ++i) {
        const double angle = 2.0 * constants::pi * static_cast<double>(i - 1) / static_cast<double>(num_nodes_ - 1);
        coords(i, 0) = std::cos(angle);
        coords(i, 1) = std::sin(angle);
    }
    return finish(num_nodes_, std::move(edges), std::move(coords));
}

Grid2d::Grid2d(std::uint32_t rows, std::uint32_t cols) : rows_(rows), cols_(cols) {
    requireNodeCount(static_cast<std::uint64_t>(rows) * cols, "Grid2d");
}

Topology Grid2d::topology() const {
    const std::uint32_t n = rows_ * cols_;
    Triplets edges;
    Eigen::MatrixXd coords = Eigen::MatrixXd::Zero(n, 3);
    for (std::uint32_t r = 0; r < rows_; ++r) {
        for (std::uint32_t c = 0; c < cols_; ++c) {
            const std::uint32_t id = r * cols_ + c;
            if (c + 1 < cols_) addEdge(edges, id, id + 1);
            if (r + 1 < rows_) addEdge(edges, id, id + cols_);
            coords(id, 0) = static_cast<double>(c);
            coords(id, 1) = static_cast<double>(r);
        }
    }
    return finish(n, std::move(edges), std::move(coords));
}

Torus::Torus(std::uint32_t rows, std::uint32_t cols) : rows_(rows), cols_(cols) {
    requireNodeCount(static_cast<std::uint64_t>(rows) * cols, "Torus");
}

Topology Torus::topology() const {
    constexpr double major_radius = 2.0, minor_radius = 1.0;

    const std::uint32_t n = rows_ * cols_;
    Triplets edges;
    Eigen::MatrixXd coords = Eigen::MatrixXd::Zero(n, 3);
    for (std::uint32_t r = 0; r < rows_; ++r) {
        for (std::uint32_t c = 0; c < cols_; ++c) {
            const std::uint32_t id = r * cols_ + c;
            addEdge(edges, id, r * cols_ + (c + 1) % cols_);
            addEdge(edges, id, ((r + 1) % rows_) * cols_ + c);

            const double theta = 2.0 * constants::pi * static_cast<double>(r) / static_cast<double>(rows_);
            const double phi = 2.0 * constants::pi * static_cast<double>(c) / static_cast<double>(cols_);
            const double radius = major_radius + minor_radius * std::cos(theta);
            coords(id, 0) = radius * std::cos(phi);
            coords(id, 1) = radius * std::sin(phi);
            coords(id, 2) = minor_radius * std::sin(theta);
        }
    }
    return finish(n, std::move(edges), std::move(coords));
}

BalancedTree::BalancedTree(std::uint32_t branching, std::uint32_t height) : branching_(branching), height_(height) {
    if (branching == 0) invalid("BalancedTree: branching must be at least 1");
    balancedTreeSize(branching, height);  // throws when the tree has too many nodes
}

Topology BalancedTree::topology() const {
    const auto n = static_cast<std::uint32_t>(balancedTreeSize(branching_, height_));

    Triplets edges;
    for (std::uint32_t i = 1; i < n; ++i) addEdge(edges, (i - 1) / branching_, i);

    Eigen::MatrixXd coords = Eigen::MatrixXd::Zero(n, 3);
    std::uint64_t first = 0, level_size = 1;
    for (std::uint32_t level = 0; level <= height_; ++level) {
        for (std::uint64_t k = 0; k < level_size; ++k) {
            coords(first + k, 0) = (static_cast<double>(k) + 0.5) / static_cast<double>(level_size);
            coords(first + k, 1) = -static_cast<double>(level);
        }
        first += level_size;
        level_size *= branching_;
    }
    return finish(n, std::move(edges), std::move(coords));
}

Wheel::Wheel(std::uint32_t num_nodes) : num_nodes_(num_nodes) { requireNodeCount(num_nodes, "Wheel"); }

Topology Wheel::topology() const {
    Triplets edges;
    Eigen::MatrixXd coords = Eigen::MatrixXd::Zero(num_nodes_, 3);
    for (std::uint32_t i = 1; i < num_nodes_; ++i) {
        addEdge(edges, 0, i);
        addEdge(edges, i, i + 1 < num_nodes_ ? i + 1 : 1);  // the rim closes on itself

        const double angle = 2.0 * constants::pi * static_cast<double>(i - 1) / static_cast<double>(num_nodes_ - 1);
        coords(i, 0) = std::cos(angle);
        coords(i, 1) = std::sin(angle);
    }
    return finish(num_nodes_, std::move(edges), std::move(coords));
}

CompleteBipartite::CompleteBipartite(std::uint32_t size_a, std::uint32_t size_b) : size_a_(size_a), size_b_(size_b) {
    requireNodeCount(static_cast<std::uint64_t>(size_a) + size_b, "CompleteBipartite");
}

Topology CompleteBipartite::topology() const { return layeredTopology({size_a_, size_b_}); }

FullyConnected::FullyConnected(std::vector<std::uint32_t> layer_sizes) : layer_sizes_(std::move(layer_sizes)) {
    if (layer_sizes_.empty()) invalid("FullyConnected: layer_sizes must not be empty");
    std::uint64_t total = 0;
    for (const auto size : layer_sizes_) requireNodeCount(total += size, "FullyConnected");
}

Topology FullyConnected::topology() const { return layeredTopology(layer_sizes_); }

Grid3d::Grid3d(std::uint32_t layers, std::uint32_t rows, std::uint32_t cols)
    : layers_(layers), rows_(rows), cols_(cols) {
    requireNodeCount(static_cast<std::uint64_t>(layers) * rows * cols, "Grid3d");
}

Topology Grid3d::topology() const {
    const auto n = static_cast<std::uint32_t>(static_cast<std::uint64_t>(layers_) * rows_ * cols_);
    Triplets edges;
    Eigen::MatrixXd coords = Eigen::MatrixXd::Zero(n, 3);
    for (std::uint32_t l = 0; l < layers_; ++l) {
        for (std::uint32_t r = 0; r < rows_; ++r) {
            for (std::uint32_t c = 0; c < cols_; ++c) {
                const std::uint32_t id = (l * rows_ + r) * cols_ + c;
                if (c + 1 < cols_) addEdge(edges, id, id + 1);
                if (r + 1 < rows_) addEdge(edges, id, id + cols_);
                if (l + 1 < layers_) addEdge(edges, id, id + rows_ * cols_);
                coords(id, 0) = static_cast<double>(c);
                coords(id, 1) = static_cast<double>(r);
                coords(id, 2) = static_cast<double>(l);
            }
        }
    }
    return finish(n, std::move(edges), std::move(coords));
}

Hypercube::Hypercube(std::uint32_t dimension) : dimension_(dimension) {
    if (dimension > 31) invalid("Hypercube: dimension is too large");
    requireNodeCount(1ULL << dimension, "Hypercube");
}

Topology Hypercube::topology() const {
    const auto n = static_cast<std::uint32_t>(1ULL << dimension_);
    const std::uint32_t low_bits = (dimension_ + 1) / 2;

    Triplets edges;
    edges.reserve(static_cast<std::size_t>(n) * dimension_ / 2);
    Eigen::MatrixXd coords = Eigen::MatrixXd::Zero(n, 3);
    for (std::uint32_t i = 0; i < n; ++i) {
        for (std::uint32_t bit = 0; bit < dimension_; ++bit) {
            const std::uint32_t j = i ^ (1U << bit);
            if (i < j) addEdge(edges, i, j);
        }
        coords(i, 0) = static_cast<double>(i & ((1ULL << low_bits) - 1));
        coords(i, 1) = static_cast<double>(static_cast<std::uint64_t>(i) >> low_bits);
    }
    return finish(n, std::move(edges), std::move(coords));
}

RingOfCliques::RingOfCliques(std::uint32_t num_cliques, std::uint32_t clique_size)
    : num_cliques_(num_cliques), clique_size_(clique_size) {
    if (num_cliques == 0) invalid("RingOfCliques: num_cliques must be at least 1");
    if (clique_size == 0) invalid("RingOfCliques: clique_size must be at least 1");
    requireNodeCount(static_cast<std::uint64_t>(num_cliques) * clique_size, "RingOfCliques");
}

Topology RingOfCliques::topology() const {
    const std::uint32_t m = clique_size_;
    const std::uint32_t n = num_cliques_ * m;

    // the cliques are 2 apart on a circle whose circumference leaves a gap between neighbours
    const double big_radius = std::max(2.5, 2.5 * num_cliques_ / (2.0 * constants::pi));

    Triplets edges;
    Eigen::MatrixXd coords = Eigen::MatrixXd::Zero(n, 3);
    for (std::uint32_t c = 0; c < num_cliques_; ++c) {
        const std::uint32_t first = c * m;
        for (std::uint32_t i = 0; i < m; ++i)
            for (std::uint32_t j = i + 1; j < m; ++j) addEdge(edges, first + i, first + j);
        addEdge(edges, first + m - 1, ((c + 1) % num_cliques_) * m);  // bridge to the next clique

        const double center_angle = 2.0 * constants::pi * static_cast<double>(c) / static_cast<double>(num_cliques_);
        for (std::uint32_t i = 0; i < m; ++i) {
            const double angle = 2.0 * constants::pi * static_cast<double>(i) / static_cast<double>(m);
            coords(first + i, 0) = big_radius * std::cos(center_angle) + (m > 1 ? std::cos(angle) : 0.0);
            coords(first + i, 1) = big_radius * std::sin(center_angle) + (m > 1 ? std::sin(angle) : 0.0);
        }
    }
    return finish(n, std::move(edges), std::move(coords));
}

Circulant::Circulant(std::uint32_t num_nodes, std::vector<std::uint32_t> offsets)
    : num_nodes_(num_nodes), offsets_(std::move(offsets)) {
    requireNodeCount(num_nodes, "Circulant");
    for (std::uint32_t d : offsets_)
        if (d < 1 || d >= num_nodes) invalid("Circulant: every offset must be in 1 .. num_nodes - 1");
}

Topology Circulant::topology() const {
    Triplets edges;
    edges.reserve(static_cast<std::size_t>(num_nodes_) * offsets_.size());
    for (std::uint32_t i = 0; i < num_nodes_; ++i)
        for (std::uint32_t d : offsets_) addEdge(edges, i, static_cast<std::uint32_t>((static_cast<std::uint64_t>(i) + d) % num_nodes_));
    return finish(num_nodes_, std::move(edges), circleCoords(num_nodes_));
}

Harary::Harary(std::uint32_t num_nodes, std::uint32_t degree) : num_nodes_(num_nodes), degree_(degree) {
    requireNodeCount(num_nodes, "Harary");
    if (num_nodes == 0) return;
    if (degree >= num_nodes) invalid("Harary: degree must be smaller than num_nodes");
    if ((static_cast<std::uint64_t>(num_nodes) * degree) % 2 != 0) invalid("Harary: num_nodes * degree must be even");
}

Topology Harary::topology() const {
    Triplets edges;
    edges.reserve(static_cast<std::size_t>(num_nodes_) * degree_ / 2);
    for (std::uint32_t i = 0; i < num_nodes_; ++i) {
        for (std::uint32_t d = 1; d <= degree_ / 2; ++d) addEdge(edges, i, (i + d) % num_nodes_);
        if (degree_ % 2 == 1) addEdge(edges, i, (i + num_nodes_ / 2) % num_nodes_);  // n is even here
    }
    return finish(num_nodes_, std::move(edges), circleCoords(num_nodes_));
}

Rook::Rook(std::uint32_t rows, std::uint32_t cols) : rows_(rows), cols_(cols) {
    requireNodeCount(static_cast<std::uint64_t>(rows) * cols, "Rook");
}

Topology Rook::topology() const {
    const std::uint32_t n = rows_ * cols_;
    Triplets edges;
    Eigen::MatrixXd coords = Eigen::MatrixXd::Zero(n, 3);
    for (std::uint32_t r = 0; r < rows_; ++r) {
        for (std::uint32_t c = 0; c < cols_; ++c) {
            const std::uint32_t id = r * cols_ + c;
            for (std::uint32_t c2 = c + 1; c2 < cols_; ++c2) addEdge(edges, id, r * cols_ + c2);  // same row
            for (std::uint32_t r2 = r + 1; r2 < rows_; ++r2) addEdge(edges, id, r2 * cols_ + c);  // same column
            coords(id, 0) = static_cast<double>(c);
            coords(id, 1) = static_cast<double>(r);
        }
    }
    return finish(n, std::move(edges), std::move(coords));
}

GeneralizedPetersen::GeneralizedPetersen(std::uint32_t n, std::uint32_t k) : n_(n), k_(k) {
    requireNodeCount(2ULL * n, "GeneralizedPetersen");
    if (k < 1 || 2ULL * k >= n) invalid("GeneralizedPetersen: k must satisfy 1 <= k and 2k < n");
}

Topology GeneralizedPetersen::topology() const { return generalizedPetersenTopology(n_, k_); }

Topology Petersen::topology() const { return generalizedPetersenTopology(5, 2); }

// ===============================================================================================================
// Random models
// ===============================================================================================================

ErdosRenyi::ErdosRenyi(std::uint32_t num_nodes, double p) : num_nodes_(num_nodes), p_(p) {
    requireNodeCount(num_nodes, "ErdosRenyi");
    requireProbability(p, "ErdosRenyi", "p");
}

Topology ErdosRenyi::topology() const {
    DeterministicRandom rng({seed_, kTagErdosRenyi});
    Triplets edges;
    sampleTriangle(num_nodes_, p_, rng, [&](std::uint64_t v, std::uint64_t w) {
        addEdge(edges, static_cast<std::uint32_t>(v), static_cast<std::uint32_t>(w));
    });
    return finish(num_nodes_, std::move(edges));
}

BarabasiAlbert::BarabasiAlbert(std::uint32_t num_nodes, std::uint32_t attach)
    : num_nodes_(num_nodes), attach_(attach) {
    requireNodeCount(num_nodes, "BarabasiAlbert");
    if (attach < 1 || attach >= num_nodes) invalid("BarabasiAlbert: attach must satisfy 1 <= attach < num_nodes");
}

Topology BarabasiAlbert::topology() const {
    DeterministicRandom rng({seed_, kTagBarabasiAlbert});
    Triplets edges;

    // `repeated` holds every node once per incident edge, so a uniform pick from it is a degree-proportional pick
    std::vector<std::uint32_t> repeated;
    repeated.reserve(2 * static_cast<std::size_t>(num_nodes_) * attach_);

    for (std::uint32_t leaf = 1; leaf <= attach_; ++leaf) {  // initial star on attach + 1 nodes
        addEdge(edges, 0, leaf);
        repeated.push_back(0);
        repeated.push_back(leaf);
    }

    std::vector<std::uint32_t> targets;
    for (std::uint32_t source = attach_ + 1; source < num_nodes_; ++source) {
        targets.clear();
        while (targets.size() < attach_) {
            const std::uint32_t candidate = repeated[rng.next() % repeated.size()];
            if (std::find(targets.begin(), targets.end(), candidate) == targets.end()) targets.push_back(candidate);
        }
        for (std::uint32_t target : targets) {
            addEdge(edges, source, target);
            repeated.push_back(target);
            repeated.push_back(source);
        }
    }
    return finish(num_nodes_, std::move(edges));
}

RandomRegular::RandomRegular(std::uint32_t num_nodes, std::uint32_t degree)
    : num_nodes_(num_nodes), degree_(degree) {
    requireNodeCount(num_nodes, "RandomRegular");
    if (num_nodes == 0) return;
    if (degree >= num_nodes) invalid("RandomRegular: degree must be smaller than num_nodes");
    if ((static_cast<std::uint64_t>(num_nodes) * degree) % 2 != 0)
        invalid("RandomRegular: num_nodes * degree must be even");
}

Topology RandomRegular::topology() const {
    if (num_nodes_ == 0) return finish(0, {});

    DeterministicRandom rng({seed_, kTagRandomRegular});

    // Dense case: sample the (n - 1 - degree)-regular complement instead, which pairs up much more easily.
    const bool use_complement = 2ULL * degree_ > num_nodes_ - 1ULL;
    const std::uint32_t sampled_degree = use_complement ? num_nodes_ - 1 - degree_ : degree_;

    constexpr int kMaxRestarts = 1000;
    Triplets edges;
    bool ok = false;
    for (int restart = 0; restart < kMaxRestarts && !ok; ++restart)
        ok = pairStubs(num_nodes_, sampled_degree, rng, edges);
    if (!ok) throw std::runtime_error("RandomRegular: could not build the graph, try another seed");

    if (!use_complement) return finish(num_nodes_, std::move(edges));

    Topology sampled = finish(num_nodes_, std::move(edges));
    return finish(num_nodes_, complementOf(num_nodes_, sampled.edges));
}

StochasticBlockModel::StochasticBlockModel(std::vector<std::uint32_t> block_sizes, double p_intra, double p_inter)
    : block_sizes_(std::move(block_sizes)), p_intra_(p_intra), p_inter_(p_inter) {
    requireProbability(p_intra, "StochasticBlockModel", "p_intra");
    requireProbability(p_inter, "StochasticBlockModel", "p_inter");

    std::uint64_t total = 0;
    for (std::uint32_t size : block_sizes_) total += size;
    requireNodeCount(total, "StochasticBlockModel");
}

StochasticBlockModel::StochasticBlockModel(std::uint32_t num_nodes, std::uint32_t num_blocks, double p_intra,
                                           double p_inter)
    : StochasticBlockModel(
          [&] {
              if (num_blocks == 0) invalid("StochasticBlockModel: num_blocks must be at least 1");
              std::vector<std::uint32_t> sizes(num_blocks, num_nodes / num_blocks);
              for (std::uint32_t b = 0; b < num_nodes % num_blocks; ++b) ++sizes[b];
              return sizes;
          }(),
          p_intra, p_inter) {}

Topology StochasticBlockModel::topology() const {
    std::vector<std::uint64_t> offset(block_sizes_.size() + 1, 0);
    for (std::size_t b = 0; b < block_sizes_.size(); ++b) offset[b + 1] = offset[b] + block_sizes_[b];

    DeterministicRandom rng({seed_, kTagBlockModel});
    Triplets edges;
    for (std::size_t a = 0; a < block_sizes_.size(); ++a) {
        sampleTriangle(block_sizes_[a], p_intra_, rng, [&](std::uint64_t v, std::uint64_t w) {
            addEdge(edges, static_cast<std::uint32_t>(offset[a] + v), static_cast<std::uint32_t>(offset[a] + w));
        });
        for (std::size_t b = a + 1; b < block_sizes_.size(); ++b) {
            sampleRectangle(block_sizes_[a], block_sizes_[b], p_inter_, rng, [&](std::uint64_t r, std::uint64_t c) {
                addEdge(edges, static_cast<std::uint32_t>(offset[a] + r), static_cast<std::uint32_t>(offset[b] + c));
            });
        }
    }
    return finish(static_cast<std::uint32_t>(offset.back()), std::move(edges));
}

WattsStrogatz::WattsStrogatz(std::uint32_t num_nodes, std::uint32_t k, double p)
    : num_nodes_(num_nodes), k_(k), p_(p) {
    requireLattice(num_nodes, k, p, "WattsStrogatz");
}

Topology WattsStrogatz::topology() const {
    DeterministicRandom rng({seed_, kTagWattsStrogatz});
    Adjacency adjacency = ringLattice(num_nodes_, k_);

    // layer by layer (edges {u, u + j}), every edge keeps u and moves its other end to a random node
    for (std::uint32_t j = 1; j <= k_ / 2; ++j) {
        for (std::uint32_t u = 0; u < num_nodes_; ++u) {
            if (!(rng.uniform() < p_)) continue;
            if (adjacency[u].size() + 1 >= num_nodes_) continue;  // u is adjacent to everybody already

            const auto v = static_cast<std::uint32_t>((static_cast<std::uint64_t>(u) + j) % num_nodes_);
            if (!isNeighbor(adjacency[u], v)) continue;

            const std::uint32_t w = randomNonNeighbor(adjacency, u, rng);
            eraseNeighbor(adjacency[u], v);
            eraseNeighbor(adjacency[v], u);
            adjacency[u].push_back(w);
            adjacency[w].push_back(u);
        }
    }
    return fromAdjacency(adjacency, circleCoords(num_nodes_));
}

NewmanWattsStrogatz::NewmanWattsStrogatz(std::uint32_t num_nodes, std::uint32_t k, double p)
    : num_nodes_(num_nodes), k_(k), p_(p) {
    requireLattice(num_nodes, k, p, "NewmanWattsStrogatz");
}

Topology NewmanWattsStrogatz::topology() const {
    DeterministicRandom rng({seed_, kTagNewmanWatts});
    Adjacency adjacency = ringLattice(num_nodes_, k_);

    for (std::uint32_t j = 1; j <= k_ / 2; ++j) {
        for (std::uint32_t u = 0; u < num_nodes_; ++u) {
            if (!(rng.uniform() < p_)) continue;
            if (adjacency[u].size() + 1 >= num_nodes_) continue;

            const std::uint32_t w = randomNonNeighbor(adjacency, u, rng);
            adjacency[u].push_back(w);
            adjacency[w].push_back(u);
        }
    }
    return fromAdjacency(adjacency, circleCoords(num_nodes_));
}

RandomTree::RandomTree(std::uint32_t num_nodes) : num_nodes_(num_nodes) { requireNodeCount(num_nodes, "RandomTree"); }

Topology RandomTree::topology() const {
    const std::uint32_t n = num_nodes_;
    Triplets edges;
    if (n == 2) addEdge(edges, 0, 1);
    if (n < 3) return finish(n, std::move(edges));

    // Pruefer sequence: n - 2 uniform labels, decoded in linear time
    DeterministicRandom rng({seed_, kTagRandomTree});
    std::vector<std::uint32_t> sequence(n - 2), degree(n, 1);
    for (std::uint32_t& label : sequence) {
        label = static_cast<std::uint32_t>(rng.next() % n);
        ++degree[label];
    }

    std::uint32_t pointer = 0;
    while (degree[pointer] != 1) ++pointer;
    std::uint32_t leaf = pointer;
    for (std::uint32_t v : sequence) {
        addEdge(edges, leaf, v);
        if (--degree[v] == 1 && v < pointer) {
            leaf = v;
        } else {
            do {
                ++pointer;
            } while (degree[pointer] != 1);
            leaf = pointer;
        }
    }
    addEdge(edges, leaf, n - 1);
    return finish(n, std::move(edges));
}

// ===============================================================================================================
// Point clouds
// ===============================================================================================================

NearestNeighbors::NearestNeighbors(Eigen::MatrixXd points) : points_(std::move(points)) {
    if (points_.rows() > 0 && points_.cols() == 0) invalid("NearestNeighbors: the points need at least one coordinate");
    requireNodeCount(static_cast<std::uint64_t>(points_.rows()), "NearestNeighbors");
}

Topology NearestNeighbors::topology() const { return neighborTopology(points_, options_); }

Sensor::Sensor(std::uint32_t num_nodes) : num_nodes_(num_nodes) { requireNodeCount(num_nodes, "Sensor"); }

Topology Sensor::topology() const {
    DeterministicRandom rng({seed_, kTagSensor});

    Eigen::MatrixXd points(num_nodes_, 2);
    for (std::uint32_t i = 0; i < num_nodes_; ++i) {
        points(i, 0) = rng.uniform();
        points(i, 1) = rng.uniform();
    }
    return neighborTopology(points, options_);
}

Comet::Comet(std::uint32_t num_nodes, std::uint32_t star_degree) : num_nodes_(num_nodes), star_degree_(star_degree) {
    requireNodeCount(num_nodes, "Comet");
    if (star_degree == 0 || star_degree >= num_nodes) throw std::invalid_argument("Comet: needs 1 <= star_degree < num_nodes");
}

Topology Comet::topology() const {
    Topology topology{num_nodes_, {}, Eigen::MatrixXd::Zero(num_nodes_, 3)};
    for (std::uint32_t i = 1; i <= star_degree_; ++i) {
        const double angle = 2.0 * constants::pi * i / star_degree_;
        topology.edges.emplace_back(0, i, 1.0);
        topology.coords(i, 0) = std::cos(angle);
        topology.coords(i, 1) = std::sin(angle);
    }
    for (std::uint32_t i = star_degree_ + 1; i < num_nodes_; ++i) {
        topology.edges.emplace_back(i - 1, i, 1.0);
        topology.coords(i, 0) = i - star_degree_ + 1.0;
    }
    return topology;
}

Spiral::Spiral(std::uint32_t num_nodes) : num_nodes_(num_nodes) {
    requireNodeCount(num_nodes, "Spiral");
    setNeighbors(24);
}

Spiral& Spiral::setTurns(double turns) {
    requireNonNegative(turns, "Spiral::setTurns", "turns");
    turns_ = turns;
    return *this;
}

Spiral& Spiral::setStart(double degrees) {
    requireNonNegative(degrees, "Spiral::setStart", "degrees");
    start_ = degrees;
    return *this;
}

Spiral& Spiral::setNoise(double noise) {
    requireNonNegative(noise, "Spiral::setNoise", "noise");
    noise_ = noise;
    return *this;
}

Spiral& Spiral::setBandwidth(std::uint32_t bandwidth) {
    if (bandwidth == 0) throw std::invalid_argument("Spiral::setBandwidth: bandwidth must be at least 1");
    bandwidth_ = bandwidth;
    return *this;
}

Topology Spiral::topology() const {
    DeterministicRandom rng({seed_, kTagSpiral});

    std::vector<double> u(num_nodes_);
    for (double& value : u) value = rng.uniform();
    std::sort(u.begin(), u.end());

    Eigen::MatrixXd points(num_nodes_, 2);
    for (std::uint32_t i = 0; i < num_nodes_; ++i) {
        const double angle = start_ * constants::pi / 180.0 + std::sqrt(u[i]) * turns_ * 2.0 * constants::pi;
        points(i, 0) = std::cos(angle) * angle + noise_ * rng.uniform();
        points(i, 1) = -std::sin(angle) * angle + noise_ * rng.uniform();
    }
    Topology topology = neighborTopology(points, options_);
    const auto far = [this](const auto& e) { return static_cast<std::uint32_t>(std::abs(e.row() - e.col())) >= bandwidth_; };
    topology.edges.erase(std::remove_if(topology.edges.begin(), topology.edges.end(), far), topology.edges.end());
    return topology;
}

namespace {

constexpr double kIranBorder[][2] = {
#include "IranBorder.inc"
};
constexpr std::size_t kIranBorderSize = std::size(kIranBorder);

Eigen::MatrixXd iranOutline() {
    const double scale = std::cos(32.5 * constants::pi / 180.0);
    Eigen::MatrixXd outline(static_cast<Eigen::Index>(kIranBorderSize), 2);
    for (std::size_t i = 0; i < kIranBorderSize; ++i) {
        outline(static_cast<Eigen::Index>(i), 0) = scale * kIranBorder[i][0];
        outline(static_cast<Eigen::Index>(i), 1) = kIranBorder[i][1];
    }
    return outline;
}

/// `count` points at equal arc length along the closed outline.
Eigen::MatrixXd alongOutline(const Eigen::MatrixXd& outline, Eigen::Index count) {
    const Eigen::Index m = outline.rows();
    Eigen::VectorXd length(m);
    for (Eigen::Index i = 0; i < m; ++i) length(i) = (outline.row((i + 1) % m) - outline.row(i)).norm();

    Eigen::MatrixXd points(count, 2);
    const double step = length.sum() / static_cast<double>(count);
    Eigen::Index segment = 0;
    double start = 0.0;
    for (Eigen::Index k = 0; k < count; ++k) {
        const double at = step * static_cast<double>(k);
        while (segment + 1 < m && start + length(segment) < at) start += length(segment++);
        const double t = length(segment) > 0.0 ? (at - start) / length(segment) : 0.0;
        points.row(k) = (1.0 - t) * outline.row(segment) + t * outline.row((segment + 1) % m);
    }
    return points;
}

bool insideOutline(const Eigen::MatrixXd& outline, double x, double y) {
    bool inside = false;
    for (Eigen::Index i = 0, j = outline.rows() - 1; i < outline.rows(); j = i++) {
        const double xi = outline(i, 0), yi = outline(i, 1), xj = outline(j, 0), yj = outline(j, 1);
        if ((yi > y) != (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi) inside = !inside;
    }
    return inside;
}

/// Whether the chord a-b stays inside, checked at sample points.
bool chordInside(const Eigen::MatrixXd& outline, const Eigen::MatrixXd& points, Eigen::Index a, Eigen::Index b) {
    constexpr int samples = 24;
    for (int s = 1; s < samples; ++s) {
        const Eigen::RowVector2d p = points.row(a) + (points.row(b) - points.row(a)) * (static_cast<double>(s) / samples);
        if (!insideOutline(outline, p.x(), p.y())) return false;
    }
    return true;
}

}  // namespace

Iran::Iran(std::uint32_t num_nodes) : num_nodes_(num_nodes) {
    if (num_nodes < 20) throw std::invalid_argument("Iran: needs at least 20 nodes");
    requireNodeCount(num_nodes, "Iran");
}

Iran& Iran::setStringArt(bool string_art) {
    string_art_ = string_art;
    return *this;
}

Topology Iran::topology() const {
    const Eigen::MatrixXd outline = iranOutline();
    const Eigen::Index n = num_nodes_;
    const Eigen::Index border = string_art_ ? n : std::max<Eigen::Index>(16, n * 9 / 40);

    Eigen::MatrixXd points(n, 2);
    points.topRows(border) = alongOutline(outline, border);

    if (border < n) {
        // farthest point sampling over a grid of the inside
        const Eigen::RowVector2d low = outline.colwise().minCoeff(), high = outline.colwise().maxCoeff();
        const Eigen::Index side = std::max<Eigen::Index>(150, static_cast<Eigen::Index>(4.0 * std::sqrt(static_cast<double>(n))));
        std::vector<Eigen::RowVector2d> candidates;
        for (Eigen::Index i = 0; i < side; ++i) {
            for (Eigen::Index j = 0; j < side; ++j) {
                const double x = low.x() + (high.x() - low.x()) * (static_cast<double>(i) + 0.5) / static_cast<double>(side);
                const double y = low.y() + (high.y() - low.y()) * (static_cast<double>(j) + 0.5) / static_cast<double>(side);
                if (insideOutline(outline, x, y)) candidates.emplace_back(x, y);
            }
        }
        if (candidates.size() < static_cast<std::size_t>(n - border)) throw std::invalid_argument("Iran: too many nodes");

        std::vector<double> distance(candidates.size(), std::numeric_limits<double>::max());
        const auto update = [&](const Eigen::RowVector2d& p) {
            for (std::size_t c = 0; c < candidates.size(); ++c) distance[c] = std::min(distance[c], (candidates[c] - p).squaredNorm());
        };
        for (Eigen::Index i = 0; i < border; ++i) update(points.row(i));
        for (Eigen::Index k = border; k < n; ++k) {
            const auto far = std::max_element(distance.begin(), distance.end()) - distance.begin();
            points.row(k) = candidates[static_cast<std::size_t>(far)];
            update(points.row(k));
        }
    }

    Topology topology{num_nodes_, {}, Eigen::MatrixXd::Zero(n, 3)};
    topology.coords.leftCols(2) = points;
    const auto join = [&topology](Eigen::Index a, Eigen::Index b) {
        topology.edges.emplace_back(static_cast<std::uint32_t>(std::min(a, b)), static_cast<std::uint32_t>(std::max(a, b)), 1.0);
    };
    for (Eigen::Index i = 0; i < border; ++i) join(i, (i + 1) % border);  // the outline keeps the graph connected

    const auto onOutline = [border](Eigen::Index a, Eigen::Index b) {
        return a < border && b < border && (std::abs(a - b) == 1 || std::abs(a - b) == border - 1);
    };
    if (string_art_) {
        // two rounds of curve stitching: pin i to pin i + step
        for (const double fraction : {0.17, 0.28}) {
            const auto step = static_cast<Eigen::Index>(fraction * static_cast<double>(n));
            for (Eigen::Index i = 0; i < n; ++i) {
                const Eigen::Index j = (i + step) % n;
                if (step > 1 && !onOutline(i, j) && chordInside(outline, points, i, j)) join(i, j);
            }
        }
        return topology;
    }
    // Gabriel graph from the nearest neighbours: a point inside the circle on a-b is nearer to a than b is, so only
    // the neighbours listed before b can block that edge.  32 are plenty for evenly spread points.
    const PointMatrix cloud = points;
    KdTree tree(2, std::cref(cloud), 10);
    const auto k = static_cast<std::size_t>(std::min<Eigen::Index>(n, 32));
    std::vector<Eigen::Index> near(k);
    std::vector<double> squared(k);
    std::vector<std::pair<Eigen::Index, Eigen::Index>> pairs;
    for (Eigen::Index a = 0; a < n; ++a) {
        tree.query(cloud.row(a).data(), k, near.data(), squared.data());
        for (std::size_t m = 0; m < k; ++m) {
            const Eigen::Index b = near[m];
            if (b == a || onOutline(a, b)) continue;
            const Eigen::RowVector2d center = 0.5 * (points.row(a) + points.row(b));
            const double radius = 0.25 * squared[m];
            const bool blocked = std::any_of(near.begin(), near.begin() + static_cast<std::ptrdiff_t>(m), [&](Eigen::Index c) {
                return c != a && (points.row(c) - center).squaredNorm() <= radius;
            });
            if (!blocked) pairs.emplace_back(std::min(a, b), std::max(a, b));
        }
    }
    std::sort(pairs.begin(), pairs.end());
    pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
    for (const auto& [a, b] : pairs)
        if (chordInside(outline, points, a, b)) join(a, b);
    return topology;
}

SwissRoll::SwissRoll(std::uint32_t num_nodes) : num_nodes_(num_nodes) { requireNodeCount(num_nodes, "SwissRoll"); }

SwissRoll& SwissRoll::setNoise(double noise) {
    requireNonNegative(noise, "SwissRoll::setNoise", "noise");
    noise_ = noise;
    return *this;
}

Topology SwissRoll::topology() const {
    DeterministicRandom rng({seed_, kTagSwissRoll});

    Eigen::MatrixXd points(num_nodes_, 3);
    for (std::uint32_t i = 0; i < num_nodes_; ++i) {
        const double t = 1.5 * constants::pi * (1.0 + 2.0 * rng.uniform());
        const double height = 21.0 * rng.uniform();
        points(i, 0) = t * std::cos(t) + noise_ * rng.normal();
        points(i, 1) = height + noise_ * rng.normal();
        points(i, 2) = t * std::sin(t) + noise_ * rng.normal();
    }
    return neighborTopology(points, options_);
}

TwoMoons::TwoMoons(std::uint32_t num_nodes) : num_nodes_(num_nodes) { requireNodeCount(num_nodes, "TwoMoons"); }

TwoMoons& TwoMoons::setNoise(double noise) {
    requireNonNegative(noise, "TwoMoons::setNoise", "noise");
    noise_ = noise;
    return *this;
}

Topology TwoMoons::topology() const {
    DeterministicRandom rng({seed_, kTagTwoMoons});

    const std::uint32_t upper = (num_nodes_ + 1) / 2;
    Eigen::MatrixXd points(num_nodes_, 2);
    for (std::uint32_t i = 0; i < num_nodes_; ++i) {
        const double angle = constants::pi * rng.uniform();
        const bool is_upper = i < upper;
        points(i, 0) = (is_upper ? std::cos(angle) : 1.0 - std::cos(angle)) + noise_ * rng.normal();
        points(i, 1) = (is_upper ? std::sin(angle) : 0.5 - std::sin(angle)) + noise_ * rng.normal();
    }
    return neighborTopology(points, options_);
}

Sphere::Sphere(std::uint32_t num_nodes) : num_nodes_(num_nodes) { requireNodeCount(num_nodes, "Sphere"); }

Topology Sphere::topology() const {
    DeterministicRandom rng({seed_, kTagSphere});

    Eigen::MatrixXd points(num_nodes_, 3);
    for (std::uint32_t i = 0; i < num_nodes_; ++i) {
        Eigen::Vector3d p;
        double norm = 0.0;
        do {  // a normalised Gaussian vector is uniform on the sphere
            p << rng.normal(), rng.normal(), rng.normal();
            norm = p.norm();
        } while (norm < 1e-12);
        points.row(i) = (p / norm).transpose();
    }
    return neighborTopology(points, options_);
}

RandomGeometric::RandomGeometric(std::uint32_t num_nodes, double radius) : num_nodes_(num_nodes), radius_(radius) {
    requireNodeCount(num_nodes, "RandomGeometric");
    requireNonNegative(radius, "RandomGeometric", "radius");
}

RandomGeometric& RandomGeometric::setDimension(std::uint32_t dimension) {
    if (dimension < 1 || dimension > 3) invalid("RandomGeometric::setDimension: dimension must be 1, 2 or 3");
    dimension_ = dimension;
    return *this;
}

Topology RandomGeometric::topology() const {
    DeterministicRandom rng({seed_, kTagGeometric});

    const std::uint32_t n = num_nodes_, dim = dimension_;
    Eigen::MatrixXd coords = Eigen::MatrixXd::Zero(n, 3);
    for (std::uint32_t i = 0; i < n; ++i)
        for (std::uint32_t d = 0; d < dim; ++d) coords(i, d) = rng.uniform();

    Triplets edges;
    if (n > 1 && radius_ > 0.0) {
        // Grid of cells at least `radius` wide: the neighbours of a point lie in its own or an adjacent cell.
        const auto cells = static_cast<std::uint64_t>(std::clamp(std::floor(1.0 / radius_), 1.0, 1048576.0));
        const auto cellOf = [&](double x) {
            return std::min<std::uint64_t>(cells - 1, static_cast<std::uint64_t>(x * static_cast<double>(cells)));
        };
        const auto keyOf = [&](const std::array<std::uint64_t, 3>& c) { return (c[0] * cells + c[1]) * cells + c[2]; };

        std::vector<std::array<std::uint64_t, 3>> cell(n);
        std::unordered_map<std::uint64_t, std::vector<std::uint32_t>> buckets;
        buckets.reserve(n);
        for (std::uint32_t i = 0; i < n; ++i) {
            for (std::uint32_t d = 0; d < 3; ++d) cell[i][d] = d < dim ? cellOf(coords(i, d)) : 0;
            buckets[keyOf(cell[i])].push_back(i);
        }

        const double radius2 = radius_ * radius_;
        const int reach_y = dim >= 2 ? 1 : 0, reach_z = dim >= 3 ? 1 : 0;
        for (std::uint32_t i = 0; i < n; ++i) {
            for (int dx = -1; dx <= 1; ++dx) {
                for (int dy = -reach_y; dy <= reach_y; ++dy) {
                    for (int dz = -reach_z; dz <= reach_z; ++dz) {
                        const std::int64_t cx = static_cast<std::int64_t>(cell[i][0]) + dx;
                        const std::int64_t cy = static_cast<std::int64_t>(cell[i][1]) + dy;
                        const std::int64_t cz = static_cast<std::int64_t>(cell[i][2]) + dz;
                        const auto limit = static_cast<std::int64_t>(cells);
                        if (cx < 0 || cy < 0 || cz < 0 || cx >= limit || cy >= limit || cz >= limit) continue;

                        const auto it = buckets.find(keyOf({static_cast<std::uint64_t>(cx),
                                                            static_cast<std::uint64_t>(cy),
                                                            static_cast<std::uint64_t>(cz)}));
                        if (it == buckets.end()) continue;
                        for (std::uint32_t j : it->second) {
                            if (j <= i) continue;
                            if ((coords.row(i) - coords.row(j)).squaredNorm() <= radius2) addEdge(edges, i, j);
                        }
                    }
                }
            }
        }
    }
    return finish(n, std::move(edges), std::move(coords));
}

// ===============================================================================================================
// Automatic layouts of the families without a natural one (what gsp::layout::Auto stands for)
// ===============================================================================================================

namespace {

// A layout of type L with the dimension of `options`, seeded by the seed of `options` or else by the generator's.
template <class L>
std::unique_ptr<gsp::layout::Layout> seededLayout(const gsp::layout::Auto& options, std::uint64_t generator_seed) {
    L layout;
    layout.setDim(options.dim()).setSeed(options.seedOr(generator_seed));
    return std::make_unique<L>(std::move(layout));
}

}  // namespace

// Random graphs without strong structure: Spring.  (The blocks of a stochastic block model come out apart.)
std::unique_ptr<gsp::layout::Layout> ErdosRenyi::autoLayout(const gsp::layout::Auto& options, std::uint32_t num_nodes) const {
    if (num_nodes > gsp::layout::Auto::maxSpringNodes()) return seededLayout<gsp::layout::SparseStress>(options, seed_);
    return seededLayout<gsp::layout::Spring>(options, seed_);
}

std::unique_ptr<gsp::layout::Layout> RandomRegular::autoLayout(const gsp::layout::Auto& options, std::uint32_t num_nodes) const {
    if (num_nodes > gsp::layout::Auto::maxSpringNodes()) return seededLayout<gsp::layout::SparseStress>(options, seed_);
    return seededLayout<gsp::layout::Spring>(options, seed_);
}

std::unique_ptr<gsp::layout::Layout> StochasticBlockModel::autoLayout(const gsp::layout::Auto& options, std::uint32_t num_nodes) const {
    if (num_nodes > gsp::layout::Auto::maxSpringNodes()) return seededLayout<gsp::layout::SparseStress>(options, seed_);
    return seededLayout<gsp::layout::Spring>(options, seed_);
}

// Scale-free graph with hubs: ForceAtlas2.
std::unique_ptr<gsp::layout::Layout> BarabasiAlbert::autoLayout(const gsp::layout::Auto& options, std::uint32_t num_nodes) const {
    if (num_nodes > gsp::layout::Auto::maxForceAtlasNodes()) return seededLayout<gsp::layout::SparseStress>(options, seed_);
    return seededLayout<gsp::layout::ForceAtlas2>(options, seed_);
}

// Tree: rings around the node with the most neighbours.
std::unique_ptr<gsp::layout::Layout> RandomTree::autoLayout(const gsp::layout::Auto& options, std::uint32_t) const {
    gsp::layout::Radial layout;
    layout.setDim(options.dim());
    return std::make_unique<gsp::layout::Radial>(std::move(layout));
}


}  // namespace gsp::graphs
