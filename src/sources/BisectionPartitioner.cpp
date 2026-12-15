#include "libgsp/spectral/detail/BisectionPartitioner.h"

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <utility>

#include "libgsp/utils/Random.h"

namespace gsp::detail {

BisectionPartitioner::Subgraph BisectionPartitioner::wholeGraph(const SpRow& M) {
    const int n = static_cast<int>(M.rows());
    Subgraph g;
    g.ids.resize(static_cast<size_t>(n));
    std::iota(g.ids.begin(), g.ids.end(), 0);
    g.ptr.assign(static_cast<size_t>(n) + 1, 0);
    for (int i = 0; i < n; ++i)
        for (SpRow::InnerIterator it(M, i); it; ++it)
            if (it.col() != i && it.value() != 0.0) ++g.ptr[static_cast<size_t>(i) + 1];
    for (int i = 0; i < n; ++i) g.ptr[static_cast<size_t>(i) + 1] += g.ptr[static_cast<size_t>(i)];
    g.adj.resize(static_cast<size_t>(g.ptr[static_cast<size_t>(n)]));
    g.weight.resize(g.adj.size());
    for (int i = 0; i < n; ++i) {
        int pos = g.ptr[static_cast<size_t>(i)];
        for (SpRow::InnerIterator it(M, i); it; ++it)
            if (it.col() != i && it.value() != 0.0) {
                g.adj[static_cast<size_t>(pos)] = static_cast<int>(it.col());
                g.weight[static_cast<size_t>(pos)] = std::abs(it.value());
                ++pos;
            }
    }
    return g;
}

void BisectionPartitioner::splitGraph(const Subgraph& g, const std::vector<char>& side, Subgraph& g0, Subgraph& g1) {
    const int n = g.size();
    Subgraph* out[2] = {&g0, &g1};
    std::vector<int> local(static_cast<size_t>(n));
    for (int v = 0; v < n; ++v) {
        Subgraph& o = *out[side[static_cast<size_t>(v)]];
        local[static_cast<size_t>(v)] = o.size();
        o.ids.push_back(g.ids[static_cast<size_t>(v)]);
    }
    for (Subgraph* o : out) o->ptr.assign(static_cast<size_t>(o->size()) + 1, 0);
    for (int v = 0; v < n; ++v) {
        const char s = side[static_cast<size_t>(v)];
        int cnt = 0;
        for (int e = g.ptr[static_cast<size_t>(v)]; e < g.ptr[static_cast<size_t>(v) + 1]; ++e)
            if (side[static_cast<size_t>(g.adj[static_cast<size_t>(e)])] == s) ++cnt;
        out[s]->ptr[static_cast<size_t>(local[static_cast<size_t>(v)]) + 1] = cnt;
    }
    for (Subgraph* o : out) {
        for (int i = 0; i < o->size(); ++i) o->ptr[static_cast<size_t>(i) + 1] += o->ptr[static_cast<size_t>(i)];
        o->adj.resize(static_cast<size_t>(o->ptr.back()));
        o->weight.resize(o->adj.size());
    }
    for (int v = 0; v < n; ++v) {
        const char s = side[static_cast<size_t>(v)];
        int pos = out[s]->ptr[static_cast<size_t>(local[static_cast<size_t>(v)])];
        for (int e = g.ptr[static_cast<size_t>(v)]; e < g.ptr[static_cast<size_t>(v) + 1]; ++e) {
            const int u = g.adj[static_cast<size_t>(e)];
            if (side[static_cast<size_t>(u)] != s) continue;
            out[s]->adj[static_cast<size_t>(pos)] = local[static_cast<size_t>(u)];
            out[s]->weight[static_cast<size_t>(pos)] = g.weight[static_cast<size_t>(e)];
            ++pos;
        }
    }
}

std::vector<char> BisectionPartitioner::halves(const std::vector<int>& order) {
    const size_t n = order.size();
    std::vector<char> side(n, 1);
    for (size_t i = 0; i < (n + 1) / 2; ++i) side[static_cast<size_t>(order[i])] = 0;
    return side;
}

double BisectionPartitioner::cutWeight(const Subgraph& g, const std::vector<char>& side) {
    double cut = 0.0;
    for (int v = 0; v < g.size(); ++v)
        for (int e = g.ptr[static_cast<size_t>(v)]; e < g.ptr[static_cast<size_t>(v) + 1]; ++e)
            if (side[static_cast<size_t>(v)] != side[static_cast<size_t>(g.adj[static_cast<size_t>(e)])]) cut += g.weight[static_cast<size_t>(e)];
    return 0.5 * cut;
}

std::vector<int> BisectionPartitioner::levelOrder(const Subgraph& g) {
    const int n = g.size();
    std::vector<int> order;
    order.reserve(static_cast<size_t>(n));
    std::vector<char> seen(static_cast<size_t>(n), 0);
    std::vector<int> stamp(static_cast<size_t>(n), -1);
    std::vector<int> queue;
    int sweep = 0;
    for (int s = 0; s < n; ++s) {
        if (seen[static_cast<size_t>(s)]) continue;
        // first sweep: the far end of this component is a pseudo-peripheral vertex
        queue.assign(1, s);
        stamp[static_cast<size_t>(s)] = sweep;
        for (size_t h = 0; h < queue.size(); ++h) {
            const int v = queue[h];
            for (int e = g.ptr[static_cast<size_t>(v)]; e < g.ptr[static_cast<size_t>(v) + 1]; ++e) {
                const int u = g.adj[static_cast<size_t>(e)];
                if (stamp[static_cast<size_t>(u)] != sweep) {
                    stamp[static_cast<size_t>(u)] = sweep;
                    queue.push_back(u);
                }
            }
        }
        const int far = queue.back();
        ++sweep;
        // second sweep: the order itself
        const size_t first = order.size();
        order.push_back(far);
        seen[static_cast<size_t>(far)] = 1;
        for (size_t h = first; h < order.size(); ++h) {
            const int v = order[h];
            for (int e = g.ptr[static_cast<size_t>(v)]; e < g.ptr[static_cast<size_t>(v) + 1]; ++e) {
                const int u = g.adj[static_cast<size_t>(e)];
                if (!seen[static_cast<size_t>(u)]) {
                    seen[static_cast<size_t>(u)] = 1;
                    order.push_back(u);
                }
            }
        }
    }
    return order;
}

std::vector<int> BisectionPartitioner::spectralOrder(const Subgraph& g, int depth) const {
    const int n = g.size();
    std::vector<int> order(static_cast<size_t>(n));
    std::iota(order.begin(), order.end(), 0);
    std::vector<double> deg(static_cast<size_t>(n), 0.0);
    double maxDeg = 0.0;
    for (int v = 0; v < n; ++v) {
        for (int e = g.ptr[static_cast<size_t>(v)]; e < g.ptr[static_cast<size_t>(v) + 1]; ++e) deg[static_cast<size_t>(v)] += g.weight[static_cast<size_t>(e)];
        maxDeg = std::max(maxDeg, deg[static_cast<size_t>(v)]);
    }
    if (maxDeg <= 0.0) return order;  // no edges: any order is as good as another

    // y = (sigma I - L) x projected onto the vectors of zero mean, so that the constant eigenvector of L is removed and
    // the largest eigenpair is the Fiedler pair
    const double sigma = 2.0 * maxDeg;
    auto apply = [&](const std::vector<double>& x, std::vector<double>& y) {
        double mean = 0.0;
        for (int v = 0; v < n; ++v) {
            double s = (sigma - deg[static_cast<size_t>(v)]) * x[static_cast<size_t>(v)];
            for (int e = g.ptr[static_cast<size_t>(v)]; e < g.ptr[static_cast<size_t>(v) + 1]; ++e)
                s += g.weight[static_cast<size_t>(e)] * x[static_cast<size_t>(g.adj[static_cast<size_t>(e)])];
            y[static_cast<size_t>(v)] = s;
            mean += s;
        }
        mean /= n;
        for (double& t : y) t -= mean;
    };

    const int steps = std::min(n - 1, std::clamp(4 * static_cast<int>(std::ceil(std::sqrt(static_cast<double>(n)))), 20, 200));
    DeterministicRandom rng({seed_, static_cast<std::uint64_t>(depth), static_cast<std::uint64_t>(g.ids[0])});
    std::vector<double> start(static_cast<size_t>(n));
    double mean = 0.0;
    for (double& t : start) {
        t = rng.normal();
        mean += t;
    }
    mean /= n;
    double nrm = 0.0;
    for (double& t : start) {
        t -= mean;
        nrm += t * t;
    }
    nrm = std::sqrt(nrm);
    for (double& t : start) t /= nrm;

    // pass 1: the tridiagonal matrix (three vectors live, no reorthogonalization)
    std::vector<double> q = start, qp(static_cast<size_t>(n), 0.0), v(static_cast<size_t>(n));
    std::vector<double> alpha, beta;
    for (int j = 0; j < steps; ++j) {
        apply(q, v);
        double a = 0.0;
        for (int i = 0; i < n; ++i) a += q[static_cast<size_t>(i)] * v[static_cast<size_t>(i)];
        const double bprev = j > 0 ? beta[static_cast<size_t>(j) - 1] : 0.0;
        double b = 0.0;
        for (int i = 0; i < n; ++i) {
            v[static_cast<size_t>(i)] -= a * q[static_cast<size_t>(i)] + bprev * qp[static_cast<size_t>(i)];
            b += v[static_cast<size_t>(i)] * v[static_cast<size_t>(i)];
        }
        b = std::sqrt(b);
        alpha.push_back(a);
        if (j == steps - 1 || b < 1e-12 * std::max(std::abs(a), 1.0)) break;
        beta.push_back(b);
        qp = q;
        for (int i = 0; i < n; ++i) q[static_cast<size_t>(i)] = v[static_cast<size_t>(i)] / b;
    }
    const int k = static_cast<int>(alpha.size());
    Eigen::VectorXd al = Eigen::Map<const Eigen::VectorXd>(alpha.data(), k);
    Eigen::VectorXd be = Eigen::Map<const Eigen::VectorXd>(beta.data(), k - 1);
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es;
    es.computeFromTridiagonal(al, be);
    const Eigen::VectorXd y = es.eigenvectors().col(k - 1);  // largest eigenvalue of the deflated operator

    // pass 2: replay the recurrence and accumulate the Ritz vector
    std::vector<double> x(static_cast<size_t>(n));
    q = start;
    std::fill(qp.begin(), qp.end(), 0.0);
    for (int i = 0; i < n; ++i) x[static_cast<size_t>(i)] = y[0] * q[static_cast<size_t>(i)];
    for (int j = 0; j + 1 < k; ++j) {
        apply(q, v);
        const double bprev = j > 0 ? beta[static_cast<size_t>(j) - 1] : 0.0;
        for (int i = 0; i < n; ++i) v[static_cast<size_t>(i)] -= alpha[static_cast<size_t>(j)] * q[static_cast<size_t>(i)] + bprev * qp[static_cast<size_t>(i)];
        qp = q;
        for (int i = 0; i < n; ++i) {
            q[static_cast<size_t>(i)] = v[static_cast<size_t>(i)] / beta[static_cast<size_t>(j)];
            x[static_cast<size_t>(i)] += y[j + 1] * q[static_cast<size_t>(i)];
        }
    }
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        const double xa = x[static_cast<size_t>(a)], xb = x[static_cast<size_t>(b)];
        return xa != xb ? xa < xb : a < b;
    });
    return order;
}

void BisectionPartitioner::refine(const Subgraph& g, std::vector<char>& side) {
    const int n = g.size();
    const int tol = std::max(1, n / 20);
    const int minSide = std::max(1, n / 2 - tol);
    const int maxSide = n - minSide;
    std::vector<double> gain(static_cast<size_t>(n));
    std::vector<char> locked(static_cast<size_t>(n));
    std::vector<int> moved;
    using Entry = std::pair<double, int>;
    for (int pass = 0; pass < 6; ++pass) {
        int size0 = 0;
        std::priority_queue<Entry> heap[2];
        for (int v = 0; v < n; ++v) {
            if (side[static_cast<size_t>(v)] == 0) ++size0;
            double ext = 0.0, in = 0.0;
            for (int e = g.ptr[static_cast<size_t>(v)]; e < g.ptr[static_cast<size_t>(v) + 1]; ++e)
                (side[static_cast<size_t>(g.adj[static_cast<size_t>(e)])] == side[static_cast<size_t>(v)] ? in : ext) += g.weight[static_cast<size_t>(e)];
            gain[static_cast<size_t>(v)] = ext - in;
            if (ext > 0.0) heap[static_cast<int>(side[static_cast<size_t>(v)])].push({gain[static_cast<size_t>(v)], v});
        }
        std::fill(locked.begin(), locked.end(), 0);
        moved.clear();
        double cum = 0.0, best = 0.0;
        size_t bestLen = 0;
        int sinceBest = 0;
        while (sinceBest < 50) {
            int pick = -1, from = -1;
            for (int s = 0; s < 2; ++s) {
                auto& h = heap[s];
                while (!h.empty()) {
                    const int u = h.top().second;
                    if (locked[static_cast<size_t>(u)] || h.top().first != gain[static_cast<size_t>(u)] || side[static_cast<size_t>(u)] != s) h.pop();
                    else break;
                }
                if (h.empty()) continue;
                const bool feasible = (s == 0) ? (size0 - 1 >= minSide) : (size0 + 1 <= maxSide);
                if (!feasible) continue;
                if (pick < 0 || h.top().first > gain[static_cast<size_t>(pick)]) {
                    pick = h.top().second;
                    from = s;
                }
            }
            if (pick < 0) break;
            heap[from].pop();
            locked[static_cast<size_t>(pick)] = 1;
            cum += gain[static_cast<size_t>(pick)];
            side[static_cast<size_t>(pick)] = static_cast<char>(1 - from);
            size0 += (from == 0) ? -1 : 1;
            moved.push_back(pick);
            for (int e = g.ptr[static_cast<size_t>(pick)]; e < g.ptr[static_cast<size_t>(pick) + 1]; ++e) {
                const int u = g.adj[static_cast<size_t>(e)];
                if (locked[static_cast<size_t>(u)]) continue;
                const double w = g.weight[static_cast<size_t>(e)];
                gain[static_cast<size_t>(u)] += (side[static_cast<size_t>(u)] == from) ? 2.0 * w : -2.0 * w;
                heap[static_cast<int>(side[static_cast<size_t>(u)])].push({gain[static_cast<size_t>(u)], u});
            }
            if (cum > best + 1e-12) {
                best = cum;
                bestLen = moved.size();
                sinceBest = 0;
            } else {
                ++sinceBest;
            }
        }
        for (size_t i = moved.size(); i > bestLen; --i) side[static_cast<size_t>(moved[i - 1])] ^= 1;  // undo what did not pay
        if (best <= 1e-12) break;
    }
}

std::vector<char> BisectionPartitioner::bisect(const Subgraph& g, int depth) const {
    std::vector<char> best;
    double bestCut = std::numeric_limits<double>::infinity();
    auto consider = [&](const std::vector<int>& order) {
        std::vector<char> side = halves(order);
        refine(g, side);
        const double c = cutWeight(g, side);
        if (c < bestCut) {
            bestCut = c;
            best = std::move(side);
        }
    };
    if (g.size() > 3) consider(spectralOrder(g, depth));
    consider(levelOrder(g));
    return best;
}

void BisectionPartitioner::split(Subgraph g, Index maxSize, int depth, Partition& out) const {
    if (g.size() <= maxSize) {
        for (int id : g.ids) out.label[static_cast<size_t>(id)] = out.parts;
        ++out.parts;
        return;
    }
    const std::vector<char> side = bisect(g, depth);
    Subgraph g0, g1;
    splitGraph(g, side, g0, g1);
    g = Subgraph();  // release the parent before recursing: memory stays O(nnz)
    split(std::move(g0), maxSize, depth + 1, out);
    split(std::move(g1), maxSize, depth + 1, out);
}

GraphPartitioner::Partition BisectionPartitioner::partition(const SpRow& M, Index maxSize) const {
    if (M.rows() != M.cols()) throw std::invalid_argument("BisectionPartitioner: matrix must be square");
    if (maxSize < 1) throw std::invalid_argument("BisectionPartitioner: maxSize must be at least 1");
    Partition p;
    p.label.assign(static_cast<size_t>(M.rows()), -1);
    if (M.rows() == 0) return p;
    split(wholeGraph(M), maxSize, 0, p);
    return p;
}

}  // namespace gsp::detail
