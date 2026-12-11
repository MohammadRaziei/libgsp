// SparseGraphFourier: every claim is checked against a dense eigendecomposition on graphs small enough for one.
#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <algorithm>
#include <cmath>
#include <random>
#include <set>
#include <utility>
#include <vector>

#include "libgsp/Graph.h"
#include "libgsp/GraphSignal.h"
#include "libgsp/Signal.h"
#include "libgsp/spectral/SparseGraphFourier.h"
#include "libgsp/utils/Threads.h"

namespace {

using Vec = Eigen::VectorXd;
using Mat = Eigen::MatrixXd;
using Sp = gsp::sparsematrix;
using SGF = gsp::SparseGraphFourier;
using Edges = std::vector<std::pair<int, int>>;

Sp laplacianOf(int n, const Edges& E) {
    std::vector<Eigen::Triplet<double>> t;
    std::vector<double> deg(static_cast<size_t>(n), 0.0);
    for (const auto& e : E) {
        t.emplace_back(e.first, e.second, -1.0);
        t.emplace_back(e.second, e.first, -1.0);
        deg[e.first] += 1.0;
        deg[e.second] += 1.0;
    }
    for (int i = 0; i < n; ++i) t.emplace_back(i, i, deg[i]);
    Sp M(n, n);
    M.setFromTriplets(t.begin(), t.end());
    return M;
}

Edges gridEdges(int a, int b) {
    Edges E;
    for (int i = 0; i < a; ++i)
        for (int j = 0; j < b; ++j) {
            if (i + 1 < a) E.emplace_back(i * b + j, (i + 1) * b + j);
            if (j + 1 < b) E.emplace_back(i * b + j, i * b + j + 1);
        }
    return E;
}

Edges randomEdges(int n, int perVertex, unsigned seed) {
    std::mt19937 g(seed);
    std::set<std::pair<int, int>> S;
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < perVertex; ++k) {
            const int j = static_cast<int>(g() % static_cast<unsigned>(n));
            if (j != i) S.insert({std::min(i, j), std::max(i, j)});
        }
    return Edges(S.begin(), S.end());
}

Vec signalOf(int n, unsigned seed) {
    std::mt19937 g(seed);
    std::normal_distribution<double> N(0.0, 1.0);
    Vec x(n);
    for (int i = 0; i < n; ++i) x[i] = N(g);
    return x;
}

// Everything an exact (non-band) transform promises, compared with the dense eigendecomposition of L.
void expectMatchesDense(const Sp& L, SGF& f, double tol = 1e-8) {
    const int n = static_cast<int>(L.rows());
    const Vec x = signalOf(n, 7);
    const Vec xh = f.forward(x);
    ASSERT_EQ(xh.size(), f.coefficientCount());
    ASSERT_EQ(xh.size(), n);
    EXPECT_NEAR(xh.norm(), x.norm(), tol * x.norm());                       // Parseval
    EXPECT_LT((f.backward(xh) - x).norm(), tol * x.norm());                 // round trip
    EXPECT_LT((f.backward() - x).norm(), tol * x.norm());                   // inverse of the last forward()

    Mat D = Mat(L);
    Eigen::SelfAdjointEigenSolver<Mat> es(D);
    const Vec ev = es.eigenvalues();
    const Vec th = f.theta();
    const std::vector<Eigen::Index> order = f.spectralOrder();
    ASSERT_EQ(th.size(), n);
    Vec ths(n), xs(n);
    for (int i = 0; i < n; ++i) {
        ths[i] = th[order[i]];
        xs[i] = xh[order[i]];
    }
    const double scale = std::max(1.0, ev.cwiseAbs().maxCoeff());
    EXPECT_LT((ths - ev).cwiseAbs().maxCoeff(), 1e-8 * scale);
    // the basis inside a repeated eigenspace is arbitrary: compare the energy of every eigenvalue cluster
    const Vec ref = es.eigenvectors().transpose() * x;
    int a = 0;
    while (a < n) {
        int b = a + 1;
        while (b < n && ev[b] - ev[b - 1] < 1e-7 * scale) ++b;
        EXPECT_NEAR(xs.segment(a, b - a).squaredNorm(), ref.segment(a, b - a).squaredNorm(), 1e-8 * x.squaredNorm());
        a = b;
    }
    // spectral filter  f(L) x = backward(f(theta) .* forward(x))
    const Vec g = (xh.array() * (-0.3 * th.array() / scale).exp()).matrix();
    const Vec y1 = f.backward(g);
    const Vec y2 = es.eigenvectors() * (ref.array() * (-0.3 * ev.array() / scale).exp()).matrix();
    EXPECT_LT((y1 - y2).norm(), 1e-8 * y2.norm());
}

}  // namespace

TEST(SparseGraphFourier, GridLaplacianShiftInvert) {
    const Sp L = laplacianOf(30 * 30, gridEdges(30, 30));  // eigenvalues come in repeated pairs
    SGF f(L);
    f.init();
    EXPECT_EQ(f.method(), SGF::Method::ShiftInvert);
    expectMatchesDense(L, f);
    EXPECT_TRUE(f.info().complete);
    EXPECT_EQ(f.info().kept, 900);
}

TEST(SparseGraphFourier, IndefiniteMatrix) {
    Sp A(24 * 24, 24 * 24);
    {
        std::vector<Eigen::Triplet<double>> t;
        for (const auto& e : gridEdges(24, 24)) {
            t.emplace_back(e.first, e.second, 1.0);
            t.emplace_back(e.second, e.first, 1.0);
        }
        A.setFromTriplets(t.begin(), t.end());
    }
    SGF f(A);
    f.init();
    EXPECT_FALSE(f.info().psd);
    expectMatchesDense(A, f);
}

TEST(SparseGraphFourier, TwinReductionHandlesLeavesAndCliques) {
    // a random sparse graph, then 6 leaves on every one of 8 hubs, and a 10-clique attached to vertex 0
    const int base = 120;
    Edges E = randomEdges(base, 3, 11);
    int n = base;
    for (int h = 0; h < 8; ++h)
        for (int k = 0; k < 6; ++k) E.emplace_back(h, n++);
    const int c0 = n;
    for (int i = 0; i < 10; ++i) {
        for (int j = i + 1; j < 10; ++j) E.emplace_back(c0 + i, c0 + j);
        E.emplace_back(c0 + i, 0);  // same outside neighbour: true twins
    }
    n += 10;
    const Sp L = laplacianOf(n, E);
    SGF f(L);
    f.init();
    const SGF::Info info = f.info();
    EXPECT_GE(info.twinClasses, 9);
    EXPECT_GE(info.twinVectors, 8 * 5 + 9);
    EXPECT_LT(info.reducedSize, n);
    expectMatchesDense(L, f);

    SGF::Options off;
    off.twins = false;
    off.tinyBlock = 0;
    SGF g(L, off);
    expectMatchesDense(L, g);  // the same answer without any reduction (block fallback does the multiplicities)
    EXPECT_EQ(g.info().twinVectors, 0);
}

TEST(SparseGraphFourier, StarsAndCompleteGraphsAreFullyAnalytic) {
    {
        Edges E;
        const int n = 500;
        for (int i = 1; i < n; ++i) E.emplace_back(0, i);
        const Sp L = laplacianOf(n, E);
        SGF f(L);
        f.init();
        EXPECT_EQ(f.info().engineSize, 0);
        expectMatchesDense(L, f);
    }
    {
        Edges E;
        const int n = 80;
        for (int i = 0; i < n; ++i)
            for (int j = i + 1; j < n; ++j) E.emplace_back(i, j);
        const Sp L = laplacianOf(n, E);
        SGF f(L);
        f.init();
        EXPECT_EQ(f.info().engineSize, 0);
        expectMatchesDense(L, f);
    }
}

TEST(SparseGraphFourier, DisconnectedPiecesAndIsolatedVertices) {
    Edges E;
    int n = 0;
    for (int c = 0; c < 12; ++c) {  // twelve paths of 30 vertices: eigenvalue 0 with multiplicity 12
        for (int i = 0; i + 1 < 30; ++i) E.emplace_back(n + i, n + i + 1);
        n += 30;
    }
    for (const auto& e : gridEdges(9, 9)) E.emplace_back(n + e.first, n + e.second);
    n += 81;
    n += 7;  // isolated vertices (zero rows)
    const Sp L = laplacianOf(n, E);
    SGF f(L);
    f.init();
    expectMatchesDense(L, f);
}

TEST(SparseGraphFourier, TinyMatricesUseTheExactSmallSolver) {
    const Sp L = laplacianOf(5, {{0, 1}, {1, 2}, {2, 3}, {3, 4}});
    SGF f(L);
    f.init();
    EXPECT_EQ(f.info().engineSize, 0);
    expectMatchesDense(L, f);
    SGF::Options strict;
    strict.tinyBlock = 0;  // no tiny solver: the engine needs kMinSize vertices
    EXPECT_THROW(SGF(L, strict).init(), std::invalid_argument);
}

TEST(SparseGraphFourier, ResultsDoNotDependOnTheNumberOfThreads) {
    const Sp L = laplacianOf(40 * 40, gridEdges(40, 40));
    const Vec x = signalOf(1600, 3);
    Vec one, many;
    {
        gsp::thread_scope scope(1);
        SGF f(L);
        one = f.forward(x);
    }
    {
        gsp::thread_scope scope(4);
        SGF f(L);
        many = f.forward(x);
    }
    ASSERT_EQ(one.size(), many.size());
    EXPECT_EQ((one - many).cwiseAbs().maxCoeff(), 0.0);  // identical, not just close
}

TEST(SparseGraphFourier, SeveralSignalsAtOnceEqualOneAtATime) {
    const Sp L = laplacianOf(25 * 25, gridEdges(25, 25));
    SGF f(L);
    Mat X(625, 3);
    for (int c = 0; c < 3; ++c) X.col(c) = signalOf(625, 20 + c);
    const Mat Xh = f.forward(X);
    ASSERT_EQ(Xh.cols(), 3);
    for (int c = 0; c < 3; ++c) EXPECT_LT((Xh.col(c) - f.forward(Vec(X.col(c)))).norm(), 1e-10);
    EXPECT_LT((f.backward(Xh) - X).norm(), 1e-9 * X.norm());
}

TEST(SparseGraphFourier, BandFrameIsApproximateButInvertible) {
    const Sp L = laplacianOf(30 * 30, gridEdges(30, 30));
    SGF::Options o;
    o.method = SGF::Method::Band;
    SGF f(L, o);
    f.init();
    EXPECT_EQ(f.method(), SGF::Method::Band);
    const Vec x = signalOf(900, 5);
    const Vec xh = f.forward(x);
    EXPECT_EQ(xh.size(), f.coefficientCount());
    EXPECT_EQ(xh.size(), 16 * 900);
    EXPECT_NEAR(xh.norm(), x.norm(), 1e-3 * x.norm());      // tight frame
    EXPECT_LT((f.backward(xh) - x).norm(), 1e-3 * x.norm());
    EXPECT_EQ(f.theta().size(), 0);                          // a frame has no eigenvalues
}

TEST(SparseGraphFourier, AutoPicksBandWhenTheFactorWouldNotFit) {
    const Sp L = laplacianOf(2000, randomEdges(2000, 6, 5));  // expander-like: the LDL^T fill is huge
    SGF f(L);
    f.init();
    EXPECT_EQ(f.method(), SGF::Method::Band);
    EXPECT_GT(f.info().fillPerVertex, f.info().fillLimit);
    EXPECT_FALSE(f.reason().empty());
}

TEST(SparseGraphFourier, SignalAndGraphSignalOverloads) {
    const int a = 12, n = a * a;
    gsp::SparseGraph graph(n);
    std::vector<gsp::Edge> edges;
    for (const auto& e : gridEdges(a, a)) edges.push_back({static_cast<uint32_t>(e.first), static_cast<uint32_t>(e.second), 1.0});
    graph.setEdges(edges, false);  // undirected
    SGF f = SGF::fromGraph(graph);  // combinatorial Laplacian
    const Vec x = signalOf(n, 9);
    const Vec xh = f.forward(x);

    gsp::Signal<double> s(x);
    const gsp::Signal<double> sh = f.forward(s);
    ASSERT_EQ(static_cast<Eigen::Index>(sh.size()), xh.size());
    EXPECT_LT((Vec(sh.signal()) - xh).norm(), 1e-12);
    EXPECT_LT((Vec(f.backward(sh).signal()) - x).norm(), 1e-9 * x.norm());

    gsp::GraphSignal<gsp::sparsematrix, double> gs(graph, s);
    EXPECT_LT((Vec(f.forward(gs).signal()) - xh).norm(), 1e-12);

    gsp::Signal<double> wrong(Vec::Zero(n + 1));
    EXPECT_THROW(f.forward(wrong), std::invalid_argument);
}

TEST(SparseGraphFourier, RejectsBadInput) {
    Sp rect(4, 5);
    EXPECT_THROW(SGF{rect}, std::invalid_argument);
    Sp asym(30, 30);
    asym.insert(0, 1) = 1.0;
    asym.makeCompressed();
    EXPECT_THROW(SGF{asym}, std::invalid_argument);
    const Sp L = laplacianOf(30, gridEdges(5, 6));
    SGF f(L);
    EXPECT_THROW(f.forward(Vec::Zero(29)), std::invalid_argument);
    EXPECT_THROW(f.backward(Vec::Zero(7)), std::invalid_argument);
    SGF g(L);
    EXPECT_THROW(g.backward(), std::logic_error);  // nothing to invert yet
}
