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

// What the engine knows now, as the report the API gives (fillInfo): the tests read it field by field.
static gsp::FourierInfo infoOf(const SGF& f) {
    gsp::FourierInfo info;
    f.fillInfo(info);
    return info;
}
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
// The default tolerance is 1e-3; on these graphs the exact engine is far better (round trip 1e-7 .. 1e-12), so
// the checks use 1e-5: 100 times stricter than the promise, 10+ times looser than what is observed.
void expectMatchesDense(const Sp& L, SGF& f, double tol = 1e-5) {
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
    EXPECT_LT((ths - ev).cwiseAbs().maxCoeff(), 1e-6 * scale);
    // the basis inside a repeated eigenspace is arbitrary: compare the energy of every eigenvalue cluster
    const Vec ref = es.eigenvectors().transpose() * x;
    int a = 0;
    while (a < n) {
        int b = a + 1;
        while (b < n && ev[b] - ev[b - 1] < 1e-7 * scale) ++b;
        EXPECT_NEAR(xs.segment(a, b - a).squaredNorm(), ref.segment(a, b - a).squaredNorm(), 1e-5 * x.squaredNorm());
        a = b;
    }
    // spectral filter  f(L) x = backward(f(theta) .* forward(x))
    const Vec g = (xh.array() * (-0.3 * th.array() / scale).exp()).matrix();
    const Vec y1 = f.backward(g);
    const Vec y2 = es.eigenvectors() * (ref.array() * (-0.3 * ev.array() / scale).exp()).matrix();
    EXPECT_LT((y1 - y2).norm(), 1e-5 * y2.norm());
}

}  // namespace

TEST(SparseGraphFourier, GridLaplacianShiftInvert) {
    const Sp L = laplacianOf(30 * 30, gridEdges(30, 30));  // eigenvalues come in repeated pairs
    SGF f(L);
    f.init();
    EXPECT_EQ(f.method(), SGF::Method::ShiftInvert);
    expectMatchesDense(L, f);
    EXPECT_TRUE(infoOf(f).complete());
    EXPECT_EQ(infoOf(f).kept(), 900);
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
    EXPECT_FALSE(infoOf(f).psd());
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
    const gsp::FourierInfo info = infoOf(f);
    EXPECT_GE(info.twinClasses(), 9);
    EXPECT_GE(info.twinVectors(), 8 * 5 + 9);
    EXPECT_LT(info.reducedSize(), n);
    expectMatchesDense(L, f);

    SGF g(L);
    g.setTwinReduction(false).setExactPieceSize(0);
    expectMatchesDense(L, g);  // the same answer without any reduction (block fallback does the multiplicities)
    EXPECT_EQ(infoOf(g).twinVectors(), 0);
}

TEST(SparseGraphFourier, StarsAndCompleteGraphsAreFullyAnalytic) {
    {
        Edges E;
        const int n = 500;
        for (int i = 1; i < n; ++i) E.emplace_back(0, i);
        const Sp L = laplacianOf(n, E);
        SGF f(L);
        f.init();
        EXPECT_EQ(infoOf(f).engineSize(), 0);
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
        EXPECT_EQ(infoOf(f).engineSize(), 0);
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
    EXPECT_EQ(infoOf(f).engineSize(), 0);
    expectMatchesDense(L, f);
    SGF strict(L);
    strict.setExactPieceSize(0);  // no tiny solver: the engine needs 24 vertices
    EXPECT_THROW(strict.init(), std::invalid_argument);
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
    EXPECT_LT((f.backward(Xh) - X).norm(), 1e-5 * X.norm());
}

TEST(SparseGraphFourier, BandFrameIsApproximateButInvertible) {
    const Sp L = laplacianOf(30 * 30, gridEdges(30, 30));
    SGF f(L);
    f.setMethod(SGF::Method::Band).init();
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
    EXPECT_GT(infoOf(f).fillPerVertex(), infoOf(f).fillLimit());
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
    EXPECT_LT((Vec(f.backward(sh).signal()) - x).norm(), 1e-5 * x.norm());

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

// Found by a sweep over structured graphs (exact and highly repeated eigenvalues): each of these used to lose
// eigenvectors or throw, because a window's shift landed on an eigenvalue or a window had zero width.
TEST(SparseGraphFourier, RegressionStructuredGraphsAreComplete) {
    struct Case {
        const char* name;
        int n;
        Edges E;
    };
    std::vector<Case> cases;
    for (const auto& ab : std::vector<std::pair<int, int>>{{10, 10}, {6, 11}, {7, 8}, {7, 10}, {8, 16}})
        cases.push_back({"grid", ab.first * ab.second, gridEdges(ab.first, ab.second)});
    {  // 12 x 12 torus: eigenvalues repeated many times, some windows of zero width
        const int a = 12;
        Edges E;
        for (int i = 0; i < a; ++i)
            for (int j = 0; j < a; ++j) {
                E.emplace_back(i * a + j, ((i + 1) % a) * a + j);
                E.emplace_back(i * a + j, i * a + (j + 1) % a);
            }
        cases.push_back({"torus", a * a, E});
    }
    {  // 7-dimensional hypercube: eigenvalues 0, 2, ..., 14 with multiplicities up to 35
        const int d = 7, n = 1 << d;
        Edges E;
        for (int i = 0; i < n; ++i)
            for (int b = 0; b < d; ++b)
                if (i < (i ^ (1 << b))) E.emplace_back(i, i ^ (1 << b));
        cases.push_back({"hypercube", n, E});
    }
    for (const Case& c : cases) {
        const Sp L = laplacianOf(c.n, c.E);
        SGF f(L);
        f.init();
        const Vec x = signalOf(c.n, 5);
        const Vec xh = f.forward(x);
        EXPECT_TRUE(infoOf(f).complete()) << c.name << " n=" << c.n << " kept=" << infoOf(f).kept();
        EXPECT_LT((f.backward(xh) - x).norm(), 1e-5 * x.norm()) << c.name << " n=" << c.n;
    }
}

TEST(SparseGraphFourier, HeavilyRepeatedEigenvalueGoesToBandInsteadOfBreakingTheMemoryBudget) {
    // a star has one eigenvalue of multiplicity n-2: without the twin reduction a single window would have to hold n-2
    // vectors of length n (n^2 doubles), although the factor of a star is tiny.  The exact per-window count sees it.
    Edges E;
    const int n = 1000;
    for (int i = 1; i < n; ++i) E.emplace_back(0, i);
    const Sp L = laplacianOf(n, E);
    SGF f(L);
    f.setTwinReduction(false).setExactPieceSize(0).init();
    EXPECT_EQ(f.method(), SGF::Method::Band);
    EXPECT_NE(f.reason().find("repeated eigenvalue"), std::string::npos) << f.reason();
    SGF g(L);  // with the reductions it is solved exactly and needs no engine at all
    g.init();
    EXPECT_EQ(infoOf(g).engineSize(), 0);
}

TEST(SparseGraphFourier, BandDegreeFollowsTheTolerance) {
    const Sp L = laplacianOf(30 * 30, gridEdges(30, 30));
    int lastDegree = 0;
    for (double tol : {1e-1, 1e-2, 1e-3, 1e-4}) {
        SGF f(L);
        f.setMethod(SGF::Method::Band).setTolerance(tol).init();
        const gsp::FourierInfo info = infoOf(f);
        EXPECT_LE(info.bandDefect(), 0.7 * tol) << "tolerance " << tol;  // the guaranteed defect, independent of the graph
        EXPECT_GT(info.bandDegree(), lastDegree);                       // a tighter tolerance costs a higher degree
        lastDegree = info.bandDegree();
        const Vec x = signalOf(900, 2);
        const Vec r = f.backward(f.forward(x));
        EXPECT_LT((r - x).norm(), tol * x.norm()) << "tolerance " << tol;
    }
}

TEST(SparseGraphFourier, StructuredOperatorMatchesTheExplicitMatrix) {
    // complete 3-partite graph (parts 100, 120, 80) with 400 edges removed and 150 edges added inside the parts:
    // L = diag(n - n_p) - U (J - I) U^T + L_added - L_removed, written as S + U B U^T
    const std::vector<int> sizes = {100, 120, 80};
    int n = 0;
    std::vector<int> part;
    for (size_t p = 0; p < sizes.size(); ++p)
        for (int i = 0; i < sizes[p]; ++i) {
            part.push_back(static_cast<int>(p));
            ++n;
        }
    std::mt19937 g(3);
    std::set<std::pair<int, int>> removed, added;
    while (removed.size() < 400) {
        const int a = static_cast<int>(g() % n), b = static_cast<int>(g() % n);
        if (part[a] != part[b]) removed.insert({std::min(a, b), std::max(a, b)});
    }
    while (added.size() < 150) {
        const int a = static_cast<int>(g() % n), b = static_cast<int>(g() % n);
        if (part[a] == part[b] && a != b) added.insert({std::min(a, b), std::max(a, b)});
    }
    std::vector<Eigen::Triplet<double>> t;
    std::vector<double> d(n, 0.0);
    auto addLap = [&](int u, int v, double w) {
        t.emplace_back(u, v, -w);
        t.emplace_back(v, u, -w);
        d[u] += w;
        d[v] += w;
    };
    for (const auto& e : removed) addLap(e.first, e.second, -1.0);
    for (const auto& e : added) addLap(e.first, e.second, 1.0);
    for (int i = 0; i < n; ++i) t.emplace_back(i, i, d[i] + static_cast<double>(n - sizes[part[i]]));
    Sp S(n, n);
    S.setFromTriplets(t.begin(), t.end());
    const Mat B = -(Mat::Ones(3, 3) - Mat::Identity(3, 3));

    SGF fs = SGF::fromStructured(S, part, B);
    fs.setPositiveSemidefinite(true);  // a Laplacian: the explicit matrix is detected as such, so say it here too (same spectrum interval)
    const Vec x = signalOf(n, 8);
    const Vec xh = fs.forward(x);
    EXPECT_EQ(fs.method(), SGF::Method::Band);
    EXPECT_EQ(xh.size(), fs.coefficientCount());
    EXPECT_LT((fs.backward(xh) - x).norm(), 1e-3 * x.norm());  // the default tolerance

    Mat M = Mat(S);  // the same operator written out (only possible because n is tiny)
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) M(i, j) += B(part[i], part[j]);
    const Sp Me = M.sparseView();
    SGF fe(Me);
    fe.setMethod(SGF::Method::Band).setTwinReduction(false).setExactPieceSize(0);  // same layout as the structured transform
    EXPECT_LT((fe.forward(x) - xh).cwiseAbs().maxCoeff(), 1e-9);

    // input checks
    EXPECT_THROW(SGF::fromStructured(S, std::vector<int>(n - 1, 0), B), std::invalid_argument);
    std::vector<int> bad = part;
    bad[0] = 7;
    EXPECT_THROW(SGF::fromStructured(S, bad, B), std::invalid_argument);
    SGF exact = SGF::fromStructured(S, part, B);
    EXPECT_THROW(exact.setMethod(SGF::Method::ShiftInvert), std::invalid_argument);
    EXPECT_NO_THROW(exact.init());
    EXPECT_THROW(exact.setTolerance(1e-2), std::logic_error);  // the settings end with init()
    SGF late(Me);
    EXPECT_THROW(late.setTolerance(0.0), std::invalid_argument);
    EXPECT_THROW(late.setBandCount(1), std::invalid_argument);
}
