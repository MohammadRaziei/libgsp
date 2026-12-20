#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "libgsp/spectral/GraphFourier.h"

// The graph Fourier transforms: DenseGraphFourier (exact; init / forward / backward like SparseGraphFourier) and the interface they share.

namespace {

using gsp::DenseGraphFourier;
using gsp::FourierMethod;
using gsp::GraphFourierTransform;
using gsp::ShiftType;
using gsp::SparseGraphFourier;
using Vec = Eigen::VectorXd;
using Mat = Eigen::MatrixXd;

// a ring of n vertices with a few chords: connected, irregular, symmetric
template <class G>
G makeRing(uint32_t n) {
    G g(n);
    std::vector<gsp::Edge> edges;
    for (uint32_t i = 0; i < n; ++i) edges.emplace_back(i, (i + 1) % n, 1.0 + 0.1 * (i % 3));
    if (n > 6)  // (for n = 6 the chord (0, 5) would be the edge (5, 0) of the ring again, with another weight)
        for (uint32_t i = 0; i + 5 < n; i += 7) edges.emplace_back(i, i + 5, 0.5);
    g.setEdges(edges, false);
    return g;
}

Vec sampleSignal(Eigen::Index n) {
    Vec x(n);
    for (Eigen::Index i = 0; i < n; ++i) x[i] = std::sin(0.7 * double(i)) + 0.01 * double(i * i % 7);
    return x;
}

}  // namespace

TEST(DenseGraphFourier, TheBasisIsOrthonormalAndDiagonalizesTheMatrix) {
    const auto g = makeRing<gsp::DenseGraph>(12);
    DenseGraphFourier f = DenseGraphFourier::fromGraph(g);
    f.init();
    const Mat& U = f.basis();
    const Mat L = g.laplacian();
    EXPECT_LT((U.transpose() * U - Mat::Identity(12, 12)).norm(), 1e-12);
    EXPECT_LT((U * f.theta().asDiagonal() * U.transpose() - L).norm(), 1e-11);
    EXPECT_TRUE(std::is_sorted(f.theta().data(), f.theta().data() + f.theta().size()));
    EXPECT_NEAR(f.theta()[0], 0.0, 1e-12);  // a connected graph's Laplacian: one zero eigenvalue
    const auto order = f.spectralOrder();
    for (Eigen::Index i = 0; i < 12; ++i) EXPECT_EQ(order[static_cast<size_t>(i)], i);
    EXPECT_GE(f.theta()[0], -1e-12);        // a Laplacian is positive semidefinite
}

TEST(DenseGraphFourier, RoundTripParsevalAndFiltering) {
    const auto g = makeRing<gsp::DenseGraph>(15);
    DenseGraphFourier f = DenseGraphFourier::fromGraph(g);
    f.init();
    const Vec x = sampleSignal(15);
    const Vec xh = f.forward(x);
    EXPECT_NEAR(xh.norm(), x.norm(), 1e-12);                        // Parseval
    EXPECT_LT((f.backward(xh) - x).norm(), 1e-12);                  // round trip
    const Vec filtered = f.backward((f.theta().array() * xh.array()).matrix());
    EXPECT_LT((filtered - g.laplacian() * x).norm(), 1e-11);        // backward(theta .* forward(x)) == L x
    Mat X(15, 2);
    X.col(0) = x;
    X.col(1) = 2.0 * x;
    const Mat Xh = f.forward(X);
    EXPECT_LT((Xh.col(0) - xh).norm(), 1e-12);
    EXPECT_LT((f.backward(Xh) - X).norm(), 1e-12);
}

TEST(DenseGraphFourier, InitComputesTheBasisOnceAndForwardCallsItWhenYouDidNot) {
    const auto g = makeRing<gsp::DenseGraph>(9);
    DenseGraphFourier f = DenseGraphFourier::fromGraph(g);
    EXPECT_EQ(f.size(), 9);
    EXPECT_FALSE(f.isInitialized());         // before init(): the size is known, nothing is computed
    DenseGraphFourier& same = f.init();
    EXPECT_EQ(&same, &f);                    // init() returns the transform, so calls chain
    const Mat U = f.basis();
    f.init();                                // idempotent: the same basis
    EXPECT_EQ((f.basis() - U).norm(), 0.0);
    EXPECT_TRUE(f.isInitialized());
    DenseGraphFourier lazy = DenseGraphFourier::fromGraph(g);  // forward() without init(): it runs it
    const Vec x = sampleSignal(9);
    EXPECT_LT((lazy.forward(x) - f.forward(x)).norm(), 1e-12);
    EXPECT_TRUE(lazy.isInitialized());
    GraphFourierTransform& viaInterface = lazy;     // init() is part of what a transform is
    EXPECT_EQ(&viaInterface.init(), &viaInterface);
}

TEST(DenseGraphFourier, WrongMatricesAndSizesAreErrors) {
    EXPECT_THROW(DenseGraphFourier(Mat::Zero(3, 4)), std::invalid_argument);  // checked when it is made, not at init()
    Mat directed = Mat::Zero(3, 3);
    directed(0, 1) = 1.0;  // not symmetric
    EXPECT_THROW(DenseGraphFourier{directed}, std::invalid_argument);
    DenseGraphFourier f(Mat::Identity(3, 3));
    EXPECT_THROW(f.forward(Vec::Ones(4)), std::invalid_argument);
    EXPECT_THROW(f.backward(Vec::Ones(2)), std::invalid_argument);
    EXPECT_THROW(f.forward(Mat::Ones(2, 2)), std::invalid_argument);
    EXPECT_EQ(DenseGraphFourier(Mat(0, 0)).init().size(), 0);  // an empty graph is a graph
}

TEST(DenseGraphFourier, EveryShiftOfEitherKindOfGraphIsTheSameTransform) {
    const auto dense = makeRing<gsp::DenseGraph>(20);
    const auto sparse = makeRing<gsp::SparseGraph>(20);
    for (ShiftType shift : {ShiftType::Weights, ShiftType::Laplacian, ShiftType::NormalizedWeights, ShiftType::NormalizedLaplacian}) {
        const Vec a = DenseGraphFourier::fromGraph(dense, shift).theta();
        const Vec b = DenseGraphFourier::fromGraph(sparse, shift).theta();
        ASSERT_EQ(a.size(), b.size());
        EXPECT_LT((a - b).norm(), 1e-10) << "shift " << static_cast<int>(shift);
    }
}

TEST(GraphFourierTransform, SignalsAndGraphSignalsGoThroughTheVersionsOfTheVectors) {
    const auto g = makeRing<gsp::DenseGraph>(10);
    DenseGraphFourier engine = DenseGraphFourier::fromGraph(g);
    GraphFourierTransform& f = engine;
    gsp::Signal<double> s(sampleSignal(10));
    s.set(3, std::nullopt);  // masked: enters the transform as zero
    Vec x = sampleSignal(10);
    x[3] = 0.0;
    const gsp::Signal<double> spectrum = f.forward(s);
    EXPECT_EQ(spectrum.size(), 10u);
    EXPECT_LT((spectrum.signal() - f.forward(x)).norm(), 1e-12);
    EXPECT_LT((f.backward(spectrum).signal() - x).norm(), 1e-12);
    gsp::GraphSignal<gsp::densematrix_t<double>, double> gs(g, gsp::Signal<double>(sampleSignal(10)));
    EXPECT_LT((f.forward(gs).signal() - f.forward(sampleSignal(10))).norm(), 1e-12);
    EXPECT_THROW(f.forward(gsp::Signal<double>(Vec::Ones(9))), std::invalid_argument);
    EXPECT_THROW(f.backward(gsp::Signal<double>(Vec::Ones(9))), std::invalid_argument);
    const auto small = makeRing<gsp::DenseGraph>(6);
    gsp::GraphSignal<gsp::densematrix_t<double>, double> wrong(small, gsp::Signal<double>(Vec::Ones(6)));
    EXPECT_THROW(f.forward(wrong), std::invalid_argument);
}

TEST(SparseGraphFourier, TheBuilderTunesItAndInitRunsIt) {
    const auto g = makeRing<gsp::SparseGraph>(60);
    SparseGraphFourier f = SparseGraphFourier::fromGraph(g);
    SparseGraphFourier& chained = f.setMethod(FourierMethod::Band).setBandCount(8).setTolerance(1e-2).setSeed(5);
    EXPECT_EQ(&chained, &f);                 // every set...() returns the transform
    EXPECT_EQ(&f.init(), &f);                // and so does init()
    gsp::FourierInfo info;
    f.fillInfo(info);
    EXPECT_EQ(info.method(), FourierMethod::Band);
    EXPECT_THROW(f.setTolerance(1e-3), std::logic_error);  // not after init()
    SparseGraphFourier bad = SparseGraphFourier::fromGraph(g);
    EXPECT_THROW(bad.setTolerance(2.0), std::invalid_argument);
    EXPECT_THROW(bad.setBandCount(1), std::invalid_argument);
    GraphFourierTransform& viaInterface = bad;
    EXPECT_EQ(&viaInterface.init(), &viaInterface);  // init() is part of what a transform is
}

TEST(SparseGraphFourier, AGraphOfEitherKindGoesIn) {
    const auto dense = makeRing<gsp::DenseGraph>(30);
    SparseGraphFourier s = SparseGraphFourier::fromGraph(dense.toSparse());
    EXPECT_EQ(s.init().size(), 30);
    gsp::FourierInfo info;
    s.fillInfo(info);
    EXPECT_FALSE(info.reason().empty());
}

TEST(GraphFourierTransform, TheSparseAndTheDenseEngineAgreeOnASpectralFilter) {
    // f(L) x does not depend on the basis: the same result from two engines that share nothing
    const auto sparse = makeRing<gsp::SparseGraph>(90);
    SparseGraphFourier sp = SparseGraphFourier::fromGraph(sparse);
    sp.setMethod(FourierMethod::ShiftInvert).setTolerance(1e-9).init();
    DenseGraphFourier de = DenseGraphFourier::fromGraph(sparse);
    de.init();
    const Vec x = sampleSignal(90);
    auto heat = [&](GraphFourierTransform& f) {
        const Vec xh = f.forward(x);
        return Vec(f.backward((((-0.5) * f.theta()).array().exp() * xh.array()).matrix()));
    };
    EXPECT_LT((heat(sp) - heat(de)).norm(), 1e-6 * x.norm());
    EXPECT_LT((sp.backward(sp.forward(x)) - x).norm(), 1e-8 * x.norm());
}

TEST(FourierInfo, IsAHandleACopyIsTheSameReport) {
    gsp::FourierInfo a;
    EXPECT_EQ(a.n(), 0);
    EXPECT_FALSE(a.complete());
    gsp::FourierInfo b = a;  // the same report
    gsp::FourierInfoData d;
    d.n = 7;
    d.complete = true;
    a.assign(d);
    EXPECT_EQ(b.n(), 7);     // filled through one handle, read through the other
    EXPECT_TRUE(b.complete());
    gsp::FourierInfo other;  // a new one is a new report
    EXPECT_EQ(other.n(), 0);
}

TEST(GraphFourierTransform, TheCallsTakeAReportAndFillItForEitherEngine) {
    const auto dense = makeRing<gsp::DenseGraph>(40);
    const auto sparse = makeRing<gsp::SparseGraph>(60);
    DenseGraphFourier d = DenseGraphFourier::fromGraph(dense);
    SparseGraphFourier s = SparseGraphFourier::fromGraph(sparse);
    s.setMethod(FourierMethod::Band).setBandCount(8).setTolerance(1e-2);
    for (GraphFourierTransform* f : {static_cast<GraphFourierTransform*>(&d), static_cast<GraphFourierTransform*>(&s)}) {
        gsp::FourierInfo before;
        f->fillInfo(before);                  // nothing is computed before the first call
        EXPECT_FALSE(before.complete());
        gsp::FourierInfo info;                // passed by value: the one we keep is the one that is filled
        const Vec x = sampleSignal(f->size());
        const Vec xh = f->forward(x, info);   // the lazy init() and the first pass happen in the call
        EXPECT_EQ(info.n(), f->size());
        EXPECT_TRUE(info.complete());
        EXPECT_FALSE(info.reason().empty());
        gsp::FourierInfo again;
        const Vec back = f->backward(xh, again);
        EXPECT_TRUE(again.complete());
        EXPECT_LT((back - x).norm(), 1e-1 * x.norm());
        gsp::FourierInfo viaExpression;
        f->forward(2.0 * x, viaExpression);   // an Eigen expression, and a matrix, take a report too
        EXPECT_EQ(viaExpression.n(), f->size());
        Mat X = Mat::Ones(f->size(), 2);
        gsp::FourierInfo viaMatrix;
        EXPECT_EQ(f->forward(X, viaMatrix).cols(), 2);
        EXPECT_EQ(viaMatrix.n(), f->size());
        gsp::Signal<double> sig(x);
        gsp::FourierInfo viaSignal;
        EXPECT_EQ(f->forward(sig, viaSignal).size(), static_cast<size_t>(f->coefficientCount()));
        EXPECT_EQ(viaSignal.n(), f->size());
    }
    EXPECT_EQ(d.isInitialized(), true);
    gsp::FourierInfo initInfo;
    DenseGraphFourier fresh = DenseGraphFourier::fromGraph(dense);
    fresh.init(initInfo);                     // init() takes one too: the decisions, before any forward
    EXPECT_TRUE(initInfo.complete());
    gsp::FourierInfo sparseInit;
    SparseGraphFourier s2 = SparseGraphFourier::fromGraph(sparse);
    s2.init(sparseInit);
    EXPECT_EQ(sparseInit.n(), 60);            // the decisions of init(): the size, and why the engine is what it is
    EXPECT_FALSE(sparseInit.reason().empty());
}
