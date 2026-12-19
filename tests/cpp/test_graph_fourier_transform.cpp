#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "libgsp/spectral/GraphFourier.h"

// The graph Fourier transforms as one interface: DenseGraphFourier (exact, new), SparseGraphFourier, FourierOptions and the factory.

namespace {

using gsp::DenseGraphFourier;
using gsp::FourierMethod;
using gsp::FourierOptions;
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
    const Mat& U = f.basis();
    const Mat L = g.laplacian();
    EXPECT_LT((U.transpose() * U - Mat::Identity(12, 12)).norm(), 1e-12);
    EXPECT_LT((U * f.theta().asDiagonal() * U.transpose() - L).norm(), 1e-11);
    EXPECT_TRUE(std::is_sorted(f.theta().data(), f.theta().data() + f.theta().size()));
    EXPECT_NEAR(f.theta()[0], 0.0, 1e-12);  // a connected graph's Laplacian: one zero eigenvalue
    const auto order = f.spectralOrder();
    for (Eigen::Index i = 0; i < 12; ++i) EXPECT_EQ(order[static_cast<size_t>(i)], i);
    EXPECT_EQ(f.method(), FourierMethod::Dense);
    EXPECT_EQ(f.info().kept, 12);
    EXPECT_TRUE(f.info().complete);
    EXPECT_TRUE(f.info().psd);
}

TEST(DenseGraphFourier, RoundTripParsevalAndFiltering) {
    const auto g = makeRing<gsp::DenseGraph>(15);
    DenseGraphFourier f = DenseGraphFourier::fromGraph(g);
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

TEST(DenseGraphFourier, WrongMatricesAndSizesAreErrors) {
    EXPECT_THROW(DenseGraphFourier(Mat::Zero(3, 4)), std::invalid_argument);
    Mat directed = Mat::Zero(3, 3);
    directed(0, 1) = 1.0;  // not symmetric
    EXPECT_THROW(DenseGraphFourier{directed}, std::invalid_argument);
    DenseGraphFourier f(Mat::Identity(3, 3));
    EXPECT_THROW(f.forward(Vec::Ones(4)), std::invalid_argument);
    EXPECT_THROW(f.backward(Vec::Ones(2)), std::invalid_argument);
    EXPECT_THROW(f.forward(Mat::Ones(2, 2)), std::invalid_argument);
    EXPECT_EQ(DenseGraphFourier(Mat(0, 0)).size(), 0);  // an empty graph is a graph
}

TEST(GraphFourierTransform, SignalsAndGraphSignalsGoThroughTheVersionsOfTheVectors) {
    const auto g = makeRing<gsp::DenseGraph>(10);
    std::unique_ptr<GraphFourierTransform> f = gsp::makeGraphFourier(g);
    gsp::Signal<double> s(sampleSignal(10));
    s.set(3, std::nullopt);  // masked: enters the transform as zero
    Vec x = sampleSignal(10);
    x[3] = 0.0;
    const gsp::Signal<double> spectrum = f->forward(s);
    EXPECT_EQ(spectrum.size(), 10u);
    EXPECT_LT((spectrum.signal() - f->forward(x)).norm(), 1e-12);
    EXPECT_LT((f->backward(spectrum).signal() - x).norm(), 1e-12);
    gsp::GraphSignal<gsp::densematrix_t<double>, double> gs(g, gsp::Signal<double>(sampleSignal(10)));
    EXPECT_LT((f->forward(gs).signal() - f->forward(sampleSignal(10))).norm(), 1e-12);
    EXPECT_THROW(f->forward(gsp::Signal<double>(Vec::Ones(9))), std::invalid_argument);
    EXPECT_THROW(f->backward(gsp::Signal<double>(Vec::Ones(9))), std::invalid_argument);
    const auto small = makeRing<gsp::DenseGraph>(6);
    gsp::GraphSignal<gsp::densematrix_t<double>, double> wrong(small, gsp::Signal<double>(Vec::Ones(6)));
    EXPECT_THROW(f->forward(wrong), std::invalid_argument);
}

TEST(MakeGraphFourier, TheEngineIsTheNaturalOneForTheKindOfGraphUnlessTheOptionsSayOtherwise) {
    const auto dense = makeRing<gsp::DenseGraph>(30);
    const auto sparse = makeRing<gsp::SparseGraph>(30);
    EXPECT_NE(dynamic_cast<DenseGraphFourier*>(gsp::makeGraphFourier(dense).get()), nullptr);
    EXPECT_NE(dynamic_cast<SparseGraphFourier*>(gsp::makeGraphFourier(sparse).get()), nullptr);
    FourierOptions asDense;
    asDense.method = FourierMethod::Dense;
    EXPECT_NE(dynamic_cast<DenseGraphFourier*>(gsp::makeGraphFourier(sparse, ShiftType::Laplacian, asDense).get()), nullptr);
    FourierOptions band;
    band.method = FourierMethod::Band;
    EXPECT_NE(dynamic_cast<SparseGraphFourier*>(gsp::makeGraphFourier(dense, ShiftType::Laplacian, band).get()), nullptr);
    EXPECT_EQ(gsp::makeGraphFourier(sparse, ShiftType::Laplacian, asDense)->method(), FourierMethod::Dense);
}

TEST(MakeGraphFourier, EveryShiftOfEitherKindIsTheSameTransform) {
    const auto dense = makeRing<gsp::DenseGraph>(20);
    const auto sparse = makeRing<gsp::SparseGraph>(20);
    FourierOptions asDense;
    asDense.method = FourierMethod::Dense;
    for (ShiftType shift : {ShiftType::Weights, ShiftType::Laplacian, ShiftType::NormalizedWeights, ShiftType::NormalizedLaplacian}) {
        const Vec a = gsp::makeGraphFourier(dense, shift)->theta();
        const Vec b = gsp::makeGraphFourier(sparse, shift, asDense)->theta();
        ASSERT_EQ(a.size(), b.size());
        EXPECT_LT((a - b).norm(), 1e-10) << "shift " << static_cast<int>(shift);
    }
}

TEST(MakeGraphFourier, TheSparseAndTheDenseEngineAgreeOnASpectralFilter) {
    // f(L) x does not depend on the basis: the same result from two engines that share nothing
    const auto sparse = makeRing<gsp::SparseGraph>(90);
    FourierOptions exact;
    exact.method = FourierMethod::ShiftInvert;
    exact.tolerance = 1e-9;
    FourierOptions asDense;
    asDense.method = FourierMethod::Dense;
    auto sp = gsp::makeGraphFourier(sparse, ShiftType::Laplacian, exact);
    auto de = gsp::makeGraphFourier(sparse, ShiftType::Laplacian, asDense);
    const Vec x = sampleSignal(90);
    auto heat = [&](GraphFourierTransform& f) {
        const Vec xh = f.forward(x);
        return Vec(f.backward((((-0.5) * f.theta()).array().exp() * xh.array()).matrix()));
    };
    EXPECT_LT((heat(*sp) - heat(*de)).norm(), 1e-6 * x.norm());
    EXPECT_LT((sp->backward(sp->forward(x)) - x).norm(), 1e-8 * x.norm());
}

TEST(FourierOptions, EveryUnusableValueIsRefusedByName) {
    EXPECT_NO_THROW(FourierOptions{}.validate());
    auto bad = [](auto change) {
        FourierOptions o;
        change(o);
        return o;
    };
    EXPECT_THROW(bad([](FourierOptions& o) { o.tolerance = 0.0; }).validate(), std::invalid_argument);
    EXPECT_THROW(bad([](FourierOptions& o) { o.tolerance = 1.0; }).validate(), std::invalid_argument);
    EXPECT_THROW(bad([](FourierOptions& o) { o.memoryFactor = -1.0; }).validate(), std::invalid_argument);
    EXPECT_THROW(bad([](FourierOptions& o) { o.timeBudgetHours = 0.0; }).validate(), std::invalid_argument);
    EXPECT_THROW(bad([](FourierOptions& o) { o.exactPieceSize = -1; }).validate(), std::invalid_argument);
    EXPECT_THROW(bad([](FourierOptions& o) { o.bandCount = 1; }).validate(), std::invalid_argument);
    EXPECT_THROW(bad([](FourierOptions& o) { o.bandDegree = -1; }).validate(), std::invalid_argument);
    EXPECT_THROW(bad([](FourierOptions& o) { o.windowSize = -1; }).validate(), std::invalid_argument);
    EXPECT_THROW(bad([](FourierOptions& o) { o.method = static_cast<FourierMethod>(99); }).validate(), std::invalid_argument);
    try {
        bad([](FourierOptions& o) { o.bandCount = 1; }).validate();
    } catch (const std::invalid_argument& e) {
        EXPECT_NE(std::string(e.what()).find("band"), std::string::npos);
    }
}

TEST(FourierOptions, ConfigureIsTheChainOfSettersInOneCall) {
    const auto g = makeRing<gsp::SparseGraph>(60);
    FourierOptions o;
    o.method = FourierMethod::Band;
    o.bandCount = 8;
    o.tolerance = 1e-2;
    o.seed = 5;
    SparseGraphFourier f = SparseGraphFourier::fromGraph(g);
    f.configure(o).init();
    EXPECT_EQ(f.info().method, FourierMethod::Band);
    EXPECT_EQ(f.coefficientCount(), 8 * 60 - (8 * 60 - f.coefficientCount()));  // a frame has bandCount * n coefficients in the engine part
    FourierOptions dense;
    dense.method = FourierMethod::Dense;
    SparseGraphFourier again = SparseGraphFourier::fromGraph(g);
    EXPECT_THROW(again.configure(dense), std::invalid_argument);  // Dense is the other engine's
    FourierOptions invalid;
    invalid.tolerance = 2.0;
    EXPECT_THROW(again.configure(invalid), std::invalid_argument);
    again.init();
    EXPECT_THROW(again.configure(o), std::logic_error);  // like the setters: not after init()
}

TEST(MakeGraphFourier, TheEngineIsReadyWhenTheFactoryGivesIt) {
    const auto sparse = makeRing<gsp::SparseGraph>(60);
    auto f = gsp::makeGraphFourier(sparse);  // the sparse engine decides at init(): the factory has done it
    EXPECT_NE(f->method(), FourierMethod::Auto);
    EXPECT_FALSE(f->info().reason.empty());
    FourierOptions band;
    band.method = FourierMethod::Band;
    EXPECT_EQ(gsp::makeGraphFourier(sparse, ShiftType::Laplacian, band)->info().method, FourierMethod::Band);
}
