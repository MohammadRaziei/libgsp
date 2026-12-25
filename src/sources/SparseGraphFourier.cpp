#include "libgsp/spectral/SparseGraphFourier.h"

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <string>

#include "libgsp/spectral/detail/FourierConfig.h"
#include "libgsp/spectral/detail/SpectralTransform.h"
#include "libgsp/spectral/detail/StructuredOperator.h"
#include "libgsp/spectral/detail/TransformBuilder.h"

namespace gsp {

// The facade only validates, builds the transform on first use (TransformBuilder) and delegates to it; every stage of
// the transform lives in libgsp/spectral/detail/.
struct SparseGraphFourier::Impl {
    using Index = Eigen::Index;
    using SpRow = gsp::sparsematrix;

    detail::FourierConfig config;
    detail::FourierAlgorithmReport report;
    detail::TransformBuilder::Reductions reductions;
    Index n = 0;
    SpRow M;  // the symmetrized matrix, until init() has built the transform from it
    std::shared_ptr<const detail::StructuredOperator> structured;
    std::unique_ptr<detail::SpectralTransform> root;
    bool inited = false;

    explicit Impl(const SpRow& L) : M(detail::TransformBuilder::symmetrized(L)) {
        n = M.rows();
    }

    Impl(const SpRow& S, const std::vector<int>& part, const densematrix& B)
        : structured(std::make_shared<const detail::StructuredOperator>(S, part, B)) {
        n = structured->size();
    }

    // the settings end with init()
    detail::FourierConfig& settings() {
        if (inited) throw std::logic_error("SparseGraphFourier: settings must be changed before init()");
        return config;
    }

    void init() {
        if (inited) return;
        detail::TransformBuilder builder(config);
        detail::TransformBuilder::Result built = structured ? builder.buildStructured(structured) : builder.build(std::move(M));
        root = std::move(built.root);
        report = std::move(built.report);
        reductions = built.reductions;
        M = SpRow();  // not needed any more
        inited = true;
    }

    Index coefficientCount() {
        init();
        return root->coefficientCount();
    }

    // eigenvalues aligned with x_hat; empty when part of x_hat is a band frame (then there are no eigenpairs)
    const densevector& theta() {
        init();
        return root->theta();
    }

    densematrix forwardMat(const densematrix& X) {
        if (X.rows() != n) throw std::invalid_argument("SparseGraphFourier::forward: x must have n = " + std::to_string(n) + " rows");
        init();
        return root->forward(X);
    }

    densematrix backwardMat(const densematrix& Xh) {
        init();
        if (!structured) {
            const Index expect = root->coefficientCount();
            if (Xh.rows() != expect)
                throw std::invalid_argument("SparseGraphFourier::backward: x_hat has " + std::to_string(Xh.rows()) + " rows, expected " + std::to_string(expect));
        }
        return root->backward(Xh);
    }
};

// ============================================================================================================
// public API
// ============================================================================================================
SparseGraphFourier::SparseGraphFourier(const sparsematrix& L) : impl_(new Impl(L)) {}
SparseGraphFourier::SparseGraphFourier(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

SparseGraphFourier SparseGraphFourier::fromStructured(const sparsematrix& S, const std::vector<int>& partOf, const densematrix& B) {
    return SparseGraphFourier(std::unique_ptr<Impl>(new Impl(S, partOf, B)));
}

SparseGraphFourier::~SparseGraphFourier() = default;
SparseGraphFourier::SparseGraphFourier(SparseGraphFourier&&) noexcept = default;
SparseGraphFourier& SparseGraphFourier::operator=(SparseGraphFourier&&) noexcept = default;

// ---- settings -------------------------------------------------------------------------------------------------
SparseGraphFourier& SparseGraphFourier::setMethod(Method method) {
    if (method == Method::ShiftInvert && impl_->structured)
        throw std::invalid_argument("SparseGraphFourier::setMethod: a structured operator supports only the Band algorithm (it has no factorization)");
    impl_->settings().method = method;
    return *this;
}

SparseGraphFourier& SparseGraphFourier::setTolerance(double tolerance) {
    if (!(tolerance > 0.0 && tolerance < 1.0)) throw std::invalid_argument("SparseGraphFourier::setTolerance: the tolerance must be in (0, 1)");
    impl_->settings().tolerance = tolerance;
    return *this;
}

SparseGraphFourier& SparseGraphFourier::setMemoryFactor(double factor) {
    if (!(factor > 0.0)) throw std::invalid_argument("SparseGraphFourier::setMemoryFactor: the factor must be positive");
    impl_->settings().memFactor = factor;
    return *this;
}

SparseGraphFourier& SparseGraphFourier::setTimeBudgetHours(double hours) {
    if (!(hours > 0.0)) throw std::invalid_argument("SparseGraphFourier::setTimeBudgetHours: the budget must be positive");
    impl_->settings().timeBudgetHours = hours;
    return *this;
}

SparseGraphFourier& SparseGraphFourier::setPositiveSemidefinite(bool psd) {
    impl_->settings().psdKnown = psd;
    return *this;
}

SparseGraphFourier& SparseGraphFourier::setTwinReduction(bool enabled) {
    impl_->settings().twins = enabled;
    return *this;
}

SparseGraphFourier& SparseGraphFourier::setExactPieceSize(int vertices) {
    if (vertices < 0) throw std::invalid_argument("SparseGraphFourier::setExactPieceSize: the size cannot be negative");
    impl_->settings().tinyBlock = vertices;
    return *this;
}

SparseGraphFourier& SparseGraphFourier::setBandCount(int bands) {
    if (bands < 2) throw std::invalid_argument("SparseGraphFourier::setBandCount: a band frame needs at least 2 bands");
    impl_->settings().bandCount = bands;
    return *this;
}

SparseGraphFourier& SparseGraphFourier::setBandDegree(int degree) {
    if (degree < 0) throw std::invalid_argument("SparseGraphFourier::setBandDegree: the degree cannot be negative");
    impl_->settings().bandDegree = degree;
    return *this;
}

SparseGraphFourier& SparseGraphFourier::setWindowSize(int eigenvalues) {
    if (eigenvalues < 0) throw std::invalid_argument("SparseGraphFourier::setWindowSize: the size cannot be negative");
    impl_->settings().windowSize = eigenvalues;
    return *this;
}

SparseGraphFourier& SparseGraphFourier::setSeed(std::uint64_t seed) {
    impl_->settings().seed = seed;
    return *this;
}

SparseGraphFourier& SparseGraphFourier::init() {
    impl_->init();
    return *this;
}

Eigen::Index SparseGraphFourier::size() const { return impl_->n; }
SparseGraphFourier::Method SparseGraphFourier::method() const { return impl_->report.method; }
const std::string& SparseGraphFourier::reason() const { return impl_->report.reason; }

bool SparseGraphFourier::isInitialized() const { return impl_->inited; }
bool SparseGraphFourier::psd() const { return impl_->report.spectrum.psd; }
double SparseGraphFourier::lo() const { return impl_->report.spectrum.lo; }
double SparseGraphFourier::hi() const { return impl_->report.spectrum.hi; }
double SparseGraphFourier::fillPerVertex() const { return impl_->report.shiftInvert.fillPerVertex; }
double SparseGraphFourier::fillLimit() const { return impl_->report.shiftInvert.fillLimit; }
double SparseGraphFourier::modelHours() const { return impl_->report.shiftInvert.modelHours; }
int SparseGraphFourier::windowSize() const { return impl_->report.shiftInvert.windowSize; }
Eigen::Index SparseGraphFourier::windows() const { return impl_->report.shiftInvert.windows; }
int SparseGraphFourier::bandDegree() const { return impl_->report.band.degree; }
double SparseGraphFourier::bandDefect() const { return impl_->report.band.defect; }
Eigen::Index SparseGraphFourier::reducedSize() const { return impl_->reductions.reducedSize; }
Eigen::Index SparseGraphFourier::twinClasses() const { return impl_->reductions.twinClasses; }
Eigen::Index SparseGraphFourier::twinVectors() const { return impl_->reductions.twinVectors; }
Eigen::Index SparseGraphFourier::tinyBlocks() const { return impl_->reductions.tinyBlocks; }
Eigen::Index SparseGraphFourier::tinyVertices() const { return impl_->reductions.tinyVertices; }
Eigen::Index SparseGraphFourier::solvedSize() const { return impl_->reductions.solvedSize; }

bool SparseGraphFourier::complete() const {
    const detail::BasisReport r = basis();
    return r.frame || r.kept == impl_->n;  // a frame is complete by construction
}
Eigen::Index SparseGraphFourier::kept() const { return basis().kept; }
Eigen::Index SparseGraphFourier::shortfall() const {
    const detail::BasisReport r = basis();
    return r.frame ? 0 : r.shortfall;
}
Eigen::Index SparseGraphFourier::blockFills() const {
    const detail::BasisReport r = basis();
    return r.frame ? 0 : r.blockFills;
}

detail::BasisReport SparseGraphFourier::basis() const {
    impl_->init();
    impl_->theta();  // generates the basis in the usual case
    detail::BasisReport r = impl_->root->basisReport();
    if (!r.known) {  // some pieces are a band frame, so theta() did not touch the others: one pass over all of them
        impl_->root->forward(densematrix::Zero(impl_->n, 1));
        r = impl_->root->basisReport();
    }
    return r;
}

Eigen::Index SparseGraphFourier::coefficientCount() const { return impl_->coefficientCount(); }

SparseGraphFourier::densematrix SparseGraphFourier::forward(const densematrix& X) { return impl_->forwardMat(X); }

SparseGraphFourier::densevector SparseGraphFourier::forward(const densevector& x) {
    densematrix X = x;
    return impl_->forwardMat(X).col(0);
}

SparseGraphFourier::densematrix SparseGraphFourier::backward(const densematrix& Xhat) { return impl_->backwardMat(Xhat); }

SparseGraphFourier::densevector SparseGraphFourier::backward(const densevector& xhat) {
    densematrix X = xhat;
    return impl_->backwardMat(X).col(0);
}

const SparseGraphFourier::densevector& SparseGraphFourier::theta() const { return impl_->theta(); }

std::vector<Eigen::Index> SparseGraphFourier::spectralOrder() const {
    const densevector& t = impl_->theta();
    std::vector<Eigen::Index> idx(static_cast<size_t>(t.size()));
    std::iota(idx.begin(), idx.end(), Eigen::Index(0));
    std::stable_sort(idx.begin(), idx.end(), [&](Eigen::Index a, Eigen::Index b) { return t[a] < t[b]; });
    return idx;
}

}  // namespace gsp
