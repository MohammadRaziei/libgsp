#include "libgsp/spectral/detail/TransformBuilder.h"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>

#include "libgsp/spectral/detail/BandEngine.h"
#include "libgsp/spectral/detail/DenseBlock.h"
#include "libgsp/spectral/detail/EngineSelector.h"
#include "libgsp/spectral/detail/PieceSet.h"
#include "libgsp/spectral/detail/SpectrumProbe.h"
#include "libgsp/spectral/detail/TwinReduction.h"
#include "libgsp/utils/Logging.h"

namespace gsp::detail {

TransformBuilder::SpRow TransformBuilder::symmetrized(const SpRow& L) {
    if (L.rows() != L.cols()) throw std::invalid_argument("SparseGraphFourier: matrix must be square");
    if (L.rows() == 0) throw std::invalid_argument("SparseGraphFourier: empty matrix");
    // symmetry check without materializing L^T: compare every entry with its mirror (rows are sorted)
    double mx = 0.0, asym = 0.0;
    for (Eigen::Index k = 0; k < L.outerSize(); ++k)
        for (SpRow::InnerIterator it(L, k); it; ++it) {
            mx = std::max(mx, std::abs(it.value()));
            asym = std::max(asym, std::abs(it.value() - L.coeff(it.col(), it.row())));
        }
    if (asym > 1e-10 * std::max(1.0, mx)) {
        std::ostringstream s;
        s << "SparseGraphFourier: matrix must be symmetric (max |L - L^T| = " << asym << ")";
        throw std::invalid_argument(s.str());
    }
    SpRow M;
    if (asym == 0.0) {
        M = L;  // the common case: exactly symmetric, one copy and nothing else
    } else {
        SpRow Lt = L.transpose();
        M = (L + Lt) * 0.5;
    }
    M.makeCompressed();
    return M;
}

bool TransformBuilder::diagDominantPsd(const SpRow& M) {
    const Index n = M.rows();
    std::vector<double> dd(static_cast<size_t>(n), 0.0), oo(static_cast<size_t>(n), 0.0);
    double dmax = 0.0;
    for (Index i = 0; i < M.outerSize(); ++i)
        for (SpRow::InnerIterator it(M, i); it; ++it) {
            if (it.col() == i) dd[i] += it.value();
            else oo[i] += std::abs(it.value());
        }
    for (Index i = 0; i < n; ++i) dmax = std::max(dmax, std::abs(dd[i]));
    for (Index i = 0; i < n; ++i)
        if (dd[i] < -1e-12 || dd[i] - oo[i] < -1e-9 * std::max(1.0, dmax)) return false;
    return true;
}

std::vector<int> TransformBuilder::components(const SpRow& M, int& count) {
    const Index n = M.rows();
    std::vector<int> label(static_cast<size_t>(n), -1);
    std::vector<int> stack;
    count = 0;
    for (Index s = 0; s < n; ++s) {
        if (label[s] >= 0) continue;
        label[s] = count;
        stack.push_back(static_cast<int>(s));
        while (!stack.empty()) {
            const int u = stack.back();
            stack.pop_back();
            for (SpRow::InnerIterator it(M, u); it; ++it) {
                const Index v = it.col();
                if (v == u || it.value() == 0.0 || label[v] >= 0) continue;
                label[v] = count;
                stack.push_back(static_cast<int>(v));
            }
        }
        ++count;
    }
    return label;
}

TransformBuilder::Result TransformBuilder::build(SpRow M) const {
    using Mat = gsp::densematrix;
    Result result;
    FourierInfoData& inf = result.info;
    const Index n = M.rows();
    inf.n = n;
    inf.method = FourierMethod::Auto;
    const bool psd = config_.psdKnown || diagDominantPsd(M);
    inf.psd = psd;

    // 1. twins
    std::unique_ptr<TwinReduction> twins;
    SpRow reduced;
    const SpRow* Mr = &M;
    if (config_.twins) {
        twins.reset(new TwinReduction(M));
        if (twins->any()) {
            reduced = twins->quotient(M);
            Mr = &reduced;
        } else {
            twins.reset();
        }
    }
    const Index m = Mr->rows();
    const Index twinCount = twins ? twins->vectors() : 0;

    // 2. connected pieces of the quotient: small ones are diagonalized exactly, the rest go to the engine
    int ncomp = 0;
    const std::vector<int> label = components(*Mr, ncomp);
    std::vector<Index> csize(static_cast<size_t>(ncomp), 0);
    for (int l : label) ++csize[l];
    std::vector<int> tinyId(static_cast<size_t>(ncomp), -1);
    std::vector<std::vector<int>> tinyVertices;
    for (int c = 0; c < ncomp; ++c)
        if (config_.tinyBlock > 0 && csize[c] <= config_.tinyBlock) {
            tinyId[c] = static_cast<int>(tinyVertices.size());
            tinyVertices.emplace_back();
        }
    std::vector<int> local(static_cast<size_t>(m), -1);
    std::vector<int> engineVertices;
    for (Index v = 0; v < m; ++v) {
        const int c = label[v];
        if (tinyId[c] >= 0) {
            local[v] = static_cast<int>(tinyVertices[tinyId[c]].size());
            tinyVertices[tinyId[c]].push_back(static_cast<int>(v));
        } else {
            local[v] = static_cast<int>(engineVertices.size());
            engineVertices.push_back(static_cast<int>(v));
        }
    }
    auto pieces = std::make_unique<PieceSet>(m);
    Index tinyCount = 0;
    for (std::vector<int>& idx : tinyVertices) {
        const Index s = static_cast<Index>(idx.size());
        Mat B = Mat::Zero(s, s);
        for (Index i = 0; i < s; ++i)
            for (SpRow::InnerIterator it(*Mr, idx[i]); it; ++it) B(i, local[it.col()]) += it.value();
        tinyCount += s;
        pieces->add(std::move(idx), std::make_unique<DenseBlock>(B));
    }

    // 3. the engine, on the union of the big pieces
    const SpectralEngine* engine = nullptr;
    if (!engineVertices.empty()) {
        const EngineSelector selector(config_, psd);
        std::unique_ptr<SpectralEngine> eng;
        if (!twins && static_cast<Index>(engineVertices.size()) == m) {
            eng = selector.select(std::move(M));  // everything goes to the engine: no extraction, no copy
        } else {
            const Index ne = static_cast<Index>(engineVertices.size());
            std::vector<Eigen::Triplet<double>> t;
            for (Index i = 0; i < ne; ++i)
                for (SpRow::InnerIterator it(*Mr, engineVertices[i]); it; ++it) t.emplace_back(static_cast<int>(i), local[it.col()], it.value());
            SpRow ME(ne, ne);
            ME.setFromTriplets(t.begin(), t.end());
            eng = selector.select(std::move(ME));
        }
        engine = eng.get();
        // the engine's report is read now: its basis fields change when the basis is generated
        const FourierInfoData& e = eng->info();
        inf.method = e.method;
        inf.lo = e.lo;
        inf.hi = e.hi;
        inf.fillPerVertex = e.fillPerVertex;
        inf.fillLimit = e.fillLimit;
        inf.modelHours = e.modelHours;
        inf.windowSize = e.windowSize;
        inf.windows = e.windows;
        inf.bandDegree = e.bandDegree;
        inf.bandDefect = e.bandDefect;
        inf.reason = e.reason;
        pieces->add(std::move(engineVertices), std::move(eng));
    }

    // 4. summary
    inf.reducedSize = m;
    inf.twinClasses = twins ? twins->classes() : 0;
    inf.twinVectors = twinCount;
    inf.tinyBlocks = static_cast<Index>(tinyVertices.size());
    inf.tinyVertices = tinyCount;
    inf.engineSize = engine ? engine->size() : 0;
    std::ostringstream why;
    if (engine) {
        why << inf.reason;
    } else {
        inf.method = FourierMethod::ShiftInvert;
        why << "fully analytic: twins and small pieces cover the whole matrix, no iterative engine needed";
    }
    if (twins || inf.tinyBlocks > 0)
        why << "; reductions: " << twinCount << " twin vectors in " << inf.twinClasses << " classes, " << inf.tinyBlocks << " small pieces ("
            << tinyCount << " vertices) solved exactly, engine on " << inf.engineSize << " of " << n << " vertices";
    inf.reason = why.str();
    try {
        GSP_LOG(gsp::logging::getLogger("SparseGraphFourier"), debug) << inf.reason;
    } catch (...) {
    }

    if (twins) {
        twins->setInner(std::move(pieces));
        result.root = std::move(twins);
    } else {
        result.root = std::move(pieces);
    }
    return result;
}

TransformBuilder::Result TransformBuilder::buildStructured(std::shared_ptr<const StructuredOperator> op) const {
    Result result;
    FourierInfoData& inf = result.info;
    const Eigen::Index n = op->size();
    const bool psd = config_.psdKnown;
    const SpectrumProbe probe([op](const gsp::densevector_t<double>& x, gsp::densevector_t<double>& y) { op->apply(x, y); }, n);
    const SpectrumProbe::Interval spectrum = probe.interval(op->gershgorin(), psd, config_.seed);
    inf.n = n;
    inf.psd = psd;
    inf.lo = spectrum.lo;
    inf.hi = spectrum.hi;
    inf.engineSize = n;
    inf.reducedSize = n;
    inf.reason = "structured operator S + U B U^T (never formed): band engine, mat-vec cost nnz(S) + n";
    auto engine = std::make_unique<BandEngine>(
        n, [op](const gsp::densevector_t<double>& x, gsp::densevector_t<double>& y) { op->apply(x, y); }, spectrum.lo, spectrum.hi, op->matvecCost(),
        config_, inf);
    inf.method = FourierMethod::Band;
    inf.bandDegree = engine->info().bandDegree;
    inf.bandDefect = engine->info().bandDefect;
    result.root = std::move(engine);
    return result;
}

}  // namespace gsp::detail
