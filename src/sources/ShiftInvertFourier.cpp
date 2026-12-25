#include "libgsp/spectral/detail/ShiftInvertFourier.h"

#include <Spectra/SymEigsShiftSolver.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>

#include "libgsp/spectral/detail/DenseOps.h"
#include "libgsp/utils/Parallel.h"
#include "libgsp/utils/Threads.h"

namespace gsp::detail {

ShiftInvertFourier::Index ShiftInvertFourier::Lanczos::basisSize(Index k, Index n) const {
    return std::min<Index>(n - 1, static_cast<Index>(basisScale * static_cast<double>(k)) + basisExtra);
}

ShiftInvertFourier::ShiftInvertFourier(SpRow M, const FourierConfig& config, bool psd, const Interval& spectrum)
    : config_(config), M_(std::move(M)), spectrum_(spectrum) {
    eigTol_ = std::min(1e-6, std::max(1e-12, config_.tolerance * 1e-3));
    acceptTol_ = std::min(1e-5, std::max(1e-11, config_.tolerance * 1e-2));
    residualTol_ = std::min(1e-4, std::max(1e-10, config_.tolerance * 1e-1));
    n_ = M_.rows();
    specNorm_ = std::max({1.0, std::abs(spectrum_.lo), std::abs(spectrum_.hi)});
    M_.makeCompressed();
    std::vector<Eigen::Triplet<double>> t;
    t.reserve(static_cast<size_t>(M_.nonZeros() + n_));
    for (int k = 0; k < M_.outerSize(); ++k)
        for (SpRow::InnerIterator it(M_, k); it; ++it) t.emplace_back(static_cast<int>(it.row()), static_cast<int>(it.col()), it.value());
    for (Index i = 0; i < n_; ++i) t.emplace_back(static_cast<int>(i), static_cast<int>(i), 0.0);
    Mc_.resize(n_, n_);
    Mc_.setFromTriplets(t.begin(), t.end());
    Mc_.makeCompressed();
    I_.resize(n_, n_);
    I_.setIdentity();
    report_.method = Method::Auto;
    report_.spectrum.psd = psd;
    report_.spectrum.lo = spectrum_.lo;
    report_.spectrum.hi = spectrum_.hi;
}

ShiftFactor& ShiftInvertFourier::factor(size_t k) {
    while (factors_.size() <= k) factors_.emplace_back(new ShiftFactor(Mc_, I_, specNorm_, pivots_));
    return *factors_[k];
}

ShiftInvertFourier::Method ShiftInvertFourier::decide() {
    const Method m = probe();
    report_.method = m;
    return m;
}

void ShiftInvertFourier::ensureWindows() {
    if (windows_) return;
    const SpectrumProbe spectrumProbe(M_);
    windows_.reset(new SpectralWindows(spectrumProbe.equalCountBoundaries(spectrum_.hi, windowSize_, config_.seed), spectrum_.lo, spectrum_.hi, windowPad_));
    report_.shiftInvert.windows = static_cast<Index>(windows_->count());
    expectedCount_.assign(windows_->count(), -1);
    maxExpected_ = 0;
    DeterministicRandom rng({12345});
    signRef_ = randomNormal(n_, rng);
}

// eigenvalues of window i (exact, by inertia), counted on first use and then cached (-1 = not counted yet).  Each
// window writes only its own slot, so windows can be counted from several threads.
ShiftInvertFourier::Index ShiftInvertFourier::windowCount(ShiftFactor& f, size_t i) {
    if (expectedCount_[i] < 0) {
        const SpectralWindows::Range range = windows_->padded(i);
        const Index cHi = f.countBelow(range.hi), cLo = f.countBelow(range.lo);
        expectedCount_[i] = cHi - cLo;
    }
    return expectedCount_[i];
}

// count every window; stops at the first one with more than stopAbove eigenvalues (returns false then)
bool ShiftInvertFourier::countAllWindows(ShiftFactor& f, double stopAbove) {
    const size_t W = windows_->count();
    for (size_t i = 0; i < W; ++i) {
        maxExpected_ = std::max(maxExpected_, windowCount(f, i));
        if (static_cast<double>(maxExpected_) > stopAbove) return false;
    }
    return true;
}

// A scattered sample of windows (low-discrepancy), at least 5 and 5% of them, at most 40.  The cost of a window is very
// uneven (a heavily repeated eigenvalue costs far more than its neighbours), hence a spread-out sample.
std::vector<size_t> ShiftInvertFourier::pilotPicks() const {
    const size_t W = windows_->count();
    const size_t want = std::min<size_t>(W, std::min<size_t>(40, std::max<size_t>(5, static_cast<size_t>(std::ceil(0.05 * static_cast<double>(W))))));
    std::vector<size_t> pick;
    std::vector<char> used(W, 0);
    double frac = 0.5;
    for (size_t guard = 0; pick.size() < want && guard < 20 * W; ++guard) {
        frac += 0.6180339887498949;
        frac -= std::floor(frac);
        const size_t i = std::min(W - 1, static_cast<size_t>(frac * static_cast<double>(W)));
        if (!used[i]) {
            used[i] = 1;
            pick.push_back(i);
        }
    }
    return pick;
}

// Strictly-lower nonzeros of the LDL^T factor under the AMD ordering, counted with an EARLY EXIT: false as soon as the
// count passes `cap`.  This is Davis' column-count walk over the elimination tree, whose work is the number of factor
// entries it visits, so a hopeless matrix (an expander: nnz(L) in the billions, past the 32-bit indices of the
// factorization) costs about `cap` steps instead of the full symbolic analysis and its allocations.
bool ShiftInvertFourier::fillWithinCap(double cap) const {
    Eigen::AMDOrdering<int> amd;
    Eigen::PermutationMatrix<Eigen::Dynamic, Eigen::Dynamic, int> Pinv;
    amd(Mc_, Pinv);
    const Eigen::PermutationMatrix<Eigen::Dynamic, Eigen::Dynamic, int> P = Pinv.inverse();
    SpCol U;
    U.template selfadjointView<Eigen::Upper>() = Mc_.template selfadjointView<Eigen::Lower>().twistedBy(P);
    const Index nn = U.cols();
    std::vector<int> parent(static_cast<size_t>(nn), -1), flag(static_cast<size_t>(nn), -1);
    double total = 0.0;
    for (Index k = 0; k < nn; ++k) {
        flag[k] = static_cast<int>(k);
        for (SpCol::InnerIterator it(U, k); it; ++it) {
            int i = static_cast<int>(it.row());
            if (i >= k) continue;
            for (; flag[i] != k; i = parent[i]) {
                if (parent[i] == -1) parent[i] = static_cast<int>(k);
                total += 1.0;
                flag[i] = static_cast<int>(k);
            }
            if (total > cap) return false;
        }
    }
    return true;
}

ShiftInvertFourier::Method ShiftInvertFourier::probe() {
    // symbolic analysis only: the exact fill is known before a single factor entry is computed
    ShiftFactor& w0 = factor(0);
    const double limit = config_.memFactor * std::log2(static_cast<double>(n_));
    if (config_.method != Method::ShiftInvert) {
        // the fill rule below says: (nnz(L)+nnz(U))/n = (2 strict + 2 n)/n <= limit.  Check it with an early exit first.
        const double cap = std::min(2.0e9, static_cast<double>(n_) * std::max(0.0, 0.5 * limit - 1.0));
        if (!fillWithinCap(cap)) {
            report_.shiftInvert.fillPerVertex = std::nextafter(limit, std::numeric_limits<double>::infinity());  // only known to exceed the limit: counting stopped there
            report_.shiftInvert.fillLimit = limit;
            std::ostringstream r;
            r << "factor fill > " << limit << "/vertex = memFactor*log2(n) (counting stopped at the limit): memory would not stay O(n log n)";
            report_.reason = r.str();
            return Method::Band;
        }
    }
    const double strict = w0.symbolicStrictNnz();
    const double fill = (2.0 * strict + 2.0 * n_) / static_cast<double>(n_);  // nnz(L)+nnz(U) per vertex of an LU
    report_.shiftInvert.fillPerVertex = fill;
    report_.shiftInvert.fillLimit = limit;
    windowSize_ = config_.windowSize > 0 ? config_.windowSize : (fill >= 100.0 ? 32 : 16);
    report_.shiftInvert.windowSize = windowSize_;
    std::ostringstream s;
    if (config_.method != Method::ShiftInvert && fill > limit) {
        s << "factor fill " << fill << "/vertex > " << limit << " = memFactor*log2(n): memory would not stay O(n log n)";
        report_.reason = s.str();
        return Method::Band;
    }
    // Order matters: the exact per-window count is cheap for a handful of windows and costs two factorizations per window
    // for all of them, so (1) count and check the sampled windows, (2) time the sample, and only (3) if the exact algorithm
    // is still plausible, count everything.  A window is materialized (n x count doubles), so a heavily repeated
    // eigenvalue breaks the memory budget no matter how small the factor is (a star: fill ~2/vertex, one eigenvalue of
    // multiplicity n-2).
    ensureWindows();
    report_.shiftInvert.windows = static_cast<Index>(windows_->count());
    const double windowLimit = config_.memFactor * std::log2(static_cast<double>(n_));
    const bool forced = (config_.method == Method::ShiftInvert);
    auto heavy = [&](Index c) {
        s << "a window holds " << c << " eigenvectors > " << windowLimit << " = memFactor*log2(n): a heavily repeated eigenvalue would need n x " << c
          << " doubles (twin vertices and small pieces were already removed)";
        report_.reason = s.str();
    };
    // one window at a time: count it, check the memory rule on it, time it, and stop as soon as the answer is clear
    // (counting all the sampled windows first would cost two factorizations each before the first timing)
    const std::vector<size_t> pick = pilotPicks();
    double perWindow = 0.0;
    {
        double total = 0.0;
        size_t done = 0;
        const size_t W = windows_->count();
        const auto start = std::chrono::steady_clock::now();
        try {
            for (size_t i : pick) {
                const Index c = windowCount(w0, i);
                maxExpected_ = std::max(maxExpected_, c);
                if (!forced && static_cast<double>(c) > windowLimit) {
                    heavy(c);
                    return Method::Band;
                }
                const auto t0 = std::chrono::steady_clock::now();
                (void)rawWindow(i, w0);
                total += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                ++done;
                const double est = total / static_cast<double>(done) * static_cast<double>(W) / 3600.0;  // hours of one pass
                if (est > 20.0 * config_.timeBudgetHours) break;                       // hopeless: one window is enough to see it
                if (done >= 3 && est > 2.0 * config_.timeBudgetHours) break;           // clearly over the budget
                if (std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() > std::max(5.0, 0.01 * 3600.0 * config_.timeBudgetHours)) break;  // at most 1% of the budget
            }
        } catch (const std::exception& e) {
            if (forced) throw;
            s << "shift-invert failed on a pilot window (" << e.what() << ")";
            report_.reason = s.str();
            return Method::Band;
        }
        perWindow = done ? total / static_cast<double>(done) : 0.0;
    }
    report_.shiftInvert.modelHours = perWindow * static_cast<double>(report_.shiftInvert.windows) / 3600.0;
    if (config_.method == Method::ShiftInvert) {
        s << "method forced to ShiftInvert (factor fill " << fill << "/vertex, rule limit " << limit << ")";
        report_.reason = s.str();
        return Method::ShiftInvert;
    }
    if (report_.shiftInvert.modelHours > config_.timeBudgetHours) {
        s << "memory OK (fill " << fill << "/vertex) but one pass is estimated at " << report_.shiftInvert.modelHours << " h on 1 core (" << perWindow << " s x "
          << report_.shiftInvert.windows << " windows, measured) > budget " << config_.timeBudgetHours << " h";
        report_.reason = s.str();
        return Method::Band;
    }
    if (!forced && !countAllWindows(w0, windowLimit)) {  // the exact algorithm is plausible: look at every window before committing
        heavy(maxExpected_);
        return Method::Band;
    }
    s << "factor fill " << fill << "/vertex <= " << limit << "; one pass estimated at " << report_.shiftInvert.modelHours * 60.0 << " min on 1 core (" << perWindow
      << " s x " << report_.shiftInvert.windows << " windows, measured)";
    report_.reason = s.str();
    return Method::ShiftInvert;
}

// block subspace iteration on the same factor, for eigenvalues of large multiplicity
void ShiftInvertFourier::blockFill(ShiftFactor& w_, const Mat& Y, double wlo, double whi, Index need, DeterministicRandom& rng, Mat& Yb, Vec& tb) {
    const Index k = std::min<Index>(need + 8, n_ - Y.cols());
    Yb = Mat(n_, 0);
    tb = Vec(0);
    if (k <= 0) return;
    Mat G(n_, k);
    for (Index j = 0; j < k; ++j) G.col(j) = randomNormal(n_, rng);
    Mat Z = thinQ(project(Y, G));
    Mat Zr;
    Vec w, res;
    std::vector<char> inw;
    const int iters = 200;
    const double tol = 0.01 * acceptTol_ * specNorm_;
    for (int it = 0; it < iters; ++it) {
        Mat R = project(Y, Z);
        Mat S(n_, k);
        for (Index j = 0; j < k; ++j) S.col(j) = w_.factor().solve(R.col(j));
        Z = thinQ(project(Y, S));
        if (it % 4 == 3 || it == iters - 1) {
            Mat H = Z.transpose() * (M_ * Z);
            Eigen::SelfAdjointEigenSolver<Mat> es((H + H.transpose()) * 0.5);
            w = es.eigenvalues();
            Zr = Z * es.eigenvectors();
            res = (M_ * Zr - Zr * w.asDiagonal()).colwise().norm();
            inw.assign(static_cast<size_t>(k), 0);
            Index cnt = 0;
            bool allOk = true;
            for (Index j = 0; j < k; ++j)
                if (w[j] >= wlo && w[j] < whi) {
                    inw[j] = 1;
                    ++cnt;
                    if (!(res[j] < tol)) allOk = false;
                }
            if (cnt >= need && allOk) break;
        }
    }
    Zr = project(Y, Zr);
    std::vector<Index> ok;
    for (Index j = 0; j < k; ++j)
        if (inw[j] && res[j] < acceptTol_ * specNorm_) ok.push_back(j);
    Yb.resize(n_, static_cast<Index>(ok.size()));
    tb.resize(static_cast<Index>(ok.size()));
    for (size_t j = 0; j < ok.size(); ++j) {
        Yb.col(j) = Zr.col(ok[j]);
        tb[j] = w[ok[j]];
    }
}

// all eigenpairs with theta in [a - pad*w, b + pad*w) of window i; their number is known exactly (inertia)
ShiftInvertFourier::RawWindow ShiftInvertFourier::rawWindow(size_t i, ShiftFactor& wk) {
    const SpectralWindows::Range range = windows_->padded(i);
    const double wlo = range.lo, whi = range.hi;
    double sg = 0.5 * (wlo + whi);
    RawWindow R;
    R.Y = Mat(n_, 0);
    R.expected = windowCount(wk, i);
    if (R.expected <= 0) return R;
    // The shift: any point of the window works, but it must stay clear of the eigenvalues (the operator has a
    // pole at each of them).  Try the middle first, then points at irrational fractions of the window, and keep the
    // one whose smallest pivot is largest; the first one that is comfortably clear ends the search.
    {
        static const double offs[] = {0.0, 0.1309, -0.1309, 0.2718, -0.2718, 0.3819, -0.3819, 0.0521, -0.0521};
        const double mid = 0.5 * (wlo + whi), width = whi - wlo;
        double bestS = mid, bestPiv = -1.0, lastS = mid;
        bool any = false;
        for (double off : offs) {
            const double cand = mid + off * width;
            double piv = 0.0;
            const bool good = wk.factorAt(cand, &piv);
            lastS = cand;
            if (good && piv > bestPiv) {
                bestPiv = piv;
                bestS = cand;
                any = true;
            }
            if (good && wk.isClear(piv)) break;
        }
        if (!any) throw std::runtime_error("SparseGraphFourier: could not factorize any shift inside a window");
        sg = bestS;
        if (lastS != bestS) (void)wk.factorAt(sg);  // the factor in wk must belong to the chosen shift
    }

    const Index cap = R.expected + 16;
    Mat Y(n_, cap);
    Vec th(cap);
    Index yc = 0;
    const int maxpass = 5, extra = 6;
    for (int ps = 0; ps < maxpass; ++ps) {
        Mat Yk = Y.leftCols(yc);
        Index k = std::min<Index>(R.expected - yc + extra, n_ - yc - 2);
        if (k < 1) break;
        const Index ncv = lanczos_.basisSize(k, n_);
        if (ncv <= k) break;
        DeterministicRandom rng({config_.seed + 1, static_cast<std::uint64_t>(i), static_cast<std::uint64_t>(ps)});
        Vec v0 = project(Yk, randomNormal(n_, rng));
        Vec ev;
        Mat Z;
        try {
            ShiftInvertOp op(wk.factor(), Yk);
            Spectra::SymEigsShiftSolver<ShiftInvertOp> eigs(op, k, ncv, sg);
            eigs.init(v0.data());
            eigs.compute(Spectra::SortRule::LargestMagn, lanczos_.maxRestarts, eigTol_, Spectra::SortRule::LargestAlge);
            ev = eigs.eigenvalues();  // converged ones only
            if (ev.size() > 0) Z = eigs.eigenvectors();
        } catch (const std::exception&) {
            ev = Vec(0);
        }
        Index added = 0;
        for (Index j = 0; j < ev.size(); ++j) {
            if (!(ev[j] >= wlo && ev[j] < whi)) continue;
            Vec z = Z.col(j);
            if (yc > 0) {
                z -= Y.leftCols(yc) * (Y.leftCols(yc).transpose() * z);
                z -= Y.leftCols(yc) * (Y.leftCols(yc).transpose() * z);
            }
            const double nz = z.norm();
            // Lanczos copies of a repeated eigenvalue can be reported "converged" with a poor residual:
            // reject them here, the block fallback below recovers the missing directions properly
            if (nz > 0.5 && yc < cap && (M_ * (z / nz) - ev[j] * (z / nz)).norm() <= acceptTol_ * specNorm_) {
                Y.col(yc) = z / nz;
                th[yc] = ev[j];
                ++yc;
                ++added;
            }
        }
        if (yc >= R.expected || added == 0) break;
    }
    Mat Yf = Y.leftCols(yc);
    Vec tf = th.head(yc);
    if (yc < R.expected) {  // large multiplicities (components, pendant vertices, bipartite zero modes, ...)
        DeterministicRandom rng({config_.seed + 7, static_cast<std::uint64_t>(i)});
        Mat Yb;
        Vec tb;
        blockFill(wk, Yf, wlo, whi, R.expected - yc, rng, Yb, tb);
        R.block = true;
        if (Yb.cols() > 0) {
            Mat Y2(n_, yc + Yb.cols());
            Y2 << Yf, Yb;
            Vec t2(yc + Yb.cols());
            t2 << tf, tb;
            Yf = std::move(Y2);
            tf = std::move(t2);
        }
    }
    R.Y = std::move(Yf);
    R.th = std::move(tf);
    R.res = R.Y.cols() ? Vec((M_ * R.Y - R.Y * R.th.asDiagonal()).colwise().norm()) : Vec(0);
    return R;
}

// make the basis of every (near-)degenerate eigenspace a function of the SUBSPACE only, so that two passes
// (and two processes) regenerate bit-identical bases even though Lanczos vectors inside an eigenspace are arbitrary
void ShiftInvertFourier::canonicalClusters(Mat& Y, Vec& th, double delta) {
    const Index k = Y.cols();
    if (k < 2) return;
    std::vector<Index> o_(static_cast<size_t>(k));
    std::iota(o_.begin(), o_.end(), 0);
    std::stable_sort(o_.begin(), o_.end(), [&](Index a, Index b) { return th[a] < th[b]; });
    Mat Y2(n_, k);
    Vec t2(k);
    for (Index j = 0; j < k; ++j) {
        Y2.col(j) = Y.col(o_[j]);
        t2[j] = th[o_[j]];
    }
    Index a = 0;
    while (a < k) {
        Index b = a + 1;
        while (b < k && t2[b] - t2[b - 1] <= delta) ++b;
        const Index c = b - a;
        if (c >= 2) {
            Mat W(n_, c);
            for (Index j = 0; j < c; ++j) {
                DeterministicRandom rng({777, static_cast<std::uint64_t>(j)});
                W.col(j) = randomNormal(n_, rng);
            }
            Mat B = Y2.middleCols(a, c);
            Mat PW = B * (B.transpose() * W);
            Eigen::HouseholderQR<Mat> qr(PW);
            Mat Q = qr.householderQ() * Mat::Identity(n_, c);
            Mat R = qr.matrixQR().topRows(c).template triangularView<Eigen::Upper>();
            for (Index j = 0; j < c; ++j)
                if (R(j, j) < 0) Q.col(j) *= -1.0;
            Y2.middleCols(a, c) = Q;
            const double mean = t2.segment(a, c).mean();
            t2.segment(a, c).setConstant(mean);
        }
        a = b;
    }
    Y = std::move(Y2);
    th = std::move(t2);
}

// one full pass over the orthonormal eigenbasis, window by window, always in the same order.  The expensive part
// of a window (inertia counts, factorization, Lanczos) depends on nothing but the window, so up to
// thread_count() windows are computed at the same time; the cheap cleanup chain (which orthogonalizes against the
// windows before it) runs in order afterwards.  The result does not depend on the number of threads.
template <class F>
void ShiftInvertFourier::pass(F&& f) {
    ensureWindows();
    const size_t W = windows_->count();
    std::vector<Mat> keptY;
    std::vector<Vec> keptT;
    std::vector<Vec> thetas;
    Index kept = 0, shortfall = 0, blockFills = 0;
    const double delta = 1e-7 * std::max(spectrum_.hi - spectrum_.lo, 1e-12);
    const double rtol = residualTol_ * specNorm_;

    // how many windows at once: as many as the work can feed (one factorization each)
    const size_t T = std::max<size_t>(1, std::min<size_t>(W, utils::threads_for(report_.shiftInvert.modelHours * 3600.0 * 1e9)));
    factor(T - 1);
    for (size_t s = 0; s < W; s += T) {
        const size_t cnt = std::min(T, W - s);
        std::vector<RawWindow> raws(cnt);
        if (cnt == 1) raws[0] = rawWindow(s, factor(0));
        else utils::run_parallel(cnt, [&](size_t k) { raws[k] = rawWindow(s + k, *factors_[k]); });

        for (size_t k = 0; k < cnt; ++k) {
            const size_t i = s + k;
            RawWindow R = std::move(raws[k]);
            shortfall += std::max<Index>(0, R.expected - R.Y.cols());
            blockFills += R.block ? 1 : 0;
            Mat Y;
            Vec th;
            {  // ---- cleanup chain: drop unconverged, orthogonalize against ALL kept vectors that can overlap, fix signs
                std::vector<Index> ok;
                for (Index j = 0; j < R.Y.cols(); ++j)
                    if (R.res[j] < rtol) ok.push_back(j);
                Y.resize(n_, static_cast<Index>(ok.size()));
                th.resize(static_cast<Index>(ok.size()));
                for (size_t j = 0; j < ok.size(); ++j) {
                    Y.col(j) = R.Y.col(ok[j]);
                    th[j] = R.th[ok[j]];
                }
                R = RawWindow();
                // prune with the minimum of ALL future lo (lo itself is not monotone): exact, O(window) memory
                std::vector<Mat> kY;
                std::vector<Vec> kT;
                for (size_t q = 0; q < keptY.size(); ++q)
                    if (keptY[q].cols() && keptT[q].maxCoeff() >= windows_->minPaddedLowFrom(i) - 1e-7) {
                        kY.push_back(std::move(keptY[q]));
                        kT.push_back(std::move(keptT[q]));
                    }
                keptY = std::move(kY);
                keptT = std::move(kT);
                if (Y.cols() > 0) {
                    for (int rep = 0; rep < 2; ++rep)
                        for (size_t q = 0; q < keptY.size(); ++q) {
                            std::vector<Index> near;
                            for (Index j = 0; j < keptT[q].size(); ++j)
                                if (keptT[q][j] >= windows_->paddedLow(i) - 1e-7) near.push_back(j);
                            if (near.empty()) continue;
                            Mat B(n_, static_cast<Index>(near.size()));
                            for (size_t j = 0; j < near.size(); ++j) B.col(j) = keptY[q].col(near[j]);
                            Y -= B * (B.transpose() * Y);
                        }
                    std::vector<Index> good;
                    Vec nrm = Y.colwise().norm();
                    for (Index j = 0; j < Y.cols(); ++j)
                        if (nrm[j] > 0.5) good.push_back(j);
                    Mat Y2(n_, static_cast<Index>(good.size()));
                    Vec t2(static_cast<Index>(good.size()));
                    for (size_t j = 0; j < good.size(); ++j) {
                        Y2.col(j) = Y.col(good[j]) / nrm[good[j]];
                        t2[j] = th[good[j]];
                    }
                    Y = std::move(Y2);
                    th = std::move(t2);
                    if (Y.cols() > 1) Y = thinQ(Y);
                    if (Y.cols() > 0) {
                        Vec sg = Y.transpose() * signRef_;
                        for (Index j = 0; j < Y.cols(); ++j)
                            if (sg[j] < 0) Y.col(j) *= -1.0;
                    }
                }
                keptY.push_back(Y);
                keptT.push_back(th);
            }
            if (Y.cols() == 0) continue;
            canonicalClusters(Y, th, delta);
            kept += Y.cols();
            if (!basisDone_) thetas.push_back(th);
            f(Y, th);
        }
    }
    if (!basisDone_) {
        theta_.resize(kept);
        Index off = 0;
        for (const Vec& t : thetas) {
            theta_.segment(off, t.size()) = t;
            off += t.size();
        }
        basisDone_ = true;
        kept_ = kept;
        shortfall_ = shortfall;
        blockFills_ = blockFills;
    }
}

ShiftInvertFourier::Mat ShiftInvertFourier::forward(const Mat& X) {
    std::vector<Mat> parts;
    Index total = 0;
    pass([&](const Mat& Y, const Vec&) {
        parts.push_back(Y.transpose() * X);
        total += Y.cols();
    });
    Mat out(total, X.cols());
    Index off = 0;
    for (const Mat& P : parts) {
        out.middleRows(off, P.rows()) = P;
        off += P.rows();
    }
    return out;
}

ShiftInvertFourier::Mat ShiftInvertFourier::backward(const Mat& Xh) {
    Mat y = Mat::Zero(n_, Xh.cols());
    Index off = 0;
    pass([&](const Mat& Y, const Vec&) {
        if (off + Y.cols() > Xh.rows())
            throw std::invalid_argument("SparseGraphFourier::backward: x_hat has " + std::to_string(Xh.rows()) + " rows, the basis has more");
        y += Y * Xh.middleRows(off, Y.cols());
        off += Y.cols();
    });
    if (off != Xh.rows())
        throw std::invalid_argument("SparseGraphFourier::backward: x_hat has " + std::to_string(Xh.rows()) + " rows, the basis has " + std::to_string(off));
    return y;
}

// the eigenvalues are known after one pass with nothing to do per window
const ShiftInvertFourier::Vec& ShiftInvertFourier::theta() {
    if (!basisDone_) pass([](const Mat&, const Vec&) {});
    return theta_;
}

BasisReport ShiftInvertFourier::basisReport() const {
    BasisReport r;
    r.known = basisDone_;
    if (basisDone_) {
        r.kept = kept_;
        r.shortfall = shortfall_;
        r.blockFills = blockFills_;
    }
    return r;
}

}  // namespace gsp::detail
