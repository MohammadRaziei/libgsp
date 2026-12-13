//
// SparseGraphFourier.cpp - see the header for the contract.
//
// Port of the shift-invert / band parts of the Python prototype in gft_report (AGFT), without its dense mode and
// without the twin / connected-component reductions.
//
#include "libgsp/spectral/SparseGraphFourier.h"

#include "libgsp/utils/Constants.h"
#include "libgsp/utils/Logging.h"
#include "libgsp/utils/Parallel.h"
#include "libgsp/utils/Random.h"
#include "libgsp/utils/Threads.h"
#include "libgsp/utils/Types.h"

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>
#include <Spectra/SymEigsShiftSolver.h>

#include <algorithm>
#include <functional>
#include <chrono>
#include <cstring>
#include <memory>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace gsp {
namespace {

// Short local names, derived from utils/Types.h so that there is one source of truth for the library's matrix types.
using Vec = gsp::densevector_t<double>;
using Mat = gsp::densematrix;
using Index = Eigen::Index;
using SpRow = gsp::sparsematrix;  // double, RowMajor
// Not in Types.h: the column-major sparse matrix the factorizations want, and a row-major dense block.
using SpCol = Eigen::SparseMatrix<double, Eigen::ColMajor, int>;
using RowMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

// The public API speaks Eigen::VectorXd / MatrixXd; the aliases must stay interchangeable with them.
static_assert(std::is_same_v<Vec, Eigen::VectorXd> && std::is_same_v<Mat, Eigen::MatrixXd>);

// Algorithm constants.  They are measured or derived values, not user options (those live in Options).
namespace tuning {

/// Each window [a, b) is solved on [a - pad * w, b + pad * w), w = b - a.
constexpr double kWindowPad = 0.1;

/// Lanczos restarts per call.  A smaller cap loses eigenvectors of windows with a dense spectrum.
constexpr int kEigMaxRestarts = 1000;

/// Pivots of M - sigma I, relative to the spectral radius.  Below kMinPivot sigma sits on an eigenvalue and the
/// factor is noise; a shift whose smallest pivot is at least kClearPivot is clear of the spectrum.  Between the two
/// the shift is usable but not trusted as clear.
constexpr double kMinPivot = 1e-10;
constexpr double kClearPivot = 1e-6;

/// Lanczos basis size for k wanted eigenpairs: ncv = kNcvScale * k + kNcvExtra.  Measured: anything from 1.25k to
/// 2k changes neither peak memory nor time much.
constexpr double kNcvScale = 2.0;
constexpr int kNcvExtra = 1;

}  // namespace tuning

/// Lanczos basis size for k eigenpairs of an n x n matrix (Spectra needs k < ncv <= n).
inline Index lanczosBasisSize(Index k, Index n) {
    return std::min<Index>(n - 1, static_cast<Index>(tuning::kNcvScale * static_cast<double>(k)) + tuning::kNcvExtra);
}

// ------------------------------------------------------------------------------------------------------------
// random vectors (the basis must be regenerated identically in every pass: see utils/Random.h)
// ------------------------------------------------------------------------------------------------------------
Vec randn(Index n, DeterministicRandom& rng) {
    Vec v(n);
    for (Index i = 0; i < n; ++i) v[i] = rng.normal();
    return v;
}

// ------------------------------------------------------------------------------------------------------------
// small dense helpers
// ------------------------------------------------------------------------------------------------------------
Mat thinQ(const Mat& A) {
    Eigen::HouseholderQR<Mat> qr(A);
    return qr.householderQ() * Mat::Identity(A.rows(), A.cols());
}

// V - Y Y^T V  (Y may have zero columns)
Mat project(const Mat& Y, const Mat& V) {
    if (Y.cols() == 0) return V;
    return V - Y * (Y.transpose() * V);
}

// piecewise-linear interpolation, clamped at the ends (numpy.interp for increasing xs)
double interp(double x, const Vec& xs, const Vec& ys) {
    if (x <= xs[0]) return ys[0];
    if (x >= xs[xs.size() - 1]) return ys[ys.size() - 1];
    const double* hi = std::upper_bound(xs.data(), xs.data() + xs.size(), x);
    const Index j = hi - xs.data();
    const double x0 = xs[j - 1], x1 = xs[j];
    if (x1 <= x0) return ys[j];
    return ys[j - 1] + (ys[j] - ys[j - 1]) * (x - x0) / (x1 - x0);
}

// ------------------------------------------------------------------------------------------------------------
// spectrum bounds and density of states (Lanczos, O(n) memory)
// ------------------------------------------------------------------------------------------------------------
double gershgorin(const SpRow& M) {
    double best = 0.0;
    for (Index i = 0; i < M.outerSize(); ++i) {
        double s = 0.0;
        for (SpRow::InnerIterator it(M, i); it; ++it) s += std::abs(it.value());
        best = std::max(best, s);
    }
    return best;
}

// y = A x for a symmetric operator (a sparse matrix, or a structured one that is never formed)
using MatVec = std::function<void(const Vec&, Vec&)>;

// m-step Lanczos from x for the operator sign*A; three vectors live, no reorthogonalization.
void lanczosTridiagOp(const MatVec& mv, double sgn, const Vec& x, int m, Vec& al, Vec& be, double& nx) {
    nx = x.norm();
    Vec q = x / nx, qp = Vec::Zero(x.size()), v(x.size());
    double b = 0.0;
    std::vector<double> a_, b_;
    for (int j = 0; j < m; ++j) {
        mv(q, v);
        v *= sgn;
        const double a = q.dot(v);
        v -= a * q;
        v -= b * qp;
        a_.push_back(a);
        const double b2 = v.norm();
        if (b2 < 1e-12 * std::max(std::abs(a), 1.0)) break;  // invariant subspace: exact, stop
        if (j == m - 1) break;
        b_.push_back(b2);
        qp = q;
        q = v / b2;
        b = b2;
    }
    al = Eigen::Map<const Vec>(a_.data(), static_cast<Index>(a_.size()));
    be = Eigen::Map<const Vec>(b_.data(), static_cast<Index>(b_.size()));
}

void lanczosTridiag(const SpRow& M, double sgn, const Vec& x, int m, Vec& al, Vec& be, double& nx) {
    lanczosTridiagOp([&](const Vec& v, Vec& y) { y.noalias() = M * v; }, sgn, x, m, al, be, nx);
}

// upper bound of the spectrum of sgn*A: min(a given Gershgorin-type bound, 30-step Lanczos Ritz maximum + 2%)
double lmaxBoundOp(const MatVec& mv, Index n, double gersh, double sgn, std::uint64_t seed) {
    DeterministicRandom rng({seed, 4242});
    Vec x = randn(n, rng), al, be;
    double nx = 0.0;
    lanczosTridiagOp(mv, sgn, x, 30, al, be, nx);
    Eigen::SelfAdjointEigenSolver<Mat> es;
    es.computeFromTridiagonal(al, be, Eigen::EigenvaluesOnly);
    const double v = es.eigenvalues().maxCoeff();
    const double lanc = v + 0.02 * std::abs(v) + 1e-9;
    return std::min(gersh, lanc);
}

double lmaxBound(const SpRow& M, double sgn, std::uint64_t seed) {
    return lmaxBoundOp([&](const Vec& v, Vec& y) { y.noalias() = M * v; }, M.rows(), gershgorin(M), sgn, seed);
}

// equal-count window boundaries from a Lanczos-quadrature density of states (6 Rademacher vectors, 300 steps)
std::vector<double> dosBoundaries(const SpRow& M, double hi, int p, std::uint64_t seed) {
    const Index n = M.rows();
    const int nvec = 6, m = 300;
    DeterministicRandom rng({seed, 777});
    std::vector<std::pair<double, double>> pts;
    for (int v = 0; v < nvec; ++v) {
        Vec r(n);
        for (Index i = 0; i < n; ++i) r[i] = rng.sign();
        Vec al, be;
        double nx = 0.0;
        lanczosTridiag(M, 1.0, r, m, al, be, nx);
        Eigen::SelfAdjointEigenSolver<Mat> es;
        es.computeFromTridiagonal(al, be);
        for (Index k = 0; k < al.size(); ++k) {
            const double c0 = es.eigenvectors()(0, k);
            pts.emplace_back(es.eigenvalues()[k], c0 * c0 * nx * nx / static_cast<double>(n) / nvec);
        }
    }
    std::sort(pts.begin(), pts.end());
    const Index N = static_cast<Index>(pts.size());
    Vec th(N), F(N);
    double cum = 0.0, total = 0.0;
    for (Index i = 0; i < N; ++i) {
        th[i] = pts[i].first;
        F[i] = cum + 0.5 * pts[i].second;
        cum += pts[i].second;
        total += pts[i].second;
    }
    const Index k = static_cast<Index>(std::ceil(static_cast<double>(n) / p));
    std::vector<double> bd;
    for (Index j = 1; j < k; ++j) bd.push_back(interp(static_cast<double>(j) / k * total, F, th));
    bd.push_back(hi > 0 ? hi * 1.0001 : hi + 1e-9);
    return bd;
}

// ------------------------------------------------------------------------------------------------------------
// sparse LDL^T of M - sigma I, used for (a) the inertia (Sylvester) and (b) shift-invert solves
// ------------------------------------------------------------------------------------------------------------
class Ldlt : public Eigen::SimplicialLDLT<SpCol, Eigen::Lower, Eigen::AMDOrdering<int>> {
public:
    // strictly-lower nonzeros of L, known right after analyzePattern() (the symbolic phase only reserves the
    // arrays: pages are touched by factorize())
    double symbolicStrictNnz() const { return static_cast<double>(this->m_matrix.outerIndexPtr()[this->m_matrix.cols()]); }
    Index negativePivots() const { return static_cast<Index>((this->vectorD().array() < 0.0).count()); }
};

// shift-invert operator for Spectra, restricted to the orthogonal complement of the already found vectors Y
class ShiftInvertOp {
public:
    using Scalar = double;
    ShiftInvertOp(const Ldlt& f, const Mat& Y) : f_(f), Y_(Y), n_(f.rows()) {}
    Index rows() const { return n_; }
    Index cols() const { return n_; }
    void set_shift(double) {}  // the factorization is already at the shift
    void perform_op(const double* xin, double* yout) const {
        Eigen::Map<const Vec> x(xin, n_);
        Eigen::Map<Vec> y(yout, n_);
        if (Y_.cols() == 0) {
            y = f_.solve(x);
        } else {
            Vec u = x - Y_ * (Y_.transpose() * x);
            u = f_.solve(u);
            y = u - Y_ * (Y_.transpose() * u);
        }
    }

private:
    const Ldlt& f_;
    const Mat& Y_;
    Index n_;
};

// smooth 0 -> 1 ramp (Meyer)
double beta(double u) { return u * u * u * u * (35.0 - 84.0 * u + 70.0 * u * u - 20.0 * u * u * u); }

// band window b of nb on [lo, hi] with sum_b g_b^2 = 1 (centres equally spaced)
double bandWindow(int b, int nb, double lo, double hi, double lam) {
    const double w = (hi - lo) / (nb - 1);
    auto c = [&](int i) { return lo + w * i; };
    double out = 0.0;
    if (b < nb - 1 && lam >= c(b)) out = std::cos(0.5 * constants::pi * beta(std::clamp((lam - c(b)) / w, 0.0, 1.0)));
    if (b > 0 && lam >= c(b - 1) && lam < c(b)) out = std::sin(0.5 * constants::pi * beta(std::clamp((lam - c(b - 1)) / w, 0.0, 1.0)));
    if (b == 0 && lam < c(0)) out = 1.0;
    if (b == nb - 1 && lam >= c(nb - 1)) out = 1.0;
    return out;
}

}  // namespace

// ============================================================================================================
// Engine: shift-invert slicing / band frame for ONE sparse symmetric matrix with at least kMinSize rows
// ============================================================================================================
namespace {

// ============================================================================================================
// BandFrame: an invertible tight frame of `nb` Chebyshev-filtered band signals g_b(A) x of a symmetric operator A with
// spectrum inside [lo, hi]; sum_b g_b^2 = 1 (up to the polynomial truncation).  It needs nothing but mat-vecs.
// ============================================================================================================
struct BandFrame {
    Index n = 0;
    MatVec mv;
    double lo = 0.0, hi = 0.0;
    double matvecNs = 0.0;  // rough cost of one mat-vec, to decide whether threads pay
    int nb = 16, m = 0;
    Mat C;                  // (nb x m) Chebyshev coefficients of the windows
    double defect = 0.0;    // sup_t |sum_b g_b(t)^2 - 1|: bounds the round-trip and Parseval errors (relative to |x|)

    static Mat coefficients(int nb, int m, double lo, double hi) {
        const Index N = static_cast<Index>(8) * m;
        Vec lam(N);
        for (Index k = 0; k < N; ++k) {
            const double th = (static_cast<double>(k) + 0.5) * constants::pi / static_cast<double>(N);
            lam[k] = 0.5 * (hi + lo) + 0.5 * (hi - lo) * std::cos(th);
        }
        Mat F(N, nb);
        for (int b = 0; b < nb; ++b)
            for (Index k = 0; k < N; ++k) F(k, b) = bandWindow(b, nb, lo, hi, lam[k]);
        Mat C = Mat::Zero(nb, m);
        Vec cs(N);
        for (int j = 0; j < m; ++j) {
            for (Index k = 0; k < N; ++k) cs[k] = std::cos(j * (static_cast<double>(k) + 0.5) * constants::pi / static_cast<double>(N));
            C.col(j) = (F.transpose() * cs) * (2.0 / static_cast<double>(N));
        }
        C.col(0) *= 0.5;
        return C;
    }

    // sup over the interval of |sum_b p_b^2 - 1| (the defect does not depend on the operator, only on nb and m)
    static double frameDefect(const Mat& C) {
        const int nb = static_cast<int>(C.rows()), m = static_cast<int>(C.cols());
        const int K = 4 * m + 64;
        double err = 0.0;
        Vec cosv(m);
        for (int q = 0; q < K; ++q) {
            const double th = (static_cast<double>(q) + 0.5) * constants::pi / static_cast<double>(K);
            for (int j = 0; j < m; ++j) cosv[j] = std::cos(j * th);
            const Vec p = C * cosv;
            err = std::max(err, std::abs(p.squaredNorm() - 1.0));
        }
        return err;
    }

    // degree: given, or the smallest one whose frame defect is at most 0.7 * tolerance (graph independent, deterministic)
    BandFrame(Index n_, MatVec mv_, double lo_, double hi_, double matvecNs_, int bands, int degree, double tolerance)
        : n(n_), mv(std::move(mv_)), lo(lo_ - 1e-9), hi(hi_), matvecNs(matvecNs_), nb(std::max(2, bands)) {
        if (degree > 0) {
            m = std::max(2, degree);
            C = coefficients(nb, m, lo, hi);
            defect = frameDefect(C);
            return;
        }
        for (int cand = 6 * nb;; cand = static_cast<int>(cand * 1.06) + 1) {
            if (cand > 4096) cand = 4096;
            C = coefficients(nb, cand, lo, hi);
            defect = frameDefect(C);
            m = cand;
            if (defect <= 0.7 * tolerance || cand >= 4096) break;
        }
    }

    // Chebyshev recurrence applied to the columns of X; columns are independent (one per signal), and so are the bands
    // that each term is accumulated into, so both loops go through parallel_for (which stays on the calling thread
    // unless the work is big enough to pay for a thread).
    Mat forward(const Mat& X) const {
        const double c0 = 0.5 * (hi + lo), h = 0.5 * (hi - lo);
        Mat out(static_cast<Index>(nb) * n, X.cols());
        const double perColumnNs = static_cast<double>(m) * (matvecNs + static_cast<double>(nb) * static_cast<double>(n));
        utils::parallel_for(static_cast<size_t>(X.cols()), perColumnNs, [&](size_t cb, size_t ce) {
            for (size_t c = cb; c < ce; ++c) {
                // row-major view of the output column itself: band b is contiguous and nothing is copied afterwards
                Eigen::Map<RowMat> Y(out.data() + static_cast<Index>(c) * out.rows(), nb, n);
                Y.setZero();
                Vec t0 = X.col(static_cast<Index>(c)), t1(n), t2(n), w(n);
                mv(t0, w);
                t1 = (w - c0 * t0) / h;
                for (int b = 0; b < nb; ++b) Y.row(b) = C(b, 0) * t0.transpose() + C(b, 1) * t1.transpose();
                for (int j = 2; j < m; ++j) {
                    mv(t1, w);
                    t2 = (2.0 / h) * (w - c0 * t1) - t0;
                    utils::parallel_for(static_cast<size_t>(nb), static_cast<double>(n) * 1.0, [&](size_t bb, size_t be) {
                        for (size_t b = bb; b < be; ++b) Y.row(static_cast<Index>(b)) += C(static_cast<Index>(b), j) * t2.transpose();
                    });
                    t0.swap(t1);
                    t1.swap(t2);
                }
            }
        });
        return out;
    }

    // x = sum_b g_b(A) y_b.  The bands are independent, so they are done one at a time with a few vectors of length n
    // (instead of n x nb matrices): same number of mat-vecs, memory O(n) instead of O(n * nb).  Bands are shared between
    // threads when the work pays for them (each thread accumulates its own sum).
    Mat backward(const Mat& Xh) const {
        const double c0 = 0.5 * (hi + lo), h = 0.5 * (hi - lo);
        if (Xh.rows() != static_cast<Index>(nb) * n)
            throw std::invalid_argument("SparseGraphFourier::backward: x_hat part has " + std::to_string(Xh.rows()) + " rows, expected bandCount*n = " +
                                        std::to_string(static_cast<Index>(nb) * n));
        Mat out = Mat::Zero(n, Xh.cols());
        const double perBandNs = static_cast<double>(m) * (matvecNs + 4.0 * static_cast<double>(n));
        for (Index c = 0; c < Xh.cols(); ++c) {
            const Eigen::Map<const RowMat> Y(Xh.data() + c * Xh.rows(), nb, n);  // no copy
            const size_t pieces = std::max<size_t>(1, std::min<size_t>(static_cast<size_t>(nb), utils::threads_for(perBandNs * nb)));
            std::vector<Vec> part(pieces);
            utils::run_parallel(pieces, [&](size_t k) {
                const int b0 = static_cast<int>(static_cast<size_t>(nb) * k / pieces), b1 = static_cast<int>(static_cast<size_t>(nb) * (k + 1) / pieces);
                Vec acc = Vec::Zero(n), t0(n), t1(n), t2(n), w(n);
                for (int b = b0; b < b1; ++b) {
                    t0 = Y.row(b).transpose();
                    mv(t0, w);
                    t1 = (w - c0 * t0) / h;
                    acc += C(b, 0) * t0 + C(b, 1) * t1;
                    for (int j = 2; j < m; ++j) {  // t2 = 2 (A t1 - c0 t1) / h - t0; the three vectors rotate
                        mv(t1, w);
                        t2 = (2.0 / h) * (w - c0 * t1) - t0;
                        acc += C(b, j) * t2;
                        t0.swap(t1);
                        t1.swap(t2);
                    }
                }
                part[k] = std::move(acc);
            });
            Vec xr = Vec::Zero(n);
            for (const Vec& v : part) xr += v;
            out.col(c) = xr;
        }
        return out;
    }
};


using Options = SparseGraphFourier::Options;
using Method = SparseGraphFourier::Method;
using Psd = SparseGraphFourier::Psd;
using Info = SparseGraphFourier::Info;

// nonnegative diagonal and d_i >= sum_{j != i} |M_ij|  (Gershgorin: then M is positive semidefinite)
bool diagDominantPsd(const SpRow& M) {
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

// One sparse factorization: the shift-invert operator of one window lives in one Worker, so that several windows
// can be processed at once (one Worker per thread; memory is therefore (number of threads) x (one factor)).
struct Worker {
    Ldlt ldlt;
    bool analyzed = false;
};

struct Engine {
    struct Block {
        Mat Y;
        Vec th;
    };
    struct RawWindow {
        Mat Y;
        Vec th, res;
        Index expected = 0;
        bool block = false;
    };

    Options o;
    Info inf;
    Index n = 0;
    SpRow M;   // row-major (mat-vecs)
    SpCol Mc;  // same matrix, column-major, with the full diagonal stored (LDL^T)
    SpCol I;   // identity
    bool psdKnown = false;
    bool inited = false;

    // spectrum
    double lo = 0.0, hi = 0.0, specNorm = 1.0;

    // accuracy of the exact engine, derived from Options::tolerance (defaults: 1e-6, 1e-5, 1e-4).  The basis is always
    // orthonormalized, so the round trip stays exact; these only decide how well each vector solves M v = theta v.
    double eigTol = 1e-6;       // Lanczos convergence (Spectra)
    double acceptTol = 1e-5;    // a Ritz pair is accepted only with a true residual below this (relative to the spectral radius)
    double residualTol = 1e-4;  // cleanup: vectors with a larger residual (relative to the spectral radius) are dropped

    // shift-invert
    std::vector<double> bd, los, minlo;
    std::vector<Index> expectedCount;  // eigenvalues of each window, counted once by Sylvester's law of inertia
    Index maxExpected = 0;
    int p = 16;
    std::vector<std::unique_ptr<Worker>> workers;
    bool windowsReady = false;
    Vec signRef;
    Vec theta;
    bool basisDone = false;
    std::vector<Block> cache;
    bool cacheReady = false, cacheEnabled = false;

    // band
    std::unique_ptr<BandFrame> band;

    // ---------------------------------------------------------------------------------------------------- init
    Engine(SpRow Msym, const Options& opts, bool psd) : o(opts), M(std::move(Msym)), psdKnown(psd) {
        eigTol = std::min(1e-6, std::max(1e-12, o.tolerance * 1e-3));
        acceptTol = std::min(1e-5, std::max(1e-11, o.tolerance * 1e-2));
        residualTol = std::min(1e-4, std::max(1e-10, o.tolerance * 1e-1));
        n = M.rows();
        if (n < SparseGraphFourier::kMinSize)
            throw std::invalid_argument("SparseGraphFourier: the part of the matrix handled by the iterative engine has fewer than " +
                                        std::to_string(SparseGraphFourier::kMinSize) + " rows; raise Options::tinyBlock or use the dense graph Fourier transform");
        M.makeCompressed();
        std::vector<Eigen::Triplet<double>> t;
        t.reserve(static_cast<size_t>(M.nonZeros() + n));
        for (int k = 0; k < M.outerSize(); ++k)
            for (SpRow::InnerIterator it(M, k); it; ++it) t.emplace_back(static_cast<int>(it.row()), static_cast<int>(it.col()), it.value());
        for (Index i = 0; i < n; ++i) t.emplace_back(static_cast<int>(i), static_cast<int>(i), 0.0);
        Mc.resize(n, n);
        Mc.setFromTriplets(t.begin(), t.end());
        Mc.makeCompressed();
        I.resize(n, n);
        I.setIdentity();
        inf.n = n;
        inf.method = Method::Auto;
    }

    Worker& worker(size_t k) {
        while (workers.size() <= k) workers.emplace_back(new Worker());
        return *workers[k];
    }

    void ensureAnalyzed(Worker& w) {
        if (w.analyzed) return;
        w.ldlt.analyzePattern(Mc);
        w.analyzed = true;
    }

    // numeric factorization of M - s I into w.ldlt.  False on a zero or negligible pivot, i.e. a shift that sits on an
    // eigenvalue to rounding accuracy: grids and other structured graphs have exact eigenvalues, the middle of a window
    // may be one of them, and then the factor, the solves and the inertia are noise.  minPivot (optional) receives the
    // smallest |pivot|, a direct measure of how far the shift is from the spectrum.
    bool factorAt(Worker& w, double s, double* minPivot = nullptr) {
        ensureAnalyzed(w);
        SpCol A = Mc - s * I;
        w.ldlt.factorize(A);
        if (w.ldlt.info() != Eigen::Success) {
            if (minPivot) *minPivot = 0.0;
            return false;
        }
        const double piv = w.ldlt.vectorD().cwiseAbs().minCoeff();
        if (minPivot) *minPivot = piv;
        return piv >= tuning::kMinPivot * specNorm;
    }

    // number of eigenvalues strictly below t = number of negative pivots of M - tI (Sylvester's law of inertia)
    Index countBelow(Worker& w, double t) {
        for (int tr = 0; tr < 5; ++tr) {
            const double s = t + 1e-9 * std::max(1.0, std::abs(t)) * std::pow(10.0, tr);
            if (factorAt(w, s)) return w.ldlt.negativePivots();
        }
        throw std::runtime_error("SparseGraphFourier: singular shift in the inertia count");
    }

    void setInterval() {
        inf.psd = psdKnown;
        hi = lmaxBound(M, +1.0, o.seed);
        if (psdKnown) {
            lo = 0.0;
        } else {
            lo = -lmaxBound(M, -1.0, o.seed);
            lo -= 0.02 * std::max(hi - lo, 0.0);
        }
        specNorm = std::max({1.0, std::abs(lo), std::abs(hi)});
        inf.lo = lo;
        inf.hi = hi;
    }

    void windowBounds(size_t i, double& wlo, double& whi) const {
        const double a = bd[i], b = bd[i + 1], w = b - a;
        wlo = a - tuning::kWindowPad * w;
        whi = b + tuning::kWindowPad * w;
    }

    // eigenvalues of window i (exact, by inertia), counted on first use and then cached (-1 = not counted yet).  Each
    // window writes only its own slot, so windows can be counted from several threads.
    Index windowCount(Worker& w, size_t i) {
        if (expectedCount[i] < 0) {
            double wlo, whi;
            windowBounds(i, wlo, whi);
            const Index cHi = countBelow(w, whi), cLo = countBelow(w, wlo);
            expectedCount[i] = cHi - cLo;
        }
        return expectedCount[i];
    }

    // count every window; stops at the first one with more than stopAbove eigenvalues (returns false then)
    bool countAllWindows(Worker& w, double stopAbove) {
        const size_t W = bd.size() - 1;
        for (size_t i = 0; i < W; ++i) {
            maxExpected = std::max(maxExpected, windowCount(w, i));
            if (static_cast<double>(maxExpected) > stopAbove) return false;
        }
        return true;
    }

    // A scattered sample of windows (low-discrepancy), at least 5 and 5% of them, at most 40.  The cost of a window is very
    // uneven (a heavily repeated eigenvalue costs far more than its neighbours), hence a spread-out sample.
    std::vector<size_t> pilotPicks() const {
        const size_t W = bd.size() - 1;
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
    bool fillWithinCap(double cap) const {
        Eigen::AMDOrdering<int> amd;
        Eigen::PermutationMatrix<Eigen::Dynamic, Eigen::Dynamic, int> Pinv;
        amd(Mc, Pinv);
        const Eigen::PermutationMatrix<Eigen::Dynamic, Eigen::Dynamic, int> P = Pinv.inverse();
        SpCol U;
        U.template selfadjointView<Eigen::Upper>() = Mc.template selfadjointView<Eigen::Lower>().twistedBy(P);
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

    Method decide() {
        if (o.method == Method::Band) {
            inf.reason = "method forced to Band";
            return Method::Band;
        }
        // symbolic analysis only: the exact fill is known before a single factor entry is computed
        Worker& w0 = worker(0);
        const double limit = o.memFactor * std::log2(static_cast<double>(n));
        if (o.method != Method::ShiftInvert) {
            // the fill rule below says: (nnz(L)+nnz(U))/n = (2 strict + 2 n)/n <= limit.  Check it with an early exit first.
            const double cap = std::min(2.0e9, static_cast<double>(n) * std::max(0.0, 0.5 * limit - 1.0));
            if (!fillWithinCap(cap)) {
                inf.fillPerVertex = std::nextafter(limit, std::numeric_limits<double>::infinity());  // only known to exceed the limit: counting stopped there
                inf.fillLimit = limit;
                std::ostringstream r;
                r << "factor fill > " << limit << "/vertex = memFactor*log2(n) (counting stopped at the limit): memory would not stay O(n log n)";
                inf.reason = r.str();
                return Method::Band;
            }
        }
        ensureAnalyzed(w0);
        const double strict = w0.ldlt.symbolicStrictNnz();
        const double fill = (2.0 * strict + 2.0 * n) / static_cast<double>(n);  // nnz(L)+nnz(U) per vertex of an LU
        inf.fillPerVertex = fill;
        inf.fillLimit = limit;
        p = o.windowSize > 0 ? o.windowSize : (fill >= 100.0 ? 32 : 16);
        inf.windowSize = p;
        std::ostringstream s;
        if (o.method != Method::ShiftInvert && fill > limit) {
            s << "factor fill " << fill << "/vertex > " << limit << " = memFactor*log2(n): memory would not stay O(n log n)";
            inf.reason = s.str();
            return Method::Band;
        }
        // Order matters: the exact per-window count is cheap for a handful of windows and costs two factorizations per window
        // for all of them, so (1) count and check the sampled windows, (2) time the sample, and only (3) if the exact engine
        // is still plausible, count everything.  A window is materialized (n x count doubles), so a heavily repeated
        // eigenvalue breaks the memory budget no matter how small the factor is (a star: fill ~2/vertex, one eigenvalue of
        // multiplicity n-2).
        ensureWindows();
        inf.windows = static_cast<Index>(bd.size() - 1);
        const double windowLimit = o.memFactor * std::log2(static_cast<double>(n));
        const bool forced = (o.method == Method::ShiftInvert);
        auto heavy = [&](Index c) {
            s << "a window holds " << c << " eigenvectors > " << windowLimit << " = memFactor*log2(n): a heavily repeated eigenvalue would need n x " << c
              << " doubles (twin vertices and small pieces were already removed)";
            inf.reason = s.str();
        };
        // one window at a time: count it, check the memory rule on it, time it, and stop as soon as the answer is clear
        // (counting all the sampled windows first would cost two factorizations each before the first timing)
        const std::vector<size_t> pick = pilotPicks();
        double perWindow = 0.0;
        {
            double total = 0.0;
            size_t done = 0;
            const size_t W = bd.size() - 1;
            const auto start = std::chrono::steady_clock::now();
            try {
                for (size_t i : pick) {
                    const Index c = windowCount(w0, i);
                    maxExpected = std::max(maxExpected, c);
                    if (!forced && static_cast<double>(c) > windowLimit) {
                        heavy(c);
                        return Method::Band;
                    }
                    const auto t0 = std::chrono::steady_clock::now();
                    (void)rawWindow(i, w0);
                    total += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    ++done;
                    const double est = total / static_cast<double>(done) * static_cast<double>(W) / 3600.0;  // hours of one pass
                    if (est > 20.0 * o.timeBudgetHours) break;                       // hopeless: one window is enough to see it
                    if (done >= 3 && est > 2.0 * o.timeBudgetHours) break;           // clearly over the budget
                    if (std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() > std::max(5.0, 0.01 * 3600.0 * o.timeBudgetHours)) break;  // at most 1% of the budget
                }
            } catch (const std::exception& e) {
                if (forced) throw;
                s << "shift-invert failed on a pilot window (" << e.what() << ")";
                inf.reason = s.str();
                return Method::Band;
            }
            perWindow = done ? total / static_cast<double>(done) : 0.0;
        }
        inf.modelHours = perWindow * static_cast<double>(inf.windows) / 3600.0;
        if (o.method == Method::ShiftInvert) {
            s << "method forced to ShiftInvert (factor fill " << fill << "/vertex, rule limit " << limit << ")";
            inf.reason = s.str();
            return Method::ShiftInvert;
        }
        if (inf.modelHours > o.timeBudgetHours) {
            s << "memory OK (fill " << fill << "/vertex) but one pass is estimated at " << inf.modelHours << " h on 1 core (" << perWindow << " s x "
              << inf.windows << " windows, measured) > budget " << o.timeBudgetHours << " h";
            inf.reason = s.str();
            return Method::Band;
        }
        if (!forced && !countAllWindows(w0, windowLimit)) {  // the exact engine is plausible: look at every window before committing
            heavy(maxExpected);
            return Method::Band;
        }
        s << "factor fill " << fill << "/vertex <= " << limit << "; one pass estimated at " << inf.modelHours * 60.0 << " min on 1 core (" << perWindow
          << " s x " << inf.windows << " windows, measured)";
        inf.reason = s.str();
        return Method::ShiftInvert;
    }

    void init() {
        if (inited) return;
        setInterval();
        inf.method = decide();
        if (inf.method == Method::Band) {
            initBand();
        } else {
            cacheEnabled = (o.cacheMB > 0.0) && (8.0 * n * static_cast<double>(n) / 1048576.0 <= o.cacheMB);
        }
        inited = true;
    }

    // ---------------------------------------------------------------------------------------------------- windows
    void ensureWindows() {
        if (windowsReady) return;
        std::vector<double> inner = dosBoundaries(M, hi, p, o.seed);
        std::vector<double> b;
        b.push_back(lo - 1e-9);
        b.insert(b.end(), inner.begin(), inner.end());
        std::sort(b.begin(), b.end());
        b.erase(std::unique(b.begin(), b.end()), b.end());
        bd.clear();
        for (double v : b)
            if (v >= lo - 1e-9) bd.push_back(v);
        // Boundaries of the density-of-states cut can pile up on one heavily repeated eigenvalue (tori, hypercubes,
        // stars...) and leave windows of zero width, in which no shift keeps clear of that eigenvalue.  Merge any
        // window narrower than a millionth of the spectrum into its neighbour (the last boundary is always kept).
        {
            const double minW = 1e-6 * std::max(hi - lo, 1e-12);
            std::vector<double> merged;
            for (size_t q = 0; q < bd.size(); ++q) {
                const bool last = (q + 1 == bd.size());
                if (merged.empty() || bd[q] - merged.back() >= minW) merged.push_back(bd[q]);
                else if (last) merged.back() = bd[q];
            }
            if (merged.size() >= 2) bd = std::move(merged);
        }
        const size_t W = bd.size() - 1;
        los.assign(W, 0.0);
        minlo.assign(W, 0.0);
        for (size_t i = 0; i < W; ++i) los[i] = bd[i] - tuning::kWindowPad * (bd[i + 1] - bd[i]);
        double run = std::numeric_limits<double>::infinity();
        for (size_t i = W; i-- > 0;) {
            run = std::min(run, los[i]);
            minlo[i] = run;  // min over this and all LATER windows
        }
        inf.windows = static_cast<Index>(W);
        expectedCount.assign(W, -1);
        maxExpected = 0;
        DeterministicRandom rng({12345});
        signRef = randn(n, rng);
        windowsReady = true;
    }

    // block subspace iteration on the same factor, for eigenvalues of large multiplicity
    void blockFill(Worker& w_, const Mat& Y, double wlo, double whi, Index need, DeterministicRandom& rng, Mat& Yb, Vec& tb) {
        const Index k = std::min<Index>(need + 8, n - Y.cols());
        Yb = Mat(n, 0);
        tb = Vec(0);
        if (k <= 0) return;
        Mat G(n, k);
        for (Index j = 0; j < k; ++j) G.col(j) = randn(n, rng);
        Mat Z = thinQ(project(Y, G));
        Mat Zr;
        Vec w, res;
        std::vector<char> inw;
        const int iters = 200;
        const double tol = 0.01 * acceptTol * specNorm;
        for (int it = 0; it < iters; ++it) {
            Mat R = project(Y, Z);
            Mat S(n, k);
            for (Index j = 0; j < k; ++j) S.col(j) = w_.ldlt.solve(R.col(j));
            Z = thinQ(project(Y, S));
            if (it % 4 == 3 || it == iters - 1) {
                Mat H = Z.transpose() * (M * Z);
                Eigen::SelfAdjointEigenSolver<Mat> es((H + H.transpose()) * 0.5);
                w = es.eigenvalues();
                Zr = Z * es.eigenvectors();
                res = (M * Zr - Zr * w.asDiagonal()).colwise().norm();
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
            if (inw[j] && res[j] < acceptTol * specNorm) ok.push_back(j);
        Yb.resize(n, static_cast<Index>(ok.size()));
        tb.resize(static_cast<Index>(ok.size()));
        for (size_t j = 0; j < ok.size(); ++j) {
            Yb.col(j) = Zr.col(ok[j]);
            tb[j] = w[ok[j]];
        }
    }

    // all eigenpairs with theta in [a - pad*w, b + pad*w) of window i; their number is known exactly (inertia)
    RawWindow rawWindow(size_t i, Worker& wk) {
        const double a = bd[i], b = bd[i + 1], w = b - a;
        const double wlo = a - tuning::kWindowPad * w, whi = b + tuning::kWindowPad * w;
        double sg = 0.5 * (wlo + whi);
        RawWindow R;
        R.Y = Mat(n, 0);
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
                const bool good = factorAt(wk, cand, &piv);
                lastS = cand;
                if (good && piv > bestPiv) {
                    bestPiv = piv;
                    bestS = cand;
                    any = true;
                }
                if (good && piv >= tuning::kClearPivot * specNorm) break;
            }
            if (!any) throw std::runtime_error("SparseGraphFourier: could not factorize any shift inside a window");
            sg = bestS;
            if (lastS != bestS) (void)factorAt(wk, sg);  // the factor in wk must belong to the chosen shift
        }

        const Index cap = R.expected + 16;
        Mat Y(n, cap);
        Vec th(cap);
        Index yc = 0;
        const int maxpass = 5, extra = 6;
        for (int ps = 0; ps < maxpass; ++ps) {
            Mat Yk = Y.leftCols(yc);
            Index k = std::min<Index>(R.expected - yc + extra, n - yc - 2);
            if (k < 1) break;
            const Index ncv = lanczosBasisSize(k, n);
            if (ncv <= k) break;
            DeterministicRandom rng({o.seed + 1, static_cast<std::uint64_t>(i), static_cast<std::uint64_t>(ps)});
            Vec v0 = project(Yk, randn(n, rng));
            Vec ev;
            Mat Z;
            try {
                ShiftInvertOp op(wk.ldlt, Yk);
                Spectra::SymEigsShiftSolver<ShiftInvertOp> eigs(op, k, ncv, sg);
                eigs.init(v0.data());
                eigs.compute(Spectra::SortRule::LargestMagn, tuning::kEigMaxRestarts, eigTol, Spectra::SortRule::LargestAlge);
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
                if (nz > 0.5 && yc < cap && (M * (z / nz) - ev[j] * (z / nz)).norm() <= acceptTol * specNorm) {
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
            DeterministicRandom rng({o.seed + 7, static_cast<std::uint64_t>(i)});
            Mat Yb;
            Vec tb;
            blockFill(wk, Yf, wlo, whi, R.expected - yc, rng, Yb, tb);
            R.block = true;
            if (Yb.cols() > 0) {
                Mat Y2(n, yc + Yb.cols());
                Y2 << Yf, Yb;
                Vec t2(yc + Yb.cols());
                t2 << tf, tb;
                Yf = std::move(Y2);
                tf = std::move(t2);
            }
        }
        R.Y = std::move(Yf);
        R.th = std::move(tf);
        R.res = R.Y.cols() ? Vec((M * R.Y - R.Y * R.th.asDiagonal()).colwise().norm()) : Vec(0);
        return R;
    }

    // make the basis of every (near-)degenerate eigenspace a function of the SUBSPACE only, so that two passes
    // (and two processes) regenerate bit-identical bases even though Lanczos vectors inside an eigenspace are arbitrary
    void canonicalClusters(Mat& Y, Vec& th, double delta) {
        const Index k = Y.cols();
        if (k < 2) return;
        std::vector<Index> o_(static_cast<size_t>(k));
        std::iota(o_.begin(), o_.end(), 0);
        std::stable_sort(o_.begin(), o_.end(), [&](Index a, Index b) { return th[a] < th[b]; });
        Mat Y2(n, k);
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
                Mat W(n, c);
                for (Index j = 0; j < c; ++j) {
                    DeterministicRandom rng({777, static_cast<std::uint64_t>(j)});
                    W.col(j) = randn(n, rng);
                }
                Mat B = Y2.middleCols(a, c);
                Mat PW = B * (B.transpose() * W);
                Eigen::HouseholderQR<Mat> qr(PW);
                Mat Q = qr.householderQ() * Mat::Identity(n, c);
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
    void pass(F&& f) {
        ensureWindows();
        if (cacheReady) {
            for (const Block& b : cache) f(b.Y, b.th);
            return;
        }
        const size_t W = bd.size() - 1;
        if (cacheEnabled) cache.clear();
        std::vector<Mat> keptY;
        std::vector<Vec> keptT;
        std::vector<Vec> thetas;
        Index kept = 0, shortfall = 0, blockFills = 0;
        const double delta = 1e-7 * std::max(hi - lo, 1e-12);
        const double rtol = residualTol * specNorm;

        // how many windows at once: as many as the work can feed (one factorization each)
        const size_t T = std::max<size_t>(1, std::min<size_t>(W, utils::threads_for(inf.modelHours * 3600.0 * 1e9)));
        worker(T - 1);
        for (size_t s = 0; s < W; s += T) {
            const size_t cnt = std::min(T, W - s);
            std::vector<RawWindow> raws(cnt);
            if (cnt == 1) raws[0] = rawWindow(s, worker(0));
            else utils::run_parallel(cnt, [&](size_t k) { raws[k] = rawWindow(s + k, *workers[k]); });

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
                    Y.resize(n, static_cast<Index>(ok.size()));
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
                        if (keptY[q].cols() && keptT[q].maxCoeff() >= minlo[i] - 1e-7) {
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
                                    if (keptT[q][j] >= los[i] - 1e-7) near.push_back(j);
                                if (near.empty()) continue;
                                Mat B(n, static_cast<Index>(near.size()));
                                for (size_t j = 0; j < near.size(); ++j) B.col(j) = keptY[q].col(near[j]);
                                Y -= B * (B.transpose() * Y);
                            }
                        std::vector<Index> good;
                        Vec nrm = Y.colwise().norm();
                        for (Index j = 0; j < Y.cols(); ++j)
                            if (nrm[j] > 0.5) good.push_back(j);
                        Mat Y2(n, static_cast<Index>(good.size()));
                        Vec t2(static_cast<Index>(good.size()));
                        for (size_t j = 0; j < good.size(); ++j) {
                            Y2.col(j) = Y.col(good[j]) / nrm[good[j]];
                            t2[j] = th[good[j]];
                        }
                        Y = std::move(Y2);
                        th = std::move(t2);
                        if (Y.cols() > 1) Y = thinQ(Y);
                        if (Y.cols() > 0) {
                            Vec sg = Y.transpose() * signRef;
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
                if (!basisDone) thetas.push_back(th);
                f(Y, th);
                if (cacheEnabled) cache.push_back(Block{Y, th});
            }
        }
        if (!basisDone) {
            theta.resize(kept);
            Index off = 0;
            for (const Vec& t : thetas) {
                theta.segment(off, t.size()) = t;
                off += t.size();
            }
            basisDone = true;
            inf.kept = kept;
            inf.complete = (kept == n);
            inf.shortfall = shortfall;
            inf.blockFills = blockFills;
        }
        if (cacheEnabled) cacheReady = true;
    }

    // ---------------------------------------------------------------------------------------------------- band
    void initBand() {
        band.reset(new BandFrame(n, [this](const Vec& v, Vec& y) { y.noalias() = M * v; }, lo, hi, static_cast<double>(M.nonZeros()), o.bandCount, o.bandDegree, o.tolerance));
        inf.bandDegree = band->m;
        inf.bandDefect = band->defect;
    }

    // ---------------------------------------------------------------------------------------------------- transforms
    Index coefficientCount() {
        init();
        if (inf.method == Method::Band) return static_cast<Index>(band->nb) * n;
        return basisDone ? theta.size() : n;
    }

    // make sure the eigenvalues are known (one pass with nothing to do per window)
    void ensureBasis() {
        init();
        if (inf.method != Method::Band && !basisDone) pass([](const Mat&, const Vec&) {});
    }

    Mat forward(const Mat& X) {
        init();
        if (inf.method == Method::Band) return band->forward(X);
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

    Mat backward(const Mat& Xh) {
        init();
        if (inf.method == Method::Band) return band->backward(Xh);
        Mat y = Mat::Zero(n, Xh.cols());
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
};

// ============================================================================================================
// Exact structure reductions (they remove the eigenvalues of large multiplicity that make Lanczos slow and the
// block fallback memory hungry, and they cost O(nnz))
// ============================================================================================================

// Twin vertices.  u and v are twins when M_uu == M_vv and M_uw == M_vw for every w other than u, v.  Then
// e_u - e_v is an eigenvector with eigenvalue M_uu - M_uv.  Twins come in classes (false twins: M_uv = 0, e.g. two
// leaves of one vertex; true twins: M_uv != 0, e.g. vertices of a clique with the same outside neighbours); a class
// of k vertices gives k-1 exact eigenvectors (the zero-sum vectors on the class), and the remaining spectrum is that
// of the quotient Q^T M Q, where Q has one column 1/sqrt(k) * indicator(class) per class.
struct Twins {
    Index m = 0;                  // number of classes (= size of the quotient)
    std::vector<int> cls;         // vertex -> class
    std::vector<Index> start;     // class -> first slot in `members` (size m + 1)
    std::vector<int> members;     // vertices of each class, ascending
    std::vector<double> lambda;   // class -> eigenvalue of its twin vectors (meaningful if size >= 2)
    std::vector<double> invsq;    // class -> 1/sqrt(size)
    Index vectors = 0;            // sum over classes of (size - 1)
    Index classesWithTwins = 0;
    Index size(Index c) const { return start[c + 1] - start[c]; }
};

inline std::uint64_t mix64(std::uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
inline std::uint64_t bitsOf(double v) {
    if (v == 0.0) v = 0.0;  // -0.0 == +0.0
    std::uint64_t b;
    std::memcpy(&b, &v, sizeof b);
    return b;
}
inline std::uint64_t entryHash(Index col, double v) { return mix64(static_cast<std::uint64_t>(col) * 0x9e3779b97f4a7c15ULL ^ mix64(bitsOf(v))); }

double diagOf(const SpRow& M, Index u) {
    for (SpRow::InnerIterator it(M, u); it; ++it)
        if (it.col() == u) return it.value();
    return 0.0;
}

double coeff(const SpRow& M, Index u, Index v) {
    for (SpRow::InnerIterator it(M, u); it; ++it)
        if (it.col() == v) return it.value();
    return 0.0;
}

// Are the off-diagonal nonzeros of rows u and v equal, ignoring columns skipA and skipB (and each row's own diagonal)?
bool sameOffDiag(const SpRow& M, Index u, Index v, Index skipA, Index skipB) {
    SpRow::InnerIterator a(M, u), b(M, v);
    auto skip = [&](SpRow::InnerIterator& it, Index own) {
        while (it && (it.col() == own || it.value() == 0.0 || it.col() == skipA || it.col() == skipB)) ++it;
    };
    skip(a, u);
    skip(b, v);
    while (a && b) {
        if (a.col() != b.col() || a.value() != b.value()) return false;
        ++a;
        skip(a, u);
        ++b;
        skip(b, v);
    }
    return !a && !b;
}

struct UnionFind {
    std::vector<int> p;
    explicit UnionFind(Index n) : p(static_cast<size_t>(n)) { std::iota(p.begin(), p.end(), 0); }
    int find(int x) {
        while (p[x] != x) x = p[x] = p[p[x]];
        return x;
    }
    void unite(int a, int b) {
        a = find(a);
        b = find(b);
        if (a == b) return;
        if (a < b) p[b] = a;
        else p[a] = b;
    }
};

Twins buildTwins(const SpRow& M) {
    const Index n = M.rows();
    std::vector<double> d(static_cast<size_t>(n));
    std::vector<std::uint64_t> H(static_cast<size_t>(n), 0);  // additive hash of the off-diagonal entries
    for (Index u = 0; u < n; ++u) {
        d[u] = diagOf(M, u);
        std::uint64_t h = 0;
        for (SpRow::InnerIterator it(M, u); it; ++it)
            if (it.col() != u && it.value() != 0.0) h += entryHash(it.col(), it.value());
        H[u] = h;
    }

    // ---- false twins: identical diagonal and identical off-diagonal rows
    UnionFind falseUf(n);
    {
        std::vector<std::pair<std::uint64_t, int>> key(static_cast<size_t>(n));
        for (Index u = 0; u < n; ++u) key[u] = {H[u] + mix64(bitsOf(d[u])), static_cast<int>(u)};
        std::sort(key.begin(), key.end());
        for (size_t a = 0; a < key.size();) {
            size_t b = a + 1;
            while (b < key.size() && key[b].first == key[a].first) ++b;
            if (b - a >= 2) {
                std::vector<int> reps;
                for (size_t q = a; q < b; ++q) {
                    const int u = key[q].second;
                    bool placed = false;
                    for (int r : reps)
                        if (d[r] == d[u] && sameOffDiag(M, r, u, -1, -1)) {
                            falseUf.unite(r, u);
                            placed = true;
                            break;
                        }
                    if (!placed) reps.push_back(u);
                }
            }
            a = b;
        }
    }
    std::vector<int> falseSize(static_cast<size_t>(n), 0);
    for (Index u = 0; u < n; ++u) ++falseSize[falseUf.find(static_cast<int>(u))];

    // ---- true twins: adjacent u, v with the same outside rows (an additive hash proposes, an exact walk decides)
    UnionFind trueUf(n);
    for (Index u = 0; u < n; ++u) {
        if (falseSize[falseUf.find(static_cast<int>(u))] >= 2) continue;
        for (SpRow::InnerIterator it(M, u); it; ++it) {
            const Index v = it.col();
            const double a = it.value();
            if (v <= u || a == 0.0) continue;
            if (falseSize[falseUf.find(static_cast<int>(v))] >= 2) continue;
            if (d[u] != d[v]) continue;
            if (H[u] - entryHash(v, a) != H[v] - entryHash(u, a)) continue;
            if (!sameOffDiag(M, u, v, u, v)) continue;
            trueUf.unite(static_cast<int>(u), static_cast<int>(v));
        }
    }

    // ---- classes, numbered by their smallest vertex
    Twins tw;
    tw.cls.assign(static_cast<size_t>(n), -1);
    std::vector<int> classOfRoot(static_cast<size_t>(n), -1);
    std::vector<int> root(static_cast<size_t>(n));
    for (Index u = 0; u < n; ++u) {
        const int fr = falseUf.find(static_cast<int>(u));
        root[u] = falseSize[fr] >= 2 ? fr : trueUf.find(static_cast<int>(u));
    }
    Index m = 0;
    std::vector<Index> count;
    for (Index u = 0; u < n; ++u) {
        int& c = classOfRoot[root[u]];
        if (c < 0) {
            c = static_cast<int>(m++);
            count.push_back(0);
        }
        tw.cls[u] = c;
        ++count[c];
    }
    tw.m = m;
    tw.start.assign(static_cast<size_t>(m) + 1, 0);
    for (Index c = 0; c < m; ++c) tw.start[c + 1] = tw.start[c] + count[c];
    tw.members.assign(static_cast<size_t>(n), 0);
    std::vector<Index> fillAt(tw.start.begin(), tw.start.end() - 1);
    for (Index u = 0; u < n; ++u) tw.members[fillAt[tw.cls[u]]++] = static_cast<int>(u);
    tw.lambda.assign(static_cast<size_t>(m), 0.0);
    tw.invsq.assign(static_cast<size_t>(m), 1.0);
    for (Index c = 0; c < m; ++c) {
        const Index k = tw.size(c);
        tw.invsq[c] = 1.0 / std::sqrt(static_cast<double>(k));
        if (k >= 2) {
            const int u = tw.members[tw.start[c]], v = tw.members[tw.start[c] + 1];
            tw.lambda[c] = d[u] - coeff(M, u, v);  // 0 for false twins
            tw.vectors += k - 1;
            ++tw.classesWithTwins;
        }
    }
    return tw;
}

SpRow reduceByTwins(const SpRow& M, const Twins& tw) {
    // Q^T M Q accumulated row by row of the quotient: only the upper triangle is computed (and then mirrored), so the
    // result is exactly symmetric and no list of triplets (24 bytes per entry of M) is ever built
    const Index m = tw.m;
    std::vector<int> outer(static_cast<size_t>(m) + 1, 0), inner;
    std::vector<double> val;
    std::vector<int> mark(static_cast<size_t>(m), -1), cols;
    std::vector<double> acc(static_cast<size_t>(m), 0.0);
    for (Index c = 0; c < m; ++c) {
        cols.clear();
        for (Index q = tw.start[c]; q < tw.start[c + 1]; ++q)
            for (SpRow::InnerIterator it(M, tw.members[q]); it; ++it) {
                const int b = tw.cls[it.col()];
                if (b < c) continue;
                if (mark[b] != c) {
                    mark[b] = static_cast<int>(c);
                    acc[b] = 0.0;
                    cols.push_back(b);
                }
                acc[b] += it.value();
            }
        std::sort(cols.begin(), cols.end());
        for (int b : cols) {
            inner.push_back(b);
            val.push_back(acc[b] * tw.invsq[c] * tw.invsq[b]);
        }
        outer[c + 1] = static_cast<int>(inner.size());
    }
    Eigen::Map<const SpRow> upper(m, m, static_cast<Index>(inner.size()), outer.data(), inner.data(), val.data());
    SpRow S = upper.template selfadjointView<Eigen::Upper>();
    S.makeCompressed();
    return S;
}

// connected components over the off-diagonal pattern; label[v] in [0, count)
std::vector<int> components(const SpRow& M, int& count) {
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

// a connected piece small enough to be diagonalized exactly by a tiny dense solver (at most Options::tinyBlock
// vertices: O(1) memory per piece, O(s^3) time)
struct TinyBlock {
    std::vector<int> idx;  // vertices of the reduced matrix, ascending
    Mat Y;                 // s x s eigenvectors
    Vec th;                // eigenvalues, ascending
};

}  // namespace

// ============================================================================================================
// Impl: reductions + engine
// ============================================================================================================
struct SparseGraphFourier::Impl {
    Options o;
    Info inf;
    Index n = 0;
    SpRow M;  // symmetrized original matrix (dropped after init() when it is no longer needed)
    bool inited = false;

    Twins tw;
    bool haveTwins = false;
    Index m = 0;  // size of the quotient (n without twins)
    Index twinCount = 0, tinyCount = 0;
    std::vector<TinyBlock> tiny;
    std::vector<int> engIdx;  // quotient vertices handled by the engine, ascending
    std::unique_ptr<Engine> eng;

    Mat lastXhat;
    bool haveLast = false;
    Vec thetaAll;
    bool thetaReady = false;

    // structured operator  M = S + U B U^T  (never formed): band engine only
    bool structured = false;
    SpRow S;
    std::vector<int> part;
    Mat Bm;
    std::unique_ptr<BandFrame> sband;

    Impl(const SpRow& S_, const std::vector<int>& part_, const Mat& B_, const Options& opts) : o(opts), S(S_), part(part_), Bm(B_) {
        structured = true;
        if (S.rows() != S.cols()) throw std::invalid_argument("SparseGraphFourier::fromStructured: S must be square");
        n = S.rows();
        if (n == 0) throw std::invalid_argument("SparseGraphFourier::fromStructured: empty matrix");
        if (static_cast<Index>(part.size()) != n) throw std::invalid_argument("SparseGraphFourier::fromStructured: partOf must have one entry per vertex");
        if (Bm.rows() != Bm.cols() || Bm.rows() < 1) throw std::invalid_argument("SparseGraphFourier::fromStructured: B must be square (r x r)");
        for (int q : part)
            if (q < 0 || q >= Bm.rows()) throw std::invalid_argument("SparseGraphFourier::fromStructured: partOf entries must be in [0, r)");
        if ((Bm - Bm.transpose()).cwiseAbs().maxCoeff() > 1e-12 * std::max(1.0, Bm.cwiseAbs().maxCoeff()))
            throw std::invalid_argument("SparseGraphFourier::fromStructured: B must be symmetric");
        double mx = 0.0, asym = 0.0;
        for (Index k = 0; k < S.outerSize(); ++k)
            for (SpRow::InnerIterator it(S, k); it; ++it) {
                mx = std::max(mx, std::abs(it.value()));
                asym = std::max(asym, std::abs(it.value() - S.coeff(it.col(), it.row())));
            }
        if (asym > 1e-10 * std::max(1.0, mx)) throw std::invalid_argument("SparseGraphFourier::fromStructured: S must be symmetric");
        if (o.method == Method::ShiftInvert)
            throw std::invalid_argument("SparseGraphFourier::fromStructured: a structured operator supports only the Band engine (it has no factorization)");
        S.makeCompressed();
        inf.n = n;
        inf.method = Method::Auto;
    }

    void initStructured() {
        const Index r = Bm.rows();
        Vec size = Vec::Zero(r);
        for (int q : part) size[q] += 1.0;
        // Gershgorin: the row sum of |S| plus the row sum of |U B U^T| of that vertex's part
        double gersh = 0.0;
        {
            Vec rowB(r);
            for (Index p = 0; p < r; ++p) rowB[p] = (Bm.row(p).cwiseAbs().transpose().array() * size.array()).sum();
            for (Index i = 0; i < n; ++i) {
                double sum = rowB[part[i]];
                for (SpRow::InnerIterator it(S, i); it; ++it) sum += std::abs(it.value());
                gersh = std::max(gersh, sum);
            }
        }
        MatVec mv = [this, r](const Vec& x, Vec& y) {
            y.noalias() = S * x;
            Vec t = Vec::Zero(r);
            for (Index j = 0; j < n; ++j) t[part[j]] += x[j];
            const Vec u = Bm * t;
            for (Index i = 0; i < n; ++i) y[i] += u[part[i]];
        };
        const bool psd = (o.psd == Psd::Yes);
        const double hi = lmaxBoundOp(mv, n, gersh, +1.0, o.seed);
        double lo = 0.0;
        if (!psd) {
            lo = -lmaxBoundOp(mv, n, gersh, -1.0, o.seed);
            lo -= 0.02 * std::max(hi - lo, 0.0);
        }
        sband.reset(new BandFrame(n, mv, lo, hi, static_cast<double>(S.nonZeros()) + 3.0 * static_cast<double>(n), o.bandCount, o.bandDegree, o.tolerance));
        inf.method = Method::Band;
        inf.psd = psd;
        inf.lo = lo;
        inf.hi = hi;
        inf.engineSize = n;
        inf.reducedSize = n;
        inf.bandDegree = sband->m;
        inf.bandDefect = sband->defect;
        inf.reason = "structured operator S + U B U^T (never formed): band engine, mat-vec cost nnz(S) + n";
        inited = true;
    }

    Impl(const SpRow& L, const Options& opts) : o(opts) {
        if (L.rows() != L.cols()) throw std::invalid_argument("SparseGraphFourier: matrix must be square");
        n = L.rows();
        if (n == 0) throw std::invalid_argument("SparseGraphFourier: empty matrix");
        // symmetry check without materializing L^T: compare every entry with its mirror (rows are sorted)
        double mx = 0.0, asym = 0.0;
        for (Index k = 0; k < L.outerSize(); ++k)
            for (SpRow::InnerIterator it(L, k); it; ++it) {
                mx = std::max(mx, std::abs(it.value()));
                asym = std::max(asym, std::abs(it.value() - L.coeff(it.col(), it.row())));
            }
        if (asym > 1e-10 * std::max(1.0, mx)) {
            std::ostringstream s;
            s << "SparseGraphFourier: matrix must be symmetric (max |L - L^T| = " << asym << ")";
            throw std::invalid_argument(s.str());
        }
        if (asym == 0.0) {
            M = L;  // the common case: exactly symmetric, one copy and nothing else
        } else {
            SpRow Lt = L.transpose();
            M = (L + Lt) * 0.5;
        }
        M.makeCompressed();
        inf.n = n;
        inf.method = Method::Auto;
    }

    void init() {
        if (inited) return;
        if (structured) {
            initStructured();
            return;
        }
        const bool psd = (o.psd == Psd::Yes) || (o.psd == Psd::Auto && diagDominantPsd(M));
        inf.psd = psd;

        // 1. twins
        SpRow reduced;
        const SpRow* Mr = &M;
        if (o.twins) {
            tw = buildTwins(M);
            if (tw.vectors > 0) {
                haveTwins = true;
                reduced = reduceByTwins(M, tw);
                Mr = &reduced;
            }
        }
        m = Mr->rows();
        twinCount = haveTwins ? tw.vectors : 0;

        // 2. connected pieces of the quotient: small ones are diagonalized exactly, the rest go to the engine
        int ncomp = 0;
        std::vector<int> label = components(*Mr, ncomp);
        std::vector<Index> csize(static_cast<size_t>(ncomp), 0);
        for (int l : label) ++csize[l];
        std::vector<int> tinyId(static_cast<size_t>(ncomp), -1);
        std::vector<int> local(static_cast<size_t>(m), -1);
        for (int c = 0; c < ncomp; ++c)
            if (o.tinyBlock > 0 && csize[c] <= o.tinyBlock) {
                tinyId[c] = static_cast<int>(tiny.size());
                tiny.emplace_back();
            }
        for (Index v = 0; v < m; ++v) {
            const int c = label[v];
            if (tinyId[c] >= 0) {
                local[v] = static_cast<int>(tiny[tinyId[c]].idx.size());
                tiny[tinyId[c]].idx.push_back(static_cast<int>(v));
            } else {
                local[v] = static_cast<int>(engIdx.size());
                engIdx.push_back(static_cast<int>(v));
            }
        }
        for (TinyBlock& b : tiny) {
            const Index s = static_cast<Index>(b.idx.size());
            Mat B = Mat::Zero(s, s);
            for (Index i = 0; i < s; ++i)
                for (SpRow::InnerIterator it(*Mr, b.idx[i]); it; ++it) B(i, local[it.col()]) += it.value();
            Eigen::SelfAdjointEigenSolver<Mat> es((B + B.transpose()) * 0.5);
            b.th = es.eigenvalues();
            b.Y = es.eigenvectors();
            tinyCount += s;
        }

        // 3. the engine, on the union of the big pieces
        if (!haveTwins && static_cast<Index>(engIdx.size()) == m) {
            eng.reset(new Engine(std::move(M), o, psd));  // everything goes to the engine: no extraction, no copy
            eng->init();
        } else if (!engIdx.empty()) {
            const Index ne = static_cast<Index>(engIdx.size());
            std::vector<Eigen::Triplet<double>> t;
            for (Index i = 0; i < ne; ++i)
                for (SpRow::InnerIterator it(*Mr, engIdx[i]); it; ++it) t.emplace_back(static_cast<int>(i), local[it.col()], it.value());
            SpRow ME(ne, ne);
            ME.setFromTriplets(t.begin(), t.end());
            eng.reset(new Engine(ME, o, psd));
            eng->init();
        }

        // 4. summary
        inf.reducedSize = m;
        inf.twinClasses = haveTwins ? tw.classesWithTwins : 0;
        inf.twinVectors = twinCount;
        inf.tinyBlocks = static_cast<Index>(tiny.size());
        inf.tinyVertices = tinyCount;
        inf.engineSize = static_cast<Index>(engIdx.size());
        std::ostringstream why;
        if (eng) {
            inf.method = eng->inf.method;
            inf.lo = eng->inf.lo;
            inf.hi = eng->inf.hi;
            inf.fillPerVertex = eng->inf.fillPerVertex;
            inf.fillLimit = eng->inf.fillLimit;
            inf.modelHours = eng->inf.modelHours;
            inf.windowSize = eng->inf.windowSize;
            inf.windows = eng->inf.windows;
            inf.bandDegree = eng->inf.bandDegree;
            inf.bandDefect = eng->inf.bandDefect;
            why << eng->inf.reason;
        } else {
            inf.method = Method::ShiftInvert;
            why << "fully analytic: twins and small pieces cover the whole matrix, no iterative engine needed";
        }
        if (haveTwins || !tiny.empty())
            why << "; reductions: " << twinCount << " twin vectors in " << inf.twinClasses << " classes, " << inf.tinyBlocks << " small pieces ("
                << tinyCount << " vertices) solved exactly, engine on " << inf.engineSize << " of " << n << " vertices";
        inf.reason = why.str();
        try {
            gsp::logging::getLogger("SparseGraphFourier")->debug("{}", inf.reason);
        } catch (...) {
        }
        M = SpRow();  // not needed any more
        inited = true;
    }

    // ---------------------------------------------------------------------------------------------------- layout
    // x_hat = [ twin vectors | small pieces | engine ]
    Index engineCount() { return eng ? eng->coefficientCount() : 0; }
    Index coefficientCount() {
        init();
        if (structured) return static_cast<Index>(sband->nb) * n;
        return twinCount + tinyCount + engineCount();
    }

    void ensureBasis() {
        init();
        if (eng) eng->ensureBasis();
    }

    // eigenvalues aligned with x_hat; empty when part of x_hat is a band frame (then there are no eigenpairs)
    const Vec& theta() {
        if (structured) {  // a band frame has no eigenvalues
            thetaAll = Vec(0);
            return thetaAll;
        }
        ensureBasis();
        if (thetaReady) return thetaAll;
        if (eng && eng->inf.method == Method::Band) {
            thetaAll = Vec(0);
            thetaReady = true;
            return thetaAll;
        }
        Vec t(twinCount + tinyCount + (eng ? eng->theta.size() : 0));
        Index off = 0;
        if (haveTwins)
            for (Index c = 0; c < tw.m; ++c)
                if (tw.size(c) >= 2) {
                    t.segment(off, tw.size(c) - 1).setConstant(tw.lambda[c]);
                    off += tw.size(c) - 1;
                }
        for (const TinyBlock& b : tiny) {
            t.segment(off, b.th.size()) = b.th;
            off += b.th.size();
        }
        if (eng) t.segment(off, eng->theta.size()) = eng->theta;
        thetaAll = std::move(t);
        thetaReady = true;
        return thetaAll;
    }

    // ---------------------------------------------------------------------------------------------------- transforms
    Mat forwardMat(const Mat& X) {
        if (X.rows() != n) throw std::invalid_argument("SparseGraphFourier::forward: x must have n = " + std::to_string(n) + " rows");
        init();
        if (structured) {
            Mat out = sband->forward(X);
            lastXhat = out;
            haveLast = true;
            return out;
        }
        const Index k = X.cols();
        // coordinates on the class-constant vectors
        Mat Xq;
        if (haveTwins) {
            Xq = Mat::Zero(m, k);
            for (Index u = 0; u < n; ++u) Xq.row(tw.cls[u]) += X.row(u) * tw.invsq[tw.cls[u]];
        }
        const Mat& Q = haveTwins ? Xq : X;

        std::vector<Mat> parts;
        if (haveTwins) {  // twin vectors: v_j = (e_0 + ... + e_{j-1} - j e_j) / sqrt(j (j + 1)), j = 1 .. size-1
            Mat T(twinCount, k);
            Index off = 0;
            for (Index c = 0; c < tw.m; ++c) {
                const Index sz = tw.size(c);
                if (sz < 2) continue;
                const int* L = &tw.members[tw.start[c]];
                Eigen::RowVectorXd S = X.row(L[0]);
                for (Index j = 1; j < sz; ++j) {
                    T.row(off++) = (S - static_cast<double>(j) * X.row(L[j])) / std::sqrt(static_cast<double>(j) * static_cast<double>(j + 1));
                    S += X.row(L[j]);
                }
            }
            parts.push_back(std::move(T));
        }
        if (!tiny.empty()) {
            Mat T(tinyCount, k);
            Index off = 0;
            for (const TinyBlock& b : tiny) {
                const Index s = static_cast<Index>(b.idx.size());
                Mat G(s, k);
                for (Index i = 0; i < s; ++i) G.row(i) = Q.row(b.idx[i]);
                T.middleRows(off, s) = b.Y.transpose() * G;
                off += s;
            }
            parts.push_back(std::move(T));
        }
        if (eng) {
            Mat G(static_cast<Index>(engIdx.size()), k);
            for (size_t i = 0; i < engIdx.size(); ++i) G.row(static_cast<Index>(i)) = Q.row(engIdx[i]);
            parts.push_back(eng->forward(G));
        }
        Mat out;
        if (parts.size() == 1) {
            out = std::move(parts[0]);  // one part (e.g. only the engine): no second copy of x_hat
        } else {
            Index rows = 0;
            for (const Mat& P : parts) rows += P.rows();
            out.resize(rows, k);
            Index off = 0;
            for (const Mat& P : parts) {
                out.middleRows(off, P.rows()) = P;
                off += P.rows();
            }
        }
        lastXhat = out;
        haveLast = true;
        return out;
    }

    Mat backwardMat(const Mat& Xh) {
        init();
        if (structured) return sband->backward(Xh);
        const Index k = Xh.cols();
        const Index expect = coefficientCount();
        if (Xh.rows() != expect)
            throw std::invalid_argument("SparseGraphFourier::backward: x_hat has " + std::to_string(Xh.rows()) + " rows, expected " + std::to_string(expect));
        Index off = twinCount;
        Mat Yq = Mat::Zero(m, k);
        for (const TinyBlock& b : tiny) {
            const Index s = static_cast<Index>(b.idx.size());
            Mat R = b.Y * Xh.middleRows(off, s);
            for (Index i = 0; i < s; ++i) Yq.row(b.idx[i]) += R.row(i);
            off += s;
        }
        if (eng) {
            Mat R = eng->backward(Xh.middleRows(off, Xh.rows() - off));
            for (size_t i = 0; i < engIdx.size(); ++i) Yq.row(engIdx[i]) += R.row(static_cast<Index>(i));
        }
        if (!haveTwins) return Yq;
        Mat y(n, k);
        for (Index u = 0; u < n; ++u) y.row(u) = Yq.row(tw.cls[u]) * tw.invsq[tw.cls[u]];
        Index toff = 0;
        for (Index c = 0; c < tw.m; ++c) {
            const Index sz = tw.size(c);
            if (sz < 2) continue;
            const int* L = &tw.members[tw.start[c]];
            Eigen::RowVectorXd R = Eigen::RowVectorXd::Zero(k);  // sum_{j > i} c_j
            for (Index i = sz - 1; i >= 0; --i) {
                if (i >= 1) {
                    const Eigen::RowVectorXd ci = Xh.row(toff + i - 1) / std::sqrt(static_cast<double>(i) * static_cast<double>(i + 1));
                    y.row(L[i]) += R - static_cast<double>(i) * ci;
                    R += ci;
                } else {
                    y.row(L[0]) += R;
                }
            }
            toff += sz - 1;
        }
        return y;
    }
};

// ============================================================================================================
// public API
// ============================================================================================================
SparseGraphFourier::SparseGraphFourier(const gsp::sparsematrix& L) : impl_(new Impl(L, Options())) {}
SparseGraphFourier::SparseGraphFourier(const gsp::sparsematrix& L, const Options& options) : impl_(new Impl(L, options)) {}
SparseGraphFourier::SparseGraphFourier(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

SparseGraphFourier SparseGraphFourier::fromStructured(const gsp::sparsematrix& S, const std::vector<int>& partOf, const Eigen::MatrixXd& B, const Options& options) {
    return SparseGraphFourier(std::unique_ptr<Impl>(new Impl(S, partOf, B, options)));
}

SparseGraphFourier::~SparseGraphFourier() = default;
SparseGraphFourier::SparseGraphFourier(SparseGraphFourier&&) noexcept = default;
SparseGraphFourier& SparseGraphFourier::operator=(SparseGraphFourier&&) noexcept = default;

SparseGraphFourier& SparseGraphFourier::init() {
    impl_->init();
    return *this;
}

Eigen::Index SparseGraphFourier::size() const { return impl_->n; }
SparseGraphFourier::Method SparseGraphFourier::method() const { return impl_->inf.method; }
const std::string& SparseGraphFourier::reason() const { return impl_->inf.reason; }

SparseGraphFourier::Info SparseGraphFourier::info() const {
    Info out = impl_->inf;
    if (!impl_->inited) return out;
    const Engine* e = impl_->eng.get();
    const Eigen::Index analytic = impl_->twinCount + impl_->tinyCount;
    if (!e) {  // twins and small pieces cover everything
        out.kept = impl_->n;
        out.complete = true;
    } else if (e->inf.method == Method::Band) {  // a frame, not eigenpairs: complete by construction
        out.kept = analytic + e->n;
        out.complete = true;
    } else if (e->basisDone) {
        out.kept = analytic + e->inf.kept;
        out.complete = (out.kept == impl_->n);
        out.shortfall = e->inf.shortfall;
        out.blockFills = e->inf.blockFills;
    } else {  // the engine basis has not been generated yet
        out.kept = 0;
        out.complete = false;
    }
    return out;
}

Eigen::Index SparseGraphFourier::coefficientCount() const { return impl_->coefficientCount(); }

Eigen::MatrixXd SparseGraphFourier::forward(const Eigen::MatrixXd& X) { return impl_->forwardMat(X); }

Eigen::VectorXd SparseGraphFourier::forward(const Eigen::VectorXd& x) {
    Mat X = x;
    return impl_->forwardMat(X).col(0);
}

Eigen::MatrixXd SparseGraphFourier::backward(const Eigen::MatrixXd& Xhat) { return impl_->backwardMat(Xhat); }

Eigen::VectorXd SparseGraphFourier::backward(const Eigen::VectorXd& xhat) {
    Mat X = xhat;
    return impl_->backwardMat(X).col(0);
}

Eigen::VectorXd SparseGraphFourier::backward() {
    if (!impl_->haveLast) throw std::logic_error("SparseGraphFourier::backward() without argument needs a previous forward() call");
    if (impl_->lastXhat.cols() != 1) throw std::logic_error("SparseGraphFourier::backward(): the last forward() had several signals; pass x_hat explicitly");
    return impl_->backwardMat(impl_->lastXhat).col(0);
}

gsp::Signal<double> SparseGraphFourier::forward(const gsp::Signal<double>& signal) {
    if (static_cast<Eigen::Index>(signal.size()) != impl_->n)
        throw std::invalid_argument("SparseGraphFourier::forward: signal has " + std::to_string(signal.size()) + " samples, the graph has " + std::to_string(impl_->n));
    Eigen::VectorXd x = signal.signal();  // masked samples are already zero
    return gsp::Signal<double>(forward(x));
}

gsp::Signal<double> SparseGraphFourier::backward(const gsp::Signal<double>& spectrum) {
    Eigen::VectorXd xh = spectrum.signal();
    return gsp::Signal<double>(backward(xh));
}

const Eigen::VectorXd& SparseGraphFourier::theta() const { return impl_->theta(); }

std::vector<Eigen::Index> SparseGraphFourier::spectralOrder() const {
    const Eigen::VectorXd& t = impl_->theta();
    std::vector<Eigen::Index> idx(static_cast<size_t>(t.size()));
    std::iota(idx.begin(), idx.end(), Eigen::Index(0));
    std::stable_sort(idx.begin(), idx.end(), [&](Eigen::Index a, Eigen::Index b) { return t[a] < t[b]; });
    return idx;
}

}  // namespace gsp
