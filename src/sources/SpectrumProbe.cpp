#include "libgsp/spectral/detail/SpectrumProbe.h"

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>

#include "libgsp/spectral/detail/DenseOps.h"

namespace gsp::detail {

SpectrumProbe::SpectrumProbe(const SpRow& M) : mv_([&M](const Vec& v, Vec& y) { y.noalias() = M * v; }), n_(M.rows()) {}

double SpectrumProbe::gershgorin(const SpRow& M) {
    double best = 0.0;
    for (Index i = 0; i < M.outerSize(); ++i) {
        double s = 0.0;
        for (SpRow::InnerIterator it(M, i); it; ++it) s += std::abs(it.value());
        best = std::max(best, s);
    }
    return best;
}

SpectrumProbe::Tridiagonal SpectrumProbe::lanczos(double sign, const Vec& x, int m) const {
    Tridiagonal t;
    t.norm = x.norm();
    Vec q = x / t.norm, qp = Vec::Zero(x.size()), v(x.size());
    double b = 0.0;
    std::vector<double> a_, b_;
    for (int j = 0; j < m; ++j) {
        mv_(q, v);
        v *= sign;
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
    t.alpha = Eigen::Map<const Vec>(a_.data(), static_cast<Index>(a_.size()));
    t.beta = Eigen::Map<const Vec>(b_.data(), static_cast<Index>(b_.size()));
    return t;
}

double SpectrumProbe::upperBound(double gershgorin, double sign, std::uint64_t seed) const {
    DeterministicRandom rng({seed, 4242});
    const Vec x = randomNormal(n_, rng);
    const Tridiagonal t = lanczos(sign, x, 30);
    Eigen::SelfAdjointEigenSolver<Mat> es;
    es.computeFromTridiagonal(t.alpha, t.beta, Eigen::EigenvaluesOnly);
    const double v = es.eigenvalues().maxCoeff();
    const double lanc = v + 0.02 * std::abs(v) + 1e-9;
    return std::min(gershgorin, lanc);
}

SpectrumProbe::Interval SpectrumProbe::interval(double gershgorin, bool psd, std::uint64_t seed) const {
    Interval r;
    r.hi = upperBound(gershgorin, +1.0, seed);
    if (psd) {
        r.lo = 0.0;
    } else {
        r.lo = -upperBound(gershgorin, -1.0, seed);
        r.lo -= 0.02 * std::max(r.hi - r.lo, 0.0);
    }
    return r;
}

double SpectrumProbe::interpolate(double x, const Vec& xs, const Vec& ys) {
    if (x <= xs[0]) return ys[0];
    if (x >= xs[xs.size() - 1]) return ys[ys.size() - 1];
    const double* hi = std::upper_bound(xs.data(), xs.data() + xs.size(), x);
    const Index j = hi - xs.data();
    const double x0 = xs[j - 1], x1 = xs[j];
    if (x1 <= x0) return ys[j];
    return ys[j - 1] + (ys[j] - ys[j - 1]) * (x - x0) / (x1 - x0);
}

std::vector<double> SpectrumProbe::equalCountBoundaries(double hi, int p, std::uint64_t seed) const {
    const Index n = n_;
    const int nvec = 6, m = 300;
    DeterministicRandom rng({seed, 777});
    std::vector<std::pair<double, double>> pts;
    for (int v = 0; v < nvec; ++v) {
        Vec r(n);
        for (Index i = 0; i < n; ++i) r[i] = rng.sign();
        const Tridiagonal t = lanczos(1.0, r, m);
        Eigen::SelfAdjointEigenSolver<Mat> es;
        es.computeFromTridiagonal(t.alpha, t.beta);
        for (Index k = 0; k < t.alpha.size(); ++k) {
            const double c0 = es.eigenvectors()(0, k);
            pts.emplace_back(es.eigenvalues()[k], c0 * c0 * t.norm * t.norm / static_cast<double>(n) / nvec);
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
    for (Index j = 1; j < k; ++j) bd.push_back(interpolate(static_cast<double>(j) / k * total, F, th));
    bd.push_back(hi > 0 ? hi * 1.0001 : hi + 1e-9);
    return bd;
}

}  // namespace gsp::detail
