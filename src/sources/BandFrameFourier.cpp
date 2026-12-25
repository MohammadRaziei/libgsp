#include "libgsp/spectral/detail/BandFrameFourier.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "libgsp/utils/Constants.h"
#include "libgsp/utils/Parallel.h"
#include "libgsp/utils/Threads.h"

namespace gsp::detail {

double BandFrameFourier::ramp(double u) { return u * u * u * u * (35.0 - 84.0 * u + 70.0 * u * u - 20.0 * u * u * u); }

double BandFrameFourier::window(int b, int nb, double lo, double hi, double lam) {
    const double w = (hi - lo) / (nb - 1);
    auto c = [&](int i) { return lo + w * i; };
    double out = 0.0;
    if (b < nb - 1 && lam >= c(b)) out = std::cos(0.5 * constants::pi * ramp(std::clamp((lam - c(b)) / w, 0.0, 1.0)));
    if (b > 0 && lam >= c(b - 1) && lam < c(b)) out = std::sin(0.5 * constants::pi * ramp(std::clamp((lam - c(b - 1)) / w, 0.0, 1.0)));
    if (b == 0 && lam < c(0)) out = 1.0;
    if (b == nb - 1 && lam >= c(nb - 1)) out = 1.0;
    return out;
}

BandFrameFourier::Mat BandFrameFourier::coefficients(int nb, int m, double lo, double hi) {
    const Index N = static_cast<Index>(8) * m;
    Vec lam(N);
    for (Index k = 0; k < N; ++k) {
        const double th = (static_cast<double>(k) + 0.5) * constants::pi / static_cast<double>(N);
        lam[k] = 0.5 * (hi + lo) + 0.5 * (hi - lo) * std::cos(th);
    }
    Mat F(N, nb);
    for (int b = 0; b < nb; ++b)
        for (Index k = 0; k < N; ++k) F(k, b) = window(b, nb, lo, hi, lam[k]);
    Mat C = Mat::Zero(nb, m);
    Vec cs(N);
    for (int j = 0; j < m; ++j) {
        for (Index k = 0; k < N; ++k) cs[k] = std::cos(j * (static_cast<double>(k) + 0.5) * constants::pi / static_cast<double>(N));
        C.col(j) = (F.transpose() * cs) * (2.0 / static_cast<double>(N));
    }
    C.col(0) *= 0.5;
    return C;
}


double BandFrameFourier::frameDefect(const Mat& C) {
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
BandFrameFourier::BandFrameFourier(Index n, MatVec mv, double lo, double hi, double matvecNs, const FourierConfig& config, const FourierAlgorithmReport& known)
    : n_(n), mv_(std::move(mv)), lo_(lo - 1e-9), hi_(hi), matvecNs_(matvecNs), nb_(std::max(2, config.bandCount)), report_(known) {
    const int degree = config.bandDegree;
    const double tolerance = config.tolerance;
    if (degree > 0) {
        m_ = std::max(2, degree);
        C_ = coefficients(nb_, m_, lo_, hi_);
        defect_ = frameDefect(C_);
    } else {
        for (int cand = 6 * nb_;; cand = static_cast<int>(cand * 1.06) + 1) {
            if (cand > 4096) cand = 4096;
            C_ = coefficients(nb_, cand, lo_, hi_);
            defect_ = frameDefect(C_);
            m_ = cand;
            if (defect_ <= 0.7 * tolerance || cand >= 4096) break;
        }
    }
    report_.method = FourierMethod::Band;
    report_.band.degree = m_;
    report_.band.defect = defect_;
}

BasisReport BandFrameFourier::basisReport() const {
    BasisReport r;
    r.frame = true;  // a frame, not eigenpairs: complete by construction
    r.kept = n_;
    return r;
}

// Chebyshev recurrence applied to the columns of X; columns are independent (one per signal), and so are the bands
// that each term is accumulated into, so both loops go through parallel_for (which stays on the calling thread
// unless the work is big enough to pay for a thread).
BandFrameFourier::Mat BandFrameFourier::forward(const Mat& X) {
    const double c0 = 0.5 * (hi_ + lo_), h = 0.5 * (hi_ - lo_);
    Mat out(static_cast<Index>(nb_) * n_, X.cols());
    const double perColumnNs = static_cast<double>(m_) * (matvecNs_ + static_cast<double>(nb_) * static_cast<double>(n_));
    utils::parallel_for(static_cast<size_t>(X.cols()), perColumnNs, [&](size_t cb, size_t ce) {
        for (size_t c = cb; c < ce; ++c) {
            // row-major view of the output column itself: band b is contiguous and nothing is copied afterwards
            Eigen::Map<RowMat> Y(out.data() + static_cast<Index>(c) * out.rows(), nb_, n_);
            Y.setZero();
            Vec t0 = X.col(static_cast<Index>(c)), t1(n_), t2(n_), w(n_);
            mv_(t0, w);
            t1 = (w - c0 * t0) / h;
            for (int b = 0; b < nb_; ++b) Y.row(b) = C_(b, 0) * t0.transpose() + C_(b, 1) * t1.transpose();
            for (int j = 2; j < m_; ++j) {
                mv_(t1, w);
                t2 = (2.0 / h) * (w - c0 * t1) - t0;
                utils::parallel_for(static_cast<size_t>(nb_), static_cast<double>(n_) * 1.0, [&](size_t bb, size_t be) {
                    for (size_t b = bb; b < be; ++b) Y.row(static_cast<Index>(b)) += C_(static_cast<Index>(b), j) * t2.transpose();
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
BandFrameFourier::Mat BandFrameFourier::backward(const Mat& Xh) {
    const double c0 = 0.5 * (hi_ + lo_), h = 0.5 * (hi_ - lo_);
    if (Xh.rows() != static_cast<Index>(nb_) * n_)
        throw std::invalid_argument("SparseGraphFourier::backward: x_hat part has " + std::to_string(Xh.rows()) + " rows, expected bandCount*n = " +
                                    std::to_string(static_cast<Index>(nb_) * n_));
    Mat out = Mat::Zero(n_, Xh.cols());
    const double perBandNs = static_cast<double>(m_) * (matvecNs_ + 4.0 * static_cast<double>(n_));
    for (Index c = 0; c < Xh.cols(); ++c) {
        const Eigen::Map<const RowMat> Y(Xh.data() + c * Xh.rows(), nb_, n_);  // no copy
        const size_t pieces = std::max<size_t>(1, std::min<size_t>(static_cast<size_t>(nb_), utils::threads_for(perBandNs * nb_)));
        std::vector<Vec> part(pieces);
        utils::run_parallel(pieces, [&](size_t k) {
            const int b0 = static_cast<int>(static_cast<size_t>(nb_) * k / pieces), b1 = static_cast<int>(static_cast<size_t>(nb_) * (k + 1) / pieces);
            Vec acc = Vec::Zero(n_), t0(n_), t1(n_), t2(n_), w(n_);
            for (int b = b0; b < b1; ++b) {
                t0 = Y.row(b).transpose();
                mv_(t0, w);
                t1 = (w - c0 * t0) / h;
                acc += C_(b, 0) * t0 + C_(b, 1) * t1;
                for (int j = 2; j < m_; ++j) {  // t2 = 2 (A t1 - c0 t1) / h - t0; the three vectors rotate
                    mv_(t1, w);
                    t2 = (2.0 / h) * (w - c0 * t1) - t0;
                    acc += C_(b, j) * t2;
                    t0.swap(t1);
                    t1.swap(t2);
                }
            }
            part[k] = std::move(acc);
        });
        Vec xr = Vec::Zero(n_);
        for (const Vec& v : part) xr += v;
        out.col(c) = xr;
    }
    return out;
}

}  // namespace gsp::detail
