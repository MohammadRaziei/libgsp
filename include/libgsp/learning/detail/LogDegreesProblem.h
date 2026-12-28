#ifndef LIBGSP_LEARNING_DETAIL_LOGDEGREESPROBLEM_H
#define LIBGSP_LEARNING_DETAIL_LOGDEGREESPROBLEM_H

#pragma once

// The log-degrees graph-learning model (Kalofolias, "How to learn a graph from smooth signals"):
//
//     min_w   2 z'w          + f: linear cost, w >= 0 (and w <= max_w)
//           - alpha sum_i log((S w)_i)             g(K w): log barrier on the degrees, K = S
//           + beta ||w||^2 [+ c ||w - w0||^2]       h: smooth quadratic (+ prior)
//
// over the edge weights w (see EdgeSet). The class only knows the MODEL: its gradient and proximal
// operators. The algorithm lives in PrimalDualSolver. A new model (for example the l2-degrees one)
// is a new class with the same interface:
//
//     using Scalar; using Terms;
//     Eigen::Index edges() const;  Eigen::Index nodes() const;
//     Scalar lipschitzH() const;   Scalar normK() const;
//     void gradH(w, out) const;    void proxF(y, gamma, out) const;   void proxGStar(y, gamma, out) const;
//     void applyK(w, out) const;   void applyKt(v, out) const;
//     Terms evaluate(w, Kw) const;

#include "libgsp/EdgeSet.h"
#include "libgsp/learning/detail/Segments.h"

#include <Eigen/Dense>

#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

namespace gsp {
namespace learning {
namespace detail {

// Element-wise proximal operator of -log(.) with step gamma: (x + sqrt(x^2 + 4 gamma)) / 2.
template <class Derived>
auto proxSumLog(const Eigen::ArrayBase<Derived>& x, typename Derived::Scalar gamma) {
    return ((x.square() + 4 * gamma).sqrt() + x) / 2;
}

template <class ScalarT>
class LogDegreesProblem {
public:
    using Scalar = ScalarT;
    using Vector = gsp::EdgeSet::Vector<Scalar>;

    // Objective terms at one iterate, as defined by GSPBox (info.f_eval, g_eval, h_eval, ...).
    struct Terms {
        double f = 0.0;
        double g = 0.0;
        double h = 0.0;
        double pos_violation = 0.0;
        double total() const { return f + g + h; }
    };

    // `cost` is z (cost of each edge); `prior` is w0 (nullptr: no prior) with weight `prior_c`.
    // The problem keeps references: the arguments must outlive it.
    LogDegreesProblem(const gsp::EdgeSet& edges, const Vector& cost, Scalar alpha, Scalar beta,
                      Scalar max_weight, const Vector* prior, Scalar prior_c)
        : edges_(edges), z_(cost), alpha_(alpha), beta_(beta), max_w_(max_weight),
          w0_(prior), c_(prior != nullptr ? prior_c : Scalar(0)), norm_k_(edges.operatorNormBound()) {
        if (gsp::utils::threads_for(static_cast<double>(edges.size())) > 1) buildRowStarts();
    }

    Eigen::Index edges() const { return edges_.size(); }
    Eigen::Index nodes() const { return edges_.nodes(); }

    // Lipschitz constant of grad h and (an upper bound of) ||K||, used to choose the step.
    Scalar lipschitzH() const { return 2 * (beta_ + c_); }
    Scalar normK() const { return static_cast<Scalar>(norm_k_); }

    // S w. Threads must not scatter into the same node, so each one owns a range of nodes [lo, hi) and walks the
    // edges in order, adding only into its own nodes: memory is still read front to back, and every node gets the
    // same additions in the same order as on one thread, so the result is bit for bit the same.
    void applyK(const Vector& w, Vector& out) const {
        if (row_start_.empty()) return edges_.degrees(w, out);
        const Eigen::Index n = nodes();
        out.setZero(n);
        const double ns_each = 2.0 * static_cast<double>(edges()) / static_cast<double>(n);
        forSegments(n, ns_each, [&](Eigen::Index lo, Eigen::Index len) {
            const Eigen::Index hi = lo + len;
            for (Eigen::Index i = 0; i < hi; ++i) {
                Eigen::Index e = row_start_[i];
                const Eigen::Index end = row_start_[i + 1];
                if (i >= lo) {                       // own row: its degree and the own columns in it
                    for (; e < end; ++e) {
                        out[i] += w[e];
                        if (edges_.col(e) < hi) out[edges_.col(e)] += w[e];
                    }
                    continue;
                }
                for (Eigen::Index last = end; e < last;) {   // earlier row: skip to the first column >= lo
                    const Eigen::Index mid = e + (last - e) / 2;
                    if (edges_.col(mid) < lo) e = mid + 1;
                    else last = mid;
                }
                for (; e < end && edges_.col(e) < hi; ++e) out[edges_.col(e)] += w[e];
            }
        });
    }
    // S' v (the problem rejects self-loops and directed sets: operatorNormBound)
    void applyKt(const Vector& v, Vector& out) const {
        out.resize(edges());
        forSegments(edges(), 1.0, [&](Eigen::Index begin, Eigen::Index len) {
            for (Eigen::Index e = begin; e < begin + len; ++e) out[e] = v[edges_.row(e)] + v[edges_.col(e)];
        });
    }

    // grad h(w) = 2 ((beta + c) w - c w0)
    void gradH(const Vector& w, Vector& out) const {
        out.resize(w.size());
        forSegments(w.size(), 0.3, [&](Eigen::Index b, Eigen::Index n) {
            if (w0_ != nullptr) out.segment(b, n) = 2 * ((beta_ + c_) * w.segment(b, n) - c_ * w0_->segment(b, n));
            else                out.segment(b, n) = (2 * beta_) * w.segment(b, n);
        });
    }

    // prox_{gamma f}(y) = min(max_w, max(0, y - 2 gamma z))
    void proxF(const Vector& y, Scalar gamma, Vector& out) const {
        out.resize(y.size());
        forSegments(y.size(), 0.5, [&](Eigen::Index b, Eigen::Index n) {
            out.segment(b, n) = (y.segment(b, n) - (2 * gamma) * z_.segment(b, n)).cwiseMax(Scalar(0)).cwiseMin(max_w_);
        });
    }

    // prox_{gamma g*}(y) from the Moreau identity, with g(d) = -alpha sum log(d):
    //     p = y - gamma alpha prox_{-log, 1/(gamma alpha)}(y / (gamma alpha))
    void proxGStar(const Vector& y, Scalar gamma, Vector& out) const {
        const Scalar a = gamma * alpha_;
        out = y.array() - a * proxSumLog((y.array() / a).eval(), 1 / a);
    }

    Terms evaluate(const Vector& w, const Vector& Kw) const {
        Terms t;
        t.f = 2.0 * static_cast<double>(z_.dot(w));
        for (Eigen::Index i = 0; i < Kw.size(); ++i) t.g -= static_cast<double>(alpha_) * std::log(static_cast<double>(Kw[i]));
        t.h = static_cast<double>(beta_) * static_cast<double>(w.squaredNorm());
        if (w0_ != nullptr) t.h += static_cast<double>(c_) * static_cast<double>((w - *w0_).squaredNorm());
        t.pos_violation = -static_cast<double>(w.cwiseMin(Scalar(0)).sum());
        return t;
    }

private:
    // row_start_[i]: the first edge (i, j). Built only when threads will be used.
    void buildRowStarts() {
        row_start_.assign(static_cast<std::size_t>(edges_.nodes()) + 1, 0);
        for (Eigen::Index e = 0; e < edges_.size(); ++e) ++row_start_[edges_.row(e) + 1];
        std::partial_sum(row_start_.begin(), row_start_.end(), row_start_.begin());
    }

    std::vector<Eigen::Index> row_start_;
    const gsp::EdgeSet& edges_;
    const Vector& z_;
    Scalar alpha_, beta_, max_w_;
    const Vector* w0_;
    Scalar c_;
    double norm_k_;
};

} // namespace detail
} // namespace learning
} // namespace gsp

#endif // LIBGSP_LEARNING_DETAIL_LOGDEGREESPROBLEM_H
