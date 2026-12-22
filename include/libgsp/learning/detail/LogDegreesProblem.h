#ifndef LIBGSP_LEARNING_DETAIL_LOGDEGREESPROBLEM_H
#define LIBGSP_LEARNING_DETAIL_LOGDEGREESPROBLEM_H

#pragma once

// The log-degrees graph-learning model (Kalofolias, "How to learn a graph from smooth signals"):
//
//     min_w   2 z'w          + f: linear cost, w >= 0 (and w <= max_w)
//           - alpha sum_i log((S w)_i)             g(K w): log barrier on the degrees, K = S
//           + beta ||w||^2 [+ c ||w - w0||^2]       h: smooth quadratic (+ prior)
//
// over the edge weights w (see EdgeTopology). The class only knows the MODEL: its gradient and proximal
// operators. The algorithm lives in PrimalDualSolver. A new model (for example the l2-degrees one)
// is a new class with the same interface:
//
//     using Scalar; using Terms;
//     Eigen::Index edges() const;  Eigen::Index nodes() const;
//     Scalar lipschitzH() const;   Scalar normK() const;
//     void gradH(w, out) const;    void proxF(y, gamma, out) const;   void proxGStar(y, gamma, out) const;
//     void applyK(w, out) const;   void applyKt(v, out) const;
//     Terms evaluate(w, Kw) const;

#include "libgsp/EdgeTopology.h"

#include <Eigen/Dense>

#include <cmath>
#include <limits>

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
    using Vector = gsp::EdgeTopology::Vector<Scalar>;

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
    LogDegreesProblem(const gsp::EdgeTopology& edges, const Vector& cost, Scalar alpha, Scalar beta,
                      Scalar max_weight, const Vector* prior, Scalar prior_c)
        : edges_(edges), z_(cost), alpha_(alpha), beta_(beta), max_w_(max_weight),
          w0_(prior), c_(prior != nullptr ? prior_c : Scalar(0)), norm_k_(edges.operatorNormBound()) {}

    Eigen::Index edges() const { return edges_.size(); }
    Eigen::Index nodes() const { return edges_.nodes(); }

    // Lipschitz constant of grad h and (an upper bound of) ||K||, used to choose the step.
    Scalar lipschitzH() const { return 2 * (beta_ + c_); }
    Scalar normK() const { return static_cast<Scalar>(norm_k_); }

    void applyK(const Vector& w, Vector& out) const { edges_.degrees(w, out); }
    void applyKt(const Vector& v, Vector& out) const { edges_.spread(v, out); }

    // grad h(w) = 2 ((beta + c) w - c w0)
    void gradH(const Vector& w, Vector& out) const {
        if (w0_ != nullptr) out = 2 * ((beta_ + c_) * w - c_ * (*w0_));
        else                out = (2 * beta_) * w;
    }

    // prox_{gamma f}(y) = min(max_w, max(0, y - 2 gamma z))
    void proxF(const Vector& y, Scalar gamma, Vector& out) const {
        out = (y - (2 * gamma) * z_).cwiseMax(Scalar(0)).cwiseMin(max_w_);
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
    const gsp::EdgeTopology& edges_;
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
