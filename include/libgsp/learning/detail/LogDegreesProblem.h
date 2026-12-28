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
//     const EdgeSet& edgeSet() const;
//     Scalar lipschitzH() const;   Scalar normK() const;
//     Scalar gradH(we, e) const;   Scalar proxF(ye, e, gamma) const;      // one edge at a time
//     void proxGStar(y, gamma, out) const;                                 // all nodes
//     Terms evaluate(w, Kw) const;

#include "libgsp/EdgeSet.h"

#include <Eigen/Dense>

#include <algorithm>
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
          w0_(prior), c_(prior != nullptr ? prior_c : Scalar(0)), norm_k_(edges.operatorNormBound()) {}

    const gsp::EdgeSet& edgeSet() const { return edges_; }

    // Lipschitz constant of grad h and (an upper bound of) ||K||, used to choose the step.
    Scalar lipschitzH() const { return 2 * (beta_ + c_); }
    Scalar normK() const { return static_cast<Scalar>(norm_k_); }

    // grad h(w) = 2 ((beta + c) w - c w0), at edge e
    Scalar gradH(Scalar we, Eigen::Index e) const {
        return w0_ != nullptr ? 2 * ((beta_ + c_) * we - c_ * (*w0_)[e]) : (2 * beta_) * we;
    }

    // prox_{gamma f}(y) = min(max_w, max(0, y - 2 gamma z)), at edge e
    Scalar proxF(Scalar ye, Eigen::Index e, Scalar gamma) const {
        return std::min(std::max(ye - (2 * gamma) * z_[e], Scalar(0)), max_w_);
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
