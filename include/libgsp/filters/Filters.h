//
// Filters: the shape of h(lambda), independent of any graph.  They are applied by GraphFilter.
//
// A bank holds K kernels (MexicanHat: one per scale) and no graph data: memory O(K).
// lambda is an eigenvalue of the matrix the filter is applied to, lmax the largest one.
// Heat and Tikhonov assume lambda >= 0 (a laplacian).  On a matrix with negative eigenvalues (weights) heat grows,
// and tikhonov has a pole at lambda = -1 / gamma.
//

#ifndef LIBGSP_FILTERS_FILTERS_H
#define LIBGSP_FILTERS_FILTERS_H
#pragma once

// gsp::filters follows gsp::graphs: the main parameters go to the constructor, the secondary ones are setters.
// A generator converts to a FilterBank by itself; build() is only needed to hold the bank in an `auto` variable.
//
//   gsp::filters::GraphFilter f(l, gsp::filters::Meyer(5));
//   gsp::filters::FilterBank h = gsp::filters::Heat(0.5).setNormalized(true);
//
// A kernel is h(lambda, lmax, lmin): [lmin, lmax] holds the spectrum of the matrix (lmin = 0 for a laplacian).

#include <algorithm>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <utility>
#include <vector>

#include <Eigen/Core>

namespace gsp::filters {

/// One spectral kernel h(lambda, lmax, lmin).
using FilterKernel = std::function<double(double lambda, double lmax, double lmin)>;

/// One or more kernels.
using FilterBank = std::vector<FilterKernel>;

// ---- base class ----

class FilterGenerator {
public:
    virtual ~FilterGenerator() = default;

    [[nodiscard]] FilterBank build() const { return kernels(); }
    operator FilterBank() const { return build(); }

    /// h_i(lambdas(r)) in row r, column i: ready to plot.
    Eigen::MatrixXd response(const Eigen::VectorXd& lambdas, double lmax, double lmin = 0.0) const {
        const FilterBank bank = build();
        Eigen::MatrixXd out(lambdas.size(), static_cast<Eigen::Index>(bank.size()));
        for (Eigen::Index r = 0; r < lambdas.size(); ++r)
            for (std::size_t i = 0; i < bank.size(); ++i) out(r, static_cast<Eigen::Index>(i)) = bank[i](lambdas(r), lmax, lmin);
        return out;
    }

protected:
    FilterGenerator() = default;
    [[nodiscard]] virtual FilterBank kernels() const = 0;
};

// ---- filters ----

/// exp(-tau * lambda); normalized: exp(-tau * lambda / lmax).
class Heat : public FilterGenerator {
public:
    explicit Heat(double tau) : tau_(tau) {
        if (!(tau >= 0.0)) throw std::invalid_argument("Heat: tau must be non-negative.");
    }

    Heat& setNormalized(bool normalized) {
        normalized_ = normalized;
        return *this;
    }

protected:
    [[nodiscard]] FilterBank kernels() const override {
        return {[tau = tau_, normalized = normalized_](double l, double lmax, double) {
            return std::exp(-tau * (normalized && lmax > 0.0 ? l / lmax : l));
        }};
    }

private:
    double tau_;
    bool normalized_ = false;
};

/// One band-pass kernel t * lambda * exp(-t * lambda) per scale t.
class MexicanHat : public FilterGenerator {
public:
    explicit MexicanHat(std::vector<double> scales) : scales_(std::move(scales)) {
        if (scales_.empty()) throw std::invalid_argument("MexicanHat: at least one scale is needed.");
        for (const double t : scales_)
            if (!(t > 0.0)) throw std::invalid_argument("MexicanHat: scales must be positive.");
    }

protected:
    [[nodiscard]] FilterBank kernels() const override {
        FilterBank out;
        for (const double t : scales_)
            out.emplace_back([t](double l, double, double) { return t * l * std::exp(-t * l); });
        return out;
    }

private:
    std::vector<double> scales_;
};

/// 1 / (1 + gamma * lambda): the solution of min ||x - y||^2 + gamma * y^T L y.
class Tikhonov : public FilterGenerator {
public:
    explicit Tikhonov(double gamma) : gamma_(gamma) {
        if (!(gamma >= 0.0)) throw std::invalid_argument("Tikhonov: gamma must be non-negative.");
    }

protected:
    [[nodiscard]] FilterBank kernels() const override {
        return {[gamma = gamma_](double l, double, double) { return 1.0 / (1.0 + gamma * l); }};
    }

private:
    double gamma_;
};

// ---- tight frames ----
// sum_i h_i(lambda)^2 = 1 on [lmin, lmax] (Meyer assumes lmin = 0), so synthesis() inverts analysis(), up to the Chebyshev approximation error.

/// `bands` itersine windows with centers equally spaced on [lmin, lmax], each overlapping its neighbours.
class Itersine : public FilterGenerator {
public:
    explicit Itersine(int bands) : bands_(bands) {
        if (bands < 2) throw std::invalid_argument("Itersine: at least two bands are needed.");
    }

protected:
    [[nodiscard]] FilterBank kernels() const override {
        FilterBank out;
        for (int i = 0; i < bands_; ++i)
            out.emplace_back([i, bands = bands_](double l, double lmax, double lmin) {
                if (lmax <= lmin) return i == 0 ? 1.0 : 0.0;
                const double pi = std::acos(-1.0);
                const double u = std::abs((l - lmin) / (lmax - lmin) * (bands - 1) - i);  // distance to the center, in spacings
                if (u >= 1.0) return 0.0;
                const double c = std::cos(0.5 * pi * u);
                return std::sin(0.5 * pi * c * c);
            });
        return out;
    }

private:
    int bands_;
};

/// Meyer wavelets with dyadic scales: kernel 0 is the low-pass, the others are band-passes, the last one reaches lmax.
class Meyer : public FilterGenerator {
public:
    explicit Meyer(int bands) : bands_(bands) {
        if (bands < 2) throw std::invalid_argument("Meyer: at least two bands are needed.");
    }

protected:
    [[nodiscard]] FilterBank kernels() const override {
        // Meyer low-pass: 1 up to t, 0 from 2t
        const auto lowpass = [](double l, double t) {
            if (l <= t) return 1.0;
            if (l >= 2.0 * t) return 0.0;
            const double v = l / t - 1.0;
            const double nu = v * v * v * v * (35.0 - 84.0 * v + 70.0 * v * v - 20.0 * v * v * v);
            return std::cos(0.5 * std::acos(-1.0) * nu);
        };

        FilterBank out;
        for (int i = 0; i < bands_; ++i)
            out.emplace_back([i, bands = bands_, lowpass](double l, double lmax, double) {
                if (lmax <= 0.0) return i == 0 ? 1.0 : 0.0;
                // squared low-pass number j, with its cutoff at lmax / 2^(bands - 1 - j); the last one passes everything
                const auto energy = [&](int j) {
                    if (j < 0) return 0.0;
                    if (j >= bands - 1) return 1.0;
                    const double h = lowpass(l, std::ldexp(lmax, -(bands - 1 - j)));
                    return h * h;
                };
                return std::sqrt(std::max(0.0, energy(i) - energy(i - 1)));
            });
        return out;
    }

private:
    int bands_;
};

/// `bands` translates of one raised cosine, spread over [0, lmax] (GSPBox design_half_cosine).
class HalfCosine : public FilterGenerator {
public:
    explicit HalfCosine(int bands) : bands_(bands) {
        if (bands < 3) throw std::invalid_argument("HalfCosine: at least three bands are needed.");
    }

protected:
    [[nodiscard]] FilterBank kernels() const override {
        FilterBank out;
        for (int i = 0; i < bands_; ++i)
            out.emplace_back([i, bands = bands_](double l, double lmax, double) {
                if (lmax <= 0.0) return i == 0 ? 1.0 : 0.0;
                const double width = lmax * 3.0 / (bands - 2);
                const double x = l - width / 3.0 * (i - 2);
                if (x < 0.0 || x > width) return 0.0;
                return 0.5 + 0.5 * std::cos(2.0 * std::acos(-1.0) * (x / width - 0.5));
            });
        return out;
    }

private:
    int bands_;
};

/// Smooth low-pass window: a step from 1 at 0 down to 0 at bmax * lmax, `a` sets its steepness (GSPBox design_expwin).
class Expwin : public FilterGenerator {
public:
    explicit Expwin(double bmax = 0.2, double a = 1.0) : bmax_(bmax), a_(a) {
        if (!(bmax > 0.0 && a > 0.0)) throw std::invalid_argument("Expwin: bmax and a must be positive.");
    }

protected:
    [[nodiscard]] FilterBank kernels() const override {
        return {[bmax = bmax_, a = a_](double l, double lmax, double) {
            const double x = 1.0 - (lmax > 0.0 ? l / (bmax * lmax) : 0.0);
            const auto f = [a](double t) { return t > 0.0 ? std::exp(-a / t) : 0.0; };
            return f(x) / (f(x) + f(1.0 - x));
        }};
    }

private:
    double bmax_;
    double a_;
};

/// Two-band tight frame: the Simoncelli low-pass and its complement.
class Simoncelli : public FilterGenerator {
public:
    explicit Simoncelli(double a = 2.0 / 3.0) : a_(a) {
        if (!(a > 0.0 && a < 1.0)) throw std::invalid_argument("Simoncelli: a out of range.");
    }

protected:
    [[nodiscard]] FilterBank kernels() const override {
        const auto low = [a = a_](double l, double lmax) {
            const double v = lmax > 0.0 ? 2.0 * l / lmax : 0.0;
            if (v < a) return 1.0;
            if (v >= 2.0 * a) return 0.0;
            return std::cos(0.5 * std::acos(-1.0) * std::log2(v / a));
        };
        return {[low](double l, double lmax, double) { return low(l, lmax); },
                [low](double l, double lmax, double) {
                    const double h = low(l, lmax);
                    return std::sqrt(std::max(0.0, 1.0 - h * h));
                }};
    }

private:
    double a_;
};

/// Two-band tight frame: the Papadakis low-pass and its complement.
class Papadakis : public FilterGenerator {
public:
    explicit Papadakis(double a = 0.75) : a_(a) {
        if (!(a > 0.0 && a < 1.2)) throw std::invalid_argument("Papadakis: a out of range.");
    }

protected:
    [[nodiscard]] FilterBank kernels() const override {
        const auto low = [a = a_](double l, double lmax) {
            const double v = lmax > 0.0 ? 2.0 * l / lmax : 0.0;
            if (v < a) return 1.0;
            if (v >= 5.0 * a / 3.0) return 0.0;
            return std::sqrt(std::max(0.0, 0.5 * (1.0 - std::sin(1.5 * std::acos(-1.0) / a * v))));
        };
        return {[low](double l, double lmax, double) { return low(l, lmax); },
                [low](double l, double lmax, double) {
                    const double h = low(l, lmax);
                    return std::sqrt(std::max(0.0, 1.0 - h * h));
                }};
    }

private:
    double a_;
};

}  // namespace gsp::filters

#endif  // LIBGSP_FILTERS_FILTERS_H
