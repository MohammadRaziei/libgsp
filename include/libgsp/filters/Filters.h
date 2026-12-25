//
// Filters: the shape of h(lambda), independent of any graph.  They are applied by ChebyshevOperator.
//
// A filter holds K kernels (MexicanHat: one per scale) and no graph data: memory O(K).
// lambda is an eigenvalue of the matrix the filter is applied to, lmax the largest one.
// Heat and Tikhonov assume lambda >= 0 (a laplacian).  On a matrix with negative eigenvalues (weights) heat grows,
// and tikhonov has a pole at lambda = -1 / gamma.
//

#ifndef LIBGSP_FILTERS_FILTERS_H
#define LIBGSP_FILTERS_FILTERS_H
#pragma once

// gsp::filters follows gsp::graphs: the main parameters go to the constructor, the secondary ones are setters,
// and build() creates the filter.
//
//   auto h = gsp::filters::Heat(0.5).setNormalized(true).build();
//   auto w = gsp::filters::MexicanHat({1.0, 4.0}).build();

#include <cmath>
#include <functional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace gsp::filters {

/// A user-defined spectral kernel h(lambda).
using Kernel = std::function<double(double)>;

/// A bank of one or more kernels.  lmax is passed at evaluation time, for the kernels that depend on it.
class Filter {
public:
    using Response = std::function<double(double lambda, double lmax)>;

    explicit Filter(std::vector<Response> responses) : responses_(std::move(responses)) {
        if (responses_.empty()) throw std::invalid_argument("Filter: at least one kernel is needed.");
    }

    explicit Filter(const Kernel& kernel)
        : Filter(std::vector<Response>{[kernel](double l, double) { return kernel(l); }}) {}

    std::size_t size() const { return responses_.size(); }
    double response(std::size_t i, double lambda, double lmax) const { return responses_.at(i)(lambda, lmax); }

private:
    std::vector<Response> responses_;
};

// ---- base class ----

class FilterGenerator {
public:
    virtual ~FilterGenerator() = default;
    [[nodiscard]] Filter build() const { return Filter(responses()); }

protected:
    FilterGenerator() = default;
    [[nodiscard]] virtual std::vector<Filter::Response> responses() const = 0;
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
    [[nodiscard]] std::vector<Filter::Response> responses() const override {
        return {[tau = tau_, normalized = normalized_](double l, double lmax) {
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
    [[nodiscard]] std::vector<Filter::Response> responses() const override {
        std::vector<Filter::Response> out;
        for (const double t : scales_)
            out.emplace_back([t](double l, double) { return t * l * std::exp(-t * l); });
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
    [[nodiscard]] std::vector<Filter::Response> responses() const override {
        return {[gamma = gamma_](double l, double) { return 1.0 / (1.0 + gamma * l); }};
    }

private:
    double gamma_;
};

}  // namespace gsp::filters

#endif  // LIBGSP_FILTERS_FILTERS_H
