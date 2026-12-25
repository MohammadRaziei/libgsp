#ifndef LIBGSP_PLOTTING_CHANNEL_H
#define LIBGSP_PLOTTING_CHANNEL_H
#pragma once

// A Channel is data that drives a visual property of a plot (node size, node colour, ...):
// one value per item, how the values are scaled, and the range of the property.
//
//   plot.setNodeSize(rank);                                      // any vector: std::vector, Eigen
//   plot.setNodeSize(Channel(rank).range(3, 14));
//   plot.setNodeColor([&](std::uint32_t v) { return community[v]; });
//   plot.setNodeSize(Channel(degree).scale(ChannelScale::Linear));

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include <Eigen/Core>

#include "libgsp/Signal.h"

namespace gsp {

enum class ChannelScale { Linear, Sqrt, Log };

class Channel {
public:
    /// One value per item.
    template <class T, class = std::enable_if_t<std::is_arithmetic_v<T>>>
    Channel(const std::vector<T>& values) : values_(values.begin(), values.end()) {}

    /// Any Eigen vector (for example the result of PageRank).
    template <class Derived>
    Channel(const Eigen::MatrixBase<Derived>& values) {
        if (values.rows() != 1 && values.cols() != 1 && values.size() != 0) throw std::invalid_argument("Channel: the values must be a vector");
        values_.reserve(static_cast<std::size_t>(values.size()));
        for (Eigen::Index i = 0; i < values.size(); ++i) values_.push_back(static_cast<double>(values(i)));
    }

    /// A graph signal.
    template <class T>
    Channel(const Signal<T>& signal) {
        values_.reserve(signal.size());
        const auto values = signal.masked();
        for (std::uint32_t i = 0; i < signal.size(); ++i) values_.push_back(static_cast<double>(values.signal()(i)));
    }

    /// A function of the item index.
    template <class F,
              class = std::enable_if_t<std::is_invocable_r_v<double, F, std::uint32_t> &&
                                       !std::is_base_of_v<Eigen::EigenBase<std::decay_t<F>>, std::decay_t<F>>>,
              class = void>
    Channel(F f) : function_(std::move(f)) {}

    /// The range of the property the values are mapped to (node size: the radius in px).
    Channel& range(double low, double high) {
        if (!(low >= 0.0) || !(high >= low) || !std::isfinite(high)) throw std::invalid_argument("Channel::range: need 0 <= low <= high");
        range_ = std::pair(low, high);
        return *this;
    }
    Channel& scale(ChannelScale s) {
        scale_ = s;
        return *this;
    }

    /// The values of `n` items; throws if there are not exactly n finite values.
    [[nodiscard]] std::vector<double> values(std::size_t n) const {
        std::vector<double> out = values_;
        if (function_) {
            out.resize(n);
            for (std::size_t i = 0; i < n; ++i) out[i] = function_(static_cast<std::uint32_t>(i));
        }
        if (out.size() != n) throw std::invalid_argument("Channel: need one value per item");
        for (double v : out)
            if (!std::isfinite(v)) throw std::invalid_argument("Channel: the values must be finite");
        return out;
    }

    /// Where every value lies between the smallest (0) and the largest (1) after scaling; 0.5 when all are equal.
    [[nodiscard]] std::vector<double> positions(const std::vector<double>& values, ChannelScale fallback) const {
        const ChannelScale s = scale_.value_or(fallback);
        std::vector<double> out = values;
        for (double& v : out) {
            if (s == ChannelScale::Sqrt) {
                if (v < 0.0) throw std::invalid_argument("Channel: ChannelScale::Sqrt needs values >= 0 (use ChannelScale::Linear)");
                v = std::sqrt(v);
            } else if (s == ChannelScale::Log) {
                if (!(v > 0.0)) throw std::invalid_argument("Channel: ChannelScale::Log needs values > 0");
                v = std::log(v);
            }
        }
        if (out.empty()) return out;
        double low = out[0], high = out[0];
        for (double v : out) {
            low = v < low ? v : low;
            high = v > high ? v : high;
        }
        for (double& v : out) v = high > low ? (v - low) / (high - low) : 0.5;
        return out;
    }

    [[nodiscard]] std::pair<double, double> rangeOr(double low, double high) const { return range_.value_or(std::pair(low, high)); }

private:
    std::vector<double> values_;
    std::function<double(std::uint32_t)> function_;
    std::optional<std::pair<double, double>> range_;
    std::optional<ChannelScale> scale_;
};

}  // namespace gsp

#endif  // LIBGSP_PLOTTING_CHANNEL_H
