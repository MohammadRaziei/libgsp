#pragma once

// The kinds of the signal functions of Python (connective): the two signals, and the list of their values (None for a value that the
// mask takes out). The vectors and matrices the signals give back are the Arrays of graph_kinds.hpp: no numpy, a view of a copy.

#include <nanobind/nanobind.h>

#include <optional>
#include <connective/dispatch.hpp>
#include <connective/nanobind.hpp>
#include <vector>

#include "graph_kinds.hpp"
#include "libgsp/Signal.h"

template <>
struct connective::nanobind_backend::kind<gsp::Signal<float>> : connective::class_kind<gsp::Signal<float>> {};
template <>
struct connective::nanobind_backend::kind<gsp::Signal<double>> : connective::class_kind<gsp::Signal<double>> {};

namespace gsp_py {
inline constexpr connective::kinds<gsp::Signal<float>, gsp::Signal<double>> signal_kinds{};
}

// the values of a signal as a list: a number, or None where the mask takes the value out
template <class T>
struct connective::nanobind_backend::kind<std::vector<std::optional<T>>> {
    using new_ret = nanobind::list;
    static constexpr auto new_policy = nanobind::rv_policy::automatic;
    static new_ret wrap(std::vector<std::optional<T>>&& values) {
        nanobind::list out;
        for (const auto& v : values) out.append(v ? nanobind::cast(*v) : nanobind::none());
        return out;
    }
};
