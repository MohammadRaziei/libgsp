#ifndef LIBGSP_LEARNING_DETAIL_SEGMENTS_H
#define LIBGSP_LEARNING_DETAIL_SEGMENTS_H

#pragma once

#include "libgsp/utils/Parallel.h"

#include <Eigen/Core>

namespace gsp {
namespace learning {
namespace detail {

// fn(begin, length) over [0, n), on several threads when that pays. For element-wise work only: the result
// does not depend on the number of threads.
template <class Fn>
void forSegments(Eigen::Index n, double ns_each, Fn&& fn) {
    gsp::utils::parallel_for(static_cast<std::size_t>(n), ns_each, [&](std::size_t b, std::size_t e) {
        fn(static_cast<Eigen::Index>(b), static_cast<Eigen::Index>(e - b));
    });
}

} // namespace detail
} // namespace learning
} // namespace gsp

#endif // LIBGSP_LEARNING_DETAIL_SEGMENTS_H
