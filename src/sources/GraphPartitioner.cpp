#include "libgsp/spectral/detail/GraphPartitioner.h"

#include <cmath>

namespace gsp::detail {

double GraphPartitioner::cutFraction(const SpRow& M, const Partition& p) {
    double cut = 0.0, total = 0.0;
    for (Index i = 0; i < M.outerSize(); ++i)
        for (SpRow::InnerIterator it(M, i); it; ++it) {
            if (it.col() == i) continue;
            const double w = std::abs(it.value());
            total += w;
            if (p.label[static_cast<size_t>(i)] != p.label[static_cast<size_t>(it.col())]) cut += w;
        }
    return total > 0.0 ? cut / total : 0.0;
}

}  // namespace gsp::detail
