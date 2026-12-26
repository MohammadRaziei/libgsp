// Axis-aligned bounding box of a point set.
#ifndef LIBGSP_GEOMETRY_BOUNDINGBOX_H
#define LIBGSP_GEOMETRY_BOUNDINGBOX_H
#pragma once

#include "libgsp/geometry/Points.h"

namespace gsp::geometry {

struct BoundingBox {
    Eigen::Vector3d min, max;
    Eigen::Vector3d size() const { return max - min; }
    Eigen::Vector3d center() const { return 0.5 * (min + max); }
};

inline BoundingBox boundingBox(const Eigen::Ref<const PointMat>& points) {
    if (points.rows() == 0) throw std::invalid_argument("bounding box: no points");
    if (!points.allFinite()) throw std::invalid_argument("geometry: coordinates must be finite");
    return {points.colwise().minCoeff().transpose(), points.colwise().maxCoeff().transpose()};
}

}  // namespace gsp::geometry

#endif  // LIBGSP_GEOMETRY_BOUNDINGBOX_H
