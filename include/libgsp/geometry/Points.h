// Shared by the geometry headers. Points are the rows of an N x 3 matrix (2D points have z = 0).
#ifndef LIBGSP_GEOMETRY_POINTS_H
#define LIBGSP_GEOMETRY_POINTS_H
#pragma once

#include <cstdint>
#include <stdexcept>
#include <vector>

#include <Eigen/Geometry>

namespace gsp::geometry {

using PointMat = Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>;

namespace detail {

inline std::vector<Eigen::Vector3d> toPoints(const Eigen::Ref<const PointMat>& points) {
    if (!points.allFinite()) throw std::invalid_argument("geometry: coordinates must be finite");
    std::vector<Eigen::Vector3d> out(static_cast<std::size_t>(points.rows()));
    for (Eigen::Index i = 0; i < points.rows(); ++i) out[i] = points.row(i).transpose();
    return out;
}

/// Orthonormal axes of the plane with this unit normal. The normal is flipped toward +z (then +y, +x), so that
/// "counter-clockwise" means the same for every input, and x, y are the world axes for points with constant z.
inline void planeAxes(Eigen::Vector3d normal, Eigen::Vector3d& x, Eigen::Vector3d& y) {
    for (int axis = 2; axis >= 0; --axis) {
        if (std::abs(normal[axis]) > 1e-9) {
            if (normal[axis] < 0) normal = -normal;
            break;
        }
    }
    x = Eigen::Vector3d::UnitX() - normal.x() * normal;
    if (x.norm() < 1e-6) x = Eigen::Vector3d::UnitY() - normal.y() * normal;
    x.normalize();
    y = normal.cross(x);
}

}  // namespace detail
}  // namespace gsp::geometry

#endif  // LIBGSP_GEOMETRY_POINTS_H
