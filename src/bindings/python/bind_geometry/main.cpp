// libgsp.geometry: functions of N x 3 points (no numpy needed).
#include <array>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/vector.h>

#include "buffers.hpp"

#include "libgsp/VertexGraph.h"
#include "libgsp/geometry/BoundingBox.h"
#include "libgsp/geometry/ConvexHull.h"
#include "libgsp/geometry/Delaunay.h"

namespace nb = nanobind;
using namespace nb::literals;
namespace geo = gsp::geometry;
using gsp_py::is_seq;
using gsp_py::mat_view;
using gsp_py::matrix_of;
using gsp_py::seq_item;
using gsp_py::seq_size;

namespace {

// N x 3 points: a float64 buffer, or a list (tuple) of Coord or of rows of three numbers.
geo::PointMat pointsOf(nb::handle h) {
    const char* wrong = "points are an N x 3 float64 buffer, or a list of Coord or of (x, y, z)";
    mat_view<double> view;
    if (nb::try_cast(h, view, false)) {
        if (view.shape(1) != 3) throw std::invalid_argument(wrong);
        return matrix_of<double>(view);
    }
    if (!is_seq(h)) throw nb::type_error(wrong);
    geo::PointMat p(static_cast<Eigen::Index>(seq_size(h)), 3);
    for (std::size_t i = 0; i < seq_size(h); ++i) {
        const nb::handle item = seq_item(h, i);
        const auto row = static_cast<Eigen::Index>(i);
        gsp::Coord c;
        std::array<double, 3> xyz{};
        if (nb::try_cast(item, c))
            p.row(row) << c.x(), c.y(), c.z();
        else if (nb::try_cast(item, xyz))
            p.row(row) << xyz[0], xyz[1], xyz[2];
        else
            throw nb::type_error(wrong);
    }
    return p;
}

template <class Function>
void defPoints(nb::module_& m, const char* name, Function function, const char* doc) {
    m.def(name, [function](nb::handle points) { return function(pointsOf(points)); }, "points"_a, doc);
}

}  // namespace

NB_MODULE(NB_MODULE_NAME, m) {
    nb::class_<geo::ConvexHull>(m, "ConvexHull")
        .def_ro("dimension", &geo::ConvexHull::dimension, "-1 none, 0 point, 1 segment, 2 polygon, 3 polyhedron")
        .def_ro("vertices", &geo::ConvexHull::vertices, "counter-clockwise for a polygon, else increasing")
        .def_ro("faces", &geo::ConvexHull::faces, "outward triangles (dimension 3)")
        .def_ro("length", &geo::ConvexHull::length, "segment length or polygon perimeter")
        .def_ro("area", &geo::ConvexHull::area, "polygon area or surface area")
        .def_ro("volume", &geo::ConvexHull::volume);
    nb::class_<geo::BoundingBox>(m, "BoundingBox")
        .def_prop_ro("min", [](const geo::BoundingBox& b) { return std::array<double, 3>{b.min.x(), b.min.y(), b.min.z()}; })
        .def_prop_ro("max", [](const geo::BoundingBox& b) { return std::array<double, 3>{b.max.x(), b.max.y(), b.max.z()}; })
        .def_prop_ro("size", [](const geo::BoundingBox& b) { const auto s = b.size(); return std::array<double, 3>{s.x(), s.y(), s.z()}; })
        .def_prop_ro("center", [](const geo::BoundingBox& b) { const auto c = b.center(); return std::array<double, 3>{c.x(), c.y(), c.z()}; });
    nb::class_<geo::Delaunay>(m, "Delaunay")
        .def_ro("triangles", &geo::Delaunay::triangles)
        .def_ro("edges", &geo::Delaunay::edges);

    defPoints(m, "convex_hull", [](const geo::PointMat& p) { return geo::convexHull(p); }, "2D or 3D convex hull");
    defPoints(m, "bounding_box", [](const geo::PointMat& p) { return geo::boundingBox(p); }, "axis-aligned box");
    defPoints(m, "delaunay", [](const geo::PointMat& p) { return geo::delaunay(p); }, "2D Delaunay triangulation");
}
