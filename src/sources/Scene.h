// Private: the view-independent 3D scene of a graph axis, shared by the SVG and WebGL renderers.
// The projection and drawing rules here are mirrored in src/templates/gsp.js.
#pragma once
#include <array>
#include <string>
#include <vector>

#include "libgsp/plotting/Render.h"

namespace gsp::scene {

using Vec3 = std::array<double, 3>;

// True when all points lie in one plane; `n` is then its unit normal (largest component positive).
bool planeNormal(const std::vector<Vec3>& pts, Vec3& n);

// An axis without grid and frame holds only graphs: draw it as a scene.
inline bool isScene(const AxisModel& m) { return !m.spec.grid && !m.spec.frame; }

std::string json(const AxisModel& model);          // input of gsp.js
// Legend entries as a JSON array, one per non-empty layer: {"i":layer,"label":...,"color":...}
std::string legendJson(const AxisModel& model, bool scene);
std::string svgBody(const AxisModel& model);       // static SVG elements in an 800x500 viewBox
std::string legendSvg(const AxisModel& model);     // the legend as SVG elements; empty when switched off

}  // namespace gsp::scene
