// learn_graph(): gsp::GraphLearner as one function of libgsp.graph (libgsp/learning.py names it).

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include "buffers.hpp"
#include "libgsp/learning/GraphLearner.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace {

gsp::EdgeGraph learn(const Eigen::MatrixXd& points, int k, int knn, double threshold, int max_iterations, double tolerance) {
    gsp::GraphLearner learner;
    learner.setK(k).setKnn(knn).setThreshold(threshold).setMaxIterations(max_iterations).setTolerance(tolerance);
    nb::gil_scoped_release release;
    return learner.learn(points);
}

}  // namespace

void bind_learning(nb::module_& m) {
    const char* doc = "Learn a graph whose nodes are the rows of `points` (log-degrees model). k: aimed neighbours per node; "
                      "knn > 0: only learn on the kNN graph, which is what large data needs.";
    // ponytail: returns the graph only; return LearnGraphInfo too when someone needs theta or the iteration count.
    m.def("learn_graph", [](const gsp_py::mat_view<double>& points, int k, int knn, double threshold, int max_iterations, double tolerance) {
        return learn(gsp_py::matrix_of(points), k, knn, threshold, max_iterations, tolerance);
    }, "points"_a, "k"_a = 5, "knn"_a = 0, "threshold"_a = 0.0, "max_iterations"_a = 1000, "tolerance"_a = 1e-5, doc);
    m.def("learn_graph", [](const nb::object& points, int k, int knn, double threshold, int max_iterations, double tolerance) {
        return learn(gsp_py::matrix_of_lists<double>(points), k, knn, threshold, max_iterations, tolerance);
    }, "points"_a, "k"_a = 5, "knn"_a = 0, "threshold"_a = 0.0, "max_iterations"_a = 1000, "tolerance"_a = 1e-5, doc);
}
