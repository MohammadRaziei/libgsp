// learn_graph(): gsp::GraphLearner as one function of libgsp.graph (libgsp/learning.py names it).

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include "buffers.hpp"
#include "libgsp/learning/GraphLearner.h"
#include "libgsp/learning/Tcer.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace {

gsp::EdgeGraph learn(const Eigen::MatrixXd& points, int k, int knn, double threshold, int max_iterations, double tolerance, double l2_a) {
    gsp::GraphLearner learner;
    learner.setK(k).setKnn(knn).setThreshold(threshold).setMaxIterations(max_iterations).setTolerance(tolerance).setL2Degrees(l2_a);
    nb::gil_scoped_release release;
    return learner.learn(points);
}

Eigen::MatrixXd matrix_from(const nb::object& x) {  // a float64 buffer (numpy, a basis of spectral) or lists
    gsp_py::mat_view<double> view;
    return nb::try_cast(x, view) ? gsp_py::matrix_of(view) : gsp_py::matrix_of_lists<double>(x);
}

}  // namespace

void bind_learning(nb::module_& m) {
    const char* doc = "Learn a graph whose nodes are the rows of `points` (log-degrees model). k: aimed neighbours per node; "
                      "l2_a > 0: l2-degrees model with this a instead (k unused); "
                      "knn > 0: only learn on the kNN graph, which is what large data needs.";
    // ponytail: returns the graph only; return LearnGraphInfo too when someone needs theta or the iteration count.
    m.def("learn_graph", [](const gsp_py::mat_view<double>& points, int k, int knn, double threshold, int max_iterations, double tolerance, double l2_a) {
        return learn(gsp_py::matrix_of(points), k, knn, threshold, max_iterations, tolerance, l2_a);
    }, "points"_a, "k"_a = 5, "knn"_a = 0, "threshold"_a = 1e-4, "max_iterations"_a = 1000, "tolerance"_a = 1e-5, "l2_a"_a = 0.0, doc);
    m.def("learn_graph", [](const nb::object& points, int k, int knn, double threshold, int max_iterations, double tolerance, double l2_a) {
        return learn(gsp_py::matrix_of_lists<double>(points), k, knn, threshold, max_iterations, tolerance, l2_a);
    }, "points"_a, "k"_a = 5, "knn"_a = 0, "threshold"_a = 1e-4, "max_iterations"_a = 1000, "tolerance"_a = 1e-5, "l2_a"_a = 0.0, doc);
    // before the basis overload, which takes any object
    m.def("tcer", [](gsp::GraphFourierTransform& transform, const nb::object& x, bool sort) {
        const Eigen::MatrixXd X = matrix_from(x);
        nb::gil_scoped_release release;
        return gsp::learning::tcer(transform, X, sort);
    }, "transform"_a, "x"_a, "sort"_a = false, "tcer of an exact, complete graph Fourier transform; no dense basis is formed.");
    m.def("tcer", [](const nb::object& basis, const nb::object& x, bool sort) {
        const Eigen::MatrixXd U = matrix_from(basis), X = matrix_from(x);
        nb::gil_scoped_release release;
        return gsp::learning::tcer(U, X, sort);
    }, "basis"_a, "x"_a, "sort"_a = false,
          "Total cumulative energy residual of a graph Fourier basis on signals x (one per column): 0 is as good as the SVD.");
}
