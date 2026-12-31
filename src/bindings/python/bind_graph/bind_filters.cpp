// gsp::filters in Python: the filter shapes and GraphFilter (libgsp/filters.py names them).
#include <nanobind/nanobind.h>
#include <nanobind/eigen/dense.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/vector.h>

#include "libgsp/Signal.h"
#include "libgsp/operators/VertexFrequency.h"
#include "libgsp/filters/GraphFilter.h"

#include "buffers.hpp"
#include "graph_kinds.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace {
using gsp_py::mat_view;
using gsp_py::vec_view;
namespace filters = gsp::filters;

// h(lambda) written in Python, or a shape of libgsp.filters
filters::FilterBank bank_of(nb::handle kernel) {
    if (nb::isinstance<filters::FilterGenerator>(kernel)) return nb::cast<const filters::FilterGenerator&>(kernel).build();
    if (PyCallable_Check(kernel.ptr())) {
        nb::object h = nb::borrow(kernel);
        return {[h](double l, double, double) { return nb::cast<double>(h(l)); }};
    }
    filters::FilterBank bank;
    if (!gsp_py::is_seq(kernel)) throw nb::type_error("a kernel is a shape of libgsp.filters, a function h(lambda), or a list of them");
    for (std::size_t i = 0; i < gsp_py::seq_size(kernel); ++i)
        for (auto& h : bank_of(gsp_py::seq_item(kernel, i))) bank.push_back(std::move(h));
    return bank;
}

// the symmetric matrix of the filter: a SparseArray or a scipy.sparse matrix, or a dense float64 matrix
gsp::sparsematrix matrix_of(nb::handle s) {
    connective::sparse_input<double, int> sparse;
    if (nb::try_cast(s, sparse, false)) {
        using Rows = connective::sparse_kind<gsp_py::EigenSparseTraits<Eigen::RowMajor, int>, double>;
        using Cols = connective::sparse_kind<gsp_py::EigenSparseTraits<Eigen::ColMajor, int>, double>;
        if (sparse.format == "csr") return gsp::sparsematrix(Rows::make_view(sparse));
        return gsp::sparsematrix(Cols::make_view(sparse));
    }
    mat_view<double> dense;
    if (nb::try_cast(s, dense, false)) return gsp_py::matrix_of<double>(dense).sparseView();
    throw nb::type_error("the matrix of a filter is a float64 SparseArray (g.laplacian()) or a dense float64 matrix");
}

// A signal as it was given, so that the result can have the same form: a Signal, or 1-D, or 2-D (one signal per column)
struct Input {
    gsp::densematrix x;
    bool is_signal = false, is_vector = false;
};

Input input_of(nb::handle value) {
    if (nb::isinstance<gsp::Signal<double>>(value))
        return {gsp::densematrix(nb::cast<const gsp::Signal<double>&>(value).signal()), true, true};
    vec_view<double> vec;
    if (nb::try_cast(value, vec, false)) return {gsp::densematrix(gsp_py::vector_of<double>(vec)), false, true};
    mat_view<double> mat;
    if (nb::try_cast(value, mat, false)) return {gsp::densematrix(gsp_py::matrix_of<double>(mat)), false, false};
    if (gsp_py::is_seq(value)) return {gsp::densematrix(gsp_py::vector_of_list<double>(value)), false, true};
    throw nb::type_error("a signal is a SignalDouble, a float64 vector or matrix, or a list of numbers");
}

nb::object output_of(gsp::densematrix y, const Input& like) {
    if (like.is_signal) return nb::cast(gsp::Signal<double>(Eigen::VectorXd(y.col(0))));
    if (like.is_vector) return gsp_py::to_array(Eigen::VectorXd(y.col(0)));
    return gsp_py::to_array(std::move(y));
}

std::vector<gsp::densematrix> bands_of(const nb::list& bands, Input& like) {
    std::vector<gsp::densematrix> out;
    for (nb::handle band : bands) {
        like = input_of(band);
        out.push_back(like.x);
    }
    return out;
}
}  // namespace

void bind_filters(nb::module_& m) {
    nb::class_<filters::FilterGenerator>(m, "FilterShape", "The shape of h(lambda), independent of any graph.")
        .def("response", [](const filters::FilterGenerator& f, const std::vector<double>& lambdas, double lmax, double lmin) {
            const Eigen::VectorXd l = Eigen::Map<const Eigen::VectorXd>(lambdas.data(), static_cast<Eigen::Index>(lambdas.size()));
            return gsp_py::to_array(gsp::densematrix(f.response(l, lmax, lmin)));
        }, "lambdas"_a, "lmax"_a, "lmin"_a = 0.0, "h_i(lambdas[r]) in row r, column i.");

    nb::class_<filters::Heat, filters::FilterGenerator>(m, "Heat", "exp(-tau * lambda)")
        .def("__init__", [](filters::Heat* self, double tau, bool normalized) {
            new (self) filters::Heat(tau);
            self->setNormalized(normalized);
        }, "tau"_a, "normalized"_a = false);
    nb::class_<filters::Tikhonov, filters::FilterGenerator>(m, "Tikhonov", "1 / (1 + gamma * lambda)")
        .def(nb::init<double>(), "gamma"_a);
    nb::class_<filters::MexicanHat, filters::FilterGenerator>(m, "MexicanHat", "t * lambda * exp(-t * lambda) for every scale t")
        .def(nb::init<std::vector<double>>(), "scales"_a);
    nb::class_<filters::Itersine, filters::FilterGenerator>(m, "Itersine", "A tight frame of itersine windows.")
        .def(nb::init<int>(), "bands"_a);
    nb::class_<filters::Meyer, filters::FilterGenerator>(m, "Meyer", "Meyer wavelets with dyadic scales.")
        .def(nb::init<int>(), "bands"_a);

    nb::class_<filters::HalfCosine, filters::FilterGenerator>(m, "HalfCosine", "Translated raised cosines.")
        .def(nb::init<int>(), "bands"_a);
    nb::class_<filters::Expwin, filters::FilterGenerator>(m, "Expwin", "Smooth low-pass window.")
        .def(nb::init<double, double>(), "bmax"_a = 0.2, "a"_a = 1.0);
    nb::class_<filters::Simoncelli, filters::FilterGenerator>(m, "Simoncelli", "Two-band Simoncelli tight frame.")
        .def(nb::init<double>(), "a"_a = 2.0 / 3.0);
    nb::class_<filters::Papadakis, filters::FilterGenerator>(m, "Papadakis", "Two-band Papadakis tight frame.")
        .def(nb::init<double>(), "a"_a = 0.75);

    nb::class_<filters::GraphFilter>(m, "GraphFilter", "h(S) x for a symmetric matrix S, by Chebyshev approximation.")
        .def("__init__", [](filters::GraphFilter* self, nb::handle s, nb::handle kernel, int order, std::optional<double> lmax,
                            double lmin) {
            const gsp::sparsematrix matrix = matrix_of(s);
            const filters::FilterBank bank = bank_of(kernel);
            if (lmax) new (self) filters::GraphFilter(matrix, bank, order, *lmax, lmin);
            else new (self) filters::GraphFilter(matrix, bank, order);
        }, "matrix"_a, "kernel"_a, "order"_a = 30, "lmax"_a = nb::none(), "lmin"_a = 0.0)
        .def("__call__", [](const filters::GraphFilter& f, nb::handle x) {
            if (f.numKernels() != 1) throw std::invalid_argument("this filter has several kernels: use analysis(x)");
            const Input in = input_of(x);
            return output_of(f.analysis(in.x)[0], in);
        }, "x"_a)
        .def("analysis", [](const filters::GraphFilter& f, nb::handle x) {
            const Input in = input_of(x);
            nb::list out;
            for (auto& y : f.analysis(in.x)) out.append(output_of(std::move(y), in));
            return out;
        }, "x"_a)
        .def("synthesis", [](const filters::GraphFilter& f, const nb::list& bands) {
            Input like;
            const auto y = bands_of(bands, like);
            return output_of(f.synthesis(y), like);
        }, "bands"_a)
        .def("inverse", [](const filters::GraphFilter& f, const nb::list& bands, double tolerance, int max_iterations) {
            Input like;
            const auto y = bands_of(bands, like);
            return output_of(f.inverse(y, tolerance, max_iterations), like);
        }, "bands"_a, "tolerance"_a = 1e-8, "max_iterations"_a = 1000)
        .def("frame_bounds", [](const filters::GraphFilter& f, int samples) {
            const auto b = f.frameBounds(samples);
            return nb::make_tuple(b.lower, b.upper);
        }, "samples"_a = 1000)
        .def("set_order", [](filters::GraphFilter& f, int order) -> filters::GraphFilter& { return f.setOrder(order); },
             "order"_a, nb::rv_policy::reference)
        .def("set_spectrum", [](filters::GraphFilter& f, double lmax, double lmin) -> filters::GraphFilter& {
            return f.setSpectrum(lmax, lmin);
        }, "lmax"_a, "lmin"_a = 0.0, nb::rv_policy::reference)
        .def_prop_ro("order", &filters::GraphFilter::order)
        .def_prop_ro("lmax", &filters::GraphFilter::lmax)
        .def_prop_ro("lmin", &filters::GraphFilter::lmin)
        .def_prop_ro("num_kernels", &filters::GraphFilter::numKernels);
    m.def("localize", [](const filters::GraphFilter& f, const std::vector<int>& nodes) {
        nb::list out;
        for (auto& y : gsp::localize(f, nodes)) out.append(gsp_py::to_array(std::move(y)));
        return out;
    }, "filter"_a, "nodes"_a, "Every kernel centered at every node: one (num_nodes x len(nodes)) array per kernel.");
}
