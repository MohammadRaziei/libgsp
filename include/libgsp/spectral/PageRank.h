//
// Created by mohammad on 1/13/26.
//

#ifndef LIBGSP_PAGERANK_H
#define LIBGSP_PAGERANK_H

#include <Eigen/LU>
#include <stdexcept>
#include <algorithm>
#include <vector>
#include <limits>

#include <Spectra/GenEigsSolver.h>

#include "libgsp/Graph.h"
#include "libgsp/utils/Matrix.h"

#include "libgsp/utils/Logging.h"

namespace gsp {

// PageRank of the random walk on the graph: with probability p it follows an edge of the current node (in proportion
// to the weights), otherwise -- and always from a node without outgoing edges -- it jumps to any node.  The result
// sums to 1.  The jump is applied implicitly, so a sparse matrix stays sparse.
template <class Matrix>
class PageRankBase {
public:
    using Vector = gsp::types::densevector_m<Matrix>;
    using Scalar = typename Matrix::Scalar;

    explicit PageRankBase(const Graph<Matrix>& graph, double p) : PageRankBase(graph, p, "PageRankBase") {}
    virtual ~PageRankBase() = default;

    [[nodiscard]] std::string method() const { return method_; }

    // Solves (I - p M) x = v with a dense factorisation: exact, O(n^3); for small graphs.
    virtual Vector run() {
        using Dense = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>;
        const Eigen::Index n = matrix_.rows();
        if (n == 0) return Vector(0);
        Dense g = Dense(matrix_) * static_cast<Scalar>(p_);
        for (Eigen::Index j = 0; j < n; ++j)
            if (dangling_[j]) g.col(j).setConstant(static_cast<Scalar>(p_ / n));
        g.array() += static_cast<Scalar>((1.0 - p_) / n);
        // (G - I) x = 0 with sum(x) = 1: the last equation is replaced by the sum
        g.diagonal().array() -= Scalar(1);
        g.row(n - 1).setOnes();
        Dense rhs = Dense::Zero(n, 1);
        rhs(n - 1, 0) = Scalar(1);
        const Dense x = g.fullPivLu().solve(rhs);
        return Vector(x.col(0));
    }

protected:
    explicit PageRankBase(const Graph<Matrix>& graph, double p, std::string method) :
            matrix_(graph.asymmetricNormalizedWeight()), num_nodes_(graph.numNodes()),
            method_(method), logger_(gsp::logging::getLogger(method)), p_(p) {
        if (!(p >= 0.0 && p <= 1.0)) throw std::invalid_argument("PageRank: p must be in [0, 1]");
        // M(i, j) = probability of the step j -> i; a column of zeros is a node without outgoing edges
        gsp::matrix::transposeInplace(matrix_);
        dangling_.assign(num_nodes_, 1);
        const Vector ones = Vector::Ones(num_nodes_);
        const Vector sums = matrix_.transpose() * ones;
        for (uint32_t j = 0; j < num_nodes_; ++j) dangling_[j] = !(sums[j] > Scalar(0));
    }

    // y = G x for a vector x that sums to 1.
    [[nodiscard]] Vector step(const Vector& x) const {
        double lost = 0.0;
        for (uint32_t j = 0; j < num_nodes_; ++j)
            if (dangling_[j]) lost += static_cast<double>(x[j]);
        Vector y = matrix_ * x;
        y *= static_cast<Scalar>(p_);
        y.array() += static_cast<Scalar>((p_ * lost + (1.0 - p_)) / num_nodes_);
        y /= y.sum();
        return y;
    }

    Matrix matrix_;
    std::vector<char> dangling_;
    uint32_t num_nodes_;
    std::string method_;
    gsp::logging::Logger logger_;
    double p_ = 0.85;
};

template <class Matrix>
class PageRankPowerMethod : public PageRankBase<Matrix> {
public:
    using Vector = typename PageRankBase<Matrix>::Vector;
    using Scalar = typename PageRankBase<Matrix>::Scalar;

    explicit PageRankPowerMethod(const Graph<Matrix>& graph, double p=0.85) : PageRankBase<Matrix>(graph, p, "PageRankPowerMethod") {
    }
    Vector run() override {
        Vector x = Vector::Constant(this->num_nodes_, static_cast<Scalar>(1.0 / std::max<uint32_t>(this->num_nodes_, 1)));
        error = INFINITY;
        iter_count = 0;

        while (this->num_nodes_ > 0 && error > eps && iter_count < max_number_iter) {
            ++iter_count;
            const Vector y = this->step(x);
            error = (y - x).template lpNorm<1>();
            x = y;
        }
        GSP_LOG(this->logger_, debug) << "stop after " << iter_count << " iteration with error: " << error;

        return x;
    }
    double eps = 1e-10;
    // (p = 1 on a bipartite graph never settles, hence the limit)
    uint32_t max_number_iter = 10000;

    double error = INFINITY;
    uint32_t iter_count = 0;
};

// The same matrix G, applied implicitly, given to Spectra's Arnoldi iteration.
template <typename Matrix>
class PageRankSpectra : public PageRankBase<Matrix> {
public:
    using Vector = typename PageRankBase<Matrix>::Vector;

    class Operator {
    public:
        using Scalar = typename Matrix::Scalar;
        explicit Operator(const PageRankSpectra* owner) : owner_(owner) {}
        [[nodiscard]] Eigen::Index rows() const { return owner_->num_nodes_; }
        [[nodiscard]] Eigen::Index cols() const { return owner_->num_nodes_; }
        void perform_op(const Scalar* in, Scalar* out) const { owner_->apply(in, out); }

    private:
        const PageRankSpectra* owner_;
    };

    explicit PageRankSpectra(const Graph<Matrix>& graph, double p, int ncv) :
            PageRankBase<Matrix>(graph, p, "PageRankSpectra"), ncv_(ncv) {}

    explicit PageRankSpectra(const Graph<Matrix>& graph, double p=0.85) : PageRankSpectra(graph, p, 20) {}

    Vector run() override {
        const int n = static_cast<int>(this->num_nodes_);
        if (n < 4) return PageRankBase<Matrix>::run();  // too small for Arnoldi
        Operator op(this);
        Spectra::GenEigsSolver<Operator> solver(op, 1, std::min(std::max(ncv_, 3), n));
        solver.init();
        solver.compute(Spectra::SortRule::LargestReal, 1000, 1e-12);
        if (solver.info() != Spectra::CompInfo::Successful) return Vector();
        Vector x = solver.eigenvectors().col(0).real();
        x /= x.sum();  // also fixes the sign
        return x;
    }

private:
    // G x for any x (Arnoldi vectors do not sum to 1)
    void apply(const typename Matrix::Scalar* in, typename Matrix::Scalar* out) const {
        using Scalar = typename Matrix::Scalar;
        const Eigen::Map<const Vector> x(in, this->num_nodes_);
        double lost = 0.0;
        for (uint32_t j = 0; j < this->num_nodes_; ++j)
            if (this->dangling_[j]) lost += static_cast<double>(x[j]);
        Eigen::Map<Vector> y(out, this->num_nodes_);
        y = this->matrix_ * x;
        y *= static_cast<Scalar>(this->p_);
        y.array() += static_cast<Scalar>((this->p_ * lost + (1.0 - this->p_) * static_cast<double>(x.sum())) / this->num_nodes_);
    }

    int ncv_;
};


enum class PageRankMethod {
    Base=0,
    PowerMethod,
    Spectra,
};
template <class Matrix>
class PageRank {
public:
    explicit PageRank(const Graph<Matrix>& graph, double p=0.85, PageRankMethod method = PageRankMethod::PowerMethod) {
        switch (method) {
            case PageRankMethod::Base:
                page_rank_method_ = std::make_shared<PageRankBase<Matrix>>(graph, p);
                break;
            case PageRankMethod::PowerMethod:
                page_rank_method_ = std::make_shared<PageRankPowerMethod<Matrix>>(graph, p);
                break;
            case PageRankMethod::Spectra:
                page_rank_method_ = std::make_shared<PageRankSpectra<Matrix>>(graph, p);
                break;
        }
    }
    gsp::types::densevector_m<Matrix> run() {
        return page_rank_method_->run();
    }

    [[nodiscard]] std::string method() const { return page_rank_method_->method(); }

private:
    std::shared_ptr<PageRankBase<Matrix>> page_rank_method_;
};
}

#endif //LIBGSP_PAGERANK_H
