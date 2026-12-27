//
// Graph pyramid (Shuman, Faraji, Vandergheynst), following gspbox.  At every level:
//     1. the signal is low-pass filtered (GraphFilter),
//     2. the nodes where the eigenvector of the largest eigenvalue is non-negative are kept (about half),
//     3. the graph is reduced (KronReduction, then Sparsifier),
//     4. the signal is predicted back from the kept nodes, and the prediction error is stored.
// synthesis() is exact: it adds the errors back to the same predictions.
//
// n = number of nodes, E = number of edges of a level, m = number of signals.
// Memory O(sum over levels of n + E + fill-in of the factorization), plus O(n m) per level for the coefficients.
// The fill-in of the Kron reduction may make a coarse graph dense before it is sparsified.
//

#ifndef LIBGSP_REDUCTION_GRAPHPYRAMID_H
#define LIBGSP_REDUCTION_GRAPHPYRAMID_H
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include <Eigen/Eigenvalues>
#include <Eigen/SparseCholesky>

#include <Spectra/MatOp/SparseSymMatProd.h>
#include <Spectra/SymEigsSolver.h>

#include "libgsp/filters/GraphFilter.h"
#include "libgsp/reduction/KronReduction.h"
#include "libgsp/reduction/Sparsifier.h"
#include "libgsp/utils/SymmetricSparse.h"
#include "libgsp/utils/Types.h"

namespace gsp {

/// The graphs are built on first use (and again after a setter).  Not thread safe until then.
class GraphPyramid {
public:
    struct Coefficients {
        gsp::densematrix coarse;               ///< the signal on the coarsest graph
        std::vector<gsp::densematrix> errors;  ///< prediction errors, errors[0] on the finest graph
    };

    /// l: a laplacian with non-negative edge weights, dense or sparse.
    template <class Derived>
    GraphPyramid(const Eigen::EigenBase<Derived>& l, int levels) : laplacian_(gsp::detail::symmetricSparse(l.derived())), depth_(levels) {
        if (levels < 1) throw std::invalid_argument("GraphPyramid: at least one level is needed.");
    }

    /// Low-pass kernel h(lambda, lmax, lmin).  Default: 1 / (2 lambda + 1).
    GraphPyramid& setFilter(gsp::filters::FilterBank::value_type kernel) {
        bank_ = {std::move(kernel)};
        built_.clear();
        return *this;
    }

    /// Order of the Chebyshev approximation of the filter.
    GraphPyramid& setOrder(int order) {
        if (order < 1) throw std::invalid_argument("GraphPyramid: order must be at least 1.");
        order_ = order;
        built_.clear();
        return *this;
    }

    /// The prediction on the eliminated nodes solves (L + regularization I) x = 0.  0 gives harmonic interpolation,
    /// which needs a kept node in every connected component.
    GraphPyramid& setRegularization(double regularization) {
        if (!(regularization >= 0.0)) throw std::invalid_argument("GraphPyramid: regularization must be non-negative.");
        regularization_ = regularization;
        built_.clear();
        return *this;
    }

    /// Whether the reduced graphs are sparsified (default: yes).
    GraphPyramid& setSparsify(bool sparsify) {
        sparsify_ = sparsify;
        built_.clear();
        return *this;
    }

    GraphPyramid& setSeed(std::uint64_t seed) {
        seed_ = seed;
        built_.clear();
        return *this;
    }

    int levels() const { return depth_; }

    /// Laplacian of a level: 0 is the input, levels() the coarsest.
    const gsp::sparsematrix& laplacian(int level) const {
        build();
        if (level < 0 || level > depth_) throw std::out_of_range("GraphPyramid: level out of range.");
        return level == 0 ? laplacian_ : built_[level - 1].reduced;
    }

    /// The nodes of level that are kept in level + 1.
    const std::vector<Eigen::Index>& keptNodes(int level) const {
        build();
        if (level < 0 || level >= depth_) throw std::out_of_range("GraphPyramid: level out of range.");
        return built_[level].kept;
    }

    /// x has one row per node and one column per signal.
    Coefficients analysis(const gsp::densematrix& x) const {
        build();
        if (x.rows() != laplacian_.rows()) throw std::invalid_argument("GraphPyramid: x must have one row per node.");

        Coefficients out;
        gsp::densematrix current = x;
        for (const Level& level : built_) {
            const gsp::densematrix filtered = level.filter->analysis(current)[0];
            gsp::densematrix coarse(static_cast<Eigen::Index>(level.kept.size()), x.cols());
            for (Eigen::Index r = 0; r < coarse.rows(); ++r) coarse.row(r) = filtered.row(level.kept[r]);
            out.errors.push_back(current - predict(level, coarse));
            current = std::move(coarse);
        }
        out.coarse = std::move(current);
        return out;
    }

    gsp::densematrix synthesis(const Coefficients& coefficients) const {
        build();
        if (static_cast<int>(coefficients.errors.size()) != depth_)
            throw std::invalid_argument("GraphPyramid: one error signal per level is needed.");

        gsp::densematrix current = coefficients.coarse;
        for (int i = depth_ - 1; i >= 0; --i) {
            const Level& level = built_[i];
            const gsp::densematrix& error = coefficients.errors[i];
            if (current.rows() != static_cast<Eigen::Index>(level.kept.size()) || error.cols() != current.cols() ||
                error.rows() != static_cast<Eigen::Index>(level.kept.size() + level.eliminated.size()))
                throw std::invalid_argument("GraphPyramid: the coefficients do not fit this pyramid.");
            current = predict(level, current) + error;
        }
        return current;
    }

private:
    using ColumnSparse = gsp::sparsematrix_col;

    struct Level {
        std::vector<Eigen::Index> kept, eliminated;
        ColumnSparse coupling;  // eliminated x kept block of L
        std::shared_ptr<Eigen::SimplicialLDLT<ColumnSparse>> solver;  // of (L + regularization I), eliminated block
        std::shared_ptr<gsp::filters::GraphFilter> filter;
        gsp::sparsematrix reduced;
    };

    static gsp::densematrix predict(const Level& level, const gsp::densematrix& coarse) {
        gsp::densematrix out(static_cast<Eigen::Index>(level.kept.size() + level.eliminated.size()), coarse.cols());
        for (Eigen::Index r = 0; r < coarse.rows(); ++r) out.row(level.kept[r]) = coarse.row(r);
        if (!level.eliminated.empty()) {
            const gsp::densematrix rhs = -(level.coupling * coarse);
            const gsp::densematrix solved = level.solver->solve(rhs);
            for (Eigen::Index r = 0; r < solved.rows(); ++r) out.row(level.eliminated[r]) = solved.row(r);
        }
        return out;
    }

    /// Eigenvector of the largest eigenvalue, with a non-negative first entry.
    static Eigen::VectorXd largestEigenvector(const gsp::sparsematrix& l) {
        const Eigen::Index n = l.rows();
        Eigen::VectorXd v;
        if (n <= 32) {
            const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> dense{Eigen::MatrixXd(l)};
            v = dense.eigenvectors().col(n - 1);
        } else {
            const ColumnSparse columns = l;
            Spectra::SparseSymMatProd<double> product(columns);
            Spectra::SymEigsSolver<Spectra::SparseSymMatProd<double>> solver(product, 1, 20);
            solver.init();
            solver.compute(Spectra::SortRule::LargestAlge, 1000, 1e-8);
            if (solver.info() != Spectra::CompInfo::Successful)
                throw std::runtime_error("GraphPyramid: the largest eigenvector did not converge.");
            v = solver.eigenvectors().col(0);
        }
        if (v(0) < 0.0) v = -v;
        return v;
    }

    void build() const {
        if (!built_.empty()) return;
        std::vector<Level> levels;
        gsp::sparsematrix l = laplacian_;
        const double epsilon = std::min(10.0 / std::sqrt(static_cast<double>(laplacian_.rows())), 0.3);
        for (int i = 0; i < depth_; ++i) {
            const Eigen::Index n = l.rows();
            if (n < 2) throw std::invalid_argument("GraphPyramid: too many levels for this graph.");

            Level level;
            const Eigen::VectorXd v = largestEigenvector(l);
            std::vector<Eigen::Index> position(static_cast<std::size_t>(n));
            std::vector<char> keep(static_cast<std::size_t>(n));
            for (Eigen::Index j = 0; j < n; ++j) {
                keep[j] = v(j) >= 0.0;
                auto& block = keep[j] ? level.kept : level.eliminated;
                position[j] = static_cast<Eigen::Index>(block.size());
                block.push_back(j);
            }
            if (level.kept.empty() || level.eliminated.empty())
                throw std::runtime_error("GraphPyramid: the graph cannot be downsampled further; use fewer levels.");

            std::vector<Eigen::Triplet<double>> ee, ek;
            for (const Eigen::Index j : level.eliminated) {
                for (gsp::sparsematrix::InnerIterator it(l, j); it; ++it)
                    (keep[it.col()] ? ek : ee).emplace_back(position[j], position[it.col()], it.value());
                ee.emplace_back(position[j], position[j], regularization_);
            }
            const auto ne = static_cast<Eigen::Index>(level.eliminated.size());
            ColumnSparse block(ne, ne);
            block.setFromTriplets(ee.begin(), ee.end());
            level.coupling.resize(ne, static_cast<Eigen::Index>(level.kept.size()));
            level.coupling.setFromTriplets(ek.begin(), ek.end());
            level.solver = std::make_shared<Eigen::SimplicialLDLT<ColumnSparse>>(block);
            if (level.solver->info() != Eigen::Success || !(level.solver->vectorD().array() > 1e-12).all())
                throw std::runtime_error("GraphPyramid: the prediction system is singular; use a positive regularization.");

            level.filter = std::make_shared<gsp::filters::GraphFilter>(l, bank_, order_);
            level.reduced = gsp::KronReduction(l).apply(level.kept);
            const auto k = static_cast<double>(level.kept.size());
            if (sparsify_ && level.kept.size() > 2)
                level.reduced = gsp::Sparsifier(level.reduced)
                                    .setEpsilon(std::min(std::max(epsilon, 2.0 / std::sqrt(k)), 0.99))
                                    .setSeed(seed_ + static_cast<std::uint64_t>(i))
                                    .apply();
            l = level.reduced;
            levels.push_back(std::move(level));
        }
        built_ = std::move(levels);
    }

    gsp::sparsematrix laplacian_;
    int depth_;
    gsp::filters::FilterBank bank_{[](double x, double, double) { return 1.0 / (2.0 * x + 1.0); }};
    int order_ = 30;
    double regularization_ = 0.005;
    bool sparsify_ = true;
    std::uint64_t seed_ = 0;
    mutable std::vector<Level> built_;
};

}  // namespace gsp

#endif  // LIBGSP_REDUCTION_GRAPHPYRAMID_H
