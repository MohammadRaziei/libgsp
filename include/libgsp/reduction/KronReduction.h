//
// Kron reduction: the Schur complement of a laplacian onto a subset of the nodes,
//     L_kk - L_ke L_ee^-1 L_ek          (k: kept nodes, e: eliminated nodes)
// The result is again a laplacian.  Unlike the induced subgraph it keeps the paths through the eliminated nodes.
//
// n = number of nodes, E = number of edges.  Memory and time depend on the fill-in: the neighbours of an eliminated
// region become fully connected, so the result can take O(k^2) even for E = O(n).
//

#ifndef LIBGSP_REDUCTION_KRONREDUCTION_H
#define LIBGSP_REDUCTION_KRONREDUCTION_H
#pragma once

#include <cmath>
#include <stdexcept>
#include <vector>

#include <Eigen/SparseCholesky>

#include "libgsp/utils/SymmetricSparse.h"
#include "libgsp/utils/Types.h"

namespace gsp {

class KronReduction {
public:
    /// l: a laplacian (symmetric positive semidefinite), dense or sparse.
    template <class Derived>
    explicit KronReduction(const Eigen::EigenBase<Derived>& l) : laplacian_(gsp::detail::symmetricSparse(l.derived())) {}

    /// The reduced laplacian; row r belongs to nodes[r].  The edge weights are its negated off-diagonal entries.
    /// Every connected component needs at least one kept node.
    gsp::sparsematrix apply(const std::vector<Eigen::Index>& nodes) const {
        using ColumnSparse = Eigen::SparseMatrix<double>;
        const Eigen::Index n = laplacian_.rows();
        const auto k = static_cast<Eigen::Index>(nodes.size());
        if (k == 0) throw std::invalid_argument("KronReduction: at least one node must be kept.");

        // position of every node inside its own block
        std::vector<Eigen::Index> position(static_cast<std::size_t>(n), 0);
        Eigen::VectorXd kept = Eigen::VectorXd::Zero(n);
        for (Eigen::Index r = 0; r < k; ++r) {
            const Eigen::Index i = nodes[r];
            if (i < 0 || i >= n) throw std::out_of_range("KronReduction: node index out of range.");
            if (kept(i) != 0.0) throw std::invalid_argument("KronReduction: repeated node.");
            kept(i) = 1.0;
            position[i] = r;
        }
        gsp::detail::requireObservedComponents(laplacian_, kept);

        Eigen::Index eliminated = 0;
        for (Eigen::Index i = 0; i < n; ++i)
            if (kept(i) == 0.0) position[i] = eliminated++;

        std::vector<Eigen::Triplet<double>> kk, ek, ee;
        for (Eigen::Index i = 0; i < n; ++i) {
            for (gsp::sparsematrix::InnerIterator it(laplacian_, i); it; ++it) {
                const Eigen::Index j = it.col();
                if (kept(i) != 0.0 && kept(j) != 0.0) kk.emplace_back(position[i], position[j], it.value());
                if (kept(i) == 0.0 && kept(j) != 0.0) ek.emplace_back(position[i], position[j], it.value());
                if (kept(i) == 0.0 && kept(j) == 0.0) ee.emplace_back(position[i], position[j], it.value());
            }
        }

        ColumnSparse reduced(k, k);
        reduced.setFromTriplets(kk.begin(), kk.end());
        if (eliminated > 0) {
            ColumnSparse l_ek(eliminated, k), l_ee(eliminated, eliminated);
            l_ek.setFromTriplets(ek.begin(), ek.end());
            l_ee.setFromTriplets(ee.begin(), ee.end());

            const Eigen::SimplicialLDLT<ColumnSparse> solver(l_ee);
            if (solver.info() != Eigen::Success) throw std::runtime_error("KronReduction: factorization failed.");
            const ColumnSparse solution = solver.solve(l_ek);
            const ColumnSparse correction = l_ek.transpose() * solution;
            reduced -= correction;
        }

        // remove the rounding asymmetry and the numerical zeros
        const ColumnSparse transposed = reduced.transpose();
        gsp::sparsematrix out = 0.5 * (reduced + transposed);
        const double threshold = 1e-12 * laplacian_.diagonal().cwiseAbs().maxCoeff();
        out.prune([threshold](Eigen::Index, Eigen::Index, double v) { return std::abs(v) > threshold; });
        return out;
    }

private:
    gsp::sparsematrix laplacian_;
};

}  // namespace gsp

#endif  // LIBGSP_REDUCTION_KRONREDUCTION_H
