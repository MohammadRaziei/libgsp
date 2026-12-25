#ifndef LIBGSP_SPECTRAL_TWINREDUCTION_H
#define LIBGSP_SPECTRAL_TWINREDUCTION_H
#pragma once

#include "libgsp/utils/Export.h"
#include <cstdint>
#include <memory>
#include <numeric>
#include <vector>

#include "libgsp/spectral/detail/SpectralTransform.h"

namespace gsp::detail {

/// Exact reduction by twin vertices.  u and v are twins when M_uu == M_vv and M_uw == M_vw for every w other than u, v.
/// Then e_u - e_v is an eigenvector with eigenvalue M_uu - M_uv.  Twins come in classes (false twins: M_uv = 0, e.g. two
/// leaves of one vertex; true twins: M_uv != 0, e.g. vertices of a clique with the same outside neighbours); a class of k
/// vertices gives k-1 exact eigenvectors (the zero-sum vectors on the class), and the remaining spectrum is that of the
/// quotient Q^T M Q, where Q has one column 1/sqrt(k) * indicator(class) per class.  Twin eigenvalues of huge
/// multiplicity are what iterative methods hate: this removes them in O(nnz).
///
/// It is a decorator: it transforms the twin vectors itself and hands the class coordinates to the transform of the
/// quotient matrix (setInner).  x_hat is [ twin vectors | inner x_hat ].
class GSP_API TwinReduction : public SpectralTransform {
public:
    using SpRow = gsp::sparsematrix;

    /// Finds the twin classes of the symmetric matrix `M`.
    explicit TwinReduction(const SpRow& M);

    /// Is there at least one pair of twins?  If not, the reduction is the identity and need not be used.
    bool any() const { return vectors_ > 0; }
    /// Number of classes with at least two vertices.
    Index classes() const { return tw_.classesWithTwins; }
    /// Number of exact eigenvectors the twins give (sum of class size - 1).
    Index vectors() const { return vectors_; }

    /// The quotient Q^T M Q (the size of the matrix handed to the inner transform is quotientSize()).
    SpRow quotient(const SpRow& M) const;
    Index quotientSize() const { return m_; }

    /// The transform of the quotient matrix.
    void setInner(std::unique_ptr<SpectralTransform> inner) { inner_ = std::move(inner); }

    Index size() const override { return n_; }
    Index coefficientCount() override { return vectors_ + inner_->coefficientCount(); }
    Mat forward(const Mat& X) override;
    Mat backward(const Mat& Xhat) override;
    const Vec& theta() override;
    BasisReport basisReport() const override;

private:
    struct Classes {
        Index m = 0;                  // number of classes (= size of the quotient)
        std::vector<int> cls;         // vertex -> class
        std::vector<Index> start;     // class -> first slot in `members` (size m + 1)
        std::vector<int> members;     // vertices of each class, ascending
        std::vector<double> lambda;   // class -> eigenvalue of its twin vectors (meaningful if size >= 2)
        std::vector<double> invsq;    // class -> 1/sqrt(size)
        Index vectors = 0;            // sum over classes of (size - 1)
        Index classesWithTwins = 0;
        Index size(Index c) const { return start[c + 1] - start[c]; }
    };

    struct UnionFind {
        std::vector<int> p;
        explicit UnionFind(Index n) : p(static_cast<size_t>(n)) { std::iota(p.begin(), p.end(), 0); }
        int find(int x) {
            while (p[x] != x) x = p[x] = p[p[x]];
            return x;
        }
        void unite(int a, int b) {
            a = find(a);
            b = find(b);
            if (a == b) return;
            if (a < b) p[b] = a;
            else p[a] = b;
        }
    };

    static Classes analyze(const SpRow& M);
    static std::uint64_t mix64(std::uint64_t x);
    static std::uint64_t bitsOf(double v);
    static std::uint64_t entryHash(Index col, double v);
    static double diagOf(const SpRow& M, Index u);
    static double coeff(const SpRow& M, Index u, Index v);
    /// Are the off-diagonal nonzeros of rows u and v equal, ignoring columns skipA and skipB (and each row's own diagonal)?
    static bool sameOffDiag(const SpRow& M, Index u, Index v, Index skipA, Index skipB);

    Index n_;
    Classes tw_;
    Index m_ = 0;
    Index vectors_ = 0;
    std::unique_ptr<SpectralTransform> inner_;
    Vec theta_;
    bool thetaReady_ = false;
};

}  // namespace gsp::detail

#endif  // LIBGSP_SPECTRAL_TWINREDUCTION_H
