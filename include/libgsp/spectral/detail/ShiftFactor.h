#ifndef LIBGSP_SPECTRAL_SHIFTFACTOR_H
#define LIBGSP_SPECTRAL_SHIFTFACTOR_H
#pragma once

#include "libgsp/utils/Export.h"
#include <Eigen/Core>
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>

#include "libgsp/utils/Types.h"

namespace gsp::detail {

/// Sparse LDL^T of M - sigma I, used for (a) the inertia (Sylvester) and (b) shift-invert solves.
class Ldlt : public Eigen::SimplicialLDLT<gsp::sparsematrix_col, Eigen::Lower, Eigen::AMDOrdering<int>> {
public:
    /// strictly-lower nonzeros of L, known right after analyzePattern() (the symbolic phase only reserves the
    /// arrays: pages are touched by factorize())
    double symbolicStrictNnz() const { return static_cast<double>(this->m_matrix.outerIndexPtr()[this->m_matrix.cols()]); }
    Eigen::Index negativePivots() const { return static_cast<Eigen::Index>((this->vectorD().array() < 0.0).count()); }
};

/// One sparse factorization of M - sigma I.  The shift-invert operator of one window lives in one ShiftFactor, so
/// that several windows can be processed at once (one per thread; memory is therefore (number of threads) x (one
/// factor)).  The symbolic analysis is done once, on first use, and reused for every shift.
class GSP_API ShiftFactor {
public:
    using Vec = gsp::densevector_t<double>;
    using Mat = gsp::densematrix;
    using Index = Eigen::Index;
    using SpCol = gsp::sparsematrix_col;

    /// Pivots of M - sigma I, relative to the spectral radius.  Below `singular` sigma sits on an eigenvalue and the
    /// factor is noise; a shift whose smallest pivot is at least `clear` is clear of the spectrum.  In between the
    /// shift is usable but not trusted as clear.
    struct Pivots {
        double singular = 1e-10;
        double clear = 1e-6;
    };

    /// `matrix` (with its full diagonal stored) and `identity` must outlive the factor.
    ShiftFactor(const SpCol& matrix, const SpCol& identity, double spectralRadius)
        : ShiftFactor(matrix, identity, spectralRadius, Pivots()) {}
    ShiftFactor(const SpCol& matrix, const SpCol& identity, double spectralRadius, const Pivots& pivots)
        : matrix_(matrix), identity_(identity), radius_(spectralRadius), pivots_(pivots) {}

    /// Numeric factorization of M - s I.  False on a zero or negligible pivot, i.e. a shift that sits on an
    /// eigenvalue to rounding accuracy: grids and other structured graphs have exact eigenvalues, the middle of a
    /// window may be one of them, and then the factor, the solves and the inertia are noise.  `minPivot`
    /// (optional) receives the smallest |pivot|, a direct measure of how far the shift is from the spectrum.
    bool factorAt(double s, double* minPivot = nullptr);

    /// Is a shift with this smallest pivot clear of the spectrum?
    bool isClear(double minPivot) const { return minPivot >= pivots_.clear * radius_; }

    /// Number of eigenvalues strictly below t = number of negative pivots of M - tI (Sylvester's law of inertia).
    Index countBelow(double t);

    /// Strictly-lower nonzeros of L under the AMD ordering (runs the symbolic analysis if it has not been done).
    double symbolicStrictNnz();

    const Ldlt& factor() const { return ldlt_; }

private:
    void ensureAnalyzed();

    const SpCol& matrix_;
    const SpCol& identity_;
    double radius_;
    Pivots pivots_;
    Ldlt ldlt_;
    bool analyzed_ = false;
};

/// Shift-invert operator for Spectra, restricted to the orthogonal complement of the already found vectors Y.
class GSP_API ShiftInvertOp {
public:
    using Scalar = double;
    ShiftInvertOp(const Ldlt& f, const gsp::densematrix& Y) : f_(f), Y_(Y), n_(f.rows()) {}
    Eigen::Index rows() const { return n_; }
    Eigen::Index cols() const { return n_; }
    void set_shift(double) {}  // the factorization is already at the shift
    void perform_op(const double* xin, double* yout) const;

private:
    const Ldlt& f_;
    const gsp::densematrix& Y_;
    Eigen::Index n_;
};

}  // namespace gsp::detail

#endif  // LIBGSP_SPECTRAL_SHIFTFACTOR_H
