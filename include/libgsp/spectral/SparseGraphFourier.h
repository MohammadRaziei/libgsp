//
// SparseGraphFourier - memory-light graph Fourier transform for SPARSE symmetric matrices.
//
// Computes  x_hat = U^T x  and  x = U x_hat  for  L = U diag(theta) U^T  WITHOUT ever forming the dense
// eigenbasis U (n^2 numbers).  The matrix is processed in three exact or controlled stages:
//
//   1. Twin vertices (same row except for each other: e.g. leaves of one vertex, a clique with equal outside
//      neighbours, isolated vertices) give exact eigenvectors e_u - e_v analytically, and the matrix is reduced to
//      its quotient.  O(nnz); it removes the eigenvalues of huge multiplicity that iterative methods hate.
//   2. Small connected pieces (<= the exact piece size, see setExactPieceSize()) of the quotient are diagonalized exactly by a tiny
//      dense solver.
//   3. The rest goes to an iterative algorithm, chosen automatically by cheap probes in init():
//        ShiftInvert  exact orthonormal eigenbasis, built window by window (sparse LDL^T of L - sigma*I, Lanczos
//                     in shift-invert mode, eigenvalue counts certified by Sylvester's law of inertia).  Used when
//                     the factor fill-in is small (planar / geometric / tree-like / many real sparse graphs).
//        Band         approximate fallback (expander-like graphs, or when shift-invert would be too slow): an
//                     invertible tight frame of `bandCount` Chebyshev-filtered band signals g_b(L) x.  Its part of
//                     x_hat is NOT spectral coefficients (bandCount*n_engine entries) and its round trip is
//                     approximate (about 1e-5); the twin and small-piece parts stay exact.
//
// x_hat is laid out as [ twin vectors | small pieces | algorithm ]; theta() gives the eigenvalue of every entry (and
// spectralOrder() the permutation that sorts them).  With the default settings and a ShiftInvert algorithm the
// transform is an exact orthonormal one: Parseval holds, backward(forward(x)) == x to about 1e-11, and
// backward(f(theta) .* forward(x)) is the spectral filter f(L) x.
//
// There is deliberately no dense-eigendecomposition mode: for a dense graph use the dense graph Fourier
// transform.  (Only the tiny pieces of stage 2 are dense, and they are O(1) memory each.)
//
// Contract: the normalized round-trip error ||x - backward(forward(x))|| / ||x|| is below the tolerance (default 1e-3;
// the exact algorithm is far better), and the memory is O(n log n): the exact algorithm is used only while the factor fill
// stays within memoryFactor * n * log2(n) nonzeros, otherwise the band frame (memory bandCount * n) takes over.
//
// Use:  SparseGraphFourier f(L);  f.setTolerance(1e-4).setSeed(7);  f.init();  xh = f.forward(x);  x = f.backward(xh);
// The set...() calls come before init() (after it they throw std::logic_error); forward()/backward() call init()
// themselves if it has not been called.
//
// Memory is O(n) with a large constant (a few KB per vertex) in the default configuration: the eigenbasis is
// regenerated on every forward()/backward() call (deterministically), at the price of one full pass of window
// computations per call.  Up to thread_count() windows are computed at the same time (see libgsp/utils/Threads.h;
// memory then grows with the number of threads, as every thread holds one factorization) and the result does not
// depend on the number of threads.  Both directions of the SAME object (or of two objects built on an identical
// matrix and identical settings) use the same basis.
//
// Not thread-safe: one object must not be used from several threads at once.
//
#ifndef LIBGSP_SPARSEGRAPHFOURIER_H
#define LIBGSP_SPARSEGRAPHFOURIER_H
#pragma once

#include "libgsp/utils/Export.h"
#include <Eigen/Core>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "libgsp/Signal.h"
#include "libgsp/spectral/GraphFourierTransform.h"
#include "libgsp/spectral/SpectralTypes.h"
#include "libgsp/utils/Types.h"

namespace gsp {

template <class Matrix, class T>
class GraphSignal;  // libgsp/GraphSignal.h

namespace detail {
struct BasisReport;
}

class GSP_API SparseGraphFourier final : public GraphFourierTransform {
public:
    using Method = FourierMethod;
    using scalar_type = double;
    using densevector = GraphFourierTransform::densevector;
    using densematrix = GraphFourierTransform::densematrix;
    using sparsematrix = gsp::sparsematrix_t<scalar_type>;

    /// L must be square and symmetric (up to 1e-10 relative); throws std::invalid_argument.  Any size is accepted
    /// (small matrices are handled by the tiny exact solver, see setExactPieceSize()).
    explicit SparseGraphFourier(const sparsematrix& L);
    ~SparseGraphFourier();
    SparseGraphFourier(SparseGraphFourier&&) noexcept;
    SparseGraphFourier& operator=(SparseGraphFourier&&) noexcept;
    SparseGraphFourier(const SparseGraphFourier&) = delete;
    SparseGraphFourier& operator=(const SparseGraphFourier&) = delete;

    /// Build from a SPARSE gsp::Graph.  A dense graph does not compile (use the dense graph Fourier transform).
    template <class GraphT>
    static SparseGraphFourier fromGraph(const GraphT& graph, ShiftType shift = ShiftType::Laplacian) {
        switch (shift) {
            case ShiftType::Weights:             return SparseGraphFourier(toSparse(graph.weights()));
            case ShiftType::Laplacian:           return SparseGraphFourier(toSparse(graph.laplacian()));
            case ShiftType::NormalizedWeights:   return SparseGraphFourier(toSparse(graph.normalizedWeight()));
            case ShiftType::NormalizedLaplacian: return SparseGraphFourier(toSparse(graph.normalizedLaplacian()));
        }
        return SparseGraphFourier(toSparse(graph.laplacian()));
    }

    /// A matrix that is never formed:  M = S + U B U^T,  with S sparse symmetric (any sign), U the 0/1 membership matrix of
    /// a partition of the vertices into r parts (partOf[i] in [0, r)) and B a symmetric r x r matrix.  A complete
    /// multipartite graph with some edges added (S entries > 0) or removed (S entries < 0) is the typical example: its
    /// n^2 edges are never stored, and one mat-vec costs nnz(S) + n.  Only the approximate Band algorithm applies (it needs
    /// nothing but mat-vecs; accuracy setTolerance()); x_hat has bandCount*n entries and theta() is empty.  M is not
    /// assumed to be positive semidefinite unless setPositiveSemidefinite(true) says so (it saves one Lanczos run).
    static SparseGraphFourier fromStructured(const sparsematrix& S, const std::vector<int>& partOf, const densematrix& B);

    // ---- settings: before init(), each returns *this; after init() they throw std::logic_error; an unusable value
    // ---- throws std::invalid_argument.

    /// Auto (default): the exact ShiftInvert algorithm when the memory rule and the time model allow it, else Band.
    /// Forcing ShiftInvert makes init() throw if the factor would not fit.  A structured operator accepts only Band.
    SparseGraphFourier& setMethod(Method method);
    /// Target normalized round-trip error, in (0, 1); default 1e-3.  Band: a guaranteed bound (frame defect <= 0.7 * tol).
    SparseGraphFourier& setTolerance(double tolerance);
    /// Exact algorithm memory rule: (nonzeros of the factor) per vertex <= factor * log2(n); default 12.
    SparseGraphFourier& setMemoryFactor(double factor);
    /// Exact algorithm time rule: estimated single-core hours of one pass <= hours; default 2.
    SparseGraphFourier& setTimeBudgetHours(double hours);
    /// Promise that the matrix is positive semidefinite (otherwise it is detected, or assumed not to be).
    SparseGraphFourier& setPositiveSemidefinite(bool psd);
    /// Exact twin-vertex reduction (default on).
    SparseGraphFourier& setTwinReduction(bool enabled);
    /// Connected pieces of at most this many vertices are diagonalized exactly by a tiny dense solver (O(s^2) memory
    /// each); default 48.  0 switches it off (then every piece needs at least 24 vertices for the iterative algorithm).
    SparseGraphFourier& setExactPieceSize(int vertices);
    /// Band frame: number of bands (memory is bandCount * n), default 16, at least 2.
    SparseGraphFourier& setBandCount(int bands);
    /// Band frame: Chebyshev degree; 0 (default) = the smallest one that meets the tolerance.
    SparseGraphFourier& setBandDegree(int degree);
    /// Exact algorithm: eigenvalues per window; 0 (default) = automatic.
    SparseGraphFourier& setWindowSize(int eigenvalues);
    /// Seeds every pseudo-random choice (all of them are deterministic); default 0.
    SparseGraphFourier& setSeed(std::uint64_t seed);

    /// Probe the matrix, choose the algorithm and prepare it.  Cheap (one symbolic analysis + a few Lanczos runs).
    /// Called automatically by the first forward()/backward().  Returns *this so it can be chained.  Ends the settings.
    SparseGraphFourier& init() override;

    Eigen::Index size() const override;
    Method method() const;               ///< Auto until init() has run
    const std::string& reason() const;
    bool isInitialized() const override;

    // ---- what init() decided (defaults before it; nothing is computed by these)
    bool psd() const;
    double lo() const;                   ///< interval used for the spectrum
    double hi() const;
    double fillPerVertex() const;        ///< (nnz(L)+nnz(U)) / n of the factor; -1 if not probed
    double fillLimit() const;
    double modelHours() const;           ///< estimated single-core hours of one shift-invert pass
    int windowSize() const;
    Eigen::Index windows() const;        ///< spectral windows (shift-invert)
    int bandDegree() const;              ///< Chebyshev degree of the band frame
    double bandDefect() const;           ///< the frame's guaranteed round-trip error
    Eigen::Index reducedSize() const;    ///< size of the quotient after the twin reduction
    Eigen::Index twinClasses() const;
    Eigen::Index twinVectors() const;
    Eigen::Index tinyBlocks() const;     ///< small pieces diagonalized exactly
    Eigen::Index tinyVertices() const;
    Eigen::Index solvedSize() const;     ///< vertices left to the iterative algorithm

    // ---- about the basis: these call init() and generate the basis if it has not been generated yet (can be expensive, once)
    bool complete() const override;      ///< kept() == size(), or a band frame
    Eigen::Index kept() const;           ///< eigenvectors found
    Eigen::Index shortfall() const;      ///< eigenvalues counted by inertia but not recovered
    Eigen::Index blockFills() const;     ///< windows that needed the block fallback

    /// Number of entries of x_hat (see the layout above).
    Eigen::Index coefficientCount() const override;

    /// x (n) -> x_hat.
    densevector forward(const densevector& x) override;
    /// Several signals at once (columns): the basis is regenerated ONCE for all of them.
    densematrix forward(const densematrix& X) override;

    /// Inverse transform of ANY x_hat of the right size (it need not come from forward()).
    densevector backward(const densevector& xhat) override;
    densematrix backward(const densematrix& Xhat) override;
    // the Signal / GraphSignal versions are the ones of GraphFourierTransform
    using GraphFourierTransform::backward;
    using GraphFourierTransform::forward;
    /// Eigenvalues aligned with x_hat.  Needs the basis: the first call may run one pass.  Empty when the algorithm is
    /// a band frame (then x_hat has no eigenvalues).  Eigenvalues inside a (numerically) repeated eigenspace are
    /// replaced by their common mean.
    const densevector& theta() const override;
    /// Permutation that sorts theta() ascending: theta()[spectralOrder()[0]] is the smallest.
    std::vector<Eigen::Index> spectralOrder() const override;

private:
    detail::BasisReport basis() const;  // generates the basis if needed, then what it found
    struct Impl;
    std::unique_ptr<Impl> impl_;
    explicit SparseGraphFourier(std::unique_ptr<Impl> impl);

    template <class T>
    static gsp::sparsematrix toSparse(const T& m) {
        static_assert(std::is_base_of<Eigen::SparseMatrixBase<T>, T>::value,
                      "SparseGraphFourier needs a sparse matrix / sparse graph; use the dense graph Fourier transform for dense graphs");
        return m.template cast<double>();
    }
};

}  // namespace gsp

#endif  // LIBGSP_SPARSEGRAPHFOURIER_H
