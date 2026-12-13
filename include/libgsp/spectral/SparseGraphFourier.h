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
//   3. The rest goes to an iterative engine, chosen automatically by cheap probes in init():
//        ShiftInvert  exact orthonormal eigenbasis, built window by window (sparse LDL^T of L - sigma*I, Lanczos
//                     in shift-invert mode, eigenvalue counts certified by Sylvester's law of inertia).  Used when
//                     the factor fill-in is small (planar / geometric / tree-like / many real sparse graphs).
//        Band         approximate fallback (expander-like graphs, or when shift-invert would be too slow): an
//                     invertible tight frame of `bandCount` Chebyshev-filtered band signals g_b(L) x.  Its part of
//                     x_hat is NOT spectral coefficients (bandCount*n_engine entries) and its round trip is
//                     approximate (about 1e-5); the twin and small-piece parts stay exact.
//
// x_hat is laid out as [ twin vectors | small pieces | engine ]; theta() gives the eigenvalue of every entry (and
// spectralOrder() the permutation that sorts them).  With the default settings and a ShiftInvert engine the
// transform is an exact orthonormal one: Parseval holds, backward(forward(x)) == x to about 1e-11, and
// backward(f(theta) .* forward(x)) is the spectral filter f(L) x.
//
// There is deliberately no dense-eigendecomposition mode: for a dense graph use the dense graph Fourier
// transform.  (Only the tiny pieces of stage 2 are dense, and they are O(1) memory each.)
//
// Contract: the normalized round-trip error ||x - backward(forward(x))|| / ||x|| is below the tolerance (default 1e-3;
// the exact engine is far better), and the memory is O(n log n): the exact engine is used only while the factor fill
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

#include <Eigen/Core>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "libgsp/Signal.h"
#include "libgsp/spectral/FourierInfo.h"
#include "libgsp/spectral/SpectralTypes.h"
#include "libgsp/utils/Types.h"

namespace gsp {

template <class Matrix, class T>
class GraphSignal;  // libgsp/GraphSignal.h

class SparseGraphFourier {
public:
    using Method = FourierMethod;
    using Info = FourierInfo;
    using scalar_type = double;
    using densevector = gsp::densevector_t<scalar_type>;
    using densematrix = gsp::densematrix_t<scalar_type>;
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
    static SparseGraphFourier fromGraph(GraphT& graph, ShiftType shift = ShiftType::Laplacian) {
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
    /// n^2 edges are never stored, and one mat-vec costs nnz(S) + n.  Only the approximate Band engine applies (it needs
    /// nothing but mat-vecs; accuracy setTolerance()); x_hat has bandCount*n entries and theta() is empty.  M is not
    /// assumed to be positive semidefinite unless setPositiveSemidefinite(true) says so (it saves one Lanczos run).
    static SparseGraphFourier fromStructured(const sparsematrix& S, const std::vector<int>& partOf, const densematrix& B);

    // ---- settings: before init(), each returns *this; after init() they throw std::logic_error; an unusable value
    // ---- throws std::invalid_argument.

    /// Auto (default): the exact ShiftInvert engine when the memory rule and the time model allow it, else Band.
    /// Forcing ShiftInvert makes init() throw if the factor would not fit.  A structured operator accepts only Band.
    SparseGraphFourier& setMethod(Method method);
    /// Target normalized round-trip error, in (0, 1); default 1e-3.  Band: a guaranteed bound (frame defect <= 0.7 * tol).
    SparseGraphFourier& setTolerance(double tolerance);
    /// Exact engine memory rule: (nonzeros of the factor) per vertex <= factor * log2(n); default 12.
    SparseGraphFourier& setMemoryFactor(double factor);
    /// Exact engine time rule: estimated single-core hours of one pass <= hours; default 2.
    SparseGraphFourier& setTimeBudgetHours(double hours);
    /// Promise that the matrix is positive semidefinite (otherwise it is detected, or assumed not to be).
    SparseGraphFourier& setPositiveSemidefinite(bool psd);
    /// Exact twin-vertex reduction (default on).
    SparseGraphFourier& setTwinReduction(bool enabled);
    /// Connected pieces of at most this many vertices are diagonalized exactly by a tiny dense solver (O(s^2) memory
    /// each); default 48.  0 switches it off (then every piece needs at least 24 vertices for the iterative engine).
    SparseGraphFourier& setExactPieceSize(int vertices);
    /// Band frame: number of bands (memory is bandCount * n), default 16, at least 2.
    SparseGraphFourier& setBandCount(int bands);
    /// Band frame: Chebyshev degree; 0 (default) = the smallest one that meets the tolerance.
    SparseGraphFourier& setBandDegree(int degree);
    /// Exact engine: eigenvalues per window; 0 (default) = automatic.
    SparseGraphFourier& setWindowSize(int eigenvalues);
    /// Seeds every pseudo-random choice (all of them are deterministic); default 0.
    SparseGraphFourier& setSeed(std::uint64_t seed);

    /// Probe the matrix, choose the engine and prepare it.  Cheap (one symbolic analysis + a few Lanczos runs).
    /// Called automatically by the first forward()/backward().  Returns *this so it can be chained.  Ends the settings.
    SparseGraphFourier& init();

    Eigen::Index size() const;
    Method method() const;               ///< Auto until init() has run
    const std::string& reason() const;
    Info info() const;

    /// Number of entries of x_hat (see the layout above).
    Eigen::Index coefficientCount() const;

    /// x (n) -> x_hat.  The result is remembered, so backward() without an argument inverts it.
    densevector forward(const densevector& x);
    /// Several signals at once (columns): the basis is regenerated ONCE for all of them.
    densematrix forward(const densematrix& X);

    /// Inverse transform of ANY x_hat of the right size (it need not come from forward()).
    densevector backward(const densevector& xhat);
    densematrix backward(const densematrix& Xhat);

    /// Any other Eigen expression (X.col(c), VectorXd::Random(n), 2.0 * x, ...) is routed to the vector or the matrix
    /// version by its shape, so that such calls are not ambiguous.
    template <class D, class = typename std::enable_if<D::ColsAtCompileTime == 1>::type>
    densevector forward(const Eigen::MatrixBase<D>& x) {
        return forward(densevector(x));
    }
    template <class D, class = typename std::enable_if<D::ColsAtCompileTime != 1>::type, class = void>
    densematrix forward(const Eigen::MatrixBase<D>& X) {
        return forward(densematrix(X));
    }
    template <class D, class = typename std::enable_if<D::ColsAtCompileTime == 1>::type>
    densevector backward(const Eigen::MatrixBase<D>& xhat) {
        return backward(densevector(xhat));
    }
    template <class D, class = typename std::enable_if<D::ColsAtCompileTime != 1>::type, class = void>
    densematrix backward(const Eigen::MatrixBase<D>& Xhat) {
        return backward(densematrix(Xhat));
    }
    /// Inverse of the x_hat produced by the last forward() call.
    densevector backward();

    /// Signals (libgsp/Signal.h).  Masked samples are zero in a Signal, so they enter the transform as zeros.  The
    /// spectrum comes back as an unmasked Signal<double> of coefficientCount() samples.
    gsp::Signal<double> forward(const gsp::Signal<double>& signal);
    gsp::Signal<double> backward(const gsp::Signal<double>& spectrum);
    /// A signal living on a graph (libgsp/GraphSignal.h); the graph must have size() vertices.  The graph itself is
    /// NOT used (the transform belongs to the matrix this object was built from): this only checks the size.
    template <class Matrix, class T>
    gsp::Signal<double> forward(GraphSignal<Matrix, T>& graphSignal) {
        if (static_cast<Eigen::Index>(graphSignal.graph().numNodes()) != size())
            throw std::invalid_argument("SparseGraphFourier::forward: the graph of the signal has a different number of vertices");
        densevector x = graphSignal.signal().signal().template cast<double>();
        return gsp::Signal<double>(forward(x));
    }

    /// Eigenvalues aligned with x_hat.  Needs the basis: the first call may run one pass.  Empty when the engine is
    /// a band frame (then x_hat has no eigenvalues).  Eigenvalues inside a (numerically) repeated eigenspace are
    /// replaced by their common mean.
    const densevector& theta() const;
    /// Permutation that sorts theta() ascending: theta()[spectralOrder()[0]] is the smallest.
    std::vector<Eigen::Index> spectralOrder() const;

private:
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
