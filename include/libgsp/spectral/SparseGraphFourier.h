//
// SparseGraphFourier - memory-light graph Fourier transform for SPARSE symmetric matrices.
//
// Computes  x_hat = U^T x  and  x = U x_hat  for  L = U diag(theta) U^T  WITHOUT ever forming the dense
// eigenbasis U (n^2 numbers).  The matrix is processed in three exact or controlled stages:
//
//   1. Twin vertices (same row except for each other: e.g. leaves of one vertex, a clique with equal outside
//      neighbours, isolated vertices) give exact eigenvectors e_u - e_v analytically, and the matrix is reduced to
//      its quotient.  O(nnz); it removes the eigenvalues of huge multiplicity that iterative methods hate.
//   2. Small connected pieces (<= Options::tinyBlock vertices) of the quotient are diagonalized exactly by a tiny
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
// spectralOrder() the permutation that sorts them).  With the default options and a ShiftInvert engine the
// transform is an exact orthonormal one: Parseval holds, backward(forward(x)) == x to about 1e-11, and
// backward(f(theta) .* forward(x)) is the spectral filter f(L) x.
//
// There is deliberately no dense-eigendecomposition mode: for a dense graph use the dense graph Fourier
// transform.  (Only the tiny pieces of stage 2 are dense, and they are O(1) memory each.)
//
// Memory is O(n) with a large constant (a few KB per vertex) in the default configuration: the eigenbasis is
// regenerated on every forward()/backward() call (deterministically), at the price of one full pass of window
// computations per call.  Up to thread_count() windows are computed at the same time (see libgsp/utils/Threads.h;
// memory then grows with the number of threads, as every thread holds one factorization) and the result does not
// depend on the number of threads.  Both directions of the SAME object (or of two objects built on an identical
// matrix and identical options) use the same basis.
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
#include "libgsp/spectral/SpectralTypes.h"
#include "libgsp/utils/Types.h"

namespace gsp {

template <class Matrix, class T>
class GraphSignal;  // libgsp/GraphSignal.h

class SparseGraphFourier {
public:
    /// Smallest piece the iterative engine accepts.
    static constexpr Eigen::Index kMinSize = 24;

    enum class Method {
        Auto,         ///< decide in init() from the factor fill-in and a time model
        ShiftInvert,  ///< force the exact method (init() throws if the factor would not fit the memory rule)
        Band          ///< force the approximate band frame
    };

    /// Is L positive semidefinite (spectrum starts at 0)?
    enum class Psd {
        Auto,  ///< Yes only if L has a nonnegative diagonal and is diagonally dominant (e.g. a combinatorial Laplacian)
        Yes,   ///< promise it: saves one Lanczos run
        No     ///< always safe (one extra Lanczos run to bound the bottom of the spectrum)
    };

    struct Options {
        Method method = Method::Auto;
        Psd psd = Psd::Auto;
        /// shift-invert is allowed only if (nonzeros of L+U) per vertex <= memFactor * log2(n)
        double memFactor = 12.0;
        /// ... and only if the estimated single-core time of one pass (measured on a few pilot windows) is <= this many hours
        double timeBudgetHours = 2.0;
        /// eigenvalues per window (shift-invert); 0 = automatic (16, or 32 when the factor is expensive)
        int windowSize = 0;
        /// target NORMALIZED error (relative to |x|).  Band engine: a guaranteed bound on the round-trip and Parseval error
        /// (the frame defect is at most 0.7 * tolerance).  Exact engine: the eigenvectors solve M v = theta v to about
        /// tolerance * 1e-2 relative to the spectral radius; its basis is always orthonormalized, so the round trip stays
        /// exact (on the test graphs it was below 2e-7 at 1e-3, usually near 1e-11) and a tighter tolerance only costs time.
        double tolerance = 1e-3;
        /// bands of the band frame (spectral resolution; memory is bandCount * n)
        int bandCount = 16;
        /// Chebyshev degree of the band frame; 0 = the smallest one whose frame defect is at most 0.7 * tolerance
        /// (about 8 * bandCount for 1e-3; independent of the graph)
        int bandDegree = 0;
        /// keep the eigenbasis in memory (n^2 doubles) if it needs at most this many MB; 0 = never (default)
        double cacheMB = 0.0;
        /// exact structure reductions (they cost O(nnz) and remove the eigenvalues of large multiplicity):
        /// twin vertices (e.g. leaves of one vertex, vertices of a clique with equal outside neighbours) are
        /// diagonalized analytically and the rest is reduced to the quotient matrix
        bool twins = true;
        /// connected pieces with at most this many vertices (after the twin reduction) are diagonalized exactly by a
        /// tiny dense solver (O(s^2) memory per piece); 0 switches that off (then every piece must have at least
        /// kMinSize vertices).  Only pieces this small are ever dense: it is not a dense mode.
        int tinyBlock = 48;
        /// seeds every pseudo-random choice (all choices are deterministic)
        std::uint64_t seed = 0;
    };

    struct Info {
        Method method = Method::Auto;     ///< chosen engine (ShiftInvert or Band) once init() has run
        std::string reason;               ///< why
        Eigen::Index n = 0;
        bool psd = false;
        double lo = 0.0, hi = 0.0;        ///< interval used for the spectrum
        double fillPerVertex = -1.0;      ///< (nnz(L)+nnz(U)) / n of the factor; just above fillLimit when counting stopped at the limit; -1 if not probed
        double fillLimit = 0.0;
        double modelHours = 0.0;          ///< estimated single-core hours of one shift-invert pass (measured on 3 pilot windows)
        int windowSize = 0;
        Eigen::Index windows = 0;         ///< number of spectral windows (shift-invert)
        int bandDegree = 0;               ///< Chebyshev degree of the band frame (when it is used)
        double bandDefect = 0.0;          ///< sup |sum g_b^2 - 1|: the frame's guaranteed round-trip error
        // structure reductions (known after init())
        Eigen::Index reducedSize = 0;     ///< size of the quotient matrix after the twin reduction
        Eigen::Index twinClasses = 0;     ///< twin classes with at least two vertices
        Eigen::Index twinVectors = 0;     ///< exact eigenvectors they give (sum of class size - 1)
        Eigen::Index tinyBlocks = 0;      ///< small connected pieces diagonalized exactly
        Eigen::Index tinyVertices = 0;
        Eigen::Index engineSize = 0;      ///< vertices left to the iterative engine (0: everything was analytic)
        // filled after the first complete pass of the basis (forward or backward):
        Eigen::Index kept = 0;            ///< eigenvectors found (== n when complete)
        bool complete = false;            ///< kept == n; otherwise the transform is not invertible exactly
        Eigen::Index shortfall = 0;       ///< eigenvalues the inertia count promised but that were not recovered
        Eigen::Index blockFills = 0;      ///< windows that needed the (slower) block fallback for multiplicities
    };

    /// L must be square and symmetric (up to 1e-10 relative); throws std::invalid_argument.  Any size is accepted
    /// (small matrices are handled by the tiny exact solver, see Options::tinyBlock).
    explicit SparseGraphFourier(const gsp::sparsematrix& L);
    SparseGraphFourier(const gsp::sparsematrix& L, const Options& options);
    ~SparseGraphFourier();
    SparseGraphFourier(SparseGraphFourier&&) noexcept;
    SparseGraphFourier& operator=(SparseGraphFourier&&) noexcept;
    SparseGraphFourier(const SparseGraphFourier&) = delete;
    SparseGraphFourier& operator=(const SparseGraphFourier&) = delete;

    /// Build from a SPARSE gsp::Graph.  A dense graph does not compile (use the dense graph Fourier transform).
    template <class GraphT>
    static SparseGraphFourier fromGraph(GraphT& graph, ShiftType shift, const Options& options) {
        switch (shift) {
            case ShiftType::Weights:             return SparseGraphFourier(toSparse(graph.weights()), options);
            case ShiftType::Laplacian:           return SparseGraphFourier(toSparse(graph.laplacian()), options);
            case ShiftType::NormalizedWeights:   return SparseGraphFourier(toSparse(graph.normalizedWeight()), options);
            case ShiftType::NormalizedLaplacian: return SparseGraphFourier(toSparse(graph.normalizedLaplacian()), options);
        }
        return SparseGraphFourier(toSparse(graph.laplacian()), options);
    }
    template <class GraphT>
    static SparseGraphFourier fromGraph(GraphT& graph, ShiftType shift = ShiftType::Laplacian) {
        return fromGraph(graph, shift, Options());
    }

    /// A matrix that is never formed:  M = S + U B U^T,  with S sparse symmetric (any sign), U the 0/1 membership matrix of
    /// a partition of the vertices into r parts (partOf[i] in [0, r)) and B a symmetric r x r matrix.  A complete
    /// multipartite graph with some edges added (S entries > 0) or removed (S entries < 0) is the typical example: its
    /// n^2 edges are never stored, and one mat-vec costs nnz(S) + n.  Only the approximate Band engine applies (it needs
    /// nothing but mat-vecs; accuracy Options::tolerance); x_hat has bandCount*n entries and theta() is empty.
    /// Options::psd defaults to "not known" here (one more Lanczos run); pass Psd::Yes if M is positive semidefinite.
    static SparseGraphFourier fromStructured(const gsp::sparsematrix& S, const std::vector<int>& partOf, const Eigen::MatrixXd& B, const Options& options);
    static SparseGraphFourier fromStructured(const gsp::sparsematrix& S, const std::vector<int>& partOf, const Eigen::MatrixXd& B) {
        return fromStructured(S, partOf, B, Options());
    }

    /// Probe the matrix, choose the engine and prepare it.  Cheap (one symbolic analysis + a few Lanczos runs).
    /// Called automatically by the first forward()/backward().  Returns *this so it can be chained.
    SparseGraphFourier& init();

    Eigen::Index size() const;
    Method method() const;               ///< Auto until init() has run
    const std::string& reason() const;
    Info info() const;

    /// Number of entries of x_hat (see the layout above).
    Eigen::Index coefficientCount() const;

    /// x (n) -> x_hat.  The result is remembered, so backward() without an argument inverts it.
    Eigen::VectorXd forward(const Eigen::VectorXd& x);
    /// Several signals at once (columns): the basis is regenerated ONCE for all of them.
    Eigen::MatrixXd forward(const Eigen::MatrixXd& X);

    /// Inverse transform of ANY x_hat of the right size (it need not come from forward()).
    Eigen::VectorXd backward(const Eigen::VectorXd& xhat);
    Eigen::MatrixXd backward(const Eigen::MatrixXd& Xhat);

    /// Any other Eigen expression (X.col(c), VectorXd::Random(n), 2.0 * x, ...) is routed to the vector or the matrix
    /// version by its shape, so that such calls are not ambiguous.
    template <class D, class = typename std::enable_if<D::ColsAtCompileTime == 1>::type>
    Eigen::VectorXd forward(const Eigen::MatrixBase<D>& x) {
        return forward(Eigen::VectorXd(x));
    }
    template <class D, class = typename std::enable_if<D::ColsAtCompileTime != 1>::type, class = void>
    Eigen::MatrixXd forward(const Eigen::MatrixBase<D>& X) {
        return forward(Eigen::MatrixXd(X));
    }
    template <class D, class = typename std::enable_if<D::ColsAtCompileTime == 1>::type>
    Eigen::VectorXd backward(const Eigen::MatrixBase<D>& xhat) {
        return backward(Eigen::VectorXd(xhat));
    }
    template <class D, class = typename std::enable_if<D::ColsAtCompileTime != 1>::type, class = void>
    Eigen::MatrixXd backward(const Eigen::MatrixBase<D>& Xhat) {
        return backward(Eigen::MatrixXd(Xhat));
    }
    /// Inverse of the x_hat produced by the last forward() call.
    Eigen::VectorXd backward();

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
        Eigen::VectorXd x = graphSignal.signal().signal().template cast<double>();
        return gsp::Signal<double>(forward(x));
    }

    /// Eigenvalues aligned with x_hat.  Needs the basis: the first call may run one pass.  Empty when the engine is
    /// a band frame (then x_hat has no eigenvalues).  Eigenvalues inside a (numerically) repeated eigenspace are
    /// replaced by their common mean.
    const Eigen::VectorXd& theta() const;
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
