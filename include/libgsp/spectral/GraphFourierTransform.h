// GraphFourierTransform - what every graph Fourier transform is (a Strategy).
//
// A transform of a symmetric matrix L = U diag(theta) U^T maps a signal x on the vertices to its spectrum x_hat (forward) and back
// (backward). How it does that is the engine's business: DenseGraphFourier forms U (exact, O(n^3), for graphs that fit),
// SparseGraphFourier never does (exact or approximate, O(n log n) memory). Code that only transforms signals (filters, learning,
// the bindings) takes a GraphFourierTransform and does not care which one it got; you choose it by the class, and tune the sparse one with its set...() calls.
//
// The vector and matrix versions are the engine's; the Signal / GraphSignal versions are written once, here (a Template Method on the
// vector ones): masked samples are zero in a Signal, so they enter the transform as zeros, and the spectrum comes back as an unmasked
// Signal of coefficientCount() samples.
//
// Not thread-safe: an engine may keep state (the last spectrum, a generated basis), so one object is for one thread at a time.
#ifndef LIBGSP_GRAPHFOURIERTRANSFORM_H
#define LIBGSP_GRAPHFOURIERTRANSFORM_H
#pragma once

#include <Eigen/Core>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "libgsp/Signal.h"
#include "libgsp/spectral/FourierInfo.h"
#include "libgsp/utils/Types.h"

namespace gsp {

template <class Matrix, class T>
class GraphSignal;  // libgsp/GraphSignal.h

class GraphFourierTransform {
public:
    using densevector = gsp::densevector_t<double>;
    using densematrix = gsp::densematrix_t<double>;

    virtual ~GraphFourierTransform() = default;

    /// Prepare the transform (the eigendecomposition, the factorization: this is where the time goes). Idempotent; forward() and
    /// backward() call it when it has not been called. The engines return themselves (a covariant type), so calls chain.
    virtual GraphFourierTransform& init() = 0;
    /// What the engine knows about itself now, written into `info` (what it had is replaced). Nothing is computed: before init() the report
    /// says so (complete() is false). Every engine fills what it has; the fields it has no use for stay at their defaults.
    virtual void fillInfo(FourierInfo& info) const = 0;
    virtual Eigen::Index size() const = 0;                   ///< number of vertices n
    virtual Eigen::Index coefficientCount() const = 0;       ///< entries of x_hat (n for an exact transform, more for a frame)
    /// Eigenvalue of every entry of x_hat; empty when x_hat has none (a band frame).
    virtual const densevector& theta() const = 0;
    /// The permutation that sorts theta() ascending.
    virtual std::vector<Eigen::Index> spectralOrder() const = 0;

    virtual densevector forward(const densevector& x) = 0;
    virtual densematrix forward(const densematrix& X) = 0;    ///< several signals: the columns
    virtual densevector backward(const densevector& xhat) = 0;
    virtual densematrix backward(const densematrix& Xhat) = 0;

    /// Any other Eigen expression (X.col(c), VectorXd::Random(n), 2.0 * x, theta.array() * xh.array()...) is routed to the vector or
    /// the matrix version by its shape, so that such calls are not ambiguous.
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

    gsp::Signal<double> forward(const gsp::Signal<double>& signal) {
        if (static_cast<Eigen::Index>(signal.size()) != size())
            throw std::invalid_argument("GraphFourierTransform::forward: signal has " + std::to_string(signal.size()) +
                                        " samples, the graph has " + std::to_string(size()));
        const densevector x = signal.signal();  // masked samples are already zero
        return gsp::Signal<double>(forward(x));
    }
    gsp::Signal<double> backward(const gsp::Signal<double>& spectrum) {
        if (static_cast<Eigen::Index>(spectrum.size()) != coefficientCount())
            throw std::invalid_argument("GraphFourierTransform::backward: spectrum has " + std::to_string(spectrum.size()) +
                                        " samples, the transform has " + std::to_string(coefficientCount()) + " coefficients");
        const densevector xh = spectrum.signal();
        return gsp::Signal<double>(backward(xh));
    }
    /// A signal living on a graph; the graph must have size() vertices. The graph itself is NOT used (the transform belongs to the
    /// matrix it was built from): this only checks the size.
    template <class Matrix, class T>
    gsp::Signal<double> forward(GraphSignal<Matrix, T>& graphSignal) {
        if (static_cast<Eigen::Index>(graphSignal.graph().numNodes()) != size())
            throw std::invalid_argument("GraphFourierTransform::forward: the graph of the signal has a different number of vertices");
        const densevector x = graphSignal.signal().signal().template cast<double>();
        return gsp::Signal<double>(forward(x));
    }

    // ---- the same calls with a report: the call runs, then `info` is filled (a handle: pass it by value, read the one you kept)
    GraphFourierTransform& init(FourierInfo info) {
        init();
        fillInfo(info);
        return *this;
    }
    template <class X>
    auto forward(X&& x, FourierInfo info) -> decltype(forward(std::forward<X>(x))) {
        auto result = forward(std::forward<X>(x));
        fillInfo(info);  // after the call: the lazy init() and the pass over the basis have happened
        return result;
    }
    template <class X>
    auto backward(X&& x, FourierInfo info) -> decltype(backward(std::forward<X>(x))) {
        auto result = backward(std::forward<X>(x));
        fillInfo(info);
        return result;
    }

protected:
    GraphFourierTransform() = default;
    GraphFourierTransform(const GraphFourierTransform&) = default;
    GraphFourierTransform& operator=(const GraphFourierTransform&) = default;
};

}  // namespace gsp

#endif  // LIBGSP_GRAPHFOURIERTRANSFORM_H
