// FourierOptions - every setting of a graph Fourier transform in one value (a Parameter Object).
//
// SparseGraphFourier is tuned by a chain of set...() calls that must all come before init() (afterwards they throw std::logic_error): a
// small state machine that every caller has to know. FourierOptions is the same settings as plain data, checked once by validate(), and
// handed over in one go (SparseGraphFourier::configure(), makeGraphFourier()). It has no state to get wrong, can be copied, compared,
// stored and sent from another language, and its defaults are the ones of the engine.
//
// `method` chooses the engine: Auto (the natural one for the kind of graph: dense for a DenseGraph, the exact sparse engine, else the
// band frame, for a SparseGraph), Dense (the exact eigendecomposition of either kind of graph), ShiftInvert or Band (the sparse
// engines of either kind of graph). Every other setting belongs to the sparse engines; the dense one ignores them.
#ifndef LIBGSP_FOURIEROPTIONS_H
#define LIBGSP_FOURIEROPTIONS_H
#pragma once

#include <cstdint>
#include <stdexcept>

#include "libgsp/spectral/FourierInfo.h"

namespace gsp {

struct FourierOptions {
    FourierMethod method = FourierMethod::Auto;
    double tolerance = 1e-3;          ///< target normalized round-trip error, in (0, 1)
    double memoryFactor = 12.0;       ///< exact sparse engine: (nonzeros of the factor) per vertex <= factor * log2(n)
    double timeBudgetHours = 2.0;     ///< exact sparse engine: estimated single-core hours of one pass <= this
    bool positiveSemidefinite = false;///< a promise that the matrix is positive semidefinite (it saves one Lanczos run)
    bool twinReduction = true;        ///< exact twin-vertex reduction
    int exactPieceSize = 48;          ///< connected pieces of at most this many vertices are diagonalized exactly; 0 switches it off
    int bandCount = 16;               ///< band frame: number of bands (memory is bandCount * n), at least 2
    int bandDegree = 0;               ///< band frame: Chebyshev degree; 0 = the smallest one that meets the tolerance
    int windowSize = 0;               ///< exact sparse engine: eigenvalues per window; 0 = automatic
    std::uint64_t seed = 0;           ///< seeds every pseudo-random choice (all of them are deterministic)

    /// Throws std::invalid_argument (a ValueError in Python) for a value that cannot be used; the message names the setting.
    void validate() const {
        const int m = static_cast<int>(method);
        if (m < static_cast<int>(FourierMethod::Auto) || m > static_cast<int>(FourierMethod::Dense))
            throw std::invalid_argument("FourierOptions: unknown method");
        if (!(tolerance > 0.0 && tolerance < 1.0)) throw std::invalid_argument("FourierOptions: the tolerance must be in (0, 1)");
        if (!(memoryFactor > 0.0)) throw std::invalid_argument("FourierOptions: the memory factor must be positive");
        if (!(timeBudgetHours > 0.0)) throw std::invalid_argument("FourierOptions: the time budget must be positive");
        if (exactPieceSize < 0) throw std::invalid_argument("FourierOptions: the exact piece size cannot be negative");
        if (bandCount < 2) throw std::invalid_argument("FourierOptions: a band frame needs at least 2 bands");
        if (bandDegree < 0) throw std::invalid_argument("FourierOptions: the band degree cannot be negative");
        if (windowSize < 0) throw std::invalid_argument("FourierOptions: the window size cannot be negative");
    }
};

}  // namespace gsp

#endif  // LIBGSP_FOURIEROPTIONS_H
