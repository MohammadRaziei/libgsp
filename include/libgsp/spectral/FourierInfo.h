//
// What gsp::SparseGraphFourier reports about itself (see SparseGraphFourier.h for the transform).
//
#ifndef LIBGSP_FOURIERINFO_H
#define LIBGSP_FOURIERINFO_H
#pragma once

#include <Eigen/Core>
#include <memory>
#include <string>

namespace gsp {

enum class FourierMethod {
    Auto,         ///< decide in init() from the factor fill-in and a time model
    ShiftInvert,  ///< force the exact method (init() throws if the factor would not fit the memory rule)
    Band          ///< force the approximate band frame
};

struct FourierInfoData {
    FourierMethod method = FourierMethod::Auto;     ///< chosen engine (ShiftInvert or Band) once init() has run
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

// The report a caller asks for: a handle on a shared FourierInfoData, read-only for the caller.
//
//     gsp::FourierInfo info;                 // an empty report
//     auto xhat = f.forward(x, info);        // the call fills it
//     info.complete(), info.kept(), info.reason() ...
//
// A copy of a FourierInfo is the same report (the data are behind a shared_ptr), so it is passed by value and the one you kept is the one that
// was filled; in Python the same object. The engine keeps nothing for it: it writes what it knows into the report you gave, and only then.
class FourierInfo {
public:
    FourierInfo() : data_(std::make_shared<FourierInfoData>()) {}

    FourierMethod method() const { return data_->method; }   ///< the sparse engine chosen (Auto for an engine that has no choice)
    const std::string& reason() const { return data_->reason; }
    Eigen::Index n() const { return data_->n; }
    bool psd() const { return data_->psd; }
    double lo() const { return data_->lo; }
    double hi() const { return data_->hi; }
    double fillPerVertex() const { return data_->fillPerVertex; }
    double fillLimit() const { return data_->fillLimit; }
    double modelHours() const { return data_->modelHours; }
    int windowSize() const { return data_->windowSize; }
    Eigen::Index windows() const { return data_->windows; }
    int bandDegree() const { return data_->bandDegree; }
    double bandDefect() const { return data_->bandDefect; }
    Eigen::Index reducedSize() const { return data_->reducedSize; }
    Eigen::Index twinClasses() const { return data_->twinClasses; }
    Eigen::Index twinVectors() const { return data_->twinVectors; }
    Eigen::Index tinyBlocks() const { return data_->tinyBlocks; }
    Eigen::Index tinyVertices() const { return data_->tinyVertices; }
    Eigen::Index engineSize() const { return data_->engineSize; }
    Eigen::Index kept() const { return data_->kept; }         ///< eigenvectors found (== n when complete)
    bool complete() const { return data_->complete; }         ///< kept == n; otherwise the transform is not invertible exactly
    Eigen::Index shortfall() const { return data_->shortfall; }
    Eigen::Index blockFills() const { return data_->blockFills; }

    /// For the engines: replace the report (the one every copy of this handle sees).
    void assign(const FourierInfoData& data) { *data_ = data; }
    const FourierInfoData& data() const { return *data_; }

private:
    std::shared_ptr<FourierInfoData> data_;
};

}  // namespace gsp

#endif  // LIBGSP_FOURIERINFO_H
