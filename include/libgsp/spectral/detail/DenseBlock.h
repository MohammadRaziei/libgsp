#ifndef LIBGSP_SPECTRAL_DENSEBLOCK_H
#define LIBGSP_SPECTRAL_DENSEBLOCK_H
#pragma once

#include <Eigen/Dense>

#include "libgsp/spectral/detail/SpectralTransform.h"

namespace gsp::detail {

/// A small symmetric block diagonalized exactly by a dense solver: O(s^2) memory, O(s^3) time.  Only pieces of at most
/// FourierConfig::tinyBlock vertices are ever dense; this is not a dense mode.
class DenseBlock : public SpectralTransform {
public:
    explicit DenseBlock(const Mat& B) {
        Eigen::SelfAdjointEigenSolver<Mat> es((B + B.transpose()) * 0.5);
        theta_ = es.eigenvalues();
        Y_ = es.eigenvectors();
    }

    Index size() const override { return Y_.rows(); }
    Index coefficientCount() override { return Y_.cols(); }
    Mat forward(const Mat& X) override { return Y_.transpose() * X; }
    Mat backward(const Mat& Xhat) override { return Y_ * Xhat; }
    const Vec& theta() override { return theta_; }
    BasisReport basisReport() const override {
        BasisReport r;
        r.kept = Y_.cols();
        return r;
    }

private:
    Mat Y_;
    Vec theta_;
};

}  // namespace gsp::detail

#endif  // LIBGSP_SPECTRAL_DENSEBLOCK_H
