#ifndef LIBGSP_SPECTRAL_PIECESET_H
#define LIBGSP_SPECTRAL_PIECESET_H
#pragma once

#include "libgsp/utils/Export.h"
#include <memory>
#include <vector>

#include "libgsp/spectral/detail/SpectralTransform.h"

namespace gsp::detail {

/// A composite: the vertices of a symmetric matrix split into disjoint pieces (connected components of its pattern, or
/// unions of them) that are transformed independently, each by its own SpectralTransform.  x_hat is the pieces' x_hat
/// one after the other, in the order they were added.
class GSP_API PieceSet : public SpectralTransform {
public:
    /// `size` is the number of vertices of the whole matrix.
    explicit PieceSet(Index size) : n_(size) {}
    // not copyable; said explicitly because MSVC defines every special member of an exported class
    PieceSet(const PieceSet&) = delete;
    PieceSet& operator=(const PieceSet&) = delete;

    /// A piece: its vertices (ascending) and the transform of the submatrix on them.
    void add(std::vector<int> vertices, std::unique_ptr<SpectralTransform> transform);

    Index size() const override { return n_; }
    Index coefficientCount() override;
    Mat forward(const Mat& X) override;
    Mat backward(const Mat& Xhat) override;
    const Vec& theta() override;
    BasisReport basisReport() const override;

private:
    struct Piece {
        std::vector<int> vertices;
        std::unique_ptr<SpectralTransform> transform;
    };

    Index n_;
    std::vector<Piece> pieces_;
    Vec theta_;
    bool thetaReady_ = false;
};

}  // namespace gsp::detail

#endif  // LIBGSP_SPECTRAL_PIECESET_H
