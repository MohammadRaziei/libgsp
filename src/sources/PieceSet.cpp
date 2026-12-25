#include "libgsp/spectral/detail/PieceSet.h"

#include <stdexcept>
#include <string>

namespace gsp::detail {

void PieceSet::add(std::vector<int> vertices, std::unique_ptr<SpectralTransform> transform) {
    pieces_.push_back(Piece{std::move(vertices), std::move(transform)});
    thetaReady_ = false;
}

PieceSet::Index PieceSet::coefficientCount() {
    Index total = 0;
    for (Piece& p : pieces_) total += p.transform->coefficientCount();
    return total;
}

PieceSet::Mat PieceSet::forward(const Mat& X) {
    const Index k = X.cols();
    std::vector<Mat> parts;
    for (Piece& p : pieces_) {
        Mat G(static_cast<Index>(p.vertices.size()), k);
        for (size_t i = 0; i < p.vertices.size(); ++i) G.row(static_cast<Index>(i)) = X.row(p.vertices[i]);
        parts.push_back(p.transform->forward(G));
    }
    if (parts.size() == 1) return std::move(parts[0]);  // one piece (e.g. only the algorithm): no second copy of x_hat
    Index rows = 0;
    for (const Mat& P : parts) rows += P.rows();
    Mat out(rows, k);
    Index off = 0;
    for (const Mat& P : parts) {
        out.middleRows(off, P.rows()) = P;
        off += P.rows();
    }
    return out;
}

PieceSet::Mat PieceSet::backward(const Mat& Xh) {
    Mat Yq = Mat::Zero(n_, Xh.cols());
    Index off = 0;
    for (size_t q = 0; q < pieces_.size(); ++q) {
        Piece& p = pieces_[q];
        // the last piece takes whatever is left: an algorithm knows its own count and reports a mismatch itself
        const Index take = (q + 1 == pieces_.size()) ? Xh.rows() - off : p.transform->coefficientCount();
        const Mat R = p.transform->backward(Xh.middleRows(off, take));
        for (size_t i = 0; i < p.vertices.size(); ++i) Yq.row(p.vertices[i]) += R.row(static_cast<Index>(i));
        off += take;
    }
    return Yq;
}

const PieceSet::Vec& PieceSet::theta() {
    if (thetaReady_) return theta_;
    for (const Piece& p : pieces_)
        if (p.transform->basisReport().frame) {  // a band frame has no eigenvalues
            theta_ = Vec(0);
            thetaReady_ = true;
            return theta_;
        }
    std::vector<const Vec*> parts;
    Index total = 0;
    for (Piece& p : pieces_) {
        parts.push_back(&p.transform->theta());  // may generate the basis of an algorithm
        total += parts.back()->size();
    }
    Vec t(total);
    Index off = 0;
    for (const Vec* v : parts) {
        t.segment(off, v->size()) = *v;
        off += v->size();
    }
    theta_ = std::move(t);
    thetaReady_ = true;
    return theta_;
}

BasisReport PieceSet::basisReport() const {
    BasisReport r;
    for (const Piece& p : pieces_) r += p.transform->basisReport();
    return r;
}

}  // namespace gsp::detail
