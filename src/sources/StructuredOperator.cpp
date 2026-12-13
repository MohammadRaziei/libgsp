#include "libgsp/spectral/detail/StructuredOperator.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace gsp::detail {

StructuredOperator::StructuredOperator(const SpRow& S, std::vector<int> partOf, const Mat& B) : S_(S), part_(std::move(partOf)), B_(B) {
    if (S_.rows() != S_.cols()) throw std::invalid_argument("SparseGraphFourier::fromStructured: S must be square");
    n_ = S_.rows();
    if (n_ == 0) throw std::invalid_argument("SparseGraphFourier::fromStructured: empty matrix");
    if (static_cast<Index>(part_.size()) != n_) throw std::invalid_argument("SparseGraphFourier::fromStructured: partOf must have one entry per vertex");
    if (B_.rows() != B_.cols() || B_.rows() < 1) throw std::invalid_argument("SparseGraphFourier::fromStructured: B must be square (r x r)");
    for (int q : part_)
        if (q < 0 || q >= B_.rows()) throw std::invalid_argument("SparseGraphFourier::fromStructured: partOf entries must be in [0, r)");
    if ((B_ - B_.transpose()).cwiseAbs().maxCoeff() > 1e-12 * std::max(1.0, B_.cwiseAbs().maxCoeff()))
        throw std::invalid_argument("SparseGraphFourier::fromStructured: B must be symmetric");
    double mx = 0.0, asym = 0.0;
    for (Index k = 0; k < S_.outerSize(); ++k)
        for (SpRow::InnerIterator it(S_, k); it; ++it) {
            mx = std::max(mx, std::abs(it.value()));
            asym = std::max(asym, std::abs(it.value() - S_.coeff(it.col(), it.row())));
        }
    if (asym > 1e-10 * std::max(1.0, mx)) throw std::invalid_argument("SparseGraphFourier::fromStructured: S must be symmetric");
    S_.makeCompressed();
}

double StructuredOperator::gershgorin() const {
    const Index r = B_.rows();
    Vec size = Vec::Zero(r);
    for (int q : part_) size[q] += 1.0;
    double gersh = 0.0;
    Vec rowB(r);
    for (Index p = 0; p < r; ++p) rowB[p] = (B_.row(p).cwiseAbs().transpose().array() * size.array()).sum();
    for (Index i = 0; i < n_; ++i) {
        double sum = rowB[part_[i]];
        for (SpRow::InnerIterator it(S_, i); it; ++it) sum += std::abs(it.value());
        gersh = std::max(gersh, sum);
    }
    return gersh;
}

void StructuredOperator::apply(const Vec& x, Vec& y) const {
    y.noalias() = S_ * x;
    Vec t = Vec::Zero(B_.rows());
    for (Index j = 0; j < n_; ++j) t[part_[j]] += x[j];
    const Vec u = B_ * t;
    for (Index i = 0; i < n_; ++i) y[i] += u[part_[i]];
}

}  // namespace gsp::detail
