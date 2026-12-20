#include "libgsp/spectral/DenseGraphFourier.h"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>

namespace gsp {

DenseGraphFourier::DenseGraphFourier(const densematrix& L) : n_(L.rows()), M_(L) {
    if (L.rows() != L.cols()) throw std::invalid_argument("DenseGraphFourier: the matrix must be square");
    if ((L - L.transpose()).norm() > 1e-10 * std::max(L.norm(), 1.0))
        throw std::invalid_argument("DenseGraphFourier: the matrix must be symmetric (a directed graph has no real Fourier basis)");
}

DenseGraphFourier& DenseGraphFourier::init() {
    ensureInit();
    return *this;
}

void DenseGraphFourier::ensureInit() const {
    if (inited_) return;
    if (n_ > 0) {
        Eigen::SelfAdjointEigenSolver<densematrix> solver(M_);
        if (solver.info() != Eigen::Success) throw std::runtime_error("DenseGraphFourier: the eigendecomposition did not converge");
        theta_ = solver.eigenvalues();  // ascending
        U_ = solver.eigenvectors();
    }
    M_ = densematrix();  // not needed any more
    inited_ = true;
}

void DenseGraphFourier::fillInfo(FourierInfo& info) const {
    FourierInfoData d;
    d.n = n_;
    d.reason = "dense symmetric eigendecomposition (O(n^3) time, O(n^2) memory)";
    if (inited_) {
        d.kept = n_;
        d.complete = true;
        if (n_ > 0) {
            d.lo = theta_.minCoeff();
            d.hi = theta_.maxCoeff();
            d.psd = d.lo >= -1e-10 * std::max(1.0, std::abs(d.hi));
        }
    }
    info.assign(d);
}

const DenseGraphFourier::densevector& DenseGraphFourier::theta() const {
    ensureInit();
    return theta_;
}

const DenseGraphFourier::densematrix& DenseGraphFourier::basis() const {
    ensureInit();
    return U_;
}

std::vector<Eigen::Index> DenseGraphFourier::spectralOrder() const {
    std::vector<Eigen::Index> idx(static_cast<std::size_t>(n_));
    std::iota(idx.begin(), idx.end(), Eigen::Index(0));
    return idx;  // theta is ascending already
}

namespace {
void checkRows(Eigen::Index rows, Eigen::Index expected, const char* what) {
    if (rows != expected)
        throw std::invalid_argument(std::string("DenseGraphFourier::") + what + ": got " + std::to_string(rows) + " rows, expected " + std::to_string(expected));
}
}  // namespace

DenseGraphFourier::densevector DenseGraphFourier::forward(const densevector& x) {
    checkRows(x.size(), n_, "forward");
    ensureInit();
    return U_.transpose() * x;
}
DenseGraphFourier::densematrix DenseGraphFourier::forward(const densematrix& X) {
    checkRows(X.rows(), n_, "forward");
    ensureInit();
    return U_.transpose() * X;
}
DenseGraphFourier::densevector DenseGraphFourier::backward(const densevector& xhat) {
    checkRows(xhat.size(), n_, "backward");
    ensureInit();
    return U_ * xhat;
}
DenseGraphFourier::densematrix DenseGraphFourier::backward(const densematrix& Xhat) {
    checkRows(Xhat.rows(), n_, "backward");
    ensureInit();
    return U_ * Xhat;
}

}  // namespace gsp
