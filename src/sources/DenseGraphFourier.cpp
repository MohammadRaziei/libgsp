#include "libgsp/spectral/DenseGraphFourier.h"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>

namespace gsp {

DenseGraphFourier::DenseGraphFourier(const densematrix& L) {
    if (L.rows() != L.cols()) throw std::invalid_argument("DenseGraphFourier: the matrix must be square");
    const double norm = L.norm();
    if ((L - L.transpose()).norm() > 1e-10 * std::max(norm, 1.0))
        throw std::invalid_argument("DenseGraphFourier: the matrix must be symmetric (a directed graph has no real Fourier basis)");
    const Eigen::Index n = L.rows();
    info_.method = FourierMethod::Dense;
    info_.n = n;
    info_.reason = "dense symmetric eigendecomposition (O(n^3) time, O(n^2) memory)";
    info_.kept = n;
    info_.complete = true;
    if (n == 0) return;

    Eigen::SelfAdjointEigenSolver<densematrix> solver(L);
    if (solver.info() != Eigen::Success) throw std::runtime_error("DenseGraphFourier: the eigendecomposition did not converge");
    theta_ = solver.eigenvalues();  // ascending
    U_ = solver.eigenvectors();
    info_.lo = theta_.minCoeff();
    info_.hi = theta_.maxCoeff();
    info_.psd = info_.lo >= -1e-10 * std::max(1.0, std::abs(info_.hi));
}

std::vector<Eigen::Index> DenseGraphFourier::spectralOrder() const {
    std::vector<Eigen::Index> idx(static_cast<std::size_t>(theta_.size()));
    std::iota(idx.begin(), idx.end(), Eigen::Index(0));
    return idx;  // theta is ascending already
}

namespace {
void checkRows(Eigen::Index rows, Eigen::Index expected, const char* what) {
    if (rows != expected)
        throw std::invalid_argument(std::string("DenseGraphFourier::") + what + ": got " + std::to_string(rows) + " rows, expected " +
                                    std::to_string(expected));
}
}  // namespace

DenseGraphFourier::densevector DenseGraphFourier::forward(const densevector& x) {
    checkRows(x.size(), size(), "forward");
    return U_.transpose() * x;
}
DenseGraphFourier::densematrix DenseGraphFourier::forward(const densematrix& X) {
    checkRows(X.rows(), size(), "forward");
    return U_.transpose() * X;
}
DenseGraphFourier::densevector DenseGraphFourier::backward(const densevector& xhat) {
    checkRows(xhat.size(), size(), "backward");
    return U_ * xhat;
}
DenseGraphFourier::densematrix DenseGraphFourier::backward(const densematrix& Xhat) {
    checkRows(Xhat.rows(), size(), "backward");
    return U_ * Xhat;
}

}  // namespace gsp
