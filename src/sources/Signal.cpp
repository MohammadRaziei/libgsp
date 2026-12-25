//
// Created by Mohammad on 7/22/2025.
//

#include "libgsp/Signal.h"
#include "libgsp/utils/Logging.h"

#include <algorithm>
#include <iterator>
#include <vector>

using namespace gsp;


SignalMask::SignalMask(uint32_t size) {
    resize(size);
}

SignalMask::SignalMask(const std::initializer_list<uint8_t>& vec) {
    setMask(Eigen::Map<const DenseMask>(vec.begin(), static_cast<uint32_t>(vec.size())));
}

SignalMask::SignalMask(uint32_t size, const std::initializer_list<std::pair<uint32_t, bool>>& mask) {
    resize(size);
    for (const auto& [idx, value] : mask) {
        if (idx >= size) {
            std::string msg = httpp::str_cat("Invalid index ", idx, " in initializer list");
            GSP_LOG(logger_, error) << msg;
            throw std::out_of_range(msg);
        }
        if (!value) sparse_complement_.coeffRef(idx) = static_cast<uint8_t>(1);
    }
}


void SignalMask::resize(uint32_t size) {
    size_ = size;
    sparse_complement_.resize(size);
    sparse_complement_.setZero();
    // Note: no need to prune now; vector is empty
}

void SignalMask::set(uint32_t idx, bool value) {
    if (idx >= size_) {
        std::string msg = httpp::str_cat("Invalid index ", idx);
        GSP_LOG(logger_, error) << msg;
        throw std::out_of_range(msg);
    }

    if (value) {
        // logical true -> default -> ensure complement at idx is 0
        // the entry is removed, not only zeroed: every stored entry means "missing"
        if (sparse_complement_.coeff(idx)) {
            sparse_complement_.coeffRef(idx) = static_cast<uint8_t>(0);
            sparse_complement_.prune([](uint8_t v) { return v != 0; });
        }
    } else {
        // logical false -> store 1 in complement
        sparse_complement_.coeffRef(idx) = static_cast<uint8_t>(1);
    }
}

bool SignalMask::at(uint32_t idx) const {
    if (idx >= size_) {
        std::string msg = httpp::str_cat("Invalid index ", idx);
        GSP_LOG(logger_, error) << msg;
        throw std::out_of_range(msg);
    }
    // true iff not present (or zero) in complement
    return sparse_complement_.coeff(idx) == static_cast<uint8_t>(0);
}

void SignalMask::setMask(const DenseMask& mask) {
    resize(static_cast<int>(mask.size()));

    // complement = (mask == 0) ? 1 : 0  (vectorized)
    // Cast to integer type explicitly to avoid bool specialization pitfalls
    Eigen::VectorX<uint8_t> complement = (mask.array() == static_cast<uint8_t>(0))
                                           .template cast<uint8_t>();

    // Build sparse directly from dense 0/1
    sparse_complement_ = complement.sparseView(0 /*reference*/, 1 /*epsilon*/);
    // The epsilon=1 here is fine because entries are exactly 0 or 1 (nonzero threshold).
    // If you prefer the default, simply use: complement.sparseView();
}



void SignalMask::setComplementMask(const SparseComplementMask& complement) {
    resize(static_cast<int>(complement.size()));
    sparse_complement_ = complement;
    sparse_complement_.prune([](uint8_t v) { return v != 0; });
}

uint32_t SignalMask::nnz() const {
    return size_ - static_cast<uint32_t>(sparse_complement_.nonZeros());
}



SignalMask SignalMask::operator+(const SignalMask& other) const {
    SignalMask out(*this);
    return out += other;
}

SignalMask& SignalMask::operator+=(const SignalMask& other) {
    if (other.size() != size()) {
        const std::string msg = httpp::str_cat("size mismatched");
        GSP_LOG(logger_, error) << msg;
        throw std::invalid_argument(msg);
    }

    // linear merge of the two sorted index lists
    std::vector<Eigen::Index> missing;
    missing.reserve(static_cast<size_t>(sparse_complement_.nonZeros() + other.sparse_complement_.nonZeros()));
    const auto* a = sparse_complement_.innerIndexPtr();
    const auto* b = other.sparse_complement_.innerIndexPtr();
    std::set_union(a, a + sparse_complement_.nonZeros(), b, b + other.sparse_complement_.nonZeros(), std::back_inserter(missing));
    assign(size_, missing);
    return *this;
}


std::string SignalMask::str() const {
    std::string buf;
    httpp::str_cat_to(buf, "[");
    for (uint32_t i = 0; i < size_; ++i) {
        buf += at(i) ? "1" : "n";
        if (i + 1 < size_) {
            httpp::str_cat_to(buf, ", ");
        }
    }
    httpp::str_cat_to(buf, "]");
    return buf;
}