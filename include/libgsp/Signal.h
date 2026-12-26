#ifndef LIBGSP_SIGNAL_H
#define LIBGSP_SIGNAL_H
#pragma once

#include "libgsp/utils/Export.h"
#include <algorithm>
#include <functional>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include <Eigen/Sparse>
#include <Eigen/Dense>

#include "libgsp/utils/Logging.h"

namespace gsp {

// SignalMask: one-dimensional boolean mask stored as sparse complement.
// Meaning: "true" values are implicit (default), "false" values are stored.
// Meaning: logical true is the default (implicit); positions that are false are stored as 1 in sparse.
class GSP_API SignalMask {
public:
    using SparseComplementMask = Eigen::SparseVector<uint8_t>; // 1 where mask == false
    using DenseMask            = Eigen::VectorX<uint8_t>;       // each entry: 0 or 1

    explicit SignalMask(uint32_t size = 0);
    SignalMask(const std::initializer_list<uint8_t>& vec);
    SignalMask(uint32_t size, const std::initializer_list<std::pair<uint32_t, bool>>& mask);

    void resize(uint32_t size);

    // Element access (bool API)
    void set(uint32_t idx, bool value);   // value=true  -> remove from complement; value=false -> store 1 in complement
    bool at(uint32_t idx) const;         // returns true if NOT present in complement

    // Set entire mask from a dense 0/1 vector (1=true, 0=false)
    void setMask(const DenseMask& mask);


    // Set directly from sparse complement (1 where mask=false)
    void setComplementMask(const SparseComplementMask& complement);

    SignalMask operator+(const SignalMask& other) const;

    SignalMask& operator+=(const SignalMask& other);

    // An output is missing when a missing input contributes to it (a non-zero coefficient of A).
    template <typename Scalar>
    SignalMask& imul(const Eigen::SparseMatrix<Scalar>& A) {
        checkCols(A.cols());

        std::vector<Eigen::Index> rows;
        for (SparseComplementMask::InnerIterator it(sparse_complement_); it; ++it) {
            for (typename Eigen::SparseMatrix<Scalar>::InnerIterator jt(A, it.index()); jt; ++jt) {
                if (jt.value() != Scalar(0)) rows.push_back(jt.row());
            }
        }
        std::sort(rows.begin(), rows.end());
        rows.erase(std::unique(rows.begin(), rows.end()), rows.end());

        assign(A.rows(), rows);
        return *this;
    }

    template <typename Scalar>
    SignalMask& imul(const Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>& A) {
        checkCols(A.cols());

        std::vector<Eigen::Index> rows;
        for (Eigen::Index row = 0; row < A.rows(); ++row) {
            for (SparseComplementMask::InnerIterator it(sparse_complement_); it; ++it) {
                if (A(row, it.index()) != Scalar(0)) {
                    rows.push_back(row);
                    break;
                }
            }
        }

        assign(A.rows(), rows);
        return *this;
    }

    template <typename Scalar>
    SignalMask mul(const Eigen::SparseMatrix<Scalar>& A) const {
        SignalMask out = *this;
        out.imul(A);
        return out;
    }

    template <typename Scalar>
    SignalMask mul(const Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>& A) const {
        SignalMask out = *this;
        out.imul(A);
        return out;
    }

    std::string str() const;
    explicit operator std::string() const { return str(); }

    // Getters
    [[nodiscard]] const SparseComplementMask& complement() const { return sparse_complement_; }
    [[nodiscard]] uint32_t size() const {  return size_; }

    [[nodiscard]] uint32_t nnz() const;

private:
    void checkCols(Eigen::Index cols) const {
        if (cols != static_cast<Eigen::Index>(size_)) {
            throw std::invalid_argument("SignalMask::imul: size mismatch with A.cols()");
        }
    }

    // `missing` is sorted and has no duplicates, as insertBack requires
    void assign(Eigen::Index size, const std::vector<Eigen::Index>& missing) {
        resize(static_cast<uint32_t>(size));
        sparse_complement_.reserve(static_cast<Eigen::Index>(missing.size()));
        for (const Eigen::Index idx : missing) sparse_complement_.insertBack(idx) = uint8_t(1);
    }

    uint32_t size_{0};
    SparseComplementMask sparse_complement_;
    inline static gsp::logging::Logger logger_ = gsp::logging::getLogger("SignalMask");   // one for all objects: they stay assignable
};


inline std::ostream& operator<<(std::ostream& os, const SignalMask& mask) {
    return os << mask.str();
}

template <typename T>
class Signal {
public:
    using VectorT = Eigen::Matrix<T, Eigen::Dynamic, 1>;
    using type = T;

    // --- Constructors ---
    explicit Signal(int size = 0)
        : signal_(size), mask_(size) {
        signal_.setZero();
    }

    Signal(const VectorT& vec)
        : signal_(vec), mask_(vec.size()) {}

    Signal(const VectorT& vec, const SignalMask& mask)
        : signal_(vec), mask_(mask) {
            if (mask.size() != vec.size()) {
                const std::string msg = httpp::str_cat("Signal size mismatch: ", vec.size(), " != ", mask.size());
                GSP_LOG(logger_, error) << msg;
                throw std::invalid_argument(msg);
            }
            applyMask();
        }

    Signal(const std::initializer_list<T>& vec)
        : signal_(Eigen::Map<const VectorT>(vec.begin(), static_cast<uint32_t>(vec.size()))),
          mask_(vec.size()) {}

    Signal(const std::initializer_list<T>& vec, const std::initializer_list<std::pair<uint32_t, bool>>& mask)
       : signal_(Eigen::Map<const VectorT>(vec.begin(), static_cast<uint32_t>(vec.size()))),
         mask_(static_cast<uint32_t>(vec.size()), mask) {
        applyMask();
    }

    Signal(const std::initializer_list<T>& vec, const std::initializer_list<uint8_t>& mask)
        : signal_(Eigen::Map<const VectorT>(vec.begin(), static_cast<uint32_t>(vec.size()))),
          mask_(mask) {
        if (vec.size() != mask.size()) {
            const std::string msg = httpp::str_cat("Signal size mismatch: ", vec.size(), " != ", mask.size());
            GSP_LOG(logger_, error) << msg;
            throw std::invalid_argument(msg);
        }
        applyMask();
    }

    Signal(const std::vector<T>& vec)
        : signal_(Eigen::Map<const VectorT>(vec.data(), vec.size())), mask_(vec.size()) {}

    Signal(const std::vector<std::optional<T>>& vec_opt) {
        resize(static_cast<int>(vec_opt.size()));
        for (int i = 0; i < size(); ++i) {
            if (vec_opt[i].has_value()) {
                signal_(i) = *vec_opt[i];
                // _mask.set(i, true);
            } else {
                signal_(i) = T{};
                mask_.set(i, false);
            }
        }
    }

    // A copy with another value type. The mask and the values behind it are kept.
    template <class U>
    [[nodiscard]] Signal<U> astype() const {
        Signal<U> out(typename Signal<U>::VectorT(signal_.template cast<U>()));
        out.setMask(mask_);
        return out;
    }

    // --- Core API ---
    void resize(int n) {
        signal_.resize(n);
        signal_.setZero();
        mask_.resize(n);
    }

    [[nodiscard]] uint32_t size() const { return static_cast<uint32_t>(signal_.size()); }

    // mask API
    void setMask(SignalMask m) {
        if (m.size() != size()) {
            const std::string msg = httpp::str_cat("setMask: size mismatch ", size(), " != ", m.size());
            GSP_LOG(logger_, error) << msg;
            throw std::invalid_argument(msg);
        }
        mask_ = std::move(m);
    }

    void setMask(uint32_t idx, bool value) {
        mask_.set(idx, value);
    }

    void setComplementMask(const SignalMask::SparseComplementMask& m) {
        if (m.size() != signal_.size()) {
            const std::string msg = httpp::str_cat("setComplementMask: size mismatch ", size(), " != ", m.size());
            GSP_LOG(logger_, error) << msg;
            throw std::invalid_argument(msg);
        }
        mask_.setComplementMask(m);
    }

    [[nodiscard]] const SignalMask& mask() const { return mask_; }

    [[nodiscard]] bool mask(uint32_t idx) const { return mask_.at(idx); }


    const T& operator[](uint32_t idx) const {
        checkIndex(idx);
        return signal_(idx);
    }

    T& operator[](uint32_t idx) {
        checkIndex(idx);
        return signal_(idx);
    }

    // vector API
    const VectorT& signal() const { return signal_; }
    // The values are writable, the length is not: it stays equal to the size of the mask (see resize)
    Eigen::Ref<VectorT> signal() { return signal_; }

    T signal(uint32_t idx) const { checkIndex(idx); return signal_(idx); }
    T& signal(uint32_t idx) { checkIndex(idx); return signal_(idx); }


    // Dereference operator
    Eigen::Ref<VectorT> operator*() {
        return signal_;
    }
    const VectorT& operator*() const {
        return signal_;
    }
    // Pointer operator (read only)
    const VectorT* operator->() const {
        return &signal_;
    }


    std::vector<std::optional<T>> vector() const {
        std::vector<std::optional<T>> out(size());
        for (int i = 0; i < size(); ++i) {
            out[i] = mask_.at(i) ? std::optional<T>(signal_(i)) : std::nullopt;
        }
        return out;
    }

    // ---- sampling ----

    /// The observed values only (mask true), in node order: length |S|.
    VectorT compact() const {
        VectorT out(size());
        Eigen::Index count = 0;
        for (uint32_t i = 0; i < size(); ++i)
            if (mask_.at(i)) out(count++) = signal_(i);
        out.conservativeResize(count);
        return out;
    }

    /// The inverse of compact(): a signal of length n holding values(k) at nodes[k]; every other node is masked.
    static Signal expand(const VectorT& values, const std::vector<Eigen::Index>& nodes, Eigen::Index n) {
        if (values.size() != static_cast<Eigen::Index>(nodes.size()))
            throw std::invalid_argument("Signal::expand: one value per node is needed.");
        Signal out(VectorT(VectorT::Zero(n)));
        for (Eigen::Index i = 0; i < n; ++i) out.mask_.set(static_cast<uint32_t>(i), false);
        for (std::size_t k = 0; k < nodes.size(); ++k) {
            const Eigen::Index i = nodes[k];
            if (i < 0 || i >= n) throw std::out_of_range("Signal::expand: node index out of range.");
            if (out.mask_.at(static_cast<uint32_t>(i))) throw std::invalid_argument("Signal::expand: repeated node.");
            out.signal_(i) = values(static_cast<Eigen::Index>(k));
            out.mask_.set(static_cast<uint32_t>(i), true);
        }
        return out;
    }

    // element API
    Signal& set(int idx, const std::optional<T>& value) {
        checkIndex(idx);
        if (value) {
            signal_(idx) = *value;
            mask_.set(idx, true);
        } else {
            mask_.set(idx, false);
            signal_(idx) = T{};
        }
        return *this;
    }

    std::optional<T> get(int idx) const {
        checkIndex(idx);
        return mask_.at(idx) ? std::optional<T>(signal_(idx)) : std::nullopt;
    }

    Signal<T> mul(const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>& M) const {
        Signal<T> out(*this);
        out.imul(M);
        return out;
    }

    // Out-of-place multiply (sparse)
    Signal<T> mul(const Eigen::SparseMatrix<T>& M) const {
        Signal<T> out(*this);
        out.imul(M);
        return out;
    }

    // In-place multiply (dense)
    Signal<T>& imul(const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>& M) {
        return multiply(M);
    }

    // In-place multiply (sparse)
    Signal<T>& imul(const Eigen::SparseMatrix<T>& M) {
        return multiply(M);
    }


    Signal<T> operator*(const Signal<T>& other) const {
        checkSameSize(other);
        VectorT out(signal_.array() * other.signal_.array());
        return Signal<T>(out, mask_ + other.mask_);
    }

    Signal<T> operator+(const Signal<T>& other) const {
        checkSameSize(other);
        return Signal<T>(signal_ + other.signal_, mask_ + other.mask_);
    }

    Signal<T> operator-(const Signal<T>& other) const {
        checkSameSize(other);
        return Signal<T>(signal_ - other.signal_, mask_ + other.mask_);
    }

    Signal<T> operator/(const Signal<T>& other) const {
        Signal<T> out(*this);
        out /= other;
        return out;
    }

    Signal<T>& operator*=(const Signal<T>& other) {
        checkSameSize(other);
        signal_.array() *= other.signal_.array();  // (`*=` of two vectors would be a matrix product, which is not defined for them)
        mask_ += other.mask_;
        return applyMask();
    }

    Signal<T>& operator+=(const Signal<T>& other) {
        checkSameSize(other);
        signal_ += other.signal_;
        mask_ += other.mask_;
        return applyMask();
    }

    Signal<T>& operator-=(const Signal<T>& other) {
        checkSameSize(other);
        signal_ -= other.signal_;
        mask_ += other.mask_;
        return applyMask();
    }

    // Missing samples are not divided. An integer division of a present sample by zero throws; floating point follows IEEE.
    Signal<T>& operator/=(const Signal<T>& other) {
        checkSameSize(other);
        const SignalMask mask = mask_ + other.mask_;
        VectorT divisor = other.signal_;
        for (SignalMask::SparseComplementMask::InnerIterator it(mask.complement()); it; ++it) {
            divisor(it.index()) = T(1);
        }
        if constexpr (std::is_integral_v<T>) {
            if ((divisor.array() == T(0)).any()) {
                const std::string msg = "Signal: integer division by zero";
                GSP_LOG(logger_, error) << msg;
                throw std::domain_error(msg);
            }
        }
        signal_.array() /= divisor.array();
        mask_ = mask;
        return applyMask();
    }

    explicit operator std::string() const {
        return str();
    }

    // Apply a unary function element-wise, preserving the mask.
    // Accepts any callable (e.g. lambda, functor, std::function).
    template <typename Func>
    auto apply(const Func& func) const -> Signal<typename std::invoke_result_t<Func, const T&>> {
        using outT = typename std::invoke_result_t<Func, const T&>;
        Eigen::Matrix<outT, Eigen::Dynamic, 1> sig_out(size());
        for (int i = 0; i < size(); ++i) {
            if (mask_.at(i)) {
                sig_out(i) = func(signal_(i));
            }
        }
        return Signal<outT>(sig_out, mask_);
    }

    template <typename Func>
    Signal<T>& applyInplace(const Func& func) {
        static_assert(std::is_same_v<T, typename std::invoke_result_t<Func, const T&>>);
        for (int i = 0; i < size(); ++i) {
            if (mask_.at(i)) {
                signal_(i) = func(signal_(i));
            }
        }
        return *this;
    }

    // applyMask masked-out elements (set them to zero)
    Signal<T>& applyMask() {
        for (SignalMask::SparseComplementMask::InnerIterator it(mask_.complement()); it; ++it) {
            signal_(it.index()) = T{};
        }
        return *this;
    }

    // A copy with the missing samples zeroed; this signal is not changed
    [[nodiscard]] Signal<T> masked() const {
        Signal<T> out(*this);
        out.applyMask();
        return out;
    }

    Signal<T> compressed() const {
        Signal<T> out(mask_.nnz());
        for (uint32_t i = 0, j = 0; i < size(); ++i) {
            if (mask_.at(i)) {
                out.set(j++, signal_(i));
            }
        }
        return out;
    }

    // pretty-print
    [[nodiscard]] std::string str() const {
        std::string buf;
        httpp::str_cat_to(buf, "[");
        for (int i = 0; i < size(); ++i) {
            buf += mask_.at(i) ? httpp::str_cat(signal_(i)) : "n";
            if (i + 1 < size()) httpp::str_cat_to(buf, ", ");
        }
        httpp::str_cat_to(buf, "]'");
        return buf;
    }

private:
    // An index or a size that is wrong is an error that says so, not an out-of-bounds read or write of the Eigen vector (which
    // is unchecked once NDEBUG is defined).
    void checkIndex(int64_t idx) const {
        if (idx < 0 || idx >= static_cast<int64_t>(size())) {
            const std::string msg = httpp::str_cat("Signal index ", idx, " is out of range for size ", size());
            GSP_LOG(logger_, error) << msg;
            throw std::out_of_range(msg);
        }
    }
    void checkSameSize(const Signal<T>& other) const {
        if (other.size() != size()) {
            const std::string msg = httpp::str_cat("Signal size mismatch: ", size(), " != ", other.size());
            GSP_LOG(logger_, error) << msg;
            throw std::invalid_argument(msg);
        }
    }
    void checkCols(int64_t cols) const {
        if (cols != static_cast<int64_t>(size())) {
            const std::string msg = httpp::str_cat("Signal of size ", size(), " cannot be multiplied by a matrix with ", cols, " columns");
            GSP_LOG(logger_, error) << msg;
            throw std::invalid_argument(msg);
        }
    }

    // Missing samples are zeroed first: a hidden NaN or Inf must not reach the present outputs through 0 * NaN
    template <typename Matrix>
    Signal<T>& multiply(const Matrix& M) {
        checkCols(M.cols());
        applyMask();
        mask_.imul(M);
        signal_ = M * signal_;
        return applyMask();
    }

    VectorT signal_;
    SignalMask mask_;
    inline static gsp::logging::Logger logger_ = gsp::logging::getLogger("Signal");
};

template <typename T, typename Func>
auto arrayfun(const gsp::Signal<T>& signal, Func&& func)
    -> gsp::Signal<std::invoke_result_t<std::decay_t<Func>, const T&>> {
    return signal.apply(std::forward<Func>(func));
}


namespace function {
template <typename T>
double todouble(T value) {
    return static_cast<double>(value);
}
}

template <typename T>
Signal<T> operator*(const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>& matrix, const Signal<T>& signal) {
    return signal.mul(matrix);
}
template <typename T>
Signal<T> operator*(const Eigen::SparseMatrix<T>& matrix, const Signal<T>& signal) {
    return signal.mul(matrix);
}

template <typename T>
std::ostream& operator<<(std::ostream& os, const Signal<T>& signal) {
    os << signal.str();
    return os;
}

} // namespace gsp

#endif  // LIBGSP_SIGNAL_H
