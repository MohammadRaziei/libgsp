//
// Created by Mohammad on 7/24/2025
//

#ifndef LIBGSP_MATRIX_H
#define LIBGSP_MATRIX_H
#pragma once

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <vector>
#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <unsupported/Eigen/KroneckerProduct>

#include "libgsp/utils/Types.h"

namespace gsp::matrix {


template<typename Scalar, int Options, typename Index>
Eigen::SparseMatrix<Scalar, Options, Index> zeros(uint32_t size_x, uint32_t size_y) {
    Eigen::SparseMatrix<Scalar, Options, Index> matrix(size_x, size_y);
    matrix.setZero();
    return matrix;
}

// ---------- allocate ----------
template<typename Scalar, int Options, typename Index>
void allocate(Eigen::SparseMatrix<Scalar, Options, Index>& m,
              uint32_t rows, uint32_t cols) {
    m.resize(static_cast<Eigen::Index>(rows),
             static_cast<Eigen::Index>(cols));
}

template<typename Scalar, int Rows, int Cols, int Options, int MR, int MC>
void allocate(Eigen::Matrix<Scalar, Rows, Cols, Options, MR, MC>& m,
              uint32_t rows, uint32_t cols) {
    m.resize(static_cast<Eigen::Index>(rows),
             static_cast<Eigen::Index>(cols));
}

// ---------- fillZero ----------
template<typename Scalar, int Rows, int Cols, int Options, int MR, int MC>
void fillZero(Eigen::Matrix<Scalar, Rows, Cols, Options, MR, MC>& matrix) {
    matrix.setZero();
}

template<typename Scalar, int Options, typename Index>
void fillZero(Eigen::SparseMatrix<Scalar, Options, Index>& matrix) {
    matrix.setZero();
}

// ---------- Zeros ----------
template<typename Matrix>
Matrix zeros(uint32_t size_x, uint32_t size_y) {
    Matrix matrix(size_x, size_y);
    fillZero(matrix);
    return matrix;
}

// ---------- free ----------
template<typename Scalar, int Options, typename Index>
void free(Eigen::SparseMatrix<Scalar, Options, Index>& m) {
    m.resize(0, 0);
}

template<typename Scalar, int Rows, int Cols, int Options, int MR, int MC>
void free(Eigen::Matrix<Scalar, Rows, Cols, Options, MR, MC>& m) {
    m.resize(0, 0);
}

// ---------- setElement ----------
template<typename Scalar, int Options, typename Index>
void setElement(Eigen::SparseMatrix<Scalar, Options, Index>& m,
                uint32_t r, uint32_t c, Scalar el) {
    if (m.isCompressed()) m.uncompress();
    m.coeffRef(static_cast<Eigen::Index>(r),
               static_cast<Eigen::Index>(c)) = el;
}

template<typename Scalar, int Rows, int Cols, int Options, int MR, int MC>
void setElement(Eigen::Matrix<Scalar, Rows, Cols, Options, MR, MC>& m,
                uint32_t r, uint32_t c, Scalar el) {
    m(static_cast<Eigen::Index>(r),
      static_cast<Eigen::Index>(c)) = el;
}

// ---------- getElement ----------
template<typename Scalar, int Options, typename Index>
Scalar getElement(Eigen::SparseMatrix<Scalar, Options, Index>& m,
                  uint32_t r, uint32_t c) {
    return m.coeff(static_cast<Eigen::Index>(r),
                   static_cast<Eigen::Index>(c));
}

template<typename Scalar, int Rows, int Cols, int Options, int MR, int MC>
Scalar getElement(Eigen::Matrix<Scalar, Rows, Cols, Options, MR, MC>& m,
                  uint32_t r, uint32_t c) {
    return m(static_cast<Eigen::Index>(r),
             static_cast<Eigen::Index>(c));
}


template<typename Scalar, int Options, typename Index>
Eigen::SparseMatrix<Scalar, Options, Index> kron(const Eigen::SparseMatrix<Scalar, Options, Index>& a,
                                                 const Eigen::SparseMatrix<Scalar, Options, Index>& b) {
    return Eigen::KroneckerProductSparse(a, b);
}

template<typename Scalar, int Rows, int Cols, int Options, int MR, int MC>
Eigen::Matrix<Scalar, Rows, Cols, Options, MR, MC> kron(const Eigen::Matrix<Scalar, Rows, Cols, Options, MR, MC>& a,
                                                        const Eigen::Matrix<Scalar, Rows, Cols, Options, MR, MC>& b) {
    return Eigen::KroneckerProduct(a, b);
}


template<typename Scalar, int Options, typename Index>
Eigen::SparseMatrix<Scalar, Options, Index>
kronSum(const Eigen::SparseMatrix<Scalar, Options, Index>& A,
        const Eigen::SparseMatrix<Scalar, Options, Index>& B)
{
    using SpMat = Eigen::SparseMatrix<Scalar, Options, Index>;

    // Sparse identity matrices (do NOT use dense identity here).
    SpMat Ia(A.rows(), A.rows()); Ia.setIdentity();

    SpMat Ib(B.rows(), B.rows()); Ib.setIdentity();

    SpMat K = Eigen::kroneckerProduct(A, Ib).eval()
              + Eigen::kroneckerProduct(Ia, B).eval();

    return K;
}


template <typename DerivedA, typename DerivedB>
auto kronSum(const Eigen::MatrixBase<DerivedA>& A,
             const Eigen::MatrixBase<DerivedB>& B)
-> Eigen::Matrix<typename DerivedA::Scalar, Eigen::Dynamic, Eigen::Dynamic>
{
    using Scalar = typename DerivedA::Scalar;
    static_assert(std::is_same_v<Scalar, typename DerivedB::Scalar>,
                  "A and B must have the same scalar type.");

    // Kronecker sum is defined for square matrices
    assert(A.rows() == A.cols());
    assert(B.rows() == B.cols());

    const Eigen::Index n = A.rows();
    const Eigen::Index m = B.rows();

    Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic> Ia(n, n);
    Ia.setIdentity();

    Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic> Ib(m, m);
    Ib.setIdentity();

    return (Eigen::kroneckerProduct(A.derived(), Ib).eval()
            + Eigen::kroneckerProduct(Ia, B.derived()).eval());
}

/**
 * @brief Builds a compressed sparse matrix from unsorted triplets, directly in its own storage order.
 *
 * Eigen's setFromTriplets builds the transposed matrix and transposes it on assignment. That copy
 * is what GCC 15 flags with a false -Wstringop-overflow, so this fills the CSR (RowMajor) or
 * CSC (ColMajor) arrays itself and never assigns between storage orders. It is O(nnz + rows + cols):
 * two stable counting-sort passes (by inner index, then by outer index) and one merge pass, no
 * comparison sort. Duplicates are merged with dup(previous, next) in input order, like Eigen does.
 *
 * @tparam Order Eigen::RowMajor or Eigen::ColMajor.
 * @param rows Number of rows.
 * @param cols Number of columns.
 * @param begin First triplet. Needs row(), col() and value(); must be a forward iterator (read twice).
 * @param end One past the last triplet. Every entry must lie inside rows x cols.
 * @param dup Merges two values at the same position: Scalar dup(Scalar previous, Scalar next).
 */
template<int Order, typename Iterator, typename DupFunctor>
auto sparseFromTriplets(Eigen::Index rows, Eigen::Index cols, Iterator begin, Iterator end, DupFunctor dup) {
    using Scalar = std::decay_t<decltype(begin->value())>;
    using Sparse = Eigen::SparseMatrix<Scalar, Order>;
    using Index = typename Sparse::StorageIndex;
    constexpr bool row_major = (Order == Eigen::RowMajor);
    const auto outer_size = static_cast<std::size_t>(row_major ? rows : cols);
    const auto inner_size = static_cast<std::size_t>(row_major ? cols : rows);
    const auto outer_of = [](const auto& t) { return static_cast<std::size_t>(row_major ? t.row() : t.col()); };
    const auto inner_of = [](const auto& t) { return static_cast<std::size_t>(row_major ? t.col() : t.row()); };

    Sparse result(rows, cols);
    const auto count = static_cast<std::size_t>(std::distance(begin, end));
    if (count == 0) return result;
    if (count > static_cast<std::size_t>(Eigen::NumTraits<Index>::highest())) {
        throw std::length_error("sparseFromTriplets: too many entries for the storage index type");
    }

    // 1. count the entries per inner index and per outer index in one sweep over the input
    std::vector<Index> inner_pos(inner_size + 1, 0), outer_start(outer_size + 1, 0);
    for (Iterator it = begin; it != end; ++it) {
        eigen_assert(it->row() >= 0 && it->row() < rows && it->col() >= 0 && it->col() < cols);
        ++inner_pos[inner_of(*it) + 1];
        ++outer_start[outer_of(*it) + 1];
    }
    std::partial_sum(inner_pos.begin(), inner_pos.end(), inner_pos.begin());
    std::partial_sum(outer_start.begin(), outer_start.end(), outer_start.begin());

    // 2. stable scatter of (outer index, value) into buckets by inner index
    std::vector<Index> tmp_outer(count);
    std::vector<Scalar> tmp_value(count);
    for (Iterator it = begin; it != end; ++it) {
        const auto k = static_cast<std::size_t>(inner_pos[inner_of(*it)]++);
        tmp_outer[k] = static_cast<Index>(outer_of(*it));
        tmp_value[k] = it->value();
    }

    // 3. walk the inner buckets in order and scatter into the matrix's own arrays, bucketed by
    //    outer index: each outer vector comes out sorted by inner index, equal positions keep
    //    their input order (no assignment between storage orders happens, hence no transposed copy)
    result.resizeNonZeros(static_cast<Eigen::Index>(count));
    Index* out_outer = result.outerIndexPtr();   // all zero after construction
    Index* out_inner = result.innerIndexPtr();
    Scalar* out_value = result.valuePtr();
    std::vector<Index> outer_pos(outer_start.begin(), outer_start.end() - 1);
    std::size_t k = 0;
    for (std::size_t i = 0; i < inner_size; ++i) {
        // after step 2, inner_pos[i] is the end of inner bucket i
        for (const auto stop = static_cast<std::size_t>(inner_pos[i]); k < stop; ++k) {
            const auto p = static_cast<std::size_t>(outer_pos[static_cast<std::size_t>(tmp_outer[k])]++);
            out_inner[p] = static_cast<Index>(i);
            out_value[p] = tmp_value[k];
        }
    }

    // 4. merge equal positions inside each outer vector (they are adjacent now), compacting in place
    std::size_t nnz = 0;
    for (std::size_t o = 0; o < outer_size; ++o) {
        const auto stop = static_cast<std::size_t>(outer_start[o + 1]);
        const std::size_t first = nnz;
        for (std::size_t q = static_cast<std::size_t>(outer_start[o]); q < stop; ++q) {
            if (nnz > first && out_inner[nnz - 1] == out_inner[q]) {
                out_value[nnz - 1] = dup(out_value[nnz - 1], out_value[q]);
            } else {
                out_inner[nnz] = out_inner[q];
                out_value[nnz] = out_value[q];
                ++nnz;
            }
        }
        out_outer[o + 1] = static_cast<Index>(nnz);
    }
    result.data().resize(static_cast<Eigen::Index>(nnz));
    return result;
}

/** @brief sparseFromTriplets with Eigen's default merge: values at the same position are summed. */
template<int Order, typename Iterator>
auto sparseFromTriplets(Eigen::Index rows, Eigen::Index cols, Iterator begin, Iterator end) {
    using Scalar = std::decay_t<decltype(begin->value())>;
    return sparseFromTriplets<Order>(rows, cols, begin, end, [](Scalar previous, Scalar next) { return previous + next; });
}

/** @brief sparseFromTriplets over a whole vector of triplets. */
template<int Order, typename Scalar, typename DupFunctor>
Eigen::SparseMatrix<Scalar, Order>
sparseFromTriplets(Eigen::Index rows, Eigen::Index cols, const std::vector<Eigen::Triplet<Scalar>>& triplets, DupFunctor dup) {
    return sparseFromTriplets<Order>(rows, cols, triplets.begin(), triplets.end(), dup);
}

/** @brief Vector overload with the default merge (sum). */
template<int Order, typename Scalar>
Eigen::SparseMatrix<Scalar, Order>
sparseFromTriplets(Eigen::Index rows, Eigen::Index cols, const std::vector<Eigen::Triplet<Scalar>>& triplets) {
    return sparseFromTriplets<Order>(rows, cols, triplets.begin(), triplets.end());
}

template<typename Scalar, int Options, typename Index>
void transposeInplace(Eigen::SparseMatrix<Scalar, Options, Index>& mat) {
    mat = mat.transpose();
}

template<typename Scalar, int Rows, int Cols, int Options, int MR, int MC>
void transposeInplace(Eigen::Matrix<Scalar, Rows, Cols, Options, MR, MC>& mat) {
    mat.transposeInPlace();
}

// Implementation for Dense matrices
template <typename Scalar, int Rows, int Cols, int Options, int MaxRows, int MaxCols>
Scalar maxCoeff(const Eigen::Matrix<Scalar, Rows, Cols, Options, MaxRows, MaxCols>& mat) {
    return mat.maxCoeff();
}

// Implementation for Sparse matrices
template <typename Scalar, int Options, typename StorageIndex>
Scalar maxCoeff(const Eigen::SparseMatrix<Scalar, Options, StorageIndex>& mat) {
    Scalar max_val = std::numeric_limits<Scalar>::lowest();
    for (int k = 0; k < mat.outerSize(); ++k) {
        for (typename Eigen::SparseMatrix<Scalar, Options, StorageIndex>::InnerIterator it(mat, k); it; ++it) {
            if (it.value() > max_val) {
                max_val = it.value();
            }
        }
    }
    return max_val;
}





/**
 * @brief Applies a function element-wise to a Dense matrix in-place.
 *
 * @tparam Derived The type of the input matrix (e.g., MatrixXd).
 * @tparam Func The type of the callable function (lambda, functor, etc.).
 * @tparam Args Variadic types for additional arguments to pass to the function.
 * @param matrix Input dense matrix (modified in-place).
 * @param func The function to apply: Scalar func(Scalar, Args...).
 * @param args Additional arguments to forward to the function.
 */
    template <typename Derived, typename Func, typename... Args>
    void arrayfunInplace(Eigen::MatrixBase<Derived>& matrix, Func&& func, Args&&... args) {
        // Static assertion to ensure the scalar type is floating point
        static_assert(std::is_floating_point<typename Derived::Scalar>::value,
                      "Scalar type must be floating point (float or double).");

        // Efficiently iterate over the data using Eigen's raw data access
        // Note: We use .derived() to access the actual object type
        auto* data_ptr = matrix.derived().data();
        const auto size = matrix.derived().size();

        for (Eigen::Index i = 0; i < size; ++i) {
            data_ptr[i] = func(data_ptr[i], std::forward<Args>(args)...);
        }
    }

/**
 * @brief Applies a function element-wise to a Sparse matrix in-place.
 *
 * This function iterates only over non-zero elements, preserving sparsity.
 *
 * @tparam Scalar The scalar type.
 * @tparam Options The storage options (ColMajor, RowMajor).
 * @tparam StorageIndex The index type.
 * @tparam Func The type of the callable function.
 * @tparam Args Variadic types for additional arguments.
 * @param matrix Input sparse matrix (modified in-place).
 * @param func The function to apply: Scalar func(Scalar, Args...).
 * @param args Additional arguments to forward to the function.
 */
    template <typename Scalar, int Options, typename StorageIndex, typename Func, typename... Args>
    void arrayfunInplace(Eigen::SparseMatrix<Scalar, Options, StorageIndex>& matrix,
                         Func&& func, Args&&... args) {

        // Static assertion to ensure the scalar type is floating point
        static_assert(std::is_floating_point<Scalar>::value,
                      "Scalar type must be floating point (float or double).");

        using SparseMatrixType = Eigen::SparseMatrix<Scalar, Options, StorageIndex>;

        // Iterate over non-zero elements
        for (int k = 0; k < matrix.outerSize(); ++k) {
            for (typename SparseMatrixType::InnerIterator it(matrix, k); it; ++it) {
                // Apply the function to the value
                it.valueRef() = func(it.value(), std::forward<Args>(args)...);
            }
        }
    }




/**
 * @brief Applies a function element-wise to a Dense matrix (similar to MATLAB's arrayfun).
 *
 * @tparam Derived The type of the input matrix (e.g., MatrixXd).
 * @tparam Func The type of the callable function.
 * @tparam Args Variadic types for additional arguments.
 * @param matrix Input dense matrix.
 * @param func The function to apply: Scalar func(Scalar, Args...).
 * @param args Additional arguments to forward to the function.
 * @return Derived The resulting matrix with the same type as input.
 */
    template <typename Derived, typename Func, typename... Args>
    Derived arrayfun(const Eigen::MatrixBase<Derived>& matrix, Func&& func, Args&&... args) {
        // Create a copy of the matrix
        Derived result = matrix.derived();

        // Call the in-place version on the copy
        arrayfunInplace(result, std::forward<Func>(func), std::forward<Args>(args)...);

        return result;
    }

/**
 * @brief Applies a function element-wise to a Sparse matrix.
 *
 * @tparam Scalar The scalar type.
 * @tparam Options The storage options (ColMajor, RowMajor).
 * @tparam StorageIndex The index type.
 * @tparam Func The type of the callable function.
 * @tparam Args Variadic types for additional arguments.
 * @param matrix Input sparse matrix.
 * @param func The function to apply: Scalar func(Scalar, Args...).
 * @param args Additional arguments to forward to the function.
 * @return Eigen::SparseMatrix<Scalar, Options, StorageIndex> The resulting sparse matrix.
 */
    template <typename Scalar, int Options, typename StorageIndex, typename Func, typename... Args>
    Eigen::SparseMatrix<Scalar, Options, StorageIndex> arrayfun(
            const Eigen::SparseMatrix<Scalar, Options, StorageIndex>& matrix,
            Func&& func, Args&&... args) {

        // Create a copy of the matrix
        Eigen::SparseMatrix<Scalar, Options, StorageIndex> result = matrix;

        // Call the in-place version on the copy
        arrayfunInplace(result, std::forward<Func>(func), std::forward<Args>(args)...);

        return result;
    }

} // namespace gsp::matrix


#endif // LIBGSP_MATRIX_H
