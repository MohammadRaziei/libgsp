// // Created by mohammad on 3/12/26.
//

#ifndef LIBGSP_GRAPHLEARNINGLOGDEGREES_H
#define LIBGSP_GRAPHLEARNINGLOGDEGREES_H

#pragma once

#include "libgsp/utils/Matrix.h"
#include "libgsp/utils/Logging.h"

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <vector>
#include <iostream>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <type_traits>
#include <limits>
#include <stdexcept>


namespace gsp {

// -----------------------------------------------------------------------------
// Main Class Definition
// -----------------------------------------------------------------------------

    template<typename MatrixType>
    class GraphLearningLogDegrees {
    public:
        using Scalar = typename std::decay_t<MatrixType>::Scalar;
        using Index = typename std::decay_t<MatrixType>::Index;

        // Optimization statistics.
        // `iterations` and `time` are always filled. The per-iteration vectors below are only
        // filled when setRecordStats(true) was called (they cost one extra pass over W per
        // iteration). Definitions follow GSPBox (gsp_learn_graph_log_degrees), evaluated on the
        // iterate at the start of each iteration:
        //   f_eval        = sum_ij Z_ij W_ij              (= 2 w'z over the upper triangle)
        //   g_eval        = -alpha * sum_i log(d_i),      d = W * 1
        //   h_eval        = beta*||w||^2 [+ c*||w - w0||^2]   (||w||^2 = ||W||_F^2 / 2)
        //   total_eval    = f + g + h
        //   pos_violation = -sum(min(0, w))
        struct Stats {
            std::vector<double> f_eval;
            std::vector<double> g_eval;
            std::vector<double> h_eval;
            std::vector<double> total_eval;
            std::vector<double> pos_violation;
            double time = 0.0;
            int iterations = 0;
        };

        // Result of theta_bounds(): theta is the value used to scale Z, [theta_min, theta_max]
        // are the bounds it is derived from (see gsp_compute_graph_learning_theta).
        struct ThetaBounds {
            double theta = 0.0;
            double theta_min = 0.0;
            double theta_max = 0.0;
        };

        // Constructor
        GraphLearningLogDegrees();

        // Setters for parameters
        GraphLearningLogDegrees<MatrixType>& setAlpha(Scalar a);

        GraphLearningLogDegrees<MatrixType>& setBeta(Scalar b);

        GraphLearningLogDegrees<MatrixType>& setMaxIterations(int max_it);

        GraphLearningLogDegrees<MatrixType>& setTolerance(Scalar tol);

        GraphLearningLogDegrees<MatrixType>& setStepSize(Scalar step);

        GraphLearningLogDegrees<MatrixType>& setVerbosity(int verb);

        GraphLearningLogDegrees<MatrixType>& setMaxWeight(Scalar max_w);

        // Record per-iteration f/g/h/total/pos_violation in Stats (default: off).
        GraphLearningLogDegrees<MatrixType>& setRecordStats(bool enable);

        // Set Initial W (Must be same type as Z)
        GraphLearningLogDegrees<MatrixType>& setInitialW(const MatrixType &W_init);

        // Set Prior (W0 and c)
        GraphLearningLogDegrees<MatrixType>& setPrior(const MatrixType &W0, Scalar c);

        // Main computation function
        // Input type and Output type are strictly the same (MatrixType)
        MatrixType compute(const MatrixType &Z);

        // GSPBox recipe: theta = calc_theta(Z, k); W = compute(theta * Z) with alpha = beta = 1.
        // The theta bounds are derived for alpha = beta = 1 (the neighbour count depends only on
        // theta / sqrt(alpha*beta)), so for this call alpha and beta are forced to 1 and the values
        // configured on this object are restored afterwards. Other settings (prior, max weight,
        // tolerance, ...) are honoured. For other alpha/beta call compute() with a scaled Z.
        MatrixType autoCompute(const MatrixType &Z_input, int k);

            // Get statistics
        Stats getStats() const;

    public:
        // Proximal operator of -sum(log(.)): element-wise (x + sqrt(x^2 + 4*gamma)) / 2.
        // Works on any dense matrix/vector expression.
        template<typename Derived>
        static typename Derived::PlainObject prox_sum_log(const Eigen::MatrixBase<Derived> &X, Scalar gamma);

        // Scale factor theta for Z such that each node ends up with about k neighbours
        // (gsp_compute_graph_learning_theta). Throws std::invalid_argument if k < 1 or if k is
        // larger than the number of neighbours available in every row.
        //
        // Z is the matrix of squared distances. Dense Z: every off-diagonal entry is a neighbour.
        // Sparse Z: only the stored entries of a row are neighbours (rows may differ in length; a
        // position is averaged over the rows that have it). With is_sorted = true Z is a plain
        // n x m matrix of neighbour distances (e.g. from a KNN search) without a diagonal.
        double calc_theta(const MatrixType& Z_input, int k, bool geom_mean = false, bool is_sorted = false) const;
        ThetaBounds theta_bounds(const MatrixType& Z_input, int k, bool geom_mean = false, bool is_sorted = false) const;

    private:
        gsp::logging::Logger logger_ = gsp::logging::getLogger("GraphLearningLogDegrees");
        // Parameters
        Scalar alpha_;
        Scalar beta_;
        uint32_t maxit_;
        Scalar tol_;
        Scalar step_size_;
        int verbosity_;
        Scalar max_w_;
        bool record_stats_;

        // Prior parameters
        bool has_prior_;
        Scalar prior_c_;
        MatrixType W0_;

        // Internal state
        bool has_init_;
        MatrixType W_init_;
        Stats stats_;

        // Helper functions
        Scalar lin_map(Scalar x, Scalar out_min, Scalar out_max, Scalar in_min, Scalar in_max);

        // Appends the objective terms of the current iterate W to stats_ (only if recording).
        void recordStats(const MatrixType& W, const MatrixType& Z, const MatrixType* W0);
    };













    namespace detail {


        // -------------------------------------------------------------------------
        // Helper: applyMaskFromZ
        // Applies the structure of Z to matrix M (both must be same type).
        // Dense: Returns M directly.
        // Sparse: Returns M masked by the non-zero pattern of Z.
        // -------------------------------------------------------------------------

        // 1. Dense Version
        template<typename Derived>
        Derived applyMaskFromZ(const Eigen::MatrixBase<Derived> &, const Eigen::MatrixBase<Derived> &M) {
            // For dense matrices, the structure is full.
            // We create a copy, zero the diagonal, and return it.
            Derived res = M.derived();
            res.diagonal().setZero();
            return res;
        }

        template<typename Scalar, int Options, typename StorageIndex, typename Derived>
        Derived applyMaskFromZ(
                const Eigen::SparseMatrix<Scalar, Options, StorageIndex> &Z,
                const Eigen::MatrixBase<Derived> &M)
        {
            using SparseMat = Eigen::SparseMatrix<Scalar, Options, StorageIndex>;

            Derived result(Z.rows(), Z.cols());
            result.setZero();

            // Iterate over Z to find the pattern
            for (int k = 0; k < Z.outerSize(); ++k) {
                for (typename SparseMat::InnerIterator it(Z, k); it; ++it) {
                    if (it.row() == it.col()) continue;
                    // Get the value from M at the same position
                    Scalar val = M(it.row(), it.col());
                    // set into result
                    result(it.row(), it.col()) = val;
                }
            }

            return result;
        }

        // 2. Sparse Version
        template<typename Scalar, int Options, typename StorageIndex>
        Eigen::SparseMatrix<Scalar, Options, StorageIndex>
        applyMaskFromZ(const Eigen::SparseMatrix<Scalar, Options, StorageIndex> &Z,
                       const Eigen::SparseMatrix<Scalar, Options, StorageIndex> &M) {

            using SparseMat = Eigen::SparseMatrix<Scalar, Options, StorageIndex>;

            SparseMat result(Z.rows(), Z.cols());

            // Reserve memory assuming similar sparsity to Z
            result.reserve(Z.nonZeros());

            // Iterate over Z to find the pattern
            for (int k = 0; k < Z.outerSize(); ++k) {
                for (typename SparseMat::InnerIterator it(Z, k); it; ++it) {
                    if (it.row() == it.col()) continue;
                    // Get the value from M at the same position
                    // coeffRef is efficient here if we are sure the index exists in M,
                    // but to be safe and generic (in case M is slightly different),
                    // we use coeff. However, since M is same type, let's assume structure matches or use coeff.
                    Scalar val = M.coeff(it.row(), it.col());

                    // Insert into result
                    result.insert(it.row(), it.col()) = val;
                }
            }

            return result;
        }
    } // namespace detail





// -----------------------------------------------------------------------------
// Implementation Section
// -----------------------------------------------------------------------------

    template<typename MatrixType>
    GraphLearningLogDegrees<MatrixType>::GraphLearningLogDegrees()
            : alpha_(1.0), beta_(1.0), maxit_(1000), tol_(1e-5),
              step_size_(0.5), verbosity_(1), max_w_(std::numeric_limits<Scalar>::infinity()),
              record_stats_(false), has_prior_(false), prior_c_(0.0), has_init_(false) {}

// Setters
    template<typename MatrixType>
    GraphLearningLogDegrees<MatrixType>& GraphLearningLogDegrees<MatrixType>::setAlpha(Scalar a) {
        assert(a > 0 && "Alpha must be positive");
        alpha_ = a;
        return *this;
    }

    template<typename MatrixType>
    GraphLearningLogDegrees<MatrixType>& GraphLearningLogDegrees<MatrixType>::setBeta(Scalar b) {
        assert(b > 0 && "Beta must be positive");
        beta_ = b;
        return *this;
    }

    template<typename MatrixType>
    GraphLearningLogDegrees<MatrixType>& GraphLearningLogDegrees<MatrixType>::setMaxIterations(int max_it) { maxit_ = max_it; return *this; }

    template<typename MatrixType>
    GraphLearningLogDegrees<MatrixType>& GraphLearningLogDegrees<MatrixType>::setTolerance(Scalar tol) { tol_ = tol; return *this; }

    template<typename MatrixType>
    GraphLearningLogDegrees<MatrixType>& GraphLearningLogDegrees<MatrixType>::setStepSize(Scalar step) { step_size_ = step; return *this; }

    template<typename MatrixType>
    GraphLearningLogDegrees<MatrixType>& GraphLearningLogDegrees<MatrixType>::setVerbosity(int verb) { verbosity_ = verb; return *this; }

    template<typename MatrixType>
    GraphLearningLogDegrees<MatrixType>& GraphLearningLogDegrees<MatrixType>::setMaxWeight(Scalar max_w) { max_w_ = max_w; return *this; }

    template<typename MatrixType>
    GraphLearningLogDegrees<MatrixType>& GraphLearningLogDegrees<MatrixType>::setRecordStats(bool enable) { record_stats_ = enable; return *this; }

    template<typename MatrixType>
    GraphLearningLogDegrees<MatrixType>& GraphLearningLogDegrees<MatrixType>::setInitialW(const MatrixType &W_init) {
        W_init_ = W_init;
        has_init_ = true;
        return *this;
    }

    template<typename MatrixType>
    GraphLearningLogDegrees<MatrixType>& GraphLearningLogDegrees<MatrixType>::setPrior(const MatrixType &W0, Scalar c) {
        W0_ = W0;
        prior_c_ = c;
        has_prior_ = true;
        return *this;
    }

    template<typename MatrixType>
    typename GraphLearningLogDegrees<MatrixType>::Stats GraphLearningLogDegrees<MatrixType>::getStats() const {
        return stats_;
    }

    template<typename MatrixType>
    typename GraphLearningLogDegrees<MatrixType>::Scalar
    GraphLearningLogDegrees<MatrixType>::lin_map(Scalar x, Scalar out_min, Scalar out_max, Scalar in_min,
                                                 Scalar in_max) {
        return (x - in_min) * ((out_max - out_min) / (in_max - in_min)) + out_min;
    }

    // Proximal operator of -sum(log(.)), applied element-wise: (x + sqrt(x^2 + 4*gamma)) / 2
    template<typename MatrixType>
    template<typename Derived>
    typename Derived::PlainObject
    GraphLearningLogDegrees<MatrixType>::prox_sum_log(const Eigen::MatrixBase<Derived> &X, Scalar gamma) {
        return ((X.array().square() + 4.0 * gamma).sqrt() + X.array()).matrix() / 2.0;
    }


    template <typename MatrixType>
    double GraphLearningLogDegrees<MatrixType>::calc_theta(const MatrixType& Z_input, int k, bool geom_mean, bool is_sorted) const {
        return theta_bounds(Z_input, k, geom_mean, is_sorted).theta;
    }

    // Port of gsp_compute_graph_learning_theta / gsp_compute_theta_bounds (GSPBox). For every row
    // the neighbour distances are sorted ascending, z_1 <= z_2 <= ..., B_K = z_1 + ... + z_K and
    //     theta_u(K) = mean_rows( 1 / sqrt(K z_K^2 - B_K z_K) )          (or the geometric mean)
    // The bounds for k neighbours are theta_max = theta_u(k) and theta_min = theta_u(k+1)
    // (0 if there is no (k+1)-th neighbour). theta = sqrt(theta_min*theta_max) for k > 1 and
    // 1.1*theta_min for k = 1, where theta_max is infinite.
    template <typename MatrixType>
    typename GraphLearningLogDegrees<MatrixType>::ThetaBounds
    GraphLearningLogDegrees<MatrixType>::theta_bounds(const MatrixType& Z_input, int k, bool geom_mean, bool is_sorted) const {
        using Index = typename MatrixType::Index;

        if (k < 1) {
            throw std::invalid_argument("GraphLearningLogDegrees::theta_bounds: k must be >= 1");
        }
        ThetaBounds result;
        const Index n = Z_input.rows();
        if (n == 0) return result;

        const size_t K_hi = static_cast<size_t>(k);       // position k
        const size_t need = K_hi + 1;                     // we need the (k+1) smallest neighbours

        double acc_k = 0.0, acc_k1 = 0.0;                 // sum of terms (or of their logs)
        Index cnt_k = 0, cnt_k1 = 0;                      // number of rows contributing

        std::vector<double> row;
        for (Index i = 0; i < n; ++i) {
            row.clear();
            if constexpr (gsp::types::is_eigen_sparse<MatrixType>::value) {
                for (typename MatrixType::InnerIterator it(Z_input, i); it; ++it) {
                    if (is_sorted || it.col() != i) row.push_back(static_cast<double>(it.value()));
                }
            } else {
                for (Index j = 0; j < Z_input.cols(); ++j) {
                    if (is_sorted || j != i) row.push_back(static_cast<double>(Z_input(i, j)));
                }
            }

            const size_t m = std::min(row.size(), need);
            if (m == 0) continue;
            std::partial_sort(row.begin(), row.begin() + static_cast<std::ptrdiff_t>(m), row.end());

            double B = 0.0;                               // inclusive cumulative sum, B_K
            for (size_t idx = 0; idx < m; ++idx) {
                const double z = row[idx];
                B += z;
                const size_t K = idx + 1;
                if (K != K_hi && K != need) continue;

                // K z^2 - B z >= 0 for sorted z; it is 0 for K = 1 (and for ties), where
                // GSPBox yields Inf.
                const double term = static_cast<double>(K) * z * z - B * z;
                const double val = term > 0.0 ? 1.0 / std::sqrt(term) : std::numeric_limits<double>::infinity();
                const double x = geom_mean ? std::log(val) : val;
                if (K == K_hi) { acc_k += x;  ++cnt_k; }
                else           { acc_k1 += x; ++cnt_k1; }
            }
        }

        if (cnt_k == 0) {
            throw std::invalid_argument("GraphLearningLogDegrees::theta_bounds: k exceeds the number of available neighbours");
        }

        auto mean = [geom_mean](double acc, Index cnt) {
            const double m = acc / static_cast<double>(cnt);
            return geom_mean ? std::exp(m) : m;
        };

        result.theta_max = mean(acc_k, cnt_k);
        result.theta_min = cnt_k1 > 0 ? mean(acc_k1, cnt_k1) : 0.0;
        result.theta = (k > 1) ? std::sqrt(result.theta_min * result.theta_max)
                               : result.theta_min * 1.1;
        return result;
    }

    template<typename MatrixType>
    MatrixType GraphLearningLogDegrees<MatrixType>::compute(const MatrixType &Z_input) {
        auto start_time = std::chrono::high_resolution_clock::now();
        Index n = Z_input.rows();

        // Initialize W
        MatrixType W;
        if (has_init_) {
            W = W_init_;
        } else {
            // Initialize with zeros respecting the structure of Z
            W = Z_input * 0.0;
        }

        // Prior handling
        MatrixType W0_mat(n, n);
        if (has_prior_) {
            W0_mat = detail::applyMaskFromZ(Z_input, W0_);
        } else {
            W0_mat.setZero();
        }

        // 2. Optimization Parameters
        Eigen::Matrix<Scalar, Eigen::Dynamic, 1> ones_vec = Eigen::Matrix<Scalar, Eigen::Dynamic, 1>::Ones(n);

        // Calculate norm_K (upper bound for the operator W -> W*ones)
        Scalar norm_K = std::sqrt(static_cast<Scalar>(n));

        Scalar h_beta = 2.0 * (beta_ + (has_prior_ ? prior_c_ : 0.0));
        Scalar mu = h_beta + norm_K;

        Scalar epsilon = lin_map(0.0, 0.0, 1.0 / (1.0 + mu), 0.0, 1.0);
        Scalar gamma = lin_map(step_size_, epsilon, (1.0 - epsilon) / mu, 0.0, 1.0);

        // Initialize dual variable v (Node degrees)
        Eigen::Matrix<Scalar, Eigen::Dynamic, 1> v = W * ones_vec;

        stats_.f_eval.clear();
        stats_.g_eval.clear();
        stats_.h_eval.clear();
        stats_.total_eval.clear();
        stats_.pos_violation.clear();
        if (record_stats_) {
            for (auto* vec : {&stats_.f_eval, &stats_.g_eval, &stats_.h_eval, &stats_.total_eval, &stats_.pos_violation}) {
                vec->reserve(std::min<size_t>(maxit_, 4096));
            }
        }

        if (verbosity_ > 1) {
            GSP_LOG(logger_, info) << "Starting optimization... Nodes: " << n;
        }

        MatrixType grad_h;

        MatrixType Y, P, Q;
        Eigen::Matrix<Scalar, Eigen::Dynamic, 1> y, p, q;

        // 3. Main Loop (FBF Algorithm adapted for Matrices)
        for (int iter = 0; iter < static_cast<int>(maxit_); ++iter) {
            // Gradient of h(W) = beta*||W||^2 + c/2*||W-W0||^2
            // grad_h = 2*(beta+c)*W - c*W0
            if (has_prior_) {
                grad_h = 2.0 * ((beta_ + prior_c_) * W - prior_c_ * W0_mat);
            } else {
                grad_h = 2.0 * (beta_ * W);
            }

            // ---------------------------------------------------------
            // Compute Y, P, Q based on MatrixType (Dense vs Sparse)
            // ---------------------------------------------------------

            if constexpr (gsp::types::is_eigen_sparse<MatrixType>::value) {
                // --- CASE: SPARSE (Memory Efficient) ---

                // 1. Compute Y = W - gamma * (grad_h + St_v)
                Y = W;
                for (int k = 0; k < Y.outerSize(); ++k) {
                    for (typename MatrixType::InnerIterator it(Y, k); it; ++it) {
                        if (it.row() == it.col()) continue;
                        Scalar val = it.value();
                        Scalar grad_val = grad_h.coeff(it.row(), it.col());
                        Scalar st_v_val = v(it.row()) + v(it.col());
                        it.valueRef() = val - gamma * (grad_val + st_v_val);
                    }
                }

                // 2. Compute P = Prox_f(Y)
                P = Y - 2.0 * gamma * Z_input;
                for (int k = 0; k < P.outerSize(); ++k) {
                    for (typename MatrixType::InnerIterator it(P, k); it; ++it) {
                        if (it.row() == it.col()) continue;
                        Scalar val = it.value();
                        if (val < 0) val = 0;
                        else if (val > max_w_) val = max_w_;
                        it.valueRef() = val;
                    }
                }

                // 3. Compute y = v + gamma * (S * W)
                y = v + gamma * (W * ones_vec);

                // 4. Proximal operator g_star (Log barrier on degrees)
                Scalar inner_gamma = 1.0 / (gamma * alpha_);
                Eigen::Matrix<Scalar, Eigen::Dynamic, 1> prox_arg = y / (gamma * alpha_);

                Eigen::Matrix<Scalar, Eigen::Dynamic, 1> g_prox_val = prox_sum_log(prox_arg, inner_gamma);

                p = y - gamma * alpha_ * g_prox_val;

                // 5. Compute Q = P - gamma * (grad_h_P + St_p)
                MatrixType grad_h_P;

                if (has_prior_) {
                    grad_h_P = 2.0 * ((beta_ + prior_c_) * P - prior_c_ * W0_mat);
                } else {
                    grad_h_P = 2.0 * (beta_ * P);
                }


                Q = P;
                for (int k = 0; k < Q.outerSize(); ++k) {
                    for (typename MatrixType::InnerIterator it(Q, k); it; ++it) {
                        if (it.row() == it.col()) continue;
                        Scalar val = it.value();
                        Scalar grad_val = grad_h_P.coeff(it.row(), it.col());
                        Scalar st_p_val = p(it.row()) + p(it.col());
                        it.valueRef() = val - gamma * (grad_val + st_p_val);
                    }
                }

                // 6. Compute q = p + gamma * (S * P)
                q = p + gamma * (P * ones_vec);

            } else {
                // --- CASE: DENSE (Fast & Vectorized) ---

                MatrixType St_v = ones_vec * v.transpose() + v * ones_vec.transpose();

                Y = W - gamma * (grad_h + St_v);
                Y.diagonal().setZero(); // Zero diagonal for Y
                y = v + gamma * (W * ones_vec);

                // Proximal operator f (Positivity + Data term)
                P = Y - 2.0 * gamma * Z_input;
                P = (P.array() < 0).select(0, P); // max(0, P)
                if (max_w_ < std::numeric_limits<Scalar>::infinity()) {
                    P = (P.array() > max_w_).select(max_w_, P);
                }
                P.diagonal().setZero(); // Zero diagonal for P

                // Proximal operator g_star (Log barrier on degrees)
                Scalar inner_gamma = 1.0 / (gamma * alpha_);
                Eigen::Matrix<Scalar, Eigen::Dynamic, 1> prox_arg = y / (gamma * alpha_);

                Eigen::Matrix<Scalar, Eigen::Dynamic, 1> g_prox_val = prox_sum_log(prox_arg, inner_gamma);

                p = y - gamma * alpha_ * g_prox_val;

                // Second gradient step
                MatrixType grad_h_P;

                if (has_prior_) {
                    grad_h_P = 2.0 * ((beta_ + prior_c_) * P - prior_c_ * W0_mat);
                } else {
                    grad_h_P = 2.0 * (beta_ * P);
                }



                MatrixType St_p = ones_vec * p.transpose() + p * ones_vec.transpose();
                Q = P - gamma * (grad_h_P + St_p);
                Q.diagonal().setZero(); // Zero diagonal for Q
                q = p + gamma * (P * ones_vec);
            }

            // Compute relative changes
            Scalar rel_norm_primal = (-Y + Q).norm() / (W.norm() + 1e-10);
            Scalar rel_norm_dual = (-y + q).norm() / (v.norm() + 1e-10);

            // Statistics of the iterate at the start of this iteration (as GSPBox does)
            recordStats(W, Z_input, has_prior_ ? &W0_mat : nullptr);

            // Update variables
            W = W - Y + Q;
            v = v - y + q;

            // Logging
            if (verbosity_ > 1) {
                GSP_LOG(logger_, info) << "Iter " << iter << ": Primal " << httpp::logging::sformat("%.6e", rel_norm_primal) << ", Dual " << httpp::logging::sformat("%.6e", rel_norm_dual);
            }

            // Check convergence
            if (rel_norm_primal < tol_ && rel_norm_dual < tol_) {
                if (verbosity_ > 0) {
                    GSP_LOG(logger_, info) << "Converged at iteration " << iter;
                }
                stats_.iterations = iter + 1;
                break;
            }
            stats_.iterations = iter + 1;
        }

        auto end_time = std::chrono::high_resolution_clock::now();
        stats_.time = std::chrono::duration<double>(end_time - start_time).count();

        if (verbosity_ > 0) {
            GSP_LOG(logger_, info) << "Finished. Time: " << httpp::logging::sformat("%.3f", stats_.time) << "s";
        }

        return W;
    }


    template<typename MatrixType>
    void GraphLearningLogDegrees<MatrixType>::recordStats(const MatrixType& W, const MatrixType& Z, const MatrixType* W0) {
        if (!record_stats_) return;

        // f = <Z, W> (= 2 w'z), g = -alpha * sum(log(W*1)), h = beta*||w||^2 [+ c*||w-w0||^2]
        const double f = static_cast<double>(Z.cwiseProduct(W).sum());

        const Eigen::Matrix<Scalar, Eigen::Dynamic, 1> degrees =
                W * Eigen::Matrix<Scalar, Eigen::Dynamic, 1>::Ones(W.cols());
        double g = 0.0;
        for (Index i = 0; i < degrees.size(); ++i) {
            g -= static_cast<double>(alpha_) * std::log(static_cast<double>(degrees(i)));
        }

        // ||w||^2 over the upper triangle is ||W||_F^2 / 2 (W is symmetric, zero diagonal)
        double h = static_cast<double>(beta_) * static_cast<double>(W.squaredNorm()) / 2.0;
        if (W0 != nullptr) {
            const MatrixType diff = W - *W0;
            h += static_cast<double>(prior_c_) * static_cast<double>(diff.squaredNorm()) / 2.0;
        }

        double negative_sum = 0.0;
        if constexpr (gsp::types::is_eigen_sparse<MatrixType>::value) {
            for (int c = 0; c < W.outerSize(); ++c) {
                for (typename MatrixType::InnerIterator it(W, c); it; ++it) {
                    if (it.value() < 0) negative_sum += static_cast<double>(it.value());
                }
            }
        } else {
            negative_sum = static_cast<double>(W.cwiseMin(Scalar(0)).sum());
        }

        stats_.f_eval.push_back(f);
        stats_.g_eval.push_back(g);
        stats_.h_eval.push_back(h);
        stats_.total_eval.push_back(f + g + h);
        stats_.pos_violation.push_back(-negative_sum / 2.0);
    }

    template<typename MatrixType>
    MatrixType GraphLearningLogDegrees<MatrixType>::autoCompute(const MatrixType &Z_input, int k) {
        const double theta = calc_theta(Z_input, k);

        // alpha = beta = 1 for this call only; the caller's values are restored on every exit path.
        struct Restore {
            Scalar& a; Scalar& b; Scalar saved_a; Scalar saved_b;
            ~Restore() { a = saved_a; b = saved_b; }
        } restore{alpha_, beta_, alpha_, beta_};
        alpha_ = Scalar(1);
        beta_  = Scalar(1);

        return compute(Z_input * theta);
    }

} // namespace gsp

#endif //LIBGSP_GRAPHLEARNINGLOGDEGREES_H