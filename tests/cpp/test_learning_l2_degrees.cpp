// Golden-reference tests for gsp::learning::learnL2Degrees; reference: tests/data/learning/l2.csv from
// gen_reference_l2.m (GSPBox under Octave). Columns: z, mask, w0, W of the four cases.

#include "conftest.hpp"
#include <Eigen/Dense>

#include <limits>
#include <vector>

#include "libgsp/learning/L2Degrees.h"
#include "learning_test_data.h"

namespace {

using Vector = Eigen::VectorXd;

gsp::EdgeSet edgesWhere(const Vector& keep) {  // the pairs (i, j), i < j, of 20 nodes where keep != 0
    std::vector<int> rows, cols;
    Eigen::Index e = 0;
    for (int i = 0; i < 20; ++i)
        for (int j = i + 1; j < 20; ++j, ++e)
            if (keep[e] != 0) {
                rows.push_back(i);
                cols.push_back(j);
            }
    return gsp::EdgeSet(20, std::move(rows), std::move(cols));
}

gsp::learning::detail::SolverOptions tight() {
    gsp::learning::detail::SolverOptions options;
    options.max_iterations = 200000;
    options.tolerance = 1e-12;
    return options;
}

} // namespace

UTEST(LearningL2Degrees, MatchesGspbox) {
    const Eigen::MatrixXd ref = gsp_test::readCsv("l2.csv");
    const Vector z = ref.col(0), mask = ref.col(1), w0 = ref.col(2);
    const gsp::EdgeSet all = edgesWhere(Vector::Ones(z.size()));
    const double inf = std::numeric_limits<double>::infinity();
    const auto check = [&](const Vector& w, const Vector& expected) {
        EXPECT_LT((w - expected).cwiseAbs().maxCoeff(), 1e-6);
    };

    check(gsp::learning::learnL2Degrees<double>(all, z, 1.0, tight()).w, ref.col(3));
    check(gsp::learning::learnL2Degrees<double>(all, z, 0.2, tight(), nullptr, 0.0, 0.3).w, ref.col(4));
    check(gsp::learning::learnL2Degrees<double>(all, z, 1.0, tight(), &w0, 0.5, inf).w, ref.col(5));

    const gsp::EdgeSet masked = edgesWhere(mask);
    Vector zm(masked.size()), expected(masked.size());
    for (Eigen::Index e = 0, k = 0; e < z.size(); ++e)
        if (mask[e] != 0) {
            zm[k] = z[e];
            expected[k++] = ref(e, 6);
        }
    check(gsp::learning::learnL2Degrees<double>(masked, zm, 1.0, tight()).w, expected);
}

UTEST(LearningL2Degrees, InvalidArgumentsThrow) {
    const gsp::EdgeSet all = edgesWhere(Vector::Ones(190));
    const Vector z = Vector::Ones(190);
    EXPECT_EXCEPTION((void)gsp::learning::learnL2Degrees<double>(all, z, 0.0), std::invalid_argument);
    EXPECT_EXCEPTION((void)gsp::learning::learnL2Degrees<double>(all, Vector::Ones(3), 1.0), std::invalid_argument);
    EXPECT_EXCEPTION((void)gsp::learning::learnL2Degrees<double>(all, z, 1.0, {}, nullptr, 0.0, 0.01), std::invalid_argument);
}
