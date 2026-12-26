#include "conftest.hpp"

#include <Eigen/Dense>

#include "libgsp/graphs/Generators.h"
#include "libgsp/spectral/PageRank.h"

namespace {

namespace gg = gsp::graphs;

// Textbook PageRank of an undirected graph given by its dense weights; nodes without edges jump anywhere.
Eigen::VectorXd reference(const Eigen::MatrixXd& w, double p) {
    const auto n = w.rows();
    Eigen::MatrixXd g(n, n);
    for (Eigen::Index j = 0; j < n; ++j) {
        const double degree = w.row(j).sum();
        for (Eigen::Index i = 0; i < n; ++i) g(i, j) = p * (degree > 0 ? w(j, i) / degree : 1.0 / n) + (1.0 - p) / n;
    }
    Eigen::VectorXd x = Eigen::VectorXd::Constant(n, 1.0 / n);
    for (int it = 0; it < 500; ++it) x = g * x;
    return x;
}

template <class Matrix>
void checkAllMethods(int* utest_result, gsp::Graph<Matrix>& graph) {
    const Eigen::VectorXd expected = reference(Eigen::MatrixXd(graph.weights()), 0.85);
    for (const auto method : {gsp::PageRankMethod::Base, gsp::PageRankMethod::PowerMethod, gsp::PageRankMethod::Spectra}) {
        const Eigen::VectorXd rank = gsp::PageRank<Matrix>(graph, 0.85, method).run();
        ASSERT_EQ_MSG(rank.size(), expected.size(), message(static_cast<int>(method)).c_str());
        EXPECT_LT_MSG((rank - expected).cwiseAbs().maxCoeff(), 1e-6, message(static_cast<int>(method)).c_str());
    }
}

}  // namespace

UTEST(PageRank, MatchesTheReferenceOnSparseAndDenseGraphs) {
    auto sparse = gg::BarabasiAlbert(60, 2).setSeed(1).build();
    checkAllMethods(utest_result, sparse);
    auto dense = gg::BarabasiAlbert(60, 2).setSeed(1).build<gsp::DenseGraph>();
    checkAllMethods(utest_result, dense);
}

UTEST(PageRank, HandlesNodesWithoutEdgesAndTinyGraphs) {
    auto isolated = gg::ErdosRenyi(40, 0.03).setSeed(3).build();
    checkAllMethods(utest_result, isolated);
    auto pair = gg::Path(2).build();
    checkAllMethods(utest_result, pair);
}
