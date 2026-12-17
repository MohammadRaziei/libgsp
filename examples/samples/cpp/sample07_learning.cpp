//
// Created by mohammad on 1/13/26.
//
#include <iostream>

#include "common.h"
#include "libgsp/utils/Logging.h"
#include "libgsp/Graph.h"
#include "libgsp/learning/LearningCore.h"


int main(int argc, char** argv) {
    gsp::logging::basicConfig(argc, argv, gsp::logging::level::trace);
    auto logger = gsp::logging::getLogger();

    logger->info("Sample 07 - graph learning examples");

    std::vector<gsp::Edge>  edges      = {{0, 0},{0,1, 3},{0,2},{1,2},{2,3}};
    std::vector<gsp::Coord> coords_vec = {{0,0}, {2,0}, {1,-1}, {3,-1}};

    gsp::DenseGraph graph(4);
    graph.setEdges(edges, true);
    graph.setCoords(coords_vec);

//    HTTPP_LOG(*logger, info) << "graph W: \n" << (graph.weights());
    HTTPP_LOG(*logger, info) << "graph coords: \n" << (graph.coords());

    tic;
    auto distance = gsp::pairwiseL2Distance(graph.coords());
    toc;
    HTTPP_LOG(*logger, info) << "pairwiseL2Distance: \n" << (distance);

    tic;
    auto learned_weights = gsp::gaussianKernel(distance, 1, 0.01);
    toc;
    HTTPP_LOG(*logger, info) << "weight with gaussianKernel: \n" << (learned_weights);


    gsp::KnnDistance<double> knn;
    gsp::sparsematrix_t<double> sparse_distance, sparse_learned_weights;
    tic;
    sparse_distance = knn.setMetric(gsp::DistanceMetric::L2Distance)
            .setKFixed(10)
//            .setKPerDim(3)
            .setExcludeSelf(true)
            .setTriangularOnly(true)
            .compute(graph.coords());
    toc;
    HTTPP_LOG(*logger, info) << "KNN L2Distance: \n" << (sparse_distance.toDense());

    gsp::NanoflannAnnDistance<double> ann;
    tic;
    sparse_distance = ann.setMetric(gsp::DistanceMetric::L2Distance)
            .setKFixed(10)
            .setExcludeSelf(false)
            .setTriangularOnly(false)
            .compute(graph.coords());
    toc;
    HTTPP_LOG(*logger, info) << "ANN L2Distance: \n" << (sparse_distance.toDense());


    auto my_dist = sparse_distance.cwisePow(2).toDense();
    decltype(my_dist) myW;
    // Instantiate the learner for Dense matrices

    gsp::GraphLearningLogDegrees<decltype(my_dist)> learner;

    HTTPP_LOG(*logger, info) << "theta: " << learner.calc_theta(my_dist, 2);
    // Set parameters
//    auto myW = learner.setAlpha(1.0).setBeta(1.0)
//            .setMaxIterations(100).setVerbosity(1)
//            .compute(my_dist);

    myW = learner.setMaxIterations(100).setVerbosity(1)
            .autoCompute(my_dist, 1);
    HTTPP_LOG(*logger, info) << "my W: \n" << (myW);


    tic;
    sparse_learned_weights = gsp::gaussianKernel(sparse_distance, 1);
    toc;
    HTTPP_LOG(*logger, info) << "weight with gaussianKernel: \n" << (sparse_learned_weights.toDense());


    auto cos_sim = gsp::pairwiseCosineSimilarity(graph.coords());
    HTTPP_LOG(*logger, info) << "pairwiseCosineSimilarity: \n" << (cos_sim);

    tic;
    auto chrd_dist = gsp::pairwiseChordalDistance(graph.coords());
    toc;
    HTTPP_LOG(*logger, info) << "pairwiseChordalDistance: \n" << (chrd_dist);

    tic;
    sparse_distance = knn.setMetric(gsp::DistanceMetric::ChordalDistance)
            .setKFixed(10)
            .setExcludeSelf(false)
            .setTriangularOnly(false)
            .compute(graph.coords());
    toc;
    HTTPP_LOG(*logger, info) << "KNN ChordalDistance: \n" << (sparse_distance.toDense());

    tic;
    sparse_distance = ann.setMetric(gsp::DistanceMetric::ChordalDistance)
            .setKFixed(10)
            .setExcludeSelf(false)
            .setTriangularOnly(false)
            .compute(graph.coords());
    toc;
    HTTPP_LOG(*logger, info) << "ANN ChordalDistance: \n" << (sparse_distance.toDense());

    tic;
    sparse_learned_weights = gsp::fromSupKernel(sparse_distance, 1);
    toc;
    HTTPP_LOG(*logger, info) << "weight with fromSupKernel: \n" << (sparse_learned_weights.toDense());


    return 0;
}