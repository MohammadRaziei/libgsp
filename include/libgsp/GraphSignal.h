//
// Created by Mohammad on 7/22/2025.
//

#ifndef LIBGSP_GRAPHSIGNAL_H
#define LIBGSP_GRAPHSIGNAL_H
#pragma once


#include "Graph.h"
#include "libgsp/Signal.h"
#include "libgsp/utils/Logging.h"

// #include "libgsp/utils/types.h"
#include <Eigen/Sparse>
#include <Eigen/Dense>


namespace gsp {



template <class Matrix, class T>
class GraphSignal {
   public:
    GraphSignal(const gsp::Graph<Matrix>& graph, const gsp::Signal<T>& signal)
        : graph_(&graph), signal_(signal), logger_(gsp::logging::getLogger("GraphSignal")) {
        if (graph_->numNodes() != signal_.size()) {
            const std::string msg = httpp::str_cat("Signal size ", signal_.size(), " does not match graph size ", graph_->numNodes());
            HTTPP_LOG(*logger_, error) << msg;
            throw std::length_error(msg);
        }
    }

    // graph_ points to a const graph: the accessor must say so (returning it as a non-const reference does not compile)
    const gsp::Graph<Matrix>& graph() const { return *graph_; }
    gsp::Signal<T>& signal() { return signal_; }
    const gsp::Signal<T>& signal() const { return signal_; }


   private:
    const gsp::Graph<Matrix>* graph_;
    gsp::Signal<T> signal_;
    gsp::logging::Logger logger_;
};
} // namespace gsp



#endif  // LIBGSP_GRAPHSIGNAL_H
