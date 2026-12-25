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
#include <ostream>
#include <string>


namespace gsp {



template <class Matrix, class T>
class GraphSignal {
   public:
    using VectorT = typename gsp::Signal<T>::VectorT;

    GraphSignal(const gsp::Graph<Matrix>& graph, gsp::Signal<T> signal)
        : graph_(&graph), signal_(std::move(signal)), logger_(gsp::logging::getLogger("GraphSignal")) {
        checkSize(signal_);
    }
    // the graph is not owned: a temporary one would dangle
    GraphSignal(const gsp::Graph<Matrix>&&, gsp::Signal<T>) = delete;

    // graph_ points to a const graph: the accessor must say so (returning it as a non-const reference does not compile)
    const gsp::Graph<Matrix>& graph() const { return *graph_; }
    const gsp::Signal<T>& signal() const { return signal_; }

    std::string str() const { return signal_.str(); }
    explicit operator std::string() const { return str(); }

    // every mutation keeps one sample per node
    void setSignal(gsp::Signal<T> signal) {
        checkSize(signal);
        signal_ = std::move(signal);
    }
    Eigen::Ref<VectorT> values() { return signal_.signal(); }
    void set(int idx, const std::optional<T>& value) { signal_.set(idx, value); }
    void setMask(uint32_t idx, bool value) { signal_.setMask(idx, value); }


   private:
    void checkSize(const gsp::Signal<T>& signal) {
        if (graph_->numNodes() != signal.size()) {
            const std::string msg = httpp::str_cat("Signal size ", signal.size(), " does not match graph size ", graph_->numNodes());
            GSP_LOG(logger_, error) << msg;
            throw std::length_error(msg);
        }
    }

    const gsp::Graph<Matrix>* graph_;
    gsp::Signal<T> signal_;
    gsp::logging::Logger logger_;
};

template <typename Matrix, typename T>
std::ostream& operator<<(std::ostream& os, const GraphSignal<Matrix, T>& signal) {
    return os << signal.str();
}

} // namespace gsp



#endif  // LIBGSP_GRAPHSIGNAL_H
