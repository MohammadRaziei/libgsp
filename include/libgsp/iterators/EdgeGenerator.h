//
// Created by mohammad on 8/12/25.
//

#ifndef LIBGSP_EDGEGENERATOR_H
#define LIBGSP_EDGEGENERATOR_H
#pragma once

#include "libgsp/utils/Export.h"
#include <vector>
#include <optional>
#include <memory>

#include <libgsp/BaseGraph.h>

namespace gsp {
    class EdgeGenerator;
    class ConstEdgeGenerator;
    class BaseStateEdgeGenerator;
} // namespace gsp

// Single primary template; definitions specialized in .cpp
class GSP_API gsp::EdgeGenerator {
    friend class gsp::ConstEdgeGenerator;

public:
    // `graph` is the graph the edges belong to: the handles of next() write into it.
    EdgeGenerator(std::shared_ptr<gsp::BaseStateEdgeGenerator> state, gsp::BaseGraph* graph);
    ~EdgeGenerator();

    void reset();
    // The next edge, as a handle whose writes go through to the graph.
    std::optional<gsp::EdgeRef> next();

private:
    std::shared_ptr<gsp::BaseStateEdgeGenerator> state_;
    gsp::BaseGraph* graph_;
};

class GSP_API gsp::ConstEdgeGenerator {
public:
    explicit ConstEdgeGenerator(std::shared_ptr<BaseStateEdgeGenerator> state);
    // Conversion from EdgeGenerator -> ConstEdgeGenerator
    ConstEdgeGenerator(const gsp::EdgeGenerator& other);

    ~ConstEdgeGenerator();

    void reset();
    // The next edge as a plain value: reading needs no handle to the graph.
    std::optional<gsp::Edge> next();

    // Assignment from EdgeGenerator -> ConstEdgeGenerator
    ConstEdgeGenerator& operator=(const gsp::EdgeGenerator& other);

private:
    std::shared_ptr<gsp::BaseStateEdgeGenerator> state_;
};


// The traversal of the edges of a graph, read only: it only ever hands out plain edge values. Writing is the
// graph's business (BaseGraph::setEdgeWeight), reached through the EdgeRef that EdgeGenerator wraps around each edge.
class GSP_API gsp::BaseStateEdgeGenerator {
public:
    BaseStateEdgeGenerator();
    virtual ~BaseStateEdgeGenerator();
    virtual void reset() = 0;
    virtual std::optional<gsp::Edge> nextValue() = 0;
};

#include "libgsp/iterators/EdgeRange.h"

#endif  // LIBGSP_EDGEGENERATOR_H
