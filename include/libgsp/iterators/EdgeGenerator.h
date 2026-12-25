//
// Created by mohammad on 8/12/25.
//

#ifndef LIBGSP_EDGEGENERATOR_H
#define LIBGSP_EDGEGENERATOR_H
#pragma once

#include "libgsp/utils/Export.h"
#include <vector>
#include <cstddef>
#include <iterator>
#include <optional>
#include <type_traits>
#include <memory>

#include <libgsp/BaseGraph.h>

namespace gsp {
    class EdgeGenerator;
    class ConstEdgeGenerator;
    class BaseStateEdgeGenerator;
} // namespace gsp

namespace gsp::detail {

/// begin()/end() of the edge generators, so that they work with range-for and <algorithm>. An input iterator: one
/// pass, and it shares the position of its generator. The structure of the graph must not change while it is in use.
template <class Generator, class Value, class Reference>
class GeneratorIterator {
public:
    using iterator_category = std::input_iterator_tag;
    using value_type = gsp::Edge;
    using difference_type = std::ptrdiff_t;
    using pointer = std::remove_reference_t<Reference>*;
    using reference = Reference;

    GeneratorIterator() = default;  // the end
    explicit GeneratorIterator(const Generator& generator) : generator_(generator) {
        generator_->reset();
        advance();
    }

    reference operator*() const { return *current_; }
    pointer operator->() const { return &*current_; }
    GeneratorIterator& operator++() {
        advance();
        return *this;
    }
    /// What `*it++` needs: the edge from before the step.
    struct Previous {
        Value edge;
        const Value& operator*() const { return edge; }
    };
    Previous operator++(int) {
        Previous previous{*current_};
        advance();
        return previous;
    }
    /// Only tells apart "at the end" from "not at the end".
    bool operator==(const GeneratorIterator& other) const { return current_.has_value() == other.current_.has_value(); }
    bool operator!=(const GeneratorIterator& other) const { return !(*this == other); }

private:
    void advance() {
        const auto next = generator_->next();
        current_.reset();
        if (next) current_.emplace(*next);
    }

    std::optional<Generator> generator_;
    mutable std::optional<Value> current_;
};

}  // namespace gsp::detail

// Single primary template; definitions specialized in .cpp
class GSP_API gsp::EdgeGenerator {
    friend class gsp::ConstEdgeGenerator;

public:
    using iterator = gsp::detail::GeneratorIterator<gsp::EdgeGenerator, gsp::EdgeRef, gsp::EdgeRef&>;
    /// Start over from the first edge.
    iterator begin() const;
    iterator end() const;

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
    using iterator = gsp::detail::GeneratorIterator<gsp::ConstEdgeGenerator, gsp::Edge, const gsp::Edge&>;
    /// Start over from the first edge.
    iterator begin() const;
    iterator end() const;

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
inline gsp::EdgeGenerator::iterator gsp::EdgeGenerator::begin() const { return iterator(*this); }
inline gsp::EdgeGenerator::iterator gsp::EdgeGenerator::end() const { return {}; }
inline gsp::ConstEdgeGenerator::iterator gsp::ConstEdgeGenerator::begin() const { return iterator(*this); }
inline gsp::ConstEdgeGenerator::iterator gsp::ConstEdgeGenerator::end() const { return {}; }

#endif  // LIBGSP_EDGEGENERATOR_H
