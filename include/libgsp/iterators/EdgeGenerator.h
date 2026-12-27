//
// Created by mohammad on 8/12/25.
//

#ifndef LIBGSP_EDGEGENERATOR_H
#define LIBGSP_EDGEGENERATOR_H
#pragma once

#include "libgsp/utils/Export.h"
#include <vector>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <new>
#include <iterator>
#include <optional>
#include <type_traits>
#include <memory>

#include <libgsp/BaseGraph.h>

namespace gsp {
    class EdgeGenerator;
    class ConstEdgeGenerator;
} // namespace gsp

namespace gsp::detail {

/// The position of one traversal of the edges of a graph: a small value, so no allocation and copies move
/// independently. It erases the storage type with two function pointers. `State` is a trivially copyable struct with
/// `std::optional<gsp::Edge> next()` and `void reset()`; a new kind of graph only has to write one.
class EdgeCursor {
public:
    template <class State>
    explicit EdgeCursor(const State& state) : next_(&nextOf<State>), reset_(&resetOf<State>) {
        static_assert(std::is_trivially_copyable_v<State>, "a cursor state is copied byte by byte");
        static_assert(sizeof(State) <= kSize && alignof(State) <= alignof(std::max_align_t), "cursor state too large");
        ::new (static_cast<void*>(storage_)) State(state);
    }
    std::optional<gsp::Edge> next() { return next_(storage_); }
    void reset() { reset_(storage_); }

private:
    static constexpr std::size_t kSize = 48;

    template <class State>
    static std::optional<gsp::Edge> nextOf(void* state) { return std::launder(static_cast<State*>(state))->next(); }
    template <class State>
    static void resetOf(void* state) { std::launder(static_cast<State*>(state))->reset(); }

    alignas(std::max_align_t) unsigned char storage_[kSize];
    std::optional<gsp::Edge> (*next_)(void*);
    void (*reset_)(void*);
};

}  // namespace gsp::detail

namespace gsp::detail {

/// begin()/end() of the edge generators, so that they work with range-for and <algorithm>. An input iterator: one
/// pass; it walks its own copy of the generator, so the generator is not moved. The structure of the graph must not change while it is in use.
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
    EdgeGenerator(const gsp::detail::EdgeCursor& cursor, gsp::BaseGraph* graph);
    ~EdgeGenerator();

    void reset();
    // The next edge, as a handle whose writes go through to the graph.
    std::optional<gsp::EdgeRef> next();

private:
    gsp::detail::EdgeCursor cursor_;
    gsp::BaseGraph* graph_;
};

class GSP_API gsp::ConstEdgeGenerator {
public:
    using iterator = gsp::detail::GeneratorIterator<gsp::ConstEdgeGenerator, gsp::Edge, const gsp::Edge&>;
    /// Start over from the first edge.
    iterator begin() const;
    iterator end() const;

    explicit ConstEdgeGenerator(const gsp::detail::EdgeCursor& cursor);
    // Conversion from EdgeGenerator -> ConstEdgeGenerator
    ConstEdgeGenerator(const gsp::EdgeGenerator& other);

    ~ConstEdgeGenerator();

    void reset();
    // The next edge as a plain value: reading needs no handle to the graph.
    std::optional<gsp::Edge> next();

    // Assignment from EdgeGenerator -> ConstEdgeGenerator
    ConstEdgeGenerator& operator=(const gsp::EdgeGenerator& other);

private:
    gsp::detail::EdgeCursor cursor_;
};

inline gsp::EdgeGenerator::EdgeGenerator(const gsp::detail::EdgeCursor& cursor, gsp::BaseGraph* graph) : cursor_(cursor), graph_(graph) {}
inline gsp::ConstEdgeGenerator::ConstEdgeGenerator(const gsp::detail::EdgeCursor& cursor) : cursor_(cursor) {}
inline gsp::ConstEdgeGenerator::ConstEdgeGenerator(const gsp::EdgeGenerator& other) : cursor_(other.cursor_) {}
inline gsp::ConstEdgeGenerator& gsp::ConstEdgeGenerator::operator=(const gsp::EdgeGenerator& other) {
    cursor_ = other.cursor_;
    return *this;
}
inline gsp::EdgeGenerator::~EdgeGenerator() = default;
inline gsp::ConstEdgeGenerator::~ConstEdgeGenerator() = default;
inline void gsp::EdgeGenerator::reset() { cursor_.reset(); }
inline void gsp::ConstEdgeGenerator::reset() { cursor_.reset(); }
inline std::optional<gsp::EdgeRef> gsp::EdgeGenerator::next() {
    const std::optional<gsp::Edge> edge = cursor_.next();
    if (!edge) return std::nullopt;
    return gsp::EdgeRef(edge->source(), edge->target(), edge->weight(), graph_);
}
inline std::optional<gsp::Edge> gsp::ConstEdgeGenerator::next() { return cursor_.next(); }

inline gsp::EdgeGenerator::iterator gsp::EdgeGenerator::begin() const { return iterator(*this); }
inline gsp::EdgeGenerator::iterator gsp::EdgeGenerator::end() const { return {}; }
inline gsp::ConstEdgeGenerator::iterator gsp::ConstEdgeGenerator::begin() const { return iterator(*this); }
inline gsp::ConstEdgeGenerator::iterator gsp::ConstEdgeGenerator::end() const { return {}; }

template <class F>
void gsp::BaseGraph::forEachEdge(F&& f, double thresh) const {
    const gsp::detail::EdgeStorage storage = edgeStorage();
    const bool directed = isDirected();
    const auto visit = [&](Eigen::Index r, Eigen::Index c, double w) {
        if ((directed || r <= c) && !(std::abs(w) <= thresh)) f(static_cast<std::uint32_t>(r), static_cast<std::uint32_t>(c), w);
    };
    if (storage.sparse) {
        for (Eigen::Index k = 0; k < storage.sparse->outerSize(); ++k) {
            for (gsp::sparsematrix::InnerIterator it(*storage.sparse, k); it; ++it) visit(it.row(), it.col(), static_cast<double>(it.value()));
        }
    } else if (storage.dense) {
        const gsp::densematrix& weights = *storage.dense;
        for (Eigen::Index r = 0; r < weights.rows(); ++r) {
            for (Eigen::Index c = directed ? 0 : r; c < weights.cols(); ++c) visit(r, c, static_cast<double>(weights(r, c)));
        }
    } else if (storage.list) {
        const std::vector<double>& weights = *storage.list_weights;
        for (std::size_t e = 0; e < weights.size(); ++e) {
            if (std::abs(weights[e]) <= thresh) continue;
            const auto i = static_cast<Eigen::Index>(e);
            f(static_cast<std::uint32_t>(storage.list->row(i)), static_cast<std::uint32_t>(storage.list->col(i)), weights[e]);
        }
    } else {
        for (auto edges = iterEdges(thresh); const auto e = edges.next();) f(e->source(), e->target(), e->weight());
    }
}

#endif  // LIBGSP_EDGEGENERATOR_H
