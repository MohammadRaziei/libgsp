// for (const auto& e : graph.edgeRange()): a read-only begin()/end() range over ConstEdgeGenerator.
// Included at the end of EdgeGenerator.h, which has the types it needs.
#ifndef LIBGSP_EDGERANGE_H
#define LIBGSP_EDGERANGE_H
#pragma once

#include <cstddef>
#include <iterator>
#include <optional>

#include "libgsp/iterators/EdgeGenerator.h"

namespace gsp {

/// Input iterator: one pass, and copies share the position of the generator. The structure of the graph must not
/// change while it is in use.
class EdgeIterator {
public:
    using iterator_category = std::input_iterator_tag;
    using value_type = gsp::Edge;
    using difference_type = std::ptrdiff_t;
    using pointer = const gsp::Edge*;
    using reference = const gsp::Edge&;

    EdgeIterator() = default;  // the end
    explicit EdgeIterator(gsp::ConstEdgeGenerator generator) : generator_(generator) { advance(); }

    reference operator*() const { return *current_; }
    pointer operator->() const { return &*current_; }
    EdgeIterator& operator++() {
        advance();
        return *this;
    }
    /// What `*it++` needs: the edge from before the step.
    struct Previous {
        gsp::Edge edge;
        const gsp::Edge& operator*() const { return edge; }
    };
    Previous operator++(int) {
        Previous previous{*current_};
        advance();
        return previous;
    }
    /// Only tells apart "at the end" from "not at the end".
    bool operator==(const EdgeIterator& other) const { return current_.has_value() == other.current_.has_value(); }
    bool operator!=(const EdgeIterator& other) const { return !(*this == other); }

private:
    void advance() {
        const std::optional<gsp::Edge> next = generator_->next();
        current_.reset();
        if (next) current_.emplace(*next);
    }

    std::optional<gsp::ConstEdgeGenerator> generator_;
    std::optional<gsp::Edge> current_;
};

class EdgeRange {
public:
    EdgeRange(const gsp::BaseGraph& graph, double thresh) : graph_(&graph), thresh_(thresh) {}
    EdgeIterator begin() const { return EdgeIterator(graph_->iterEdges(thresh_)); }
    EdgeIterator end() const { return {}; }

private:
    const gsp::BaseGraph* graph_;
    double thresh_;
};

}  // namespace gsp

inline gsp::EdgeRange gsp::BaseGraph::edgeRange(double thresh) const& { return {*this, thresh}; }

#endif  // LIBGSP_EDGERANGE_H
