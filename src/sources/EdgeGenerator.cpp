//
// Created by Mohammad on 1/3/2026.
//

#include "libgsp/iterators/EdgeGenerator.h"

gsp::EdgeGenerator::EdgeGenerator(std::shared_ptr<BaseStateEdgeGenerator> state, gsp::BaseGraph* graph)
        : state_(std::move(state)), graph_(graph) {}
gsp::ConstEdgeGenerator::ConstEdgeGenerator(std::shared_ptr<BaseStateEdgeGenerator> state) : state_(state) {}

gsp::EdgeGenerator::~EdgeGenerator() {}
gsp::ConstEdgeGenerator::~ConstEdgeGenerator() {}

void gsp::EdgeGenerator::reset() { state_->reset(); }
void gsp::ConstEdgeGenerator::reset() { state_->reset(); }

std::optional<gsp::EdgeRef> gsp::EdgeGenerator::next() {
    auto edge = state_->nextValue();
    if (!edge) return std::nullopt;
    return gsp::EdgeRef(edge->source(), edge->target(), edge->weight(), graph_);
}
std::optional<gsp::Edge> gsp::ConstEdgeGenerator::next() { return state_->nextValue(); }
//const std::optional<const gsp::Edge> gsp::EdgeGenerator::next() const { return state_->next(); }

gsp::BaseStateEdgeGenerator::BaseStateEdgeGenerator() {}
gsp::BaseStateEdgeGenerator::~BaseStateEdgeGenerator() {}

gsp::ConstEdgeGenerator& gsp::ConstEdgeGenerator::operator=(const gsp::EdgeGenerator& other) {
    state_ = other.state_;
    return *this;
}
gsp::ConstEdgeGenerator::ConstEdgeGenerator(const gsp::EdgeGenerator& other)
        : state_(other.state_) {}

