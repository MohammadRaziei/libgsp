#pragma once

#include <iosfwd>
#include <string>

#include "libgsp/io/GraphIO.h"

namespace gsp::io::detail {

void writeGraphml(std::ostream& out, const gsp::BaseGraph& graph, const std::vector<StoredSignal>& signals);
GraphData readGraphml(const std::string& bytes);
void writeGsp(std::ostream& out, const gsp::BaseGraph* graph, const std::vector<StoredSignal>& signals);
// a file of signals alone has no graph
struct GspData {
    bool has_graph = false;
    GraphData data;
};
GspData readGsp(const std::string& bytes);

}  // namespace gsp::io::detail
