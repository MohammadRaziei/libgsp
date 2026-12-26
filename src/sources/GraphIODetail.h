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
    // the edges as stored, row by row; data.edges is filled from them only when asked for
    std::vector<uint64_t> indptr;
    std::vector<uint32_t> indices;
    std::vector<double> weights;
};
GspData readGsp(const std::string& bytes, bool with_edges = true);

}  // namespace gsp::io::detail
