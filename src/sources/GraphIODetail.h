#pragma once

#include <iosfwd>
#include <string>

#include "libgsp/io/GraphIO.h"

namespace gsp::io::detail {

void writeGraphml(std::ostream& out, const gsp::BaseGraph& graph, const std::vector<StoredSignal>& signals);
GraphData readGraphml(const std::string& bytes);
void writeGsp(std::ostream& out, const gsp::BaseGraph& graph, const std::vector<StoredSignal>& signals);
GraphData readGsp(const std::string& bytes);

}  // namespace gsp::io::detail
