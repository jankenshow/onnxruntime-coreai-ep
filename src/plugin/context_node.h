#pragma once
#include "coreai_ep/context.h"
#include "graph_reader.h"

namespace coreai_ep {
bool is_context_node(const OrtApi&, const OrtNode*);
std::string context_string(const OrtApi&, const OrtNode*, const char* name, bool required = true);
int64_t context_integer(const OrtApi&, const OrtNode*, const char* name);
void validate_context_boundary(const OrtApi&, const OrtNode*, const Graph&);
OrtNode* make_context_node(const OrtApi&, const OrtNode* fused, const Graph&,
                           const std::string& locator, bool embedded, const std::string& digest,
                           const std::string& prefix);
} // namespace coreai_ep
