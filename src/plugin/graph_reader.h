#pragma once
#include "coreai_ep/graph.h"
#include "coreai_ep/partition.h"
#include <onnxruntime_c_api.h>
#include <stdexcept>

namespace coreai_ep {
inline void check(const OrtApi& api, OrtStatus* status) {
  if (!status) {
    return;
  }
  const std::string message = api.GetErrorMessage(status);
  api.ReleaseStatus(status);
  throw std::runtime_error(message);
}

// The flag is only for Compile views whose initializer immutability was already
// established by GetCapability, before fusion exposed those values as inputs.
Graph read_graph(const OrtApi& api, const OrtGraph* graph,
                 bool fused_immutable_initializers = false);
std::vector<std::string> node_names(const OrtApi& api, const OrtNode* node, bool inputs);
std::vector<PartitionNode> read_dependencies(const OrtApi& api,
                                             const std::vector<const OrtNode*>& nodes);
} // namespace coreai_ep
