#pragma once
#include <cstddef>
#include <functional>
#include <vector>

namespace coreai_ep {
// Nodes are in stable topological order. IDs may be sparse and need not be
// numerically ordered. Consumers include unsupported and implicit-input edges.
struct PartitionNode {
  size_t id;
  bool supported;
  std::vector<size_t> consumers;
};

using Partition = std::vector<size_t>;
// Greedy edge contractions preserve an acyclic quotient graph, including CPU
// nodes and all previously formed partitions. Optional boundary validation may
// reject a merge. Return supported regions in stable source order.
std::vector<Partition>
grow_partitions(const std::vector<PartitionNode>& nodes,
                const std::function<bool(const Partition&)>& accept_merge = {});
// Validate a complete set of precompiled contractions together, including CPU edges.
bool valid_partition_plan(const std::vector<PartitionNode>& nodes,
                          const std::vector<Partition>& regions);
} // namespace coreai_ep
