#include "coreai_ep/partition.h"
#include <algorithm>
#include <iostream>
#include <map>
#include <queue>
#include <set>
#include <stdexcept>

using namespace coreai_ep;

void require(bool value, const char* message) {
  if (!value) {
    throw std::runtime_error(message);
  }
}

void verify(const std::vector<PartitionNode>& graph, const std::vector<Partition>& regions) {
  std::map<size_t, size_t> component;
  size_t count = regions.size();
  for (size_t i = 0; i < regions.size(); ++i) {
    for (auto id : regions[i]) {
      require(component.emplace(id, i).second, "overlapping partitions");
    }
  }
  for (const auto& node : graph) {
    require(node.supported == component.contains(node.id),
            "supported coverage or CPU exclusion is wrong");
    if (!node.supported) {
      component[node.id] = count++;
    }
  }

  std::vector<std::set<size_t>> edges(count);
  std::vector<size_t> indegree(count);
  for (const auto& node : graph) {
    for (auto next : node.consumers) {
      const auto from = component.at(node.id), to = component.at(next);
      if (from != to && edges[from].insert(to).second) {
        ++indegree[to];
      }
    }
  }

  std::queue<size_t> ready;
  for (size_t i = 0; i < count; ++i) {
    if (!indegree[i]) {
      ready.push(i);
    }
  }
  size_t processed = 0;
  while (!ready.empty()) {
    auto node = ready.front();
    ready.pop();
    ++processed;
    for (auto next : edges[node]) {
      if (!--indegree[next]) {
        ready.push(next);
      }
    }
  }
  require(processed == count, "fusion creates a cycle between partitions");
}

int main() {
  try {
    std::vector<PartitionNode> catalog_chain{
        {0, true, {1}}, {1, true, {2}}, {2, true, {3}}, {3, true, {}}};
    require(valid_partition_plan(catalog_chain, {{0, 1}, {2, 3}}), "valid catalog plan rejected");
    require(!valid_partition_plan(catalog_chain, {{0, 2}}),
            "non-convex catalog contraction accepted");
    require(!valid_partition_plan(catalog_chain, {{0, 1}, {1, 2}}),
            "overlapping catalog plan accepted");
    require(!valid_partition_plan(catalog_chain, {{99}}), "missing catalog node accepted");
    std::vector<PartitionNode> catalog_crossing{
        {0, true, {3}}, {1, true, {2}}, {2, true, {}}, {3, true, {}}};
    require(!valid_partition_plan(catalog_crossing, {{0, 2}, {1, 3}}),
            "joint catalog quotient cycle accepted");

    require(grow_partitions({}).empty(), "empty graph assigned");
    std::vector<PartitionNode> chain{
        {40, true, {3}}, {3, true, {99}}, {99, false, {7}}, {7, true, {12}}, {12, true, {}}};
    require(grow_partitions(chain) == std::vector<Partition>{{40, 3}, {7, 12}},
            "sparse IDs / chain islands did not fuse");
    auto diamond = chain;
    diamond[1].consumers.push_back(7);
    require(grow_partitions(diamond) == std::vector<Partition>{{40, 3}, {7, 12}},
            "CPU diamond was crossed");

    // A->C and B->D are each convex, but fusing both creates a cycle through
    // the two CPU branches A->Sin->D and B->Sin->C.
    std::vector<PartitionNode> crossing{{10, true, {30, 50}}, {20, true, {40, 60}},
                                        {30, false, {60}},    {40, false, {50}},
                                        {50, true, {}},       {60, true, {}}};
    const auto safe = grow_partitions(crossing);
    require(safe == std::vector<Partition>{{10, 50}, {20}, {60}},
            "coupled contraction cycle not prevented");
    verify(crossing, safe);
    require(grow_partitions(chain, [](const Partition&) { return false; }) ==
                std::vector<Partition>{{40}, {3}, {7}, {12}},
            "boundary rejection lost singleton fallback");
    auto duplicate = chain;
    duplicate[0].consumers.push_back(3);
    require(grow_partitions(duplicate) == grow_partitions(chain),
            "repeated operands changed partitioning");
    require(grow_partitions({{1, true, {}}, {9, true, {}}}) == std::vector<Partition>{{1}, {9}},
            "disconnected mixed-graph regions were combined");

    // Exhaust all DAG edges and all support masks for five topological nodes.
    // Validate the fused schedule independently using Kahn's algorithm.
    for (unsigned edge_mask = 0; edge_mask < 1024; ++edge_mask) {
      for (unsigned support = 0; support < 32; ++support) {
        std::vector<PartitionNode> graph;
        for (size_t i = 0; i < 5; ++i) {
          graph.push_back({(4 - i) * 17 + 2, bool(support & (1u << i)), {}});
        }
        unsigned bit = 0;
        for (size_t i = 0; i < 5; ++i) {
          for (size_t j = i + 1; j < 5; ++j, ++bit) {
            if (edge_mask & (1u << bit)) {
              graph[i].consumers.push_back(graph[j].id);
            }
          }
        }
        const auto regions = grow_partitions(graph);
        verify(graph, regions);
        require(regions == grow_partitions(graph), "partitioning is nondeterministic");
      }
    }

    for (const auto& graph :
         {std::vector<PartitionNode>{{1, true, {}}, {1, true, {}}},
          std::vector<PartitionNode>{{1, true, {8}}}, std::vector<PartitionNode>{{1, true, {1}}},
          std::vector<PartitionNode>{{1, true, {2}}, {2, true, {1}}}}) {
      bool rejected = false;
      try {
        grow_partitions(graph);
      } catch (const std::runtime_error&) {
        rejected = true;
      }
      require(rejected, "invalid dependency graph accepted");
    }
    std::cout << "PASS: convex growth, joint cycles, sparse IDs, rejection and all 32768 five-node "
                 "DAG/support combinations\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
