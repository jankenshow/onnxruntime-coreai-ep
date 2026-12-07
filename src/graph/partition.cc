#include "coreai_ep/partition.h"
#include <algorithm>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>

namespace coreai_ep {
bool valid_partition_plan(const std::vector<PartitionNode>& nodes,
                          const std::vector<Partition>& regions) {
  std::map<size_t, size_t> positions;
  for (size_t i = 0; i < nodes.size(); ++i) {
    if (!positions.emplace(nodes[i].id, i).second) {
      return false;
    }
  }

  std::vector<size_t> owner(nodes.size());
  std::iota(owner.begin(), owner.end(), 0);
  std::set<size_t> assigned;
  for (size_t r = 0; r < regions.size(); ++r) {
    if (regions[r].empty()) {
      return false;
    }
    for (auto id : regions[r]) {
      if (!positions.contains(id) || !assigned.insert(id).second) {
        return false;
      }
      owner[positions[id]] = nodes.size() + r;
    }
  }

  std::vector<std::set<size_t>> edges(nodes.size() + regions.size());
  std::vector<size_t> indegree(edges.size());
  std::set<size_t> active(owner.begin(), owner.end());
  for (size_t i = 0; i < nodes.size(); ++i) {
    for (auto id : nodes[i].consumers) {
      if (!positions.contains(id)) {
        return false;
      }
      auto target = owner[positions[id]];
      if (target != owner[i] && edges[owner[i]].insert(target).second) {
        ++indegree[target];
      }
    }
  }

  std::vector<size_t> ready;
  for (auto group : active) {
    if (!indegree[group]) {
      ready.push_back(group);
    }
  }
  size_t count = 0;
  while (!ready.empty()) {
    auto group = ready.back();
    ready.pop_back();
    ++count;
    for (auto next : edges[group]) {
      if (!--indegree[next]) {
        ready.push_back(next);
      }
    }
  }
  return count == active.size();
}

std::vector<Partition> grow_partitions(const std::vector<PartitionNode>& nodes,
                                       const std::function<bool(const Partition&)>& accept_merge) {
  const auto count = nodes.size();
  std::map<size_t, size_t> positions;
  for (size_t i = 0; i < count; ++i) {
    if (!positions.emplace(nodes[i].id, i).second) {
      throw std::runtime_error("duplicate partition node ID");
    }
  }

  std::vector<std::pair<size_t, size_t>> edges;
  for (size_t i = 0; i < count; ++i) {
    for (const auto consumer : nodes[i].consumers) {
      const auto found = positions.find(consumer);
      if (found == positions.end() || found->second <= i) {
        throw std::runtime_error("partition graph must be a topologically ordered DAG");
      }
      edges.emplace_back(i, found->second);
    }
  }

  std::vector<size_t> owner(count);
  std::iota(owner.begin(), owner.end(), 0);
  std::vector<std::vector<size_t>> groups(count);
  for (size_t i = 0; i < count; ++i) {
    groups[i] = {i};
  }

  for (;;) {
    std::vector<std::set<size_t>> quotient(count);
    for (const auto& [from, to] : edges) {
      if (owner[from] != owner[to]) {
        quotient[owner[from]].insert(owner[to]);
      }
    }

    bool merged = false;
    for (size_t from = 0; from < count && !merged; ++from) {
      if (groups[from].empty() || !nodes[from].supported) {
        continue;
      }
      for (const auto to : quotient[from]) {
        if (!nodes[to].supported) {
          continue;
        }

        // Contracting from->to creates a cycle exactly when another path from
        // from to to exists. Check the current quotient, not just the original
        // graph: individually convex regions can together form a cycle.
        std::vector<size_t> pending;
        std::vector<bool> visited(count);
        for (const auto next : quotient[from]) {
          if (next != to) {
            pending.push_back(next);
          }
        }
        bool alternate = false;
        while (!pending.empty()) {
          const auto next = pending.back();
          pending.pop_back();
          if (next == to) {
            alternate = true;
            break;
          }
          if (visited[next]) {
            continue;
          }
          visited[next] = true;
          for (const auto successor : quotient[next]) {
            pending.push_back(successor);
          }
        }
        if (alternate) {
          continue;
        }

        auto members = groups[from];
        members.insert(members.end(), groups[to].begin(), groups[to].end());
        std::sort(members.begin(), members.end());
        Partition candidate;
        for (const auto member : members) {
          candidate.push_back(nodes[member].id);
        }
        if (accept_merge && !accept_merge(candidate)) {
          continue;
        }

        const auto root = std::min(from, to);
        groups[from].clear();
        groups[to].clear();
        groups[root] = std::move(members);
        for (const auto member : groups[root]) {
          owner[member] = root;
        }
        merged = true;
        break; // Rebuild the quotient before considering another contraction.
      }
    }
    if (!merged) {
      break;
    }
  }

  std::vector<Partition> result;
  for (size_t root = 0; root < count; ++root) {
    if (!groups[root].empty() && nodes[root].supported) {
      Partition region;
      for (const auto member : groups[root]) {
        region.push_back(nodes[member].id);
      }
      result.push_back(std::move(region));
    }
  }
  return result;
}
} // namespace coreai_ep
