#pragma once
#include "coreai_ep/catalog.h"
#include <memory>

namespace coreai_ep {
inline constexpr auto kContextCompatibility = "coreai-context-1/aicode-20260204-fp32-v1/ort-api-27";
inline constexpr size_t kMaxContextBytes = 256 * 1024 * 1024;

struct ContextPartition {
  Graph graph;
  Artifact artifact;
};

std::string encode_context(const std::vector<ContextPartition>& partitions);
std::string context_digest(const std::string& content);
void publish_context(const std::filesystem::path& path, const std::string& content);
std::filesystem::path resolve_context_path(const std::filesystem::path& model,
                                           const std::string& relative);

class LoadedContext {
public:
  explicit LoadedContext(const std::string& content);
  ~LoadedContext();
  LoadedContext(const LoadedContext&) = delete;
  LoadedContext& operator=(const LoadedContext&) = delete;
  const ContextPartition& partition(const std::string& key) const;

private:
  std::filesystem::path root_;
  std::map<std::string, ContextPartition> partitions_;
};
} // namespace coreai_ep
