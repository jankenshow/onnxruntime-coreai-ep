#pragma once
#include "coreai_ep/graph.h"
#include <optional>
namespace coreai_ep {
struct Artifact {
  std::filesystem::path path;
  std::string digest, function;
  std::vector<std::string> inputs, outputs;
};
class Catalog {
 public:
  explicit Catalog(const std::filesystem::path& manifest);
  std::optional<Artifact> find(const Graph& graph) const;
 private:
  std::filesystem::path directory_;
  int schema_version_ = 0;
  nlohmann::json entries_;
};
void register_artifact(const Graph& graph, const std::filesystem::path& asset,
                       const std::filesystem::path& manifest,
                       const std::vector<std::string>& input_names,
                       const std::vector<std::string>& output_names);
}  // namespace coreai_ep
