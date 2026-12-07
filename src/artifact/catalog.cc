#include "coreai_ep/catalog.h"
#include <algorithm>
#include <set>
#include <stdexcept>

namespace coreai_ep {
namespace {
void validate_names(const std::vector<std::string>& names) {
  if (std::set<std::string>(names.begin(), names.end()).size() != names.size() ||
      std::any_of(names.begin(), names.end(), [](const auto& n) { return n.empty(); })) {
    throw std::runtime_error("catalog I/O names must be unique and nonempty");
  }
}

std::vector<std::string> remap(const std::vector<std::string>& current,
                               const std::vector<std::string>& original,
                               const std::vector<std::string>& aliases) {
  validate_names(original);
  if (original.size() != aliases.size() ||
      std::set<std::string>(original.begin(), original.end()) !=
          std::set<std::string>(current.begin(), current.end())) {
    throw std::runtime_error("catalog graph boundary names mismatch");
  }

  std::vector<std::string> result;
  for (const auto& name : current) {
    const auto position = std::find(original.begin(), original.end(), name) - original.begin();
    result.push_back(aliases.at(static_cast<size_t>(position)));
  }
  return result;
}
} // namespace

Catalog::Catalog(const std::filesystem::path& manifest)
    : directory_(std::filesystem::absolute(manifest).parent_path()) {
  const auto document = nlohmann::json::parse(read_text(manifest));
  const auto& version = document.at("schema_version");
  if (!version.is_number_integer() || (version != 1 && version != 2) ||
      !document.at("entries").is_object()) {
    throw std::runtime_error("invalid artifact catalog version or entries");
  }
  schema_version_ = version.get<int>();
  entries_ = document.at("entries");

  if (document.contains("regions")) {
    if (schema_version_ != 2 || !document["regions"].is_array()) {
      throw std::runtime_error("named catalog regions require schema 2");
    }
    std::set<std::string> outputs, keys;
    for (const auto& region : document["regions"]) {
      CatalogRegion item{region.at("key").get<std::string>(),
                         region.at("node_outputs").get<std::vector<std::string>>()};
      if (!entries_.contains(item.key) || !keys.insert(item.key).second ||
          item.node_outputs.empty()) {
        throw std::runtime_error("invalid catalog region key or empty region");
      }
      for (const auto& output : item.node_outputs) {
        if (output.empty() || !outputs.insert(output).second) {
          throw std::runtime_error("overlapping or empty catalog region outputs");
        }
      }
      regions_.push_back(std::move(item));
    }
  }
}

std::optional<Artifact> Catalog::find(const Graph& graph) const {
  // Schema 1 remains readable, using its original order-sensitive identity.
  const auto key = schema_version_ == 1 ? graph.fingerprint() : graph.catalog_fingerprint();
  if (!entries_.contains(key)) {
    return std::nullopt;
  }

  const auto& e = entries_.at(key);
  Artifact artifact{directory_ / e.at("asset").get<std::string>(), e.at("sha256"), e.at("function"),
                    e.at("input_names"), e.at("output_names")};
  if (artifact.inputs.size() != graph.inputs.size() ||
      artifact.outputs.size() != graph.outputs.size() || artifact.function.empty()) {
    throw std::runtime_error("catalog I/O count or function mismatch");
  }
  validate_names(artifact.inputs);
  validate_names(artifact.outputs);
  if (schema_version_ == 2) {
    artifact.inputs =
        remap(graph.inputs, e.at("graph_inputs").get<std::vector<std::string>>(), artifact.inputs);
    artifact.outputs = remap(graph.outputs, e.at("graph_outputs").get<std::vector<std::string>>(),
                             artifact.outputs);
  }

  if (directory_hash(artifact.path) != artifact.digest) {
    throw std::runtime_error("Core AI asset checksum mismatch");
  }
  return artifact;
}

void register_artifact(const Graph& graph, const std::filesystem::path& asset,
                       const std::filesystem::path& manifest,
                       const std::vector<std::string>& input_names,
                       const std::vector<std::string>& output_names) {
  graph.validate();
  nlohmann::json document{{"schema_version", 2}, {"entries", nlohmann::json::object()}};
  if (std::filesystem::exists(manifest)) {
    document = nlohmann::json::parse(read_text(manifest));
    if (document.at("schema_version") != 2) {
      throw std::runtime_error("regenerate the legacy catalog before adding schema 2 entries");
    }
    if (!document.at("entries").is_object()) {
      throw std::runtime_error("invalid catalog entries");
    }
  }

  const auto base = std::filesystem::absolute(manifest).parent_path();
  const auto relative = std::filesystem::relative(std::filesystem::absolute(asset), base);
  document["entries"][graph.catalog_fingerprint()] = {{"asset", relative.generic_string()},
                                                      {"sha256", directory_hash(asset)},
                                                      {"function", "main"},
                                                      {"input_names", input_names},
                                                      {"output_names", output_names},
                                                      {"graph_inputs", graph.inputs},
                                                      {"graph_outputs", graph.outputs}};

  auto temporary = manifest;
  temporary += ".tmp";
  write_text(temporary, document.dump(2) + "\n");

  // Validate the complete catalog entry before publishing it.
  try {
    if (!Catalog(temporary).find(graph)) {
      throw std::runtime_error("new catalog entry was not found");
    }
  } catch (...) {
    std::filesystem::remove(temporary);
    throw;
  }
  std::filesystem::rename(temporary, manifest);
}
} // namespace coreai_ep
