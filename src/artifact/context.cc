#include "coreai_ep/context.h"
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <set>
#include <unistd.h>

namespace coreai_ep {
namespace {
std::filesystem::path safe_relative(const std::string& value) {
  std::filesystem::path path(value);
  if (value.empty() || value.find('\0') != std::string::npos ||
      value.find('\\') != std::string::npos || path.is_absolute()) {
    throw std::runtime_error("invalid relative context path");
  }
  for (const auto& part : path) {
    if (part == ".." || part == "." || part.empty()) {
      throw std::runtime_error("context path traversal is not allowed");
    }
  }
  return path;
}

std::string hex(const std::string& data) {
  constexpr char digits[] = "0123456789abcdef";
  std::string result;
  result.reserve(data.size() * 2);
  for (const unsigned char value : data) {
    result += digits[value >> 4];
    result += digits[value & 15];
  }
  return result;
}

std::string unhex(const std::string& text) {
  if (text.size() % 2) {
    throw std::runtime_error("invalid context file encoding");
  }

  auto digit = [](char c) -> int {
    if (c >= '0' && c <= '9') {
      return c - '0';
    }
    if (c >= 'a' && c <= 'f') {
      return c - 'a' + 10;
    }
    throw std::runtime_error("invalid context file encoding");
  };

  std::string result;
  result.reserve(text.size() / 2);
  for (size_t i = 0; i < text.size(); i += 2) {
    result += static_cast<char>((digit(text[i]) << 4) | digit(text[i + 1]));
  }
  return result;
}

void validate_aliases(const ContextPartition& entry) {
  if (entry.artifact.function != "main" ||
      entry.artifact.inputs.size() != entry.graph.inputs.size() ||
      entry.artifact.outputs.size() != entry.graph.outputs.size()) {
    throw std::runtime_error("invalid context function or bindings");
  }
  for (const auto* names : {&entry.artifact.inputs, &entry.artifact.outputs}) {
    if (std::set<std::string>(names->begin(), names->end()).size() != names->size() ||
        std::any_of(names->begin(), names->end(),
                    [](const auto& n) { return n.empty() || n.find('\0') != std::string::npos; })) {
      throw std::runtime_error("invalid context binding names");
    }
  }
}
} // namespace

std::string context_digest(const std::string& content) {
  return sha256({content.begin(), content.end()});
}

std::string encode_context(const std::vector<ContextPartition>& partitions) {
  if (partitions.empty()) {
    throw std::runtime_error("cannot export an empty Core AI context");
  }

  nlohmann::json document{{"schema_version", 1},
                          {"compatibility", kContextCompatibility},
                          {"partitions", nlohmann::json::object()}};
  for (const auto& entry : partitions) {
    entry.graph.validate();
    validate_aliases(entry);
    const auto key = entry.graph.catalog_fingerprint();
    if (document["partitions"].contains(key)) {
      throw std::runtime_error("duplicate context partition");
    }
    if (directory_hash(entry.artifact.path) != entry.artifact.digest) {
      throw std::runtime_error("context source asset checksum mismatch");
    }

    nlohmann::json files = nlohmann::json::object();
    for (const auto& file : std::filesystem::recursive_directory_iterator(entry.artifact.path)) {
      if (file.is_regular_file()) {
        const auto name = file.path().lexically_relative(entry.artifact.path).generic_string();
        safe_relative(name);
        if (file.file_size() > kMaxContextBytes / 2) {
          throw std::runtime_error("Core AI context exceeds 256 MiB limit");
        }
        files[name] = hex(read_text(file.path()));
      }
    }
    if (!files.contains("main.mlirb") || !files.contains("main.hash") ||
        !files.contains("metadata.json")) {
      throw std::runtime_error("context source asset files are incomplete");
    }
    if (read_text(entry.artifact.path / "main.hash") !=
        unhex(context_digest(read_text(entry.artifact.path / "main.mlirb")))) {
      throw std::runtime_error("context source bytecode checksum mismatch");
    }

    document["partitions"][key] = {{"graph", entry.graph.json()},
                                   {"asset_sha256", entry.artifact.digest},
                                   {"function", entry.artifact.function},
                                   {"input_names", entry.artifact.inputs},
                                   {"output_names", entry.artifact.outputs},
                                   {"files", std::move(files)}};
  }

  auto result = document.dump();
  if (result.size() > kMaxContextBytes) {
    throw std::runtime_error("Core AI context exceeds 256 MiB limit");
  }
  return result;
}

void publish_context(const std::filesystem::path& path, const std::string& content) {
  auto temporary = path.string() + ".tmp-XXXXXX";
  int fd = mkstemp(temporary.data());
  if (fd < 0) {
    throw std::runtime_error("cannot stage Core AI context: " + std::string(std::strerror(errno)));
  }
  close(fd);

  struct Cleanup {
    std::filesystem::path p;

    ~Cleanup() {
      std::error_code e;
      std::filesystem::remove(p, e);
    }
  } cleanup{temporary};

  write_text(temporary, content);
  if (renameatx_np(AT_FDCWD, temporary.c_str(), AT_FDCWD, path.c_str(), RENAME_EXCL)) {
    throw std::runtime_error("cannot publish Core AI context without overwriting an existing file");
  }
}

std::filesystem::path resolve_context_path(const std::filesystem::path& model,
                                           const std::string& relative) {
  if (model.empty()) {
    throw std::runtime_error("external EPContext loaded from memory requires ep.context_file_path");
  }

  const auto path = safe_relative(relative);
  auto current = std::filesystem::absolute(model).parent_path();
  for (const auto& part : path) {
    current /= part;
    if (std::filesystem::is_symlink(std::filesystem::symlink_status(current))) {
      throw std::runtime_error("context symlinks are not supported");
    }
  }

  if (!std::filesystem::is_regular_file(current)) {
    throw std::runtime_error("external Core AI context file is missing");
  }
  if (std::filesystem::file_size(current) > kMaxContextBytes) {
    throw std::runtime_error("Core AI context exceeds 256 MiB limit");
  }
  return current;
}

LoadedContext::LoadedContext(const std::string& content) {
  if (content.size() > kMaxContextBytes) {
    throw std::runtime_error("Core AI context exceeds 256 MiB limit");
  }
  const auto document = nlohmann::json::parse(content);
  if (!document.at("schema_version").is_number_integer() || document.at("schema_version") != 1 ||
      document.at("compatibility") != kContextCompatibility ||
      !document.at("partitions").is_object() || document.at("partitions").empty()) {
    throw std::runtime_error("incompatible Core AI context");
  }

  auto temporary = (std::filesystem::temp_directory_path() / "coreai-context-XXXXXX").string();
  if (!mkdtemp(temporary.data())) {
    throw std::runtime_error("cannot create context extraction directory");
  }
  root_ = temporary;
  try {
    for (const auto& [key, value] : document.at("partitions").items()) {
      auto graph = Graph::from_json(value.at("graph"));
      if (key != graph.catalog_fingerprint()) {
        throw std::runtime_error("context graph checksum mismatch");
      }
      const auto asset = root_ / key / "model.aimodel";
      ContextPartition entry{std::move(graph),
                             {asset, value.at("asset_sha256"), value.at("function"),
                              value.at("input_names"), value.at("output_names")}};
      validate_aliases(entry);

      const auto& files = value.at("files");
      if (!files.is_object() || !files.contains("main.mlirb") || !files.contains("main.hash") ||
          !files.contains("metadata.json")) {
        throw std::runtime_error("context asset files are incomplete");
      }
      for (const auto& [name, encoded] : files.items()) {
        const auto file = asset / safe_relative(name);
        std::filesystem::create_directories(file.parent_path());
        write_text(file, unhex(encoded.get<std::string>()));
      }

      if (directory_hash(asset) != entry.artifact.digest) {
        throw std::runtime_error("context asset checksum mismatch");
      }
      if (read_text(asset / "main.hash") !=
          unhex(context_digest(read_text(asset / "main.mlirb")))) {
        throw std::runtime_error("context bytecode checksum mismatch");
      }
      partitions_.emplace(key, std::move(entry));
    }
  } catch (...) {
    std::filesystem::remove_all(root_);
    throw;
  }
}

LoadedContext::~LoadedContext() {
  std::error_code ignored;
  std::filesystem::remove_all(root_, ignored);
}

const ContextPartition& LoadedContext::partition(const std::string& key) const {
  const auto found = partitions_.find(key);
  if (found == partitions_.end()) {
    throw std::runtime_error("Core AI context partition is missing");
  }
  return found->second;
}
} // namespace coreai_ep
