#pragma once
#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <vector>
#include <nlohmann/json.hpp>

namespace coreai_ep {
using Shape = std::vector<int64_t>;
struct Value {
  Shape shape;
  int32_t dtype = 1;  // ONNX FLOAT
  bool constant = false;
  bool overridable = false;
  std::vector<uint8_t> data;
};
struct Node {
  std::string op;
  std::string domain;
  int schema = 0;
  std::vector<std::string> inputs, outputs;
  nlohmann::json attributes = nlohmann::json::object();
};
struct Graph {
  std::map<std::string, Value> values;
  std::vector<std::string> inputs, outputs;
  std::vector<Node> nodes;
  int64_t opset = 17;
  nlohmann::json json() const;
  static Graph from_json(const nlohmann::json& document);
  void validate() const;
  std::string fingerprint() const;
  // Named dataflow identity for catalog lookup, independent of boundary order
  // and the ordering of independent nodes. Operand order and every value remain.
  std::string catalog_fingerprint() const;
  // Diagnostic/native-probe IR only: not a stable Core AI artifact writer.
  std::string coreai_mlir() const;
};
size_t element_count(const Shape& shape);
Shape broadcast_shape(const Shape& a, const Shape& b);
std::string sha256(const std::vector<uint8_t>& bytes);
std::string directory_hash(const std::filesystem::path& directory);
std::string read_text(const std::filesystem::path& path);
void write_text(const std::filesystem::path& path, const std::string& text);
}  // namespace coreai_ep
