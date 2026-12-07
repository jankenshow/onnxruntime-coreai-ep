#include "coreai_ep/graph.h"
#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>

namespace coreai_ep {
namespace {
std::string hex(const std::vector<uint8_t>& bytes) {
  static constexpr char digits[] = "0123456789abcdef";
  std::string out;
  out.reserve(bytes.size() * 2);
  for (auto b : bytes) {
    out += digits[b >> 4];
    out += digits[b & 15];
  }
  return out;
}

std::vector<uint8_t> unhex(const std::string& text) {
  if (text.size() % 2) {
    throw std::runtime_error("odd-length tensor hex data");
  }
  auto nibble = [](char c) -> uint8_t {
    if (c >= '0' && c <= '9') {
      return c - '0';
    }
    if (c >= 'a' && c <= 'f') {
      return c - 'a' + 10;
    }
    throw std::runtime_error("invalid tensor hex data");
  };

  std::vector<uint8_t> bytes;
  for (size_t i = 0; i < text.size(); i += 2) {
    bytes.push_back((nibble(text[i]) << 4) | nibble(text[i + 1]));
  }
  return bytes;
}

std::string tensor_type(const Shape& shape) {
  std::string out = "tensor<";
  for (auto d : shape) {
    out += std::to_string(d) + "x";
  }
  return out + "f32>";
}

std::string quote(const std::string& value) {
  std::string out = "\"";
  static constexpr char digits[] = "0123456789ABCDEF";
  for (unsigned char c : value) {
    if (c < 32 || c > 126 || c == '\\' || c == '"') {
      out += '\\';
      out += digits[c >> 4];
      out += digits[c & 15];
    } else {
      out += static_cast<char>(c);
    }
  }
  return out + '"';
}
} // namespace

size_t element_count(const Shape& shape) {
  if (shape.size() > 16) {
    throw std::runtime_error("rank exceeds initial limit of 16");
  }

  size_t result = 1;
  for (auto d : shape) {
    if (d <= 0 || static_cast<uint64_t>(d) > std::numeric_limits<size_t>::max() / result) {
      throw std::runtime_error("shape must be positive, static, and non-overflowing");
    }
    result *= static_cast<size_t>(d);
  }

  if (result > std::numeric_limits<size_t>::max() / sizeof(float)) {
    throw std::runtime_error("tensor byte size overflow");
  }
  return result;
}

Shape broadcast_shape(const Shape& a, const Shape& b) {
  Shape output(std::max(a.size(), b.size()), 1);
  for (size_t i = 0; i < output.size(); ++i) {
    int64_t lhs = i < a.size() ? a[a.size() - i - 1] : 1;
    int64_t rhs = i < b.size() ? b[b.size() - i - 1] : 1;
    if (lhs <= 0 || rhs <= 0 || (lhs != rhs && lhs != 1 && rhs != 1)) {
      throw std::runtime_error("incompatible broadcast shape");
    }
    output[output.size() - i - 1] = std::max(lhs, rhs);
  }
  return output;
}

std::string sha256(const std::vector<uint8_t>& bytes) { return sha256(bytes.data(), bytes.size()); }

std::string sha256(const void* data, size_t size) {
  CC_SHA256_CTX context;
  CC_SHA256_Init(&context);
  size_t offset = 0;
  while (offset < size) {
    const auto chunk = static_cast<CC_LONG>(std::min<size_t>(size - offset, UINT32_MAX));
    CC_SHA256_Update(&context, static_cast<const uint8_t*>(data) + offset, chunk);
    offset += chunk;
  }

  std::vector<uint8_t> digest(CC_SHA256_DIGEST_LENGTH);
  CC_SHA256_Final(digest.data(), &context);
  return hex(digest);
}

nlohmann::json Graph::json(bool include_data) const {
  nlohmann::json result{{"schema_version", 1},
                        {"opset", opset},
                        {"inputs", inputs},
                        {"outputs", outputs},
                        {"values", nlohmann::json::object()},
                        {"nodes", nlohmann::json::array()}};
  for (const auto& [name, v] : values) {
    result["values"][name] = {{"shape", v.shape},
                              {"dtype", v.dtype},
                              {"constant", v.constant},
                              {"overridable", v.overridable},
                              {"data_hex", include_data ? hex(v.data) : std::string()}};
  }

  for (const auto& n : nodes) {
    auto attributes = n.attributes;
    // ORT materializes schema defaults. Absent and explicit defaults must have
    // the same catalog identity across host authoring and ORT API 25/27.
    nlohmann::json defaults = nlohmann::json::object();
    if (n.op == "Reshape") {
      defaults = {{"allowzero", 0}};
    }
    if (n.op == "ReduceMean") {
      defaults = {{"keepdims", 1}};
    }
    if (n.op == "Conv") {
      defaults = {{"auto_pad", "NOTSET"},
                  {"group", 1},
                  {"pads", {0, 0, 0, 0}},
                  {"dilations", {1, 1}},
                  {"strides", {1, 1}}};
    }
    if (n.op == "ConvTranspose") {
      defaults = {{"auto_pad", "NOTSET"}, {"group", 1},        {"pads", {0, 0, 0, 0}},
                  {"dilations", {1, 1}},  {"strides", {1, 1}}, {"output_padding", {0, 0}}};
    }
    if (n.op == "MaxPool") {
      defaults = {{"auto_pad", "NOTSET"}, {"pads", {0, 0, 0, 0}}, {"dilations", {1, 1}},
                  {"strides", {1, 1}},    {"ceil_mode", 0},       {"storage_order", 0}};
    }
    if (n.op == "Pad") {
      defaults = {{"mode", "constant"}};
    }
    if (n.op == "Split") {
      defaults = {{"axis", 0}};
    }
    if (n.op == "Gemm") {
      defaults = {{"alpha", 1.0}, {"beta", 1.0}, {"transA", 0}, {"transB", 0}};
    }
    if (n.op == "LayerNormalization") {
      defaults = {{"axis", -1}, {"epsilon", 1e-5f}, {"stash_type", 1}};
    }
    if (n.op == "Softmax") {
      defaults = {{"axis", -1}};
    }
    if (n.op == "Gather") {
      defaults = {{"axis", 0}};
    }
    if (n.op == "Flatten") {
      defaults = {{"axis", 1}};
    }

    for (const auto& [key, value] : defaults.items()) {
      if (attributes.contains(key) && attributes[key] == value) {
        attributes.erase(key);
      }
    }
    result["nodes"].push_back({{"op", n.op},
                               {"domain", n.domain},
                               {"schema", n.schema},
                               {"inputs", n.inputs},
                               {"outputs", n.outputs},
                               {"attributes", attributes}});
  }
  return result;
}

Graph Graph::from_json(const nlohmann::json& j) {
  if (j.at("schema_version") != 1) {
    throw std::runtime_error("unsupported GraphIR version");
  }

  Graph graph;
  graph.opset = j.at("opset").get<int64_t>();
  graph.inputs = j.at("inputs").get<std::vector<std::string>>();
  graph.outputs = j.at("outputs").get<std::vector<std::string>>();
  for (const auto& [name, v] : j.at("values").items()) {
    graph.values[name] = {v.at("shape").get<Shape>(), v.at("dtype").get<int32_t>(),
                          v.at("constant").get<bool>(), v.at("overridable").get<bool>(),
                          unhex(v.at("data_hex").get<std::string>())};
  }

  for (const auto& n : j.at("nodes")) {
    graph.nodes.push_back({n.at("op"), n.at("domain"), n.at("schema"), n.at("inputs"),
                           n.at("outputs"), n.at("attributes")});
  }
  graph.validate();
  return graph;
}

void Graph::validate() const {
  if (opset != 17) {
    throw std::runtime_error("initial converter accepts model opset 17 only");
  }
  if (nodes.empty() || outputs.empty()) {
    throw std::runtime_error("empty graph");
  }

  std::set<std::string> defined;
  for (const auto& [name, v] : values) {
    if (name.empty() || (v.dtype != 1 && !(v.dtype == 7 && v.constant)) || v.overridable) {
      throw std::runtime_error("only immutable FP32 tensors are supported");
    }
    const auto count = element_count(v.shape), width = v.dtype == 7 ? size_t(8) : sizeof(float);
    if (count > std::numeric_limits<size_t>::max() / width) {
      throw std::runtime_error("tensor byte size overflow");
    }
    const auto bytes = count * width;
    if (v.constant) {
      if (v.data.size() != bytes) {
        throw std::runtime_error("initializer byte size mismatch");
      }
      defined.insert(name);
    } else if (!v.data.empty()) {
      throw std::runtime_error("runtime value contains constant data");
    }
  }

  for (const auto& name : inputs) {
    if (!values.contains(name) || values.at(name).dtype != 1 || !defined.insert(name).second) {
      throw std::runtime_error("invalid graph input");
    }
  }

  for (const auto& node : nodes) {
    for (const auto& name : node.inputs) {
      if (!name.empty() && !defined.contains(name)) {
        throw std::runtime_error("missing or non-topological input: " + name);
      }
    }
    const auto expected = infer_node_shapes(node, values);
    for (size_t i = 0; i < node.outputs.size(); ++i) {
      const auto& output = node.outputs[i];
      if (!values.contains(output) || values.at(output).shape != expected.at(i) ||
          values.at(output).dtype != 1 || !defined.insert(output).second) {
        throw std::runtime_error("invalid output or inferred shape mismatch");
      }
    }
  }

  std::set<std::string> unique_outputs;
  for (const auto& name : outputs) {
    if (!defined.contains(name) || values.at(name).dtype != 1 ||
        !unique_outputs.insert(name).second) {
      throw std::runtime_error("invalid graph output");
    }
  }
}

namespace {
// Match the existing canonical JSON byte for byte without materializing the
// weights as a hex JSON string, a full dump, and another byte-vector copy.
std::string graph_digest(const nlohmann::json& metadata,
                         const std::map<std::string, Value>& values) {
  CC_SHA256_CTX context;
  CC_SHA256_Init(&context);
  auto update = [&](const std::string& text) {
    size_t offset = 0;
    while (offset < text.size()) {
      auto count = static_cast<CC_LONG>(std::min<size_t>(text.size() - offset, UINT32_MAX));
      CC_SHA256_Update(&context, text.data() + offset, count);
      offset += count;
    }
  };
  auto key = [&](const std::string& name) {
    update(nlohmann::json(name).dump());
    update(":");
  };

  constexpr char digits[] = "0123456789abcdef";
  std::array<char, 8192> buffer;
  update("{");
  bool first = true;
  for (const auto& [name, value] : metadata.items()) {
    if (!first) {
      update(",");
    }
    first = false;
    key(name);
    if (name != "values") {
      update(value.dump());
      continue;
    }

    update("{");
    bool first_value = true;
    for (const auto& [tensor, spec] : value.items()) {
      if (!first_value) {
        update(",");
      }
      first_value = false;
      key(tensor);
      update("{");
      bool first_field = true;
      for (const auto& [field, data] : spec.items()) {
        if (!first_field) {
          update(",");
        }
        first_field = false;
        key(field);
        if (field != "data_hex") {
          update(data.dump());
          continue;
        }

        update("\"");
        const auto& bytes = values.at(tensor).data;
        for (size_t start = 0; start < bytes.size(); start += buffer.size() / 2) {
          const auto count = std::min(buffer.size() / 2, bytes.size() - start);
          for (size_t i = 0; i < count; ++i) {
            auto b = bytes[start + i];
            buffer[2 * i] = digits[b >> 4];
            buffer[2 * i + 1] = digits[b & 15];
          }
          CC_SHA256_Update(&context, buffer.data(), static_cast<CC_LONG>(count * 2));
        }
        update("\"");
      }
      update("}");
    }
    update("}");
  }
  update("}");

  std::vector<uint8_t> digest(CC_SHA256_DIGEST_LENGTH);
  CC_SHA256_Final(digest.data(), &context);
  return hex(digest);
}
} // namespace

std::string Graph::fingerprint() const { return graph_digest(json(false), values); }

std::string Graph::catalog_fingerprint() const {
  validate();
  auto document = json(false);
  document["catalog_identity_version"] = 1;
  for (const char* key : {"inputs", "outputs"}) {
    std::sort(document[key].begin(), document[key].end());
  }

  // Hash-only representation: sorting by unique SSA outputs need not itself be
  // a topological execution order. The ordered operand lists preserve all edges.
  auto& nodes = document["nodes"];
  std::sort(nodes.begin(), nodes.end(),
            [](const auto& a, const auto& b) { return a.at("outputs") < b.at("outputs"); });
  return graph_digest(document, values);
}

std::string Graph::coreai_mlir() const {
  validate();
  for (const auto& node : nodes) {
    if (node.op != "Add" && node.op != "MatMul" && node.op != "Relu") {
      return "// Extended operator graph: see the adjacent GraphIR JSON snapshot.\n"
             "// Use coreai_ep_compile --emit-ir for executable AICode.\n";
    }
  }

  std::ostringstream out;
  std::map<std::string, std::string> ids;
  out << "\"builtin.module\"() ({\n  \"coreai.graph\"() <{arg_attrs = [";
  for (size_t i = 0; i < inputs.size(); ++i) {
    if (i) {
      out << ", ";
    }
    out << "{coreai.name = " << quote(inputs[i]) << "}";
  }
  out << "], function_type = (";
  for (size_t i = 0; i < inputs.size(); ++i) {
    if (i) {
      out << ", ";
    }
    out << tensor_type(values.at(inputs[i]).shape);
  }
  out << ") -> (";
  for (size_t i = 0; i < outputs.size(); ++i) {
    if (i) {
      out << ", ";
    }
    out << tensor_type(values.at(outputs[i]).shape);
  }
  out << "), param_decls = #param.decl.array<[]>, res_attrs = [";
  for (size_t i = 0; i < outputs.size(); ++i) {
    if (i) {
      out << ", ";
    }
    out << "{coreai.name = " << quote(outputs[i]) << "}";
  }
  out << "], sym_name = \"main\"}> ({\n  ^bb0(";
  for (size_t i = 0; i < inputs.size(); ++i) {
    if (i) {
      out << ", ";
    }
    ids[inputs[i]] = "%arg" + std::to_string(i);
    out << ids[inputs[i]] << ": " << tensor_type(values.at(inputs[i]).shape);
  }
  out << "):\n";
  size_t next = 0;

  for (const auto& [name, v] : values) {
    if (v.constant) {
      ids[name] = "%v" + std::to_string(next++);
      const auto type = tensor_type(v.shape);
      out << "    " << ids[name] << " = \"coreai.constant\"() <{value = dense<\"0x" << hex(v.data)
          << "\"> : " << type << "}> : () -> " << type << "\n";
    }
  }

  for (const auto& node : nodes) {
    const auto id = "%v" + std::to_string(next++);
    const auto op = node.op == "MatMul" ? "decomposable.broadcasting_batch_matmul"
                    : node.op == "Add"  ? "decomposable.broadcasting_add"
                                        : "relu";
    out << "    " << id << " = \"coreai." << op << "\"(";
    for (size_t i = 0; i < node.inputs.size(); ++i) {
      if (i) {
        out << ", ";
      }
      out << ids.at(node.inputs[i]);
    }
    out << ") : (";
    for (size_t i = 0; i < node.inputs.size(); ++i) {
      if (i) {
        out << ", ";
      }
      out << tensor_type(values.at(node.inputs[i]).shape);
    }
    out << ") -> " << tensor_type(values.at(node.outputs[0]).shape) << "\n";
    ids[node.outputs[0]] = id;
  }
  out << "    \"coreai.output\"(";
  for (size_t i = 0; i < outputs.size(); ++i) {
    if (i) {
      out << ", ";
    }
    out << ids.at(outputs[i]);
  }
  out << ") : (";
  for (size_t i = 0; i < outputs.size(); ++i) {
    if (i) {
      out << ", ";
    }
    out << tensor_type(values.at(outputs[i]).shape);
  }
  out << ") -> ()\n  }) : () -> ()\n}) : () -> ()\n";
  return out.str();
}

std::string read_text(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    throw std::runtime_error("cannot read: " + path.string());
  }
  std::string result{std::istreambuf_iterator<char>(input), {}};
  if (input.bad()) {
    throw std::runtime_error("read failed: " + path.string());
  }
  return result;
}

void write_text(const std::filesystem::path& path, const std::string& text) {
  std::ofstream output(path, std::ios::binary);
  output.write(text.data(), static_cast<std::streamsize>(text.size()));
  output.flush();
  if (!output) {
    throw std::runtime_error("write failed: " + path.string());
  }
}

std::string directory_hash(const std::filesystem::path& directory) {
  if (!std::filesystem::is_directory(directory) || std::filesystem::is_symlink(directory)) {
    throw std::runtime_error("asset is not a regular directory");
  }

  std::vector<std::filesystem::path> files;
  for (const auto& entry : std::filesystem::recursive_directory_iterator(directory)) {
    if (entry.is_symlink()) {
      throw std::runtime_error("asset symlinks are not supported");
    }
    if (entry.is_regular_file()) {
      files.push_back(entry.path().lexically_relative(directory));
    }
  }

  std::sort(files.begin(), files.end());
  nlohmann::json index = nlohmann::json::array();
  for (const auto& file : files) {
    std::ifstream input(directory / file, std::ios::binary);
    if (!input) {
      throw std::runtime_error("cannot read asset file");
    }
    CC_SHA256_CTX context;
    CC_SHA256_Init(&context);
    std::array<char, 65536> buffer;
    while (input) {
      input.read(buffer.data(), buffer.size());
      if (input.gcount()) {
        CC_SHA256_Update(&context, buffer.data(), static_cast<CC_LONG>(input.gcount()));
      }
    }
    if (!input.eof()) {
      throw std::runtime_error("asset file read failed");
    }
    std::vector<uint8_t> digest(CC_SHA256_DIGEST_LENGTH);
    CC_SHA256_Final(digest.data(), &context);
    index.push_back({file.generic_string(), hex(digest)});
  }

  auto text = index.dump();
  return sha256({text.begin(), text.end()});
}
} // namespace coreai_ep
