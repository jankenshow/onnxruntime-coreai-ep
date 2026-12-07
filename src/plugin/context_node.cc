#include "context_node.h"
#include <algorithm>
#include <cstring>
#include <set>

namespace coreai_ep {
namespace {
const OrtOpAttr* attribute(const OrtApi& api, const OrtNode* node, const char* name,
                           OrtOpAttrType wanted, bool required) {
  const OrtOpAttr* attr = nullptr;
  auto* status = api.Node_GetAttributeByName(node, name, &attr);
  if (status && !required && api.GetErrorCode(status) == ORT_NOT_FOUND) {
    api.ReleaseStatus(status);
    return nullptr;
  }
  check(api, status);
  if (!attr) {
    if (required) {
      throw std::runtime_error(std::string("missing context attribute: ") + name);
    }
    return nullptr;
  }

  OrtOpAttrType type;
  check(api, api.OpAttr_GetType(attr, &type));
  if (type != wanted) {
    throw std::runtime_error(std::string("invalid context attribute type: ") + name);
  }
  return attr;
}
} // namespace

bool is_context_node(const OrtApi& api, const OrtNode* node) {
  const char *op = nullptr, *domain = nullptr;
  check(api, api.Node_GetOperatorType(node, &op));
  check(api, api.Node_GetDomain(node, &domain));
  return std::string(op) == "EPContext" && std::string(domain) == "com.microsoft";
}

std::string context_string(const OrtApi& api, const OrtNode* node, const char* name,
                           bool required) {
  const auto* attr = attribute(api, node, name, ORT_OP_ATTR_STRING, required);
  if (!attr) {
    return {};
  }

  size_t bytes = 0;
  if (auto* status = api.ReadOpAttr(attr, ORT_OP_ATTR_STRING, nullptr, 0, &bytes)) {
    api.ReleaseStatus(status);
  }
  if (bytes > kMaxContextBytes) {
    throw std::runtime_error("Core AI context attribute exceeds size limit");
  }

  std::string result(bytes, '\0');
  if (bytes) {
    check(api, api.ReadOpAttr(attr, ORT_OP_ATTR_STRING, result.data(), bytes, &bytes));
  }
  return result;
}

int64_t context_integer(const OrtApi& api, const OrtNode* node, const char* name) {
  const auto* attr = attribute(api, node, name, ORT_OP_ATTR_INT, true);
  int64_t result = 0;
  size_t bytes = 0;
  check(api, api.ReadOpAttr(attr, ORT_OP_ATTR_INT, &result, sizeof(result), &bytes));
  return result;
}

void validate_context_boundary(const OrtApi& api, const OrtNode* node, const Graph& graph) {
  for (bool input : {true, false}) {
    const auto names = node_names(api, node, input);
    const auto& expected = input ? graph.inputs : graph.outputs;
    std::vector<std::string> runtime_names;
    for (const auto& name : names) {
      const auto value = graph.values.find(name);
      if (input && value != graph.values.end() && value->second.constant) {
        continue;
      }
      runtime_names.push_back(name);
    }
    if (runtime_names.size() != expected.size() ||
        std::set<std::string>(runtime_names.begin(), runtime_names.end()) !=
            std::set<std::string>(expected.begin(), expected.end())) {
      throw std::runtime_error("context node boundary names mismatch");
    }

    std::vector<const OrtValueInfo*> values(names.size());
    check(api, input ? api.Node_GetInputs(node, values.data(), values.size())
                     : api.Node_GetOutputs(node, values.data(), values.size()));
    for (size_t i = 0; i < values.size(); ++i) {
      const OrtTypeInfo* type = nullptr;
      const OrtTensorTypeAndShapeInfo* tensor = nullptr;
      check(api, api.GetValueInfoTypeInfo(values[i], &type));
      if (!type) {
        throw std::runtime_error("missing context boundary type");
      }
      check(api, api.CastTypeInfoToTensorInfo(type, &tensor));
      if (!tensor) {
        throw std::runtime_error("context boundary must be a tensor");
      }

      size_t rank = 0;
      ONNXTensorElementDataType dtype;
      check(api, api.GetDimensionsCount(tensor, &rank));
      check(api, api.GetTensorElementType(tensor, &dtype));
      const auto& spec = graph.values.at(names[i]);
      if (input && spec.constant) {
        bool constant = false;
        check(api, api.ValueInfo_IsConstantInitializer(values[i], &constant));
        if (!constant) {
          throw std::runtime_error("context constant input was replaced by a runtime input");
        }
        const OrtValue* initializer = nullptr;
        check(api, api.ValueInfo_GetInitializerValue(values[i], &initializer));
        if (!initializer) {
          throw std::runtime_error("context constant input is missing");
        }

        size_t bytes = 0;
        const void* data = nullptr;
        check(api, api.GetTensorSizeInBytes(initializer, &bytes));
        check(api, api.GetTensorData(initializer, &data));
        if (bytes != spec.data.size() || std::memcmp(data, spec.data.data(), bytes)) {
          throw std::runtime_error("context constant input bytes mismatch");
        }
      }

      if (rank != spec.shape.size() || dtype != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        throw std::runtime_error("context boundary dtype/rank mismatch");
      }
      Shape shape(rank);
      check(api, api.GetDimensions(tensor, shape.data(), rank));
      if (shape != spec.shape) {
        throw std::runtime_error("context boundary shape mismatch");
      }
    }
  }
}

OrtNode* make_context_node(const OrtApi& api, const OrtNode* fused, const Graph& graph,
                           const std::string& locator, bool embedded, const std::string& digest,
                           const std::string& prefix) {
  const auto* editor = api.GetModelEditorApi();
  if (!editor) {
    throw std::runtime_error("EPContext export requires ORT Model Editor API");
  }
  std::vector<OrtOpAttr*> attrs;

  struct Cleanup {
    const OrtApi& api;
    std::vector<OrtOpAttr*>& attrs;

    ~Cleanup() {
      for (auto* a : attrs) {
        api.ReleaseOpAttr(a);
      }
    }
  } cleanup{api, attrs};

  auto string = [&](const char* name, const std::string& value) {
    if (value.size() > kMaxContextBytes) {
      throw std::runtime_error("context attribute exceeds size limit");
    }
    OrtOpAttr* attr = nullptr;
    check(api, api.CreateOpAttr(name, value.data(), static_cast<int>(value.size()),
                                ORT_OP_ATTR_STRING, &attr));
    attrs.push_back(attr);
  };
  auto integer = [&](const char* name, int64_t value) {
    OrtOpAttr* attr = nullptr;
    check(api, api.CreateOpAttr(name, &value, 1, ORT_OP_ATTR_INT, &attr));
    attrs.push_back(attr);
  };

  const auto key = graph.catalog_fingerprint();
  string("source", "CoreAIExecutionProvider");
  string("ep_sdk_version", kContextCompatibility);
  string("ep_cache_context", locator);
  string("partition_name", prefix + "coreai_" + key);
  string("notes", nlohmann::json{{"schema_version", 1}, {"sha256", digest}, {"graph", key}}.dump());
  integer("embed_mode", embedded ? 1 : 0);
  integer("main_context", 1);

  auto inputs = node_names(api, fused, true);
  const auto outputs = node_names(api, fused, false);
  std::vector<const char*> in, out;
  for (const auto& name : inputs) {
    in.push_back(name.c_str());
  }
  for (const auto& name : outputs) {
    out.push_back(name.c_str());
  }

  OrtNode* node = nullptr;
  const char* fused_name = nullptr;
  check(api, api.Node_GetName(fused, &fused_name));
  // ORT 1.27 associates returned EPContext nodes with fused nodes by name.
  check(api, editor->CreateNode("EPContext", "com.microsoft", fused_name, in.data(), in.size(),
                                out.data(), out.size(), attrs.data(), attrs.size(), &node));
  return node;
}
} // namespace coreai_ep
