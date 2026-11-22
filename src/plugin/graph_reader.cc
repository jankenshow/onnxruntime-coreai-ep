#include "graph_reader.h"
#include <cstring>
namespace coreai_ep {
namespace {
std::string read_value(const OrtApi& api, const OrtValueInfo* value, Graph& graph, bool fused_immutable_initializers) {
  if (!value) return {};
  const char* name = nullptr;
  check(api, api.GetValueInfoName(value, &name));
  if (!name || !*name) return {};
  if (graph.values.contains(name)) return name;
  const OrtTypeInfo* type = nullptr;
  check(api, api.GetValueInfoTypeInfo(value, &type));
  if (!type) throw std::runtime_error("missing inferred type");
  const OrtTensorTypeAndShapeInfo* tensor = nullptr;
  check(api, api.CastTypeInfoToTensorInfo(type, &tensor));
  if (!tensor) throw std::runtime_error("only tensors are supported");
  ONNXTensorElementDataType dtype;
  size_t rank = 0;
  check(api, api.GetTensorElementType(tensor, &dtype));
  check(api, api.GetDimensionsCount(tensor, &rank));
  if (rank > 16) throw std::runtime_error("rank exceeds limit");
  Value result;
  result.dtype = static_cast<int32_t>(dtype);
  result.shape.resize(rank);
  check(api, api.GetDimensions(tensor, result.shape.data(), rank));
  check(api, api.ValueInfo_IsConstantInitializer(value, &result.constant));
  check(api, api.ValueInfo_IsOptionalGraphInput(value, &result.overridable));
  if (fused_immutable_initializers && result.overridable) {
    const OrtValue* initializer = nullptr;
    check(api, api.ValueInfo_GetInitializerValue(value, &initializer));
    if (initializer) { result.constant = true; result.overridable = false; }
  }
  if (result.dtype != 1) throw std::runtime_error("only FP32 is supported");
  const auto bytes = element_count(result.shape) * sizeof(float);
  if (result.constant) {
    const OrtValue* initializer = nullptr;
    check(api, api.ValueInfo_GetInitializerValue(value, &initializer));
    if (!initializer) throw std::runtime_error("missing initializer data");
    const void* data = nullptr;
    size_t actual_bytes = 0;
    check(api, api.GetTensorSizeInBytes(initializer, &actual_bytes));
    if (actual_bytes != bytes) throw std::runtime_error("initializer shape/data mismatch");
    check(api, api.GetTensorData(initializer, &data));
    result.data.resize(bytes);
    std::memcpy(result.data.data(), data, bytes);
  }
  graph.values.emplace(name, std::move(result));
  return name;
}
}
std::vector<std::string> node_names(const OrtApi& api, const OrtNode* node, bool inputs) {
  size_t count = 0;
  check(api, inputs ? api.Node_GetNumInputs(node, &count) : api.Node_GetNumOutputs(node, &count));
  std::vector<const OrtValueInfo*> values(count);
  check(api, inputs ? api.Node_GetInputs(node, values.data(), count) : api.Node_GetOutputs(node, values.data(), count));
  std::vector<std::string> result;
  for (const auto* value : values) {
    const char* name = nullptr;
    if (value) check(api, api.GetValueInfoName(value, &name));
    result.emplace_back(name ? name : "");
  }
  return result;
}
std::vector<PartitionNode> read_dependencies(const OrtApi& api, const std::vector<const OrtNode*>& nodes) {
  std::vector<PartitionNode> result;
  std::map<std::string, size_t> producers;
  for (size_t i = 0; i < nodes.size(); ++i) {
    size_t id = 0;
    check(api, api.Node_GetId(nodes[i], &id));
    result.push_back({id, false, {}});
    for (const auto& name : node_names(api, nodes[i], false)) if (!name.empty())
      if (!producers.emplace(name, i).second) throw std::runtime_error("multiple node producers for " + name);
  }
  for (size_t i = 0; i < nodes.size(); ++i) {
    auto inputs = node_names(api, nodes[i], true);
    // Unsupported control-flow nodes can capture values from this scope.
    // These edges must constrain fusion even though their bodies stay on CPU.
    size_t count = 0;
    check(api, api.Node_GetNumImplicitInputs(nodes[i], &count));
    std::vector<const OrtValueInfo*> implicit(count);
    check(api, api.Node_GetImplicitInputs(nodes[i], implicit.data(), count));
    for (const auto* value : implicit) {
      const char* name = nullptr;
      if (value) check(api, api.GetValueInfoName(value, &name));
      if (name && *name) inputs.emplace_back(name);
    }
    for (const auto& input : inputs) {
      const auto producer = producers.find(input);
      if (producer != producers.end()) result[producer->second].consumers.push_back(result[i].id);
    }
  }
  return result;
}
Graph read_graph(const OrtApi& api, const OrtGraph* source, bool fused_immutable_initializers) {
  Graph graph;
  size_t count = 0;
  check(api, api.Graph_GetNumOperatorSets(source, &count));
  std::vector<const char*> domains(count);
  std::vector<int64_t> versions(count);
  check(api, api.Graph_GetOperatorSets(source, domains.data(), versions.data(), count));
  graph.opset = 0;
  for (size_t i = 0; i < count; ++i) if (std::string(domains[i]).empty()) graph.opset = versions[i];
  auto read_boundary = [&](bool inputs) {
    check(api, inputs ? api.Graph_GetNumInputs(source, &count) : api.Graph_GetNumOutputs(source, &count));
    std::vector<const OrtValueInfo*> values(count);
    check(api, inputs ? api.Graph_GetInputs(source, values.data(), count) : api.Graph_GetOutputs(source, values.data(), count));
    for (const auto* value : values) {
      auto name = read_value(api, value, graph, fused_immutable_initializers);
      if (name.empty()) throw std::runtime_error("empty boundary value");
      if (!inputs || !graph.values.at(name).constant) (inputs ? graph.inputs : graph.outputs).push_back(name);
    }
  };
  read_boundary(true);
  read_boundary(false);
  check(api, api.Graph_GetNumNodes(source, &count));
  std::vector<const OrtNode*> nodes(count);
  check(api, api.Graph_GetNodes(source, nodes.data(), count));
  for (const auto* source_node : nodes) {
    Node node;
    const char* text = nullptr;
    check(api, api.Node_GetOperatorType(source_node, &text)); node.op = text;
    check(api, api.Node_GetDomain(source_node, &text)); node.domain = text;
    check(api, api.Node_GetSinceVersion(source_node, &node.schema));
    size_t attributes = 0, implicit = 0;
    check(api, api.Node_GetNumAttributes(source_node, &attributes));
    check(api, api.Node_GetNumImplicitInputs(source_node, &implicit));
    if (attributes || implicit) throw std::runtime_error("attributes or nested scope are not supported");
    for (bool inputs : {true, false}) {
      size_t size = 0;
      check(api, inputs ? api.Node_GetNumInputs(source_node, &size) : api.Node_GetNumOutputs(source_node, &size));
      std::vector<const OrtValueInfo*> values(size);
      check(api, inputs ? api.Node_GetInputs(source_node, values.data(), size) : api.Node_GetOutputs(source_node, values.data(), size));
      for (const auto* value : values) (inputs ? node.inputs : node.outputs).push_back(read_value(api, value, graph, fused_immutable_initializers));
    }
    graph.nodes.push_back(std::move(node));
  }
  graph.validate();
  return graph;
}
}
