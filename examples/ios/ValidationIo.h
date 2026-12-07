#pragma once
#include "ValidationSupport.h"
#include <onnxruntime_cxx_api.h>
#include <set>

namespace coreai_ios {
inline void check_type(const Ort::TypeInfo& type, const Json& spec) {
  auto info = type.GetTensorTypeAndShapeInfo();
  auto shape = info.GetShape();
  const auto expected = spec.at("shape").get<coreai_ep::Shape>();
  if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
      spec.value("dtype", std::string("float32")) != "float32" || shape.size() != expected.size()) {
    throw std::runtime_error("I/O type or rank mismatch");
  }
  for (size_t i = 0; i < shape.size(); ++i) {
    if (shape[i] >= 0 && shape[i] != expected[i]) {
      throw std::runtime_error("I/O shape mismatch");
    }
  }
}

inline void check_signature(const Ort::Session& session, const Json& run) {
  Ort::AllocatorWithDefaultOptions alloc;
  if (session.GetOutputCount() != run.at("outputs").size()) {
    throw std::runtime_error("public output count mismatch");
  }
  for (size_t i = 0; i < session.GetOutputCount(); ++i) {
    const auto& spec = run.at("outputs").at(i);
    if (spec.at("name") != session.GetOutputNameAllocated(i, alloc).get()) {
      throw std::runtime_error("public output order mismatch");
    }
    check_type(session.GetOutputTypeInfo(i), spec);
  }

  std::map<std::string, Ort::TypeInfo> declarations;
  std::set<std::string> required;
  for (size_t i = 0; i < session.GetInputCount(); ++i) {
    std::string name = session.GetInputNameAllocated(i, alloc).get();
    required.insert(name);
    declarations.emplace(name, session.GetInputTypeInfo(i));
  }
  for (size_t i = 0; i < session.GetOverridableInitializerCount(); ++i) {
    declarations.emplace(session.GetOverridableInitializerNameAllocated(i, alloc).get(),
                         session.GetOverridableInitializerTypeInfo(i));
  }
  for (const auto& spec : run.at("inputs")) {
    const std::string name = spec.at("name");
    auto entry = declarations.find(name);
    if (entry == declarations.end()) {
      throw std::runtime_error("unknown or duplicate supplied input");
    }
    check_type(entry->second, spec);
    declarations.erase(entry);
    required.erase(name);
  }
  if (!required.empty()) {
    throw std::runtime_error("missing required input");
  }
}
} // namespace coreai_ios
