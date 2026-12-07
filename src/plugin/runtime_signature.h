#pragma once
#include "coreai_ep/graph.h"

namespace coreai_ep {
// Runtime dispatch needs boundary names, shapes and dtypes, never initializers
// or internal nodes. In particular, constant graph outputs retain no weights.
struct RuntimeSignature {
  std::vector<std::string> inputs, outputs;
  std::map<std::string, Value> values;

  explicit RuntimeSignature(const Graph& graph) : inputs(graph.inputs), outputs(graph.outputs) {
    for (const auto* boundary : {&inputs, &outputs}) {
      for (const auto& name : *boundary) {
        const auto& source = graph.values.at(name);
        Value value;
        value.shape = source.shape;
        value.dtype = source.dtype;
        values.emplace(name, std::move(value));
      }
    }
  }
};
} // namespace coreai_ep
