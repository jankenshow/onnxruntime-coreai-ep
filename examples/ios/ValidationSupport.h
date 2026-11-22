#pragma once
#include "coreai_ep/graph.h"
#include <cmath>
#include <limits>

namespace coreai_ios {
using Json = nlohmann::json;
inline std::filesystem::path resource(const std::filesystem::path& root, const std::string& name) {
  const std::filesystem::path path(name);
  if (path.empty() || path.is_absolute()) throw std::runtime_error("invalid fixture resource path");
  for (const auto& part : path) if (part == "..") throw std::runtime_error("invalid fixture resource traversal");
  if (!std::filesystem::exists(root / path)) throw std::runtime_error("missing fixture: " + name);
  return root / path;
}
struct Tensor {
  std::string name;
  coreai_ep::Shape shape;
  std::vector<float> data;
  explicit Tensor(const Json& value, bool output = false)
      : name(value.at("name")), shape(value.at("shape").get<coreai_ep::Shape>()),
        data(value.at("data").get<std::vector<float>>()) {
    if (coreai_ep::element_count(shape) != data.size()) throw std::runtime_error("invalid fixture tensor size");
    if (output) std::fill(data.begin(), data.end(), std::numeric_limits<float>::quiet_NaN());
  }
};
inline void compare(const float* actual, const std::vector<float>& expected) {
  for (size_t i = 0; i < expected.size(); ++i)
    if (!std::isfinite(actual[i]) || !std::isfinite(expected[i]) ||
        std::abs(actual[i] - expected[i]) > 1e-5f + 1e-4f * std::abs(expected[i]))
      throw std::runtime_error("output numerical mismatch at element " + std::to_string(i));
}
Json validate_ort(const std::filesystem::path& root, const std::string& plugin, const Json& model, bool cpu_only);
}  // namespace coreai_ios
