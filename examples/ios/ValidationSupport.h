#pragma once
#include "coreai_ep/graph.h"
#include <TargetConditionals.h>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <span>

namespace coreai_ios {
using Json = nlohmann::json;

inline bool low_memory_validation(const Json& model) {
  if (const char* mode = std::getenv("COREAI_VALIDATION_LOW_MEMORY")) {
    if (std::string(mode) == "1") {
      return true;
    }
  }
#if TARGET_OS_IPHONE
  return model.value("sequential_cpu_reference", false);
#else
  (void)model;
  return false;
#endif
}

inline std::filesystem::path resource(const std::filesystem::path& root, const std::string& name) {
  const std::filesystem::path path(name);
  if (path.empty() || path.is_absolute()) {
    throw std::runtime_error("invalid fixture resource path");
  }
  for (const auto& part : path) {
    if (part == "..") {
      throw std::runtime_error("invalid fixture resource traversal");
    }
  }
  if (!std::filesystem::exists(root / path)) {
    throw std::runtime_error("missing fixture: " + name);
  }
  return root / path;
}

inline std::vector<float> tensor_data(const std::filesystem::path& root, const Json& value) {
  const auto count = coreai_ep::element_count(value.at("shape").get<coreai_ep::Shape>());
  if (value.contains("data")) {
    if (value.contains("data_file")) {
      throw std::runtime_error("ambiguous fixture tensor storage");
    }
    auto data = value.at("data").get<std::vector<float>>();
    if (data.size() != count) {
      throw std::runtime_error("invalid fixture tensor size");
    }
    return data;
  }

  if (root.empty() || value.value("dtype", std::string("float32")) != "float32") {
    throw std::runtime_error("binary fixtures require FP32 and a resource root");
  }
  if constexpr (std::endian::native != std::endian::little) {
    throw std::runtime_error("little-endian FP32 fixtures required");
  }
  auto path = resource(root, value.at("data_file"));
  if (std::filesystem::file_size(path) != count * sizeof(float)) {
    throw std::runtime_error("binary fixture byte count mismatch");
  }
  std::vector<float> data(count);
  std::ifstream file(path, std::ios::binary);
  if (!file.read(reinterpret_cast<char*>(data.data()), data.size() * sizeof(float))) {
    throw std::runtime_error("cannot read binary fixture tensor");
  }
  return data;
}

struct Tensor {
  std::string name;
  coreai_ep::Shape shape;
  std::vector<float> data;

  explicit Tensor(const Json& value, bool output = false, const std::filesystem::path& root = {})
      : name(value.at("name")), shape(value.at("shape").get<coreai_ep::Shape>()),
        data(output ? std::vector<float>(coreai_ep::element_count(shape),
                                         std::numeric_limits<float>::quiet_NaN())
                    : tensor_data(root, value)) {}
};

inline void compare(const float* actual, const std::vector<float>& expected, float atol = 1e-5f,
                    float rtol = 1e-4f) {
  if (!std::isfinite(atol) || !std::isfinite(rtol) || atol < 0 || rtol < 0) {
    throw std::runtime_error("invalid numerical tolerance");
  }
  for (size_t i = 0; i < expected.size(); ++i) {
    if (!std::isfinite(actual[i]) || !std::isfinite(expected[i]) ||
        std::abs(actual[i] - expected[i]) > atol + rtol * std::abs(expected[i])) {
      throw std::runtime_error("output numerical mismatch at element " + std::to_string(i) +
                               " actual=" + std::to_string(actual[i]) +
                               " expected=" + std::to_string(expected[i]));
    }
  }
}

struct NumericalValidationError : std::runtime_error {
  Json evidence;

  explicit NumericalValidationError(Json result)
      : std::runtime_error(
            "output numerical mismatch; see numerical_checks for run, output and reference"),
        evidence(std::move(result)) {}
};

// Keep every comparison, including failed outputs, so a deep model's first
// mismatch does not hide the remaining outputs or subsequent input cases.
struct NumericalChecks {
  Json values = Json::array();
  bool passed = true;

  void check(const float* actual, std::span<const float> expected, size_t run,
             const std::string& output, const std::string& reference, float atol, float rtol) {
    if (!std::isfinite(atol) || !std::isfinite(rtol) || atol < 0 || rtol < 0) {
      throw std::runtime_error("invalid numerical tolerance");
    }

    size_t failures = 0, nonfinite = 0;
    double max_error = 0, max_ratio = 0, squared = 0;
    bool unbounded_ratio = false;
    Json first = nullptr;
    for (size_t i = 0; i < expected.size(); ++i) {
      const bool finite = std::isfinite(actual[i]) && std::isfinite(expected[i]);
      const double error = finite ? std::abs(double(actual[i]) - double(expected[i])) : 0;
      const double allowed = double(atol) + double(rtol) * std::abs(double(expected[i]));
      // Preserve the existing FP32 elementwise acceptance rule.
      const bool bad =
          !finite || std::abs(actual[i] - expected[i]) > atol + rtol * std::abs(expected[i]);
      if (!finite) {
        ++nonfinite;
      } else {
        max_error = std::max(max_error, error);
        squared += error * error;
        if (allowed > 0) {
          max_ratio = std::max(max_ratio, error / allowed);
        } else if (error > 0) {
          unbounded_ratio = true;
        }
      }
      if (bad) {
        ++failures;
        if (first.is_null()) {
          first = {{"index", i},
                   {"actual", actual[i]},
                   {"expected", expected[i]},
                   {"allowed_error", allowed}};
        }
      }
    }

    values.push_back(
        {{"run", run},
         {"output", output},
         {"reference", reference},
         {"elements", expected.size()},
         {"passed", failures == 0},
         {"failed_elements", failures},
         {"nonfinite_elements", nonfinite},
         {"max_abs_error", max_error},
         {"rms_error", expected.empty() ? 0 : std::sqrt(squared / expected.size())},
         {"max_tolerance_ratio", nonfinite || unbounded_ratio ? Json(nullptr) : Json(max_ratio)},
         {"first_failure", first}});
    passed = passed && failures == 0;
  }

  void check_tensor(const float* actual, const std::filesystem::path& root, const Json& tensor,
                    size_t run, const std::string& output, const std::string& reference, float atol,
                    float rtol) {
    if (tensor.contains("data")) {
      check(actual, tensor_data(root, tensor), run, output, reference, atol, rtol);
      return;
    }
    if (root.empty()) {
      throw std::runtime_error("binary comparison requires a resource root");
    }
    if (tensor.value("dtype", std::string("float32")) != "float32") {
      throw std::runtime_error("comparison requires FP32 reference storage");
    }
    if constexpr (std::endian::native != std::endian::little) {
      throw std::runtime_error("little-endian FP32 fixtures required");
    }

    const auto count = coreai_ep::element_count(tensor.at("shape").get<coreai_ep::Shape>());
    auto path = resource(root, tensor.at("data_file"));
    if (std::filesystem::file_size(path) != count * sizeof(float)) {
      throw std::runtime_error("binary comparison byte count mismatch");
    }
    std::ifstream file(path, std::ios::binary);
    std::vector<float> buffer(std::min<size_t>(count, 16384));
    Json total{{"run", run},
               {"output", output},
               {"reference", reference},
               {"elements", count},
               {"passed", true},
               {"failed_elements", size_t(0)},
               {"nonfinite_elements", size_t(0)},
               {"max_abs_error", 0.0},
               {"max_tolerance_ratio", 0.0},
               {"first_failure", nullptr}};
    double squared = 0;

    for (size_t offset = 0; offset < count; offset += buffer.size()) {
      auto length = std::min(buffer.size(), count - offset);
      if (!file.read(reinterpret_cast<char*>(buffer.data()), length * sizeof(float))) {
        throw std::runtime_error("cannot read comparison reference");
      }
      check(actual + offset, std::span<const float>(buffer.data(), length), run, output, reference,
            atol, rtol);
      auto part = std::move(values.back());
      values.erase(values.end() - 1);
      total["failed_elements"] =
          total["failed_elements"].get<size_t>() + part["failed_elements"].get<size_t>();
      total["nonfinite_elements"] =
          total["nonfinite_elements"].get<size_t>() + part["nonfinite_elements"].get<size_t>();
      total["max_abs_error"] =
          std::max(total["max_abs_error"].get<double>(), part["max_abs_error"].get<double>());
      if (part["max_tolerance_ratio"].is_null()) {
        total["max_tolerance_ratio"] = nullptr;
      } else if (!total["max_tolerance_ratio"].is_null()) {
        total["max_tolerance_ratio"] = std::max(total["max_tolerance_ratio"].get<double>(),
                                                part["max_tolerance_ratio"].get<double>());
      }
      if (total["first_failure"].is_null() && !part["first_failure"].is_null()) {
        total["first_failure"] = part["first_failure"];
        total["first_failure"]["index"] = offset + part["first_failure"]["index"].get<size_t>();
      }
      const auto rms = part["rms_error"].get<double>();
      squared += rms * rms * length;
    }

    total["passed"] = total["failed_elements"].get<size_t>() == 0;
    total["rms_error"] = std::sqrt(squared / count);
    values.push_back(std::move(total));
  }

  void finish(const Json& result) const {
    if (!passed) {
      auto evidence = result;
      evidence["numerical_checks"] = values;
      throw NumericalValidationError(std::move(evidence));
    }
  }
};

inline void save_diagnostic_tensor(const std::string& stage, const std::string& model, size_t run,
                                   size_t output, const float* data, size_t size) {
  const char* destination = std::getenv("COREAI_VALIDATION_EVIDENCE_DIRECTORY");
  if (!destination || !*destination) {
    return;
  }
  for (const auto& name : {stage, model}) {
    if (name.empty() || name == "." || name == ".." || name.find('/') != std::string::npos ||
        name.find('\\') != std::string::npos) {
      throw std::runtime_error("invalid diagnostic tensor name");
    }
  }

  const auto directory = std::filesystem::path(destination) / stage / model;
  std::filesystem::create_directories(directory);
  std::ofstream file(directory / (std::to_string(run) + "-" + std::to_string(output) + ".bin"),
                     std::ios::binary);
  if (!file.write(reinterpret_cast<const char*>(data), size * sizeof(float))) {
    throw std::runtime_error("cannot save diagnostic tensor");
  }
}

Json validate_ort(const std::filesystem::path& root, const std::string& plugin, const Json& model,
                  bool cpu_only);
Json validate_cpu_reference(const std::filesystem::path& root, const Json& model,
                            const std::filesystem::path& evidence_directory = {});
} // namespace coreai_ios
