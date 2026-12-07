#pragma once
#include "ValidationCompare.h"
#include "coreai_ep/graph.h"
#include <algorithm>
#include <map>
#include <nlohmann/json.hpp>
#include <set>
#include <stdexcept>

namespace coreai_validation {
inline void check_numeric_failure(const nlohmann::json& check, const nlohmann::json& tolerances) {
  const auto failures = check.at("failed_elements").get<size_t>();
  const auto nonfinite = check.at("nonfinite_elements").get<size_t>();
  const auto& ratio = check.at("max_tolerance_ratio");
  if (nonfinite ? !ratio.is_null()
                : (!ratio.is_number() || !std::isfinite(ratio.get<double>()) || ratio <= 1)) {
    throw std::runtime_error("inconsistent numeric fail ratio");
  }

  const auto& first = check.at("first_failure");
  auto value = [&](const char* key) -> double {
    const auto& bits = first.at(key);
    if (!bits.is_number_unsigned() || bits > UINT32_MAX) {
      throw std::runtime_error("invalid FP32 failure bits");
    }
    return std::bit_cast<float>(bits.get<uint32_t>());
  };
  const auto actual = value("actual_bits"), reference = value("reference_bits");
  if (!std::isfinite(actual) || !std::isfinite(reference)) {
    if (!nonfinite) {
      throw std::runtime_error("nonfinite first failure missing from count");
    }
    return;
  }

  const auto delta = std::abs(actual - reference);
  const auto limit = numeric_limit(reference, tolerances.at(0), tolerances.at(1));
  if (failures <= nonfinite || delta <= limit) {
    throw std::runtime_error("first numeric failure is within tolerance");
  }
  const auto first_ratio = delta / limit;
  if (!nonfinite && (first_ratio > ratio.get<double>() ||
                     (failures == 1 && first_ratio != ratio.get<double>()))) {
    throw std::runtime_error("maximum ratio contradicts first failure");
  }
}

inline void check_boundary_receipts(const nlohmann::json& expected, const nlohmann::json& actual) {
  using Json = nlohmann::json;
  const auto& regions = expected.at("boundaries");
  if (regions.empty()) {
    return;
  }
  const auto repeats = expected.at("repeats").get<size_t>();
  std::set<std::pair<std::string, size_t>> seen;
  std::map<std::string, std::string> repeat_inputs;
  for (const auto& receipt : actual.at("boundaries")) {
    const auto id = receipt.at("region").get<std::string>();
    const auto& index = receipt.at("repeat_index");
    if (!index.is_number_unsigned() || index >= repeats ||
        !seen.emplace(id, index.get<size_t>()).second) {
      throw std::runtime_error("unexpected boundary repetition");
    }
    const auto& region = regions.at(id);
    const auto& inputs = receipt.at("captured_inputs");
    auto signature = inputs;
    for (auto& input : signature) {
      const auto hash = input.at("sha256").get<std::string>();
      if (hash.size() != 64 || hash.find_first_not_of("0123456789abcdef") != std::string::npos) {
        throw std::runtime_error("invalid captured input hash");
      }
      input.erase("sha256");
    }
    if (signature != region.at("inputs")) {
      throw std::runtime_error("boundary input signature mismatch");
    }

    const auto canonical = Json::array({region.at("model"), inputs}).dump(-1, ' ', true);
    const auto identity = coreai_ep::sha256({canonical.begin(), canonical.end()});
    if (identity != receipt.at("cpu_input_identity").get<std::string>() ||
        identity != receipt.at("direct_input_identity").get<std::string>()) {
      throw std::runtime_error("local CPU/direct boundary input hash mismatch");
    }
    if (repeat_inputs.emplace(id, identity).first->second != identity) {
      throw std::runtime_error("boundary inputs changed during same-input repetitions");
    }
  }
  if (seen.size() != repeats * regions.size()) {
    throw std::runtime_error("missing boundary capture");
  }
}

// The caller derives expected from the original request and ONNX, independently of the report.
inline int case_verdict(const nlohmann::json& expected, const nlohmann::json& actual) {
  using Json = nlohmann::json;
  if (expected.at("identity") != actual.at("identity")) {
    throw std::runtime_error("case identity mismatch");
  }
  auto key = [](const Json& c) {
    return Json::array(
               {c.at("region"), c.at("repeat_index"), c.at("output_name"), c.at("comparison_id")})
        .dump();
  };
  std::map<std::string, Json> remaining;
  for (const auto& c : expected.at("checks")) {
    if (!remaining.emplace(key(c), c).second) {
      throw std::runtime_error("duplicate expected check");
    }
  }

  int status = actual.at("errors").empty() ? 0 : 2;
  for (const auto& c : actual.at("checks")) {
    auto at = remaining.find(key(c));
    if (at == remaining.end()) {
      throw std::runtime_error("unexpected or duplicate check");
    }
    const auto& spec = at->second;
    if (c.contains("required") && c.at("required") != true) {
      throw std::runtime_error("required check marked optional");
    }
    for (auto field : {"mode", "actual_role", "reference_role", "profile_id"}) {
      if (c.at(field) != spec.at(field)) {
        throw std::runtime_error("comparison descriptor mismatch");
      }
    }
    if (c.at("status") == "error" || c.at("status") == "not_run") {
      status = 2;
    } else {
      auto failures = c.at("failed_elements");
      if (!failures.is_number_unsigned() || c.at("elements") != spec.at("elements") ||
          failures > spec.at("elements") || !c.at("nonfinite_elements").is_number_unsigned() ||
          c.at("nonfinite_elements") > failures ||
          c.at("status") != (failures == 0 ? "pass" : "fail")) {
        throw std::runtime_error("inconsistent comparison result");
      }
      if (failures == 0) {
        if (!c.at("first_failure").is_null()) {
          throw std::runtime_error("unexpected first failure");
        }
        if (c.at("mode") == "numeric") {
          const auto& ratio = c.at("max_tolerance_ratio");
          if (!ratio.is_number() || !(ratio >= 0 && ratio <= 1)) {
            throw std::runtime_error("inconsistent numeric pass ratio");
          }
        }
      } else {
        const auto& index = c.at("first_failure").at("index");
        if (!index.is_number_unsigned() ||
            index.get<size_t>() > spec.at("elements").get<size_t>() - failures.get<size_t>()) {
          throw std::runtime_error("invalid first failure");
        }
        if (c.at("mode") == "numeric") {
          check_numeric_failure(c, expected.at("tolerances"));
        }
        if (c.at("mode") == "bits") {
          const auto& first = c.at("first_failure");
          auto bits = [&](const char* key) {
            const auto& value = first.at(key);
            if (!value.is_number_unsigned() || value > UINT32_MAX) {
              throw std::runtime_error("invalid FP32 failure bits");
            }
            return value.get<uint32_t>();
          };
          auto a = bits("actual_bits"), b = bits("reference_bits");
          bool finite =
              std::isfinite(std::bit_cast<float>(a)) && std::isfinite(std::bit_cast<float>(b));
          if (finite ? (a == b || failures <= c.at("nonfinite_elements"))
                     : c.at("nonfinite_elements") == 0) {
            throw std::runtime_error("inconsistent first bit failure");
          }
        }
        status = std::max(status, 1);
      }
    }
    remaining.erase(at);
  }
  if (!remaining.empty()) {
    throw std::runtime_error("missing required check");
  }
  if (status == 2) {
    return status;
  }

  check_boundary_receipts(expected, actual);
  const auto& m = actual.at("execution");
  if (m.at("assets") != expected.at("assets")) {
    throw std::runtime_error("asset identity mismatch");
  }
  if (m.at("input_sha256") != expected.at("input_sha256")) {
    throw std::runtime_error("executed input hash mismatch");
  }
  if (expected.contains("direct_stage_runs")) {
    const auto& runs = m.at("direct_stage_runs");
    const auto& planned = expected.at("direct_stage_runs");
    if (!runs.is_object() || runs.size() != planned.size()) {
      throw std::runtime_error("missing direct stage counts");
    }
    for (const auto& [name, count] : planned.items()) {
      if (!runs.at(name).is_number_unsigned()) {
        throw std::runtime_error("invalid direct stage count");
      }
      if (runs.at(name) != count) {
        status = 1;
      }
    }
  }

  for (auto field : {"partitions", "coreai_runs"}) {
    if (!m.at(field).is_number_unsigned()) {
      throw std::runtime_error("invalid execution counters");
    }
    if (m.at(field) != expected.at(field)) {
      status = 1;
    }
  }

  auto partitions = [](const Json& groups) {
    std::multiset<Json> result;
    if (!groups.is_array()) {
      throw std::runtime_error("invalid compiled partitions");
    }
    for (const auto& group : groups) {
      const auto& outputs = group.at("outputs").get<std::vector<std::string>>();
      std::set<std::string> boundary(outputs.begin(), outputs.end());
      if (boundary.empty() || boundary.count("") || boundary.size() != outputs.size()) {
        throw std::runtime_error("invalid partition boundary outputs");
      }
      const auto asset = group.at("asset").get<std::vector<std::string>>();
      if (asset.size() != 2 || asset[0].empty() || asset[1].empty()) {
        throw std::runtime_error("invalid compiled asset");
      }
      const auto& nodes = group.at("nodes");
      if (!nodes.is_array() || nodes.empty()) {
        throw std::runtime_error("invalid partition");
      }
      for (const auto& n : nodes) {
        if (!n.is_array() || n.size() != 3 || !n[0].is_string() || !n[1].is_string() ||
            !n[2].is_array()) {
          throw std::runtime_error("invalid partition node");
        }
        const auto outputs = n[2].get<std::vector<std::string>>();
        if (std::none_of(outputs.begin(), outputs.end(),
                         [](const auto& name) { return !name.empty(); })) {
          throw std::runtime_error("missing node output identity");
        }
      }
      result.insert(
          Json::array({boundary, asset, std::multiset<Json>(nodes.begin(), nodes.end())}));
    }
    return result;
  };
  return partitions(m.at("assigned")) == partitions(expected.at("assigned")) ? status : 1;
}
} // namespace coreai_validation
