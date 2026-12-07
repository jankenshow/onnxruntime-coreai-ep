#include "ValidationProgress.h"
#include "ValidationSupport.h"
#include <cstring>
#include <iostream>
#include <unistd.h>
using namespace coreai_ios;

template <class F> void rejects(F f) {
  try {
    f();
  } catch (const std::exception&) {
    return;
  }
  throw std::runtime_error("invalid fixture accepted");
}

int main() {
  try {
    auto root = std::filesystem::temp_directory_path() /
                ("coreai-fixture-test-" + std::to_string(getpid()));
    std::filesystem::create_directories(root);

    struct Cleanup {
      std::filesystem::path p;

      ~Cleanup() { std::filesystem::remove_all(p); }
    } cleanup{root};

    std::vector<float> values{1, -2, 3, 4};
    std::string raw(values.size() * sizeof(float), '\0');
    std::memcpy(raw.data(), values.data(), raw.size());
    coreai_ep::write_text(root / "tensor.bin", raw);
    Json value{{"name", "x"}, {"shape", {2, 2}}, {"dtype", "float32"}, {"data_file", "tensor.bin"}};
    if (tensor_data(root, value) != values) {
      throw std::runtime_error("binary tensor changed");
    }
    Tensor input(value, false, root);
    if (input.data != values) {
      throw std::runtime_error("binary Tensor mismatch");
    }

    auto missing = value;
    missing["data_file"] = "missing.bin";
    Tensor output(missing, true, root);
    for (float x : output.data) {
      if (!std::isnan(x)) {
        throw std::runtime_error("output not poisoned");
      }
    }
    rejects([&] { tensor_data(root, missing); });
    auto ambiguous = value;
    ambiguous["data"] = values;
    rejects([&] { tensor_data(root, ambiguous); });
    auto short_file = value;
    short_file["shape"] = {3, 2};
    rejects([&] { tensor_data(root, short_file); });
    auto escape = value;
    escape["data_file"] = "../outside.bin";
    rejects([&] { tensor_data(root, escape); });

    Json inline_value{{"name", "x"}, {"shape", {2, 2}}, {"data", values}};
    if (tensor_data({}, inline_value) != values) {
      throw std::runtime_error("legacy inline fixture changed");
    }

    NumericalChecks checks;
    std::vector<float> expected{0, 2, 4}, actual{0, 2.1f, 4};
    checks.check(actual.data(), expected, 2, "hidden", "fixture", 0.001f, 0.001f);
    checks.check(expected.data(), expected, 2, "fpn", "fixture", 0.001f, 0.001f);
    if (checks.passed || checks.values.size() != 2 || checks.values[0]["failed_elements"] != 1 ||
        checks.values[0]["first_failure"]["index"] != 1 ||
        !checks.values[1]["passed"].get<bool>()) {
      throw std::runtime_error("numerical diagnostics lost failures or later outputs");
    }
    try {
      checks.finish(Json{{"stage_runs", 102}});
      throw std::runtime_error("numerical failure accepted");
    } catch (const NumericalValidationError& e) {
      if (e.evidence["stage_runs"] != 102 || e.evidence["numerical_checks"].size() != 2) {
        throw std::runtime_error("numerical failure lost execution evidence");
      }
    }

    NumericalChecks finite;
    std::vector<float> poisoned{0, std::numeric_limits<float>::quiet_NaN(), 4};
    finite.check(poisoned.data(), expected, 0, "hidden", "onnx_cpu", 0.001f, 0.001f);
    if (finite.passed || finite.values[0]["nonfinite_elements"] != 1) {
      throw std::runtime_error("nonfinite numerical output accepted");
    }
    NumericalChecks exact;
    exact.check(expected.data(), expected, 0, "hidden", "fixture", 0, 0);
    exact.finish(Json::object());
    NumericalChecks zero;
    zero.check(actual.data(), expected, 0, "hidden", "fixture", 0, 0);
    if (zero.passed || !zero.values[0]["max_tolerance_ratio"].is_null()) {
      throw std::runtime_error("zero tolerance mismatch accepted or unbounded ratio hidden");
    }
    rejects([&] { checks.check(expected.data(), expected, 0, "hidden", "fixture", -1, 0); });
    Json report{{"completed", false}, {"cases", {{{"stage", "coreai_direct"}, {"passed", true}}}}};
    const auto progress_path = (root / "progress.json").string();
    setenv("COREAI_VALIDATION_PROGRESS_PATH", progress_path.c_str(), 1);
    {
      ProgressSession session(report);
      validation_progress("ep_session_create", {{"model", "encoder"}});
      auto saved = Json::parse(coreai_ep::read_text(progress_path));
      if (saved["completed"] != false || saved["progress"]["phase"] != "ep_session_create" ||
          saved["cases"][0]["passed"] != true) {
        throw std::runtime_error("partial validation evidence lost");
      }
      validation_progress("ep_run", {{"run", 2}});
      if (Json::parse(coreai_ep::read_text(progress_path))["progress"]["run"] != 2) {
        throw std::runtime_error("progress checkpoint did not replace old evidence");
      }
    }
    unsetenv("COREAI_VALIDATION_PROGRESS_PATH");
    std::vector<float> large(20000, 0.25f);
    std::string large_bytes(large.size() * sizeof(float), '\0');
    std::memcpy(large_bytes.data(), large.data(), large_bytes.size());
    coreai_ep::write_text(root / "large.bin", large_bytes);
    large[17001] += 1;
    Json large_tensor{{"shape", {20000}}, {"dtype", "float32"}, {"data_file", "large.bin"}};
    NumericalChecks streamed;
    streamed.check_tensor(large.data(), root, large_tensor, 2, "hidden", "fixture", 0, 0);
    if (streamed.passed || streamed.values.size() != 1 ||
        streamed.values[0]["failed_elements"] != 1 ||
        streamed.values[0]["first_failure"]["index"] != 17001 ||
        streamed.values[0]["elements"] != 20000) {
      throw std::runtime_error("streamed comparison lost elements or global failure index");
    }
    if (std::abs(streamed.values[0]["rms_error"].get<double>() - std::sqrt(1.0 / 20000)) > 1e-12) {
      throw std::runtime_error("streamed RMS aggregation changed");
    }
    rejects([&] {
      streamed.check_tensor(large.data(), {}, large_tensor, 0, "hidden", "fixture", 0, 0);
    });
    std::cout << "PASS: binary/inline FP32 fixtures, output allocation and path/size rejection\n";
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
