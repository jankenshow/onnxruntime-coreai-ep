#include "include/Validation.h"
#include "ValidationProgress.h"
#include "ValidationSupport.h"
#include "coreai_ep/runtime.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <set>

namespace coreai_ios {
namespace {
std::vector<CoreAITensor> descriptors(std::vector<Tensor>& tensors) {
  std::vector<CoreAITensor> result;
  for (auto& t : tensors) {
    result.push_back({t.name.c_str(), t.shape.data(), t.shape.size(), t.data.data(),
                      t.data.size() * sizeof(float)});
  }
  return result;
}

Json validate_bridge(const std::filesystem::path& root, const Json& model, bool cpu_only) {
  const bool pipeline = model.contains("pipeline");
  std::unique_ptr<coreai_ep::RuntimeModel> single;
  if (!pipeline) {
    single = std::make_unique<coreai_ep::RuntimeModel>(resource(root, model.at("asset")), "main",
                                                       cpu_only);
  } else if (model.at("pipeline").empty()) {
    throw std::runtime_error("empty Core AI pipeline");
  }

  Json times = Json::array();
  double max_error = 0;
  size_t stage_runs = 0, repeat = 0;
  NumericalChecks checks;
  for (const auto& run : model.at("runs")) {
    std::vector<Tensor> inputs, outputs;
    for (const auto& t : run.at("inputs")) {
      inputs.emplace_back(t, false, root);
    }
    if (!pipeline) {
      for (const auto& t : run.at("outputs")) {
        outputs.emplace_back(t, true, root);
      }
    }

    const auto start = std::chrono::steady_clock::now();
    if (!pipeline) {
      single->run(descriptors(inputs), descriptors(outputs));
    } else {
      std::map<std::string, Tensor> storage;
      for (auto& tensor : inputs) {
        auto name = tensor.name;
        storage.emplace(name, std::move(tensor));
      }
      std::set<std::string> final_names;
      for (const auto& tensor : run.at("outputs")) {
        final_names.insert(tensor.at("name").get<std::string>());
      }

      for (const auto& stage : model.at("pipeline")) {
        validation_progress(
            "direct_stage",
            {{"model", model.at("name")}, {"run", repeat}, {"stage", stage.at("asset")}});
        coreai_ep::RuntimeModel runtime(resource(root, stage.at("asset")), "main", cpu_only);
        std::vector<CoreAITensor> arguments;
        std::vector<Tensor> results;
        for (const auto& name : stage.at("inputs")) {
          auto& t = storage.at(name.get<std::string>());
          arguments.push_back({t.name.c_str(), t.shape.data(), t.shape.size(), t.data.data(),
                               t.data.size() * sizeof(float)});
        }
        for (const auto& tensor : stage.at("outputs")) {
          results.emplace_back(tensor, true, root);
        }
        runtime.run(arguments, descriptors(results));
        ++stage_runs;
        for (auto& tensor : results) {
          auto name = tensor.name;
          storage.insert_or_assign(name, std::move(tensor));
        }
        // Sequential SAM3 boundaries have one consumer. Drop inputs after use
        // unless also returned; this keeps one activation boundary resident.
        for (const auto& name : stage.at("inputs")) {
          if (!final_names.contains(name.get<std::string>())) {
            storage.erase(name.get<std::string>());
          }
        }
      }

      for (const auto& t : run.at("outputs")) {
        auto found = storage.find(t.at("name").get<std::string>());
        if (found == storage.end() ||
            found->second.shape != t.at("shape").get<coreai_ep::Shape>()) {
          throw std::runtime_error("pipeline output missing or wrong shape");
        }
        outputs.push_back(std::move(found->second));
      }
    }
    times.push_back(
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
            .count());

    for (size_t i = 0; i < outputs.size(); ++i) {
      save_diagnostic_tensor("coreai_direct", model.at("name"), repeat, i, outputs[i].data.data(),
                             outputs[i].data.size());
      checks.check_tensor(outputs[i].data.data(), root, run.at("outputs").at(i), repeat,
                          outputs[i].name, "fixture", model.value("atol", 1e-5f),
                          model.value("rtol", 1e-4f));
      max_error = std::max(max_error, checks.values.back().at("max_abs_error").get<double>());
    }
    ++repeat;
    validation_progress(
        "direct_run_complete",
        {{"model", model.at("name")}, {"runs", repeat}, {"stage_runs", stage_runs}});
  }

  Json result{{"run_ms", times},
              {"max_abs_error", max_error},
              {"atol", model.value("atol", 1e-5f)},
              {"rtol", model.value("rtol", 1e-4f)}};
  if (pipeline) {
    result["stage_runs"] = stage_runs;
    result["stage_count"] = model.at("pipeline").size();
  }
  result["runs"] = repeat;
  result["numerical_checks"] = checks.values;
  checks.finish(result);
  return result;
}

} // namespace
} // namespace coreai_ios

extern "C" char* coreai_ios_validate(const char* fixtures, const char* plugin, int32_t cpu_only) {
  using namespace coreai_ios;
  Json report{{"completed", false},
              {"coreai_direct", "not_run"},
              {"ort_ep", "not_included"},
              {"policy", cpu_only ? "cpu_only" : "default"},
              {"cases", Json::array()}};
  ProgressSession progress(report);
  try {
    if (!fixtures) {
      throw std::runtime_error("missing fixture directory");
    }
    const auto root = std::filesystem::path(fixtures);
    const auto suite = Json::parse(coreai_ep::read_text(resource(root, "suite.json")));
    if (suite.at("schema_version") != 1 || suite.at("models").empty()) {
      throw std::runtime_error("invalid fixture suite");
    }
    report["profile"] = suite.at("profile");
    for (const auto& field : {"validation_id", "model_sha256", "reference_precision",
                              "reference_storage", "reference_crosscheck", "softmax_lowering"}) {
      if (suite.contains(field)) {
        report[field] = suite.at(field);
      }
    }
    validation_progress("suite_start");

    bool direct_passed = true, ort_passed = true, references_passed = true;
    size_t references_checked = 0;
    size_t direct_count = 0;
    for (const auto& model : suite.at("models")) {
      if (!model.at("direct").get<bool>()) {
        continue;
      }
      ++direct_count;
      std::fprintf(stderr, "CoreAI validation: direct %s\n",
                   model.at("name").get<std::string>().c_str());
      Json result{{"stage", "coreai_direct"}, {"model", model.at("name")}, {"passed", false}};
      report["coreai_direct"] = "running";
      validation_progress("direct_start", {{"model", model.at("name")}});
      try {
        result.update(validate_bridge(root, model, cpu_only != 0));
        result["passed"] = true;
        result["runs"] = model.at("runs").size();
      } catch (const NumericalValidationError& e) {
        result.update(e.evidence);
        result["error"] = e.what();
        direct_passed = false;
      } catch (const std::exception& e) {
        result["error"] = e.what();
        direct_passed = false;
      }
      report["cases"].push_back(result);
      report["coreai_direct"] = direct_passed ? "passed" : "failed";
      validation_progress("direct_case_complete", {{"model", model.at("name")}});
    }

    const auto required = suite.value("direct_model_count", size_t(3));
    if (direct_count != required || !direct_count) {
      throw std::runtime_error("direct fixture count mismatch");
    }
    if (suite.contains("validation_id")) {
      report["validation_id"] = suite.at("validation_id");
    }
    if (suite.contains("model_sha256")) {
      report["model_sha256"] = suite.at("model_sha256");
    }
    for (const auto& field :
         {"reference_precision", "reference_storage", "reference_crosscheck", "softmax_lowering"}) {
      if (suite.contains(field)) {
        report[field] = suite.at(field);
      }
    }
    report["coreai_direct"] = direct_passed ? "passed" : "failed";
#ifdef COREAI_IOS_HAS_ORT
    if (!plugin) {
      throw std::runtime_error("missing plugin path");
    }
    for (const auto& model : suite.at("models")) {
      std::fprintf(stderr, "CoreAI validation: ORT %s\n",
                   model.at("name").get<std::string>().c_str());
      Json result{{"stage", "ort_ep"}, {"model", model.at("name")}, {"passed", false}};
      report["ort_ep"] = "running";
      validation_progress("ort_start", {{"model", model.at("name")}});
      try {
        result.update(validate_ort(root, plugin, model, cpu_only != 0));
        result["passed"] = true;
      } catch (const NumericalValidationError& e) {
        result.update(e.evidence);
        result["error"] = e.what();
        ort_passed = false;
      } catch (const std::exception& e) {
        result["error"] = e.what();
        ort_passed = false;
      }
      if (result.contains("cpu_reference_passed") && result.contains("cpu_agreement_passed")) {
        ++references_checked;
        references_passed = references_passed && result.at("cpu_reference_passed").get<bool>() &&
                            result.at("cpu_agreement_passed").get<bool>();
      }
      report["cases"].push_back(result);
      validation_progress("ort_case_complete", {{"model", model.at("name")}});
    }

    report["ort_ep"] = ort_passed ? "passed" : "failed";
    report["ort_cpu_reference"] = references_checked == suite.at("models").size()
                                      ? (references_passed ? "passed" : "failed")
                                      : "not_completed";
    report["completed"] = direct_passed && ort_passed && references_passed &&
                          references_checked == suite.at("models").size();
    if (!references_passed) {
      report["error"] =
          "ONNX CPU reference checks failed; EP-versus-fixture results are reported separately";
    }
#else
    (void)plugin;
    (void)ort_passed;
    (void)references_passed;
    (void)references_checked;
    report["completed"] = direct_passed;
#endif
  } catch (const std::exception& e) {
    report["error"] = e.what();
  }
  try {
    validation_progress(report.value("completed", false) ? "complete" : "failed");
  } catch (const std::exception& e) {
    report["completed"] = false;
    report["progress_error"] = e.what();
  }
  try {
    return strdup(report.dump(2).c_str());
  } catch (...) {
    return nullptr;
  }
}

extern "C" void coreai_ios_free_report(char* report) { std::free(report); }
