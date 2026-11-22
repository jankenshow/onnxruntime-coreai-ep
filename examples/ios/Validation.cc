#include "include/Validation.h"
#include "ValidationSupport.h"
#include "coreai_ep/runtime.h"
#include <cstdlib>
#include <cstdio>
#include <cstring>

namespace coreai_ios {
namespace {
std::vector<CoreAITensor> descriptors(std::vector<Tensor>& tensors) {
  std::vector<CoreAITensor> result;
  for (auto& t : tensors)
    result.push_back({t.name.c_str(), t.shape.data(), t.shape.size(), t.data.data(), t.data.size() * sizeof(float)});
  return result;
}
void validate_bridge(const std::filesystem::path& root, const Json& model, bool cpu_only) {
  coreai_ep::RuntimeModel runtime(resource(root, model.at("asset")), "main", cpu_only);
  for (const auto& run : model.at("runs")) {
    std::vector<Tensor> inputs, outputs;
    for (const auto& t : run.at("inputs")) inputs.emplace_back(t);
    for (const auto& t : run.at("outputs")) outputs.emplace_back(t, true);
    runtime.run(descriptors(inputs), descriptors(outputs));
    for (size_t i = 0; i < outputs.size(); ++i)
      compare(outputs[i].data.data(), run.at("outputs").at(i).at("data").get<std::vector<float>>());
  }
}
}  // namespace
}  // namespace coreai_ios

extern "C" char* coreai_ios_validate(const char* fixtures, const char* plugin, int32_t cpu_only) {
  using namespace coreai_ios;
  Json report{{"completed", false}, {"coreai_direct", "not_run"}, {"ort_ep", "not_included"},
              {"policy", cpu_only ? "cpu_only" : "default"}, {"cases", Json::array()}};
  try {
    if (!fixtures) throw std::runtime_error("missing fixture directory");
    const auto root = std::filesystem::path(fixtures);
    const auto suite = Json::parse(coreai_ep::read_text(resource(root, "suite.json")));
    if (suite.at("schema_version") != 1 || suite.at("models").empty()) throw std::runtime_error("invalid fixture suite");
    report["profile"] = suite.at("profile");
    bool direct_passed = true, ort_passed = true;
    size_t direct_count = 0;
    for (const auto& model : suite.at("models")) {
      if (!model.at("direct").get<bool>()) continue;
      ++direct_count;
      std::fprintf(stderr, "CoreAI validation: direct %s\n", model.at("name").get<std::string>().c_str());
      Json result{{"stage", "coreai_direct"}, {"model", model.at("name")}, {"passed", false}};
      try {
        validate_bridge(root, model, cpu_only != 0);
        result["passed"] = true;
        result["runs"] = model.at("runs").size();
      } catch (const std::exception& e) { result["error"] = e.what(); direct_passed = false; }
      report["cases"].push_back(result);
    }
    if (direct_count != 3) throw std::runtime_error("expected Add, MatMul and Relu direct cases");
    report["coreai_direct"] = direct_passed ? "passed" : "failed";
#ifdef COREAI_IOS_HAS_ORT
    if (!plugin) throw std::runtime_error("missing plugin path");
    for (const auto& model : suite.at("models")) {
      std::fprintf(stderr, "CoreAI validation: ORT %s\n", model.at("name").get<std::string>().c_str());
      Json result{{"stage", "ort_ep"}, {"model", model.at("name")}, {"passed", false}};
      try {
        result.update(validate_ort(root, plugin, model, cpu_only != 0));
        result["passed"] = true;
      } catch (const std::exception& e) { result["error"] = e.what(); ort_passed = false; }
      report["cases"].push_back(result);
    }
    report["ort_ep"] = ort_passed ? "passed" : "failed";
    report["completed"] = direct_passed && ort_passed;
#else
    (void)plugin;
    (void)ort_passed;
    report["completed"] = direct_passed;
#endif
  } catch (const std::exception& e) { report["error"] = e.what(); }
  try { return strdup(report.dump(2).c_str()); }
  catch (...) { return nullptr; }
}
extern "C" void coreai_ios_free_report(char* report) { std::free(report); }
