#include "ValidationIo.h"
#include "ValidationProgress.h"
#include "coreai_ep/stats.h"
#include <chrono>
#include <dlfcn.h>
#include <malloc/malloc.h>
#include <memory>
#include <onnxruntime_cxx_api.h>
#include <unistd.h>

namespace coreai_ios {
Json validate_cpu_reference(const std::filesystem::path& root, const Json& model,
                            const std::filesystem::path& evidence_directory) {
  const auto* base = OrtGetApiBase();
  const auto* api = base->GetApi(ORT_API_VERSION);
  if (!api) {
    throw std::runtime_error("CPU reference ORT API version mismatch");
  }
  Ort::InitApi(api);
  Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "coreai-cpu-reference");
  Ort::SessionOptions options;
  options.SetGraphOptimizationLevel(ORT_DISABLE_ALL)
      .SetIntraOpNumThreads(1)
      .SetInterOpNumThreads(1);
  if (low_memory_validation(model)) {
    options.DisableCpuMemArena().DisableMemPattern();
    malloc_zone_pressure_relief(nullptr, 0);
  }

  validation_progress("cpu_reference_session_create",
                      {{"model", model.at("name")}, {"low_memory", low_memory_validation(model)}});
  auto path = resource(root, model.at("model")).string();
  Ort::Session cpu(env, path.c_str(), options);
  for (const auto& run : model.at("runs")) {
    check_signature(cpu, run);
  }
  validation_progress("cpu_reference_session_ready", {{"model", model.at("name")}});

  auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  size_t repeat = 0;
  double max_error = 0;
  Json times = Json::array();
  NumericalChecks checks;
  for (const auto& run : model.at("runs")) {
    std::vector<Tensor> storage;
    for (const auto& t : run.at("inputs")) {
      storage.emplace_back(t, false, root);
    }
    std::vector<Ort::Value> inputs;
    std::vector<const char*> names, outputs;
    std::vector<std::string> output_names;
    for (auto& t : storage) {
      names.push_back(t.name.c_str());
      inputs.push_back(Ort::Value::CreateTensor<float>(memory, t.data.data(), t.data.size(),
                                                       t.shape.data(), t.shape.size()));
    }
    for (const auto& t : run.at("outputs")) {
      output_names.push_back(t.at("name"));
    }
    for (const auto& name : output_names) {
      outputs.push_back(name.c_str());
    }

    validation_progress("cpu_reference_run", {{"model", model.at("name")}, {"run", repeat}});
    auto start = std::chrono::steady_clock::now();
    auto values = cpu.Run(Ort::RunOptions{}, names.data(), inputs.data(), inputs.size(),
                          outputs.data(), outputs.size());
    times.push_back(
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
            .count());

    for (size_t i = 0; i < values.size(); ++i) {
      auto info = values[i].GetTensorTypeAndShapeInfo();
      validation_progress(
          "cpu_reference_compare",
          {{"model", model.at("name")}, {"run", repeat}, {"output", output_names[i]}});
      if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
          info.GetShape() != run.at("outputs").at(i).at("shape").get<coreai_ep::Shape>()) {
        throw std::runtime_error("CPU reference shape/type mismatch");
      }
      auto* data = values[i].GetTensorData<float>();
      if (!evidence_directory.empty()) {
        std::ofstream file(evidence_directory /
                               (std::to_string(repeat) + "-" + std::to_string(i) + ".bin"),
                           std::ios::binary);
        if (!file.write(reinterpret_cast<const char*>(data),
                        info.GetElementCount() * sizeof(float))) {
          throw std::runtime_error("cannot save CPU evidence");
        }
      }
      checks.check_tensor(data, root, run.at("outputs").at(i), repeat, output_names[i], "fixture",
                          model.value("atol", 1e-5f), model.value("rtol", 1e-4f));
      max_error = std::max(max_error, checks.values.back().at("max_abs_error").get<double>());
      if (active_validation_report) {
        (*active_validation_report)["cpu_reference_checks"] = {{"model", model.at("name")},
                                                               {"numerical_checks", checks.values}};
        validation_progress("cpu_reference_output_checked",
                            {{"run", repeat},
                             {"output", output_names[i]},
                             {"failed_elements", checks.values.back().at("failed_elements")}});
      }
    }
    ++repeat;
  }

  Json result = {{"model", model.at("name")},
                 {"ort_version", base->GetVersionString()},
                 {"ort_api_version", ORT_API_VERSION},
                 {"runs", repeat},
                 {"run_ms", times},
                 {"max_abs_error_vs_fixture", max_error},
                 {"low_memory", low_memory_validation(model)},
                 {"numerical_checks", checks.values},
                 {"passed", checks.passed},
                 {"execution_completed", true}};
  checks.finish(result);
  return result;
}

Json validate_ort(const std::filesystem::path& root, const std::string& plugin, const Json& model,
                  bool cpu_only) {
  const auto* base = OrtGetApiBase();
  const auto* api = base->GetApi(ORT_API_VERSION);
  if (!api) {
    throw std::runtime_error("ORT iOS runtime must support C API " +
                             std::to_string(ORT_API_VERSION) + "; found " +
                             std::string(base->GetVersionString()));
  }
  Ort::InitApi(api);
  Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "coreai-ios-validation");
  void* library = dlopen(plugin.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!library) {
    throw std::runtime_error(dlerror());
  }

  struct Library {
    void* value;

    ~Library() { dlclose(value); }
  } loaded{library};

  auto stats = reinterpret_cast<void (*)(CoreAIEpStats*)>(dlsym(library, "coreai_ep_get_stats"));
  auto compile_stats = reinterpret_cast<void (*)(CoreAICompileStatsV1*)>(
      dlsym(library, "coreai_ep_get_compile_stats_v1"));
  if (!stats || !compile_stats) {
    throw std::runtime_error("plugin statistics exports are missing");
  }
  CoreAIEpStats before{};
  stats(&before);
  CoreAICompileStatsV1 compile_before{};
  compile_stats(&compile_before);
  Ort::ThrowOnError(api->RegisterExecutionProviderLibrary(env, "coreai-ios", plugin.c_str()));

  struct Registration {
    const OrtApi* api;
    OrtEnv* env;

    ~Registration() {
      if (auto* status = api->UnregisterExecutionProviderLibrary(env, "coreai-ios")) {
        api->ReleaseStatus(status);
      }
    }
  } registered{api, env};

  const OrtEpDevice* const* devices = nullptr;

  size_t count = 0;
  Ort::ThrowOnError(api->GetEpDevices(env, &devices, &count));
  std::vector<const OrtEpDevice*> selected;
  for (size_t i = 0; i < count; ++i) {
    if (std::string(api->EpDevice_EpName(devices[i])) == "CoreAIExecutionProvider") {
      selected.push_back(devices[i]);
    }
  }
  if (selected.size() != 1) {
    throw std::runtime_error("expected exactly one Core AI EP device");
  }

  Ort::SessionOptions options;
  options.SetGraphOptimizationLevel(ORT_DISABLE_ALL)
      .SetIntraOpNumThreads(1)
      .SetInterOpNumThreads(1);
  const bool low_memory = low_memory_validation(model);
  if (low_memory) {
    options.DisableCpuMemArena().DisableMemPattern();
    options.AddConfigEntry("ep.CoreAIExecutionProvider.model_cache", "per_run");
  }
  const auto catalog = resource(root, model.at("catalog")).string();
  options.AddConfigEntry("ep.CoreAIExecutionProvider.artifact_manifest", catalog.c_str());
  options.AddConfigEntry("ep.CoreAIExecutionProvider.compute_policy",
                         cpu_only ? "cpu_only" : "default");
  Ort::ThrowOnError(api->SessionOptionsAppendExecutionProvider_V2(
      options, env, selected.data(), selected.size(), nullptr, nullptr, 0));

  const auto path = resource(root, model.at("model")).string();
  Ort::SessionOptions reference_options;
  reference_options.SetGraphOptimizationLevel(ORT_DISABLE_ALL)
      .SetIntraOpNumThreads(1)
      .SetInterOpNumThreads(1);
  if (low_memory) {
    reference_options.DisableCpuMemArena().DisableMemPattern();
  }
  const bool sequential = model.value("sequential_cpu_reference", false);

  struct CpuEvidence {
    std::filesystem::path directory;

    ~CpuEvidence() {
      if (!directory.empty()) {
        std::error_code ignored;
        std::filesystem::remove_all(directory, ignored);
      }
    }
  } evidence;

  if (sequential) {
    auto directory =
        (std::filesystem::temp_directory_path() / "coreai-cpu-evidence-XXXXXX").string();
    if (!mkdtemp(directory.data())) {
      throw std::runtime_error("cannot stage CPU reference evidence");
    }
    evidence.directory = directory;
  }

  std::unique_ptr<Ort::Session> reference;
  if (!sequential) {
    reference = std::make_unique<Ort::Session>(env, path.c_str(), reference_options);
  }
  auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  Json cpu_reference;
  bool cpu_available = true;
  if (sequential) {
    try {
      cpu_reference = validate_cpu_reference(root, model, evidence.directory);
    } catch (const NumericalValidationError& e) {
      cpu_reference = e.evidence;
      cpu_reference["error"] = e.what();
    } catch (const std::exception& e) {
      cpu_reference = {{"passed", false}, {"execution_completed", false}, {"error", e.what()}};
      cpu_available = false;
    }
    if (active_validation_report) {
      (*active_validation_report)["cpu_reference_checks"] = cpu_reference;
    }
    if (low_memory) {
      malloc_zone_pressure_relief(nullptr, 0);
    }
    validation_progress("cpu_reference_complete", {{"passed", cpu_reference.at("passed")},
                                                   {"execution_completed", cpu_available}});
  }

  validation_progress("ep_session_create", {{"model", model.at("name")},
                                            {"model_cache", low_memory ? "per_run" : "retain"}});
  Ort::Session actual(env, path.c_str(), options);
  size_t repeat = 0;
  for (const auto& run : model.at("runs")) {
    check_signature(actual, run);
  }
  validation_progress("ep_session_ready", {{"model", model.at("name")}});
  Json times = Json::array();
  double max_error = 0;
  NumericalChecks checks, cpu_agreement, cpu_fixture;
  for (const auto& run : model.at("runs")) {
    std::vector<Tensor> storage;
    for (const auto& t : run.at("inputs")) {
      storage.emplace_back(t, false, root);
    }
    std::vector<const char*> names, outputs;
    std::vector<std::string> output_names;
    std::vector<Ort::Value> inputs;
    for (auto& t : storage) {
      names.push_back(t.name.c_str());
      inputs.push_back(Ort::Value::CreateTensor<float>(memory, t.data.data(), t.data.size(),
                                                       t.shape.data(), t.shape.size()));
    }
    for (const auto& t : run.at("outputs")) {
      output_names.push_back(t.at("name"));
    }
    for (const auto& name : output_names) {
      outputs.push_back(name.c_str());
    }

    std::vector<Ort::Value> expected;
    if (reference) {
      expected = reference->Run(Ort::RunOptions{}, names.data(), inputs.data(), inputs.size(),
                                outputs.data(), outputs.size());
    }
    const auto start = std::chrono::steady_clock::now();
    validation_progress("ep_run", {{"model", model.at("name")}, {"run", repeat}});
    auto values = actual.Run(Ort::RunOptions{}, names.data(), inputs.data(), inputs.size(),
                             outputs.data(), outputs.size());
    times.push_back(
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
            .count());
    if (values.size() != outputs.size()) {
      throw std::runtime_error("ORT output count mismatch");
    }

    for (size_t i = 0; i < values.size(); ++i) {
      const auto shape = run.at("outputs").at(i).at("shape").get<coreai_ep::Shape>();
      const auto info = values[i].GetTensorTypeAndShapeInfo();
      if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
          info.GetShape() != shape ||
          (!sequential && expected[i].GetTensorTypeAndShapeInfo().GetShape() != shape)) {
        throw std::runtime_error("ORT output type/shape mismatch");
      }
      save_diagnostic_tensor("ort_ep", model.at("name"), repeat, i,
                             values[i].GetTensorData<float>(), info.GetElementCount());
      if (sequential && cpu_available) {
        Json saved{{"shape", shape},
                   {"dtype", "float32"},
                   {"data_file", std::to_string(repeat) + "-" + std::to_string(i) + ".bin"}};
        cpu_agreement.check_tensor(values[i].GetTensorData<float>(), evidence.directory, saved,
                                   repeat, output_names[i], "onnx_cpu", model.value("atol", 1e-5f),
                                   model.value("rtol", 1e-4f));
      } else if (!sequential) {
        cpu_agreement.check(
            values[i].GetTensorData<float>(),
            std::span<const float>(expected[i].GetTensorData<float>(), info.GetElementCount()),
            repeat, output_names[i], "onnx_cpu", model.value("atol", 1e-5f),
            model.value("rtol", 1e-4f));
        cpu_fixture.check_tensor(expected[i].GetTensorData<float>(), root, run.at("outputs").at(i),
                                 repeat, output_names[i], "fixture", model.value("atol", 1e-5f),
                                 model.value("rtol", 1e-4f));
      }
      checks.check_tensor(values[i].GetTensorData<float>(), root, run.at("outputs").at(i), repeat,
                          output_names[i], "fixture", model.value("atol", 1e-5f),
                          model.value("rtol", 1e-4f));
      if (!cpu_agreement.values.empty()) {
        max_error =
            std::max(max_error, cpu_agreement.values.back().at("max_abs_error").get<double>());
      }
    }
    ++repeat;
  }

  CoreAIEpStats after{};
  stats(&after);
  CoreAICompileStatsV1 compile_after{};
  compile_stats(&compile_after);
  const auto partitions = model.at("expected_partitions").get<uint64_t>();
  const auto runs = partitions * model.at("runs").size();
  if (after.compiled_partitions - before.compiled_partitions != partitions ||
      after.successful_runs - before.successful_runs != runs) {
    throw std::runtime_error(
        "Core AI partition/Run counters mismatch; CPU-only fallback is not a pass");
  }
  if (compile_after.generated_assets != compile_before.generated_assets ||
      compile_after.cache_hits != compile_before.cache_hits) {
    throw std::runtime_error("runtime-only iOS unexpectedly used the native compiler");
  }

  Json result = {{"run_ms", times},
                 {"max_abs_error_vs_cpu", cpu_available ? Json(max_error) : Json(nullptr)},
                 {"atol", model.value("atol", 1e-5f)},
                 {"rtol", model.value("rtol", 1e-4f)},
                 {"ort_version", base->GetVersionString()},
                 {"ort_api_version", ORT_API_VERSION},
                 {"partitions", partitions},
                 {"coreai_runs", runs},
                 {"input_bytes", after.input_bytes - before.input_bytes},
                 {"output_bytes", after.output_bytes - before.output_bytes},
                 {"generated_assets", 0},
                 {"cache_hits", 0},
                 {"low_memory", low_memory},
                 {"model_cache", low_memory ? "per_run" : "retain"}};
  if (!sequential) {
    cpu_reference = {{"passed", cpu_fixture.passed},
                     {"execution_completed", true},
                     {"numerical_checks", cpu_fixture.values}};
  }
  result["numerical_checks"] = checks.values;
  result["cpu_reference"] = cpu_reference;
  result["cpu_reference_passed"] = cpu_reference.at("passed");
  result["cpu_agreement_passed"] = cpu_available && cpu_agreement.passed;
  result["cpu_comparison_available"] = cpu_available;
  result["cpu_comparison_checks"] = cpu_agreement.values;
  result["ep_vs_fixture_passed"] = checks.passed;
  checks.finish(result);
  return result;
}
} // namespace coreai_ios
