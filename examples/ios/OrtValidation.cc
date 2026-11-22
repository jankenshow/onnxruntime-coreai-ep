#include "ValidationSupport.h"
#include "coreai_ep/stats.h"
#include <onnxruntime_cxx_api.h>
#include <dlfcn.h>

namespace coreai_ios {
Json validate_ort(const std::filesystem::path& root, const std::string& plugin, const Json& model, bool cpu_only) {
  const auto* base = OrtGetApiBase();
  const auto* api = base->GetApi(ORT_API_VERSION);
  if (!api) throw std::runtime_error("ORT iOS runtime must support C API " + std::to_string(ORT_API_VERSION) +
                                     "; found " + std::string(base->GetVersionString()));
  Ort::InitApi(api);
  Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "coreai-ios-validation");
  void* library = dlopen(plugin.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!library) throw std::runtime_error(dlerror());
  struct Library { void* value; ~Library() { dlclose(value); } } loaded{library};
  auto stats = reinterpret_cast<void (*)(CoreAIEpStats*)>(dlsym(library, "coreai_ep_get_stats"));
  auto compile_stats = reinterpret_cast<void (*)(CoreAICompileStatsV1*)>(dlsym(library, "coreai_ep_get_compile_stats_v1"));
  if (!stats || !compile_stats) throw std::runtime_error("plugin statistics exports are missing");
  CoreAIEpStats before{}; stats(&before);
  CoreAICompileStatsV1 compile_before{}; compile_stats(&compile_before);
  Ort::ThrowOnError(api->RegisterExecutionProviderLibrary(env, "coreai-ios", plugin.c_str()));
  struct Registration {
    const OrtApi* api; OrtEnv* env;
    ~Registration() { if (auto* status = api->UnregisterExecutionProviderLibrary(env, "coreai-ios")) api->ReleaseStatus(status); }
  } registered{api, env};
  const OrtEpDevice* const* devices = nullptr;
  size_t count = 0;
  Ort::ThrowOnError(api->GetEpDevices(env, &devices, &count));
  std::vector<const OrtEpDevice*> selected;
  for (size_t i = 0; i < count; ++i)
    if (std::string(api->EpDevice_EpName(devices[i])) == "CoreAIExecutionProvider") selected.push_back(devices[i]);
  if (selected.size() != 1) throw std::runtime_error("expected exactly one Core AI EP device");
  Ort::SessionOptions options;
  options.SetGraphOptimizationLevel(ORT_DISABLE_ALL).SetIntraOpNumThreads(1).SetInterOpNumThreads(1);
  const auto catalog = resource(root, model.at("catalog")).string();
  options.AddConfigEntry("ep.CoreAIExecutionProvider.artifact_manifest", catalog.c_str());
  options.AddConfigEntry("ep.CoreAIExecutionProvider.compute_policy", cpu_only ? "cpu_only" : "default");
  Ort::ThrowOnError(api->SessionOptionsAppendExecutionProvider_V2(options, env, selected.data(), selected.size(), nullptr, nullptr, 0));
  const auto path = resource(root, model.at("model")).string();
  Ort::Session actual(env, path.c_str(), options);
  Ort::SessionOptions reference_options;
  reference_options.SetGraphOptimizationLevel(ORT_DISABLE_ALL).SetIntraOpNumThreads(1).SetInterOpNumThreads(1);
  Ort::Session reference(env, path.c_str(), reference_options);
  auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  for (const auto& run : model.at("runs")) {
    std::vector<Tensor> storage;
    for (const auto& t : run.at("inputs")) storage.emplace_back(t);
    std::vector<const char*> names, outputs;
    std::vector<std::string> output_names;
    std::vector<Ort::Value> inputs;
    for (auto& t : storage) {
      names.push_back(t.name.c_str());
      inputs.push_back(Ort::Value::CreateTensor<float>(memory, t.data.data(), t.data.size(), t.shape.data(), t.shape.size()));
    }
    for (const auto& t : run.at("outputs")) output_names.push_back(t.at("name"));
    for (const auto& name : output_names) outputs.push_back(name.c_str());
    auto expected = reference.Run(Ort::RunOptions{}, names.data(), inputs.data(), inputs.size(), outputs.data(), outputs.size());
    auto values = actual.Run(Ort::RunOptions{}, names.data(), inputs.data(), inputs.size(), outputs.data(), outputs.size());
    if (values.size() != outputs.size()) throw std::runtime_error("ORT output count mismatch");
    for (size_t i = 0; i < values.size(); ++i) {
      const auto shape = run.at("outputs").at(i).at("shape").get<coreai_ep::Shape>();
      const auto info = values[i].GetTensorTypeAndShapeInfo();
      if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || info.GetShape() != shape ||
          expected[i].GetTensorTypeAndShapeInfo().GetShape() != shape) throw std::runtime_error("ORT output type/shape mismatch");
      const auto reference_data = expected[i].GetTensorData<float>();
      compare(values[i].GetTensorData<float>(), std::vector<float>(reference_data, reference_data + info.GetElementCount()));
      compare(values[i].GetTensorData<float>(), run.at("outputs").at(i).at("data").get<std::vector<float>>());
    }
  }
  CoreAIEpStats after{}; stats(&after);
  CoreAICompileStatsV1 compile_after{}; compile_stats(&compile_after);
  const auto partitions = model.at("expected_partitions").get<uint64_t>();
  const auto runs = partitions * model.at("runs").size();
  if (after.compiled_partitions - before.compiled_partitions != partitions ||
      after.successful_runs - before.successful_runs != runs)
    throw std::runtime_error("Core AI partition/Run counters mismatch; CPU-only fallback is not a pass");
  if (compile_after.generated_assets != compile_before.generated_assets || compile_after.cache_hits != compile_before.cache_hits)
    throw std::runtime_error("runtime-only iOS unexpectedly used the native compiler");
  return {{"ort_version", base->GetVersionString()}, {"ort_api_version", ORT_API_VERSION}, {"partitions", partitions}, {"coreai_runs", runs},
          {"input_bytes", after.input_bytes - before.input_bytes}, {"output_bytes", after.output_bytes - before.output_bytes},
          {"generated_assets", 0}, {"cache_hits", 0}};
}
}  // namespace coreai_ios
