// Execute one validation input. Comparisons and request aggregation run outside this process.
#include "ValidationIo.h"
#include "coreai_ep/runtime.h"
#include "coreai_ep/stats.h"
#include <dlfcn.h>
#include <iostream>
#include <onnxruntime_cxx_api.h>
#include <set>

using namespace coreai_ios;
namespace fs = std::filesystem;

namespace {
void save(const fs::path& out, size_t repeat, size_t i, const float* data, size_t count) {
  std::ofstream f(out / (std::to_string(repeat) + "-" + std::to_string(i) + ".bin"),
                  std::ios::binary);
  f.write(reinterpret_cast<const char*>(data), count * sizeof(float));
  f.close();
  if (!f) {
    throw std::runtime_error("could not write output tensor");
  }
}

void run_direct(const fs::path& root, const Json& job, const fs::path& out,
                std::vector<Tensor>& inputs, Json& report) {
  const auto catalog = resource(root, job.at("catalog"));
  auto entries = Json::parse(coreai_ep::read_text(catalog)).at("entries");
  if (!job.contains("catalog_key") && entries.size() != 1) {
    throw std::runtime_error("direct worker requires one asset");
  }
  const auto& entry = job.contains("catalog_key")
                          ? entries.at(job.at("catalog_key").get<std::string>())
                          : entries.begin().value();
  fs::path asset = catalog.parent_path() / entry.at("asset").get<std::string>();
  auto digest = coreai_ep::directory_hash(asset);
  if (digest != entry.at("sha256").get<std::string>()) {
    throw std::runtime_error("asset identity mismatch");
  }

  coreai_ep::RuntimeModel model(asset, entry.at("function"), job.at("policy") == "cpu_only");
  std::vector<Tensor> outputs;
  for (const auto& spec : job.at("outputs")) {
    outputs.emplace_back(spec, true, root);
  }

  auto bind = [&](std::vector<Tensor>& tensors, const char* names, const char* aliases) {
    std::vector<CoreAITensor> result;
    const auto& graph = entry.at(names);
    if (graph.size() != tensors.size() || graph.size() != entry.at(aliases).size()) {
      throw std::runtime_error("direct binding arity mismatch");
    }
    for (size_t i = 0; i < graph.size(); ++i) {
      auto t = std::find_if(tensors.begin(), tensors.end(),
                            [&](const Tensor& v) { return graph[i] == v.name; });
      if (t == tensors.end()) {
        throw std::runtime_error("direct binding name mismatch");
      }
      const auto& alias = entry.at(aliases).at(i).get_ref<const std::string&>();
      result.push_back({alias.c_str(), t->shape.data(), t->shape.size(), t->data.data(),
                        t->data.size() * sizeof(float)});
    }
    return result;
  };

  auto in = bind(inputs, "graph_inputs", "input_names");
  auto outputs_desc = bind(outputs, "graph_outputs", "output_names");
  for (size_t r = 0; r < job.at("repeats").get<size_t>(); ++r) {
    for (auto& t : outputs) {
      std::fill(t.data.begin(), t.data.end(), std::numeric_limits<float>::quiet_NaN());
    }
    model.run(in, outputs_desc);
    for (size_t i = 0; i < outputs.size(); ++i) {
      save(out, r, i, outputs[i].data.data(), outputs[i].data.size());
    }
  }

  report["asset_sha256"] = digest;
  report["function"] = entry.at("function");
}

Json ort_environment() {
  Json report;
  report["ort_version"] = OrtGetApiBase()->GetVersionString();
  report["ort_api"] = ORT_API_VERSION;
  Dl_info library{};
  if (!dladdr(reinterpret_cast<void*>(OrtGetApiBase), &library)) {
    throw std::runtime_error("ORT library unavailable");
  }
  report["ort_library"] =
      library.dli_fname; // Host hashes this path and removes it from the persisted receipt.
  return report;
}

void run_ort(const fs::path& root, const Json& job, const char* plugin, const fs::path& out,
             std::vector<Tensor>& storage, Json& report) {
  const bool ep = job.at("role") == "ort_ep";
  Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "validation-v2");
  Ort::SessionOptions options;
  options.SetGraphOptimizationLevel(ORT_DISABLE_ALL)
      .SetIntraOpNumThreads(1)
      .SetInterOpNumThreads(1)
      .DisableCpuMemArena()
      .DisableMemPattern();

  void (*stats)(CoreAIEpStats*) = nullptr;
  CoreAIEpStats before{};
  if (ep) {
    // Process lifetime owns registration and the library. Each job starts in a fresh process.
    auto lib = dlopen(plugin, RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
      throw std::runtime_error(dlerror());
    }
    stats = reinterpret_cast<decltype(stats)>(dlsym(lib, "coreai_ep_get_stats"));
    if (!stats) {
      throw std::runtime_error("missing EP counters");
    }
    stats(&before);
    env.RegisterExecutionProviderLibrary("coreai-contract", plugin);
    std::vector<Ort::ConstEpDevice> devices;
    for (auto d : env.GetEpDevices()) {
      if (std::string(d.EpName()) == "CoreAIExecutionProvider") {
        devices.push_back(d);
      }
    }
    if (devices.size() != 1) {
      throw std::runtime_error("expected one Core AI device");
    }
    options.AppendExecutionProvider_V2(env, devices, {});
    options.AddConfigEntry("ep.CoreAIExecutionProvider.artifact_manifest",
                           resource(root, job.at("catalog")).c_str());
    options.AddConfigEntry("ep.CoreAIExecutionProvider.compute_policy",
                           job.at("policy").get_ref<const std::string&>().c_str());
    const auto model_cache = job.value("model_cache", std::string("retain"));
    constexpr auto cache_option = "ep.CoreAIExecutionProvider.model_cache";
    options.AddConfigEntry(cache_option, model_cache.c_str());
    report["model_cache"] = options.GetConfigEntry(cache_option);
    if (job.value("capture_boundaries", false)) {
      options.AddConfigEntry("ep.CoreAIExecutionProvider.boundary_dir",
                             (out / "boundaries").c_str());
    }
    fs::create_directory(out / "partitions");
    options.AddConfigEntry("ep.CoreAIExecutionProvider.assignment_dir",
                           (out / "partitions").c_str());
  }

  Ort::Session session(env, resource(root, job.at("model")).c_str(), options);
  check_signature(session, job);
  auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  std::vector<const char*> names, outputs;
  std::vector<Ort::Value> inputs;
  for (auto& t : storage) {
    names.push_back(t.name.c_str());
    inputs.push_back(Ort::Value::CreateTensor<float>(memory, t.data.data(), t.data.size(),
                                                     t.shape.data(), t.shape.size()));
  }

  Ort::AllocatorWithDefaultOptions allocator;
  std::vector<Ort::AllocatedStringPtr> output_names;
  for (size_t i = 0; i < session.GetOutputCount(); ++i) {
    output_names.push_back(session.GetOutputNameAllocated(i, allocator));
    outputs.push_back(output_names.back().get());
  }

  for (size_t r = 0; r < job.at("repeats").get<size_t>(); ++r) {
    auto result = session.Run(Ort::RunOptions{}, names.data(), inputs.data(), inputs.size(),
                              outputs.data(), outputs.size());
    for (size_t i = 0; i < result.size(); ++i) {
      auto info = result[i].GetTensorTypeAndShapeInfo();
      if (info.GetShape() != job.at("outputs").at(i).at("shape").get<coreai_ep::Shape>() ||
          info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        throw std::runtime_error("output contract mismatch");
      }
      save(out, r, i, result[i].GetTensorData<float>(), info.GetElementCount());
    }
  }

  if (ep) {
    CoreAIEpStats after{};
    stats(&after);
    report["partitions"] = after.compiled_partitions - before.compiled_partitions;
    report["coreai_runs"] = after.successful_runs - before.successful_runs;
    report["assigned"] = Json::array();
    for (const auto& group : fs::directory_iterator(out / "partitions")) {
      report["assigned"].push_back(Json::parse(coreai_ep::read_text(group.path())));
    }
    if (report["assigned"].size() != after.compiled_partitions - before.compiled_partitions) {
      throw std::runtime_error("missing compiled partition evidence");
    }
  }
  report.update(ort_environment());
}
} // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 2 && std::string(argv[1]) == "--environment") {
      std::cout << ort_environment().dump() << '\n';
      return 0;
    }
    if (argc != 5) {
      throw std::runtime_error(
          "usage: coreai_contract_run fixtures job.json plugin new-output-directory");
    }

    auto job = Json::parse(coreai_ep::read_text(argv[2]));
    const std::string role = job.at("role");
    if (job.at("schema_version") != 2 || !job.at("repeats").is_number_unsigned() ||
        job.at("repeats") == 0 ||
        (role != "coreai_direct" && role != "ort_ep" && role != "onnx_cpu") ||
        (role == "onnx_cpu" && job.at("repeats") != 1)) {
      throw std::runtime_error("invalid v2 job");
    }

    fs::path out(argv[4]);
    if (!fs::create_directory(out)) {
      throw std::runtime_error("output directory exists");
    }
    Json report{{"role", role}, {"repeats", job.at("repeats")}, {"outputs", job.at("outputs")}};
    std::vector<Tensor> inputs;
    report["input_sha256"] = Json::object();
    for (auto spec : job.at("inputs")) {
      fs::path root(argv[1]);
      if (spec.contains("job_file")) {
        if (spec.contains("data_file") || spec.contains("data")) {
          throw std::runtime_error("ambiguous v2 input");
        }
        spec["data_file"] = spec.at("job_file");
        root = fs::absolute(argv[2]).parent_path();
      }
      const auto& input = inputs.emplace_back(spec, false, root);
      report["input_sha256"][input.name] =
          coreai_ep::sha256(input.data.data(), input.data.size() * sizeof(float));
    }

    if (role == "coreai_direct") {
      run_direct(argv[1], job, out, inputs, report);
    } else {
      run_ort(argv[1], job, argv[3], out, inputs, report);
    }
    std::cout << report.dump() << '\n';
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 2;
  }
}
