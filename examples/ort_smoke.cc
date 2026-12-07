#include "coreai_ep/stats.h"
#include <cmath>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <onnxruntime_cxx_api.h>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  try {
    if (argc < 3) {
      throw std::runtime_error(
          "Usage: coreai_ep_smoke plugin.dylib model.onnx [--manifest file | --cache-dir dir] "
          "[--compile-mode precompiled_only|native] [--capture dir] [--capture-scope "
          "all|full|regions] [--expected-partitions N] [--expected-generations N] [--expected-hits "
          "N] [--expected-repairs N] [--repeat N] [--model-cache retain|per_run] [--cpu-only 0|1] "
          "[--optimization disabled|basic] [--export-context file] [--context-embed 0|1] "
          "[--context-base file] [--from-memory 0|1] [--session-only 0|1] [--reference-model "
          "original.onnx]");
    }
    std::string capture_scope, manifest, capture, cache_dir, compile_mode,
        optimization = "disabled", export_context, session_context, context_base, reference_model,
        context_prefix, model_cache;
    int expected = -1, repeats = 3;
    int expected_generations = -1, expected_hits = -1, expected_repairs = -1;
    bool cpu_only = false, context_embed = false, from_memory = false, session_only = false;
    for (int i = 3; i < argc; i += 2) {
      if (i + 1 >= argc) {
        throw std::runtime_error("missing option value");
      }
      const std::string key(argv[i]);
      if (key == "--manifest") {
        manifest = argv[i + 1];
      } else if (key == "--model-cache") {
        model_cache = argv[i + 1];
      } else if (key == "--capture") {
        capture = argv[i + 1];
      } else if (key == "--capture-scope") {
        capture_scope = argv[i + 1];
      } else if (key == "--cache-dir") {
        cache_dir = argv[i + 1];
      } else if (key == "--compile-mode") {
        compile_mode = argv[i + 1];
      } else if (key == "--export-context") {
        export_context = argv[i + 1];
      } else if (key == "--session-context") {
        session_context = argv[i + 1];
      } else if (key == "--context-base") {
        context_base = argv[i + 1];
      } else if (key == "--context-prefix") {
        context_prefix = argv[i + 1];
      } else if (key == "--reference-model") {
        reference_model = argv[i + 1];
      } else if (key == "--context-embed") {
        context_embed = std::string(argv[i + 1]) == "1";
      } else if (key == "--from-memory") {
        from_memory = std::string(argv[i + 1]) == "1";
      } else if (key == "--session-only") {
        session_only = std::string(argv[i + 1]) == "1";
      } else if (key == "--optimization") {
        optimization = argv[i + 1];
      } else if (key == "--expected-generations") {
        expected_generations = std::stoi(argv[i + 1]);
      } else if (key == "--expected-hits") {
        expected_hits = std::stoi(argv[i + 1]);
      } else if (key == "--expected-repairs") {
        expected_repairs = std::stoi(argv[i + 1]);
      } else if (key == "--expected-partitions") {
        expected = std::stoi(argv[i + 1]);
      } else if (key == "--repeat") {
        repeats = std::stoi(argv[i + 1]);
      } else if (key == "--cpu-only") {
        cpu_only = std::string(argv[i + 1]) == "1";
      } else {
        throw std::runtime_error("unknown option: " + key);
      }
    }

    if (compile_mode.empty() && !cache_dir.empty()) {
      compile_mode = "native";
    }
    if (expected < 0) {
      expected = manifest.empty() && compile_mode != "native" ? 0 : 1;
    }
    if (repeats < 1 || repeats > 10000) {
      throw std::runtime_error("invalid repeat count");
    }
    if (optimization != "disabled" && optimization != "basic") {
      throw std::runtime_error("optimization must be disabled or basic");
    }
    const auto optimization_level = optimization == "basic"
                                        ? GraphOptimizationLevel::ORT_ENABLE_BASIC
                                        : GraphOptimizationLevel::ORT_DISABLE_ALL;

    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "coreai-ep-smoke");
    const auto& api = Ort::GetApi();
    Ort::ThrowOnError(api.RegisterExecutionProviderLibrary(env, "coreai-test", argv[1]));

    struct Registration {
      const OrtApi& api;
      OrtEnv* env;

      ~Registration() {
        if (auto* s = api.UnregisterExecutionProviderLibrary(env, "coreai-test")) {
          api.ReleaseStatus(s);
        }
      }
    } registration{api, env};

    void* library = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!library) {
      throw std::runtime_error(dlerror());
    }

    struct Library {
      void* ptr;

      ~Library() { dlclose(ptr); }
    } loaded{library};

    auto get_stats =
        reinterpret_cast<void (*)(CoreAIEpStats*)>(dlsym(library, "coreai_ep_get_stats"));
    if (!get_stats) {
      throw std::runtime_error("missing plugin stats export");
    }
    auto get_compile_stats = reinterpret_cast<void (*)(CoreAICompileStatsV1*)>(
        dlsym(library, "coreai_ep_get_compile_stats_v1"));
    if (!get_compile_stats) {
      throw std::runtime_error("missing plugin compile stats export");
    }

    const OrtEpDevice* const* devices = nullptr;
    size_t count = 0;
    Ort::ThrowOnError(api.GetEpDevices(env, &devices, &count));
    std::vector<const OrtEpDevice*> selected;
    for (size_t i = 0; i < count; ++i) {
      if (std::string(api.EpDevice_EpName(devices[i])) == "CoreAIExecutionProvider") {
        selected.push_back(devices[i]);
      }
    }
    if (selected.size() != 1) {
      throw std::runtime_error("Core AI plugin did not expose exactly one host device");
    }

    Ort::SessionOptions options;
    options.SetGraphOptimizationLevel(optimization_level)
        .SetIntraOpNumThreads(1)
        .SetInterOpNumThreads(1);
    if (!manifest.empty()) {
      options.AddConfigEntry("ep.CoreAIExecutionProvider.artifact_manifest", manifest.c_str());
    }
    if (!model_cache.empty()) {
      options.AddConfigEntry("ep.CoreAIExecutionProvider.model_cache", model_cache.c_str());
    }
    if (!capture_scope.empty()) {
      options.AddConfigEntry("ep.CoreAIExecutionProvider.capture_scope", capture_scope.c_str());
    }
    if (!capture.empty()) {
      options.AddConfigEntry("ep.CoreAIExecutionProvider.capture_dir", capture.c_str());
    }
    if (!cache_dir.empty()) {
      options.AddConfigEntry("ep.CoreAIExecutionProvider.cache_dir", cache_dir.c_str());
    }
    if (!compile_mode.empty()) {
      options.AddConfigEntry("ep.CoreAIExecutionProvider.compile_mode", compile_mode.c_str());
    }
    if (!context_base.empty()) {
      options.AddConfigEntry("ep.context_file_path", context_base.c_str());
    }
    if (!session_context.empty()) {
      if (!export_context.empty() || !context_base.empty()) {
        throw std::runtime_error(
            "session-context cannot be combined with export-context or context-base");
      }
      if (std::filesystem::exists(session_context)) {
        throw std::runtime_error("EPContext output model already exists");
      }
      options.AddConfigEntry("ep.context_enable", "1");
      options.AddConfigEntry("ep.context_file_path", session_context.c_str());
      options.AddConfigEntry("ep.context_embed_mode", context_embed ? "1" : "0");
    }
    if (!context_prefix.empty()) {
      options.AddConfigEntry("ep.context_node_name_prefix", context_prefix.c_str());
    }
    options.AddConfigEntry("ep.CoreAIExecutionProvider.compute_policy",
                           cpu_only ? "cpu_only" : "default");
    Ort::ThrowOnError(api.SessionOptionsAppendExecutionProvider_V2(
        options, env, selected.data(), selected.size(), nullptr, nullptr, 0));

    std::string model_bytes;
    if (from_memory) {
      std::ifstream file(argv[2], std::ios::binary);
      if (!file) {
        throw std::runtime_error("cannot read input model");
      }
      model_bytes.assign(std::istreambuf_iterator<char>(file), {});
    }

    if (!export_context.empty()) {
      if (std::filesystem::exists(export_context)) {
        throw std::runtime_error("EPContext output model already exists");
      }
      const auto* compiler = api.GetCompileApi();
      if (!compiler) {
        throw std::runtime_error("ORT Compile API is unavailable");
      }
      OrtModelCompilationOptions* raw = nullptr;
      Ort::ThrowOnError(
          compiler->CreateModelCompilationOptionsFromSessionOptions(env, options, &raw));
      std::unique_ptr<OrtModelCompilationOptions,
                      decltype(compiler->ReleaseModelCompilationOptions)>
          compilation(raw, compiler->ReleaseModelCompilationOptions);
      if (from_memory) {
        Ort::ThrowOnError(compiler->ModelCompilationOptions_SetInputModelFromBuffer(
            raw, model_bytes.data(), model_bytes.size()));
      } else {
        Ort::ThrowOnError(compiler->ModelCompilationOptions_SetInputModelPath(raw, argv[2]));
      }
      Ort::ThrowOnError(
          compiler->ModelCompilationOptions_SetOutputModelPath(raw, export_context.c_str()));
      Ort::ThrowOnError(
          compiler->ModelCompilationOptions_SetEpContextEmbedMode(raw, context_embed));
      Ort::ThrowOnError(
          compiler->ModelCompilationOptions_SetGraphOptimizationLevel(raw, optimization_level));
      Ort::ThrowOnError(compiler->ModelCompilationOptions_SetFlags(
          raw, OrtCompileApiFlags_ERROR_IF_NO_NODES_COMPILED |
                   OrtCompileApiFlags_ERROR_IF_OUTPUT_FILE_EXISTS));
      Ort::ThrowOnError(compiler->CompileModel(env, raw));
      std::cout << "Saved EPContext model: " << export_context << "\n";
    } else {
      auto actual = from_memory ? Ort::Session(env, model_bytes.data(), model_bytes.size(), options)
                                : Ort::Session(env, argv[2], options);
      if (!session_only) {
        Ort::SessionOptions cpu_options;
        cpu_options.SetGraphOptimizationLevel(optimization_level)
            .SetIntraOpNumThreads(1)
            .SetInterOpNumThreads(1);
        Ort::Session reference(env, reference_model.empty() ? argv[2] : reference_model.c_str(),
                               cpu_options);
        Ort::AllocatorWithDefaultOptions allocator;
        auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        std::vector<std::string> input_names, output_names;
        std::vector<std::vector<float>> storage;
        std::vector<std::vector<int64_t>> shapes;
        for (size_t i = 0; i < reference.GetInputCount(); ++i) {
          input_names.emplace_back(reference.GetInputNameAllocated(i, allocator).get());
          auto shape = reference.GetInputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape();
          size_t elements = 1;
          for (auto dimension : shape) {
            if (dimension <= 0 || dimension > 1000000 ||
                elements > 1000000 / static_cast<size_t>(dimension)) {
              throw std::runtime_error("smoke input must be small and static");
            }
            elements *= static_cast<size_t>(dimension);
          }
          shapes.push_back(shape);
          storage.emplace_back(elements);
        }
        for (size_t i = 0; i < reference.GetOutputCount(); ++i) {
          output_names.emplace_back(reference.GetOutputNameAllocated(i, allocator).get());
        }
        std::vector<const char*> input_pointers, output_pointers;
        for (const auto& name : input_names) {
          input_pointers.push_back(name.c_str());
        }
        for (const auto& name : output_names) {
          output_pointers.push_back(name.c_str());
        }
        for (int repeat = 0; repeat < repeats; ++repeat) {
          std::vector<Ort::Value> inputs;
          for (size_t i = 0; i < storage.size(); ++i) {
            for (size_t j = 0; j < storage[i].size(); ++j) {
              storage[i][j] =
                  static_cast<float>(static_cast<int>(j % 11) - 5) * 0.25f + repeat * 0.1f + i;
            }
            inputs.push_back(Ort::Value::CreateTensor<float>(
                memory, storage[i].data(), storage[i].size(), shapes[i].data(), shapes[i].size()));
          }
          auto expected_values =
              reference.Run(Ort::RunOptions{}, input_pointers.data(), inputs.data(), inputs.size(),
                            output_pointers.data(), output_pointers.size());
          auto actual_values =
              actual.Run(Ort::RunOptions{}, input_pointers.data(), inputs.data(), inputs.size(),
                         output_pointers.data(), output_pointers.size());
          for (size_t i = 0; i < actual_values.size(); ++i) {
            auto info = actual_values[i].GetTensorTypeAndShapeInfo();
            if (info.GetShape() != expected_values[i].GetTensorTypeAndShapeInfo().GetShape()) {
              throw std::runtime_error("output shape mismatch");
            }
            const auto* a = actual_values[i].GetTensorData<float>();
            const auto* e = expected_values[i].GetTensorData<float>();
            for (size_t j = 0; j < info.GetElementCount(); ++j) {
              if (!std::isfinite(a[j]) || std::abs(a[j] - e[j]) > 1e-5f + 1e-4f * std::abs(e[j])) {
                throw std::runtime_error("output numerical mismatch");
              }
            }
          }
        }
      }
    }

    CoreAIEpStats stats{};
    get_stats(&stats);
    CoreAICompileStatsV1 compile_stats{};
    get_compile_stats(&compile_stats);
    std::cout << "ORT " << OrtGetApiBase()->GetVersionString();
    std::cout << "\nCore AI partitions=" << stats.compiled_partitions
              << " runs=" << stats.successful_runs << " input_bytes=" << stats.input_bytes
              << " output_bytes=" << stats.output_bytes << "\n";
    std::cout << "Native generated=" << compile_stats.generated_assets
              << " cache_hits=" << compile_stats.cache_hits
              << " repaired=" << compile_stats.repaired_entries << "\n";

    if ((expected_generations >= 0 &&
         compile_stats.generated_assets != static_cast<uint64_t>(expected_generations)) ||
        (expected_hits >= 0 && compile_stats.cache_hits != static_cast<uint64_t>(expected_hits)) ||
        (expected_repairs >= 0 &&
         compile_stats.repaired_entries != static_cast<uint64_t>(expected_repairs))) {
      throw std::runtime_error("unexpected native generation/cache count");
    }
    if (stats.compiled_partitions != static_cast<uint64_t>(expected) ||
        stats.successful_runs !=
            static_cast<uint64_t>(expected *
                                  (session_only || !export_context.empty() ? 0 : repeats))) {
      throw std::runtime_error(
          "unexpected Core AI assignment/execution count (CPU-only success is insufficient)");
    }
    std::cout << (session_only || !export_context.empty()
                      ? "PASS: context preparation; inference was not run\n"
                      : "PASS: outputs matched ORT CPU\n");
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << "\n";
    return 1;
  }
}
