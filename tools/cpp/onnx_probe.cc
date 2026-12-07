// Host-only numerical probe. Does not load the Core AI bridge or change EP policy.
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <onnxruntime_cxx_api.h>
#include <vector>

namespace fs = std::filesystem;
using Json = nlohmann::json;

// ORT's CPU Erf kernel does not support DOUBLE in the tested build. This
// diagnostic-only op supplies libm erf without rounding an FP64 probe to FP32.
struct ErfDoubleKernel {
  ErfDoubleKernel(const OrtApi&, const OrtKernelInfo*) {}

  void Compute(OrtKernelContext* raw) {
    Ort::KernelContext context(raw);
    auto input = context.GetInput(0);
    auto info = input.GetTensorTypeAndShapeInfo();
    auto output = context.GetOutput(0, info.GetShape());
    const auto* x = input.GetTensorData<double>();
    auto* y = output.GetTensorMutableData<double>();
    for (size_t i = 0; i < info.GetElementCount(); ++i) {
      y[i] = std::erf(x[i]);
    }
  }
};

struct ErfDoubleOp : Ort::CustomOpBase<ErfDoubleOp, ErfDoubleKernel> {
  void* CreateKernel(const OrtApi& api, const OrtKernelInfo* info) const {
    return new ErfDoubleKernel(api, info);
  }

  const char* GetName() const { return "ErfDouble"; }

  size_t GetInputTypeCount() const { return 1; }

  size_t GetOutputTypeCount() const { return 1; }

  ONNXTensorElementDataType GetInputType(size_t) const {
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE;
  }

  ONNXTensorElementDataType GetOutputType(size_t) const {
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE;
  }
};

int main(int argc, char** argv) {
  if (argc != 4) {
    std::cerr << "usage: coreai_onnx_probe model.onnx input.json new-output-directory\n";
    return 2;
  }
  try {
    const fs::path manifest_path = argv[2], output = argv[3];
    if (fs::exists(output)) {
      throw std::runtime_error("probe output exists");
    }
    std::ifstream stream(manifest_path);
    Json spec;
    stream >> spec;

    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "onnx-numerical-probe");
    ErfDoubleOp erf;
    Ort::CustomOpDomain domain("coreai.ep.probe");
    domain.Add(&erf);
    Ort::SessionOptions options;
    options.SetGraphOptimizationLevel(ORT_DISABLE_ALL);
    options.Add(domain);
    options.SetIntraOpNumThreads(1)
        .SetInterOpNumThreads(1)
        .DisableCpuMemArena()
        .DisableMemPattern();
    Ort::Session session(env, argv[1], options);

    auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::vector<std::vector<uint8_t>> storage;
    std::vector<Ort::Value> values;
    std::vector<std::string> names, output_names;
    storage.reserve(spec.at("inputs").size());
    for (const auto& tensor : spec.at("inputs")) {
      const auto shape = tensor.at("shape").get<std::vector<int64_t>>();
      const std::string dtype = tensor.at("dtype");
      auto type = dtype == "float32" ? ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT
                                     : ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE;
      if (dtype != "float32" && dtype != "float64") {
        throw std::runtime_error("only FP32/FP64 probe tensors supported");
      }
      size_t bytes = dtype == "float32" ? 4 : 8;
      for (auto d : shape) {
        if (d <= 0 || static_cast<uint64_t>(d) > std::numeric_limits<size_t>::max() / bytes) {
          throw std::runtime_error("invalid probe shape");
        }
        bytes *= d;
      }
      storage.emplace_back(bytes);
      auto& data = storage.back();
      std::ifstream input(manifest_path.parent_path() / tensor.at("data_file").get<std::string>(),
                          std::ios::binary);
      if (!input.read(reinterpret_cast<char*>(data.data()), bytes) || input.peek() != EOF) {
        throw std::runtime_error("probe input size mismatch");
      }
      values.push_back(
          Ort::Value::CreateTensor(memory, data.data(), bytes, shape.data(), shape.size(), type));
      names.push_back(tensor.at("name"));
    }

    output_names = spec.at("outputs").get<std::vector<std::string>>();
    std::vector<const char*> in, out;
    for (auto& name : names) {
      in.push_back(name.c_str());
    }
    for (auto& name : output_names) {
      out.push_back(name.c_str());
    }
    auto result = session.Run(Ort::RunOptions{}, in.data(), values.data(), values.size(),
                              out.data(), out.size());

    fs::create_directories(output);
    Json report = {{"ort_version", OrtGetApiBase()->GetVersionString()},
                   {"outputs", Json::array()}};
    for (size_t i = 0; i < result.size(); ++i) {
      auto info = result[i].GetTensorTypeAndShapeInfo();
      auto type = info.GetElementType();
      if (type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
          type != ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE) {
        throw std::runtime_error("nonfloating probe output");
      }
      std::string filename = std::to_string(i) + ".bin";
      std::ofstream file(output / filename, std::ios::binary);
      file.write(static_cast<const char*>(result[i].GetTensorRawData()),
                 info.GetElementCount() * (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ? 4 : 8));
      if (!file) {
        throw std::runtime_error("probe output write failed");
      }
      report["outputs"].push_back(
          {{"name", output_names[i]},
           {"shape", info.GetShape()},
           {"dtype", type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ? "float32" : "float64"},
           {"data_file", filename}});
    }

    std::ofstream file(output / "outputs.json");
    file << report.dump(2) << '\n';
    if (!file) {
      throw std::runtime_error("probe report write failed");
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
