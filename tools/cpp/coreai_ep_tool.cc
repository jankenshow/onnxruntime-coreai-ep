#include "coreai_ep/catalog.h"
#include "coreai_ep/runtime.h"
#include <cmath>
#include <iostream>
#include <sstream>
using namespace coreai_ep;

namespace {
std::vector<std::string> split(const std::string& value) {
  std::vector<std::string> result;
  std::istringstream stream(value);
  for (std::string name; std::getline(stream, name, ',');) {
    result.push_back(name);
  }
  return result;
}

void run_reference(const std::filesystem::path& asset, const std::string& kind, int repetitions,
                   bool cpu) {
  if (kind != "add" && kind != "matmul") {
    throw std::runtime_error("reference kind must be add or matmul");
  }
  if (repetitions < 1 || repetitions > 10000) {
    throw std::runtime_error("invalid repetition count");
  }

  RuntimeModel model(asset, "main", cpu);
  Shape x_shape{2, 3}, w_shape = kind == "add" ? Shape{2, 3} : Shape{3, 2};
  Shape y_shape = kind == "add" ? Shape{2, 3} : Shape{2, 2};
  std::vector<float> x{1, -2, 3, 4, -5, 6}, w{2, 3, -1, 0.5, 4, -2}, y(element_count(y_shape));
  std::vector<CoreAITensor> inputs{{"x", x_shape.data(), 2, x.data(), x.size() * 4},
                                   {"w", w_shape.data(), 2, w.data(), w.size() * 4}};
  std::vector<CoreAITensor> outputs{{"y", y_shape.data(), 2, y.data(), y.size() * 4}};

  for (int repeat = 0; repeat < repetitions; ++repeat) {
    x[0] = 1.0f + repeat;
    model.run(inputs, outputs);
    for (size_t i = 0; i < y.size(); ++i) {
      float expected = 0;
      if (kind == "add") {
        expected = x[i] + w[i];
      } else {
        for (size_t k = 0; k < 3; ++k) {
          expected += x[(i / 2) * 3 + k] * w[k * 2 + i % 2];
        }
      }
      if (!std::isfinite(y[i]) || std::abs(y[i] - expected) > 1e-5f + 1e-4f * std::abs(expected)) {
        throw std::runtime_error("Core AI numerical mismatch");
      }
    }
  }

  // Exercise buffer checks after a valid run: an undersized output must fail.
  outputs[0].byte_count -= sizeof(float);
  bool rejected = false;
  try {
    model.run(inputs, outputs);
  } catch (const std::runtime_error&) {
    rejected = true;
  }
  if (!rejected) {
    throw std::runtime_error("undersized output buffer was accepted");
  }
  std::cout << kind << ": " << repetitions
            << " real Core AI runs matched reference; invalid buffer rejected\n";
}
} // namespace

int main(int argc, char** argv) {
  try {
    if (argc >= 4 && std::string(argv[1]) == "run-reference") {
      run_reference(argv[2], argv[3], argc > 4 ? std::stoi(argv[4]) : 3,
                    argc > 5 && std::string(argv[5]) == "cpu_only");
    } else if (argc >= 3 && (std::string(argv[1]) == "inspect" || std::string(argv[1]) == "emit")) {
      auto graph = Graph::from_json(nlohmann::json::parse(read_text(argv[2])));
      if (std::string(argv[1]) == "emit") {
        if (argc != 4) {
          throw std::runtime_error("emit requires an output .mlir path");
        }
        write_text(argv[3], graph.coreai_mlir());
        std::cout
            << "Emitted diagnostic Core AI IR; native asset serialization remains experimental\n";
      } else {
        std::cout << graph.fingerprint() << "\n" << graph.json().dump(2) << "\n";
      }
    } else if (argc >= 5 && std::string(argv[1]) == "register") {
      auto graph = Graph::from_json(nlohmann::json::parse(read_text(argv[2])));
      auto inputs = argc > 5 ? split(argv[5]) : graph.inputs;
      auto outputs = argc > 6 ? split(argv[6]) : graph.outputs;
      register_artifact(graph, argv[3], argv[4], inputs, outputs);
      std::cout << "Registered explicitly attested graph/asset pair: "
                << graph.catalog_fingerprint() << "\n";
    } else {
      std::cerr
          << "Usage:\n  coreai_ep_tool run-reference asset.aimodel add|matmul [repeats] "
             "[cpu_only]\n"
             "  coreai_ep_tool inspect graph.json\n  coreai_ep_tool emit graph.json output.mlir\n"
             "  coreai_ep_tool register graph.json asset.aimodel catalog.json [input,names] "
             "[output,names]\n";
      return 2;
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << "\n";
    return 1;
  }
}
