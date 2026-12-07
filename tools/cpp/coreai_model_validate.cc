#include "Validation.h"
#include "ValidationSupport.h"
#include "coreai_ep/graph.h"
#include <iostream>

int main(int argc, char** argv) {
  if (argc < 5 || argc > 7) {
    std::cerr << "usage: coreai_model_validate fixtures plugin cpu_only|default|cpu_reference "
                 "report.json [--save-tensors] [--low-memory]\n";
    return 2;
  }
  try {
    for (int i = 5; i < argc; ++i) {
      if (std::string(argv[i]) == "--low-memory") {
        if (setenv("COREAI_VALIDATION_LOW_MEMORY", "1", 1)) {
          throw std::runtime_error("cannot configure low-memory validation");
        }
        continue;
      }
      if (std::string(argv[i]) != "--save-tensors") {
        throw std::runtime_error("unknown validation option");
      }
      auto directory = (std::filesystem::path(argv[4]).parent_path() /
                        (std::filesystem::path(argv[4]).stem().string() + "-tensors"))
                           .string();
      if (setenv("COREAI_VALIDATION_EVIDENCE_DIRECTORY", directory.c_str(), 1)) {
        throw std::runtime_error("cannot configure diagnostic evidence");
      }
    }

    std::string policy = argv[3];
    if (policy == "cpu_reference") {
      auto root = std::filesystem::path(argv[1]);
      auto suite = nlohmann::json::parse(coreai_ep::read_text(root / "suite.json"));
      nlohmann::json report{{"completed", false},
                            {"stage", "ort_cpu_reference"},
                            {"validation_id", suite.at("validation_id")},
                            {"model_sha256", suite.at("model_sha256")},
                            {"cases", nlohmann::json::array()}};
      for (const auto& field : {"reference_precision", "reference_storage", "reference_crosscheck",
                                "softmax_lowering"}) {
        if (suite.contains(field)) {
          report[field] = suite.at(field);
        }
      }
      try {
        auto evidence = std::filesystem::path(argv[4]).parent_path() / "cpu-tensors";
        std::filesystem::create_directories(evidence);
        for (const auto& model : suite.at("models")) {
          auto name = model.at("name").get<std::string>();
          if (name.empty() || name == "." || name == ".." || name.find('/') != std::string::npos ||
              name.find('\\') != std::string::npos) {
            throw std::runtime_error("invalid CPU evidence model name");
          }
          auto model_evidence = evidence / name;
          std::filesystem::create_directories(model_evidence);
          auto result = coreai_ios::validate_cpu_reference(root, model, model_evidence);
          result["model"] = model.at("name");
          result["passed"] = true;
          report["cases"].push_back(result);
        }
        report["completed"] = true;
      } catch (const coreai_ios::NumericalValidationError& e) {
        auto result = e.evidence;
        result["passed"] = false;
        report["cases"].push_back(result);
        report["error"] = e.what();
      } catch (const std::exception& e) {
        report["error"] = e.what();
      }

      coreai_ep::write_text(argv[4], report.dump(2) + "\n");
      std::cout << report.dump(2) << '\n';
      return report.at("completed").get<bool>() ? 0 : 1;
    }
    if (policy != "cpu_only" && policy != "default") {
      throw std::runtime_error("invalid policy");
    }

    char* text = coreai_ios_validate(argv[1], argv[2], policy == "cpu_only");
    if (!text) {
      throw std::runtime_error("validation returned no report");
    }
    std::string report(text);
    coreai_ios_free_report(text);
    coreai_ep::write_text(argv[4], report + "\n");
    auto parsed = nlohmann::json::parse(report);
    std::cout << report << '\n';
    return parsed.value("completed", false) ? 0 : 1;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
