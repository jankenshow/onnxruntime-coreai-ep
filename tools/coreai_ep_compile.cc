#include "coreai_ep/catalog.h"
#include "coreai_ep/native_serializer.h"
#include "coreai_ep/native_cache.h"
#include <iostream>

int main(int argc, char** argv) {
  try {
    if (argc < 3) throw std::runtime_error("Usage: coreai_ep_compile graph.json output.aimodel [--catalog catalog.json] [--emit-ir output.mlir]\n       coreai_ep_compile graph.json --cache-dir directory");
    if (std::string(argv[2]) == "--cache-dir") {
      if (argc != 4) throw std::runtime_error("--cache-dir requires one directory");
      auto graph = coreai_ep::Graph::from_json(nlohmann::json::parse(coreai_ep::read_text(argv[1])));
      auto result = coreai_ep::NativeCache(argv[3]).get_or_create(graph);
      std::cout << nlohmann::json{{"key", result.key}, {"asset", result.artifact.path.string()},
        {"hit", result.hit}, {"repaired", result.repaired}, {"input_names", result.artifact.inputs},
        {"output_names", result.artifact.outputs}}.dump() << '\n';
      return 0;
    }
    std::filesystem::path catalog, ir;
    for (int i = 3; i < argc; i += 2) {
      if (i + 1 == argc) throw std::runtime_error("missing option value");
      const std::string option(argv[i]);
      if (option == "--catalog") catalog = argv[i + 1];
      else if (option == "--emit-ir") ir = argv[i + 1];
      else throw std::runtime_error("unknown option: " + option);
    }
    auto graph = coreai_ep::Graph::from_json(nlohmann::json::parse(coreai_ep::read_text(argv[1])));
    if (!ir.empty()) coreai_ep::write_text(ir, coreai_ep::native_aicode(graph));
    coreai_ep::save_native_asset(graph, argv[2]);
    if (!catalog.empty()) coreai_ep::register_artifact(graph, argv[2], catalog, graph.inputs, graph.outputs);
    std::cout << "Saved native asset (" << coreai_ep::kNativeProfile << "): " << argv[2]
              << "\nGraph fingerprint: " << graph.fingerprint()
              << "\nCatalog fingerprint: " << graph.catalog_fingerprint()
              << "\nValidate with Core AI inspect and real numerical inference before use.\n";
    return 0;
  } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
