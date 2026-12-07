#include "coreai_ep/context.h"
#include <iostream>
#include <unistd.h>
using namespace coreai_ep;

void require(bool b, const char* message) {
  if (!b) {
    throw std::runtime_error(message);
  }
}

template <class F> void rejects(F&& f) {
  try {
    f();
  } catch (const std::exception&) {
    return;
  }
  throw std::runtime_error("invalid context was accepted");
}

int main() {
  try {
    auto name = (std::filesystem::temp_directory_path() / "coreai-context-test-XXXXXX").string();
    if (!mkdtemp(name.data())) {
      throw std::runtime_error("mkdtemp failed");
    }
    const std::filesystem::path root(name);

    struct Cleanup {
      std::filesystem::path p;

      ~Cleanup() {
        std::error_code e;
        std::filesystem::remove_all(p, e);
      }
    } cleanup{root};

    Graph graph;
    graph.inputs = {"x", "w"};
    graph.outputs = {"y"};
    graph.values = {{"x", {{2, 3}}}, {"w", {{2, 3}}}, {"y", {{2, 3}}}};
    graph.nodes = {{"Add", "", 14, {"x", "w"}, {"y"}}};

    // Binary fixture only tests the bundle format, not Core AI acceptance.
    const std::string binary("bytecode\0fixture", 16);
    const auto asset = root / "original.aimodel";
    std::filesystem::create_directory(asset);
    write_text(asset / "main.mlirb", binary);
    write_text(asset / "metadata.json", "{}");
    auto hash = context_digest(binary);
    std::string raw;
    for (size_t i = 0; i < hash.size(); i += 2) {
      raw += static_cast<char>(std::stoi(hash.substr(i, 2), nullptr, 16));
    }
    write_text(asset / "main.hash", raw);
    Artifact a{asset, directory_hash(asset), "main", {"lhs", "rhs"}, {"result"}};
    auto graph2 = graph;
    graph2.nodes[0].op = "MatMul";
    graph2.nodes[0].schema = 13;
    graph2.values.at("w").shape = {3, 2};
    graph2.values.at("y").shape = {2, 2};

    const auto encoded = encode_context({{graph, a}, {graph2, a}});
    publish_context(root / "context.bin", encoded);
    rejects([&] { publish_context(root / "context.bin", "overwrite"); });
    require(read_text(root / "context.bin") == encoded, "existing bundle overwritten");
    std::filesystem::path extracted;
    {
      LoadedContext loaded(encoded);
      const auto& entry = loaded.partition(graph.catalog_fingerprint());
      require(entry.artifact.inputs == a.inputs, "aliases lost");
      require(read_text(entry.artifact.path / "main.mlirb") == binary, "binary bytes changed");
      extracted = entry.artifact.path;
      require(loaded.partition(graph2.catalog_fingerprint()).graph.fingerprint() ==
                  graph2.fingerprint(),
              "multiple partitions lost");
      rejects([&] { loaded.partition("unknown"); });
    }
    require(!std::filesystem::exists(extracted), "temporary assets leaked after release");

    std::filesystem::remove_all(asset);
    std::filesystem::create_directory(root / "moved");
    std::filesystem::rename(root / "context.bin", root / "moved/context.bin");
    const auto relocated = resolve_context_path(root / "moved/model.onnx", "context.bin");
    LoadedContext moved(read_text(relocated));
    require(moved.partition(graph.catalog_fingerprint()).artifact.digest == a.digest,
            "moved bundle needs source asset");

    for (const auto& path : {"../context.bin", "/context.bin", "./context.bin",
                             "a/../../context.bin", "a\\context.bin"}) {
      rejects([&] { resolve_context_path(root / "moved/model.onnx", path); });
    }
    rejects([&] { resolve_context_path({}, "context.bin"); });
    std::filesystem::create_symlink(relocated, root / "link.bin");
    rejects([&] { resolve_context_path(root / "model.onnx", "link.bin"); });

    auto document = nlohmann::json::parse(encoded);
    auto bad = document;
    bad["schema_version"] = 99;
    rejects([&] { LoadedContext x(bad.dump()); });
    bad = document;
    bad["compatibility"] = "other-sdk";
    rejects([&] { LoadedContext x(bad.dump()); });

    const auto key = graph.catalog_fingerprint();
    bad = document;
    bad["partitions"][key]["files"]["../escape"] = "00";
    rejects([&] { LoadedContext x(bad.dump()); });
    bad = document;
    bad["partitions"][key]["files"]["main.mlirb"] = "zz";
    rejects([&] { LoadedContext x(bad.dump()); });
    bad = document;
    bad["partitions"][key]["files"]["main.mlirb"] = "00";
    rejects([&] { LoadedContext x(bad.dump()); });
    bad = document;
    bad["partitions"][key]["input_names"] = {"same", "same"};
    rejects([&] { LoadedContext x(bad.dump()); });
    bad = document;
    bad["partitions"][key]["graph"]["nodes"][0]["op"] = "Sin";
    rejects([&] { LoadedContext x(bad.dump()); });
    std::cout << "PASS: portable multi-partition context, binary bytes, aliases, lifetime, "
                 "relocation, integrity and unsafe paths\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
