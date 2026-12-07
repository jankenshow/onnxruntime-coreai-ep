#include "boundary_capture.h"
#include "coreai_ep/catalog.h"
#include "runtime_signature.h"
#include <algorithm>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <unistd.h>
using namespace coreai_ep;

void require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

template <class F> void rejects(F&& f) {
  try {
    f();
  } catch (const std::exception&) {
    return;
  }
  throw std::runtime_error("invalid graph was accepted");
}

Graph add_graph() {
  Graph g;
  g.inputs = {"x", "w"};
  g.outputs = {"y"};
  g.values = {{"x", {{2, 3}}}, {"w", {{2, 3}}}, {"y", {{2, 3}}}};
  g.nodes = {{"Add", "", 14, {"x", "w"}, {"y"}}};
  return g;
}

void check_boundary_trace() {
  const auto root =
      std::filesystem::temp_directory_path() / ("coreai-boundary-" + std::to_string(getpid()));

  struct Cleanup {
    std::filesystem::path root;

    ~Cleanup() { std::filesystem::remove_all(root); }
  } cleanup{root};

  BoundaryCapture trace(root, {"x", "w"}, {"y"});
  int64_t shape[] = {1};
  float x = 2.f, w = -3.f, y = x + w;
  for (int repeat = 0; repeat < 2; ++repeat) {
    auto dir = trace.begin(
        {{"alias0", shape, 1, &w, sizeof(w)}, {"alias1", shape, 1, &x, sizeof(x)}}, {1, 0});
    trace.finish(dir, {{"alias2", shape, 1, &y, sizeof(y)}}, {0});
    require(dir.filename() == std::to_string(repeat), "wrong boundary repetition");
    auto verify = [&](const char* role, size_t row, size_t slot, const char* name, float expected) {
      const auto entry =
          nlohmann::json::parse(read_text(dir / (std::string(role) + ".json"))).at(row);
      require(entry.at("name") == name && entry.at("position") == slot &&
                  entry.at("shape") == Shape{1} && entry.at("dtype") == "float32",
              "wrong ORT boundary signature");
      auto bytes = read_text(dir / entry.at("file").get<std::string>());
      require(bytes == std::string(reinterpret_cast<const char*>(&expected), sizeof(expected)) &&
                  entry.at("sha256") == sha256(bytes.data(), bytes.size()),
              "wrong boundary data");
    };
    verify("inputs", 0, 1, "w", w);
    verify("inputs", 1, 0, "x", x);
    verify("outputs", 0, 0, "y", y);
  }
}

int main() {
  try {
    check_boundary_trace();
    require(sha256({}) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            "SHA-256 mismatch");
    auto graph = add_graph();
    graph.validate();
    require(Graph::from_json(graph.json()).fingerprint() == graph.fingerprint(),
            "round-trip hash mismatch");
    require(broadcast_shape({2, 1, 3}, {4, 3}) == Shape({2, 4, 3}), "broadcast shape mismatch");
    rejects([] { broadcast_shape({2, 3}, {4, 3}); });
    rejects([] { element_count({2, -1}); });
    rejects([] { element_count({INT64_MAX, INT64_MAX}); });
    auto bad = graph;
    bad.values.at("y").shape = {6};
    rejects([&] { bad.validate(); });
    bad = graph;
    bad.opset = 18;
    rejects([&] { bad.validate(); });
    bad = graph;
    bad.nodes[0].schema = 13;
    rejects([&] { bad.validate(); });
    bad = graph;
    bad.values.at("w").overridable = true;
    rejects([&] { bad.validate(); });
    bad = graph;
    bad.nodes[0].domain = "custom";
    rejects([&] { bad.validate(); });
    bad = graph;
    bad.nodes[0].inputs[0] = "missing";
    rejects([&] { bad.validate(); });
    bad = graph;
    bad.nodes[0].op = "MatMul";
    bad.nodes[0].schema = 13;
    rejects([&] { bad.validate(); });
    auto constant = graph;
    constant.inputs = {"x"};
    constant.values.at("w").constant = true;
    constant.values.at("w").data.resize(24, 0);
    constant.validate();
    auto legacy_digest = [](const Graph& g, bool catalog) {
      auto doc = g.json();
      if (catalog) {
        doc["catalog_identity_version"] = 1;
        for (const auto* key : {"inputs", "outputs"}) {
          std::sort(doc[key].begin(), doc[key].end());
        }
        std::sort(doc["nodes"].begin(), doc["nodes"].end(),
                  [](const auto& a, const auto& b) { return a.at("outputs") < b.at("outputs"); });
      }
      auto text = doc.dump();
      return sha256({text.begin(), text.end()});
    };
    auto chunked = constant;
    chunked.values.at("w").shape = {2, 2050};
    chunked.values.at("x").shape = {2, 2050};
    chunked.values.at("y").shape = {2, 2050};
    auto& bytes = chunked.values.at("w").data;
    bytes.resize(2 * 2050 * 4);
    for (size_t i = 0; i < bytes.size(); ++i) {
      bytes[i] = i % 256;
    }
    chunked.values["escaped\n\\\"\u96ea"] = {{}, 1, true, false, {0, 1, 254, 255}};
    for (const auto* sample : {&constant, &chunked}) {
      require(sample->fingerprint() == legacy_digest(*sample, false),
              "streamed snapshot identity broke existing catalogs");
      require(sample->catalog_fingerprint() == legacy_digest(*sample, true),
              "streamed catalog identity broke existing assets");
    }
    auto signature_source = constant;
    signature_source.outputs.push_back("w");
    RuntimeSignature signature(signature_source);
    require(signature.inputs == signature_source.inputs &&
                signature.outputs == signature_source.outputs,
            "runtime boundary names lost");
    require(signature.values.size() == 3 && signature.values.at("w").shape == Shape({2, 3}),
            "runtime boundary shapes lost");
    for (const auto& [name, value] : signature.values) {
      require(value.data.empty(), "runtime signature retained initializer bytes");
    }
    auto changed = constant;
    changed.values.at("w").data[0] = 1;
    require(changed.fingerprint() != constant.fingerprint(),
            "weight changes must invalidate fingerprint");
    require(constant.coreai_mlir().find("coreai.constant") != std::string::npos,
            "constant IR not emitted");
    const auto root = std::filesystem::temp_directory_path() /
                      ("coreai-catalog-test-" + std::to_string(getpid()));
    std::filesystem::create_directories(root / "test.aimodel");

    struct Cleanup {
      std::filesystem::path path;

      ~Cleanup() { std::filesystem::remove_all(path); }
    } cleanup{root};

    write_text(root / "test.aimodel/metadata.json", "{}");
    register_artifact(constant, root / "test.aimodel", root / "catalog.json", {"x"}, {"y"});
    auto catalog = Catalog(root / "catalog.json");
    require(catalog.find(constant).has_value(), "catalog lookup failed");
    require(!catalog.find(changed), "changed weights matched old asset");

    // ORT 1.27 changes the full multi-output graph boundary from x,w,p / y,z
    // in GetCapability to x,p,w / z,y in Compile. Aliases need remapping too.
    auto multi = graph;
    multi.inputs.push_back("p");
    multi.outputs.push_back("z");
    multi.values["p"] = {{3, 2}};
    multi.values["z"] = {{2, 2}};
    multi.nodes.push_back({"MatMul", "", 13, {"x", "p"}, {"z"}});

    auto fused = multi;
    fused.inputs = {"x", "p", "w"};
    fused.outputs = {"z", "y"};
    require(multi.fingerprint() != fused.fingerprint(), "snapshot order must remain observable");
    require(multi.catalog_fingerprint() == fused.catalog_fingerprint(),
            "fusion boundary changed catalog identity");
    auto reordered = fused;
    std::reverse(reordered.nodes.begin(), reordered.nodes.end());
    require(multi.catalog_fingerprint() == reordered.catalog_fingerprint(),
            "independent node order changed identity");

    register_artifact(multi, root / "test.aimodel", root / "multi.json", {"lhs", "bias", "rhs"},
                      {"sum", "product"});
    auto bound = Catalog(root / "multi.json").find(fused);
    require(bound.has_value(), "ORT fusion graph did not match its asset");
    require(bound->inputs == std::vector<std::string>({"lhs", "rhs", "bias"}),
            "input aliases were not remapped");
    require(bound->outputs == std::vector<std::string>({"product", "sum"}),
            "output aliases were not remapped");
    require(Catalog(root / "multi.json").find(reordered).has_value(),
            "reordered independent nodes did not match");
    auto subset = multi;
    subset.outputs = {"y"};
    require(!Catalog(root / "multi.json").find(subset), "different graph boundary matched");

    auto square = multi;
    for (auto& [name, value] : square.values) {
      value.shape = {2, 2};
    }
    auto swapped = square;
    swapped.nodes[1].inputs = {"p", "x"};
    require(square.catalog_fingerprint() != swapped.catalog_fingerprint(),
            "MatMul operand order was lost");
    require(constant.catalog_fingerprint() != changed.catalog_fingerprint(),
            "catalog identity lost weight bytes");

    auto document = nlohmann::json::parse(read_text(root / "multi.json"));
    document["entries"][multi.catalog_fingerprint()]["graph_inputs"] = {"x", "x", "p"};
    write_text(root / "invalid-boundary.json", document.dump());
    rejects([&] { Catalog(root / "invalid-boundary.json").find(fused); });

    auto regions_doc = nlohmann::json::parse(read_text(root / "multi.json"));
    regions_doc["regions"] = {{{"key", multi.catalog_fingerprint()}, {"node_outputs", {"y", "z"}}}};
    write_text(root / "regions.json", regions_doc.dump());
    require(Catalog(root / "regions.json").regions().size() == 1, "named catalog region missing");
    auto overlap_doc = regions_doc;
    overlap_doc["regions"].push_back(regions_doc["regions"][0]);
    write_text(root / "overlap.json", overlap_doc.dump());
    rejects([&] { Catalog(root / "overlap.json"); });
    auto empty_region = regions_doc;
    empty_region["regions"][0]["node_outputs"] = nlohmann::json::array();
    write_text(root / "empty-region.json", empty_region.dump());
    rejects([&] { Catalog(root / "empty-region.json"); });

    // Old catalogs are supported for exact snapshots. Their missing boundary
    // binding metadata cannot safely resolve reordered graphs with aliases.
    document["schema_version"] = 1;
    document["entries"] = nlohmann::json::object();
    document["entries"][multi.fingerprint()] = {{"asset", "test.aimodel"},
                                                {"sha256", directory_hash(root / "test.aimodel")},
                                                {"function", "main"},
                                                {"input_names", {"lhs", "bias", "rhs"}},
                                                {"output_names", {"sum", "product"}}};
    write_text(root / "legacy.json", document.dump());
    require(Catalog(root / "legacy.json").find(multi).has_value(), "legacy exact lookup failed");
    require(!Catalog(root / "legacy.json").find(fused), "legacy alias mapping was guessed");
    rejects([&] {
      register_artifact(multi, root / "test.aimodel", root / "legacy.json", multi.inputs,
                        multi.outputs);
    });
    write_text(root / "test.aimodel/metadata.json", "changed");
    rejects([&] { catalog.find(constant); });
    std::cout << "PASS: graph semantics, fingerprints, IR, and catalog corruption contracts\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << "\n";
    return 1;
  }
}
