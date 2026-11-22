#include "coreai_ep/catalog.h"
#include <iostream>
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <unistd.h>
using namespace coreai_ep;
void require(bool condition, const char* message) { if (!condition) throw std::runtime_error(message); }
template<class F> void rejects(F&& f) {
  try { f(); } catch (const std::exception&) { return; }
  throw std::runtime_error("invalid graph was accepted");
}
Graph add_graph() {
  Graph g;
  g.inputs = {"x", "w"}; g.outputs = {"y"};
  g.values = {{"x", {{2, 3}}}, {"w", {{2, 3}}}, {"y", {{2, 3}}}};
  g.nodes = {{"Add", "", 14, {"x", "w"}, {"y"}}};
  return g;
}
int main() {
  try {
    require(sha256({}) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", "SHA-256 mismatch");
    auto graph = add_graph(); graph.validate();
    require(Graph::from_json(graph.json()).fingerprint() == graph.fingerprint(), "round-trip hash mismatch");
    require(broadcast_shape({2, 1, 3}, {4, 3}) == Shape({2, 4, 3}), "broadcast shape mismatch");
    rejects([] { broadcast_shape({2, 3}, {4, 3}); });
    rejects([] { element_count({2, -1}); });
    rejects([] { element_count({INT64_MAX, INT64_MAX}); });
    auto bad = graph; bad.values.at("y").shape = {6}; rejects([&] { bad.validate(); });
    bad = graph; bad.opset = 18; rejects([&] { bad.validate(); });
    bad = graph; bad.nodes[0].schema = 13; rejects([&] { bad.validate(); });
    bad = graph; bad.values.at("w").overridable = true; rejects([&] { bad.validate(); });
    bad = graph; bad.nodes[0].domain = "custom"; rejects([&] { bad.validate(); });
    bad = graph; bad.nodes[0].inputs[0] = "missing"; rejects([&] { bad.validate(); });
    bad = graph; bad.nodes[0].op = "MatMul"; bad.nodes[0].schema = 13; rejects([&] { bad.validate(); });
    auto constant = graph;
    constant.inputs = {"x"};
    constant.values.at("w").constant = true;
    constant.values.at("w").data.resize(24, 0);
    constant.validate();
    auto changed = constant;
    changed.values.at("w").data[0] = 1;
    require(changed.fingerprint() != constant.fingerprint(), "weight changes must invalidate fingerprint");
    require(constant.coreai_mlir().find("coreai.constant") != std::string::npos, "constant IR not emitted");
    const auto root = std::filesystem::temp_directory_path() / ("coreai-catalog-test-" + std::to_string(getpid()));
    std::filesystem::create_directories(root / "test.aimodel");
    struct Cleanup { std::filesystem::path path; ~Cleanup() { std::filesystem::remove_all(path); } } cleanup{root};
    write_text(root / "test.aimodel/metadata.json", "{}");
    register_artifact(constant, root / "test.aimodel", root / "catalog.json", {"x"}, {"y"});
    auto catalog = Catalog(root / "catalog.json");
    require(catalog.find(constant).has_value(), "catalog lookup failed");
    require(!catalog.find(changed), "changed weights matched old asset");

    // ORT 1.27 changes the full multi-output graph boundary from x,w,p / y,z
    // in GetCapability to x,p,w / z,y in Compile. Aliases need remapping too.
    auto multi = graph;
    multi.inputs.push_back("p"); multi.outputs.push_back("z");
    multi.values["p"] = {{3, 2}}; multi.values["z"] = {{2, 2}};
    multi.nodes.push_back({"MatMul", "", 13, {"x", "p"}, {"z"}});
    auto fused = multi;
    fused.inputs = {"x", "p", "w"}; fused.outputs = {"z", "y"};
    require(multi.fingerprint() != fused.fingerprint(), "snapshot order must remain observable");
    require(multi.catalog_fingerprint() == fused.catalog_fingerprint(), "fusion boundary changed catalog identity");
    auto reordered = fused;
    std::reverse(reordered.nodes.begin(), reordered.nodes.end());
    require(multi.catalog_fingerprint() == reordered.catalog_fingerprint(), "independent node order changed identity");
    register_artifact(multi, root / "test.aimodel", root / "multi.json", {"lhs", "bias", "rhs"}, {"sum", "product"});
    auto bound = Catalog(root / "multi.json").find(fused);
    require(bound.has_value(), "ORT fusion graph did not match its asset");
    require(bound->inputs == std::vector<std::string>({"lhs", "rhs", "bias"}), "input aliases were not remapped");
    require(bound->outputs == std::vector<std::string>({"product", "sum"}), "output aliases were not remapped");
    require(Catalog(root / "multi.json").find(reordered).has_value(), "reordered independent nodes did not match");
    auto subset = multi; subset.outputs = {"y"};
    require(!Catalog(root / "multi.json").find(subset), "different graph boundary matched");
    auto square = multi;
    for (auto& [name, value] : square.values) value.shape = {2, 2};
    auto swapped = square;
    swapped.nodes[1].inputs = {"p", "x"};
    require(square.catalog_fingerprint() != swapped.catalog_fingerprint(), "MatMul operand order was lost");
    require(constant.catalog_fingerprint() != changed.catalog_fingerprint(), "catalog identity lost weight bytes");

    auto document = nlohmann::json::parse(read_text(root / "multi.json"));
    document["entries"][multi.catalog_fingerprint()]["graph_inputs"] = {"x", "x", "p"};
    write_text(root / "invalid-boundary.json", document.dump());
    rejects([&] { Catalog(root / "invalid-boundary.json").find(fused); });
    // Old catalogs are supported for exact snapshots. Their missing boundary
    // binding metadata cannot safely resolve reordered graphs with aliases.
    document["schema_version"] = 1;
    document["entries"] = nlohmann::json::object();
    document["entries"][multi.fingerprint()] = {{"asset", "test.aimodel"},
      {"sha256", directory_hash(root / "test.aimodel")}, {"function", "main"},
      {"input_names", {"lhs", "bias", "rhs"}}, {"output_names", {"sum", "product"}}};
    write_text(root / "legacy.json", document.dump());
    require(Catalog(root / "legacy.json").find(multi).has_value(), "legacy exact lookup failed");
    require(!Catalog(root / "legacy.json").find(fused), "legacy alias mapping was guessed");
    rejects([&] { register_artifact(multi, root / "test.aimodel", root / "legacy.json", multi.inputs, multi.outputs); });
    write_text(root / "test.aimodel/metadata.json", "changed");
    rejects([&] { catalog.find(constant); });
    std::cout << "PASS: graph semantics, fingerprints, IR, and catalog corruption contracts\n";
    return 0;
  } catch (const std::exception& error) { std::cerr << error.what() << "\n"; return 1; }
}
