#include "coreai_ep/native_serializer.h"
#include <iostream>
#include <unistd.h>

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
  throw std::runtime_error("unsupported native serialization was accepted");
}

int main() {
  try {
    using namespace coreai_ep;
    Graph graph;
    graph.inputs = {"x", "w"};
    graph.outputs = {"y"};
    graph.values = {{"x", {{2, 1, 3}}}, {"w", {{4, 3}}}, {"y", {{2, 4, 3}}}};
    graph.nodes = {{"Add", "", 14, {"x", "w"}, {"y"}}};
    auto ir = native_aicode(graph);
    require(ir.find("primitive.reshape_v2") != std::string::npos, "rank padding is missing");
    require(ir.find("primitive.broadcast_in_dims_v1") != std::string::npos,
            "dimension expansion is missing");
    const auto root =
        std::filesystem::temp_directory_path() / ("coreai-native-test-" + std::to_string(getpid()));
    std::filesystem::create_directories(root);

    struct Cleanup {
      std::filesystem::path path;

      ~Cleanup() { std::filesystem::remove_all(path); }
    } cleanup{root};

    save_native_asset(graph, root / "a.aimodel");
    save_native_asset(graph, root / "b.aimodel");
    require(directory_hash(root / "a.aimodel") == directory_hash(root / "b.aimodel"),
            "native output is nondeterministic");
    const auto digest = directory_hash(root / "a.aimodel");
    rejects([&] { save_native_asset(graph, root / "a.aimodel"); });
    require(directory_hash(root / "a.aimodel") == digest, "existing asset was modified");
    rejects([&] { save_native_asset(graph, root / "wrong-extension"); });

    Graph probability;
    probability.inputs = {"x"};
    probability.outputs = {"y"};
    probability.values = {{"x", {{2, 4}}}, {"y", {{2, 4}}}};
    probability.nodes = {{"Softmax", "", 13, {"x"}, {"y"}, {{"axis", -1}}}};
    NativeSerializationOptions registered;
    registered.registered_softmax = true;
    save_native_asset(probability, root / "softmax-primitive.aimodel");
    save_native_asset(probability, root / "softmax-registered.aimodel", registered);
    require(directory_hash(root / "softmax-primitive.aimodel") !=
                directory_hash(root / "softmax-registered.aimodel"),
            "different lowering variants share an artifact digest");
    require(native_compiler_identity() != native_compiler_identity(registered),
            "different lowering variants share a compiler identity");

    NativeSerializationOptions blocked;
    blocked.blocked_accumulation = true;
    Graph projection;
    projection.inputs = {"x", "bias"};
    projection.outputs = {"y"};
    projection.values = {{"x", {{2, 257}}},
                         {"w", {{3, 257}, 1, true, false, std::vector<uint8_t>(3 * 257 * 4)}},
                         {"bias", {{3}}},
                         {"y", {{2, 3}}}};
    projection.nodes = {{"Gemm", "", 13, {"x", "w", "bias"}, {"y"}, {{"transB", 1}}}};
    const auto blocked_ir = native_aicode(projection, blocked);
    const std::string dot = "\"aicode.primitive.batch_matmul_v1\"";
    require(blocked_ir.find(dot) != blocked_ir.rfind(dot),
            "Gemm lost the trailing inner dimension");
    require(native_compiler_identity(blocked) != native_compiler_identity(),
            "blocked accumulation identity");
    projection.nodes.front().attributes["alpha"] = 0.5f;
    require(native_aicode(projection, blocked) == native_aicode(projection),
            "scaled Gemm must preserve alpha");

    Graph patch;
    patch.inputs = {"x"};
    patch.outputs = {"y"};
    patch.values = {
        {"x", {{1, 3, 14, 28}}},
        {"w", {{2, 3, 14, 14}, 1, true, false, std::vector<uint8_t>(2 * 3 * 14 * 14 * 4)}},
        {"y", {{1, 2, 1, 2}}}};
    patch.nodes = {{"Conv", "", 11, {"x", "w"}, {"y"}, {{"strides", {14, 14}}}}};
    const auto patch_ir = native_aicode(patch, blocked);
    require(patch_ir.find(dot) != patch_ir.rfind(dot), "patch embedding lost a partial product");
    patch.nodes.front().attributes["strides"] = {14, 7};
    patch.values.at("y").shape = {1, 2, 1, 3};
    require(native_aicode(patch, blocked) == native_aicode(patch),
            "overlapping patches need ordinary Conv");

    Graph attention;
    attention.inputs = {"scores", "values"};
    attention.outputs = {"y"};
    attention.values = {
        {"scores", {{2, 1, 5, 513}}}, {"values", {{3, 513, 4}}}, {"y", {{2, 3, 5, 4}}}};
    attention.nodes = {{"MatMul", "", 13, {"scores", "values"}, {"y"}}};
    save_native_asset(attention, root / "batched-matmul.aimodel", blocked);
    const auto attention_ir = native_aicode(attention, blocked);
    require(attention_ir.find(dot) != attention_ir.rfind(dot),
            "batched MatMul lost its blocked reduction");

    NativeSerializationOptions welford;
    welford.welford_layer_norm = true;
    Graph norm;
    norm.inputs = {"x", "scale", "bias"};
    norm.outputs = {"y"};
    norm.values = {{"x", {{2, 3, 4}}}, {"scale", {{3, 4}}}, {"bias", {{3, 4}}}, {"y", {{2, 3, 4}}}};
    norm.values["intermediate"] = norm.values.at("x");
    norm.nodes = {
        {"LayerNormalization", "", 17, {"x", "scale", "bias"}, {"intermediate"}, {{"axis", 1}}},
        {"LayerNormalization", "", 17, {"intermediate", "scale", "bias"}, {"y"}, {{"axis", 1}}}};
    save_native_asset(norm, root / "norm-welford.aimodel", welford);
    require(native_compiler_identity(welford) != native_compiler_identity(), "Welford identity");
    for (auto width : {33, 1025}) {
      norm.values["x"].shape = norm.values["intermediate"].shape =
          norm.values["y"].shape = {2, width};
      norm.values["scale"].shape = norm.values["bias"].shape = {width};
      const auto ordered = native_aicode(norm, welford);
      if (width == 33) {
        require(ordered.find("aicode.dataflow.invoke_v1") != std::string::npos,
                "missing ordered updates");
        save_native_asset(norm, root / "norm-tail.aimodel", welford);
      } else {
        require(ordered == native_aicode(norm),
                "wide LayerNormalization must keep centered reduction");
      }
    }

    graph.values.at("x").shape = {int64_t(INT32_MAX) + 1, 1, 3};
    graph.values.at("y").shape = {int64_t(INT32_MAX) + 1, 4, 3};
    rejects([&] { save_native_asset(graph, root / "oversized.aimodel"); });
    require(!std::filesystem::exists(root / "oversized.aimodel"),
            "rejected graph published an asset");
    std::cout
        << "PASS: native serialization determinism, no overwrite, broadcast and dimension limits\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
