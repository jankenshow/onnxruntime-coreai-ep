#include "coreai_ep/native_serializer.h"
#include <iostream>
#include <unistd.h>

void require(bool condition, const char* message) { if (!condition) throw std::runtime_error(message); }
template<class F> void rejects(F&& f) {
  try { f(); } catch (const std::exception&) { return; }
  throw std::runtime_error("unsupported native serialization was accepted");
}
int main() {
  try {
    using namespace coreai_ep;
    Graph graph;
    graph.inputs = {"x", "w"}; graph.outputs = {"y"};
    graph.values = {{"x", {{2, 1, 3}}}, {"w", {{4, 3}}}, {"y", {{2, 4, 3}}}};
    graph.nodes = {{"Add", "", 14, {"x", "w"}, {"y"}}};
    auto ir = native_aicode(graph);
    require(ir.find("primitive.reshape_v2") != std::string::npos, "rank padding is missing");
    require(ir.find("primitive.broadcast_in_dims_v1") != std::string::npos, "dimension expansion is missing");
    const auto root = std::filesystem::temp_directory_path() / ("coreai-native-test-" + std::to_string(getpid()));
    std::filesystem::create_directories(root);
    struct Cleanup { std::filesystem::path path; ~Cleanup() { std::filesystem::remove_all(path); } } cleanup{root};
    save_native_asset(graph, root / "a.aimodel");
    save_native_asset(graph, root / "b.aimodel");
    require(directory_hash(root / "a.aimodel") == directory_hash(root / "b.aimodel"), "native output is nondeterministic");
    const auto digest = directory_hash(root / "a.aimodel");
    rejects([&] { save_native_asset(graph, root / "a.aimodel"); });
    require(directory_hash(root / "a.aimodel") == digest, "existing asset was modified");
    rejects([&] { save_native_asset(graph, root / "wrong-extension"); });
    Graph probability;probability.inputs={"x"};probability.outputs={"y"};
    probability.values={{"x",{{2,4}}},{"y",{{2,4}}}};
    probability.nodes={{"Softmax","",13,{"x"},{"y"},{{"axis",-1}}}};
    NativeSerializationOptions registered;registered.registered_softmax=true;
    save_native_asset(probability,root/"softmax-primitive.aimodel");
    save_native_asset(probability,root/"softmax-registered.aimodel",registered);
    require(directory_hash(root/"softmax-primitive.aimodel")!=directory_hash(root/"softmax-registered.aimodel"),"different lowering variants share an artifact digest");
    require(native_compiler_identity()!=native_compiler_identity(registered),"different lowering variants share a compiler identity");
    graph.values.at("x").shape = {int64_t(INT32_MAX) + 1, 1, 3};
    graph.values.at("y").shape = {int64_t(INT32_MAX) + 1, 4, 3};
    rejects([&] { save_native_asset(graph, root / "oversized.aimodel"); });
    require(!std::filesystem::exists(root / "oversized.aimodel"), "rejected graph published an asset");
    std::cout << "PASS: native serialization determinism, no overwrite, broadcast and dimension limits\n";
    return 0;
  } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
