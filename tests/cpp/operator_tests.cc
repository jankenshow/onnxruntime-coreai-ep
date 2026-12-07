#include "coreai_ep/graph.h"
#include <cstring>
#include <iostream>
#include <stdexcept>
using namespace coreai_ep;

void require(bool ok) {
  if (!ok) {
    throw std::runtime_error("operator contract failed");
  }
}

template <class F> void rejects(F f) {
  try {
    f();
  } catch (const std::exception&) {
    return;
  }
  throw std::runtime_error("invalid operator accepted");
}

Value ints(Shape shape, std::vector<int64_t> data) {
  Value v{shape, 7, true};
  v.data.resize(data.size() * 8);
  std::memcpy(v.data.data(), data.data(), v.data.size());
  return v;
}

int main() {
  try {
    std::map<std::string, Value> v{
        {"a", {{2, 1, 3, 4}}}, {"b", {{5, 4, 6}}}, {"s", ints({3}, {0, -1, 2})}};
    Node n{"MatMul", "", 13, {"a", "b"}, {"y"}};
    require(infer_node_shape(n, v) == Shape({2, 5, 3, 6}));
    v["b"].shape = {5, 7, 6};
    rejects([&] { infer_node_shape(n, v); });
    v["b"].shape = {4};
    rejects([&] { infer_node_shape(n, v); });

    n = {"Reshape", "", 14, {"a", "s"}, {"y"}};
    require(infer_node_shape(n, v) == Shape({2, 6, 2}));
    v["s"] = ints({2}, {-1, -1});
    rejects([&] { infer_node_shape(n, v); });
    v["s"] = ints({2}, {5, 5});
    rejects([&] { infer_node_shape(n, v); });
    v["s"] = ints({2}, {2, 12});
    n.attributes = {{"allowzero", 1}};
    rejects([&] { infer_node_shape(n, v); });

    n = {"Transpose", "", 13, {"a"}, {"y"}, {{"perm", {0, 2, 1, 3}}}};
    require(infer_node_shape(n, v) == Shape({2, 3, 1, 4}));
    n.attributes["perm"] = {0, 0, 2, 3};
    rejects([&] { infer_node_shape(n, v); });

    n = {"Softmax", "", 13, {"a"}, {"y"}, {{"axis", -1}}};
    require(infer_node_shape(n, v) == v["a"].shape);
    n.attributes["axis"] = 4;
    rejects([&] { infer_node_shape(n, v); });

    n = {"ReduceMean", "", 13, {"a"}, {"y"}, {{"axes", {-1, 1}}, {"keepdims", 0}}};
    require(infer_node_shape(n, v) == Shape({2, 3}));
    n.attributes["axes"] = {-1, 3};
    rejects([&] { infer_node_shape(n, v); });

    v["scale"] = {{4}};
    v["bias"] = {{4}};
    n = {"LayerNormalization", "", 17, {"a", "scale", "bias"}, {"y"}, {{"epsilon", 1e-5}}};
    require(infer_node_shape(n, v) == v["a"].shape);
    n.attributes["epsilon"] = -1;
    rejects([&] { infer_node_shape(n, v); });

    n = {"Gather", "", 13, {"a", "s"}, {"y"}, {{"axis", -1}}};
    v["s"] = ints({}, {-1});
    require(infer_node_shape(n, v) == Shape({2, 1, 3}));
    v["s"] = ints({}, {4});
    rejects([&] { infer_node_shape(n, v); });

    v["a"].shape = {1, 3, 16, 16};
    v["b"].shape = {8, 3, 4, 4};
    n = {"Conv", "", 11, {"a", "b"}, {"y"}, {{"strides", {4, 4}}}};
    require(infer_node_shape(n, v) == Shape({1, 8, 4, 4}));
    n.attributes["pads"] = {1, 1, 1, 1};
    require(infer_node_shape(n, v) == Shape({1, 8, 4, 4}));
    n.attributes["pads"] = {-1, 0, 0, 0};
    rejects([&] { infer_node_shape(n, v); });

    v["a"].shape = {2, 3};
    v["b"].shape = {4, 3};
    v["bias"].shape = {4};
    n = {"Gemm", "", 13, {"a", "b", "bias"}, {"y"}, {{"transB", 1}}};
    require(infer_node_shape(n, v) == Shape({2, 4}));
    n.attributes["transB"] = 2;
    rejects([&] { infer_node_shape(n, v); });

    Graph g;
    g.inputs = {"a"};
    g.outputs = {"y"};
    g.values = {{"a", {{2, 3}}}, {"y", {{2, 1}}}};
    g.nodes = {{"ReduceMean", "", 13, {"a"}, {"y"}, {{"axes", {-1}}}}};
    g.validate();
    auto explicit_default = g;
    explicit_default.nodes[0].attributes["keepdims"] = 1;
    require(g.fingerprint() == explicit_default.fingerprint());
    require(g.catalog_fingerprint() == explicit_default.catalog_fingerprint());
    explicit_default.nodes[0].attributes["keepdims"] = 0;
    explicit_default.values["y"].shape = {2};
    explicit_default.validate();
    require(g.catalog_fingerprint() != explicit_default.catalog_fingerprint());
    g.values["a"].dtype = 7;
    rejects([&] { g.validate(); });

    v["a"].shape = {2, 6};
    v["s"] = ints({2}, {2, 4});
    n = {"Split", "", 13, {"a", "s"}, {"one", "two"}, {{"axis", -1}}};
    require(infer_node_shapes(n, v) == std::vector<Shape>({{2, 2}, {2, 4}}));
    v["s"] = ints({2}, {2, 5});
    rejects([&] { infer_node_shapes(n, v); });

    v["a"].shape = {2, 1, 3};
    v["s"] = ints({1}, {1});
    n = {"Squeeze", "", 13, {"a", "s"}, {"y"}};
    require(infer_node_shape(n, v) == Shape({2, 3}));
    v["s"] = ints({1}, {0});
    rejects([&] { infer_node_shape(n, v); });
    v["s"] = ints({1}, {-1});
    n.op = "Unsqueeze";
    require(infer_node_shape(n, v) == Shape({2, 1, 3, 1}));

    v["starts"] = ints({1}, {-3});
    v["ends"] = ints({1}, {INT64_MAX});
    v["axes"] = ints({1}, {-1});
    v["steps"] = ints({1}, {2});
    v["a"].shape = {2, 4};
    n = {"Slice", "", 13, {"a", "starts", "ends", "axes", "steps"}, {"y"}};
    require(infer_node_shape(n, v) == Shape({2, 2}));
    v["steps"] = ints({1}, {0});
    rejects([&] { infer_node_shape(n, v); });

    v["a"].shape = {1, 2, 4, 4};
    v["s"] = ints({8}, {0, 0, 1, 2, 0, 0, 1, 2});
    n = {"Pad", "", 13, {"a", "s", ""}, {"y"}};
    require(infer_node_shape(n, v) == Shape({1, 2, 6, 8}));
    n.attributes["mode"] = "reflect";
    rejects([&] { infer_node_shape(n, v); });

    v["b"].shape = {2, 3, 2, 2};
    n = {"ConvTranspose", "", 11, {"a", "b"}, {"y"}, {{"strides", {2, 2}}}};
    require(infer_node_shape(n, v) == Shape({1, 3, 8, 8}));
    n.attributes["output_padding"] = {1, 0};
    rejects([&] { infer_node_shape(n, v); });

    n = {"MaxPool", "", 12, {"a"}, {"y"}, {{"kernel_shape", {2, 2}}, {"strides", {2, 2}}}};
    require(infer_node_shape(n, v) == Shape({1, 2, 2, 2}));
    n.attributes["ceil_mode"] = 1;
    rejects([&] { infer_node_shape(n, v); });

    n = {"Cast", "", 13, {"a"}, {"y"}, {{"to", 10}}};
    rejects([&] { infer_node_shape(n, v); });
    std::cout
        << "PASS: transformer shape, schema, metadata, attribute and canonical-default contracts\n";
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
