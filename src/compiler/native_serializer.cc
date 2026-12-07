#include "coreai_ep/native_serializer.h"
#include "mlir/Bytecode/BytecodeImplementation.h"
#include "mlir/Bytecode/BytecodeWriter.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/raw_ostream.h"
#include <algorithm>
#include <bit>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <unistd.h>

namespace coreai_ep {
namespace {
class NativeLocation final
    : public mlir::Attribute::AttrBase<NativeLocation, mlir::LocationAttr, mlir::AttributeStorage,
                                       mlir::AttributeTrait::IsLocation> {
public:
  using Base::Base;
  static constexpr llvm::StringLiteral name = "aicode.debuginfo.location_v1";

  static NativeLocation get(mlir::MLIRContext* context) { return Base::get(context); }
};

class AICodeEncodingVersion final : public mlir::BytecodeDialectInterface {
public:
  explicit AICodeEncodingVersion(mlir::Dialect* dialect) : BytecodeDialectInterface(dialect) {}

  void writeVersion(mlir::DialectBytecodeWriter& writer) const override { writer.writeVarInt(2); }
};

class AICodeSerializationDialect final : public mlir::Dialect {
public:
  static llvm::StringRef getDialectNamespace() { return "aicode"; }

  explicit AICodeSerializationDialect(mlir::MLIRContext* context)
      : Dialect("aicode", context, mlir::TypeID::get<AICodeSerializationDialect>()) {
    allowUnknownOperations();
    allowUnknownTypes();
    addInterfaces<AICodeEncodingVersion>();
    addAttributes<NativeLocation>();
  }

  void printAttribute(mlir::Attribute, mlir::DialectAsmPrinter& printer) const override {
    printer
        << "debuginfo.location_v1<src = <file = <filename = \"native-aicode.mlir\", directory = "
           "\"\", "
           "sha256Sum = \"\">, startLine = 0, startColumn = 0, endLine = 0, endColumn = 0>, "
           "scope = #aicode.debuginfo.compile_unit_v1<sourceLanguage = \"DW_LANG_C_plus_plus\", "
           "file = <filename = \"native-aicode.mlir\", directory = \"\", sha256Sum = \"\">, "
           "producer = \"onnx-coreai-ep\", optimized = false, flags = \"\">>";
  }
};

std::string quote(const std::string& text) {
  constexpr char digits[] = "0123456789ABCDEF";
  std::string result = "\"";
  for (unsigned char c : text) {
    if (c < 32 || c > 126 || c == '\\' || c == '"') {
      result += '\\';
      result += digits[c >> 4];
      result += digits[c & 15];
    } else {
      result += static_cast<char>(c);
    }
  }
  return result + '"';
}

std::string base64(const std::vector<uint8_t>& bytes) {
  constexpr char alphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string result;
  for (size_t i = 0; i < bytes.size(); i += 3) {
    const uint32_t word = (uint32_t(bytes[i]) << 16) |
                          (i + 1 < bytes.size() ? uint32_t(bytes[i + 1]) << 8 : 0) |
                          (i + 2 < bytes.size() ? uint32_t(bytes[i + 2]) : 0);
    result += alphabet[(word >> 18) & 63];
    result += alphabet[(word >> 12) & 63];
    result += i + 1 < bytes.size() ? alphabet[(word >> 6) & 63] : '=';
    result += i + 2 < bytes.size() ? alphabet[word & 63] : '=';
  }
  return result;
}

std::string type(const Shape& shape, const std::string& scalar = "float32_v1") {
  std::string result = "!aicode.tensor_v1<";
  if (!shape.empty()) {
    result += '[';
    for (size_t i = 0; i < shape.size(); ++i) {
      if (i) {
        result += ", ";
      }
      result += std::to_string(shape[i]);
    }
    result += "] : ";
  }
  return result + "!aicode." + scalar + '>';
}

std::string names_attribute(const std::vector<std::string>& names) {
  if (names.empty()) {
    return "#aicode.serialization.array<>";
  }
  std::string result = "#aicode.serialization.array<[";
  for (size_t i = 0; i < names.size(); ++i) {
    if (i) {
      result += ", ";
    }
    result += "#aicode.serialization.array<[#aicode.serialization.opaque<\"aicode.name\" = ["
              "#aicode.serialization.string<" +
              quote(names[i]) + ">]>]>";
  }
  return result + "]>";
}

struct Ref {
  std::string id, type;
  Shape shape;
};

class Emitter {
public:
  explicit Emitter(const Graph& graph, NativeSerializationOptions options)
      : graph(graph), options(options) {}

  std::string emit() {
    validate_native_graph(graph);
    std::ostringstream output;
    output << "    \"aicode.dataflow.graph_v1\"() ({\n    ^bb0(";
    for (size_t i = 0; i < graph.inputs.size(); ++i) {
      if (i) {
        output << ", ";
      }
      const auto& name = graph.inputs[i];
      Ref arg{"%arg" + std::to_string(i), type(graph.values.at(name).shape),
              graph.values.at(name).shape};
      values.emplace(name, arg);
      output << arg.id << ": " << arg.type;
    }
    output << "):\n";

    for (const auto& [name, value] : graph.values) {
      if (value.constant && value.dtype == 1) {
        values.emplace(name, constant(value.shape, "float32_v1", value.data));
      }
    }

    for (const auto& node : graph.nodes) {
      if (node.op == "Split") {
        auto input = values.at(node.inputs[0]);
        auto axis = normalize_axis(node.attributes.value("axis", int64_t(0)), input.shape.size());
        int64_t offset = 0;
        for (const auto& name : node.outputs) {
          const auto& shape = graph.values.at(name).shape;
          Shape starts(input.shape.size(), 0), ends = input.shape, steps(input.shape.size(), 1);
          starts[axis] = offset;
          ends[axis] = offset + shape[axis];
          offset = ends[axis];
          values.emplace(name, slice(input, starts, ends, steps, shape));
        }
        continue;
      }

      const auto& shape = graph.values.at(node.outputs[0]).shape;
      auto a = values.at(node.inputs[0]);
      Ref result;
      const auto& op = node.op;
      auto axis = [&](int64_t fallback) {
        return normalize_axis(node.attributes.value("axis", fallback), a.shape.size());
      };
      const std::map<std::string, std::string> binary{
          {"Add", "add"}, {"Sub", "sub"}, {"Mul", "mul"}, {"Div", "divide"}, {"Pow", "pow"}};

      if (op == "Gemm") {
        auto b = values.at(node.inputs[1]);
        auto transpose = [&](Ref v) {
          return operation("primitive.transpose_v1", {v, integers({1, 0}, "uint32_v1")},
                           {v.shape[1], v.shape[0]});
        };
        if (node.attributes.value("transA", 0)) {
          a = transpose(a);
        }
        if (node.attributes.value("transB", 0)) {
          b = transpose(b);
        }

        if (options.blocked_accumulation && graph.values.at(node.inputs[1]).constant &&
            a.shape[1] > 256 && node.attributes.value("alpha", 1.0f) == 1.0f &&
            node.attributes.value("beta", 1.0f) == 1.0f) {
          std::optional<Ref> bias;
          if (node.inputs.size() == 3) {
            bias = broadcast(values.at(node.inputs[2]), shape);
          }
          values.emplace(node.outputs[0], blocked_product(a, b, 256, bias));
          continue;
        }

        result = operation("primitive.batch_matmul_v1", {a, b}, shape);
        if (node.attributes.value("alpha", 1.0f) != 1) {
          result = operation(
              "primitive.mul_v1",
              {result, broadcast(scalar(node.attributes.value("alpha", 1.0f)), shape)}, shape);
        }
        if (node.inputs.size() == 3) {
          auto bias = broadcast(values.at(node.inputs[2]), shape);
          if (node.attributes.value("beta", 1.0f) != 1) {
            bias = operation("primitive.mul_v1",
                             {bias, broadcast(scalar(node.attributes.value("beta", 1.0f)), shape)},
                             shape);
          }
          result = operation("primitive.add_v1", {result, bias}, shape);
        }
      } else if (op == "MatMul") {
        auto b = values.at(node.inputs[1]);
        Shape left(shape.begin(), shape.end() - 2), right = left;
        left.insert(left.end(), {a.shape[a.shape.size() - 2], a.shape.back()});
        right.insert(right.end(), {b.shape[b.shape.size() - 2], b.shape.back()});
        auto lhs = broadcast(a, left), rhs = broadcast(b, right);
        result = options.blocked_accumulation && left.back() > 256
                     ? blocked_product(lhs, rhs, 256)
                     : operation("primitive.batch_matmul_v1", {lhs, rhs}, shape);
      } else if (binary.contains(op)) {
        result =
            operation("primitive." + binary.at(op) + "_v1",
                      {broadcast(a, shape), broadcast(values.at(node.inputs[1]), shape)}, shape);
      } else if (op == "Relu") {
        result = operation("primitive.maximum_v1", {a, broadcast(scalar(0), shape)}, shape);
      } else if (op == "Identity" || op == "Cast") {
        result = a;
      } else if (op == "Neg") {
        result = operation("primitive.mul_v1", {a, broadcast(scalar(-1), shape)}, shape);
      } else if (op == "Slice") {
        auto info = static_slice(node, graph.values);
        result = slice(a, info.starts, info.ends, info.steps, shape);
      } else if (op == "Pad") {
        auto pads = constant_integers(graph.values.at(node.inputs[1]));
        auto value = node.inputs.size() > 2 && !node.inputs[2].empty() ? values.at(node.inputs[2])
                                                                       : scalar(0);
        result = pad(a, pads, value);
      } else if (op == "Erf" || op == "Sqrt" || op == "Tanh") {
        const auto name = op == "Erf" ? "erf" : op == "Sqrt" ? "sqrt" : "tanh";
        result = operation(std::string("primitive.") + name + "_v1", {a}, shape);
      } else if (op == "Transpose") {
        Shape perm(a.shape.size());
        std::iota(perm.rbegin(), perm.rend(), 0);
        perm = node.attributes.value("perm", perm);
        result = operation("primitive.transpose_v1",
                           {a, integers({perm.begin(), perm.end()}, "uint32_v1")}, shape);
      } else if (op == "Reshape" || op == "Flatten" || op == "Squeeze" || op == "Unsqueeze") {
        result = reshape(a, shape);
      } else if (op == "Expand") {
        result = broadcast(a, shape);
      } else if (op == "Concat") {
        std::vector<Ref> operands{integer(static_cast<int32_t>(axis(0)), "sint32_v1")};
        for (const auto& name : node.inputs) {
          operands.push_back(values.at(name));
        }
        result = operation("primitive.concat_v1", operands, shape);
      } else if (op == "Gather") {
        auto dim = axis(0);
        auto index = constant_integers(graph.values.at(node.inputs[1]))[0];
        if (index < 0) {
          index += a.shape[dim];
        }
        Shape starts(a.shape.size(), 0), ends = a.shape, strides(a.shape.size(), 1),
                                         sliced = a.shape;
        starts[dim] = index;
        ends[dim] = index + 1;
        sliced[dim] = 1;
        auto slice = operation("primitive.slice_v1",
                               {a, integers({starts.begin(), starts.end()}, "sint32_v1"),
                                integers({ends.begin(), ends.end()}, "sint32_v1"),
                                integers({strides.begin(), strides.end()}, "sint32_v1")},
                               sliced);
        result = reshape(slice, shape);
      } else if (op == "ReduceMean") {
        Shape axes(a.shape.size());
        std::iota(axes.begin(), axes.end(), 0);
        axes = node.attributes.value("axes", axes);
        if (axes.empty()) {
          axes.resize(a.shape.size());
          std::iota(axes.begin(), axes.end(), 0);
        }
        for (auto& dim : axes) {
          dim = normalize_axis(dim, a.shape.size());
        }
        result = reshape(mean(a, axes), shape);
      } else if (op == "Softmax") {
        if (options.registered_softmax) {
          values.emplace(node.outputs[0], softmax(a, axis(-1)));
          continue;
        }

        Shape axes{axis(-1)};
        auto maximum = reduce(a, axes, "maximum", -std::numeric_limits<float>::infinity());
        auto shifted = operation("primitive.sub_v1", {a, broadcast(maximum, a.shape)}, a.shape);
        auto exps = operation("primitive.exp_v1", {shifted}, a.shape);
        auto sum = reduce(exps, axes, "add", 0);
        result = operation("primitive.divide_v1", {exps, broadcast(sum, a.shape)}, shape);
      } else if (op == "LayerNormalization") {
        Shape axes;
        for (size_t i = axis(-1); i < a.shape.size(); ++i) {
          axes.push_back(i);
        }
        if (options.welford_layer_norm) {
          const size_t rows = element_count(Shape(a.shape.begin(), a.shape.begin() + axes.front()));
          const size_t width = element_count(Shape(a.shape.begin() + axes.front(), a.shape.end()));
          if (rows <= INT32_MAX && width <= 1024) {
            result = invoke_welford(a, values.at(node.inputs[1]), values.at(node.inputs[2]),
                                    node.attributes.value("epsilon", 1e-5f), rows, width);
            values.emplace(node.outputs[0], result);
            continue;
          }
        }

        auto centered =
            operation("primitive.sub_v1", {a, broadcast(mean(a, axes), a.shape)}, a.shape);
        auto squares = operation("primitive.mul_v1", {centered, centered}, a.shape);
        auto variance = mean(squares, axes);
        auto eps = broadcast(scalar(node.attributes.value("epsilon", 1e-5f)), variance.shape);
        auto denominator = operation(
            "primitive.sqrt_v1", {operation("primitive.add_v1", {variance, eps}, variance.shape)},
            variance.shape);
        auto norm =
            operation("primitive.divide_v1", {centered, broadcast(denominator, a.shape)}, a.shape);
        auto scaled = operation("primitive.mul_v1",
                                {norm, broadcast(values.at(node.inputs[1]), a.shape)}, a.shape);
        result = operation("primitive.add_v1",
                           {scaled, broadcast(values.at(node.inputs[2]), a.shape)}, shape);
      } else if (op == "ConvTranspose" || op == "MaxPool") {
        Shape strides = node.attributes.value("strides", Shape{1, 1}),
              dilations = node.attributes.value("dilations", Shape{1, 1});
        if (op == "ConvTranspose") {
          auto zero = integers({0, 0}, "uint32_v1");
          result = operation("primitive.conv_transpose2d_v1",
                             {a, values.at(node.inputs[1]),
                              integers({strides.begin(), strides.end()}, "uint32_v1"), zero,
                              integers({dilations.begin(), dilations.end()}, "uint32_v1"), zero,
                              integer(1, "uint32_v1")},
                             shape);
          if (node.inputs.size() == 3) {
            auto bias = reshape(values.at(node.inputs[2]), {1, shape[1], 1, 1});
            result = operation("primitive.add_v1", {result, broadcast(bias, shape)}, shape);
          }
        } else {
          auto kernel = node.attributes.at("kernel_shape").get<Shape>();
          result = operation("primitive.max_pool_2d_v1",
                             {a, integers({kernel.begin(), kernel.end()}, "uint32_v1"),
                              integers({strides.begin(), strides.end()}, "uint32_v1"),
                              integers({dilations.begin(), dilations.end()}, "uint32_v1"),
                              constant({}, "bool_v1", {0})},
                             shape);
        }
      } else if (op == "Conv") {
        Shape strides = node.attributes.value("strides", Shape{1, 1}),
              dilations = node.attributes.value("dilations", Shape{1, 1});
        auto pads = node.attributes.value("pads", Shape{0, 0, 0, 0});
        auto weights = values.at(node.inputs[1]);
        const auto& w = weights.shape;
        if (options.blocked_accumulation && graph.values.at(node.inputs[1]).constant &&
            a.shape[0] == 1 && strides == Shape{w[2], w[3]} && dilations == Shape{1, 1} &&
            pads == Shape{0, 0, 0, 0} && a.shape[2] % w[2] == 0 && a.shape[3] % w[3] == 0 &&
            w[1] <= INT32_MAX / w[2] / w[3] && shape[2] <= INT32_MAX / shape[3]) {
          const auto k = w[1] * w[2] * w[3], positions = shape[2] * shape[3];
          auto grid = reshape(a, {w[1], shape[2], w[2], shape[3], w[3]});
          auto patches =
              operation("primitive.transpose_v1", {grid, integers({0, 2, 4, 1, 3}, "uint32_v1")},
                        {w[1], w[2], w[3], shape[2], shape[3]});
          result = reshape(
              blocked_product(reshape(weights, {w[0], k}), reshape(patches, {k, positions}), 128),
              shape);
        } else {
          a = pad(a, {0, 0, pads[0], pads[1], 0, 0, pads[2], pads[3]}, scalar(0));
          result = operation("primitive.conv2d_v1",
                             {a, weights, integers({strides.begin(), strides.end()}, "uint32_v1"),
                              integers({dilations.begin(), dilations.end()}, "uint32_v1"),
                              integer(1, "uint32_v1")},
                             shape);
        }
        if (node.inputs.size() == 3) {
          auto bias = reshape(values.at(node.inputs[2]), {1, shape[1], 1, 1});
          result = operation("primitive.add_v1", {result, broadcast(bias, shape)}, shape);
        }
      } else {
        throw std::runtime_error("native lowering missing for " + op);
      }

      values.emplace(node.outputs[0], result);
    }

    body << "      \"aicode.dataflow.output_v1\"(";
    for (size_t i = 0; i < graph.outputs.size(); ++i) {
      if (i) {
        body << ", ";
      }
      body << values.at(graph.outputs[i]).id;
    }
    body << ") : (";
    for (size_t i = 0; i < graph.outputs.size(); ++i) {
      if (i) {
        body << ", ";
      }
      body << values.at(graph.outputs[i]).type;
    }
    body << ") -> ()\n";
    output << body.str();

    // Use legacy inherent-attribute dictionaries, rather than native property
    // records for unregistered operations. The Apple reader restores properties
    // through its registered dialect; generic property bytecode is incompatible.
    output << "    }) {argAttrs = " << names_attribute(graph.inputs)
           << ", externalize = #aicode.serialization.integer<(1bit unsigned) 0>"
              ", functionType = #aicode.serialization.type<!aicode.function_v1<(";
    if (!graph.inputs.empty()) {
      output << "operands";
    }
    for (size_t i = 0; i < graph.inputs.size(); ++i) {
      output << (i ? ", " : " ") << type(graph.values.at(graph.inputs[i]).shape);
    }
    output << ") -> (results";
    for (size_t i = 0; i < graph.outputs.size(); ++i) {
      output << (i ? ", " : " ") << type(graph.values.at(graph.outputs[i]).shape);
    }
    output
        << ")>>, isPrivate = #aicode.serialization.integer<(1bit unsigned) 0>"
           ", name = #aicode.serialization.string<\"main\">"
           ", noInline = #aicode.serialization.integer<(1bit unsigned) 0>"
           ", paramDecls = #aicode.serialization.array<>, resAttrs = "
        << names_attribute(graph.outputs)
        << "} : () -> ()\n"
           "  }) {version = #aicode.serialization.integer<(32bit unsigned) 20260204>} : () -> ()\n"
           "}) : () -> ()\n";
    return "\"builtin.module\"() ({\n  \"aicode.serialization.asset\"() ({\n" + helpers.str() +
           output.str();
  }

private:
  const Graph& graph;
  NativeSerializationOptions options;
  size_t next = 0;
  std::map<std::string, Ref> values;
  std::ostringstream body, helpers;

  Ref constant(const Shape& shape, const std::string& scalar, const std::vector<uint8_t>& bytes,
               bool splat = false) {
    Ref result{"%t" + std::to_string(next++), type(shape, scalar), shape};
    body << "      " << result.id
         << " = \"aicode.primitive.constant_v1\"() {value = "
            "#aicode.serialization.dense_elements<[splat = "
         << (splat ? "true" : "false") << "] \"" << base64(bytes) << "\">} : () -> " << result.type
         << '\n';
    return result;
  }

  Ref integers(const std::vector<int32_t>& integers, const std::string& scalar) {
    std::vector<uint8_t> bytes(integers.size() * 4);
    std::memcpy(bytes.data(), integers.data(), bytes.size());
    return constant({static_cast<int64_t>(integers.size())}, scalar, bytes);
  }

  Ref operation(const std::string& name, const std::vector<Ref>& inputs, const Shape& shape,
                const std::string& attrs = "", const std::string& scalar_type = "float32_v1") {
    Ref result{"%t" + std::to_string(next++), type(shape, scalar_type), shape};
    body << "      " << result.id << " = \"aicode." << name << "\"(";
    for (size_t i = 0; i < inputs.size(); ++i) {
      if (i) {
        body << ", ";
      }
      body << inputs[i].id;
    }

    body << ")" << attrs << " : (";
    for (size_t i = 0; i < inputs.size(); ++i) {
      if (i) {
        body << ", ";
      }
      body << inputs[i].type;
    }
    body << ") -> " << result.type << '\n';
    return result;
  }

  Ref slice(Ref input, const Shape& starts, const Shape& ends, const Shape& steps,
            const Shape& shape) {
    return operation("primitive.slice_v1",
                     {input, integers({starts.begin(), starts.end()}, "sint32_v1"),
                      integers({ends.begin(), ends.end()}, "sint32_v1"),
                      integers({steps.begin(), steps.end()}, "sint32_v1")},
                     shape);
  }

  // Bound the length of each FP32 dot product, then accumulate the partial products in order.
  Ref blocked_product(Ref left, Ref right, int64_t chunk, std::optional<Ref> sum = {}) {
    const auto rank = left.shape.size(), inner_left = rank - 1, inner_right = rank - 2;
    const auto k = left.shape[inner_left];
    Shape output = left.shape;
    output.back() = right.shape.back();
    const Shape steps(rank, 1);

    for (int64_t first = 0; first < k; first += chunk) {
      const auto last = std::min(first + chunk, k);
      auto section = [&](Ref input, size_t axis) {
        Shape begin(rank, 0), end = input.shape, dims = input.shape;
        begin[axis] = first;
        end[axis] = last;
        dims[axis] = last - first;
        return slice(input, begin, end, steps, dims);
      };
      auto a = section(left, inner_left), b = section(right, inner_right);
      auto partial = operation("primitive.batch_matmul_v1", {a, b}, output);
      sum = sum ? operation("primitive.add_v1", {*sum, partial}, output) : partial;
    }
    return sum.value();
  }

  Ref pad(Ref input, const Shape& pads, Ref value) {
    if (std::all_of(pads.begin(), pads.end(), [](auto x) { return x == 0; })) {
      return input;
    }
    Shape shape = input.shape;
    std::vector<int32_t> interleaved;
    for (size_t i = 0; i < shape.size(); ++i) {
      shape[i] += pads[i] + pads[i + shape.size()];
      interleaved.push_back(pads[i]);
      interleaved.push_back(pads[i + shape.size()]);
    }
    return operation("primitive.pad_v1", {input, integers(interleaved, "uint32_v1"), value}, shape,
                     " {padding_mode = #aicode.padding_mode_v1<constant>}");
  }

  Ref scalar(float value) {
    std::vector<uint8_t> bytes(4);
    std::memcpy(bytes.data(), &value, 4);
    return constant({}, "float32_v1", bytes);
  }

  Ref splat(const Shape& shape, float value) {
    std::vector<uint8_t> bytes(sizeof(value));
    std::memcpy(bytes.data(), &value, sizeof(value));
    return constant(shape, "float32_v1", bytes, true);
  }

  Ref integer(int32_t value, const std::string& scalar) {
    std::vector<uint8_t> bytes(4);
    std::memcpy(bytes.data(), &value, 4);
    return constant({}, scalar, bytes);
  }

  Ref reshape(Ref input, const Shape& target) {
    if (input.shape == target) {
      return input;
    }
    return operation("primitive.reshape_v2",
                     {input, integers({target.begin(), target.end()}, "sint32_v1")}, target);
  }

  Ref reduce(Ref input, const Shape& axes, const std::string& combine, float initial) {
    if (axes.empty()) {
      return input;
    }

    auto axis = integers({axes.begin(), axes.end()}, "sint32_v1");
    Shape shape = input.shape;
    for (auto dim : axes) {
      shape[dim] = 1;
    }
    Ref result{"%t" + std::to_string(next++), type(shape), shape};
    const auto prefix = "%r" + std::to_string(next++);
    const auto x = prefix + "x", ax = prefix + "axis", inner = prefix + "sum", lhs = prefix + "lhs",
               rhs = prefix + "rhs", value = prefix + "value";

    // The SDK importer recognizes the decomposable reduction and reconstructs
    // its registered Core AI operation. Keep the primitive fallback region too,
    // matching Apple's versioned representation (bare reduce is not imported).
    body << "      " << result.id << " = \"aicode.reduce_" << (combine == "add" ? "sum" : "max")
         << "_v1\"(" << input.id << ", " << axis.id << ") ({\n"
         << "      ^bb0(" << x << ": " << input.type << ", " << ax << ": " << axis.type << "):\n";
    auto init = scalar(initial);
    body << "        " << inner << " = \"aicode.primitive.reduce_v1\"(" << x << ", " << ax << ", "
         << init.id << ") ({\n"
         << "        ^bb0(" << lhs << ": " << type({}) << ", " << rhs << ": " << type({}) << "):\n"
         << "          " << value << " = \"aicode.primitive." << combine << "_v1\"(" << lhs << ", "
         << rhs << ") : (" << type({}) << ", " << type({}) << ") -> " << type({}) << "\n"
         << "          \"aicode.dataflow.yield_v1\"(" << value << ") : (" << type({}) << ") -> ()\n"
         << "        }) : (" << input.type << ", " << axis.type << ", " << init.type << ") -> "
         << result.type << "\n"
         << "        \"aicode.dataflow.yield_v1\"(" << inner << ") : (" << result.type
         << ") -> ()\n"
         << "      }) : (" << input.type << ", " << axis.type << ") -> " << result.type << "\n";
    return result;
  }

  Ref mean(Ref input, const Shape& axes) {
    auto sum = reduce(input, axes, "add", 0);
    float count = 1;
    for (auto dim : axes) {
      count *= input.shape[dim];
    }
    return operation("primitive.divide_v1", {sum, broadcast(scalar(count), sum.shape)}, sum.shape);
  }

  // Emit private functions before their callers. SDK 27.2 can reject the same
  // ordered updates expressed as inline while loops during MPSGPURegionFormation.
  template <class Build>
  Ref private_call(const std::string& prefix, const std::vector<Ref>& inputs, Build build_function,
                   std::string* declared = nullptr) {
    const auto name = prefix + std::to_string(next++);
    if (declared) {
      *declared = name;
    }
    std::ostringstream signature, arguments;
    std::vector<std::string> names;
    std::vector<Ref> local;
    for (size_t i = 0; i < inputs.size(); ++i) {
      names.push_back("arg" + std::to_string(i));
      local.push_back({"%" + names.back(), inputs[i].type, inputs[i].shape});
      signature << (i ? ", " : "") << inputs[i].type;
      arguments << (i ? ", " : "") << local.back().id << ": " << inputs[i].type;
    }

    std::ostringstream caller;
    caller.swap(body);
    Ref y = build_function(local);
    helpers << "    \"aicode.dataflow.graph_v1\"() ({\n    ^bb0(" << arguments.str() << "):\n"
            << body.str() << "      \"aicode.dataflow.output_v1\"(" << y.id << ") : (" << y.type
            << ") -> ()\n    }) {argAttrs = " << names_attribute(names)
            << ", externalize = #aicode.serialization.integer<(1bit unsigned) 0>"
               ", functionType = #aicode.serialization.type<!aicode.function_v1<(operands "
            << signature.str() << ") -> (results " << y.type
            << ")>>, isPrivate = #aicode.serialization.integer<(1bit unsigned) 1>"
               ", name = #aicode.serialization.string<"
            << quote(name)
            << ">, noInline = #aicode.serialization.integer<(1bit unsigned) 1>"
               ", paramDecls = #aicode.serialization.array<>, resAttrs = "
            << names_attribute({"y"}) << "} : () -> ()\n";

    caller.swap(body);
    return invoke(name, inputs, y.shape);
  }

  Ref invoke(const std::string& name, const std::vector<Ref>& inputs, const Shape& result) {
    return operation(
        "dataflow.invoke_v1", inputs, result,
        " {arg_attrs = #aicode.serialization.array<>, callee = #aicode.param.constant_v1<binding{ "
        "[#aicode.symbol_ref_v1<" +
            quote(name) +
            ">] : !aicode.param.symbol_v1 }>, res_attrs = #aicode.serialization.array<>}");
  }

  Ref invoke_welford(Ref x, Ref scale, Ref bias, float epsilon, int64_t rows, int64_t width) {
    auto raw = private_call(
        "norm", {x}, [&](const auto& args) { return welford(args[0], epsilon, rows, width); });
    auto normalized = reshape(raw, {rows, width});
    auto transpose = integers({1, 0}, "uint32_v1");
    auto transposed = operation("primitive.transpose_v1", {normalized, transpose}, {width, rows});
    // Per channel, [1, normalized] dot [bias, scale] can round the affine update once.
    auto terms = operation("primitive.concat_v1",
                           {integer(2, "sint32_v1"), splat({width, rows, 1}, 1.0f),
                            reshape(transposed, {width, rows, 1})},
                           {width, rows, 2});
    auto affine = operation(
        "primitive.concat_v1",
        {integer(1, "sint32_v1"), reshape(bias, {width, 1, 1}), reshape(scale, {width, 1, 1})},
        {width, 2, 1});
    auto transformed = operation("primitive.batch_matmul_v1", {terms, affine}, {width, rows, 1});
    return reshape(operation("primitive.transpose_v1",
                             {reshape(transformed, {width, rows}), transpose}, {rows, width}),
                   x.shape);
  }

  Ref update_moments(Ref tile, Ref state, Ref offset, int64_t rows, int64_t count) {
    auto mean = reshape(slice(state, {0, 0}, {1, rows}, {1, 1}, {1, rows}), {rows});
    auto m2 = reshape(slice(state, {1, 0}, {2, rows}, {1, 1}, {1, rows}), {rows});
    auto col = [&](Ref r) { return reshape(r, {rows, 1, 1}); };
    auto ones = splat({rows, 1, 1}, 1.0f);

    for (int64_t i = 0; i < count; ++i) {
      auto value = reshape(slice(tile, {i, 0}, {i + 1, rows}, {1, 1}, {1, rows}), {rows});
      auto n = operation("primitive.add_v1", {offset, scalar(static_cast<float>(i + 1))}, {});
      auto delta = operation("primitive.sub_v1", {value, mean}, {rows});
      mean = operation("primitive.add_v1", {mean, broadcasting_binary("divide", delta, n)}, {rows});
      auto residual = operation("primitive.sub_v1", {value, mean}, {rows});

      // [M2, delta] dot [1, residual] avoids a separately rounded product on the CPU backend.
      auto lhs = operation("primitive.concat_v1", {integer(2, "sint32_v1"), col(m2), col(delta)},
                           {rows, 1, 2});
      auto rhs = operation("primitive.concat_v1", {integer(1, "sint32_v1"), ones, col(residual)},
                           {rows, 2, 1});
      m2 = reshape(operation("primitive.batch_matmul_v1", {lhs, rhs}, {rows, 1, 1}), {rows});
    }
    return operation("primitive.concat_v1",
                     {integer(0, "sint32_v1"), reshape(mean, {1, rows}), reshape(m2, {1, rows})},
                     {2, rows});
  }

  // Each call advances all rows through up to 32 consecutive features. The next
  // call takes the previous mean and M2, preserving the order across groups.
  Ref welford(Ref input, float epsilon, int64_t rows, int64_t width) {
    auto matrix = reshape(input, {rows, width});
    auto columns =
        operation("primitive.transpose_v1", {matrix, integers({1, 0}, "uint32_v1")}, {width, rows});
    auto state = splat({2, rows}, 0.0f);
    std::map<int64_t, std::string> functions;
    for (int64_t first = 0; first < width; first += 32) {
      const auto count = std::min<int64_t>(32, width - first);
      auto tile = slice(columns, {first, 0}, {first + count, rows}, {1, 1}, {count, rows});
      std::vector<Ref> args{tile, state, scalar(static_cast<float>(first))};
      auto& symbol = functions[count];
      if (!symbol.empty()) {
        state = invoke(symbol, args, {2, rows});
        continue;
      }
      state = private_call(
          "moments", args,
          [&](const std::vector<Ref>& in) {
            return update_moments(in[0], in[1], in[2], rows, count);
          },
          &symbol);
    }

    auto average = slice(state, {0, 0}, {1, rows}, {1, 1}, {1, rows});
    auto sum = slice(state, {1, 0}, {2, rows}, {1, 1}, {1, rows});
    auto mu = reshape(average, {rows, 1}), m2_sum = reshape(sum, {rows, 1});
    auto variance = broadcasting_binary("divide", m2_sum, scalar(static_cast<float>(width)));
    auto stddev =
        operation("primitive.sqrt_v1", {broadcasting_binary("add", variance, scalar(epsilon))},
                  variance.shape);
    auto centered = broadcasting_binary("sub", matrix, mu);
    auto normalized = broadcasting_binary("divide", centered, stddev);
    return reshape(normalized, input.shape);
  }

  Ref broadcasting_binary(const std::string& op, Ref numerator, Ref divisor) {
    Ref result{"%d" + std::to_string(next++), numerator.type, numerator.shape};
    Ref x{result.id + "x", numerator.type, numerator.shape},
        y{result.id + "y", divisor.type, divisor.shape};
    body << "      " << result.id << " = \"aicode.broadcasting_" << op << "_v1\"(" << numerator.id
         << ", " << divisor.id << ") ({\n      ^bb0(" << x.id << ": " << x.type << ", " << y.id
         << ": " << y.type << "):\n";
    auto v = operation("primitive." + op + "_v1", {x, broadcast(y, x.shape)}, x.shape);
    body << "        \"aicode.dataflow.yield_v1\"(" << v.id << ") : (" << v.type
         << ") -> ()\n      }) : (" << x.type << ", " << y.type << ") -> " << result.type << "\n";
    return result;
  }

  Ref softmax(Ref input, int64_t dimension) {
    auto axis = integer(static_cast<int32_t>(dimension), "sint32_v1");
    Ref result{"%t" + std::to_string(next++), input.type, input.shape};
    const auto prefix = "%s" + std::to_string(next++);
    Ref argument{prefix + "input", input.type, input.shape};
    body << "      " << result.id << " = \"aicode.softmax_v1\"(" << input.id << ", " << axis.id
         << ") ({\n"
         << "      ^bb0(" << argument.id << ": " << argument.type << ", " << prefix
         << "axis: " << axis.type << "):\n";

    // Retain a stable primitive fallback while letting the SDK importer keep
    // the registered Softmax operation for its backend-specific implementation.
    auto maximum =
        reduce(argument, {dimension}, "maximum", -std::numeric_limits<float>::infinity());
    auto shifted =
        operation("primitive.sub_v1", {argument, broadcast(maximum, input.shape)}, input.shape);
    auto exps = operation("primitive.exp_v1", {shifted}, input.shape);
    auto sum = reduce(exps, {dimension}, "add", 0);
    auto value = operation("primitive.divide_v1", {exps, broadcast(sum, input.shape)}, input.shape);
    body << "        \"aicode.dataflow.yield_v1\"(" << value.id << ") : (" << value.type
         << ") -> ()\n"
         << "      }) : (" << input.type << ", " << axis.type << ") -> " << result.type << "\n";
    return result;
  }

  Ref broadcast(Ref input, const Shape& target) {
    if (input.shape == target) {
      return input;
    }
    Shape padded(target.size() - input.shape.size(), 1);
    padded.insert(padded.end(), input.shape.begin(), input.shape.end());
    if (padded != input.shape) {
      std::vector<int32_t> shape(padded.begin(), padded.end());
      input = operation("primitive.reshape_v2", {input, integers(shape, "sint32_v1")}, padded);
    }

    std::vector<int32_t> sizes, axes;
    for (size_t i = 0; i < target.size(); ++i) {
      if (padded[i] != target[i]) {
        if (padded[i] != 1) {
          throw std::runtime_error("invalid native broadcast");
        }
        sizes.push_back(static_cast<int32_t>(target[i]));
        axes.push_back(static_cast<int32_t>(i));
      }
    }
    if (axes.empty()) {
      return input;
    }
    return operation("primitive.broadcast_in_dims_v1",
                     {input, integers(sizes, "uint32_v1"), integers(axes, "sint32_v1")}, target);
  }
};
} // namespace

std::string native_aicode(const Graph& graph, NativeSerializationOptions options) {
  return Emitter(graph, options).emit();
}

std::string native_compiler_identity(NativeSerializationOptions options) {
  return std::string(kNativeProfile) + "/serializer-4" +
         (options.registered_softmax ? "/registered-softmax-v1" : "") +
         (options.blocked_accumulation ? "/blocked-fp32-v2" : "") +
         (options.welford_layer_norm ? "/welford-chunked-v1" : "") + "/mlir-" + LLVM_VERSION_STRING;
}

void validate_native_graph(const Graph& graph) {
  graph.validate();
  if constexpr (std::endian::native != std::endian::little) {
    throw std::runtime_error("native AICode profile requires little-endian data");
  }
  for (const auto& [name, value] : graph.values) {
    for (auto dimension : value.shape) {
      if (dimension > std::numeric_limits<int32_t>::max()) {
        throw std::runtime_error("native AICode profile dimensions must fit positive int32");
      }
    }
  }
}

void save_native_asset(const Graph& graph, const std::filesystem::path& path,
                       NativeSerializationOptions options) {
  const auto ir = native_aicode(graph, options);
  mlir::MLIRContext context;
  context.allowUnregisteredDialects();
  auto module = mlir::parseSourceString<mlir::ModuleOp>(ir, &context);
  if (!module) {
    throw std::runtime_error("native AICode emission could not be parsed by MLIR");
  }

  // Register only the encoding-version interface after parsing opaque types
  // and attributes. Apple uses this entry to select its versioned importer.
  context.getOrLoadDialect<AICodeSerializationDialect>();
  if (options.welford_layer_norm) {
    // Keep constant operands ahead of their uses in each private function.
    module->walk([](mlir::Operation* op) {
      if (op->getName().getStringRef() != "aicode.dataflow.graph_v1") {
        return;
      }
      auto& block = op->getRegion(0).front();
      auto first_use = std::find_if(block.begin(), block.end(), [](mlir::Operation& inst) {
        return inst.getName().getStringRef() != "aicode.primitive.constant_v1";
      });
      for (auto& inst : llvm::make_early_inc_range(llvm::make_range(first_use, block.end()))) {
        if (inst.getName().getStringRef() == "aicode.primitive.constant_v1") {
          inst.moveBefore(&*first_use);
        }
      }
    });
  }

  const mlir::Location location(NativeLocation::get(&context));
  module->walk([&](mlir::Operation* operation) {
    operation->setLoc(location);
    for (auto& region : operation->getRegions()) {
      for (auto& block : region) {
        for (auto argument : block.getArguments()) {
          argument.setLoc(location);
        }
      }
    }
  });

  const auto destination = std::filesystem::absolute(path).lexically_normal();
  if (destination.extension() != ".aimodel" || std::filesystem::exists(destination)) {
    throw std::runtime_error("native asset destination must be a new .aimodel directory");
  }
  std::filesystem::create_directories(destination.parent_path());
  auto name = destination.string() + ".tmp-XXXXXX";
  if (!mkdtemp(name.data())) {
    throw std::runtime_error("cannot create native asset staging directory");
  }
  const std::filesystem::path temporary(name);

  struct Cleanup {
    std::filesystem::path path;

    ~Cleanup() {
      std::error_code ignored;
      std::filesystem::remove_all(path, ignored);
    }
  } cleanup{temporary};

  {
    std::error_code error;
    llvm::raw_fd_ostream output((temporary / "main.mlirb").string(), error, llvm::sys::fs::OF_None);
    if (error) {
      throw std::runtime_error(error.message());
    }
    mlir::BytecodeWriterConfig config;
    config.setDesiredBytecodeVersion(6);
    // The serialized root is the asset itself. Module.parse wraps non-module
    // roots for inspection, but the Core AI importer treats a builtin.module
    // root as an unversioned Core AI program.
    auto& asset = module->getBody()->front();
    if (mlir::failed(mlir::writeBytecodeToFile(&asset, output, config))) {
      throw std::runtime_error("native bytecode serialization failed");
    }
    output.flush();
    if (output.has_error()) {
      throw std::runtime_error("native bytecode write failed");
    }
  }

  const auto bytes = read_text(temporary / "main.mlirb");
  const auto digest = sha256({bytes.begin(), bytes.end()});
  std::string raw;
  for (size_t i = 0; i < digest.size(); i += 2) {
    raw += static_cast<char>(std::stoi(digest.substr(i, 2), nullptr, 16));
  }
  write_text(temporary / "main.hash", raw);

  auto metadata = nlohmann::json{
      {"assetVersion", "2.0"},
      {"producer", std::string("onnx-coreai-ep native ") + kNativeProfile},
      {"description",
       "Experimental native FP32 AICode profile; SDK 27.2 / coreai-core 1.0.0b3 compatibility"},
  };
  if (options.registered_softmax || options.blocked_accumulation || options.welford_layer_norm) {
    metadata["compiler"] = native_compiler_identity(options);
  }
  write_text(temporary / "metadata.json", metadata.dump(2) + "\n");

  // Publish a complete asset without replacing another writer's destination.
  if (renameatx_np(AT_FDCWD, temporary.c_str(), AT_FDCWD, destination.c_str(), RENAME_EXCL)) {
    throw std::runtime_error("cannot publish native asset: " + std::string(std::strerror(errno)));
  }
}
} // namespace coreai_ep
