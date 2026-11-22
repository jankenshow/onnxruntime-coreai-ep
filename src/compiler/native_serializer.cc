#include "coreai_ep/native_serializer.h"
#include "mlir/Bytecode/BytecodeWriter.h"
#include "mlir/Bytecode/BytecodeImplementation.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/raw_ostream.h"
#include <bit>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <sstream>
#include <unistd.h>

namespace coreai_ep {
namespace {
class NativeLocation final : public mlir::Attribute::AttrBase<NativeLocation, mlir::LocationAttr,
    mlir::AttributeStorage, mlir::AttributeTrait::IsLocation> {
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
    allowUnknownOperations(); allowUnknownTypes(); addInterfaces<AICodeEncodingVersion>();
    addAttributes<NativeLocation>();
  }
  void printAttribute(mlir::Attribute, mlir::DialectAsmPrinter& printer) const override {
    printer << "debuginfo.location_v1<src = <file = <filename = \"native-aicode.mlir\", directory = \"\", "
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
      result += '\\'; result += digits[c >> 4]; result += digits[c & 15];
    } else result += static_cast<char>(c);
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
    result += alphabet[(word >> 18) & 63]; result += alphabet[(word >> 12) & 63];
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
      if (i) result += ", ";
      result += std::to_string(shape[i]);
    }
    result += "] : ";
  }
  return result + "!aicode." + scalar + '>';
}
std::string names_attribute(const std::vector<std::string>& names) {
  if (names.empty()) return "#aicode.serialization.array<>";
  std::string result = "#aicode.serialization.array<[";
  for (size_t i = 0; i < names.size(); ++i) {
    if (i) result += ", ";
    result += "#aicode.serialization.array<[#aicode.serialization.opaque<\"aicode.name\" = ["
              "#aicode.serialization.string<" + quote(names[i]) + ">]>]>";
  }
  return result + "]>";
}
struct Ref { std::string id, type; Shape shape; };
class Emitter {
 public:
  explicit Emitter(const Graph& graph) : graph(graph) {}
  std::string emit() {
    validate_native_graph(graph);
    std::ostringstream output;
    output << "\"builtin.module\"() ({\n  \"aicode.serialization.asset\"() ({\n"
              "    \"aicode.dataflow.graph_v1\"() ({\n    ^bb0(";
    for (size_t i = 0; i < graph.inputs.size(); ++i) {
      if (i) output << ", ";
      const auto& name = graph.inputs[i];
      Ref arg{"%arg" + std::to_string(i), type(graph.values.at(name).shape), graph.values.at(name).shape};
      values.emplace(name, arg);
      output << arg.id << ": " << arg.type;
    }
    output << "):\n";
    for (const auto& [name, value] : graph.values) if (value.constant)
      values.emplace(name, constant(value.shape, "float32_v1", value.data));
    for (const auto& node : graph.nodes) {
      const auto& shape = graph.values.at(node.outputs[0]).shape;
      auto a = values.at(node.inputs[0]);
      Ref result;
      if (node.op == "MatMul") {
        result = operation("primitive.batch_matmul_v1", {a, values.at(node.inputs[1])}, shape);
      } else if (node.op == "Add") {
        result = operation("primitive.add_v1", {broadcast(a, shape), broadcast(values.at(node.inputs[1]), shape)}, shape);
      } else {  // Relu, after Graph::validate's schema/domain/type checks.
        auto zero = constant({}, "float32_v1", {0, 0, 0, 0});
        result = operation("primitive.maximum_v1", {a, broadcast(zero, shape)}, shape);
      }
      values.emplace(node.outputs[0], result);
    }
    body << "      \"aicode.dataflow.output_v1\"(";
    for (size_t i = 0; i < graph.outputs.size(); ++i) { if (i) body << ", "; body << values.at(graph.outputs[i]).id; }
    body << ") : (";
    for (size_t i = 0; i < graph.outputs.size(); ++i) { if (i) body << ", "; body << values.at(graph.outputs[i]).type; }
    body << ") -> ()\n";
    output << body.str();
    // Use legacy inherent-attribute dictionaries, rather than native property
    // records for unregistered operations. The Apple reader restores properties
    // through its registered dialect; generic property bytecode is incompatible.
    output << "    }) {argAttrs = " << names_attribute(graph.inputs)
           << ", externalize = #aicode.serialization.integer<(1bit unsigned) 0>"
              ", functionType = #aicode.serialization.type<!aicode.function_v1<(";
    if (!graph.inputs.empty()) output << "operands";
    for (size_t i = 0; i < graph.inputs.size(); ++i)
      output << (i ? ", " : " ") << type(graph.values.at(graph.inputs[i]).shape);
    output << ") -> (results";
    for (size_t i = 0; i < graph.outputs.size(); ++i)
      output << (i ? ", " : " ") << type(graph.values.at(graph.outputs[i]).shape);
    output << ")>>, isPrivate = #aicode.serialization.integer<(1bit unsigned) 0>"
              ", name = #aicode.serialization.string<\"main\">"
              ", noInline = #aicode.serialization.integer<(1bit unsigned) 0>"
              ", paramDecls = #aicode.serialization.array<>, resAttrs = "
           << names_attribute(graph.outputs) << "} : () -> ()\n"
              "  }) {version = #aicode.serialization.integer<(32bit unsigned) 20260204>} : () -> ()\n"
              "}) : () -> ()\n";
    return output.str();
  }
 private:
  const Graph& graph;
  size_t next = 0;
  std::map<std::string, Ref> values;
  std::ostringstream body;
  Ref constant(const Shape& shape, const std::string& scalar, const std::vector<uint8_t>& bytes) {
    Ref result{"%t" + std::to_string(next++), type(shape, scalar), shape};
    body << "      " << result.id << " = \"aicode.primitive.constant_v1\"() {value = "
            "#aicode.serialization.dense_elements<[splat = false] \"" << base64(bytes)
         << "\">} : () -> " << result.type << '\n';
    return result;
  }
  Ref integers(const std::vector<int32_t>& integers, const std::string& scalar) {
    std::vector<uint8_t> bytes(integers.size() * 4);
    std::memcpy(bytes.data(), integers.data(), bytes.size());
    return constant({static_cast<int64_t>(integers.size())}, scalar, bytes);
  }
  Ref operation(const std::string& name, const std::vector<Ref>& inputs, const Shape& shape) {
    Ref result{"%t" + std::to_string(next++), type(shape), shape};
    body << "      " << result.id << " = \"aicode." << name << "\"(";
    for (size_t i = 0; i < inputs.size(); ++i) { if (i) body << ", "; body << inputs[i].id; }
    body << ") : (";
    for (size_t i = 0; i < inputs.size(); ++i) { if (i) body << ", "; body << inputs[i].type; }
    body << ") -> " << result.type << '\n';
    return result;
  }
  Ref broadcast(Ref input, const Shape& target) {
    if (input.shape == target) return input;
    Shape padded(target.size() - input.shape.size(), 1);
    padded.insert(padded.end(), input.shape.begin(), input.shape.end());
    if (padded != input.shape) {
      std::vector<int32_t> shape(padded.begin(), padded.end());
      input = operation("primitive.reshape_v2", {input, integers(shape, "sint32_v1")}, padded);
    }
    std::vector<int32_t> sizes, axes;
    for (size_t i = 0; i < target.size(); ++i) if (padded[i] != target[i]) {
      if (padded[i] != 1) throw std::runtime_error("invalid native broadcast");
      sizes.push_back(static_cast<int32_t>(target[i])); axes.push_back(static_cast<int32_t>(i));
    }
    if (axes.empty()) return input;
    return operation("primitive.broadcast_in_dims_v1", {input, integers(sizes, "uint32_v1"), integers(axes, "sint32_v1")}, target);
  }
};
}  // namespace

std::string native_aicode(const Graph& graph) { return Emitter(graph).emit(); }

std::string native_compiler_identity() {
  return std::string(kNativeProfile) + "/serializer-1/mlir-" + LLVM_VERSION_STRING;
}

void validate_native_graph(const Graph& graph) {
  graph.validate();
  if constexpr (std::endian::native != std::endian::little)
    throw std::runtime_error("native AICode profile requires little-endian data");
  for (const auto& [name, value] : graph.values)
    for (auto dimension : value.shape)
      if (dimension > std::numeric_limits<int32_t>::max())
        throw std::runtime_error("native AICode profile dimensions must fit positive int32");
}

void save_native_asset(const Graph& graph, const std::filesystem::path& path) {
  const auto ir = native_aicode(graph);
  mlir::MLIRContext context;
  context.allowUnregisteredDialects();
  auto module = mlir::parseSourceString<mlir::ModuleOp>(ir, &context);
  if (!module) throw std::runtime_error("native AICode emission could not be parsed by MLIR");
  // Register only the encoding-version interface after parsing opaque types
  // and attributes. Apple uses this entry to select its versioned importer.
  context.getOrLoadDialect<AICodeSerializationDialect>();
  const mlir::Location location(NativeLocation::get(&context));
  module->walk([&](mlir::Operation* operation) {
    operation->setLoc(location);
    for (auto& region : operation->getRegions())
      for (auto& block : region)
        for (auto argument : block.getArguments()) argument.setLoc(location);
  });
  const auto destination = std::filesystem::absolute(path).lexically_normal();
  if (destination.extension() != ".aimodel" || std::filesystem::exists(destination))
    throw std::runtime_error("native asset destination must be a new .aimodel directory");
  std::filesystem::create_directories(destination.parent_path());
  auto name = destination.string() + ".tmp-XXXXXX";
  if (!mkdtemp(name.data())) throw std::runtime_error("cannot create native asset staging directory");
  const std::filesystem::path temporary(name);
  struct Cleanup { std::filesystem::path path; ~Cleanup() { std::error_code ignored; std::filesystem::remove_all(path, ignored); } } cleanup{temporary};
  {
    std::error_code error;
    llvm::raw_fd_ostream output((temporary / "main.mlirb").string(), error, llvm::sys::fs::OF_None);
    if (error) throw std::runtime_error(error.message());
    mlir::BytecodeWriterConfig config;
    config.setDesiredBytecodeVersion(6);
    // The serialized root is the asset itself. Module.parse wraps non-module
    // roots for inspection, but the Core AI importer treats a builtin.module
    // root as an unversioned Core AI program.
    auto& asset = module->getBody()->front();
    if (mlir::failed(mlir::writeBytecodeToFile(&asset, output, config)))
      throw std::runtime_error("native bytecode serialization failed");
    output.flush();
    if (output.has_error()) throw std::runtime_error("native bytecode write failed");
  }
  const auto bytes = read_text(temporary / "main.mlirb");
  const auto digest = sha256({bytes.begin(), bytes.end()});
  std::string raw;
  for (size_t i = 0; i < digest.size(); i += 2) raw += static_cast<char>(std::stoi(digest.substr(i, 2), nullptr, 16));
  write_text(temporary / "main.hash", raw);
  write_text(temporary / "metadata.json", nlohmann::json{
    {"assetVersion", "2.0"}, {"producer", std::string("onnx-coreai-ep native ") + kNativeProfile},
    {"description", "Experimental native FP32 AICode profile; SDK 27.2 / coreai-core 1.0.0b3 compatibility"},
  }.dump(2) + "\n");
  // Publish a complete asset without replacing another writer's destination.
  if (renameatx_np(AT_FDCWD, temporary.c_str(), AT_FDCWD, destination.c_str(), RENAME_EXCL))
    throw std::runtime_error("cannot publish native asset: " + std::string(std::strerror(errno)));
}
}  // namespace coreai_ep
