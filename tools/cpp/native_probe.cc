// Experimental writer: this deliberately uses upstream, unregistered Core AI ops.
// Writing bytecode is NOT evidence that the Apple runtime accepts it.
#include "coreai_ep/graph.h"
#include "mlir/Bytecode/BytecodeWriter.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/raw_ostream.h"
#include <iostream>

int main(int argc, char** argv) {
  try {
    if (argc != 3) {
      throw std::runtime_error("Usage: coreai_native_probe input.mlir candidate.aimodel");
    }
    const std::filesystem::path destination(argv[2]);
    if (destination.extension() != ".aimodel" || std::filesystem::exists(destination)) {
      throw std::runtime_error("destination must be a new .aimodel directory");
    }

    mlir::MLIRContext context;
    context.allowUnregisteredDialects();
    auto module = mlir::parseSourceFile<mlir::ModuleOp>(argv[1], &context);
    if (!module) {
      throw std::runtime_error("could not parse diagnostic IR");
    }

    std::filesystem::create_directories(destination);
    std::error_code error;
    {
      llvm::raw_fd_ostream output((destination / "main.mlirb").string(), error,
                                  llvm::sys::fs::OF_None);
      if (error) {
        throw std::runtime_error(error.message());
      }
      mlir::BytecodeWriterConfig config;
      config.setDesiredBytecodeVersion(6);
      if (mlir::failed(mlir::writeBytecodeToFile(module->getOperation(), output, config))) {
        throw std::runtime_error("bytecode writer failed");
      }
      output.flush();
      if (output.has_error()) {
        throw std::runtime_error("bytecode file write failed");
      }
    }

    auto bytes = coreai_ep::read_text(destination / "main.mlirb");
    auto hash = coreai_ep::sha256({bytes.begin(), bytes.end()});
    std::string raw;
    for (size_t i = 0; i < hash.size(); i += 2) {
      raw += static_cast<char>(std::stoi(hash.substr(i, 2), nullptr, 16));
    }
    coreai_ep::write_text(destination / "main.hash", raw);
    coreai_ep::write_text(
        destination / "metadata.json",
        "{\"assetVersion\":\"2.0\",\"producer\":\"onnx-coreai-ep UNVALIDATED native probe\"}\n");
    std::cout << "UNVALIDATED candidate written. Test load AND inference with Core AI; do not ship "
                 "this asset.\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << "\n";
    return 1;
  }
}
