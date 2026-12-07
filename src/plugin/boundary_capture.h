#pragma once

#include "coreai_ep/bridge.h"
#include "coreai_ep/graph.h"
#include <atomic>
#include <filesystem>
#include <fstream>

namespace coreai_ep {
// Optional validation trace. Use the fused ORT names/positions independently of
// the Core AI aliases so replay does not inherit a binding permutation.
class BoundaryCapture {
public:
  BoundaryCapture(const std::filesystem::path& root, std::vector<std::string> inputs,
                  std::vector<std::string> outputs)
      : inputs_(std::move(inputs)), outputs_(std::move(outputs)) {
    const auto signature = nlohmann::json(outputs_).dump();
    directory_ = root / sha256(signature.data(), signature.size());
    std::filesystem::create_directories(directory_);
  }

  std::filesystem::path begin(const std::vector<CoreAITensor>& tensors,
                              const std::vector<size_t>& positions) {
    auto folder = directory_ / std::to_string(next_++);
    if (!std::filesystem::create_directory(folder)) {
      throw std::runtime_error("boundary capture already exists");
    }
    save(folder, "inputs", inputs_, tensors, positions);
    return folder;
  }

  void finish(const std::filesystem::path& folder, const std::vector<CoreAITensor>& tensors,
              const std::vector<size_t>& positions) const {
    save(folder, "outputs", outputs_, tensors, positions);
  }

private:
  static void save(const std::filesystem::path& folder, const std::string& role,
                   const std::vector<std::string>& names, const std::vector<CoreAITensor>& tensors,
                   const std::vector<size_t>& positions) {
    auto entries = nlohmann::json::array();
    for (size_t i = 0; i < tensors.size(); ++i) {
      const auto& t = tensors[i];
      size_t position = positions.at(i);
      auto filename = role + "-" + std::to_string(position) + ".bin";
      std::ofstream stream(folder / filename, std::ios::binary);
      stream.write(static_cast<const char*>(t.data), t.byte_count);
      stream.close();
      if (!stream) {
        throw std::runtime_error("could not save boundary tensor");
      }

      Shape shape;
      if (t.rank) {
        shape.assign(t.shape, t.shape + t.rank);
      }
      entries.push_back({{"name", names.at(position)},
                         {"position", position},
                         {"shape", shape},
                         {"dtype", "float32"},
                         {"file", filename},
                         {"sha256", sha256(t.data, t.byte_count)}});
    }

    write_text(folder / (role + ".json"), entries.dump());
  }

  std::filesystem::path directory_;
  std::vector<std::string> inputs_, outputs_;
  std::atomic<size_t> next_{0};
};
} // namespace coreai_ep
