#pragma once
#include "coreai_ep/bridge.h"
#include <filesystem>
#include <mutex>
#include <string>
#include <vector>
namespace coreai_ep {
class RuntimeModel {
 public:
  RuntimeModel(const std::filesystem::path& path, const std::string& function, bool cpu_only);
  ~RuntimeModel();
  RuntimeModel(const RuntimeModel&) = delete;
  RuntimeModel& operator=(const RuntimeModel&) = delete;
  void run(const std::vector<CoreAITensor>& inputs, const std::vector<CoreAITensor>& outputs);
 private:
  void* handle_ = nullptr;
  std::mutex mutex_;
};
}  // namespace coreai_ep
