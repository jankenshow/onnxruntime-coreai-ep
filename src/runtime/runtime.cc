#include "coreai_ep/runtime.h"
#include <condition_variable>
#include <exception>
#include <stdexcept>

namespace coreai_ep {
namespace {
struct Completion {
  std::mutex mutex;
  std::condition_variable condition;
  bool done = false;
  int32_t status = 0;
  void* model = nullptr;
  std::string error;
  std::exception_ptr exception;

  static void callback(void* context, int32_t status, void* model, const char* error) noexcept {
    auto& completion = *static_cast<Completion*>(context);
    {
      std::lock_guard lock(completion.mutex);
      completion.status = status;
      completion.model = model;
      try {
        if (error) {
          completion.error = error;
        }
      } catch (...) {
        completion.exception = std::current_exception();
      }

      completion.done = true;
      // Keep the mutex until notification finishes: the waiter may destroy this
      // stack-owned completion as soon as it observes done.
      completion.condition.notify_one();
    }
  }

  void wait() {
    std::unique_lock lock(mutex);
    condition.wait(lock, [&] { return done; });

    if (exception) {
      std::rethrow_exception(exception);
    }
    if (status) {
      throw std::runtime_error("Core AI: " + error);
    }
  }
};
} // namespace

RuntimeModel::RuntimeModel(const std::filesystem::path& path, const std::string& function,
                           bool cpu_only) {
  if (!coreai_bridge_available()) {
    throw std::runtime_error("Core AI requires macOS 27 or iOS 27 and Apple silicon");
  }

  Completion completion;
  coreai_bridge_load(path.c_str(), function.c_str(), cpu_only, Completion::callback, &completion);
  completion.wait();
  if (!completion.model) {
    throw std::runtime_error("Core AI returned an empty model");
  }
  handle_ = completion.model;
}

RuntimeModel::~RuntimeModel() { coreai_bridge_release(handle_); }

void RuntimeModel::run(const std::vector<CoreAITensor>& inputs,
                       const std::vector<CoreAITensor>& outputs) {
  std::lock_guard lock(mutex_);
  Completion completion;
  coreai_bridge_run(handle_, inputs.data(), inputs.size(), outputs.data(), outputs.size(),
                    Completion::callback, &completion);
  completion.wait();
}
} // namespace coreai_ep
