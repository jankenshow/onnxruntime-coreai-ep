#include "coreai_ep/runtime.h"
#include <iostream>
#include <stdexcept>

int main() {
  try {
    int callbacks = 0;
    coreai_bridge_run(
        nullptr, nullptr, 0, nullptr, 0,
        [](void* context, int32_t status, void* model, const char* message) {
          if (status && !model && message) {
            ++*static_cast<int*>(context);
          }
        },
        &callbacks);
    if (callbacks != 1) {
      throw std::runtime_error("invalid run did not produce exactly one error completion");
    }

    bool rejected = false;
    try {
      coreai_ep::RuntimeModel model("/nonexistent/coreai-ep-model.aimodel", "main", true);
    } catch (const std::runtime_error&) {
      rejected = true;
    }
    if (!rejected) {
      throw std::runtime_error("missing model accepted");
    }
    coreai_bridge_release(nullptr);
    std::cout << "PASS: C ABI error completion and missing-model handling\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << "\n";
    return 1;
  }
}
