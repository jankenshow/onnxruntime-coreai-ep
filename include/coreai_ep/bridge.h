#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
// ABI v1: FP32, positive static dimensions, row-major host storage only.
typedef struct CoreAITensor {
  const char* name;
  const int64_t* shape;
  size_t rank;
  void* data;
  size_t byte_count;
} CoreAITensor;

// Invoked exactly once. message is borrowed until the callback returns.
// A successful load transfers one retained model to the caller. Run returns NULL.
typedef void (*CoreAICompletion)(void* context, int32_t status, void* model, const char* message);
int32_t coreai_bridge_available(void);
void coreai_bridge_load(const char* path, const char* function, int32_t cpu_only,
                        CoreAICompletion completion, void* context);
// Buffers must remain valid until completion. Descriptors/names are copied at entry.
// release may follow completion; callers must not race release with API entry.
void coreai_bridge_run(void* model, const CoreAITensor* inputs, size_t input_count,
                       const CoreAITensor* outputs, size_t output_count,
                       CoreAICompletion completion, void* context);
void coreai_bridge_release(void* model);
#ifdef __cplusplus
}
#endif
