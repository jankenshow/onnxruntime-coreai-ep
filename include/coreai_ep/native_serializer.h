#pragma once
#include "coreai_ep/graph.h"

namespace coreai_ep {
// Experimental, explicit profile derived from coreai-core 1.0.0b3 / SDK 27.2.
// No Apple authoring library, Python interpreter, or reference asset is used.
inline constexpr auto kNativeProfile = "aicode-20260204-fp32-v1";

// Bump the serializer revision when code generation changes without a profile change.
struct NativeSerializationOptions {
  // Diagnostic opt-in until CPU/default numerical acceptance is established.
  bool registered_softmax = false;
  // Bound FP32 partial products for patch convolutions, constant-weight Gemm and MatMul.
  bool blocked_accumulation = false;
  // Offline ordered normalization for up to 1024 features (larger widths use centered variance).
  bool welford_layer_norm = false;
};

std::string native_compiler_identity(NativeSerializationOptions options = {});
void validate_native_graph(const Graph& graph);
std::string native_aicode(const Graph& graph, NativeSerializationOptions options = {});
void save_native_asset(const Graph& graph, const std::filesystem::path& destination,
                       NativeSerializationOptions options = {});
} // namespace coreai_ep
