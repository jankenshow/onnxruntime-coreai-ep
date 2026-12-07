#pragma once
#include "coreai_ep/catalog.h"
#include "coreai_ep/native_serializer.h"

namespace coreai_ep {
struct NativeCacheResult {
  Artifact artifact;
  std::string key;
  bool hit = false;
  bool repaired = false;
};

class NativeCache {
public:
  explicit NativeCache(std::filesystem::path root,
                       std::string compiler = native_compiler_identity());
  std::string key(const Graph& graph) const;
  NativeCacheResult get_or_create(const Graph& graph) const;

private:
  std::filesystem::path root_;
  std::string compiler_;
};
} // namespace coreai_ep
