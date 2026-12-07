#include "coreai_ep/native_cache.h"
#include <algorithm>
#include <atomic>
#include <iostream>
#include <thread>
#include <unistd.h>

using namespace coreai_ep;

namespace {
void require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

template <class F> void rejects(F&& function) {
  try {
    function();
  } catch (const std::exception&) {
    return;
  }
  throw std::runtime_error("invalid cache operation was accepted");
}

Graph fixture() {
  Graph g;
  g.inputs = {"x", "w"};
  g.outputs = {"y", "z"};
  g.values = {{"x", {{2, 3}}}, {"w", {{2, 3}}}, {"y", {{2, 3}}}, {"z", {{2, 3}}}};
  g.nodes = {{"Add", "", 14, {"x", "w"}, {"y"}}, {"Relu", "", 14, {"x"}, {"z"}}};
  return g;
}
} // namespace

int main() {
  try {
    auto name = (std::filesystem::temp_directory_path() / "coreai-cache-test-XXXXXX").string();
    if (!mkdtemp(name.data())) {
      throw std::runtime_error("mkdtemp failed");
    }
    const std::filesystem::path root(name);

    struct Cleanup {
      std::filesystem::path path;

      ~Cleanup() {
        std::error_code e;
        std::filesystem::remove_all(path, e);
      }
    } cleanup{root};

    auto graph = fixture();
    NativeCache cache(root / "cache");
    require(!std::filesystem::exists(root / "cache"), "constructor wrote to cache");
    const auto first = cache.get_or_create(graph);
    require(!first.hit && !first.repaired, "cold cache was a hit");
    const auto digest = directory_hash(first.artifact.path);
    require(cache.get_or_create(graph).hit, "warm cache missed");

    auto reordered = graph;
    std::reverse(reordered.inputs.begin(), reordered.inputs.end());
    std::reverse(reordered.outputs.begin(), reordered.outputs.end());
    std::reverse(reordered.nodes.begin(), reordered.nodes.end());
    const auto reused = cache.get_or_create(reordered);
    require(reused.hit && reused.key == first.key,
            "boundary/node permutation changed cache identity");
    require(reused.artifact.inputs == reordered.inputs &&
                reused.artifact.outputs == reordered.outputs,
            "cached I/O bindings were not remapped");

    auto constant = graph;
    constant.inputs = {"x"};
    constant.values.at("w").constant = true;
    constant.values.at("w").data.resize(24);
    const auto original = cache.get_or_create(constant);
    constant.values.at("w").data[0] = 1;
    require(cache.get_or_create(constant).key != original.key, "changed weights reused cache");
    NativeCache upgraded(root / "cache", native_compiler_identity() + "/test-revision-2");
    require(upgraded.key(graph) != first.key, "compiler revision did not invalidate cache");
    require(!upgraded.get_or_create(graph).hit, "compiler revision reused old entry");

    const auto entry = first.artifact.path.parent_path();

    for (const auto& file :
         {entry / "model.aimodel/main.mlirb", entry / "catalog.json", entry / "cache.json"}) {
      write_text(file, "corrupted");
      auto repaired = cache.get_or_create(graph);
      require(!repaired.hit && repaired.repaired, "corrupt cache was not rebuilt");
      require(directory_hash(repaired.artifact.path) == digest,
              "repaired asset differs from original");
      require(cache.get_or_create(graph).hit, "repaired cache is not reusable");
    }
    std::filesystem::remove_all(entry);
    std::filesystem::create_directory(entry); // Simulate an interrupted old writer.
    require(cache.get_or_create(graph).repaired, "incomplete entry was not repaired");

    NativeCache shared(root / "threads");
    std::atomic<int> generated{0}, hits{0}, failures{0};
    std::vector<std::thread> workers;
    for (int i = 0; i < 8; ++i) {
      workers.emplace_back([&] {
        try {
          if (shared.get_or_create(graph).hit) {
            ++hits;
          } else {
            ++generated;
          }
        } catch (...) {
          ++failures;
        }
      });
    }

    for (auto& worker : workers) {
      worker.join();
    }
    require(generated == 1 && hits == 7 && failures == 0,
            "concurrent cache writers were not serialized");
    for (const auto& item : std::filesystem::directory_iterator(root / "threads")) {
      require(!item.path().filename().string().starts_with(".stage-"),
              "temporary generation directory leaked");
    }

    write_text(root / "file", "keep");
    rejects([&] { NativeCache(root / "file").get_or_create(graph); });
    require(read_text(root / "file") == "keep", "invalid cache root was overwritten");
    NativeCache invalid(root / "invalid");
    auto unsupported = graph;
    unsupported.nodes[0].op = "Sin";
    rejects([&] { invalid.get_or_create(unsupported); });
    require(!std::filesystem::exists(root / "invalid"), "unsupported graph wrote cache files");

    std::filesystem::remove_all(entry);
    std::filesystem::create_directory_symlink(root / "threads" / shared.key(graph), entry);
    rejects([&] { cache.get_or_create(graph); });
    require(std::filesystem::is_symlink(entry), "unsafe cache entry was overwritten");
    std::cout << "PASS: cold/warm cache, I/O binding, weights/version, corruption repair, "
                 "concurrent writers and failed writes\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
