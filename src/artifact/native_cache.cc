#include "coreai_ep/native_cache.h"
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

namespace coreai_ep {
namespace {
std::string text_hash(const std::string& text) { return sha256({text.begin(), text.end()}); }

void require_regular_file(const std::filesystem::path& path) {
  const auto status = std::filesystem::symlink_status(path);
  if (!std::filesystem::is_regular_file(status)) {
    throw std::runtime_error("invalid native cache file: " + path.string());
  }
}

class Lock {
public:
  explicit Lock(const std::filesystem::path& path) {
    fd_ = open(path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd_ == -1) {
      throw std::runtime_error("cannot open native cache lock: " +
                               std::string(std::strerror(errno)));
    }
    struct stat info{};
    if (fstat(fd_, &info) || !S_ISREG(info.st_mode)) {
      close(fd_);
      throw std::runtime_error("native cache lock must be a regular file");
    }

    while (flock(fd_, LOCK_EX)) {
      if (errno == EINTR) {
        continue;
      }
      const auto error = std::string(std::strerror(errno));
      close(fd_);
      throw std::runtime_error("cannot lock native cache: " + error);
    }
  }

  ~Lock() { close(fd_); }

  Lock(const Lock&) = delete;
  Lock& operator=(const Lock&) = delete;

private:
  int fd_ = -1;
};
} // namespace

NativeCache::NativeCache(std::filesystem::path root, std::string compiler)
    : compiler_(std::move(compiler)) {
  if (root.empty() || compiler_.empty()) {
    throw std::runtime_error("native cache directory and compiler identity are required");
  }
  root_ = std::filesystem::absolute(root).lexically_normal();
}

std::string NativeCache::key(const Graph& graph) const {
  validate_native_graph(graph);
  return text_hash(nlohmann::json{{"cache_schema_version", 1},
                                  {"compiler", compiler_},
                                  {"precision", "fp32"},
                                  {"graph", graph.catalog_fingerprint()}}
                       .dump());
}

NativeCacheResult NativeCache::get_or_create(const Graph& graph) const {
  const auto identity = key(graph);
  // Capability checks do no disk I/O. Cache directories are created only here,
  // after ORT has assigned a supported graph to Compile.
  const auto locks = root_ / ".locks";
  std::filesystem::create_directories(locks);
  if (!std::filesystem::is_directory(std::filesystem::symlink_status(locks))) {
    throw std::runtime_error("native cache lock directory must not be a symlink");
  }
  Lock lock(locks / (identity + ".lock"));

  const auto entry = root_ / identity;
  const auto status = std::filesystem::symlink_status(entry);
  const bool present = std::filesystem::exists(status);
  if (present && !std::filesystem::is_directory(status)) {
    throw std::runtime_error("native cache entry must be a directory, not a file or symlink");
  }
  if (present) {
    try {
      require_regular_file(entry / "cache.json");
      require_regular_file(entry / "catalog.json");
      const auto metadata = nlohmann::json::parse(read_text(entry / "cache.json"));
      if (metadata.at("cache_schema_version") != 1 || metadata.at("key") != identity ||
          metadata.at("compiler") != compiler_ ||
          metadata.at("graph") != graph.catalog_fingerprint() ||
          metadata.at("catalog_sha256") != text_hash(read_text(entry / "catalog.json"))) {
        throw std::runtime_error("native cache metadata mismatch");
      }

      auto artifact = Catalog(entry / "catalog.json").find(graph);
      if (!artifact ||
          artifact->path.lexically_normal() != (entry / "model.aimodel").lexically_normal()) {
        throw std::runtime_error("native cache graph or asset path mismatch");
      }
      return {std::move(*artifact), identity, true, false};
    } catch (const std::runtime_error&) {
      // An incomplete or corrupt managed entry is rebuilt from the actual ORT
      // graph. Preserve the old directory for diagnosis until explicit cleanup.
    } catch (const nlohmann::json::exception&) {
    }
  }

  auto temporary_name = (root_ / (".stage-" + identity + "-XXXXXX")).string();
  if (!mkdtemp(temporary_name.data())) {
    throw std::runtime_error("cannot stage native cache entry");
  }
  const std::filesystem::path temporary(temporary_name);

  struct Cleanup {
    std::filesystem::path path;

    ~Cleanup() {
      std::error_code ignored;
      std::filesystem::remove_all(path, ignored);
    }
  } cleanup{temporary};

  save_native_asset(graph, temporary / "model.aimodel");
  register_artifact(graph, temporary / "model.aimodel", temporary / "catalog.json", graph.inputs,
                    graph.outputs);
  write_text(temporary / "cache.json",
             nlohmann::json{
                 {"cache_schema_version", 1},
                 {"key", identity},
                 {"compiler", compiler_},
                 {"graph", graph.catalog_fingerprint()},
                 {"catalog_sha256", text_hash(read_text(temporary / "catalog.json"))},
             }
                     .dump(2) +
                 "\n");

  std::filesystem::path quarantine;
  if (present) {
    quarantine = temporary.string() + ".invalid";
    std::filesystem::rename(entry, quarantine);
  }
  try {
    if (renameatx_np(AT_FDCWD, temporary.c_str(), AT_FDCWD, entry.c_str(), RENAME_EXCL)) {
      throw std::runtime_error("cannot publish native cache entry: " +
                               std::string(std::strerror(errno)));
    }
  } catch (...) {
    if (!quarantine.empty()) {
      std::error_code ignored;
      std::filesystem::rename(quarantine, entry, ignored);
    }
    throw;
  }

  auto artifact = Catalog(entry / "catalog.json").find(graph);
  if (!artifact) {
    throw std::runtime_error("published native cache entry cannot be resolved");
  }
  return {std::move(*artifact), identity, false, present};
}
} // namespace coreai_ep
