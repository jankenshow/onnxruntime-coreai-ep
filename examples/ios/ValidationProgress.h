#pragma once
#include "ValidationSupport.h"
#include <cstdio>
#include <mach/mach.h>
#if TARGET_OS_IPHONE
#include <os/proc.h>
#endif

namespace coreai_ios {
inline thread_local Json* active_validation_report = nullptr;

struct ProgressSession {
  Json* previous;

  explicit ProgressSession(Json& report) : previous(active_validation_report) {
    active_validation_report = &report;
    if (const char* id = std::getenv("COREAI_VALIDATION_RUN_ID")) {
      report["run_id"] = id;
    }
  }

  ~ProgressSession() { active_validation_report = previous; }
};

inline void validation_progress(const std::string& phase, Json details = Json::object()) {
  if (!active_validation_report) {
    return;
  }
  task_vm_info_data_t info{};
  mach_msg_type_number_t size = TASK_VM_INFO_COUNT;
  if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &size) ==
      KERN_SUCCESS) {
    details["physical_footprint_bytes"] = info.phys_footprint;
  }
#if TARGET_OS_IPHONE
  details["available_memory_bytes"] = os_proc_available_memory();
#endif
  details["phase"] = phase;

  (*active_validation_report)["progress"] = details;
  std::fprintf(stderr, "CoreAI progress: %s\n", details.dump().c_str());
  std::fflush(stderr);

  const char* path = std::getenv("COREAI_VALIDATION_PROGRESS_PATH");
  if (!path || !*path) {
    return;
  }
  const auto temporary = std::filesystem::path(std::string(path) + ".tmp");
  coreai_ep::write_text(temporary, active_validation_report->dump(2) + "\n");
  std::filesystem::rename(temporary, path);
}
} // namespace coreai_ios
