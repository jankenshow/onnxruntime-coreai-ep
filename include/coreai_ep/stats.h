#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct CoreAIEpStats {
  uint64_t compiled_partitions;
  uint64_t successful_runs;
  uint64_t input_bytes;
  uint64_t output_bytes;
} CoreAIEpStats;

void coreai_ep_get_stats(CoreAIEpStats* stats);

// Separate versioned ABI: preserve the size of the original stats structure.
typedef struct CoreAICompileStatsV1 {
  uint64_t generated_assets;
  uint64_t cache_hits;
  uint64_t repaired_entries;
} CoreAICompileStatsV1;

void coreai_ep_get_compile_stats_v1(CoreAICompileStatsV1* stats);
#ifdef __cplusplus
}
#endif
