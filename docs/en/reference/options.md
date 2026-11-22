# Configuration, assets, and statistics

[日本語](../../ja/reference/options.md) | [English](options.md)

[Contents](../README.md)

## Session configuration

Prefix EP-specific keys with `ep.CoreAIExecutionProvider.`.

| Suffix | Values/default | Conditions |
| --- | --- | --- |
| `compile_mode` | `precompiled_only` (default) / `native` | A compiler-free build rejects `native` |
| `artifact_manifest` | Catalog JSON path | Precompiled mode only; without it ordinary precompiled graphs are not claimed; incompatible with native mode |
| `cache_dir` | Writable directory | Required in native mode; incompatible with precompiled mode |
| `compute_policy` | `default` (default) / `cpu_only` | Policy inside Core AI, not a switch to ORT CPU EP |
| `capture_dir` | Development snapshot directory | Writes graph JSON/MLIR including constants and weights |

Unknown modes/policies, a missing native cache, or combining native mode with a manifest are errors. CPU fallback for unsupported graphs is distinct from Compile/Run failures. There is no guarantee that a failed Compile/Run is retried on CPU.

## EPContext (macOS / API 27)

These are standard ORT keys without the EP prefix.

| Key | Meaning |
| --- | --- |
| `ep.context_enable` | `1` enables context export during session creation |
| `ep.context_file_path` | Output ONNX path, or base model path for external context loaded from memory |
| `ep.context_embed_mode` | `0`: relative sidecar; `1`: embedded node attributes |
| `ep.context_node_name_prefix` | Applied to `partition_name` by this EP; prefixing the final node name is unsupported |

The initial bundle format is limited to 256 MiB. Loading external context from memory requires a base path. Restoration does not require the original ONNX, weights, or conversion cache, but still needs EP/bridge/ORT/Core AI runtime. iOS API 25 rejects export and restoration.

## Catalogs and caches

Catalog schema 2 matches graph connectivity, operand order, types, weights, and SHA-256 digests of all asset files. `graph_inputs` / `graph_outputs` and asset aliases remap bindings to the fused boundary order. Schema 1 only accepts original ordering; regenerate old catalogs. Concurrent catalog updates are unsupported.

`register` records a graph/asset pair whose semantic equivalence has been checked by the caller. Matching hashes do not prove equivalence between arbitrary models.

The native cache keys entries by compiler identity and graph fingerprint, using locks, staging, verification, and publication. It handles corrupt-entry regeneration and concurrent generation. It is separate from Core AI's specialization cache. External purge/moves during execution and power-loss durability are not guaranteed.

## Statistics C ABI

Resolve the functions in [stats.h](../../../include/coreai_ep/stats.h), for example with `dlsym` on the plugin.

| Function | Fields |
| --- | --- |
| `coreai_ep_get_stats` | `compiled_partitions`, `successful_runs`, `input_bytes`, `output_bytes` |
| `coreai_ep_get_compile_stats_v1` | `generated_assets`, `cache_hits`, `repaired_entries` |

Counters accumulate within the plugin. Use before/after deltas for independent checks. Use the structure specified by each ABI; do not append fields to replace the original stats structure.
