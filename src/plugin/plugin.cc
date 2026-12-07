#include "boundary_capture.h"
#include "context_node.h"
#include "coreai_ep/catalog.h"
#include "coreai_ep/runtime.h"
#include "coreai_ep/stats.h"
#include "graph_reader.h"
#include "runtime_signature.h"
#include <set>
#ifdef COREAI_HAS_NATIVE_COMPILER
#include "coreai_ep/native_cache.h"
#endif
#include <algorithm>
#include <atomic>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>

static_assert(ORT_API_VERSION == 25 || ORT_API_VERSION == 27,
              "Supported build headers: ORT API 25 or 27");

namespace coreai_ep {
namespace {
constexpr auto kName = "CoreAIExecutionProvider";

void record_assignment(const OrtApi& api, const std::filesystem::path& directory,
                       const std::vector<const OrtNode*>& sources, const OrtNode* fused,
                       const Artifact& artifact) {
  if (directory.empty()) {
    return;
  }

  auto nodes = nlohmann::json::array();
  for (const auto* node : sources) {
    const char *domain = nullptr, *op = nullptr;
    check(api, api.Node_GetDomain(node, &domain));
    check(api, api.Node_GetOperatorType(node, &op));
    nodes.push_back({domain, op, node_names(api, node, false)});
  }

  nlohmann::json receipt{{"nodes", std::move(nodes)},
                         {"outputs", node_names(api, fused, false)},
                         {"asset", {artifact.digest, artifact.function}}};
  const auto text = receipt.dump();
  write_text(directory / (sha256(text.data(), text.size()) + ".json"), text);
}

std::atomic<uint64_t> compiled{0}, runs{0}, incoming_bytes{0}, outgoing_bytes{0};
std::atomic<uint64_t> generated_assets{0}, cache_hits{0}, repaired_entries{0};

struct ContextError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

template <class Function> OrtStatus* guarded(const OrtApi& api, Function&& function) noexcept {
  try {
    function();
    return nullptr;
  } catch (const ContextError& error) {
    return api.CreateStatus(ORT_INVALID_GRAPH, error.what());
  } catch (const std::exception& error) {
    return api.CreateStatus(ORT_EP_FAIL, error.what());
  } catch (...) {
    return api.CreateStatus(ORT_EP_FAIL, "unknown Core AI EP failure");
  }
}

std::string config(const OrtApi& api, const OrtSessionOptions* options, const std::string& key) {
  int exists = 0;
  check(api, api.HasSessionConfigEntry(options, key.c_str(), &exists));
  if (!exists) {
    return {};
  }

  size_t size = 0;
  check(api, api.GetSessionConfigEntry(options, key.c_str(), nullptr, &size));
  std::string value(size, '\0');
  check(api, api.GetSessionConfigEntry(options, key.c_str(), value.data(), &size));
  if (!value.empty() && value.back() == '\0') {
    value.pop_back();
  }
  return value;
}

std::string option(const OrtApi& api, const OrtSessionOptions* options, const char* name) {
  return config(api, options, std::string("ep.") + kName + "." + name);
}

std::vector<size_t> positions(const std::vector<std::string>& wanted,
                              const std::vector<std::string>& boundary) {
  std::vector<size_t> result;
  for (const auto& name : wanted) {
    const auto it = std::find(boundary.begin(), boundary.end(), name);
    if (it == boundary.end()) {
      throw std::runtime_error("fused node I/O does not contain " + name);
    }
    result.push_back(static_cast<size_t>(it - boundary.begin()));
  }
  return result;
}

struct ComputeInfo : OrtNodeComputeInfo {
  const OrtApi& api;
  RuntimeSignature graph;
  Artifact artifact;
  std::vector<size_t> input_positions, output_positions;
  std::shared_ptr<LoadedContext> context_owner;
  bool cpu_only;
  bool release_after_run;
  std::unique_ptr<BoundaryCapture> trace;
  std::mutex model_mutex;
  std::unique_ptr<RuntimeModel> model;

  ComputeInfo(const OrtApi& api, RuntimeSignature graph, Artifact artifact, const OrtNode* fused,
              bool cpu_only, bool deferred = false, std::shared_ptr<LoadedContext> owner = {},
              bool release_after_run = false)
      : OrtNodeComputeInfo{}, api(api), graph(std::move(graph)), artifact(std::move(artifact)),
        input_positions(positions(this->graph.inputs, node_names(api, fused, true))),
        output_positions(positions(this->graph.outputs, node_names(api, fused, false))),
        context_owner(std::move(owner)), cpu_only(cpu_only), release_after_run(release_after_run) {
    if (!deferred && !release_after_run) {
      model =
          std::make_unique<RuntimeModel>(this->artifact.path, this->artifact.function, cpu_only);
    }

    ort_version_supported = ORT_API_VERSION;
    CreateState = [](OrtNodeComputeInfo* self, OrtNodeComputeContext*,
                     void** state) noexcept -> OrtStatus* {
      *state = self;
      return nullptr;
    };
    ReleaseState = [](OrtNodeComputeInfo*, void*) {};
    Compute = [](OrtNodeComputeInfo* base, void*,
                 OrtKernelContext* context) noexcept -> OrtStatus* {
      auto& self = *static_cast<ComputeInfo*>(base);
      return guarded(self.api, [&] { self.compute(context); });
    };
  }

  void compute(OrtKernelContext* context) {
    std::vector<CoreAITensor> inputs, outputs;
    uint64_t input_bytes = 0, output_bytes = 0;
    for (size_t i = 0; i < graph.inputs.size(); ++i) {
      const auto& spec = graph.values.at(graph.inputs[i]);
      const OrtValue* tensor = nullptr;
      check(api, api.KernelContext_GetInput(context, input_positions[i], &tensor));
      if (!tensor) {
        throw std::runtime_error("null ORT input");
      }

      OrtTensorTypeAndShapeInfo* info = nullptr;
      check(api, api.GetTensorTypeAndShape(tensor, &info));
      std::unique_ptr<OrtTensorTypeAndShapeInfo, decltype(api.ReleaseTensorTypeAndShapeInfo)> owner(
          info, api.ReleaseTensorTypeAndShapeInfo);
      ONNXTensorElementDataType dtype;
      size_t rank = 0, bytes = 0;
      check(api, api.GetTensorElementType(info, &dtype));
      check(api, api.GetDimensionsCount(info, &rank));
      if (dtype != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || rank != spec.shape.size()) {
        throw std::runtime_error("ORT input dtype/rank mismatch");
      }
      Shape shape(rank);
      check(api, api.GetDimensions(info, shape.data(), rank));
      check(api, api.GetTensorSizeInBytes(tensor, &bytes));
      if (shape != spec.shape || bytes != element_count(spec.shape) * sizeof(float)) {
        throw std::runtime_error("ORT input shape/bytes mismatch");
      }

      const void* data = nullptr;
      check(api, api.GetTensorData(tensor, &data));
      inputs.push_back({artifact.inputs[i].c_str(), spec.shape.data(), spec.shape.size(),
                        const_cast<void*>(data), bytes});
      input_bytes += bytes;
    }

    for (size_t i = 0; i < graph.outputs.size(); ++i) {
      const auto& spec = graph.values.at(graph.outputs[i]);
      OrtValue* tensor = nullptr;
      check(api, api.KernelContext_GetOutput(context, output_positions[i], spec.shape.data(),
                                             spec.shape.size(), &tensor));
      void* data = nullptr;
      check(api, api.GetTensorMutableData(tensor, &data));
      const auto bytes = element_count(spec.shape) * sizeof(float);
      outputs.push_back(
          {artifact.outputs[i].c_str(), spec.shape.data(), spec.shape.size(), data, bytes});
      output_bytes += bytes;
    }

    std::filesystem::path capture_folder;
    if (trace) {
      capture_folder = trace->begin(inputs, input_positions);
    }

    {
      std::lock_guard lock(model_mutex);
      if (release_after_run) {
        RuntimeModel transient(artifact.path, artifact.function, cpu_only);
        transient.run(inputs, outputs);
      } else {
        if (!model) {
          model = std::make_unique<RuntimeModel>(artifact.path, artifact.function, cpu_only);
        }
        model->run(inputs, outputs);
      }
    }

    if (trace) {
      trace->finish(capture_folder, outputs, output_positions);
    }
    ++runs;
    incoming_bytes += input_bytes;
    outgoing_bytes += output_bytes;
  }
};

struct Ep : OrtEp {
  const OrtApi& api;
  const OrtEpApi& ep_api;
  std::unique_ptr<Catalog> catalog;
#ifdef COREAI_HAS_NATIVE_COMPILER
  std::unique_ptr<NativeCache> native_cache;
#endif
  std::filesystem::path capture;
  std::filesystem::path assignment_dir, boundary_dir;
  bool cpu_only = false;
  bool release_after_run = false;
  bool capture_full_only = false, capture_regions_only = false;
  bool context_enabled = false, context_embedded = false;
  std::filesystem::path context_path;
  std::string context_prefix;
  std::map<std::string, std::shared_ptr<LoadedContext>> contexts;

  Ep(const OrtApi& api, const OrtSessionOptions* options)
      : OrtEp{}, api(api), ep_api(*api.GetEpApi()) {
    const auto manifest = option(api, options, "artifact_manifest");
    const auto mode = option(api, options, "compile_mode");
    const auto cache_directory = option(api, options, "cache_dir");
    if (!mode.empty() && mode != "precompiled_only" && mode != "native") {
      throw std::runtime_error("compile_mode must be precompiled_only or native");
    }
    if (mode == "native") {
      if (cache_directory.empty()) {
        throw std::runtime_error("native compile_mode requires cache_dir");
      }
      if (!manifest.empty()) {
        throw std::runtime_error("artifact_manifest cannot be combined with native compile_mode");
      }
#ifdef COREAI_HAS_NATIVE_COMPILER
      native_cache = std::make_unique<NativeCache>(cache_directory);
#else
      throw std::runtime_error("this build does not include native compilation");
#endif
    } else if (!cache_directory.empty()) {
      throw std::runtime_error("cache_dir requires native compile_mode");
    }
    if (!manifest.empty()) {
      catalog = std::make_unique<Catalog>(manifest);
    }

    const auto capture_scope = option(api, options, "capture_scope");
    if (!capture_scope.empty() && capture_scope != "all" && capture_scope != "full" &&
        capture_scope != "regions") {
      throw std::runtime_error("capture_scope must be all, full or regions");
    }
    capture_full_only = capture_scope == "full";
    capture_regions_only = capture_scope == "regions";
    if (capture_regions_only && (!catalog || catalog->regions().empty())) {
      throw std::runtime_error("regions capture requires a named-region catalog");
    }
    if (capture_full_only && mode == "native") {
      throw std::runtime_error("full capture scope is preparation-only");
    }
    capture = option(api, options, "capture_dir");
    boundary_dir = option(api, options, "boundary_dir");
    assignment_dir = option(api, options, "assignment_dir");
    if (capture_regions_only && capture.empty()) {
      throw std::runtime_error("regions capture requires capture_dir");
    }
    if (!capture.empty()) {
      std::filesystem::create_directories(capture);
    }

    const auto policy = option(api, options, "compute_policy");
    if (!policy.empty() && policy != "cpu_only" && policy != "default") {
      throw std::runtime_error("compute_policy must be default or cpu_only");
    }
    cpu_only = policy == "cpu_only";
    const auto model_cache = option(api, options, "model_cache");
    if (!model_cache.empty() && model_cache != "retain" && model_cache != "per_run") {
      throw std::runtime_error("model_cache must be retain or per_run");
    }
    release_after_run = model_cache == "per_run";

    const auto enabled = config(api, options, "ep.context_enable");
    const auto embedded = config(api, options, "ep.context_embed_mode");
    if ((!enabled.empty() && enabled != "0" && enabled != "1") ||
        (!embedded.empty() && embedded != "0" && embedded != "1")) {
      throw std::runtime_error("context enable/embed options must be 0 or 1");
    }
    context_enabled = enabled == "1";
    context_embedded = embedded == "1";
#if ORT_API_VERSION < 27
    if (context_enabled) {
      throw std::runtime_error(
          "EPContext export is not enabled in the ORT API 25 runtime-only build");
    }
#endif
    if (context_enabled && catalog && !catalog->regions().empty()) {
      throw ContextError("EPContext export for named-region catalogs is not enabled");
    }
    context_path = config(api, options, "ep.context_file_path");
    context_prefix = config(api, options, "ep.context_node_name_prefix");

    ort_version_supported = ORT_API_VERSION;
    GetName = [](const OrtEp*) noexcept { return kName; };
#if ORT_API_VERSION >= 27
    GetCompiledModelCompatibilityInfo = [](OrtEp*, const OrtGraph*) noexcept {
      return kContextCompatibility;
    };
#endif
    IsConcurrentRunSupported = [](OrtEp*, bool* supported) noexcept -> OrtStatus* {
      *supported = false;
      return nullptr;
    };
    GetCapability = [](OrtEp* base, const OrtGraph* graph,
                       OrtEpGraphSupportInfo* support) noexcept -> OrtStatus* {
      auto& self = *static_cast<Ep*>(base);
      return guarded(self.api, [&] { self.capability(graph, support); });
    };
    Compile = [](OrtEp* base, const OrtGraph** graphs, const OrtNode** fused, size_t count,
                 OrtNodeComputeInfo** infos, OrtNode** context_nodes) noexcept -> OrtStatus* {
      auto& self = *static_cast<Ep*>(base);
      return guarded(self.api, [&] {
        for (size_t i = 0; i < count; ++i) {
          infos[i] = nullptr;
          if (self.context_enabled) {
            context_nodes[i] = nullptr;
          }
        }
        // Resolve every boundary/artifact before publishing compute infos.
        // Normal graphs load models here; context workflows defer loading to
        // Compute, so export and structural validation need no specialization.
        std::vector<Graph> assigned;
        std::vector<RuntimeSignature> boundaries;
        std::vector<Artifact> artifacts;
        std::vector<std::shared_ptr<LoadedContext>> owners;
        for (size_t i = 0; i < count; ++i) {
          size_t node_count = 0;
          check(self.api, self.api.Graph_GetNumNodes(graphs[i], &node_count));
          std::vector<const OrtNode*> source_nodes(node_count);
          check(self.api,
                self.api.Graph_GetNodes(graphs[i], source_nodes.data(), source_nodes.size()));
          if (source_nodes.size() == 1 && is_context_node(self.api, source_nodes[0])) {
            auto [entry, owner] = self.restore_context(graphs[i], source_nodes[0]);
            record_assignment(self.api, self.assignment_dir, source_nodes, fused[i],
                              entry.artifact);
            boundaries.emplace_back(entry.graph);
            if (self.context_enabled) {
              assigned.push_back(std::move(entry.graph));
            }
            artifacts.push_back(std::move(entry.artifact));
            owners.push_back(std::move(owner));
            continue;
          }

          auto graph = read_graph(self.api, graphs[i], self.context_enabled);
          if (!self.capture.empty()) {
            const auto directory = self.capture / "compile";
            std::filesystem::create_directories(directory);
            write_text(directory / (graph.fingerprint() + ".json"), graph.json().dump(2) + "\n");
          }
          std::optional<Artifact> artifact;
#ifdef COREAI_HAS_NATIVE_COMPILER
          if (self.native_cache) {
            auto result = self.native_cache->get_or_create(graph);
            if (result.hit)
              ++cache_hits;
            else
              ++generated_assets;
            if (result.repaired)
              ++repaired_entries;
            artifact = std::move(result.artifact);
          } else
#endif
          {
            if (!self.catalog)
              throw std::runtime_error("no artifact catalog");
            artifact = self.catalog->find(graph);
          }
          if (!artifact)
            throw std::runtime_error(
                "assigned graph has no matching Core AI artifact: snapshot=" + graph.fingerprint() +
                ", catalog=" + graph.catalog_fingerprint());
          record_assignment(self.api, self.assignment_dir, source_nodes, fused[i], *artifact);
          boundaries.emplace_back(graph);
          if (self.context_enabled)
            assigned.push_back(std::move(graph));
          artifacts.push_back(std::move(*artifact));
          owners.push_back(nullptr);
        }

        std::vector<std::unique_ptr<OrtNode, decltype(self.api.ReleaseNode)>> staged_context;
        if (self.context_enabled && count) {
          const auto output = self.context_output_path(graphs[0]);
          if (std::filesystem::exists(output))
            throw std::runtime_error("EPContext output model already exists");
          std::vector<ContextPartition> entries;
          for (size_t i = 0; i < count; ++i)
            entries.push_back({assigned[i], artifacts[i]});
          std::string external_content;
          std::filesystem::path external;
          if (!self.context_embedded) {
            external_content = encode_context(entries);
            external = output.parent_path() / (output.stem().string() + "_coreai.bin");
          }
          for (size_t i = 0; i < count; ++i) {
            const auto content =
                self.context_embedded ? encode_context({entries[i]}) : external_content;
            staged_context.emplace_back(
                make_context_node(self.api, fused[i], assigned[i],
                                  self.context_embedded ? content : external.filename().string(),
                                  self.context_embedded, context_digest(content),
                                  self.context_prefix),
                self.api.ReleaseNode);
          }
          if (!self.context_embedded)
            publish_context(external, external_content);
        }

        std::vector<std::unique_ptr<ComputeInfo>> staged;
        for (size_t i = 0; i < count; ++i) {
          staged.push_back(std::make_unique<ComputeInfo>(
              self.api, std::move(boundaries[i]), std::move(artifacts[i]), fused[i], self.cpu_only,
              self.context_enabled || owners[i] != nullptr, owners[i], self.release_after_run));
          if (!self.boundary_dir.empty())
            staged.back()->trace = std::make_unique<BoundaryCapture>(
                self.boundary_dir, node_names(self.api, fused[i], true),
                node_names(self.api, fused[i], false));
        }
        for (size_t i = 0; i < count; ++i)
          infos[i] = staged[i].release();
        for (size_t i = 0; i < staged_context.size(); ++i)
          context_nodes[i] = staged_context[i].release();
        compiled += count;
      });
    };
    ReleaseNodeComputeInfos = [](OrtEp*, OrtNodeComputeInfo** infos, size_t count) noexcept {
      for (size_t i = 0; i < count; ++i) {
        delete static_cast<ComputeInfo*>(infos[i]);
        infos[i] = nullptr;
      }
    };
  }

  std::filesystem::path context_output_path(const OrtGraph* source) const {
    if (!context_path.empty()) {
      return std::filesystem::absolute(context_path);
    }
    const ORTCHAR_T* path = nullptr;
    check(api, api.Graph_GetModelPath(source, &path));
    if (!path || !*path) {
      throw ContextError("EPContext export from memory requires ep.context_file_path");
    }
    const std::filesystem::path input(path);
    return std::filesystem::absolute(input.parent_path() / (input.stem().string() + "_ctx.onnx"));
  }

  std::pair<ContextPartition, std::shared_ptr<LoadedContext>>
  restore_context(const OrtGraph* source, const OrtNode* node) {
    try {
      if (context_string(api, node, "source") != kName) {
        throw std::runtime_error("foreign EPContext source");
      }
      if (context_integer(api, node, "main_context") != 1 ||
          context_string(api, node, "ep_sdk_version") != kContextCompatibility) {
        throw std::runtime_error("incompatible Core AI EPContext node");
      }
      const auto embedded = context_integer(api, node, "embed_mode");
      if (embedded != 0 && embedded != 1) {
        throw std::runtime_error("invalid context embed_mode");
      }
      const auto notes = nlohmann::json::parse(context_string(api, node, "notes"));
      if (!notes.at("schema_version").is_number_integer() || notes.at("schema_version") != 1) {
        throw std::runtime_error("incompatible context notes");
      }
      auto content = context_string(api, node, "ep_cache_context");
      if (!embedded) {
        const ORTCHAR_T* path = nullptr;
        check(api, api.Graph_GetModelPath(source, &path));
        content = read_text(resolve_context_path(
            context_path.empty() ? std::filesystem::path(path ? path : "") : context_path,
            content));
      }
      const auto digest = context_digest(content);
      if (notes.at("sha256") != digest) {
        throw std::runtime_error("Core AI context payload checksum mismatch");
      }
      auto found = contexts.find(digest);
      if (found == contexts.end()) {
        found = contexts.emplace(digest, std::make_shared<LoadedContext>(content)).first;
      }
      const auto& entry = found->second->partition(notes.at("graph"));
      validate_context_boundary(api, node, entry.graph);
      return {entry, found->second};
    } catch (const std::exception& e) {
      throw ContextError(e.what());
    }
  }

  void precompiled_regions(const OrtGraph* source, const std::vector<const OrtNode*>& nodes,
                           OrtEpGraphSupportInfo* support) {
    std::map<std::string, const OrtNode*> producers;
    std::map<const OrtNode*, size_t> ids;
    for (const auto* node : nodes) {
      size_t id = 0;
      check(api, api.Node_GetId(node, &id));
      ids[node] = id;
      for (const auto& name : node_names(api, node, false)) {
        if (!name.empty()) {
          producers.emplace(name, node);
        }
      }
    }

    std::vector<std::vector<const OrtNode*>> selected;
    std::vector<Partition> plan;
    nlohmann::json diagnostics;
    if (!capture.empty()) {
      diagnostics = nlohmann::json::array();
    }
    for (const auto& region : catalog->regions()) {
      std::set<const OrtNode*> members;
      bool present = true;
      for (const auto& output : region.node_outputs) {
        auto found = producers.find(output);
        if (found == producers.end()) {
          present = false;
          break;
        }
        members.insert(found->second);
      }
      if (!present) {
        continue;
      }

      std::vector<const OrtNode*> ordered;
      for (auto* node : nodes) {
        if (members.contains(node)) {
          ordered.push_back(node);
        }
      }
      OrtGraph* view = nullptr;
      check(api, api.Graph_GetGraphView(source, ordered.data(), ordered.size(), &view));
      std::unique_ptr<OrtGraph, decltype(api.ReleaseGraph)> owner(view, api.ReleaseGraph);
      std::optional<Graph> graph;
      try {
        graph = read_graph(api, view);
      } catch (const std::runtime_error&) {
        continue;
      }
      if (graph->catalog_fingerprint() != region.key || !catalog->find(*graph)) {
        continue;
      }
      if (!capture.empty()) {
        diagnostics.push_back({{"key", region.key},
                               {"node_count", ordered.size()},
                               {"inputs", graph->inputs},
                               {"outputs", graph->outputs}});
      }
      Partition group;
      for (auto* node : ordered) {
        group.push_back(ids.at(node));
      }
      plan.push_back(group);
      selected.push_back(std::move(ordered));
    }

    // Validate the joint quotient before claiming any nodes. Independently
    // schedulable regions can form a cycle when contracted together.
    if (!valid_partition_plan(read_dependencies(api, nodes), plan)) {
      throw std::runtime_error("precompiled catalog regions create an invalid partition plan");
    }
    if (!capture.empty()) {
      size_t covered = 0;
      for (const auto& group : plan) {
        covered += group.size();
      }
      write_text(capture / "catalog-plan.json",
                 nlohmann::json{{"regions", diagnostics},
                                {"node_count", nodes.size()},
                                {"covered_nodes", covered},
                                {"complete_coverage", covered == nodes.size()},
                                {"acyclic", true},
                                {"assigned", !capture_regions_only}}
                         .dump(2) +
                     "\n");
    }

    if (capture_regions_only) {
      return;
    }
    for (const auto& region : selected) {
      OrtNodeFusionOptions options{};
      options.ort_version_supported = ORT_API_VERSION;
      options.drop_constant_initializers = true;
      check(api, ep_api.EpGraphSupportInfo_AddNodesToFuse(support, region.data(), region.size(),
                                                          &options));
    }
  }

  bool offer(const OrtGraph* source, const std::vector<const OrtNode*>& nodes,
             OrtEpGraphSupportInfo* support) {
    std::optional<Graph> graph;
    try {
      graph = read_graph(api, source);
    } catch (const std::runtime_error&) {
      return false;
    } // unsupported shape/operator/schema
    if (!capture.empty()) {
      const auto path = capture / (graph->fingerprint() + ".json");
      write_text(path, graph->json().dump(2) + "\n");
      write_text(capture / (graph->fingerprint() + ".mlir"), graph->coreai_mlir());
    }
    if (!catalog || !catalog->find(*graph)) {
      return false;
    }

    OrtNodeFusionOptions options{};
    options.ort_version_supported = ORT_API_VERSION;
    // ORT 1.27's EPContext conversion needs an input type anchor for an
    // inputless graph. Retain actual immutable inputs, without adding user I/O.
    options.drop_constant_initializers = !(context_enabled && graph->inputs.empty());
    check(api,
          ep_api.EpGraphSupportInfo_AddNodesToFuse(support, nodes.data(), nodes.size(), &options));
    return true;
  }
#ifdef COREAI_HAS_NATIVE_COMPILER
  std::optional<Graph> native_candidate(const OrtGraph* source, std::vector<const OrtNode*> nodes,
                                        std::string* rejection = nullptr) {
    OrtGraph* view = nullptr;
    check(api, api.Graph_GetGraphView(source, nodes.data(), nodes.size(), &view));
    std::unique_ptr<OrtGraph, decltype(api.ReleaseGraph)> owner(view, api.ReleaseGraph);
    try {
      auto graph = read_graph(api, view);
      validate_native_graph(graph);
      return graph;
    } catch (const std::runtime_error& error) {
      if (rejection) {
        *rejection = error.what();
      }
      return std::nullopt;
    }
  }

  void native_partitions(const OrtGraph* source, const std::vector<const OrtNode*>& nodes,
                         OrtEpGraphSupportInfo* support, bool assign) {
    auto dependencies = read_dependencies(api, nodes);
    std::map<size_t, const OrtNode*> by_id;
    nlohmann::json diagnostic;
    if (!capture.empty()) {
      diagnostic = {{"schema_version", 1},
                    {"algorithm", "quotient-greedy-v1"},
                    {"assignment", assign ? "native" : "diagnostic_only"},
                    {"nodes", nlohmann::json::array()},
                    { "regions",
                      nlohmann::json::array() }};
    }
    for (size_t i = 0; i < nodes.size(); ++i) {
      by_id.emplace(dependencies[i].id, nodes[i]);
      std::string rejection;
      dependencies[i].supported =
          native_candidate(source, {nodes[i]}, capture.empty() ? nullptr : &rejection).has_value();
      if (capture.empty()) {
        continue;
      }
      const char* op = nullptr;
      check(api, api.Node_GetOperatorType(nodes[i], &op));
      diagnostic["nodes"].push_back({{"id", dependencies[i].id},
                                     {"op", op},
                                     {"supported", dependencies[i].supported},
                                     {"rejection", rejection},
                                     { "consumers",
                                       dependencies[i].consumers }});
    }
    auto pointers = [&](const Partition& region) {
      std::vector<const OrtNode*> result;
      for (const auto id : region) {
        result.push_back(by_id.at(id));
      }
      return result;
    };

    std::vector<Partition> regions;
    // Preserve one region for wholly supported graphs, including independent
    // outputs. Otherwise grow only connected, schedulable supported regions.
    if (!nodes.empty() &&
        std::all_of(dependencies.begin(), dependencies.end(),
                    [](const auto& n) { return n.supported; }) &&
        native_candidate(source, nodes)) {
      Partition whole;
      for (const auto& node : dependencies) {
        whole.push_back(node.id);
      }
      regions.push_back(std::move(whole));
    } else {
      regions = grow_partitions(dependencies, [&](const Partition& candidate) {
        return native_candidate(source, pointers(candidate)).has_value();
      });
    }
    for (const auto& region : regions) {
      const auto selected = pointers(region);
      const auto graph = native_candidate(source, selected);
      if (!graph) {
        throw std::runtime_error("native partition boundary became unsupported");
      }
      if (!capture.empty()) {
        const auto relative = std::filesystem::path("graphs") / (graph->fingerprint() + ".json");
        const auto directory = capture / "partitioning";
        std::filesystem::create_directories(directory / "graphs");
        write_text(directory / relative, graph->json().dump(2) + "\n");
        diagnostic["regions"].push_back({{"nodes", region},
                                         {"snapshot", relative.generic_string()},
                                         {"catalog_fingerprint", graph->catalog_fingerprint()},
                                         {"inputs", graph->inputs},
                                         { "outputs",
                                           graph->outputs }});
      }
      if (assign) {
        OrtNodeFusionOptions options{};
        options.ort_version_supported = ORT_API_VERSION;
        options.drop_constant_initializers = !(context_enabled && graph->inputs.empty());
        check(api, ep_api.EpGraphSupportInfo_AddNodesToFuse(support, selected.data(),
                                                            selected.size(), &options));
      }
    }
    if (!capture.empty()) {
      std::filesystem::create_directories(capture / "partitioning");
      write_text(capture / "partitioning/plan.json", diagnostic.dump(2) + "\n");
    }
  }
#endif
  void capability(const OrtGraph* source, OrtEpGraphSupportInfo* support) {
    const OrtNode* parent = nullptr;
    check(api, api.Graph_GetParentNode(source, &parent));
    if (parent) {
      return; // nested control-flow graphs are outside the initial contract
    }

    size_t count = 0;
    check(api, api.Graph_GetNumNodes(source, &count));
    std::vector<const OrtNode*> nodes(count);
    check(api, api.Graph_GetNodes(source, nodes.data(), count));
    bool has_context = false;
    for (const auto* node : nodes) {
      if (is_context_node(api, node)) {
        has_context = true;
        if (context_string(api, node, "source", false) != kName) {
          continue;
        }
#if ORT_API_VERSION < 27
        throw ContextError("EPContext restore is not enabled in the ORT API 25 runtime-only build");
#endif
        restore_context(source, node);
        OrtNodeFusionOptions options{};
        options.ort_version_supported = ORT_API_VERSION;
        options.drop_constant_initializers = true;
        check(api, ep_api.EpGraphSupportInfo_AddNodesToFuse(support, &node, 1, &options));
      }
    }
    if (has_context) {
      return;
    }

    if (catalog && !catalog->regions().empty()) {
      precompiled_regions(source, nodes, support);
      return;
    }
#ifdef COREAI_HAS_NATIVE_COMPILER
    if (native_cache || (!capture.empty() && !capture_full_only)) {
      native_partitions(source, nodes, support, native_cache != nullptr);
      if (native_cache) {
        return;
      }
    }
#endif
    if (count && offer(source, nodes, support)) {
      return;
    }
    if (capture_full_only) {
      return;
    }

    // Precompiled catalogs keep the existing full-graph / singleton contract.
    for (const auto* node : nodes) {
      OrtGraph* view = nullptr;
      check(api, api.Graph_GetGraphView(source, &node, 1, &view));
      std::unique_ptr<OrtGraph, decltype(api.ReleaseGraph)> owner(view, api.ReleaseGraph);
      offer(view, {node}, support);
    }
  }
};

struct Factory : OrtEpFactory {
  const OrtApi& api;

  Factory(const OrtApi& api) : OrtEpFactory{}, api(api) {
    ort_version_supported = ORT_API_VERSION;
    GetName = [](const OrtEpFactory*) noexcept { return kName; };
    GetVendor = [](const OrtEpFactory*) noexcept { return "onnx_coreai_ep project"; };
    GetVendorId = [](const OrtEpFactory*) noexcept -> uint32_t { return 0; };
    GetVersion = [](const OrtEpFactory*) noexcept { return "0.1.0"; };
    ValidateCompiledModelCompatibilityInfo =
        [](OrtEpFactory*, const OrtHardwareDevice* const*, size_t, const char* info,
           OrtCompiledModelCompatibility* result) noexcept -> OrtStatus* {
      *result = info && std::strcmp(info, kContextCompatibility) == 0
                    ? OrtCompiledModelCompatibility_EP_SUPPORTED_OPTIMAL
                    : OrtCompiledModelCompatibility_EP_UNSUPPORTED;
      return nullptr;
    };
    CreateAllocator = [](OrtEpFactory*, const OrtMemoryInfo*, const OrtKeyValuePairs*,
                         OrtAllocator** result) noexcept -> OrtStatus* {
      *result = nullptr;
      return nullptr;
    };
    ReleaseAllocator = [](OrtEpFactory*, OrtAllocator*) noexcept {};
    CreateDataTransfer = [](OrtEpFactory*, OrtDataTransferImpl** result) noexcept -> OrtStatus* {
      *result = nullptr;
      return nullptr;
    };
    IsStreamAware = [](const OrtEpFactory*) noexcept { return false; };
    CreateSyncStreamForDevice = [](OrtEpFactory*, const OrtMemoryDevice*, const OrtKeyValuePairs*,
                                   OrtSyncStreamImpl** result) noexcept -> OrtStatus* {
      *result = nullptr;
      return nullptr;
    };
    GetNumCustomOpDomains = [](OrtEpFactory*, size_t* count) noexcept -> OrtStatus* {
      *count = 0;
      return nullptr;
    };
    GetCustomOpDomains = [](OrtEpFactory*, OrtCustomOpDomain**, size_t) noexcept -> OrtStatus* {
      return nullptr;
    };
    GetSupportedDevices = [](OrtEpFactory* base, const OrtHardwareDevice* const* devices,
                             size_t count, OrtEpDevice** output, size_t capacity,
                             size_t* written) noexcept -> OrtStatus* {
      auto& self = *static_cast<Factory*>(base);
      *written = 0;
      return guarded(self.api, [&] {
        if (!coreai_bridge_available() || !capacity) {
          return;
        }
        // Host device anchors CPU tensor I/O; Core AI internally chooses accelerators.
        for (size_t i = 0; i < count; ++i) {
          if (self.api.HardwareDevice_Type(devices[i]) == OrtHardwareDeviceType_CPU) {
            check(self.api, self.api.GetEpApi()->CreateEpDevice(&self, devices[i], nullptr, nullptr,
                                                                &output[0]));
            *written = 1;
            return;
          }
        }
      });
    };
    CreateEp = [](OrtEpFactory* base, const OrtHardwareDevice* const*,
                  const OrtKeyValuePairs* const*, size_t count, const OrtSessionOptions* options,
                  const OrtLogger*, OrtEp** output) noexcept -> OrtStatus* {
      auto& self = *static_cast<Factory*>(base);
      *output = nullptr;
      return guarded(self.api, [&] {
        if (count != 1) {
          throw std::runtime_error("Core AI EP requires exactly one host device");
        }
        *output = new Ep(self.api, options);
      });
    };
    ReleaseEp = [](OrtEpFactory*, OrtEp* ep) noexcept { delete static_cast<Ep*>(ep); };
  }
};
} // namespace
} // namespace coreai_ep

extern "C" __attribute__((visibility("default"))) OrtStatus*
CreateEpFactories(const char*, const OrtApiBase* base, const OrtLogger*, OrtEpFactory** factories,
                  size_t capacity, size_t* count) {
  *count = 0;
  const auto* api = base->GetApi(ORT_API_VERSION);
  if (!api) {
    return base->GetApi(1)->CreateStatus(ORT_FAIL, ("This Core AI EP build requires ORT C API " +
                                                    std::to_string(ORT_API_VERSION) + " or later")
                                                       .c_str());
  }
  return coreai_ep::guarded(*api, [&] {
    if (!capacity) {
      throw std::runtime_error("factory output capacity is zero");
    }
    factories[0] = new coreai_ep::Factory(*api);
    *count = 1;
  });
}

extern "C" __attribute__((visibility("default"))) OrtStatus*
ReleaseEpFactory(OrtEpFactory* factory) {
  delete static_cast<coreai_ep::Factory*>(factory);
  return nullptr;
}

extern "C" __attribute__((visibility("default"))) void coreai_ep_get_stats(CoreAIEpStats* stats) {
  if (stats) {
    *stats = {coreai_ep::compiled.load(), coreai_ep::runs.load(), coreai_ep::incoming_bytes.load(),
              coreai_ep::outgoing_bytes.load()};
  }
}

extern "C" __attribute__((visibility("default"))) void
coreai_ep_get_compile_stats_v1(CoreAICompileStatsV1* stats) {
  if (stats) {
    *stats = {coreai_ep::generated_assets.load(), coreai_ep::cache_hits.load(),
              coreai_ep::repaired_entries.load()};
  }
}
