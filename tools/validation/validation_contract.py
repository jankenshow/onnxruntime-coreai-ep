"""Host side of the v2 FP32 validation contract. All expected checks come from the request and ONNX."""
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import struct

import numpy as np
import onnx
from google.protobuf.unknown_fields import UnknownFieldSet

PROFILES = {"fp32-small-v1": (1e-5, 1e-4), "fp32-model-v1": (1e-3, 1e-3)}
POLICIES = {"cpu_only", "default"}
ROLES = {
    "ep_numeric": ("ort_ep", "onnx_cpu", "numeric"),
    "native_conversion": ("coreai_direct", "onnx_cpu", "numeric"),
    "ep_identity": ("ort_ep", "coreai_direct", "bits"),
    "direct_repeat": ("coreai_direct", "coreai_direct", "bits"),
    "ep_repeat": ("ort_ep", "ort_ep", "bits"),
}


class ContractError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise ContractError(message)


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def resource(root, name):
    require(
        isinstance(name, str) and name and not Path(name).is_absolute(),
        "invalid resource name",
    )
    path = (root / name).resolve()
    require(
        path.is_relative_to(root.resolve()) and path.is_file(),
        f"missing or external resource: {name}",
    )
    return path


def asset_hash(root, directory):
    require(
        directory.is_dir()
        and directory.resolve().is_relative_to(root.resolve())
        and not directory.is_symlink(),
        "invalid asset directory",
    )

    files = []
    for path in directory.rglob("*"):
        require(not path.is_symlink(), "asset symlink")
        if path.is_file():
            files.append(path.relative_to(directory))
    # Match coreai_ep::directory_hash (lexicographic filesystem path components and UTF-8 JSON).
    entries = [[name.as_posix(), file_hash(directory / name)] for name in sorted(files)]
    return hashlib.sha256(
        json.dumps(entries, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def index_by(items, field):
    result = {}
    require(isinstance(items, list), f"expected list for {field}")
    for item in items:
        key = item[field]
        require(
            isinstance(key, str) and key and key not in result,
            f"invalid or duplicate {field}: {key}",
        )
        result[key] = item
    return result


def io_spec(value, spec):
    tensor = value.type.tensor_type
    require(
        tensor.elem_type == onnx.TensorProto.FLOAT
        and tensor.HasField("shape")
        and spec["dtype"] == "float32",
        f"FP32 tensor required: {value.name}",
    )

    dims = tensor.shape.dim
    shape = spec["shape"]
    require(
        isinstance(shape, list)
        and len(shape) == len(dims)
        and all(
            type(n) is int
            and n > 0
            and (not d.HasField("dim_value") or n == d.dim_value)
            for d, n in zip(dims, shape)
        ),
        f"shape mismatch: {value.name}",
    )


def inline_bytes(spec):
    data = spec["data"]
    count = math.prod(spec["shape"])
    if isinstance(data, bytes):  # Already canonicalized by load_suite.
        require(len(data) == count * 4, "input byte count mismatch")
        return data
    require(isinstance(data, list) and len(data) == count, "invalid inline FP32 data")

    def number(value):
        require(type(value) in (int, float), "invalid inline FP32 value")
        if type(value) is int and value.bit_length() > 53:
            # Round integers directly to 24 significant bits, ties to even. A
            # conversion through binary64 can lose the bit deciding the tie.
            require(value.bit_length() <= 128, "inline integer outside FP32 range")
            step = 1 << (value.bit_length() - 24)
            quotient, remainder = divmod(value, step)
            if 2 * remainder > step or (2 * remainder == step and quotient % 2):
                quotient += 1
            value = quotient * step
        return value

    with np.errstate(over="ignore"):
        values = np.fromiter((number(v) for v in data), dtype="<f4", count=count)
    require(np.isfinite(values).all(), "invalid inline FP32 data")
    return values.tobytes()


def tensor_hash(root, spec):
    require(("data_file" in spec) != ("data" in spec), "expected one input storage")
    count = math.prod(spec["shape"])
    if "data_file" in spec:
        path = resource(root, spec["data_file"])
        require(path.stat().st_size == count * 4, "input byte count mismatch")
        return file_hash(path)
    return hashlib.sha256(inline_bytes(spec)).hexdigest()


def model_tensors(message):
    # Visit protobuf message fields, including sparse values/indices, nested
    # graphs, function bodies and default attributes. Never materialize raw_data.
    require(
        not UnknownFieldSet(message),
        f"unrecognized ONNX fields in {message.DESCRIPTOR.full_name}",
    )
    if isinstance(message, onnx.TensorProto):
        yield message
        return
    for field, value in message.ListFields():
        if field.message_type is not None:
            for child in value if field.is_repeated else (value,):
                yield from model_tensors(child)


def external_locations(model):
    locations = set()
    for tensor in model_tensors(model):
        external = onnx.external_data_helper.uses_external_data(tensor)
        require(
            external or not tensor.external_data, "unexpected external weights metadata"
        )
        if external:
            names = [
                item.value for item in tensor.external_data if item.key == "location"
            ]
            require(
                len(names) == 1 and names[0] and not Path(names[0]).is_absolute(),
                "invalid external weights location",
            )
            locations.add(names[0])
    return locations


def read_model_resources(root, name):
    """Identify the prepared ONNX model and its external weights in the fixture."""
    path = resource(root, name)
    source = onnx.load(path, load_external_data=False)
    # ONNX resolves external defaults relative to the supplied filename, including
    # when that filename is an in-fixture symlink to the protobuf.
    weights = {
        loc: file_hash(resource(root, str(Path(name).parent / loc)))
        for loc in external_locations(source)
    }
    return root / name, source, {"onnx": file_hash(path), "weights": weights}


def read_model(root, name):
    path, source, resources = read_model_resources(root, name)
    return path, source, digest(resources)


def input_receipt(root, path, source, inputs):
    declarations = {v.name: v for v in source.graph.input}
    defaults = {v.name: v for v in source.graph.initializer}
    sparse = {s.values.name: s for s in source.graph.sparse_initializer}
    require(defaults.keys().isdisjoint(sparse), "ambiguous initializer")
    supplied = index_by(inputs, "name")
    require(
        declarations.keys() - defaults.keys() - sparse.keys()
        <= supplied.keys()
        <= declarations.keys(),
        "invalid supplied inputs",
    )

    feeds = []
    for name, value in declarations.items():
        if name in supplied:
            spec = supplied[name]
            io_spec(value, spec)
            feeds.append(
                dict(
                    name=name,
                    dtype=spec["dtype"],
                    shape=spec["shape"],
                    sha256=tensor_hash(root, spec),
                )
            )
        elif name in sparse:
            default = sparse[name]
            spec = dict(name=name, dtype="float32", shape=list(default.dims))
            io_spec(value, spec)
            require(
                default.values.data_type == onnx.TensorProto.FLOAT
                and default.indices.data_type == onnx.TensorProto.INT64,
                "invalid sparse initializer type",
            )
            # Hash COO storage directly so a sparse default never needs a dense allocation.
            parts = []
            for tensor, dtype in ((default.indices, "<i8"), (default.values, "<f4")):
                data = onnx.numpy_helper.to_array(
                    tensor, base_dir=str(path.parent)
                ).astype(dtype, copy=False)
                parts.append(
                    [list(data.shape), hashlib.sha256(data.tobytes()).hexdigest()]
                )
            feeds.append(
                dict(spec, supplied=False, default_sparse_sha256=digest(parts))
            )
        else:
            default = onnx.numpy_helper.to_array(
                defaults[name], base_dir=str(path.parent)
            )
            spec = dict(name=name, dtype="float32", shape=list(default.shape))
            io_spec(value, spec)
            require(default.dtype == np.float32, "invalid initializer type for " + name)
            feeds.append(
                dict(
                    spec,
                    supplied=False,
                    default_sha256=hashlib.sha256(
                        default.astype("<f4", copy=False).tobytes()
                    ).hexdigest(),
                )
            )
    return feeds


def cpu_inputs(root, job):
    path, source, identity = read_model(root, job["model"])
    feeds = input_receipt(root, path, source, job["inputs"])
    return digest([identity, feeds]), supplied_hashes(feeds)


def supplied_hashes(feeds):
    return {f["name"]: f["sha256"] for f in feeds if "sha256" in f}


def cpu_input_identity(root, job):
    return cpu_inputs(root, job)[0]


@dataclass
class Case:
    model: dict
    run: dict
    identity: str
    cpu_identity: str
    region_models: dict
    assignments: dict
    assets: dict
    input_hashes: dict

    @property
    def key(self):
        return self.model["name"], self.run["input_id"]


def suite_models(suite):
    require(
        type(suite["schema_version"]) is int and suite["schema_version"] == 2,
        "expected v2 fixture",
    )
    require(
        "purpose" not in suite or suite["purpose"] == "cpu_baseline",
        "unknown v2 fixture purpose",
    )
    require(
        isinstance(suite.get("validation_id"), str)
        and suite["validation_id"]
        and suite.get("reference_role") == "onnx_cpu",
        "expected onnx_cpu reference",
    )
    models = index_by(suite["models"], "name")
    require(models, "empty suite")
    return models.values()


def model_runs(root, model, path, source, identity):
    runs = index_by(model["runs"], "input_id")
    require(runs, "no inputs scheduled")
    for run in runs.values():
        run = dict(
            run,
            inputs=[
                dict(t, data=inline_bytes(t)) if "data" in t else t
                for t in run["inputs"]
            ],
        )
        feeds = input_receipt(root, path, source, run["inputs"])
        outputs = index_by(run["outputs"], "name")
        require(
            list(outputs) == [v.name for v in source.graph.output] and outputs,
            "public output order/count mismatch",
        )
        for value in source.graph.output:
            io_spec(value, outputs[value.name])
        yield run, digest([identity, feeds]), supplied_hashes(feeds)


def load_suite(root, *, suite=None):
    root = root.resolve()
    if suite is None:
        suite = json.loads((root / "suite.json").read_text())
    require(
        suite.get("purpose") != "cpu_baseline",
        "CPU baseline fixture requires --reference-only",
    )
    cases = []
    for model in suite_models(suite):
        path, source, identity = read_model(root, model["model"])
        graph = source.graph
        catalog_path = resource(root, model["catalog"])
        catalog = json.loads(catalog_path.read_text())
        require(catalog["schema_version"] == 2, "expected v2 asset catalog")
        regions = index_by(model["regions"], "id")
        scope = model["scope"]
        require(
            scope in ("full", "mixed", "fallback")
            and (scope == "fallback") == (not regions),
            "scope/partition mismatch",
        )
        require(model["profile_id"] in PROFILES, "unknown numeric profile")
        nodes = [[n.domain, n.op_type, list(n.output)] for n in graph.node]
        require(
            {r["catalog_key"] for r in regions.values()} == set(catalog["entries"]),
            "asset catalog scope mismatch",
        )

        catalog_digest = file_hash(catalog_path)
        region_models = {}
        assigned = []
        assets = {}
        assignments = {}
        for region in regions.values():
            indexes = region["nodes"]
            require(
                indexes
                and all(type(i) is int and 0 <= i < len(nodes) for i in indexes),
                "invalid region nodes",
            )
            assigned.extend(indexes)
            region_nodes = [nodes[i] for i in indexes]
            outputs = list(index_by(region["outputs"], "name"))
            produced = {v for _, _, values in region_nodes for v in values if v}
            require(
                outputs and produced.issuperset(outputs),
                f"region {region['id']} declares outputs not produced by its nodes",
            )

            if scope == "mixed":
                _, local_model, local_identity = read_model(
                    root, region["reference_model"]
                )
                require(
                    [v.name for v in local_model.graph.input]
                    == [t["name"] for t in region["inputs"]]
                    and [v.name for v in local_model.graph.output]
                    == [t["name"] for t in region["outputs"]],
                    "local ONNX boundary mismatch",
                )
                for v, t in zip(local_model.graph.input, region["inputs"]):
                    io_spec(v, t)
                for v, t in zip(local_model.graph.output, region["outputs"]):
                    io_spec(v, t)
                region_models[region["id"]] = local_identity

            entry = catalog["entries"][region["catalog_key"]]
            require(
                asset_hash(root, catalog_path.parent / entry["asset"])
                == entry["sha256"],
                "asset identity mismatch",
            )
            require(
                isinstance(entry["function"], str) and entry["function"],
                "invalid asset function",
            )
            assets[region["id"]] = [entry["sha256"], entry["function"]]
            assignments[region["id"]] = dict(
                outputs=outputs, nodes=region_nodes, asset=assets[region["id"]]
            )
            # GraphIR aliases and output order are part of the catalog identity.
            require(entry["graph_outputs"] == outputs, "region output mismatch")
            for spec in region["outputs"]:
                require(
                    spec["dtype"] == "float32"
                    and all(type(i) is int and i > 0 for i in spec["shape"]),
                    "invalid region output",
                )

        require(len(set(assigned)) == len(assigned), "overlapping regions")
        require(
            bool(nodes) and (len(assigned) == len(nodes)) == (scope == "full"),
            "incomplete/incorrect coverage",
        )

        for run, cpu_identity, hashes in model_runs(
            root, model, path, source, identity
        ):
            require(
                type(run["repeats"]) is int
                and run["repeats"] >= (1 if scope == "fallback" else 2),
                "missing same-input repetitions",
            )
            cases.append(
                Case(
                    model,
                    run,
                    digest([cpu_identity, catalog_digest]),
                    cpu_identity,
                    region_models,
                    assignments,
                    assets,
                    hashes,
                )
            )
    require(cases, "empty suite")
    return suite, cases


def required_checks(case):
    """Map each required comparison key to its independent output size."""
    scope = case.model["scope"]
    regions = [(None, case.run["outputs"], scope == "full")]
    if scope == "mixed":
        regions += [(r["id"], r["outputs"], True) for r in case.model["regions"]]
    checks = {}
    for region, outputs, native in regions:
        for repeat in range(case.run["repeats"]):
            comparisons = ["ep_numeric"] if region is None else []
            if native:
                comparisons += ["native_conversion", "ep_identity"]
                if repeat:
                    comparisons += ["direct_repeat", "ep_repeat"]
            for output in outputs:
                for comparison in comparisons:
                    checks[region, repeat, output["name"], comparison] = math.prod(
                        output["shape"]
                    )
    return checks


def check_numeric_result(check, failures, nonfinite):
    ratio = check.get("max_tolerance_ratio")
    if not failures:
        require(
            type(ratio) in (int, float) and 0 <= ratio <= 1,
            "inconsistent numeric pass ratio",
        )
        return
    if nonfinite:
        require(
            "max_tolerance_ratio" in check and ratio is None,
            "nonfinite failure must have a null ratio",
        )
    else:
        require(
            type(ratio) in (int, float) and 1 < ratio < math.inf,
            "inconsistent numeric fail ratio",
        )

    first = check["first_failure"]

    values = []
    for key in ("actual_bits", "reference_bits"):
        bits = first.get(key)
        require(type(bits) is int and 0 <= bits < 2**32, "invalid FP32 failure bits")
        values.append(struct.unpack("<f", struct.pack("<I", bits))[0])
    actual, reference = values
    if not all(map(math.isfinite, values)):
        require(nonfinite > 0, "nonfinite first failure missing from count")
        return
    atol, rtol = PROFILES[check["profile_id"]]
    delta = abs(actual - reference)
    limit = atol + rtol * abs(reference)
    require(
        failures > nonfinite and delta > limit,
        "first numeric failure is within tolerance",
    )
    if not nonfinite:
        first_ratio = delta / limit
        require(
            first_ratio <= ratio and (failures > 1 or first_ratio == ratio),
            "maximum ratio contradicts first failure",
        )


def partition_signature(group):
    require(isinstance(group, dict), "missing partition boundary/asset binding")
    outputs, asset, nodes = group["outputs"], group["asset"], group["nodes"]
    require(
        isinstance(outputs, list)
        and outputs
        and all(isinstance(v, str) and v for v in outputs)
        and len(set(outputs)) == len(outputs),
        "invalid partition boundary outputs",
    )
    require(
        isinstance(asset, list)
        and len(asset) == 2
        and all(isinstance(v, str) and v for v in asset),
        "invalid compiled asset identity",
    )
    require(
        isinstance(nodes, list)
        and nodes
        and all(
            isinstance(n, list)
            and len(n) == 3
            and isinstance(n[0], str)
            and isinstance(n[1], str)
            and isinstance(n[2], list)
            and any(n[2])
            and all(isinstance(v, str) for v in n[2])
            for n in nodes
        ),
        "invalid partition node identities",
    )
    return sorted(outputs), asset, sorted(nodes)


def policy_status(case, evidence):
    """Recompute the verdict; absent metrics and skipped required checks are errors."""
    require(
        evidence["identity"] == case.identity,
        "model, catalog or input identity mismatch",
    )

    expected = required_checks(case)
    seen = set()
    require(isinstance(evidence["errors"], list), "invalid error list")
    result = 0
    for check in evidence["checks"]:
        key = (
            check["region"],
            check["repeat_index"],
            check["output_name"],
            check["comparison_id"],
        )
        require(
            type(key[1]) is int and key in expected and key not in seen,
            f"unexpected/duplicate check: {key}",
        )
        seen.add(key)
        require(check.get("required", True) is True, "required check marked optional")
        cid = key[-1]
        require(
            tuple(check[k] for k in ("actual_role", "reference_role", "mode"))
            == ROLES[cid]
            and check["profile_id"] == case.model["profile_id"],
            f"comparison role/profile mismatch: {key}",
        )
        if check["status"] in ("error", "not_run"):
            result = 2
            continue

        failures = check["failed_elements"]
        require(
            type(check["elements"]) is int
            and type(failures) is int
            and 0 <= failures <= expected[key]
            and check["elements"] == expected[key]
            and check["status"] == ("fail" if failures else "pass"),
            f"invalid comparison result: {key}",
        )
        first, nonfinite = check["first_failure"], check["nonfinite_elements"]
        require(
            type(nonfinite) is int
            and 0 <= nonfinite <= failures
            and (
                (failures == 0 and first is None)
                or (
                    failures > 0
                    and isinstance(first, dict)
                    and type(first.get("index")) is int
                    and 0 <= first["index"] <= expected[key] - failures
                )
            ),
            "inconsistent failure evidence",
        )

        if check["mode"] == "numeric":
            check_numeric_result(check, failures, nonfinite)
        elif failures:
            a, b = first["actual_bits"], first["reference_bits"]
            require(
                all(type(v) is int and 0 <= v < 2**32 for v in (a, b)),
                "invalid FP32 failure bits",
            )
            finite = all((v & 0x7F800000) != 0x7F800000 for v in (a, b))
            require(
                (finite and a != b and failures > nonfinite)
                or (not finite and nonfinite > 0),
                "inconsistent first bit failure",
            )
        result = max(result, int(failures > 0))
    require(seen == expected.keys(), "missing required check")
    if result == 2 or evidence["errors"]:
        return 2

    if case.model["scope"] == "mixed":
        regions = index_by(case.model["regions"], "id")
        boundaries = evidence["boundaries"]
        seen_boundaries = set()
        repeat_inputs = {}
        for b in boundaries:
            rid, r = b["region"], b["repeat_index"]
            require(
                type(r) is int
                and 0 <= r < case.run["repeats"]
                and (rid, r) not in seen_boundaries,
                "unexpected/duplicate boundary",
            )
            seen_boundaries.add((rid, r))
            inputs = b["captured_inputs"]
            require(
                [{k: v for k, v in t.items() if k != "sha256"} for t in inputs]
                == regions[rid]["inputs"]
                and all(is_hash(t["sha256"]) for t in inputs),
                "boundary input signature mismatch",
            )
            expected_identity = digest([case.region_models[rid], inputs])
            require(
                b["cpu_input_identity"]
                == expected_identity
                == b["direct_input_identity"],
                "local CPU/direct boundary input hash mismatch",
            )
            require(
                repeat_inputs.setdefault(rid, expected_identity) == expected_identity,
                "boundary inputs changed during same-input repetitions",
            )
        require(
            len(seen_boundaries) == len(regions) * case.run["repeats"],
            "missing boundary capture",
        )

    m = evidence["execution"]
    require(m["assets"] == case.assets, "asset identity mismatch")
    require(
        m["input_sha256"] == expected_input_hashes(case), "executed input hash mismatch"
    )
    count = len(case.model["regions"])
    if case.model["scope"] == "full" and count > 1:
        stage_runs = m["direct_stage_runs"]
        require(
            isinstance(stage_runs, dict)
            and stage_runs.keys() == case.assets.keys()
            and all(type(v) is int and v >= 0 for v in stage_runs.values()),
            "invalid direct stage counts",
        )
        if any(v != case.run["repeats"] for v in stage_runs.values()):
            result = 1
    for name in ("partitions", "coreai_runs"):
        require(type(m[name]) is int and m[name] >= 0, "invalid EP counters")

    actual = m["assigned"]
    require(isinstance(actual, list), "invalid compiled partitions")
    coverage = sorted(map(partition_signature, actual)) == sorted(
        map(partition_signature, case.assignments.values())
    )
    if (
        not coverage
        or m["partitions"] != count
        or m["coreai_runs"] != count * case.run["repeats"]
    ):
        result = max(result, 1)
    return result


def expected_input_hashes(case):
    roles = ["ort_ep", "coreai_direct"] if case.model["scope"] == "full" else ["ort_ep"]
    return {role: case.input_hashes for role in roles}


def is_hash(value):
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(c in "0123456789abcdef" for c in value)
    )


def collect(request, suite_hash, cases, reports):
    """A host request (persisted before launch) owns exactly one attempt per policy."""
    require(
        request["schema_version"] == 2
        and request["suite_sha256"] == suite_hash
        and isinstance(request["request_id"], str)
        and request["request_id"],
        "request identity mismatch",
    )
    require(
        isinstance(request["environment"], dict)
        and request["environment_id"] == digest(request["environment"]),
        "wrong reference environment",
    )

    baselines = request["baselines"]
    require(
        isinstance(baselines, dict)
        and baselines.keys() == {c.cpu_identity for c in cases},
        "invalid CPU baseline bindings",
    )
    model_cache = request["model_cache"]
    require(model_cache in ("retain", "per_run"), "invalid requested EP model cache")

    attempts = request["attempts"]
    policies = request["requested_policies"]
    require(
        isinstance(policies, list)
        and len(policies) == len(set(policies))
        and set(policies) == set(attempts),
        "policy attempts differ from original request",
    )
    require(
        isinstance(attempts, dict)
        and attempts
        and attempts.keys() <= POLICIES
        and all(isinstance(v, str) and v for v in attempts.values())
        and len(set(attempts.values())) == len(attempts),
        "invalid requested attempts",
    )

    indexed = index_by(reports, "policy")
    require(indexed.keys() == attempts.keys(), "missing or unexpected policy")
    result = 0
    for policy, record in indexed.items():
        for field in ("request_id", "suite_sha256", "environment_id"):
            require(record[field] == request[field], f"{field} mismatch")
        require(
            record["schema_version"] == 2
            and record["stage"] == "inference"
            and record["attempt_id"] == attempts[policy],
            "wrong policy attempt",
        )

        by_case = {(c["model_id"], c["input_id"]): c for c in record["cases"]}
        require(
            len(by_case) == len(record["cases"])
            and by_case.keys() == {c.key for c in cases},
            "missing/duplicate case",
        )
        for case in cases:
            evidence = by_case[case.key]
            receipt = baselines[case.cpu_identity]
            if receipt is None:
                result = 2
            else:
                require(
                    is_hash(receipt) and evidence.get("baseline_sha256") == receipt,
                    "CPU baseline identity mismatch",
                )
            status = policy_status(case, evidence)
            if status != 2:
                require(
                    evidence["execution"]["model_cache"] == model_cache,
                    "EP model cache setting mismatch",
                )
            result = max(result, status)
    return result
