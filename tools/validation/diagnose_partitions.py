"""Locate FP32 discrepancies at Core AI partition boundaries in a completed Mac v2 run."""
import argparse
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile

import onnx
from onnx import helper

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.common.model_support import runtime_environment, stage_external_weight
from tools.validation.partition_probe import probe_nodes
from tools.validation.validate_v2 import (
    ERRORS,
    compare,
    cpu_baseline,
    environment_info,
    native,
    pipeline_order,
    read_boundary,
    write,
)
from tools.validation.validation_contract import (
    PROFILES,
    digest,
    external_locations,
    file_hash,
    load_suite,
    partition_signature,
    require,
    resource,
)


def declaration(spec):
    return helper.make_tensor_value_info(
        spec["name"], onnx.TensorProto.FLOAT, spec["shape"]
    )


def region_model(source, indexes, inputs, outputs):
    """Extract the original nodes and weights. All runtime boundary values have fixture FP32 specs."""
    nodes = [source.graph.node[i] for i in sorted(indexes)]
    nested = any(a.type in (a.GRAPH, a.GRAPHS) for n in nodes for a in n.attribute)
    require(
        not source.graph.sparse_initializer and not nested,
        "expected a flat graph with dense initializers",
    )

    consumed = {v for n in nodes for v in n.input if v}
    produced = {v for n in nodes for v in n.output if v}
    weights = [v for v in source.graph.initializer if v.name in consumed]
    feeds = {t["name"] for t in inputs}
    weight_names = {v.name for v in weights}
    require(
        feeds.isdisjoint(weight_names) and consumed - produced - weight_names == feeds,
        "slice dependencies differ from the EP boundary",
    )

    graph = helper.make_graph(
        nodes,
        "partition",
        list(map(declaration, inputs)),
        list(map(declaration, outputs)),
        weights,
    )
    return helper.make_model(
        graph,
        ir_version=source.ir_version,
        opset_imports=source.opset_import,
        functions=source.functions,
    )


def original_request(result, root, environment, case, policy):
    request = json.loads((result / "request.json").read_text())
    report = json.loads((result / (policy + ".json")).read_text())
    require(
        report["policy"] == policy
        and policy in request["requested_policies"]
        and request["attempts"][policy] == report["attempt_id"]
        and report["request_id"] == request["request_id"]
        and report["environment_id"] == request["environment_id"] == digest(environment)
        and report["suite_sha256"]
        == request["suite_sha256"]
        == file_hash(root / "suite.json"),
        "product request/fixture/environment mismatch",
    )

    rows = [r for r in report["cases"] if (r["model_id"], r["input_id"]) == case.key]
    require(
        len(rows) == 1
        and not rows[0]["errors"]
        and rows[0]["identity"] == case.identity,
        "missing completed product case for these inputs/assets",
    )
    return request, rows[0]


def capture_ep(case, job, model_cache, policy, build, root, environment, env, work):
    ep = work / "ep"
    obs = native(
        build,
        root,
        dict(
            job,
            role="ort_ep",
            policy=policy,
            catalog=case.model["catalog"],
            model_cache=model_cache,
            capture_boundaries=True,
        ),
        ep,
        env,
    )
    require(
        obs["input_sha256"] == case.input_hashes
        and obs["ort_library_sha256"] == environment["ort_library_sha256"]
        and obs["partitions"] == obs["coreai_runs"] == len(case.assignments)
        and sorted(map(partition_signature, obs["assigned"]))
        == sorted(map(partition_signature, case.assignments.values())),
        "EP execution does not match expected inputs, runtime or partitions",
    )

    captures = {}
    for group in (ep / "tensors/boundaries").iterdir():
        require(
            [p.name for p in group.iterdir()] == ["0"],
            "expected one captured repetition",
        )
        capture = group / "0"
        data = read_boundary(capture)
        key = frozenset(data["outputs"])
        require(key not in captures, "duplicate captured boundary")
        captures[key] = (capture, data)
    require(len(captures) == len(case.assignments), "incorrect number of captures")
    return captures


def tap_cpu_outputs(case, source, job, stages, root, probe, build, env, work):
    run = case.run
    public = {s["name"]: i for i, s in enumerate(run["outputs"])}
    outputs = list(run["outputs"]) + [
        s for r, _ in stages for s in r["outputs"] if s["name"] not in public
    ]
    source.graph.output.extend(declaration(s) for s in outputs[len(public) :])
    tapped = work / "tapped"

    feeds = []
    for t in run["inputs"]:
        spec = t.copy()
        if "data_file" in spec:
            spec["data"] = resource(root, spec.pop("data_file")).read_bytes()
        feeds.append(spec)

    with tempfile.NamedTemporaryFile(dir=probe, suffix=".onnx") as tapped_model:
        tapped_model.write(source.SerializeToString())
        tapped_model.flush()
        obs = native(
            build,
            probe,
            dict(
                job,
                role="onnx_cpu",
                inputs=feeds,
                outputs=outputs,
                model=Path(tapped_model.name).name,
            ),
            tapped,
            env,
        )
    require(
        obs["input_sha256"] == case.input_hashes,
        "tapped ONNX executed different inputs",
    )
    return {s["name"]: tapped / "tensors" / f"0-{i}.bin" for i, s in enumerate(outputs)}


def verify_endpoints(public, baseline, cpu_files, ep_tensors, product_ep):
    for name, i in public.items():
        filename = f"0-{i}.bin"
        require(
            file_hash(baseline / filename) == file_hash(cpu_files[name]),
            "CPU tap changed public output " + name,
        )
        require(
            file_hash(ep_tensors / filename) == file_hash(product_ep / filename),
            "EP capture changed public output " + name,
        )


def compare_regions(
    case, source, specs, stages, captures, cpu_files, probe, build, env, work, report
):
    live_hashes = case.input_hashes.copy()
    public = {s["name"]: i for i, s in enumerate(case.run["outputs"])}
    for i, (region, entry) in enumerate(stages):
        inputs = [specs[n] for n in entry["graph_inputs"]]
        capture, data = captures[frozenset(entry["graph_outputs"])]
        require(
            set(data["inputs"]) == set(entry["graph_inputs"]), "wrong captured inputs"
        )
        for role, expected in (("inputs", inputs), ("outputs", region["outputs"])):
            for s in expected:
                row = data[role][s["name"]]
                require(
                    row["shape"] == s["shape"] and row["dtype"] == s["dtype"],
                    "boundary shape/type mismatch",
                )

        feeds = []
        for s in inputs:
            row = data["inputs"][s["name"]]
            require(
                live_hashes[s["name"]] == row["sha256"],
                "EP boundary received different bytes",
            )
            feeds.append(dict(s, data=(capture / row["file"]).read_bytes()))

        local = region_model(source, region["nodes"], inputs, region["outputs"])
        worker = work / "local" / str(i)
        with tempfile.NamedTemporaryFile(dir=probe, suffix=".onnx") as local_model:
            local_model.write(local.SerializeToString())
            local_model.flush()
            job = dict(
                schema_version=2,
                repeats=1,
                model=Path(local_model.name).name,
                inputs=feeds,
                outputs=region["outputs"],
                role="onnx_cpu",
            )
            obs = native(build, probe, job, worker, env)
        hashes = {t["name"]: live_hashes[t["name"]] for t in inputs}
        require(
            obs["input_sha256"] == hashes,
            "local CPU executed different boundary inputs",
        )

        record = dict(
            asset=Path(entry["asset"]).name,
            region=region["id"],
            input_sha256=hashes,
            outputs=[],
        )
        report["regions"].append(record)
        for j, s in enumerate(region["outputs"]):
            name = s["name"]
            row = data["outputs"][name]
            actual = capture / row["file"]
            live_hashes[name] = row["sha256"]
            if name in public:
                require(
                    row["sha256"]
                    == file_hash(work / "ep/tensors" / f"0-{public[name]}.bin"),
                    "captured boundary differs from public EP output",
                )
            check = {"name": name}
            for mode, reference in (
                ("local", worker / "tensors" / f"0-{j}.bin"),
                ("accumulated", cpu_files[name]),
            ):
                check[mode] = compare(
                    build,
                    actual,
                    reference,
                    math.prod(s["shape"]),
                    "numeric",
                    case.model["profile_id"],
                )
                if (
                    check[mode]["status"] == "fail"
                    and report["first_exceedance"][mode] is None
                ):
                    report["first_exceedance"][mode] = dict(
                        asset=record["asset"], output=name
                    )
            record["outputs"].append(check)

        selected = set(report.get("probe_nodes", [])).intersection(region["nodes"])
        if selected:
            original_ep = {n: capture / t["file"] for n, t in data["outputs"].items()}
            try:
                record["node_probe"] = probe_nodes(
                    source,
                    local,
                    selected,
                    job,
                    build,
                    probe,
                    worker / "probe",
                    env,
                    report["policy"],
                    report["softmax_lowering"],
                    worker / "tensors",
                    original_ep,
                    hashes,
                    case.model["profile_id"],
                    region.get("native_lowering"),
                )
            except ERRORS as error:
                record["node_probe"] = dict(nodes=sorted(selected), error=str(error))
                logs = list((worker / "probe").rglob("execution.log"))
                if logs:
                    shutil.copyfile(
                        max(logs, key=lambda p: p.stat().st_mtime_ns),
                        work.parent / f"probe-{i}.log",
                    )
        shutil.rmtree(worker)


def replay(case, root, build, result, policy, cache, work, report):
    model, run = case.model, case.run
    env = runtime_environment(build)
    environment = environment_info(build, env)
    request, original = original_request(result, root, environment, case, policy)
    atol, rtol = PROFILES[model["profile_id"]]
    report.update(
        atol=atol,
        rtol=rtol,
        asset_source=request["asset_source"],
        environment_id=request["environment_id"],
        softmax_lowering=model.get("softmax_lowering", request.get("softmax_lowering")),
        request_id=request["request_id"],
        attempt_id=request["attempts"][policy],
        case_identity=case.identity,
        input_sha256=case.input_hashes,
        profile=model["profile_id"],
    )

    job = dict(
        schema_version=2,
        repeats=1,
        inputs=run["inputs"],
        outputs=run["outputs"],
        model=model["model"],
    )
    baseline, receipt = cpu_baseline(
        cache, build, root, job, case.cpu_identity, environment, env
    )
    require(
        receipt
        == original["baseline_sha256"]
        == request["baselines"][case.cpu_identity],
        "untapped CPU reference differs from product run",
    )
    report["baseline_sha256"] = receipt

    captures = capture_ep(
        case, job, request["model_cache"], policy, build, root, environment, env, work
    )
    catalog = json.loads((root / model["catalog"]).read_text())["entries"]
    specs = {
        t["name"]: {k: t[k] for k in ("name", "shape", "dtype")} for t in run["inputs"]
    }
    stages = pipeline_order(model["regions"], catalog, specs)
    for r, _ in stages:
        specs.update({s["name"]: s for s in r["outputs"]})

    model_path = Path(model["model"])
    source = onnx.load(root / model_path, load_external_data=False)
    probe_root = work / "model-files"
    probe = probe_root / model_path.parent
    probe.mkdir(parents=True)
    for location in external_locations(source):
        name = Path(location)
        destination = (probe / name).resolve()
        require(
            destination.is_relative_to(probe_root),
            "external weights outside the fixture",
        )
        stage_external_weight(
            resource(root, str(model_path.parent / name)), destination
        )

    cpu_files = tap_cpu_outputs(
        case, source, job, stages, root, probe, build, env, work
    )
    public = {s["name"]: i for i, s in enumerate(run["outputs"])}
    product_ep = result / policy / str(report["case_index"]) / "ort_ep/tensors"
    verify_endpoints(public, baseline, cpu_files, work / "ep/tensors", product_ep)
    report["public_outputs_bit_verified"] = list(public)

    compare_regions(
        case,
        source,
        specs,
        stages,
        captures,
        cpu_files,
        probe,
        build,
        env,
        work,
        report,
    )


def diagnose(
    root, build, result, model, input_id, policy, output, cache, probe_indexes=()
):
    output.mkdir(parents=True, exist_ok=False)
    report = dict(
        model=model,
        input_id=input_id,
        policy=policy,
        completed=False,
        exit_code=2,
        first_exceedance=dict(local=None, accumulated=None),
        probe_nodes=sorted(set(probe_indexes)),
        regions=[],
    )
    try:
        _, cases = load_suite(root)
        index, case = next(
            ((i, c) for i, c in enumerate(cases) if c.key == (model, input_id)),
            (None, None),
        )
        require(
            case is not None and case.model["scope"] == "full",
            "expected a full-coverage model and input",
        )
        require(
            set(probe_indexes).issubset(
                n for r in case.model["regions"] for n in r["nodes"]
            ),
            "unknown probe node",
        )
        report["case_index"] = index
        with tempfile.TemporaryDirectory(dir=output) as temp:
            try:
                replay(case, root, build, result, policy, cache, Path(temp), report)
            except ERRORS:
                logs = list(Path(temp).rglob("execution.log"))
                if logs:
                    shutil.copyfile(
                        max(logs, key=lambda p: p.stat().st_mtime_ns),
                        output / "last-worker.log",
                    )
                raise
        require(
            all("error" not in r.get("node_probe", {}) for r in report["regions"]),
            "node probe incomplete; see regions in summary.json",
        )

        node_failure = any(
            c["status"] == "fail"
            for r in report["regions"]
            for c in r.get("node_probe", {}).get("checks", [])
        )
        report.update(
            completed=True,
            exit_code=int(node_failure or any(report["first_exceedance"].values())),
        )
    except ERRORS as error:
        report["error"] = str(error)
        print(error, file=sys.stderr)
    write(output / "summary.json", report)
    print("Partition diagnosis exit", report["exit_code"], output / "summary.json")
    return report["exit_code"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("fixtures", "build", "result", "output", "baseline-cache"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--input-id", required=True)
    parser.add_argument("--policy", required=True, choices=("cpu_only", "default"))
    parser.add_argument(
        "--probe-node",
        type=int,
        action="append",
        default=[],
        help="Original ONNX node index to expose in a diagnostic asset (repeatable, static FP32 outputs)",
    )
    args = parser.parse_args()
    raise SystemExit(
        diagnose(
            args.fixtures.resolve(),
            args.build.resolve(),
            args.result.resolve(),
            args.model,
            args.input_id,
            args.policy,
            args.output.resolve(),
            args.baseline_cache.resolve(),
            args.probe_node,
        )
    )
