"""Connected native partition growth through real ORT graph views and inference."""
import argparse
import copy
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import onnx

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests.fixtures.partition_fixtures import generate


def verify_plan(path, spec):
    plan = json.loads(path.read_text())
    assert plan["algorithm"] == "quotient-greedy-v1"
    assert (
        sorted(len(r["nodes"]) for r in plan["regions"]) == spec["region_sizes"]
    ), "unexpected region sizes"

    owner = {}
    for index, region in enumerate(plan["regions"]):
        for node in region["nodes"]:
            assert node not in owner, "overlapping native regions"
            owner[node] = index
        graph = json.loads((path.parent / region["snapshot"]).read_text())
        assert len(graph["nodes"]) == len(region["nodes"])
        assert (
            graph["inputs"] == region["inputs"]
            and graph["outputs"] == region["outputs"]
        )
    count = len(plan["regions"])
    for node in plan["nodes"]:
        assert node["supported"] == (
            node["id"] in owner
        ), "native coverage or CPU exclusion mismatch"
        if not node["supported"]:
            assert node["rejection"], "unsupported node has no diagnostic"
            owner[node["id"]] = count
            count += 1

    edges = [set() for _ in range(count)]
    indegree = [0] * count
    for node in plan["nodes"]:
        for consumer in node["consumers"]:
            a, b = owner[node["id"]], owner[consumer]
            if a != b and b not in edges[a]:
                edges[a].add(b)
                indegree[b] += 1

    ready = [i for i, degree in enumerate(indegree) if degree == 0]
    visited = 0
    while ready:
        visited += 1
        for target in edges[ready.pop()]:
            indegree[target] -= 1
            if not indegree[target]:
                ready.append(target)
    assert visited == count, "partitioning creates a cyclic fused schedule"
    return plan


def identity(graph):
    graph = copy.deepcopy(graph)
    for key in ("inputs", "outputs"):
        graph[key].sort()
    graph["nodes"].sort(key=lambda n: n["outputs"])
    return json.dumps(graph, sort_keys=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--timeout", type=float, default=120)

    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be finite and positive")
    build = args.build.resolve()
    work = (
        args.output_dir.absolute()
        if args.output_dir
        else Path(tempfile.mkdtemp(prefix="partition-integration-", dir=build))
    )
    if args.output_dir:
        work.mkdir(parents=True, exist_ok=False)
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    native_environment = dict(
        environment,
        PATH=str(work / "no-executables"),
        PYTHONHOME=str(work / "no-python"),
        PYTHONPATH=str(work / "no-python"),
    )
    models = work / "models"
    cases, plans = [], {}
    completed = runtime_started = False

    def execute(label, command, native=True):
        command = [str(v) for v in command]
        try:
            result = subprocess.run(
                command,
                env=native_environment if native else environment,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=args.timeout,
            )
            code, output = result.returncode, result.stdout
        except subprocess.TimeoutExpired as error:
            output = error.stdout or b""
            if isinstance(output, bytes):
                output = output.decode(errors="replace")
            code, output = 124, output + "\nTIMEOUT\n"
        (work / f"{len(cases):03d}-{label}.log").write_text(output)
        cases.append(
            {
                "name": label,
                "passed": code == 0,
                "returncode": code,
                "python_unavailable": native,
                "command": command,
            }
        )
        if code:
            raise RuntimeError(f"{label} failed (exit {code}):\n{output}")
        print(f"PASS {label}", flush=True)
        return output

    def smoke(kind, spec, *options):
        return [
            build / "coreai_ep_smoke",
            build / "libonnxruntime_providers_coreai.dylib",
            models / f"{kind}.onnx",
            "--optimization",
            spec["optimization"],
            *options,
        ]

    try:
        specs = generate(models)
        for kind, spec in specs.items():
            capture = work / "capture" / kind
            execute(
                f"plan-{kind}",
                smoke(
                    kind,
                    spec,
                    "--capture",
                    capture,
                    "--expected-partitions",
                    0,
                    "--expected-generations",
                    0,
                    "--expected-hits",
                    0,
                ),
            )

            plan_path = capture / "partitioning/plan.json"
            plan = plans[kind] = verify_plan(plan_path, spec)
            assert plan["assignment"] == "diagnostic_only"
            outputs = [set(r["outputs"]) for r in plan["regions"]]
            if kind == "fanout_export":
                assert outputs == [{"a", "y"}], "fan-out boundary was lost"
            if kind == "exported_internal":
                assert {"a", "b"} in outputs, "internal graph output was lost"
            if kind == "cross_regions":
                assert {
                    "a",
                    "y",
                } in outputs, "safe side of crossed regions was not fused"
            if kind == "gapped_identity":
                ids = [node["id"] for node in plan["nodes"]]
                assert all(
                    n["op"] != "Identity" for n in plan["nodes"]
                ), "Identity elimination did not run"
                assert max(ids) + 1 > len(
                    ids
                ), "actual ORT graph has no sparse node IDs"
            if kind.startswith("implicit_if"):
                conditional = next(n for n in plan["nodes"] if n["op"] == "If")
                assert any(
                    conditional["id"] in n["consumers"] and n["supported"]
                    for n in plan["nodes"]
                ), "implicit capture dependency is missing"

            for index, region in enumerate(plan["regions"]):
                snapshot = plan_path.parent / region["snapshot"]
                generated = json.loads(
                    execute(
                        f"serialize-{kind}-{index}",
                        [
                            build / "coreai_ep_compile",
                            snapshot,
                            "--cache-dir",
                            work / "offline-cache" / kind,
                        ],
                    )
                )
                assert not generated["hit"], "preparation cache was not empty"
                inspection = json.loads(
                    execute(
                        f"inspect-{kind}-{index}",
                        [
                            "xcrun",
                            "coreai-build",
                            "inspect",
                            generated["asset"],
                            "--json",
                        ],
                        native=False,
                    )
                )
                functions = inspection["summary"]["functions"]
                assert len(functions) == 1 and functions[0]["name"] == "main"
                for key in ("inputs", "outputs"):
                    assert [v["name"] for v in functions[0][key]] == region[
                        key
                    ], "asset signature differs from planned boundary"

        unsupported_cache = work / "unsupported-cache"
        execute(
            "native-unsupported-fallback",
            smoke(
                "unsupported_only",
                specs["unsupported_only"],
                "--cache-dir",
                unsupported_cache,
                "--expected-partitions",
                0,
                "--expected-generations",
                0,
                "--expected-hits",
                0,
            ),
        )
        assert not unsupported_cache.exists(), "unsupported graph touched native cache"

        if not args.prepare_only:
            runtime_started = True
            for kind, spec in specs.items():
                if not spec["region_sizes"]:
                    continue
                directory = work / "ep-cache" / kind
                assert not directory.exists(), "cold EP cache was pre-populated"
                for temperature in ("cold", "warm"):
                    capture = work / "runtime-capture" / kind / temperature
                    count = len(spec["region_sizes"])
                    execute(
                        f"ep-{temperature}-{kind}",
                        smoke(
                            kind,
                            spec,
                            "--cache-dir",
                            directory,
                            "--capture",
                            capture,
                            "--expected-partitions",
                            count,
                            "--expected-generations",
                            count if temperature == "cold" else 0,
                            "--expected-hits",
                            count if temperature == "warm" else 0,
                            "--expected-repairs",
                            0,
                            "--repeat",
                            5,
                            "--cpu-only",
                            1,
                        ),
                    )
                    actual = verify_plan(capture / "partitioning/plan.json", spec)
                    assert actual["assignment"] == "native"
                    planned_graphs = [
                        identity(
                            json.loads(
                                (
                                    work
                                    / "capture"
                                    / kind
                                    / "partitioning"
                                    / r["snapshot"]
                                ).read_text()
                            )
                        )
                        for r in plans[kind]["regions"]
                    ]
                    compiled_graphs = [
                        identity(json.loads(p.read_text()))
                        for p in (capture / "compile").glob("*.json")
                    ]
                    assert sorted(compiled_graphs) == sorted(
                        planned_graphs
                    ), "actual ORT fused graph differs from planned boundaries"

            source = models / "fanout_export.onnx"
            model = onnx.load(source)
            for field in (model.graph.input, model.graph.output):
                values = list(field)
                del field[:]
                field.extend(reversed(values))
            onnx.save(model, models / "fanout_permuted.onnx")
            execute(
                "ep-permuted-boundaries",
                smoke(
                    "fanout_permuted",
                    specs["fanout_export"],
                    "--cache-dir",
                    work / "ep-cache/fanout_export",
                    "--expected-partitions",
                    1,
                    "--expected-generations",
                    0,
                    "--expected-hits",
                    1,
                    "--repeat",
                    5,
                    "--cpu-only",
                    1,
                ),
            )
            execute(
                "ep-default-policy",
                smoke(
                    "mlp_islands",
                    specs["mlp_islands"],
                    "--cache-dir",
                    work / "ep-cache/mlp_islands",
                    "--expected-partitions",
                    2,
                    "--expected-generations",
                    0,
                    "--expected-hits",
                    2,
                    "--repeat",
                    5,
                ),
            )
        completed = True
    finally:
        runtime = (
            "passed"
            if completed and runtime_started
            else ("failed" if runtime_started else "not_run")
        )
        (work / "report.json").write_text(
            json.dumps(
                {
                    "completed": completed,
                    "runtime_tests": runtime,
                    "native_partitioning": runtime,
                    "native_auto_compile": runtime,
                    "native_asset_serialization": "passed"
                    if runtime == "passed"
                    else ("structure_verified" if completed else "not_passed"),
                    "cases": cases,
                },
                indent=2,
            )
            + "\n"
        )
        print(f"Evidence: {work}", flush=True)


if __name__ == "__main__":
    main()
