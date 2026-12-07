"""Real ORT CPU/EP execution plus controlled faults in the evidence supplied to the v2 judge."""
import copy
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import onnx
from onnx import helper as h, TensorProto

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.validation.validation_contract import (
    Case,
    ContractError,
    asset_hash,
    collect,
    cpu_input_identity,
    digest,
    file_hash,
    load_suite,
    policy_status,
)
from tools.validation.validate_v2 import (
    compare_case,
    cpu_baseline,
    environment_info,
    native,
    native_case_verdict,
    run_suite,
    write,
)
from tools.validation import validate_v2
from tools.common.model_support import runtime_environment
from tests.fixtures.generate_onnx import generate
from tests.fixtures.validation_v2_fixtures import defaults, tensor

ROOT = Path(__file__).resolve().parents[2]

BUILD = Path(os.getenv("COREAI_TEST_BUILD_DIR", ROOT / "build/release")).resolve()
CLI = ROOT / "tools/validation/validate_v2.py"


def write_model(path, nodes, inputs, outputs, initializers=()):
    def info(t):
        return h.make_tensor_value_info(t["name"], TensorProto.FLOAT, t["shape"])

    graph = h.make_graph(
        nodes,
        path.stem,
        list(map(info, inputs)),
        list(map(info, outputs)),
        initializers,
    )
    onnx.save(
        h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8), path
    )


@unittest.skipUnless(
    (BUILD / "coreai_contract_run").exists(), "build v2 validation tools first"
)
class ContractProof(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.model = defaults(self.root)
        self.base_run = self.model["runs"][0]
        self.x = self.base_run["inputs"][0]
        self.suite = dict(
            schema_version=2,
            validation_id="cpu-defaults-v2",
            reference_role="onnx_cpu",
            models=[self.model],
        )
        self.fixture = self.root / "suite.json"
        write(self.fixture, self.suite)
        self.env = runtime_environment(BUILD)

    def execute(self, where):
        result = self.root / where
        self.assertEqual(
            run_suite(self.root, BUILD, result, ["cpu_only", "default"]), 0
        )
        req = json.loads((result / "request.json").read_text())
        reports = [
            json.loads((result / (p + ".json")).read_text()) for p in req["attempts"]
        ]
        return result, req, reports

    def test_reference_only_without_catalog_then_reuse_for_product_run(self):
        catalog = self.root / self.model["catalog"]
        saved = catalog.read_bytes()
        catalog.unlink()
        self.suite["purpose"] = "cpu_baseline"
        write(self.fixture, self.suite)

        output = self.root / "cpu"
        cache = self.root / "cache"
        command = [
            sys.executable,
            ROOT / "tools/validate_model.py",
            "--fixtures",
            self.root,
            "--build",
            BUILD,
            "--baseline-cache",
            cache,
        ]
        subprocess.run(
            [*command, "--reference-only", "--output", output],
            check=True,
            capture_output=True,
        )

        summary = json.loads((output / "summary.json").read_text())
        self.assertEqual(summary["stage"], "cpu_baseline")
        self.assertNotIn("product_passed", summary)
        self.assertFalse((output / "cpu_only.json").exists())
        with self.assertRaisesRegex(ContractError, "requires --reference-only"):
            load_suite(self.root)

        paths = []
        for run, expected in zip(summary["models"][0]["runs"], [3.0, 6.0], strict=True):
            manifest = output / run["manifest"]
            self.assertEqual(file_hash(manifest), run["manifest_sha256"])
            tensor_file = manifest.parent / "native/tensors/0-0.bin"
            self.assertEqual(struct.unpack("<f", tensor_file.read_bytes()), (expected,))
            paths.append((manifest, manifest.stat().st_mtime_ns))

        catalog.write_bytes(saved)

        del self.suite["purpose"]
        write(self.fixture, self.suite)

        # Only EP workers may run now; a cache miss would invoke the CPU worker.
        def reuse_only(build, root, job, folder, env):
            self.assertNotEqual(job["role"], "onnx_cpu")
            return native(build, root, job, folder, env)

        product = self.root / "product"
        with patch.object(validate_v2, "native", side_effect=reuse_only):
            self.assertEqual(
                run_suite(self.root, BUILD, product, ["cpu_only"], cache), 0
            )
        request = json.loads((product / "request.json").read_text())
        self.assertEqual(
            set(request["baselines"].values()), {file_hash(p) for p, _ in paths}
        )
        self.assertTrue(
            all(p.stat().st_mtime_ns == timestamp for p, timestamp in paths)
        )

    def test_cpu_default_and_override_real_ep_fallback(self):
        result, req, reports = self.execute("a")
        cases = load_suite(self.root)[1]
        self.assertEqual(len(req["baselines"]), 2)
        for i, case in enumerate(cases):
            key = req["baselines"][case.cpu_identity]
            self.assertTrue(
                all(r["cases"][i]["baseline_sha256"] == key for r in reports)
            )
            for r in reports:
                m = r["cases"][i]["execution"]
                self.assertEqual((m["partitions"], m["coreai_runs"]), (0, 0))
                output = result / r["policy"] / str(i) / "ort_ep/tensors/1-0.bin"
                self.assertEqual(
                    struct.unpack("<f", output.read_bytes()), ((3.0, 6.0)[i],)
                )
        self.assertEqual(collect(req, file_hash(self.fixture), cases, reports), 0)

        for mutate in (
            lambda c: c["checks"].pop(),
            lambda c: c["checks"].append(dict(c["checks"][0])),
            lambda c: c.update(identity="stale"),
            lambda c: c.update(baseline_sha256="old-platform-or-weights"),
            lambda c: c["execution"]["input_sha256"]["ort_ep"].update(x="0" * 64),
            lambda c: c["checks"][0].update(reference_role="fp64_diagnostic"),
        ):
            bad = copy.deepcopy(reports)
            mutate(bad[0]["cases"][0])
            with self.assertRaises(ContractError):
                collect(req, file_hash(self.fixture), cases, bad)
        reports[0]["diagnostics"] = [
            {"comparison_id": "export_quality", "status": "fail"},
            {"comparison_id": "numeric_diagnostic", "status": "fail"},
        ]
        self.assertEqual(collect(req, file_hash(self.fixture), cases, reports), 0)
        for field, value in (
            ("stage", "prepare_only"),
            ("environment_id", "different-runtime"),
        ):
            altered = [dict(reports[0], **{field: value}), reports[1]]
            with self.assertRaises(ContractError):
                collect(req, file_hash(self.fixture), cases, altered)
        with self.assertRaises(ContractError):
            collect(
                dict(req, attempts={"cpu_only": req["attempts"]["cpu_only"]}),
                file_hash(self.fixture),
                cases,
                reports[:1],
            )
        reports[0]["cases"][0]["execution"]["coreai_runs"] = 1
        self.assertEqual(collect(req, file_hash(self.fixture), cases, reports), 1)

    def test_mixed_assignment_binds_each_add_to_its_boundary_and_asset(self):
        a, b, y = (tensor(n, [1]) for n in ("a", "b", "y"))
        nodes = [
            h.make_node("Add", ["x", "x"], ["a"]),
            h.make_node("Add", ["a", "a"], ["b"], name="second_add"),
            h.make_node("Neg", ["b"], ["y"]),
        ]
        write_model(self.root / "mixed.onnx", nodes, [self.x], [y])

        entries, regions = {}, []
        for i, (rid, source, out) in enumerate(
            (("first", self.x, a), ("second", a, b))
        ):
            local_name = rid + ".onnx"
            write_model(self.root / local_name, [nodes[i]], [source], [out])
            asset = self.root / (rid + ".aimodel")
            asset.mkdir()
            (asset / "weight").write_text(rid)
            entries[rid] = dict(
                asset=asset.name,
                sha256=asset_hash(self.root, asset),
                function="main",
                graph_outputs=[out["name"]],
            )
            regions.append(
                dict(
                    id=rid,
                    nodes=[i],
                    catalog_key=rid,
                    inputs=[tensor(source["name"], [1])],
                    outputs=[out],
                    reference_model=local_name,
                )
            )
        write(self.root / "catalog.json", dict(schema_version=2, entries=entries))
        self.model.update(
            model="mixed.onnx", scope="mixed", regions=regions, runs=[self.base_run]
        )
        write(self.fixture, self.suite)
        (case,) = load_suite(self.root)[1]

        dirs = {(None, role): self.root for role in ("onnx_cpu", "ort_ep")}
        boundaries = []
        for r in range(2):
            (self.root / f"{r}-0.bin").write_bytes(struct.pack("<f", 2.0))
            for region in regions:
                rid = region["id"]
                dirs[rid, "onnx_cpu", r] = self.root
                for role in ("coreai_direct", "ort_ep"):
                    dirs[rid, role] = self.root
                feeds = [dict(region["inputs"][0], sha256=case.input_hashes["x"])]
                identity = digest([case.region_models[rid], feeds])
                boundaries.append(
                    dict(
                        region=rid,
                        repeat_index=r,
                        captured_inputs=feeds,
                        cpu_input_identity=identity,
                        direct_input_identity=identity,
                    )
                )

        evidence = dict(
            identity=case.identity,
            errors=[],
            checks=compare_case(case, dirs, BUILD),
            boundaries=boundaries,
            execution=dict(
                assets=case.assets,
                partitions=2,
                coreai_runs=4,
                input_sha256={"ort_ep": case.input_hashes},
            ),
        )
        self.assertEqual(len(evidence["checks"]), 14)
        first = dict(
            outputs=["a"], nodes=[["", "Add", ["a"]]], asset=case.assets["first"]
        )
        second = dict(
            outputs=["b"], nodes=[["", "Add", ["b"]]], asset=case.assets["second"]
        )
        for name in ("", "generated_0"):
            nodes[0].name = name
            write_model(self.root / "mixed.onnx", nodes, [self.x], [y])
            (case,) = load_suite(self.root)[1]
            evidence["identity"] = case.identity
            for actual, status in (
                ([second, first], 0),
                ([first, second], 0),
                ([first], 1),
                ([first, first], 1),
                (
                    [
                        dict(first, nodes=second["nodes"]),
                        dict(second, nodes=first["nodes"]),
                    ],
                    1,
                ),
                (
                    [
                        dict(first, asset=second["asset"]),
                        dict(second, asset=first["asset"]),
                    ],
                    1,
                ),
                ([dict(first, nodes=[["", "Neg", ["y"]]]), second], 1),
            ):
                with self.subTest(name=name, actual=actual):
                    evidence["execution"]["assigned"] = actual
                    self.assertEqual(policy_status(case, evidence), status)
                    self.assertEqual(native_case_verdict(BUILD, case, evidence), status)

        regions[0]["nodes"], regions[1]["nodes"] = (
            regions[1]["nodes"],
            regions[0]["nodes"],
        )
        write(self.fixture, self.suite)
        with self.assertRaisesRegex(ContractError, "not produced"):
            load_suite(self.root)
        # Make the second Add a CPU node. Its matching operator still cannot satisfy the first region.
        regions[0]["nodes"] = [0]
        self.model["regions"] = regions[:1]
        write(
            self.root / "catalog.json",
            dict(schema_version=2, entries={"first": entries["first"]}),
        )
        write(self.fixture, self.suite)
        (case,) = load_suite(self.root)[1]
        evidence.update(
            identity=case.identity,
            checks=compare_case(case, dirs, BUILD),
            boundaries=[b for b in boundaries if b["region"] == "first"],
        )
        evidence["execution"].update(
            assets=case.assets,
            partitions=1,
            coreai_runs=2,
            assigned=[dict(first, nodes=second["nodes"])],
        )
        self.assertEqual(policy_status(case, evidence), 1)
        self.assertEqual(native_case_verdict(BUILD, case, evidence), 1)

    def test_original_request_owns_recovered_policies(self):
        a, _, ra = self.execute("a")
        b, _, rb = self.execute("b")
        # Set one genuine comparison in each request to a completed numerical FAIL.
        for report in (ra[1], rb[0]):
            row = report["cases"][0]["checks"][0]
            actual, reference = self.root / "four.bin", self.root / "three.bin"
            actual.write_bytes(struct.pack("<f", 4.0))
            reference.write_bytes(struct.pack("<f", 3.0))
            row.update(
                validate_v2.compare(
                    BUILD, actual, reference, 1, "numeric", row["profile_id"]
                )
            )
        for folder, reports in ((a, ra), (b, rb)):
            for report in reports:
                write(folder / (report["policy"] + ".json"), report)

        def later(folder, *reports):
            return subprocess.run(
                [
                    sys.executable,
                    CLI,
                    "--fixtures",
                    self.root,
                    "--request",
                    folder / "request.json",
                    *reports,
                ],
                capture_output=True,
            ).returncode

        self.assertEqual(later(a, a / "default.json", a / "cpu_only.json"), 1)
        self.assertEqual(later(b, b / "cpu_only.json", b / "default.json"), 1)
        self.assertEqual(later(a, a / "cpu_only.json"), 2)
        self.assertEqual(later(a, a / "cpu_only.json", b / "default.json"), 2)

    def recover(self, result):
        return subprocess.run(
            [
                sys.executable,
                CLI,
                "--fixtures",
                self.root,
                "--request",
                result / "request.json",
                result / "cpu_only.json",
                result / "default.json",
            ],
            capture_output=True,
        )

    def test_changed_sparse_and_function_external_weights(self):
        self.model.update(model="external.onnx", runs=[self.base_run])
        write(self.fixture, self.suite)
        weights = self.root / "weights.bin"
        w = onnx.numpy_helper.from_array(np.array([1.0], dtype="<f4"), name="w")
        onnx.external_data_helper.set_external_data(w, location=weights.name)
        w.ClearField("raw_data")

        def info(name):
            return h.make_tensor_value_info(name, TensorProto.FLOAT, [1])

        opset = h.make_opsetid("", 17)
        add = h.make_node("Add", ["x", "w"], ["y"])
        for kind in ("sparse", "function"):
            with self.subTest(kind=kind):
                if kind == "sparse":
                    indices = h.make_tensor("indices", TensorProto.INT64, [1], [0])
                    graph = h.make_graph(
                        [add],
                        kind,
                        [info("x")],
                        [info("y")],
                        sparse_initializer=[h.make_sparse_tensor(w, indices, [1])],
                    )
                    model = h.make_model(graph, opset_imports=[opset], ir_version=8)
                else:
                    body = [h.make_node("Constant", [], ["w"], value=w), add]
                    fn = h.make_function(
                        "local", "AddWeight", ["x"], ["y"], body, [opset]
                    )
                    graph = h.make_graph(
                        [h.make_node("AddWeight", ["x"], ["y"], domain="local")],
                        kind,
                        [info("x")],
                        [info("y")],
                    )
                    model = h.make_model(
                        graph,
                        opset_imports=[opset, h.make_opsetid("local", 1)],
                        functions=[fn],
                        ir_version=8,
                    )
                onnx.save(model, self.root / self.model["model"])

                cache = self.root / (kind + "-cache")
                keys = []
                previous_result = None
                for value in (1.0, 4.0):
                    weights.write_bytes(struct.pack("<f", value))
                    if previous_result is not None:
                        self.assertEqual(self.recover(previous_result).returncode, 2)
                    result = self.root / f"{kind}-{value}"
                    self.assertEqual(
                        run_suite(
                            self.root, BUILD, result, ["cpu_only", "default"], cache
                        ),
                        0,
                    )
                    (key,) = json.loads((result / "request.json").read_text())[
                        "baselines"
                    ]
                    keys.append(key)
                    previous_result = result
                    baseline = next(
                        p.parent
                        for p in cache.glob("*/manifest.json")
                        if json.loads(p.read_text())["input_identity"] == key
                    )
                    self.assertEqual(
                        struct.unpack(
                            "<f", (baseline / "native/tensors/0-0.bin").read_bytes()
                        ),
                        (2.0 + value,),
                    )
                self.assertNotEqual(*keys)

    def test_unrecognized_model_field_prevents_baseline_publication(self):
        source = self.root / self.model["model"]
        model = onnx.load(source)
        # An unknown length-delimited field on a node may itself contain a tensor.
        model.graph.node[0].MergeFromString(bytes.fromhex("fa7f0178"))
        onnx.save(model, source)
        output = self.root / "unknown"
        self.assertEqual(run_suite(self.root, BUILD, output, ["cpu_only"]), 2)
        self.assertIn("unrecognized ONNX fields", (output / "summary.json").read_text())
        self.assertFalse((output / "baselines").exists())

    def test_sparse_overridable_input_omitted_and_supplied(self):
        path = self.root / self.model["model"]
        model = onnx.load(path)
        model.graph.ClearField("initializer")
        w = h.make_tensor("w", TensorProto.FLOAT, [1], [1.0])
        for shape in ([1], [1, 1]):  # flattened offsets and COO coordinates
            indices = h.make_tensor("indices", TensorProto.INT64, shape, [0])
            model.graph.ClearField("sparse_initializer")
            model.graph.sparse_initializer.append(h.make_sparse_tensor(w, indices, [1]))
            onnx.checker.check_model(model)
            onnx.save(model, path)
            result, request, reports = self.execute("sparse-default-" + str(len(shape)))
            self.assertEqual(len(request["baselines"]), 2)
            for report in reports:
                for i, expected in enumerate((3.0, 6.0)):
                    values = (
                        result / report["policy"] / str(i) / "ort_ep/tensors/0-0.bin"
                    )
                    self.assertEqual(
                        struct.unpack("<f", values.read_bytes()), (expected,)
                    )
            self.assertEqual(self.recover(result).returncode, 0)

    def test_actual_worker_input_hash_detects_wrong_input(self):
        path = self.root / "x.bin"
        path.write_bytes(struct.pack("<f", 2.0))
        wrong = self.root / "wrong.bin"
        wrong.write_bytes(struct.pack("<I", 0x40000001))
        self.x.pop("data")
        self.x["data_file"] = path.name
        self.model["runs"] = [self.base_run]
        write(self.fixture, self.suite)

        for role in ("ort_ep", "onnx_cpu"):

            def run_with_wrong_input(build, root, job, folder, env):
                if job["role"] == role:
                    job = dict(
                        job, inputs=[dict(job["inputs"][0], data_file=wrong.name)]
                    )
                return native(build, root, job, folder, env)

            result = self.root / role
            with self.subTest(role=role), patch.object(
                validate_v2, "native", side_effect=run_with_wrong_input
            ):
                self.assertEqual(
                    run_suite(self.root, BUILD, result, ["cpu_only", "default"]), 2
                )
                self.assertIn(
                    "executed input hash mismatch",
                    (result / "summary.json").read_text(),
                )
                self.assertEqual(self.recover(result).returncode, 2)
                if role == "onnx_cpu":
                    self.assertFalse(
                        list((result / "baselines").glob("*/manifest.json"))
                    )
                else:
                    produced = result / "cpu_only/0/ort_ep/tensors/0-0.bin"
                    self.assertEqual(
                        struct.unpack("<I", produced.read_bytes()), (0x40400001,)
                    )

    def test_large_inline_integers_share_the_exact_worker_bytes(self):
        n = 2**60 + 2**36
        y = self.base_run["outputs"][0]
        write_model(
            self.root / "cancel.onnx",
            [h.make_node("Sub", ["x", "offset"], ["y"])],
            [self.x],
            [y],
            [h.make_tensor("offset", TensorProto.FLOAT, [1], [2**60])],
        )
        self.model.update(
            model="cancel.onnx",
            runs=[
                dict(
                    self.base_run, input_id=str(i), inputs=[dict(self.x, data=[n + i])]
                )
                for i in (0, 1)
            ],
        )
        write(self.fixture, self.suite)

        result, request, reports = self.execute("rounding")
        self.assertEqual(len(request["baselines"]), 2)
        for i, bits in enumerate((0x5D800000, 0x5D800001)):
            for report in reports:
                folder = result / report["policy"] / str(i) / "ort_ep"
                self.assertEqual(
                    (folder / "input-0.f32").read_bytes(), struct.pack("<I", bits)
                )
                self.assertEqual(
                    report["cases"][i]["execution"]["input_sha256"]["ort_ep"]["x"],
                    file_hash(folder / "input-0.f32"),
                )
                self.assertEqual(
                    struct.unpack("<f", (folder / "tensors/0-0.bin").read_bytes()),
                    ((0.0, float(2**37))[i],),
                )

    def test_recovery_rejects_impossible_ratios_and_malformed_request(self):
        result, request, reports = self.execute("recovery")
        case = load_suite(self.root)[1][0]
        evidence = reports[0]["cases"][0]
        for ratio in (1, 2.0, -0.01, None, True):
            with self.subTest(ratio=ratio):
                evidence["checks"][0]["max_tolerance_ratio"] = ratio
                write(result / (reports[0]["policy"] + ".json"), reports[0])
                code = 0 if type(ratio) is int and ratio == 1 else 2
                self.assertEqual(self.recover(result).returncode, code)
                self.assertEqual(native_case_verdict(BUILD, case, evidence), code)

        evidence["checks"][0]["max_tolerance_ratio"] = 0
        write(result / (reports[0]["policy"] + ".json"), reports[0])
        write(result / "request.json", dict(request, baselines=[]))
        recovery = self.recover(result)
        self.assertEqual(recovery.returncode, 2)
        self.assertIn(b"invalid CPU baseline bindings", recovery.stderr)

    def test_recovery_checks_numeric_failure_values_and_maximum(self):
        result, _, reports = self.execute("numeric-fail")
        case = load_suite(self.root)[1][0]
        evidence = reports[0]["cases"][0]
        row = evidence["checks"][0]
        reference = self.root / "reference.bin"
        reference.write_bytes(struct.pack("<f", 3.0))
        actual = self.root / "actual.bin"
        actual.write_bytes(struct.pack("<f", 4.0))
        fail = validate_v2.compare(
            BUILD, actual, reference, 1, "numeric", row["profile_id"]
        )
        actual.write_bytes(struct.pack("<f", float("inf")))
        nonfinite = validate_v2.compare(
            BUILD, actual, reference, 1, "numeric", row["profile_id"]
        )

        for updates, status in (
            (fail, 1),
            (nonfinite, 1),
            (dict(fail, max_tolerance_ratio=0), 2),
            (
                dict(
                    fail,
                    first_failure=dict(fail["first_failure"], actual_bits=0x40400000),
                ),
                2,
            ),
            (
                dict(
                    fail,
                    first_failure=dict(fail["first_failure"], actual_bits=0x40400001),
                ),
                2,
            ),
            (dict(fail, max_tolerance_ratio=2), 2),
            (dict(nonfinite, nonfinite_elements=0), 2),
        ):
            with self.subTest(updates=updates):
                row.update(updates)
                write(result / (reports[0]["policy"] + ".json"), reports[0])
                self.assertEqual(self.recover(result).returncode, status)
                self.assertEqual(native_case_verdict(BUILD, case, evidence), status)

    def test_cli_records_and_applies_model_cache(self):
        baselines = []
        for mode in ("retain", "per_run"):
            result = self.root / mode
            command = [
                sys.executable,
                ROOT / "tools/validate_model.py",
                "--fixtures",
                self.root,
                "--output",
                result,
                "--build",
                BUILD,
                "--baseline-cache",
                self.root / "shared-cache",
            ]
            if mode == "per_run":
                command.append("--low-memory")

            proc = subprocess.run(command, capture_output=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            request = json.loads((result / "request.json").read_text())
            baselines.append(request["baselines"])
            self.assertEqual(request["model_cache"], mode)
            for policy in request["requested_policies"]:
                folder = result / policy / "0/ort_ep"
                for file in ("job.json", "observation.json"):
                    self.assertEqual(
                        json.loads((folder / file).read_text())["model_cache"], mode
                    )
                self.assertEqual(
                    json.loads((result / (policy + ".json")).read_text())["cases"][0][
                        "execution"
                    ]["model_cache"],
                    mode,
                )
            write(
                result / "request.json",
                dict(request, model_cache="per_run" if mode == "retain" else "retain"),
            )
            self.assertEqual(self.recover(result).returncode, 2)
        self.assertEqual(*baselines)

    def test_interrupted_cpu_publication_and_cache_recovery(self):
        cache = self.root / "baselines"
        job = dict(
            schema_version=2,
            model=self.model["model"],
            inputs=self.base_run["inputs"],
            outputs=self.base_run["outputs"],
        )
        key = cpu_input_identity(self.root, job)
        env = environment_info(BUILD, self.env)

        # Kill real CPU producers after ORT has written its output and before the
        # baseline manifest/atomic rename. Repeat with independent processes.
        producer = """
import json, os, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from tools.validation import validate_v2 as v
root, build = map(Path, sys.argv[2:4])
job, environment = map(json.loads, sys.argv[4:6])
original = v.native
def interrupt(*args):
    original(*args)
    os._exit(19)
v.native = interrupt
v.cpu_baseline(root/'baselines', build, root, job, v.cpu_inputs(root,job)[0], environment, v.runtime_environment(build))
"""
        for _ in range(2):
            result = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    producer,
                    ROOT,
                    self.root,
                    BUILD,
                    json.dumps(job),
                    json.dumps(env),
                ],
                capture_output=True,
            )
            self.assertEqual(result.returncode, 19, result.stderr)
            self.assertFalse(
                any(
                    p.is_dir() and not p.name.startswith(".pending-")
                    for p in cache.iterdir()
                )
            )

        tensors, manifest = cpu_baseline(
            cache, BUILD, self.root, job, key, env, self.env
        )
        self.assertFalse(list(cache.glob(".pending-*")))
        output = tensors / "0-0.bin"
        self.assertEqual(struct.unpack("<f", output.read_bytes()), (3.0,))
        output.write_bytes(struct.pack("<f", 99.0))
        self.assertEqual(
            cpu_baseline(cache, BUILD, self.root, job, key, env, self.env),
            (tensors, manifest),
        )
        self.assertEqual(struct.unpack("<f", output.read_bytes()), (3.0,))

    def test_fixture_and_native_cannot_omit_or_reorder_output(self):
        z = tensor("z", [1])
        y = tensor("y", [1])
        write_model(
            self.root / "pair.onnx",
            [h.make_node("Identity", ["x"], ["y"]), h.make_node("Neg", ["x"], ["z"])],
            [self.x],
            [y, z],
        )
        self.model.update(model="pair.onnx", runs=[self.base_run])
        for i, outputs in enumerate(([y], [z, y], [y, z])):
            self.base_run["outputs"] = outputs
            write(self.fixture, self.suite)
            job = dict(
                self.base_run,
                schema_version=2,
                role="onnx_cpu",
                model="pair.onnx",
                repeats=1,
            )
            if i < 2:
                with self.assertRaisesRegex(ContractError, "output"):
                    load_suite(self.root)
                with self.assertRaisesRegex(ContractError, "exit 2"):
                    native(BUILD, self.root, job, self.root / str(i), self.env)
            else:
                self.assertEqual(len(load_suite(self.root)[1]), 1)
                native(BUILD, self.root, job, self.root / str(i), self.env)
                for n, val in enumerate((2.0, -2.0)):
                    self.assertEqual(
                        struct.unpack(
                            "<f",
                            (
                                self.root / str(i) / "tensors" / f"0-{n}.bin"
                            ).read_bytes(),
                        ),
                        (val,),
                    )
        for field, value in (
            ("reference_role", "fp64_diagnostic"),
            ("schema_version", 1),
        ):
            with self.subTest(field=field):
                write(self.fixture, dict(self.suite, **{field: value}))
                with self.assertRaises(ContractError):
                    load_suite(self.root)

    def test_cpp_python_boundary_vectors(self):
        for v in json.loads(
            (ROOT / "tests/data/validation-v2-vectors.json").read_text()
        ):
            values = []
            paths = []
            for field in ("actual", "reference"):
                path = self.root / field
                path.write_bytes(int(v[field], 16).to_bytes(4, "little"))
                values.append(struct.unpack("<f", path.read_bytes())[0])
                paths.append(path)

            x, y = values
            for mode in ("bits", "numeric"):
                with self.subTest(vector=v["name"], mode=mode):
                    same = (
                        v["actual"] == v["reference"]
                        if mode == "bits"
                        else abs(x - y) <= v["atol"] + v["rtol"] * abs(y)
                    )
                    expected = math.isfinite(x) and math.isfinite(y) and same
                    self.assertEqual(expected, v[mode])
                    proc = subprocess.run(
                        [
                            BUILD / "coreai_validation_judge",
                            mode,
                            "1",
                            str(v["atol"]),
                            str(v["rtol"]),
                            *paths,
                        ],
                        capture_output=True,
                    )
                    self.assertEqual(proc.returncode, 0 if expected else 1)
                    metric = json.loads(proc.stdout)
                    self.assertEqual(metric["failed_elements"], int(not expected))
                    if v["name"] == "legacy-fp32-rounding" and mode == "numeric":
                        self.assertAlmostEqual(
                            metric["max_tolerance_ratio"], 1.0000001073109526
                        )

    def test_post_capture_local_cpu_cache(self):
        s = tensor("s", [1])
        z = tensor("z", [1])
        write_model(
            self.root / "region.onnx",
            [
                h.make_node("Sub", ["s", "one"], ["a"]),
                h.make_node("Mul", ["a", "scale"], ["z"]),
            ],
            [s],
            [z],
            [
                h.make_tensor("one", TensorProto.FLOAT, [1], [1]),
                h.make_tensor("scale", TensorProto.FLOAT, [1], [2**23]),
            ],
        )

        environment = environment_info(BUILD, self.env)
        identities = []
        for i, bits in enumerate((0x3F800000, 0x3F800001)):
            capture = self.root / "captured.bin"
            capture.write_bytes(struct.pack("<I", bits))
            job = dict(
                schema_version=2,
                model="region.onnx",
                inputs=[dict(s, data_file=capture.name)],
                outputs=[z],
            )
            key = cpu_input_identity(self.root, job)
            if identities:
                with self.assertRaisesRegex(ContractError, "hash mismatch"):
                    cpu_baseline(
                        self.root / "cache",
                        BUILD,
                        self.root,
                        job,
                        identities[0],
                        environment,
                        self.env,
                    )
            path, receipt = cpu_baseline(
                self.root / "cache", BUILD, self.root, job, key, environment, self.env
            )
            self.assertEqual(
                struct.unpack("<f", (path / "0-0.bin").read_bytes()), (float(i),)
            )
            self.assertEqual(
                cpu_baseline(
                    self.root / "cache",
                    BUILD,
                    self.root,
                    job,
                    key,
                    environment,
                    self.env,
                ),
                (path, receipt),
            )
            identities.append(key)
        self.assertNotEqual(*identities)

    def test_mixed_region_wrong_value_hidden_by_downstream_cpu(self):
        # The downstream CPU operation multiplies by zero. The whole-model output
        # stays correct even when D and E agree on the wrong intermediate value.
        s, z, y = (tensor(n, [1]) for n in ("s", "z", "y"))
        region = dict(id="inner", inputs=[s], outputs=[z])
        case = Case(
            dict(scope="mixed", profile_id="fp32-small-v1", regions=[region]),
            dict(repeats=2, outputs=[y]),
            "fixture",
            "cpu",
            {"inner": "a" * 64},
            {
                "inner": dict(
                    nodes=[["", "Sub", ["z"]]], outputs=["z"], asset=["b" * 64, "main"]
                )
            },
            {"inner": ["b" * 64, "main"]},
            {},
        )

        capture = self.root / "s.bin"
        capture.write_bytes(struct.pack("<f", 1.0))
        feeds = [dict(s, sha256=file_hash(capture))]
        key = digest([case.region_models["inner"], feeds])
        boundaries = [
            dict(
                region="inner",
                repeat_index=i,
                captured_inputs=feeds,
                cpu_input_identity=key,
                direct_input_identity=key,
            )
            for i in range(2)
        ]
        dirs = {}
        for role, value in (("onnx_cpu", 0.0), ("coreai_direct", 1.0), ("ort_ep", 1.0)):
            folder = self.root / role
            folder.mkdir()
            for r in range(2):
                (folder / f"{r}-0.bin").write_bytes(struct.pack("<f", value))
                if role == "onnx_cpu":
                    dirs["inner", role, r] = folder
            dirs["inner", role] = folder
        dirs[None, "ort_ep"] = dirs[None, "onnx_cpu"] = self.root / "onnx_cpu"

        checks = compare_case(case, dirs, BUILD)
        evidence = dict(
            identity=case.identity,
            checks=checks,
            boundaries=boundaries,
            errors=[],
            execution=dict(
                assets=case.assets,
                assigned=list(case.assignments.values()),
                partitions=1,
                coreai_runs=2,
                input_sha256={"ort_ep": {}},
            ),
        )
        self.assertEqual(
            {row["comparison_id"] for row in checks if row["status"] == "fail"},
            {"native_conversion"},
        )
        self.assertEqual(policy_status(case, evidence), 1)
        self.assertEqual(native_case_verdict(BUILD, case, evidence), 1)

        for fault in ("wrong-input", "missing-receipt", "missing-local-check"):
            bad = copy.deepcopy(evidence)
            if fault == "wrong-input":
                bad["boundaries"][1]["captured_inputs"][0]["sha256"] = "0" * 64
            elif fault == "missing-receipt":
                bad["boundaries"].pop()
            else:
                bad["checks"] = [
                    row for row in checks if row["comparison_id"] != "native_conversion"
                ]
            with self.subTest(fault=fault), self.assertRaises(ContractError):
                policy_status(case, bad)
            self.assertEqual(native_case_verdict(BUILD, case, bad), 2)

    def test_equal_shape_output_swap_repeat_and_common_wrong_value(self):
        generate(self.root)
        xw = [tensor(n, [2, 3], [1.0] * 6) for n in ("x", "w")]
        inputs = xw + [tensor("p", [3, 3], np.eye(3).flatten().tolist())]
        outputs = [tensor(n, [2, 3]) for n in ("y", "z")]
        case = Case(
            dict(
                name="pair",
                scope="full",
                regions=[dict(id="pair")],
                profile_id="fp32-small-v1",
            ),
            dict(input_id="ones", repeats=2, outputs=outputs),
            "fixture",
            "cpu",
            {},
            {},
            {"pair": ["hash", "main"]},
            {},
        )

        job = dict(
            schema_version=2,
            role="onnx_cpu",
            model="multi_output_same_shape.onnx",
            inputs=inputs,
            outputs=outputs,
            repeats=1,
        )
        native(BUILD, self.root, job, self.root / "o", self.env)
        cpu = self.root / "o/tensors"

        direct, ep = self.root / "injected-d", self.root / "injected-e"
        direct.mkdir()
        ep.mkdir()
        dirs = {
            (None, "onnx_cpu"): cpu,
            (None, "coreai_direct"): direct,
            (None, "ort_ep"): ep,
        }
        for i in (0, 1):
            data = np.fromfile(cpu / f"0-{i}.bin", dtype="<f4")
            np.testing.assert_array_equal(data, np.full(6, 2 - i))
            for r in (0, 1):
                for folder in (direct, ep):
                    shutil.copy(cpu / f"0-{i}.bin", folder / f"{r}-{i}.bin")

        def verdict():
            checks = compare_case(case, dirs, BUILD)
            evidence = dict(
                identity=case.identity,
                checks=checks,
                errors=[],
                execution=dict(
                    assets=case.assets,
                    assigned=[],
                    partitions=1,
                    coreai_runs=2,
                    input_sha256={"ort_ep": {}, "coreai_direct": {}},
                ),
            )
            code = policy_status(case, evidence)
            self.assertEqual(native_case_verdict(BUILD, case, evidence), code)
            return code, {r["comparison_id"] for r in checks if r["status"] == "fail"}

        self.assertEqual(verdict(), (0, set()))
        # Preserve both public names, shapes and storage types; swap only the six FP32 values.
        for r in (0, 1):
            for i in (0, 1):
                shutil.copy(cpu / f"0-{1-i}.bin", ep / f"{r}-{i}.bin")
        self.assertEqual(verdict(), (1, {"ep_numeric", "ep_identity"}))
        checks = compare_case(case, dirs, BUILD)
        for fault in ("impossible-first-index", "identical-finite-bits"):
            bad = copy.deepcopy(checks)
            row = next(c for c in bad if c["comparison_id"] == "ep_identity")
            self.assertEqual(row["failed_elements"], 6)
            first = row["first_failure"]
            if fault == "impossible-first-index":
                first[
                    "index"
                ] = 1  # Six mismatches in a six-element tensor must start at zero.
            else:
                first["actual_bits"] = first["reference_bits"]
            evidence = dict(identity=case.identity, checks=bad, errors=[])
            with self.subTest(fault=fault), self.assertRaises(ContractError):
                policy_status(case, evidence)
            self.assertEqual(native_case_verdict(BUILD, case, evidence), 2)

        for file in ep.glob("*.bin"):
            shutil.copy(file, direct / file.name)
        self.assertEqual(verdict(), (1, {"native_conversion", "ep_numeric"}))
        for folder in (direct, ep):
            for r in (0, 1):
                for i in (0, 1):
                    shutil.copy(cpu / f"0-{i}.bin", folder / f"{r}-{i}.bin")
        data = np.fromfile(ep / "1-0.bin", dtype="<u4")
        data[0] += 1
        data.tofile(ep / "1-0.bin")
        self.assertEqual(verdict(), (1, {"ep_identity", "ep_repeat"}))
        (ep / "1-0.bin").unlink()
        self.assertEqual(verdict()[0], 2)


if __name__ == "__main__":
    unittest.main()
