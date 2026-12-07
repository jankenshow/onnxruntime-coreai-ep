"""Exercise validation wiring with real ORT CPU stage workers and deterministic captured bytes."""
import hashlib
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import onnx
from onnx import TensorProto, helper

from tools.common.model_support import runtime_environment
from tools.validation import validate_v2 as v2
from tools.validation.validate_v2 import native as native_worker
from tools.validation.validation_contract import (
    Case,
    ContractError,
    file_hash,
    read_model,
)

BUILD = Path(os.environ.get("COREAI_TEST_BUILD_DIR", "build/release")).resolve()


def tensor(name):
    return dict(name=name, dtype="float32", shape=[1])


@unittest.skipUnless(
    (BUILD / "coreai_contract_run").is_file(), "build the validation workers first"
)
class StageReplay(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.env = runtime_environment(BUILD)
        self.assets = {}
        self.regions = []
        self.entries = {}

    def stage(self, key, op, inputs, output):
        def info(name):
            return helper.make_tensor_value_info(name, TensorProto.FLOAT, [1])

        feeds = list(dict.fromkeys(inputs))
        graph = helper.make_graph(
            [helper.make_node(op, inputs, [output])],
            key,
            [info(n) for n in feeds],
            [info(output)],
        )
        path = self.root / (key + ".onnx")
        onnx.save(
            helper.make_model(
                graph, ir_version=8, opset_imports=[helper.make_opsetid("", 17)]
            ),
            path,
        )

        self.assets[key] = [file_hash(path), "main"]
        self.regions.append(
            dict(
                id=key,
                catalog_key=key,
                inputs=list(map(tensor, feeds)),
                outputs=[tensor(output)],
                reference_model=path.name,
            )
        )
        self.entries[key] = dict(graph_inputs=feeds, graph_outputs=[output])

    def cpu_stage_worker(self, build, root, job, folder, env):
        if job["role"] == "onnx_cpu":
            return native_worker(build, root, job, folder, env)
        self.assertEqual(job["role"], "coreai_direct")
        key = job["catalog_key"]
        obs = native_worker(
            build, root, dict(job, role="onnx_cpu", model=key + ".onnx"), folder, env
        )
        return dict(obs, asset_sha256=self.assets[key][0], function="main")

    def test_direct_branch_join_and_shared_public_output(self):
        # Declare stages in reverse dependency order and consume 'a' on both branches.
        self.stage("join", "Sub", ["b", "c"], "y")
        self.stage("left", "Add", ["a", "a"], "b")
        self.stage("right", "Neg", ["a"], "c")
        self.stage("stem", "Add", ["x", "x"], "a")
        v2.write(self.root / "catalog.json", {"entries": self.entries})
        feed = dict(tensor("x"), data=struct.pack("<f", 2.0))
        case = Case(
            dict(model="model.onnx", catalog="catalog.json", regions=self.regions),
            dict(repeats=2, inputs=[feed], outputs=[tensor("y"), tensor("b")]),
            "",
            "",
            {},
            {},
            self.assets,
            {"x": hashlib.sha256(feed["data"]).hexdigest()},
        )

        metrics = dict(assets={}, input_sha256={})
        with patch.object(v2, "native", side_effect=self.cpu_stage_worker):
            out = v2.direct_pipeline(
                case,
                self.root,
                BUILD,
                self.root / "direct",
                "cpu_only",
                self.env,
                metrics,
            )

        for r in range(2):
            self.assertEqual(
                [(out / f"{r}-{i}.bin").read_bytes() for i in range(2)],
                [struct.pack("<f", n) for n in (12.0, 8.0)],
            )
        self.assertEqual(metrics["direct_stage_runs"], dict.fromkeys(self.assets, 2))
        self.assertEqual(metrics["assets"], self.assets)

    def test_local_replay_uses_named_capture_and_rejects_stale_bytes(self):
        self.stage("first", "Add", ["x", "w"], "a")
        self.stage("second", "Add", ["s", "w"], "y")
        case = Case(
            dict(catalog="catalog.json", regions=self.regions),
            dict(repeats=2),
            "",
            "",
            {
                r["id"]: read_model(self.root, r["reference_model"])[2]
                for r in self.regions
            },
            {},
            self.assets,
            {},
        )

        traces = self.root / "ep"
        for r in range(2):
            for group, arg, value, result in (
                ("z", "x", 2.0, "a"),
                ("a", "s", -0.5, "y"),
            ):
                folder = traces / "boundaries" / group / str(r)
                folder.mkdir(parents=True)
                for role, values in (
                    ("inputs", [(1, "w", 1.0), (0, arg, value)]),
                    ("outputs", [(0, result, value + 1.0)]),
                ):
                    rows = []
                    for position, name, number in values:
                        file = folder / f"{role}-{position}.bin"
                        file.write_bytes(struct.pack("<f", number))
                        rows.append(
                            dict(
                                tensor(name),
                                position=position,
                                file=file.name,
                                sha256=file_hash(file),
                            )
                        )
                    v2.write(folder / (role + ".json"), rows)

        def replay(result):
            dirs, evidence = {}, {}
            with patch.object(v2, "native", side_effect=self.cpu_stage_worker):
                v2.replay_boundaries(
                    case,
                    BUILD,
                    self.root,
                    self.root / result,
                    traces,
                    self.root / "baselines",
                    v2.environment_info(BUILD, self.env),
                    self.env,
                    "cpu_only",
                    dirs,
                    evidence,
                    dict(assets={}),
                )
            return dirs, evidence

        dirs, proof = replay("replayed")
        self.assertEqual(len(proof["boundaries"]), 4)
        for rid in self.assets:
            self.assertEqual(dirs[rid, "onnx_cpu", 0], dirs[rid, "onnx_cpu", 1])
            for r in range(2):
                local = dirs[rid, "onnx_cpu", r] / "0-0.bin"
                expected = struct.pack("<f", 3.0 if rid == "first" else 0.5)
                self.assertEqual(local.read_bytes(), expected)
                for role in ("coreai_direct", "ort_ep"):
                    self.assertEqual(
                        (dirs[rid, role] / f"{r}-0.bin").read_bytes(), expected
                    )

        (traces / "boundaries/a/0/inputs-0.bin").write_bytes(struct.pack("<f", 99.0))
        with self.assertRaisesRegex(ContractError, "captured boundary bytes mismatch"):
            replay("stale")
