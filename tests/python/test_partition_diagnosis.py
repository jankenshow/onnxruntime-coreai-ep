"""Regression checks for attribution of propagated FP32 errors at a partition boundary."""
import hashlib
from pathlib import Path
from types import SimpleNamespace
import os
import struct
import tempfile
import unittest

from onnx import helper

from tools.common.model_support import runtime_environment
from tools.validation.diagnose_partitions import (
    compare_regions,
    declaration,
    region_model,
    verify_endpoints,
)
from tools.validation.validation_contract import ContractError


BUILD = Path(os.environ.get("COREAI_TEST_BUILD_DIR", "build/release")).resolve()


def spec(name):
    return dict(name=name, shape=[1], dtype="float32")


class PartitionDiagnosis(unittest.TestCase):
    @unittest.skipUnless(
        (BUILD / "coreai_contract_run").is_file(), "build the validation workers first"
    )
    def test_local_error_and_propagated_error(self):
        # The first asset adds one in error. The second correctly negates the value it received.
        graph = helper.make_graph(
            [
                helper.make_node("Neg", ["x"], ["a"]),
                helper.make_node("Neg", ["a"], ["y"]),
            ],
            "twice",
            [declaration(spec("x"))],
            [declaration(spec("y"))],
        )
        source = helper.make_model(
            graph, ir_version=8, opset_imports=[helper.make_opsetid("", 17)]
        )
        specs = {n: spec(n) for n in ("x", "a", "y")}
        with self.assertRaisesRegex(ContractError, "slice dependencies"):
            region_model(source, [1], [spec("x")], [spec("y")])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            observed = {"x": 2.0, "a": -1.0, "y": 1.0}
            cpu_files = {}
            hashes = {}
            for name in observed:
                data = struct.pack("<f", observed[name])
                (root / name).write_bytes(data)
                hashes[name] = hashlib.sha256(data).hexdigest()

            stages, captures = [], {}
            for i, (arg, out, expected) in enumerate(
                [("x", "a", -2.0), ("a", "y", 2.0)]
            ):
                entry = dict(asset=out, graph_inputs=[arg], graph_outputs=[out])
                stages.append((dict(id=out, nodes=[i], outputs=[specs[out]]), entry))
                data = {
                    role: {n: dict(specs[n], sha256=hashes[n], file=n)}
                    for role, n in [("inputs", arg), ("outputs", out)]
                }
                captures[frozenset([out])] = root, data
                cpu_files[out] = root / (out + ".cpu")
                cpu_files[out].write_bytes(struct.pack("<f", expected))

            ep = root / "ep/tensors"
            ep.mkdir(parents=True)
            (ep / "0-0.bin").hardlink_to(root / "y")
            case = SimpleNamespace(
                input_hashes={"x": hashes["x"]},
                run=dict(outputs=[spec("y")]),
                model=dict(profile_id="fp32-small-v1"),
            )
            report = dict(
                regions=[], first_exceedance=dict(local=None, accumulated=None)
            )

            compare_regions(
                case,
                source,
                specs,
                stages,
                captures,
                cpu_files,
                root,
                BUILD,
                runtime_environment(BUILD),
                root,
                report,
            )

            rows = [r["outputs"][0] for r in report["regions"]]
            self.assertEqual(
                [(r["local"]["status"], r["accumulated"]["status"]) for r in rows],
                [("fail", "fail"), ("pass", "fail")],
            )
            self.assertEqual(report["first_exceedance"]["local"]["asset"], "a")

    def test_taps_must_preserve_public_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("baseline", "cpu", "ep", "product"):
                (root / name).mkdir()
                (root / name / "0-0.bin").write_bytes(struct.pack("<f", 2.0))
            args = (
                {"y": 0},
                root / "baseline",
                {"y": root / "cpu/0-0.bin"},
                root / "ep",
                root / "product",
            )
            verify_endpoints(*args)
            for name in ("cpu", "ep"):
                path = root / name / "0-0.bin"
                path.write_bytes(struct.pack("<f", 3.0))
                with self.assertRaisesRegex(ContractError, "changed public output y"):
                    verify_endpoints(*args)
                path.write_bytes(struct.pack("<f", 2.0))
