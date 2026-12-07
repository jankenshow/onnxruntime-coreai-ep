"""CPU-reference failures must retain all outputs and later input evidence."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.common.model_support import runtime_environment

ROOT = Path(__file__).resolve().parents[2]

BUILD = Path(os.environ.get("COREAI_TEST_BUILD_DIR", ROOT / "build/release")).resolve()


class CpuReferenceEvidence(unittest.TestCase):
    @unittest.skipUnless(
        (BUILD / "coreai_model_validate").is_file(),
        "build the native validation tool first",
    )
    def test_first_mismatch_keeps_every_later_input_and_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fixtures = root / "fixtures"
            fixtures.mkdir()
            graph = helper.make_graph(
                [
                    helper.make_node("Add", ["x", "bias"], ["y"]),
                    helper.make_node("Add", ["y", "y"], ["z"]),
                ],
                "cpu_reference_probe",
                [helper.make_tensor_value_info("x", TensorProto.FLOAT, [3])],
                [
                    helper.make_tensor_value_info(n, TensorProto.FLOAT, [3])
                    for n in ["y", "z"]
                ],
                initializer=[
                    numpy_helper.from_array(np.ones(3, dtype=np.float32), "bias")
                ],
            )
            onnx.save(
                helper.make_model(
                    graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8
                ),
                fixtures / "model.onnx",
            )

            def tensor(name, data):
                return dict(name=name, shape=[3], data=data.tolist())

            runs = []
            for repeat in range(3):
                x = np.arange(3, dtype=np.float32) + repeat
                runs.append(
                    dict(
                        inputs=[tensor("x", x)],
                        outputs=[tensor("y", x + 1), tensor("z", 2 * (x + 1))],
                    )
                )

            runs[0]["outputs"][0]["data"][0] += 0.01
            suite = dict(
                schema_version=1,
                validation_id="cpu-reference-contract",
                model_sha256="unit-test",
                models=[dict(name="probe", model="model.onnx", runs=runs)],
            )
            build = BUILD

            for correct in [False, True]:
                if correct:
                    runs[0]["outputs"][0]["data"][0] -= 0.01
                (fixtures / "suite.json").write_text(json.dumps(suite))
                output = root / ("correct" if correct else "mismatch")
                output.mkdir()
                report = output / "report.json"
                command = [
                    build / "coreai_model_validate",
                    fixtures,
                    build / "libonnxruntime_providers_coreai.dylib",
                    "cpu_reference",
                    report,
                    "--low-memory",
                ]
                result = subprocess.run(
                    list(map(str, command)),
                    env=runtime_environment(build),
                    capture_output=True,
                    text=True,
                    timeout=30,
                )

                data = json.loads(report.read_text())
                self.assertEqual(data["completed"], correct)
                self.assertEqual(
                    result.returncode,
                    0 if correct else 1,
                    result.stdout + result.stderr,
                )
                case = data["cases"][0]
                self.assertEqual(case["runs"], 3)
                self.assertEqual(len(case["numerical_checks"]), 6)
                self.assertEqual(
                    sum(c["failed_elements"] for c in case["numerical_checks"]),
                    0 if correct else 1,
                )
                self.assertEqual(
                    len(list((output / "cpu-tensors/probe").glob("*.bin"))), 6
                )
                np.testing.assert_array_equal(
                    np.fromfile(output / "cpu-tensors/probe/2-1.bin", dtype="<f4"),
                    np.array([6, 8, 10], dtype=np.float32),
                )


if __name__ == "__main__":
    unittest.main()
