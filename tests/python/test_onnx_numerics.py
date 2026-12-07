"""Numerical diagnosis must preserve source graphs and use explicit precision."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
import onnx
from onnx import helper as h, numpy_helper as n, TensorProto as T

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.common.onnx_numerics import gelu_multiply, promote_fp64
from tools.sam3.diagnose_sam3 import metrics
from tools.common.model_support import runtime_environment

ROOT = Path(__file__).resolve().parents[2]


def graph():
    nodes = [
        h.make_node(
            "LayerNormalization",
            ["x", "scale", "bias"],
            ["norm"],
            axis=-1,
            epsilon=1e-6,
        ),
        h.make_node("Div", ["norm", "sqrt2"], ["arg"]),
        h.make_node("Erf", ["arg"], ["y"]),
    ]
    initializers = [
        n.from_array(np.ones(3, np.float32), "scale"),
        n.from_array(np.zeros(3, np.float32), "bias"),
        n.from_array(np.array(math.sqrt(2), np.float32), "sqrt2"),
    ]
    return h.make_model(
        h.make_graph(
            nodes,
            "probe",
            [h.make_tensor_value_info("x", T.FLOAT, [2, 3])],
            [h.make_tensor_value_info("y", T.FLOAT, [2, 3])],
            initializers,
        ),
        opset_imports=[h.make_opsetid("", 17)],
        ir_version=8,
    )


class ArithmeticVariants(unittest.TestCase):
    def test_gelu_pattern_rewrite_is_local_and_keeps_source(self):
        source = graph()
        before = source.SerializeToString()
        variant, count = gelu_multiply(source)
        self.assertEqual(count, 1)
        self.assertEqual(source.SerializeToString(), before)
        self.assertEqual(variant.graph.node[1].op_type, "Mul")
        w = {t.name: n.to_array(t) for t in variant.graph.initializer}
        self.assertEqual(
            w[variant.graph.node[1].input[1]], np.float32(1 / math.sqrt(2))
        )

        variant.graph.node[2].op_type = "Identity"
        unchanged, count = gelu_multiply(variant)
        self.assertEqual(count, 0)

    def test_double_promotion_distinguishes_literal_and_analytic_constants(self):
        source = graph()
        before = source.SerializeToString()
        for analytic in [False, True]:
            variant, changes = promote_fp64(source, analytic)
            self.assertEqual(changes["explicit_double_layernorms"], 1)
            self.assertEqual(changes["analytic_gelu_constants"], int(analytic))
            self.assertEqual(
                variant.graph.input[0].type.tensor_type.elem_type, T.DOUBLE
            )
            self.assertNotIn(
                "LayerNormalization", [x.op_type for x in variant.graph.node]
            )
            self.assertEqual(variant.graph.node[-1].domain, "coreai.ep.probe")
            value = next(
                n.to_array(t).item()
                for t in variant.graph.initializer
                if t.name == "sqrt2"
            )
            self.assertEqual(
                value, math.sqrt(2) if analytic else float(np.float32(math.sqrt(2)))
            )
        self.assertEqual(source.SerializeToString(), before)

    def test_metrics_preserve_shape_and_nonfinite_failures(self):
        with self.assertRaisesRegex(ValueError, "shape mismatch"):
            metrics(np.ones((2, 3)), np.ones(6))
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            metrics(np.array([np.nan]), np.array([0.0]))
        self.assertEqual(
            metrics(np.array([0.01]), np.array([0.0]))["failed_elements"], 1
        )


class NativeProbe(unittest.TestCase):
    def test_double_erf_and_explicit_layernorm_against_numpy(self):
        build = Path(
            os.environ.get("COREAI_TEST_BUILD_DIR", ROOT / "build/release")
        ).resolve()
        probe = build / "coreai_onnx_probe"
        if not probe.is_file():
            self.skipTest("Build coreai_onnx_probe or set COREAI_TEST_BUILD_DIR")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = graph()
            model, changes = promote_fp64(source, analytic_gelu=True)
            onnx.save(model, root / "model.onnx")
            x = np.array([[0.5, 1.0, -2.0], [7.0, 7.0001, 7.0003]], dtype="<f8")
            x.tofile(root / "input.bin")
            (root / "input.json").write_text(
                json.dumps(
                    dict(
                        inputs=[
                            dict(
                                name="x",
                                shape=[2, 3],
                                dtype="float64",
                                data_file="input.bin",
                            )
                        ],
                        outputs=["y"],
                    )
                )
            )

            result = subprocess.run(
                [probe, root / "model.onnx", root / "input.json", root / "output"],
                env=runtime_environment(build),
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

            actual = np.fromfile(root / "output/0.bin", dtype="<f8").reshape(2, 3)
            eps = next(
                a.f for a in source.graph.node[0].attribute if a.name == "epsilon"
            )
            centered = x - x.mean(axis=-1, keepdims=True)
            arg = (
                centered
                / np.sqrt((centered**2).mean(axis=-1, keepdims=True) + eps)
                / math.sqrt(2)
            )
            expected = np.array([math.erf(v) for v in arg.flat]).reshape(2, 3)
            np.testing.assert_allclose(actual, expected, atol=1e-13, rtol=1e-13)

            # A trailing byte must not silently alter a same-input experiment.
            with (root / "input.bin").open("ab") as f:
                f.write(b"x")
            result = subprocess.run(
                [probe, root / "model.onnx", root / "input.json", root / "invalid"],
                env=runtime_environment(build),
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("input size mismatch", result.stderr)


if __name__ == "__main__":
    unittest.main()
