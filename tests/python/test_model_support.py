"""Verify static specialization against the original ONNX execution."""
import sys
from pathlib import Path
import tempfile
import unittest
import numpy as np
import onnx
from onnx import helper as h, numpy_helper, TensorProto as T
from onnx.reference import ReferenceEvaluator

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.common.model_support import (
    specialize,
    graph_ir,
    fuse_static_linear,
    stage_external_weight,
)


class ExternalWeights(unittest.TestCase):
    def test_staged_weight_has_its_own_file_in_the_model_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "weights.bin"
            target = root / "models" / "weights.bin"
            source.write_bytes(bytes(range(32)))
            stage_external_weight(source, target)
            self.assertFalse(source.samefile(target))
            self.assertEqual(source.read_bytes(), target.read_bytes())


class Specialization(unittest.TestCase):
    def model(self):
        graph = h.make_graph(
            [
                h.make_node("Shape", ["x"], ["shape"]),
                h.make_node("Reshape", ["x", "shape"], ["y"]),
            ],
            "shape_probe",
            [h.make_tensor_value_info("x", T.FLOAT, ["batch", 3])],
            [h.make_tensor_value_info("y", T.FLOAT, ["batch", 3])],
        )
        return h.make_model(graph, opset_imports=[h.make_opsetid("", 14)], ir_version=8)

    def test_folds_shape_and_preserves_values(self):
        original = self.model()
        fixed = specialize(original, {"x": [2, 3]})
        self.assertEqual(fixed.opset_import[0].version, 17)
        self.assertEqual([n.op_type for n in fixed.graph.node], ["Reshape"])
        self.assertEqual(
            original.graph.input[0].type.tensor_type.shape.dim[0].dim_param, "batch"
        )

        feed = {"x": np.arange(6, dtype=np.float32).reshape(2, 3)}
        np.testing.assert_array_equal(
            ReferenceEvaluator(original).run(None, feed)[0],
            ReferenceEvaluator(fixed).run(None, feed)[0],
        )

        ir = graph_ir(fixed)
        self.assertEqual(ir["values"]["shape"]["dtype"], 7)
        self.assertTrue(ir["values"]["shape"]["constant"])
        self.assertEqual(ir["values"]["y"]["shape"], [2, 3])

    def test_constant_if_retains_captured_runtime_inputs(self):
        def branch(op):
            return h.make_graph(
                [h.make_node(op, ["x"], ["out"])],
                op,
                [],
                [h.make_tensor_value_info("out", T.FLOAT, [2, 3])],
            )

        graph = h.make_graph(
            [
                h.make_node(
                    "If",
                    ["condition"],
                    ["y"],
                    then_branch=branch("Neg"),
                    else_branch=branch("Identity"),
                )
            ],
            "static_if",
            [h.make_tensor_value_info("x", T.FLOAT, [2, 3])],
            [h.make_tensor_value_info("y", T.FLOAT, [2, 3])],
            initializer=[
                numpy_helper.from_array(np.array(True, dtype=np.bool_), "condition")
            ],
        )
        original = h.make_model(
            graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8
        )
        fixed = specialize(original, {"x": [2, 3]})
        self.assertNotIn("If", [n.op_type for n in fixed.graph.node])
        feed = {"x": np.arange(6, dtype=np.float32).reshape(2, 3)}
        np.testing.assert_array_equal(
            ReferenceEvaluator(original).run(None, feed)[0],
            ReferenceEvaluator(fixed).run(None, feed)[0],
        )

    def test_linear_gemm_preserves_weights_and_batched_values(self):
        weights = np.arange(12, dtype=np.float32).reshape(3, 4) / 10
        bias = np.array([0.1, -0.2, 0.3, -0.4], dtype=np.float32)
        graph = h.make_graph(
            [
                h.make_node("MatMul", ["x", "w"], ["a"]),
                h.make_node("Add", ["a", "b"], ["y"]),
            ],
            "linear",
            [h.make_tensor_value_info("x", T.FLOAT, [2, 2, 3])],
            [h.make_tensor_value_info("y", T.FLOAT, [2, 2, 4])],
            initializer=[
                numpy_helper.from_array(weights, "w"),
                numpy_helper.from_array(bias, "b"),
            ],
        )
        original = onnx.shape_inference.infer_shapes(
            h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8)
        )

        fused = fuse_static_linear(original)
        onnx.checker.check_model(fused, full_check=True)
        self.assertEqual(
            [n.op_type for n in fused.graph.node], ["Reshape", "Gemm", "Reshape"]
        )
        w = next(t for t in fused.graph.initializer if t.name.endswith("/weight"))
        np.testing.assert_array_equal(numpy_helper.to_array(w), weights.T)

        for seed in range(3):
            feed = {
                "x": np.random.default_rng(seed)
                .normal(size=(2, 2, 3))
                .astype(np.float32)
            }
            np.testing.assert_allclose(
                ReferenceEvaluator(original).run(None, feed)[0],
                ReferenceEvaluator(fused).run(None, feed)[0],
                atol=1e-6,
                rtol=1e-6,
            )

    def test_linear_fusion_preserves_observable_intermediate(self):
        graph = h.make_graph(
            [
                h.make_node("MatMul", ["x", "w"], ["a"]),
                h.make_node("Add", ["a", "b"], ["y"]),
            ],
            "observable",
            [h.make_tensor_value_info("x", T.FLOAT, [2, 3])],
            [
                h.make_tensor_value_info("a", T.FLOAT, [2, 4]),
                h.make_tensor_value_info("y", T.FLOAT, [2, 4]),
            ],
            initializer=[
                numpy_helper.from_array(np.ones((3, 4), np.float32), "w"),
                numpy_helper.from_array(np.ones(4, np.float32), "b"),
            ],
        )
        model = onnx.shape_inference.infer_shapes(
            h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8)
        )
        self.assertEqual(
            [n.op_type for n in fuse_static_linear(model).graph.node], ["MatMul", "Add"]
        )

    def test_requires_explicit_input_shape(self):
        with self.assertRaisesRegex(ValueError, "Missing explicit"):
            specialize(self.model(), {})


if __name__ == "__main__":
    unittest.main()
