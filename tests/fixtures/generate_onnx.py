"""Small ONNX fixtures. Uses ONNX only; never imports the Core AI converter."""
from pathlib import Path
import argparse
import numpy as np
import onnx
from onnx import TensorProto, helper as h, numpy_helper


def generate(destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)

    def value(name, shape):
        return h.make_tensor_value_info(name, TensorProto.FLOAT, shape)

    def save(name, nodes, inputs, outputs, constants=(), intermediate=()):
        graph = h.make_graph(
            nodes,
            name,
            inputs,
            outputs,
            initializer=[
                numpy_helper.from_array(array, key) for key, array in constants
            ],
            value_info=intermediate,
        )
        model = h.make_model(
            graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8
        )
        onnx.checker.check_model(model)
        model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
        onnx.save(model, destination / f"{name}.onnx")

    x, w, y = value("x", [2, 3]), value("w", [2, 3]), value("y", [2, 3])
    save("add", [h.make_node("Add", ["x", "w"], ["y"])], [x, w], [y])
    save(
        "matmul",
        [h.make_node("MatMul", ["x", "w"], ["y"])],
        [x, value("w", [3, 2])],
        [value("y", [2, 2])],
    )

    for kind in ("matmul_weight", "matmul_weight_changed"):
        weights = np.arange(6, dtype=np.float32).reshape(3, 2) + (
            1 if kind.endswith("changed") else 0
        )
        save(
            kind,
            [h.make_node("MatMul", ["x", "weight"], ["y"])],
            [x],
            [value("y", [2, 2])],
            [("weight", weights)],
        )

    save(
        "mixed",
        [
            h.make_node("Add", ["x", "w"], ["a"]),
            h.make_node("Sin", ["a"], ["s"]),
            h.make_node("Add", ["s", "w"], ["y"]),
        ],
        [x, w],
        [y],
    )
    save(
        "diamond",
        [
            h.make_node("Add", ["x", "w"], ["a"]),
            h.make_node("Sin", ["a"], ["s"]),
            h.make_node("Add", ["a", "s"], ["y"]),
        ],
        [x, w],
        [y],
    )

    save(
        "multi_output",
        [
            h.make_node("Add", ["x", "w"], ["y"]),
            h.make_node("MatMul", ["x", "p"], ["z"]),
        ],
        [x, w, value("p", [3, 2])],
        [y, value("z", [2, 2])],
    )
    save(
        "multi_output_same_shape",
        [
            h.make_node("Add", ["x", "w"], ["y"]),
            h.make_node("MatMul", ["x", "p"], ["z"]),
        ],
        [x, w, value("p", [3, 3])],
        [y, value("z", [2, 3])],
    )

    save("unsupported", [h.make_node("Sin", ["x"], ["y"])], [x], [y])
    save(
        "mlp",
        [
            h.make_node("MatMul", ["x", "w1"], ["a"]),
            h.make_node("Add", ["a", "b1"], ["b"]),
            h.make_node("Relu", ["b"], ["c"]),
            h.make_node("MatMul", ["c", "w2"], ["d"]),
            h.make_node("Add", ["d", "b2"], ["y"]),
        ],
        [x],
        [value("y", [2, 2])],
        [
            ("w1", np.arange(12, dtype=np.float32).reshape(3, 4) / 12),
            ("b1", np.array([-0.1, 0.2, -0.3, 0.4], dtype=np.float32)),
            ("w2", np.arange(8, dtype=np.float32).reshape(4, 2) / 8),
            ("b2", np.array([0.1, -0.2], dtype=np.float32)),
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    generate(parser.parse_args().output)
