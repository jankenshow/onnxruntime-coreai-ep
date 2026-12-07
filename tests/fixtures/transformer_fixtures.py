"""Small numeric probes for every expanded operator contract; no pretrained weights."""
from pathlib import Path
import numpy as np
import onnx
from onnx import helper as h, numpy_helper, TensorProto as T


def generate(output: Path, names=None):
    output.mkdir(parents=True, exist_ok=True)

    def case(name, op, shapes, out, constants=None, **attrs):
        if names is not None and name not in names:
            return
        constants = constants or {}
        inputs = [f"x{i}" for i in range(len(shapes))]
        graph = h.make_graph(
            [h.make_node(op, inputs, ["y"], **attrs)],
            name,
            [
                h.make_tensor_value_info(n, T.FLOAT, s)
                for i, (n, s) in enumerate(zip(inputs, shapes))
                if i not in constants
            ],
            [h.make_tensor_value_info("y", T.FLOAT, out)],
            [
                numpy_helper.from_array(np.asarray(v), inputs[i])
                for i, v in constants.items()
            ],
        )
        m = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8)
        onnx.checker.check_model(m, full_check=True)
        onnx.save(onnx.shape_inference.infer_shapes(m), output / (name + ".onnx"))

    for op in ("Sub", "Mul", "Div", "Pow"):
        case(op.lower(), op, [[2, 1, 3], [4, 3]], [2, 4, 3])
    for op in ("Erf", "Sqrt", "Tanh", "Identity"):
        case(op.lower(), op, [[2, 3]], [2, 3])
    case("batch_matmul", "MatMul", [[2, 1, 3, 4], [5, 4, 6]], [2, 5, 3, 6])

    case("transpose", "Transpose", [[2, 3, 4]], [4, 2, 3], perm=[2, 0, 1])
    case("transpose_default", "Transpose", [[2, 3, 4]], [4, 3, 2])
    case(
        "reshape",
        "Reshape",
        [[2, 3, 4], [3]],
        [2, 6, 2],
        {1: np.array([0, -1, 2], np.int64)},
    )
    case(
        "expand", "Expand", [[1, 3], [3]], [2, 4, 3], {1: np.array([2, 4, 3], np.int64)}
    )
    case("flatten", "Flatten", [[2, 3, 4]], [6, 4], axis=-1)

    case("softmax", "Softmax", [[2, 3, 4]], [2, 3, 4], axis=1)
    case("reduce_mean", "ReduceMean", [[2, 3, 4]], [3], axes=[0, -1], keepdims=0)
    case("reduce_mean_keep", "ReduceMean", [[2, 3, 4]], [2, 3, 1], axes=[-1])
    case(
        "layer_norm",
        "LayerNormalization",
        [[2, 3, 4], [3, 4], [3, 4]],
        [2, 3, 4],
        axis=1,
        epsilon=1e-5,
    )

    case("concat", "Concat", [[2, 3], [2, 4]], [2, 7], axis=-1)
    case(
        "gather",
        "Gather",
        [[2, 3, 4], []],
        [2, 3],
        {1: np.array(-1, np.int64)},
        axis=-1,
    )

    case(
        "conv", "Conv", [[1, 2, 8, 8], [3, 2, 2, 2], [3]], [1, 3, 4, 4], strides=[2, 2]
    )
    case(
        "gemm",
        "Gemm",
        [[3, 2], [4, 3], [4]],
        [2, 4],
        transA=1,
        transB=1,
        alpha=0.5,
        beta=2.0,
    )
