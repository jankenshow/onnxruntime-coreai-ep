"""Small native probes for SAM3 vision operators, independent of model weights."""
from pathlib import Path
import numpy as np
import onnx
from onnx import helper as h, numpy_helper, TensorProto as T


def generate(output: Path):
    output.mkdir(parents=True, exist_ok=True)

    def case(name, op, shapes, outs, constants=None, **attrs):
        constants = constants or {}
        inputs = [f"x{i}" for i in range(len(shapes))]
        names = [f"y{i}" for i in range(len(outs))]
        graph = h.make_graph(
            [h.make_node(op, inputs, names, **attrs)],
            name,
            [
                h.make_tensor_value_info(n, T.FLOAT, s)
                for i, (n, s) in enumerate(zip(inputs, shapes))
                if i not in constants
            ],
            [h.make_tensor_value_info(n, T.FLOAT, s) for n, s in zip(names, outs)],
            initializer=[
                numpy_helper.from_array(np.asarray(data), inputs[i])
                for i, data in constants.items()
            ],
        )
        model = h.make_model(
            graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8
        )
        onnx.checker.check_model(model, full_check=True)
        onnx.save(onnx.shape_inference.infer_shapes(model), output / (name + ".onnx"))

    case(
        "split",
        "Split",
        [[2, 3], [2]],
        [[2, 2], [2, 1]],
        {1: np.array([2, 1], np.int64)},
        axis=-1,
    )
    case("split_equal", "Split", [[4, 3]], [[2, 3], [2, 3]], axis=0)
    case(
        "squeeze",
        "Squeeze",
        [[1, 2, 1, 3], [2]],
        [[2, 3]],
        {1: np.array([0, -2], np.int64)},
    )

    case(
        "unsqueeze",
        "Unsqueeze",
        [[2, 3], [2]],
        [[1, 2, 3, 1]],
        {1: np.array([0, -1], np.int64)},
    )
    case("neg", "Neg", [[2, 3]], [[2, 3]])
    case("cast", "Cast", [[2, 3]], [[2, 3]], to=1)
    case(
        "slice",
        "Slice",
        [[2, 6], [1], [1], [1], [1]],
        [[2, 3]],
        {
            1: np.array([-5], np.int64),
            2: np.array([2**63 - 1], np.int64),
            3: np.array([-1], np.int64),
            4: np.array([2], np.int64),
        },
    )

    pads = np.array([0, 0, 1, 2, 0, 0, 1, 2], np.int64)
    case("pad", "Pad", [[1, 2, 3, 4], [8]], [[1, 2, 5, 8]], {1: pads})
    case(
        "pad_value",
        "Pad",
        [[1, 2, 3, 4], [8], []],
        [[1, 2, 5, 8]],
        {1: pads, 2: np.array(2.5, np.float32)},
    )
    case(
        "conv_padding",
        "Conv",
        [[1, 2, 4, 4], [3, 2, 3, 3], [3]],
        [[1, 3, 4, 4]],
        pads=[1, 1, 1, 1],
    )
    case(
        "conv_transpose",
        "ConvTranspose",
        [[1, 2, 3, 3], [2, 4, 2, 2], [4]],
        [[1, 4, 6, 6]],
        strides=[2, 2],
    )
    case(
        "max_pool",
        "MaxPool",
        [[1, 2, 4, 6]],
        [[1, 2, 2, 3]],
        kernel_shape=[2, 2],
        strides=[2, 2],
    )
