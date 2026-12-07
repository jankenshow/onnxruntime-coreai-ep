"""Shared fixtures for native serialization and automatic EP compilation."""
from pathlib import Path
import numpy as np
import onnx
from onnx import helper as h, TensorProto, numpy_helper
from .generate_onnx import generate as generate_base


def generate(destination: Path) -> None:
    generate_base(destination)
    models = destination
    extras = {
        "broadcast": ("Add", [(2, 1, 3), (4, 3)], (2, 4, 3)),
        "scalar_add": ("Add", [(), (2, 3)], (2, 3)),
        "relu": ("Relu", [(2, 3)], (2, 3)),
        "scalar_relu": ("Relu", [()], ()),
    }
    for kind, (op, shapes, shape) in extras.items():
        names = ["x", "w"][: len(shapes)]
        graph = h.make_graph(
            [h.make_node(op, names, ["y"])],
            kind,
            [
                h.make_tensor_value_info(name, TensorProto.FLOAT, dims)
                for name, dims in zip(names, shapes)
            ],
            [h.make_tensor_value_info("y", TensorProto.FLOAT, shape)],
        )
        model = h.make_model(
            graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8
        )
        onnx.checker.check_model(model, full_check=True)
        onnx.save(model, models / f"{kind}.onnx")

    graph = h.make_graph(
        [h.make_node("MatMul", ["x", "w"], ["y"])],
        "constant_only",
        [],
        [h.make_tensor_value_info("y", TensorProto.FLOAT, [2, 2])],
        initializer=[
            numpy_helper.from_array(np.arange(6, dtype=np.float32).reshape(2, 3), "x"),
            numpy_helper.from_array(np.arange(6, dtype=np.float32).reshape(3, 2), "w"),
        ],
    )
    onnx.save(
        h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8),
        models / "constant_only.onnx",
    )

    names = ['x"入力', "w\\weight", 'y"出力']
    graph = h.make_graph(
        [h.make_node("Add", names[:2], names[2:])],
        "named_io",
        [h.make_tensor_value_info(n, TensorProto.FLOAT, [2, 3]) for n in names[:2]],
        [h.make_tensor_value_info(names[2], TensorProto.FLOAT, [2, 3])],
    )
    onnx.save(
        h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8),
        models / "named_io.onnx",
    )
