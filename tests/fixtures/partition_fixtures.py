"""Mixed ONNX DAGs with expected connected native regions, including CPU captures."""
from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, helper as h, numpy_helper


def generate(destination: Path):
    destination.mkdir(parents=True, exist_ok=True)
    specs = {}

    def value(name, shape=(2, 3)):
        return h.make_tensor_value_info(name, TensorProto.FLOAT, shape)

    def save(
        name,
        nodes,
        outputs,
        sizes,
        *,
        inputs=None,
        constants=(),
        optimization="disabled",
        shapes=None,
    ):
        graph = h.make_graph(
            nodes,
            name,
            inputs if inputs is not None else [value("x"), value("w")],
            [value(n, (shapes or {}).get(n, (2, 3))) for n in outputs],
            initializer=[
                numpy_helper.from_array(array, key) for key, array in constants
            ],
        )
        model = h.make_model(
            graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8
        )
        model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
        onnx.checker.check_model(model, full_check=True)
        onnx.save(model, destination / f"{name}.onnx")
        specs[name] = {"region_sizes": sorted(sizes), "optimization": optimization}

    def node(op, inputs, output):
        return h.make_node(op, inputs.split(), [output], name=output + "_node")

    islands = [
        node("Add", "x w", "a"),
        node("Relu", "a", "b"),
        node("Sin", "b", "s"),
        node("Add", "s w", "c"),
        node("Relu", "c", "y"),
    ]
    save("chain_islands", islands, ["y"], [2, 2])
    save("exported_internal", islands, ["a", "y"], [2, 2])
    save(
        "mlp_islands",
        [
            node("MatMul", "x w1", "a"),
            node("Add", "a b1", "b"),
            node("Relu", "b", "c"),
            node("Sin", "c", "s"),
            node("MatMul", "s w2", "d"),
            node("Add", "d b2", "y"),
        ],
        ["y"],
        [3, 2],
        inputs=[value("x")],
        shapes={"y": (2, 2)},
        constants=[
            ("w1", np.arange(12, dtype=np.float32).reshape(3, 4) / 12),
            ("b1", np.array([-0.1, 0.2, -0.3, 0.4], dtype=np.float32)),
            ("w2", np.arange(8, dtype=np.float32).reshape(4, 2) / 8),
            ("b2", np.array([0.1, -0.2], dtype=np.float32)),
        ],
    )
    save(
        "fanout_export",
        [
            node("Add", "x w", "a"),
            node("Relu", "a", "b"),
            node("Sin", "a", "s"),
            node("Add", "b w", "y"),
        ],
        ["y", "s", "a"],
        [3],
    )

    save(
        "diamond_barrier",
        [
            node("Add", "x w", "a"),
            node("Relu", "a", "b"),
            node("Sin", "b", "s"),
            node("Add", "b s", "c"),
            node("Relu", "c", "y"),
        ],
        ["y"],
        [2, 2],
    )
    save(
        "cross_regions",
        [
            node("Add", "x w", "a"),
            node("Relu", "x", "b"),
            node("Sin", "a", "u"),
            node("Sin", "b", "v"),
            node("Add", "a v", "y"),
            node("Add", "b u", "z"),
        ],
        ["y", "z"],
        [2, 1, 1],
    )
    save(
        "interleaved",
        [
            node("Add", "x w", "a"),
            node("Sin", "x", "s1"),
            node("Relu", "a", "b"),
            node("Sin", "w", "s2"),
            node("Add", "b w", "y"),
        ],
        ["y", "s1", "s2"],
        [3],
    )
    save(
        "disconnected_islands",
        [
            node("Add", "x w", "a"),
            node("Relu", "a", "y"),
            node("Relu", "w", "b"),
            node("Add", "b w", "z"),
            node("Sin", "x", "s"),
        ],
        ["y", "z", "s"],
        [2, 2],
    )

    save(
        "repeated_operand",
        [node("Relu", "x", "a"), node("Add", "a a", "y"), node("Sin", "w", "s")],
        ["y", "s"],
        [2],
    )
    save(
        "gapped_identity",
        [
            node("Add", "x w", "a"),
            node("Identity", "a", "removed"),
            node("Relu", "removed", "b"),
            node("Sin", "b", "s"),
            node("Add", "s w", "c"),
            node("Relu", "c", "y"),
        ],
        ["y"],
        [2, 2],
        optimization="basic",
    )
    save("unsupported_only", [node("Sin", "x", "y")], ["y"], [], inputs=[value("x")])

    for condition in (True, False):
        then = h.make_graph(
            [node("Sin", "b", "branch_y")], "then", [], [value("branch_y")]
        )
        otherwise = h.make_graph(
            [node("Cos", "b", "branch_y")], "else", [], [value("branch_y")]
        )
        save(
            "implicit_if_" + str(condition).lower(),
            [
                node("Add", "x w", "a"),
                node("Relu", "a", "b"),
                h.make_node(
                    "If", ["condition"], ["s"], then_branch=then, else_branch=otherwise
                ),
                node("Add", "b s", "c"),
                node("Relu", "c", "y"),
            ],
            ["y"],
            [2, 2],
            constants=[("condition", np.array(condition, dtype=np.bool_))],
        )
    return specs
