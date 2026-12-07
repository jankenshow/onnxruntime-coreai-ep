"""Development-only reference assets; never imported by the EP runtime."""
from collections import OrderedDict
from pathlib import Path
import argparse
import json
from importlib.metadata import version

import numpy as np
from coreai.authoring import AIProgram, Module
from coreai._compiler.dialects import coreai
from coreai._compiler.ir import F32Type, RankedTensorType


def generate(destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for kind in ("add", "matmul", "matmul_weight", "matmul_weight_changed", "mlp"):
        module = Module.create()
        with module:
            lhs_type = RankedTensorType.get([2, 3], F32Type.get())
            rhs_type = RankedTensorType.get(
                [2, 3] if kind == "add" else [3, 2], F32Type.get()
            )
            constant = kind not in ("add", "matmul")
            graph = coreai.GraphOp(
                name="main",
                input_types=[lhs_type] if constant else [lhs_type, rhs_type],
                result_types=[],
                input_names=["x"] if constant else ["x", "w"],
            )
            with graph.block:
                x = graph.arguments[0]
                if kind == "mlp":
                    first = np.arange(12, dtype=np.float32).reshape(3, 4) / 12
                    bias = np.array([-0.1, 0.2, -0.3, 0.4], dtype=np.float32)
                    second = np.arange(8, dtype=np.float32).reshape(4, 2) / 8
                    result = coreai.broadcasting_batch_matmul(x, coreai.constant(first))
                    result = coreai.relu(
                        coreai.broadcasting_add(result, coreai.constant(bias))
                    )
                    result = coreai.broadcasting_batch_matmul(
                        result, coreai.constant(second)
                    )
                    result = coreai.broadcasting_add(
                        result, coreai.constant(np.array([0.1, -0.2], dtype=np.float32))
                    )
                else:
                    w = (
                        coreai.constant(
                            np.arange(6, dtype=np.float32).reshape(3, 2)
                            + (1 if kind.endswith("changed") else 0)
                        )
                        if constant
                        else graph.arguments[1]
                    )
                    result = (
                        coreai.add(x, w)
                        if kind == "add"
                        else coreai.broadcasting_batch_matmul(x, w)
                    )
            graph.set_outputs_spec_from_dict(OrderedDict(y=result))

        module.verify()
        (destination / f"{kind}.mlir").write_text(
            module._mlir_module.operation.get_asm(print_generic_op_form=True)
        )
        AIProgram(module).save_asset(destination / f"{kind}.aimodel")

    (destination / "versions.json").write_text(
        json.dumps(
            {
                "coreai-core": version("coreai-core"),
                "numpy": np.__version__,
                "purpose": "reference generation only; not a product dependency",
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    generate(parser.parse_args().output)
