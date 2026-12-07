"""Read/verify a native asset using Apple's reference importer; never saves it."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from coreai.authoring import Context
from coreai._compiler.ir import Module, FunctionType, RankedTensorType
from coreai._compiler._mlir_libs._coreaiIR._bindings.compiler import (
    load_module_from_bytecode,
    compile_to_binary,
    serialize_module,
)


def check(snapshot: Path, asset: Path, compile_dir: Path | None = None):
    graph = json.loads(snapshot.read_text())
    raw = (asset / "main.mlirb").read_bytes()
    assert (asset / "main.hash").read_bytes() == hashlib.sha256(
        raw
    ).digest(), "main.hash mismatch"

    with Context() as context:
        versioned = Module.parse(raw)
        versioned.operation.verify()
        # This exercises the real versioned importer, not just MLIR parsing or
        # AIModelAsset.summary(). A malformed root/location can pass inspection.
        module = load_module_from_bytecode(
            context=context._mlir_context, path=asset / "main.mlirb"
        )
        module.operation.verify()
        functions = [
            op for op in module.body.operations if op.operation.name == "coreai.graph"
        ]
        assert len(functions) == 1, "expected one imported function"
        function = functions[0]
        signature = FunctionType(function.attributes["function_type"].value)
        for key, types, attrs in (
            ("inputs", signature.inputs, "arg_attrs"),
            ("outputs", signature.results, "res_attrs"),
        ):
            assert len(types) == len(graph[key]), "signature count mismatch"
            if not graph[key]:
                continue  # The importer omits empty arg_attrs for zero-argument functions.
            names = function.attributes[attrs]
            for i, (name, value_type) in enumerate(zip(graph[key], types)):
                tensor = RankedTensorType(value_type)
                assert (
                    list(tensor.shape) == graph["values"][name]["shape"]
                ), "shape mismatch"
                assert str(tensor.element_type) == "f32", "FP32 was not preserved"
                assert names[i]["coreai.name"].value == name, "I/O name/order mismatch"

        constants = []
        for op in function.regions[0].blocks[0].operations:
            if (
                op.operation.name == "coreai.constant"
                and str(RankedTensorType(op.results[0].type).element_type) == "f32"
            ):
                constants.append(
                    (
                        list(RankedTensorType(op.results[0].type).shape),
                        np.asarray(op.attributes["value"]).tobytes(),
                    )
                )
        for name, value in graph["values"].items():
            if value["constant"] and value["dtype"] == 1:
                assert (
                    value["shape"],
                    bytes.fromhex(value["data_hex"]),
                ) in constants, f"constant bits changed: {name}"

        if compile_dir:
            compile_dir.mkdir(parents=True, exist_ok=False)
            compile_to_binary(module=module, output_directory=compile_dir)
            serialize_module(module=module, path=compile_dir / "main-universal.odix")
            assert (
                compile_dir / "main-universal.odix"
            ).stat().st_size > 8, "ODIX lowering produced no artifact"
    print(
        f"PASS: native bytecode, versioned import, I/O types and constant bits: {asset}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("asset", type=Path)
    parser.add_argument(
        "--compile-dir",
        type=Path,
        help="also lower the imported program to ODIX for verification",
    )
    args = parser.parse_args()
    check(args.snapshot, args.asset, args.compile_dir)
