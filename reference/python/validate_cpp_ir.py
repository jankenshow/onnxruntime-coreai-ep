"""Development-only semantic check of C++-emitted IR using Apple's registered dialects.

Passing this check does not demonstrate a native artifact writer or real inference.
"""
from pathlib import Path
import argparse

from coreai.authoring import AIProgram, Context
from coreai._compiler.ir import Module
from coreai._compiler._mlir_libs._coreaiIR._bindings.compiler import (
    run_pre_compilation_rewrite,
)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, nargs="+")
    parser.add_argument("--reference-asset", type=Path)
    args = parser.parse_args()
    if args.reference_asset and len(args.input) != 1:
        parser.error("--reference-asset requires exactly one input")
    for path in args.input:
        with Context():
            module = Module.parse(path.read_text())
            module.operation.verify()
            run_pre_compilation_rewrite(module=module)
            module.operation.verify()
            if args.reference_asset:
                AIProgram._from_mlir_module(module).save_asset(args.reference_asset)
        print(f"PASS: {path}")
    print(
        f"Verified {len(args.input)} C++ IR modules with Python reference checker; inference not tested"
    )
