"""Native EPContext export, relocation and compiler-free restoration with real ORT."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import onnx
from onnx import helper as h, TensorProto, numpy_helper

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests.fixtures.native_fixtures import generate as native_fixtures
from tests.fixtures.partition_fixtures import generate as partition_fixtures


def attributes(node):
    return {a.name: h.get_attribute_value(a) for a in node.attribute}


def prove_equal_shape_outputs(work, build, plugin, context, original, execute):
    """Check public name mapping on the restored session, then exchange only its returned values."""
    root = work / "equal-shape-proof"
    root.mkdir()
    attrs = attributes(onnx.load(context).graph.node[0])
    payload = attrs["ep_cache_context"]
    notes = json.loads(attrs["notes"])
    assert (
        attrs["embed_mode"] == 1
        and hashlib.sha256(payload).hexdigest() == notes["sha256"]
    )

    key = notes["graph"]
    part = json.loads(payload)["partitions"][key]
    asset = root / "restored.aimodel"
    asset.mkdir()
    for name, data in part["files"].items():
        path = (asset / name).resolve()
        if not path.is_relative_to(asset) or path == asset:
            raise ValueError("Invalid artifact member")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(bytes.fromhex(data))
    entry = dict(
        asset=asset.name,
        sha256=part["asset_sha256"],
        function=part["function"],
        graph_inputs=part["graph"]["inputs"],
        graph_outputs=part["graph"]["outputs"],
        input_names=part["input_names"],
        output_names=part["output_names"],
    )
    for filename, entries in (("asset.json", {key: entry}), ("empty.json", {})):
        (root / filename).write_text(
            json.dumps(dict(schema_version=2, entries=entries))
        )

    inputs = [
        dict(name=n, dtype="float32", shape=[2, 3], data=[1.0] * 6) for n in ("x", "w")
    ]
    inputs.append(
        dict(name="p", dtype="float32", shape=[3, 3], data=np.eye(3).flatten().tolist())
    )
    outputs = [dict(name=n, dtype="float32", shape=[2, 3]) for n in ("y", "z")]
    paths = {}
    for role in ("onnx_cpu", "coreai_direct", "ort_ep"):
        restored = role == "ort_ep"
        order = list(reversed(outputs)) if restored else outputs
        repeats = 1 if role == "onnx_cpu" else 2
        job = dict(
            schema_version=2,
            role=role,
            model=(context if restored else original).relative_to(work).as_posix(),
            catalog=(root / ("empty.json" if restored else "asset.json"))
            .relative_to(work)
            .as_posix(),
            inputs=inputs,
            outputs=order,
            repeats=repeats,
            policy="cpu_only",
        )
        job_path = root / (role + ".json")
        job_path.write_text(json.dumps(job))
        directory = root / role
        log = execute(
            "context-pair-" + role,
            [build / "coreai_contract_run", work, job_path, plugin, directory],
        )
        observed = json.loads(log.strip().splitlines()[-1])
        assert observed["role"] == role and observed["outputs"] == order
        if restored:
            assert observed["partitions"] == 1 and observed["coreai_runs"] == repeats
        if role == "coreai_direct":
            assert [observed["asset_sha256"], observed["function"]] == [
                entry["sha256"],
                entry["function"],
            ]
        for i, spec in enumerate(order):
            name = spec["name"]
            for r in range(repeats):
                paths[role, r, name] = directory / f"{r}-{i}.bin"
            if role == "onnx_cpu":
                np.testing.assert_array_equal(
                    np.fromfile(paths[role, 0, name], dtype="<f4"),
                    np.full(6, 2 if name == "y" else 1),
                )

    for r in range(2):
        for name, other in (("y", "z"), ("z", "y")):
            direct = paths["coreai_direct", r, name]
            cpu = paths["onnx_cpu", 0, name]
            judge = build / "coreai_validation_judge"
            execute(
                f"context-pair-{r}-{name}-conversion",
                [judge, "numeric", 6, "1e-5", "1e-4", direct, cpu],
            )
            if r:
                for role in ("coreai_direct", "ort_ep"):
                    execute(
                        f"context-pair-{name}-{role}-repeat",
                        [
                            judge,
                            "bits",
                            6,
                            0,
                            0,
                            paths[role, r, name],
                            paths[role, 0, name],
                        ],
                    )

            for swapped in (False, True):
                ep = paths["ort_ep", r, other if swapped else name]
                for mode, reference in (("numeric", cpu), ("bits", direct)):
                    label = f"context-pair-{r}-{name}-{mode}" + (
                        "-swapped" if swapped else ""
                    )
                    command = [judge, mode, 6, "1e-5", "1e-4", ep, reference]
                    result = json.loads(
                        execute(
                            label, command, error='"status":"fail"' if swapped else None
                        )
                    )
                    assert result["elements"] == 6 and result["failed_elements"] == (
                        6 if swapped else 0
                    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--runtime-plugin", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--timeout", type=float, default=120)

    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("invalid timeout")
    build = args.build.resolve()
    work = (
        args.output_dir.absolute()
        if args.output_dir
        else Path(tempfile.mkdtemp(prefix="context-integration-", dir=build))
    )
    if args.output_dir:
        work.mkdir(parents=True, exist_ok=False)
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    native_environment = dict(
        environment,
        PATH=str(work / "no-executables"),
        PYTHONHOME=str(work / "no-python"),
        PYTHONPATH=str(work / "no-python"),
    )
    cases, packages = [], []
    completed = runtime_started = False

    def execute(label, command, error=None, native=True):
        command = [str(x) for x in command]
        try:
            result = subprocess.run(
                command,
                env=native_environment if native else environment,
                cwd=work,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=args.timeout,
            )
            code, output = result.returncode, result.stdout
        except subprocess.TimeoutExpired as timeout:
            output = timeout.stdout or b""
            if isinstance(output, bytes):
                output = output.decode(errors="replace")
            code, output = 124, output + "\nTIMEOUT\n"

        passed = code != 0 and error in output if error else code == 0
        (work / f"{len(cases):03d}-{label}.log").write_text(output)
        cases.append(
            {
                "name": label,
                "passed": passed,
                "returncode": code,
                "expected_failure": error,
                "python_unavailable": native,
                "command": command,
            }
        )
        if not passed:
            raise RuntimeError(f"{label} failed (exit {code}):\n{output}")
        print(f"PASS {label}", flush=True)
        return output

    def smoke(model, *options, compiler=False):
        return [
            build / "coreai_ep_smoke",
            build / "libonnxruntime_providers_coreai.dylib"
            if compiler
            else args.runtime_plugin.absolute(),
            model,
            *options,
        ]

    def restore(model, count, *options):
        return smoke(
            model,
            "--expected-partitions",
            count,
            "--expected-generations",
            0,
            "--expected-hits",
            0,
            "--expected-repairs",
            0,
            "--repeat",
            5,
            "--cpu-only",
            1,
            *options,
        )

    try:
        source, reference = work / "source", work / "reference"
        source.mkdir()
        reference.mkdir()
        native_fixtures(source)
        partition_fixtures(source)
        # Shared immutable weights must survive on both the native and CPU side.
        graph = h.make_graph(
            [
                h.make_node("Add", ["x", "w"], ["a"]),
                h.make_node("Sin", ["w"], ["s"]),
                h.make_node("Add", ["a", "s"], ["y"]),
            ],
            "external_cpu_weights",
            [h.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])],
            [h.make_tensor_value_info("y", TensorProto.FLOAT, [2, 3])],
            initializer=[
                numpy_helper.from_array(
                    np.arange(6, dtype=np.float32).reshape(2, 3), "w"
                )
            ],
        )
        model = h.make_model(
            graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8
        )
        model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
        onnx.save_model(
            model,
            source / "external_cpu_weights.onnx",
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location="weights.bin",
            size_threshold=0,
        )

        selected = {
            "add": 1,
            "mlp": 1,
            "multi_output": 1,
            "multi_output_same_shape": 1,
            "constant_only": 1,
            "named_io": 1,
            "chain_islands": 2,
            "fanout_export": 1,
            "cross_regions": 3,
            "gapped_identity": 2,
            "implicit_if_false": 2,
            "external_cpu_weights": 1,
        }
        for kind, count in selected.items():
            model = onnx.load(source / f"{kind}.onnx")
            onnx.external_data_helper.convert_model_from_external_data(model)
            onnx.save_model(model, reference / f"{kind}.onnx")
            for embedded in (False, True):
                label = kind + ("-embedded" if embedded else "-external")
                directory = work / "export" / label
                directory.mkdir(parents=True)
                output = directory / "model_ctx.onnx"
                options = (
                    ["--optimization", "basic"] if kind == "gapped_identity" else []
                )
                memory_export = kind == "add"
                execute(
                    f"export-{label}",
                    smoke(
                        source / f"{kind}.onnx",
                        "--cache-dir",
                        work / "cache" / kind,
                        "--export-context",
                        output,
                        "--context-embed",
                        int(embedded),
                        "--context-prefix",
                        "test_",
                        "--from-memory",
                        int(memory_export),
                        "--expected-partitions",
                        count,
                        "--expected-generations",
                        0 if embedded else count,
                        "--expected-hits",
                        count if embedded else 0,
                        *options,
                        compiler=True,
                    ),
                )
                context_model = onnx.load(output)
                nodes = [
                    n
                    for n in context_model.graph.node
                    if n.op_type == "EPContext" and n.domain == "com.microsoft"
                ]
                assert len(nodes) == count
                external = set()
                for node in nodes:
                    attrs = attributes(node)
                    assert (
                        attrs["source"] == b"CoreAIExecutionProvider"
                        and attrs["main_context"] == 1
                    )
                    assert attrs["partition_name"].startswith(b"test_") and attrs[
                        "embed_mode"
                    ] == int(embedded)
                    notes = json.loads(attrs["notes"])
                    if embedded:
                        content = attrs["ep_cache_context"]
                    else:
                        relative = Path(attrs["ep_cache_context"].decode())
                        assert not relative.is_absolute() and ".." not in relative.parts
                        external.add(relative)
                        content = (directory / relative).read_bytes()
                    assert hashlib.sha256(content).hexdigest() == notes["sha256"]
                    bundle = json.loads(content)
                    assert notes["graph"] in bundle["partitions"]
                assert len(external) == (
                    0 if embedded else 1
                ), "external model did not use a single shared context file"
                for tensor in context_model.graph.initializer:
                    assert (
                        not tensor.external_data
                    ), "CPU initializer still refers to the source file"
                packages.append(
                    (label, directory, count, embedded, reference / f"{kind}.onnx")
                )

        # The ordinary session options route must also produce the standard model.
        for embedded in (False, True):
            label = "session-" + ("embedded" if embedded else "external")
            directory = work / "export" / label
            directory.mkdir()
            output = directory / "model_ctx.onnx"
            execute(
                f"export-{label}",
                smoke(
                    source / "chain_islands.onnx",
                    "--cache-dir",
                    work / "cache/chain_islands",
                    "--session-context",
                    output,
                    "--context-embed",
                    int(embedded),
                    "--from-memory",
                    int(not embedded),
                    "--session-only",
                    1,
                    "--expected-partitions",
                    2,
                    "--expected-generations",
                    0,
                    "--expected-hits",
                    2,
                    compiler=True,
                ),
            )
            assert (
                len(
                    [
                        n
                        for n in onnx.load(output).graph.node
                        if n.op_type == "EPContext"
                    ]
                )
                == 2
            )
            packages.append(
                (label, directory, 2, embedded, reference / "chain_islands.onnx")
            )

        existing = work / "export/add-external/model_ctx.onnx"
        before = existing.read_bytes()
        execute(
            "existing-model-rejected",
            smoke(
                source / "add.onnx",
                "--cache-dir",
                work / "unused-cache",
                "--export-context",
                existing,
                compiler=True,
            ),
            "output model already exists",
        )
        assert existing.read_bytes() == before

        blocked = work / "blocked-output"
        blocked.mkdir()
        (blocked / "model_ctx_coreai.bin").write_bytes(b"preserve")
        execute(
            "existing-context-rejected",
            smoke(
                source / "add.onnx",
                "--cache-dir",
                work / "cache/add",
                "--export-context",
                blocked / "model_ctx.onnx",
                compiler=True,
            ),
            "without overwriting an existing file",
        )
        assert (blocked / "model_ctx_coreai.bin").read_bytes() == b"preserve" and not (
            blocked / "model_ctx.onnx"
        ).exists()

        overridable = onnx.load(source / "matmul_weight.onnx")
        weight = overridable.graph.initializer[0]
        overridable.graph.input.append(
            h.make_tensor_value_info(weight.name, weight.data_type, weight.dims)
        )
        onnx.save_model(overridable, source / "overridable.onnx")
        execute(
            "overridable-source-not-compiled",
            smoke(
                source / "overridable.onnx",
                "--cache-dir",
                work / "overridable-cache",
                "--export-context",
                work / "overridable_ctx.onnx",
                compiler=True,
            ),
            "Unable to compile any nodes",
        )
        assert not (work / "overridable-cache").exists()

        # Remove all development inputs and caches before restoring, retaining
        # only an independent CPU reference used by the test harness.
        shutil.rmtree(source)
        shutil.rmtree(work / "cache")
        relocated = work / "relocated"
        relocated.mkdir()
        for label, directory, count, embedded, cpu_model in packages:
            moved = relocated / label
            shutil.move(directory, moved)
            model = moved / "model_ctx.onnx"
            execute(f"restore-{label}", restore(model, count, "--session-only", 1))
            memory = ["--from-memory", 1]
            if not embedded:
                memory += ["--context-base", model]
            execute(
                f"memory-restore-{label}",
                restore(model, count, "--session-only", 1, *memory),
            )

        dependencies = execute(
            "compiler-free-dependencies",
            ["otool", "-L", args.runtime_plugin.absolute()],
            native=False,
        )
        assert all(
            name not in dependencies.lower()
            for name in ("libmlir", "libllvm", "libpython", "python.framework")
        )

        execute(
            "runtime-native-compiler-disabled",
            smoke(
                reference / "add.onnx", "--cache-dir", work / "forbidden-native-cache"
            ),
            "does not include native compilation",
        )
        assert not (work / "forbidden-native-cache").exists()
        seed = relocated / "add-external/model_ctx.onnx"
        execute(
            "external-memory-without-base",
            restore(seed, 1, "--session-only", 1, "--from-memory", 1),
            "requires ep.context_file_path",
        )

        def broken(label, edit, message, embedded=False, kind="add"):
            directory = work / "broken" / label
            shutil.copytree(
                relocated / (kind + ("-embedded" if embedded else "-external")),
                directory,
            )
            path = directory / "model_ctx.onnx"
            model = onnx.load(path)
            edit(model, directory)
            onnx.save_model(model, path)
            execute(label, restore(path, 1, "--session-only", 1), message)

        def set_attr(model, name, value):
            node = next(n for n in model.graph.node if n.op_type == "EPContext")
            for index, attr in enumerate(node.attribute):
                if attr.name == name:
                    node.attribute[index].CopyFrom(h.make_attribute(name, value))
                    return
            raise AssertionError(name)

        broken(
            "missing-context-file",
            lambda m, d: next(d.glob("*.bin")).unlink(),
            "context file is missing",
        )
        broken(
            "payload-corruption",
            lambda m, d: next(d.glob("*.bin")).write_bytes(b"bad"),
            "payload checksum mismatch",
        )
        broken(
            "path-traversal",
            lambda m, d: set_attr(m, "ep_cache_context", "../outside.bin"),
            "path traversal",
        )
        broken(
            "absolute-path",
            lambda m, d: set_attr(m, "ep_cache_context", "/tmp/outside.bin"),
            "invalid relative context path",
        )
        broken(
            "incompatible-sdk",
            lambda m, d: set_attr(m, "ep_sdk_version", "unsupported"),
            "incompatible Core AI EPContext",
        )
        broken(
            "foreign-source",
            lambda m, d: set_attr(m, "source", "OtherExecutionProvider"),
            "EPContext",
        )
        broken(
            "embedded-corruption",
            lambda m, d: set_attr(m, "ep_cache_context", "bad"),
            "payload checksum mismatch",
            embedded=True,
        )

        def bad_shape(model, directory):
            model.graph.input[0].type.tensor_type.shape.dim[0].dim_value = 5

        broken("boundary-shape", bad_shape, "context boundary shape mismatch")

        def bad_key(model, directory):
            node = next(n for n in model.graph.node if n.op_type == "EPContext")
            notes = json.loads(attributes(node)["notes"])
            notes["graph"] = "missing"
            set_attr(model, "notes", json.dumps(notes))

        broken("missing-partition", bad_key, "context partition is missing")

        # Reject incompatible bundle schemas even when the outer digest matches.
        def bad_version(model, directory):
            path = next(directory.glob("*.bin"))
            document = json.loads(path.read_bytes())
            document["schema_version"] = 99
            data = json.dumps(document).encode()
            path.write_bytes(data)
            node = next(n for n in model.graph.node if n.op_type == "EPContext")
            notes = json.loads(attributes(node)["notes"])
            notes["sha256"] = hashlib.sha256(data).hexdigest()
            set_attr(model, "notes", json.dumps(notes))

        broken("incompatible-bundle", bad_version, "incompatible Core AI context")

        def constant_changed(model, directory):
            tensor = model.graph.initializer[0]
            tensor.CopyFrom(
                numpy_helper.from_array(
                    numpy_helper.to_array(tensor).copy() + 1, tensor.name
                )
            )

        broken(
            "constant-input-changed",
            constant_changed,
            "constant input bytes mismatch",
            kind="constant_only",
        )

        def constant_overridden(model, directory):
            tensor = model.graph.initializer[0]
            model.graph.input.append(
                h.make_tensor_value_info(tensor.name, tensor.data_type, tensor.dims)
            )

        broken(
            "constant-input-overridden",
            constant_overridden,
            "replaced by a runtime input",
            kind="constant_only",
        )

        permutations = {}
        for kind in ("multi_output", "multi_output_same_shape"):
            permuted = work / f"permuted-{kind}.onnx"
            model = onnx.load(relocated / f"{kind}-embedded/model_ctx.onnx")
            for field in (
                model.graph.input,
                model.graph.output,
                model.graph.node[0].input,
                model.graph.node[0].output,
            ):
                values = list(field)
                del field[:]
                field.extend(reversed(values))
            onnx.save_model(model, permuted)
            label = (
                "permuted-context-boundaries"
                if kind == "multi_output"
                else "permuted-same-shape"
            )
            execute(label, restore(permuted, 1, "--session-only", 1))
            permutations[label] = (permuted, reference / f"{kind}.onnx")

        if not args.prepare_only:
            runtime_started = True
            for label, _, count, embedded, cpu_model in packages:
                model = relocated / label / "model_ctx.onnx"
                execute(
                    f"run-{label}",
                    restore(model, count, "--reference-model", cpu_model),
                )
                memory = ["--from-memory", 1]
                if not embedded:
                    memory += ["--context-base", model]
                execute(
                    f"memory-run-{label}",
                    restore(model, count, "--reference-model", cpu_model, *memory),
                )
            for label, (permuted, cpu_model) in permutations.items():
                execute(
                    "run-" + label, restore(permuted, 1, "--reference-model", cpu_model)
                )
            prove_equal_shape_outputs(
                work,
                build,
                args.runtime_plugin.absolute(),
                *permutations["permuted-same-shape"],
                execute,
            )
            execute(
                "run-default-policy",
                restore(
                    relocated / "chain_islands-embedded/model_ctx.onnx",
                    2,
                    "--reference-model",
                    reference / "chain_islands.onnx",
                    "--cpu-only",
                    0,
                ),
            )
        completed = True
    finally:
        runtime = (
            "passed"
            if completed and runtime_started
            else ("failed" if runtime_started else "not_run")
        )
        (work / "report.json").write_text(
            json.dumps(
                {
                    "completed": completed,
                    "runtime_tests": runtime,
                    "ep_context": "passed"
                    if runtime == "passed"
                    else ("structure_verified" if completed else "not_passed"),
                    "native_asset_serialization": "passed"
                    if runtime == "passed"
                    else ("structure_verified" if completed else "not_passed"),
                    "cases": cases,
                },
                indent=2,
            )
            + "\n"
        )
        print(f"Evidence: {work}", flush=True)


if __name__ == "__main__":
    main()
