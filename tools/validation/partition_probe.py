"""Compare selected internal FP32 outputs of a recompiled partition on its captured input."""
import json
import math
from pathlib import Path
import subprocess
import tempfile

import onnx

from tools.common.model_support import static_shape
from tools.validation.validate_v2 import compare, native
from tools.validation.validation_contract import file_hash, require


def compile_region_probe(
    build, model_path, worker, env, node_count, lowering, native_lowering=None
):
    snapshot_dir = worker / "graphir"
    # Recompile the whole region with the requested internal values exposed as outputs.
    with (worker / "execution.log").open("w") as log:

        def invoke(command):
            result = subprocess.run(
                command, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=600
            )
            if result.returncode:
                log.flush()
                raise RuntimeError((worker / "execution.log").read_text()[-1600:])

        invoke(
            [
                build / "coreai_ep_smoke",
                build / "libonnxruntime_providers_coreai.dylib",
                model_path,
                "--capture",
                snapshot_dir,
                "--capture-scope",
                "full",
                "--expected-partitions",
                "0",
                "--session-only",
                "1",
            ]
        )

        snapshots = list(snapshot_dir.glob("*.json"))
        require(len(snapshots) == 1, "expected one captured full region")
        snapshot = snapshots[0]
        require(
            len(json.loads(snapshot.read_text())["nodes"]) == node_count,
            "incomplete probe snapshot",
        )

        catalog = worker / "catalog.json"
        command = [
            build / "coreai_ep_compile",
            snapshot,
            worker / "probe.aimodel",
            "--catalog",
            catalog,
        ]
        if lowering:
            command.extend(["--softmax-lowering", lowering])
        if native_lowering:
            command.extend(
                [
                    "--fp32-accumulation",
                    native_lowering["fp32_accumulation"],
                    "--layernorm-lowering",
                    native_lowering["layernorm_lowering"],
                ]
            )
        invoke(command)
    return catalog


def probe_nodes(
    source,
    local,
    indexes,
    job,
    build,
    probe,
    worker,
    env,
    policy,
    lowering,
    original_cpu,
    original_ep,
    input_hashes,
    profile,
    native_lowering=None,
):
    values = {v.name: v for v in [*source.graph.value_info, *source.graph.output]}
    public = {t["name"]: i for i, t in enumerate(job["outputs"])}
    outputs = list(job["outputs"])
    positions = public.copy()
    requested = []
    for index in sorted(indexes):
        node = source.graph.node[index]
        for name in filter(None, node.output):
            value = values[name]
            require(
                value.type.tensor_type.elem_type == onnx.TensorProto.FLOAT,
                "node probe requires FP32 outputs",
            )
            if name not in positions:
                positions[name] = len(outputs)
                outputs.append(
                    dict(name=name, dtype="float32", shape=static_shape(value))
                )
                local.graph.output.append(value)
            requested.append((index, node.op_type, name))

    worker.mkdir()
    with tempfile.NamedTemporaryFile(dir=probe, suffix=".onnx") as tapped:
        tapped.write(local.SerializeToString())
        tapped.flush()
        catalog = compile_region_probe(
            build,
            Path(tapped.name),
            worker,
            env,
            len(local.graph.node),
            lowering,
            native_lowering,
        )

        cpu = native(
            build,
            probe,
            dict(job, model=Path(tapped.name).name, outputs=outputs),
            worker / "cpu",
            env,
        )
        direct = native(
            build,
            worker,
            dict(
                job,
                role="coreai_direct",
                policy=policy,
                outputs=outputs,
                catalog=catalog.name,
            ),
            worker / "direct",
            env,
        )

    require(
        cpu["input_sha256"] == direct["input_sha256"] == input_hashes,
        "node probe feed mismatch",
    )
    for name, i in public.items():
        filename = f"0-{i}.bin"
        require(
            file_hash(worker / "cpu/tensors" / filename)
            == file_hash(original_cpu / filename),
            "node probe changed CPU region output " + name,
        )
        require(
            file_hash(worker / "direct/tensors" / filename)
            == file_hash(original_ep[name]),
            "node probe changed Core AI region output " + name,
        )

    checks = []
    for index, op, name in requested:
        i = positions[name]
        cpu_file = worker / "cpu/tensors" / f"0-{i}.bin"
        direct_file = worker / "direct/tensors" / f"0-{i}.bin"
        check = compare(
            build,
            direct_file,
            cpu_file,
            math.prod(outputs[i]["shape"]),
            "numeric",
            profile,
        )
        checks.append(
            dict(
                node=index,
                op=op,
                name=name,
                bit_equal=file_hash(direct_file) == file_hash(cpu_file),
                **check,
            )
        )
    return dict(
        asset_sha256=direct["asset_sha256"],
        verified_region_outputs=list(public),
        checks=checks,
    )
