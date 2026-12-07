"""Host-only ONNX preparation; product conversion and serialization stay in C++."""
import json
import errno
import shutil
import subprocess
import sys
import copy
import os
from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper, helper
from onnx.reference import ReferenceEvaluator


def runtime_environment(build):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    cache = {}
    for line in (build / "CMakeCache.txt").read_text().splitlines():
        if not line.startswith(("#", "//")) and ":" in line and "=" in line:
            key, value = line.split("=", 1)
            cache[key.split(":", 1)[0]] = value

    root = (
        Path(cache["ORT_ROOT"])
        if cache.get("ORT_ROOT")
        else Path(cache["ORT_LIBRARY"]).parent.parent
    )
    dirs = [root / "lib"]
    receipt = root / "INSTALL_RECEIPT.json"
    if receipt.is_file():
        for dep in json.loads(receipt.read_text()).get("runtime_dependencies", []):
            lib = (
                root.parent.parent
                / dep["full_name"].rsplit("/", 1)[-1]
                / dep["pkg_version"]
                / "lib"
            )
            if lib.is_dir():
                dirs.append(lib)
    env["DYLD_LIBRARY_PATH"] = (
        os.pathsep.join(map(str, dirs)) + os.pathsep + env.get("DYLD_LIBRARY_PATH", "")
    )
    return env


def stage_file(source, destination):
    source = source.resolve(strict=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        destination.hardlink_to(source)
    except OSError as error:
        if error.errno not in (errno.EXDEV, errno.EOPNOTSUPP, errno.EPERM):
            raise
        shutil.copyfile(source, destination)


def stage_external_weight(source, target):
    # ORT checks the path of the opened external-weight file against the model
    # directory. A hard link can resolve to a different fixture on macOS.
    target.parent.mkdir(parents=True, exist_ok=True)
    if sys.platform == "darwin":
        if (
            subprocess.run(
                ["/bin/cp", "-c", source, target], capture_output=True
            ).returncode
            == 0
        ):
            return
    shutil.copyfile(source, target)


def static_shape(value):
    dims = value.type.tensor_type.shape.dim
    if not all(d.HasField("dim_value") and d.dim_value > 0 for d in dims):
        raise ValueError(f"Non-static tensor: {value.name}")
    return [d.dim_value for d in dims]


def specialize(source, input_shapes):
    model = onnx.ModelProto()
    model.CopyFrom(source)
    if len(model.opset_import) != 1 or model.opset_import[0].domain:
        raise ValueError("Only standard-domain ONNX models are accepted")
    if model.opset_import[0].version != 17:
        model = onnx.version_converter.convert_version(model, 17)

    for value in model.graph.input:
        if value.name not in input_shapes:
            raise ValueError(f"Missing explicit fixed input shape: {value.name}")
        value.type.tensor_type.shape.CopyFrom(
            helper.make_tensor_value_info(
                "", value.type.tensor_type.elem_type, input_shapes[value.name]
            ).type.tensor_type.shape
        )
    # Discard stale symbolic annotations before recomputing the fixed profile.
    del model.graph.value_info[:]
    for value in model.graph.output:
        value.type.tensor_type.ClearField("shape")

    constants = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
    for _ in range(len(model.graph.node) + 1):
        model = onnx.shape_inference.infer_shapes(
            model, strict_mode=True, data_prop=True
        )
        shapes = {}
        for v in [*model.graph.input, *model.graph.value_info, *model.graph.output]:
            try:
                shapes[v.name] = static_shape(v)
            except ValueError:
                pass
        shapes.update({name: list(data.shape) for name, data in constants.items()})

        remaining, changed = [], False
        for node in model.graph.node:
            result = None
            if node.op_type == "Shape" and node.input[0] in shapes:
                attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
                shape = shapes[node.input[0]]
                result = [
                    np.array(
                        shape[attrs.get("start", 0) : attrs.get("end", len(shape))],
                        dtype=np.int64,
                    )
                ]
            elif node.op_type == "If" and node.input[0] in constants:
                condition = np.asarray(constants[node.input[0]])
                if condition.size != 1:
                    raise ValueError("If condition must be scalar")
                selected = "then_branch" if bool(condition.item()) else "else_branch"
                branch = next(a.g for a in node.attribute if a.name == selected)
                # Static branch selection retains captured runtime values; it
                # does not claim native support for runtime control flow.
                prefix = f"__fixed_if_{_}_{len(remaining)}/"
                local = {v.name for v in branch.initializer}
                local.update(name for child in branch.node for name in child.output)
                mapping = {name: prefix + name for name in local}

                def rename_branch(child):
                    for field in (child.input, child.output):
                        for index, name in enumerate(field):
                            field[index] = mapping.get(name, name)
                    for attr in child.attribute:
                        if attr.type == onnx.AttributeProto.GRAPH:
                            for nested in attr.g.node:
                                rename_branch(nested)

                for value in branch.initializer:
                    constants[mapping[value.name]] = numpy_helper.to_array(value)
                for child in branch.node:
                    child = copy.deepcopy(child)
                    rename_branch(child)
                    remaining.append(child)
                for value, name in zip(branch.output, node.output):
                    remaining.append(
                        helper.make_node(
                            "Identity", [mapping.get(value.name, value.name)], [name]
                        )
                    )
                changed = True
                continue
            elif all(not name or name in constants for name in node.input):
                feed = {name: constants[name] for name in node.input if name}
                result = ReferenceEvaluator(node).run(None, feed)
            if result is None:
                remaining.append(node)
            else:
                for name, data in zip(node.output, result):
                    constants[name] = np.asarray(data)
                changed = True

        del model.graph.node[:]
        model.graph.node.extend(remaining)
        del model.graph.initializer[:]
        model.graph.initializer.extend(
            numpy_helper.from_array(v, k) for k, v in constants.items()
        )
        if not changed:
            break

    # Remove folded metadata and values no longer reachable from model outputs.
    needed = {v.name for v in model.graph.output}
    live = []
    for node in reversed(model.graph.node):
        if needed.intersection(node.output):
            live.append(node)
            needed.update(node.input)
    del model.graph.node[:]
    model.graph.node.extend(reversed(live))
    kept = [v for v in model.graph.initializer if v.name in needed]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True, data_prop=True)

    # ORT 1.25 device runtime accepts this ONNX IR version and opset 17.
    model.ir_version = min(model.ir_version, 10)
    onnx.checker.check_model(model, full_check=True)
    return model


def graph_ir(model):
    values = {}
    for v in [*model.graph.input, *model.graph.value_info, *model.graph.output]:
        values[v.name] = dict(
            shape=static_shape(v),
            dtype=v.type.tensor_type.elem_type,
            constant=False,
            overridable=False,
            data_hex="",
        )

    for tensor in model.graph.initializer:
        data = numpy_helper.to_array(tensor)
        values[tensor.name] = dict(
            shape=list(data.shape),
            dtype=tensor.data_type,
            constant=True,
            overridable=False,
            data_hex=data.astype(data.dtype.newbyteorder("<")).tobytes().hex(),
        )

    nodes = []
    for node in model.graph.node:
        attrs = {}
        for attr in node.attribute:
            value = helper.get_attribute_value(attr)
            attrs[attr.name] = value.decode() if isinstance(value, bytes) else value
        nodes.append(
            dict(
                op=node.op_type,
                domain=node.domain,
                schema=onnx.defs.get_schema(
                    node.op_type, 17, node.domain
                ).since_version,
                inputs=list(node.input),
                outputs=list(node.output),
                attributes=attrs,
            )
        )
    constants = {t.name for t in model.graph.initializer}
    return dict(
        schema_version=1,
        opset=17,
        inputs=[v.name for v in model.graph.input if v.name not in constants],
        outputs=[v.name for v in model.graph.output],
        values=values,
        nodes=nodes,
    )


def fuse_static_linear(model):
    """Preserve PyTorch Linear as rank-2 Gemm, including its bias operation.

    Only immutable rank-2 weights and rank-1 biases with a single MatMul
    consumer qualify. Explicit reshapes preserve arbitrary static batch axes.
    """
    model = copy.deepcopy(model)
    shapes = {
        v.name: static_shape(v)
        for v in [*model.graph.input, *model.graph.value_info, *model.graph.output]
    }
    constants = {t.name: t for t in model.graph.initializer}
    mutable = {v.name for v in model.graph.input}
    producers = {name: node for node in model.graph.node for name in node.output}
    uses = {}
    for node in model.graph.node:
        for name in node.input:
            uses[name] = uses.get(name, 0) + 1
    outputs = {v.name for v in model.graph.output}

    replacements, removed, additions = {}, set(), []
    for node in model.graph.node:
        if node.op_type != "Add":
            continue
        for product, bias in (node.input, reversed(node.input)):
            matmul = producers.get(product)
            if (
                matmul is None
                or matmul.op_type != "MatMul"
                or uses.get(product) != 1
                or product in outputs
            ):
                continue
            left, weight = matmul.input
            if (
                weight not in constants
                or bias not in constants
                or weight in mutable
                or bias in mutable
            ):
                continue
            w = numpy_helper.to_array(constants[weight])
            b = numpy_helper.to_array(constants[bias])
            a = shapes[left]
            if (
                w.dtype != np.float32
                or b.dtype != np.float32
                or w.ndim != 2
                or b.shape != (w.shape[1],)
            ):
                continue
            if len(a) < 2 or a[-1] != w.shape[0]:
                continue

            base = node.output[0] + "/linear_gemm"
            flat_shape = np.array([int(np.prod(a[:-1])), a[-1]], dtype=np.int64)
            result_shape = np.array([*a[:-1], w.shape[1]], dtype=np.int64)
            names = {
                key: base + "/" + key
                for key in ["input_shape", "output_shape", "weight", "input", "output"]
            }
            additions.extend(
                [
                    numpy_helper.from_array(flat_shape, names["input_shape"]),
                    numpy_helper.from_array(result_shape, names["output_shape"]),
                    numpy_helper.from_array(w.T.copy(), names["weight"]),
                ]
            )
            replacements[node.output[0]] = [
                helper.make_node(
                    "Reshape", [left, names["input_shape"]], [names["input"]]
                ),
                helper.make_node(
                    "Gemm",
                    [names["input"], names["weight"], bias],
                    [names["output"]],
                    transB=1,
                ),
                helper.make_node(
                    "Reshape",
                    [names["output"], names["output_shape"]],
                    list(node.output),
                ),
            ]
            removed.add(product)
            break

    nodes = []
    for node in model.graph.node:
        if node.output[0] in removed:
            continue
        nodes.extend(replacements.get(node.output[0], [node]))
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    model.graph.initializer.extend(additions)

    used = outputs | {name for node in nodes for name in node.input}
    kept = [t for t in model.graph.initializer if t.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    del model.graph.value_info[:]
    return onnx.shape_inference.infer_shapes(model, strict_mode=True, data_prop=True)
