"""Trace differences inherited from the previous SAM3 window block on a real Mac v2 input."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import onnx

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.common.model_support import (
    runtime_environment,
    stage_external_weight,
    stage_file,
)
from tools.validation.diagnose_partitions import (
    capture_ep,
    original_request,
    region_model,
    tap_cpu_outputs,
    verify_endpoints,
)
from tools.validation.partition_probe import compile_region_probe
from tools.validation.validate_v2 import (
    ERRORS,
    cpu_baseline,
    environment_info,
    native,
    pipeline_order,
    write,
)
from tools.validation.validation_contract import (
    PROFILES,
    external_locations,
    file_hash,
    load_suite,
    require,
    resource,
)


def collect(root, build, product, cache, policy, block, input_id, work):
    _, cases = load_suite(root)
    index, case = next(
        ((i, c) for i, c in enumerate(cases) if c.key == ("sam3_vision", input_id)),
        (None, None),
    )
    require(
        case is not None and case.model["scope"] == "full",
        "expected a full SAM3 vision product case",
    )
    m, run = case.model, case.run
    env = runtime_environment(build)
    environment = environment_info(build, env)
    request, original = original_request(product, root, environment, case, policy)
    job = dict(
        schema_version=2,
        repeats=1,
        inputs=run["inputs"],
        outputs=run["outputs"],
        model=m["model"],
    )
    baseline, receipt = cpu_baseline(
        cache, build, root, job, case.cpu_identity, environment, env
    )
    require(
        receipt
        == original["baseline_sha256"]
        == request["baselines"][case.cpu_identity],
        "baseline mismatch",
    )

    catalog = json.loads(resource(root, m["catalog"]).read_text())["entries"]
    stages = pipeline_order(m["regions"], catalog, [t["name"] for t in run["inputs"]])
    targets = [(r, e) for r, e in stages if Path(e["asset"]).stem == block]
    require(len(targets) == 1, "expected one matching block")
    region, entry = targets[0]
    (input_name,) = entry["graph_inputs"]
    (output_name,) = entry["graph_outputs"]
    specs = {s["name"]: s for r, _ in stages for s in r["outputs"]}
    source = onnx.load(resource(root, m["model"]), load_external_data=False)
    capture_root = work / "capture"
    capture_root.mkdir()
    with tempfile.TemporaryDirectory(dir=work) as temp:
        scratch = Path(temp)
        captures = capture_ep(
            case,
            job,
            request["model_cache"],
            policy,
            build,
            root,
            environment,
            env,
            scratch,
        )
        folder, data = captures[frozenset([output_name])]
        (upstream,) = [
            d["outputs"][input_name]
            for _, d in captures.values()
            if input_name in d["outputs"]
        ]
        require(
            set(data["inputs"]) == {input_name}
            and data["inputs"][input_name]["sha256"] == upstream["sha256"],
            "EP block input differs from upstream output",
        )

        locations = external_locations(source)
        model_dir = capture_root / Path(m["model"]).parent
        model_dir.mkdir(parents=True, exist_ok=True)
        for location in locations:
            dest = (model_dir / location).resolve()
            require(
                dest.is_relative_to(capture_root), "external weights outside fixture"
            )
            stage_external_weight(
                resource(root, str(Path(m["model"]).parent / location)), dest
            )
        # Only the two boundaries needed for this block are added to the public outputs.
        extra = {"outputs": [specs[input_name], specs[output_name]]}
        cpu = tap_cpu_outputs(
            case, source, job, [(extra, {})], root, model_dir, build, env, scratch
        )
        verify_endpoints(
            {s["name"]: i for i, s in enumerate(run["outputs"])},
            baseline,
            cpu,
            scratch / "ep/tensors",
            product / policy / str(index) / "ort_ep/tensors",
        )
        for side, named in (("input", input_name), ("output", output_name)):
            stage_file(cpu[named], capture_root / f"cpu-{side}.bin")
            stage_file(
                folder / data[side + "s"][named]["file"],
                capture_root / f"ep-{side}.bin",
            )

        local = region_model(
            source, region["nodes"], [specs[input_name]], [specs[output_name]]
        )
        declared = {v.name: v for v in source.graph.value_info}
        for n in local.graph.node:
            for name in n.output:
                if name and name != output_name:
                    local.graph.value_info.append(declared[name])
        path = model_dir / "block.onnx"
        path.write_bytes(local.SerializeToString())

    receipt = dict(
        policy=policy,
        block=block,
        input_id=input_id,
        profile=m["profile_id"],
        request_id=request["request_id"],
        attempt_id=request["attempts"][policy],
        case_identity=case.identity,
        image_sha256=case.input_hashes,
        asset_sha256=entry["sha256"],
        catalog=m["catalog"],
        catalog_key=region["catalog_key"],
        softmax_lowering=m.get("softmax_lowering", request.get("softmax_lowering")),
        native_lowering=region.get("native_lowering"),
        public_outputs_bit_verified=[s["name"] for s in run["outputs"]],
        inputs=[specs[input_name]],
        outputs=[specs[output_name]],
        nodes=sorted(region["nodes"]),
        model=str(path.relative_to(capture_root)),
        boundary_sha256={p.stem: file_hash(p) for p in capture_root.glob("*.bin")},
    )
    write(capture_root / "boundary.json", receipt)
    return capture_root


def block_nodes(model, indices):
    """Locate the two residual branches and the query chunks of the exported window attention."""
    nodes = list(model.graph.node)
    producers = {v: n for n in nodes for v in n.output}
    inputs = model.graph.input
    (output,) = model.graph.output
    final = producers[output.name]
    residual = producers[final.input[0]]
    require(
        final.op_type == residual.op_type == "Add"
        and residual.input[0] == inputs[0].name,
        "expected SAM3 attention and MLP residual wiring",
    )

    gemms = {
        part: n
        for n in nodes
        if n.op_type == "Gemm"
        for part in ("o_proj", "fc1", "fc2")
        if "/" + part + "/" in n.output[0]
    }
    require(set(gemms) == {"o_proj", "fc1", "fc2"}, "missing SAM3 window projections")
    for n in gemms.values():
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}
        require(
            attrs == {"transB": 1},
            "expected linear Gemm with transposed output weights",
        )

    norms = [n for n in nodes if n.op_type == "LayerNormalization"]
    require(
        len(norms) == 2 and norms[1].input[0] == residual.output[0],
        "unexpected normalization wiring",
    )
    softmax = [n for n in nodes if n.op_type == "Softmax"]
    require(
        softmax and all(producers[n.input[0]].op_type == "MatMul" for n in softmax),
        "expected QK Softmax",
    )
    contexts = []
    for n in nodes:
        if n.op_type == "MatMul":
            prob = producers.get(n.input[0])
            while prob is not None and prob.op_type == "Cast":
                prob = producers.get(prob.input[0])
            if prob in softmax:
                contexts.append(n)
    require(
        len(contexts) == len(softmax) and len({n.input[1] for n in contexts}) == 1,
        "expected query chunks with shared V",
    )

    values = dict(
        norm1=norms[0].output[0],
        attention_heads=gemms["o_proj"].input[0],
        attention_projection=gemms["o_proj"].output[0],
        residual=residual.output[0],
        norm2=norms[1].output[0],
        fc1=gemms["fc1"].output[0],
        gelu=gemms["fc2"].input[0],
        fc2=gemms["fc2"].output[0],
        values=contexts[0].input[1],
    )
    for i, n in enumerate(softmax):
        values[f"scores_{i}"] = n.input[0]
        values[f"probabilities_{i}"] = n.output[0]
    positions = {
        out: i for i, n in zip(indices, nodes, strict=True) for out in n.output
    }
    return (
        values,
        gemms,
        {k: positions[name] for k, name in values.items()}
        | {"output": positions[output.name]},
    )


def coordinate_rows(array, label, coords, layout):
    """Translate an NHWC output coordinate to its 24x24 window, query and channel row."""
    _, height, width, channels = layout["image"]
    side = layout["side"]
    rows = []
    for _, y, x, _ in coords:
        window = (y // side) * (width // side) + x // side
        query = (y % side) * side + x % side
        if label == "values":
            row = array[window]
        elif label.startswith(("scores_", "probabilities_")):
            chunk = int(label.rsplit("_", 1)[1])
            start, end = layout["chunks"][chunk]
            row = array[window, :, query - start, :] if start <= query < end else None
        elif label in ("attention_heads", "attention_projection"):
            row = array[window * side * side + query]
        elif array.ndim == 4:
            row = array[0, y, x]
        else:
            row = array[y * width + x]
        rows.append(None if row is None else row.astype(np.float64))
    return rows


def tensor_file(path, shape):
    require(
        path.stat().st_size == 4 * int(np.prod(shape)), "incorrect FP32 tensor size"
    )
    return np.memmap(path, dtype="<f4", mode="r", shape=tuple(shape))


def run_worker(build, root, job, folder, env):
    try:
        return native(build, root, job, folder, env)
    except ERRORS as error:
        log = folder / "execution.log"
        if log.is_file():
            raise RuntimeError(f"{error}: {log.read_text()[-1600:]}") from error
        raise


def run_observations(
    model_path,
    boundary,
    workers,
    receipt,
    build,
    coords,
    values,
    layout,
    backend,
    fixtures,
):
    """Expose original FP32 values. Accept a probe only when its full output reproduces the untapped run."""
    model = onnx.load(model_path, load_external_data=False)
    info = {v.name: v for v in model.graph.value_info}
    specs = {
        k: dict(
            name=n,
            shape=[d.dim_value for d in info[n].type.tensor_type.shape.dim],
            dtype="float32",
        )
        for k, n in values.items()
    }
    base = dict(
        schema_version=2, repeats=1, model=model_path.name, outputs=receipt["outputs"]
    )
    env = runtime_environment(build)
    sampled = {"cpu": {}, "ep": {}}
    root = model_path.parent
    raw = {}
    original = {}

    for route in sampled:
        feeds = [
            dict(
                receipt["inputs"][0],
                data=(boundary / f"{route}-input.bin").read_bytes(),
            )
        ]
        job = dict(base, role="onnx_cpu", inputs=feeds)
        run_root = root
        if backend == "coreai":
            run_root = fixtures
            job.update(
                role="coreai_direct",
                policy=receipt["policy"],
                catalog=receipt["catalog"],
                catalog_key=receipt["catalog_key"],
            )
        folder = workers / ("plain-" + route)
        obs = run_worker(build, run_root, job, folder, env)
        require(
            obs["input_sha256"]
            == {feeds[0]["name"]: receipt["boundary_sha256"][route + "-input"]},
            "wrong block input",
        )
        if backend == "coreai":
            require(
                obs["asset_sha256"] == receipt["asset_sha256"],
                "wrong original block asset",
            )

        path = folder / "tensors/0-0.bin"
        if (backend, route) in (("cpu", "cpu"), ("coreai", "ep")):
            require(
                file_hash(path) == receipt["boundary_sha256"][route + "-output"],
                "block output differs from full run",
            )
        original[route] = file_hash(path)
        raw[route] = [
            float(tensor_file(path, layout["image"])[coord]) for coord in coords
        ]
    # The CPU attention matrices are large. Group by total output size and release each worker after reading the rows.
    groups = [[]]
    size = 0
    for label, spec in specs.items():
        if backend == "coreai" and label not in (
            "attention_projection",
            "residual",
            "norm2",
            "fc1",
            "gelu",
            "fc2",
        ):
            continue
        count = int(np.prod(spec["shape"]))
        if backend == "cpu" and groups[-1] and size + count > 50_000_000:
            groups.append([])
            size = 0
        groups[-1].append(label)
        size += count
    for group in groups:
        with tempfile.TemporaryDirectory(dir=workers) as temp:
            temp = Path(temp)
            probe = onnx.ModelProto()
            probe.CopyFrom(model)
            probe.graph.output.extend(info[values[label]] for label in group)
            outputs = [*base["outputs"], *[specs[label] for label in group]]
            with tempfile.NamedTemporaryFile(dir=root, suffix=".onnx") as tapped:
                tapped.write(probe.SerializeToString())
                tapped.flush()
                if backend == "coreai":
                    compile_region_probe(
                        build,
                        Path(tapped.name),
                        temp,
                        env,
                        len(model.graph.node),
                        receipt["softmax_lowering"],
                        receipt.get("native_lowering"),
                    )
                for route in sampled:
                    feeds = [
                        dict(
                            receipt["inputs"][0],
                            data=(boundary / f"{route}-input.bin").read_bytes(),
                        )
                    ]
                    job = dict(
                        base,
                        role="onnx_cpu",
                        model=Path(tapped.name).name,
                        inputs=feeds,
                        outputs=outputs,
                    )
                    if backend == "coreai":
                        job.update(
                            role="coreai_direct",
                            policy=receipt["policy"],
                            catalog="catalog.json",
                        )
                    obs = run_worker(
                        build,
                        temp if backend == "coreai" else root,
                        job,
                        temp / route,
                        env,
                    )
                    require(
                        obs["input_sha256"]
                        == {
                            feeds[0]["name"]: receipt["boundary_sha256"][
                                route + "-input"
                            ]
                        },
                        "tap received different input",
                    )
                    tensors = temp / route / "tensors"
                    require(
                        file_hash(tensors / "0-0.bin") == original[route],
                        f"{backend} tap changed {route} endpoint",
                    )
                    for i, label in enumerate(group, 1):
                        array = tensor_file(
                            tensors / f"0-{i}.bin", specs[label]["shape"]
                        )
                        sampled[route][label] = coordinate_rows(
                            array, label, coords, layout
                        )
    return sampled, raw


def row_stats(delta):
    return dict(
        max_abs=float(np.abs(delta).max()), rms=float(np.sqrt(np.mean(delta**2)))
    )


def explain_attention(rows, pos, channel, gemms, weights):
    def pair(label):
        return (rows["cpu"][label][pos], rows["ep"][label][pos])

    def delta(label):
        c, e = pair(label)
        return e - c

    def weight(name):
        return weights[gemms[name].input[1]]

    (scores_key,) = [
        k
        for k, v in rows["cpu"].items()
        if k.startswith("scores_") and v[pos] is not None
    ]
    probs_key = scores_key.replace("scores_", "probabilities_")
    pc, pe = pair(probs_key)
    vc, ve = pair("values")
    heads, keys = pc.shape
    wo = weight("o_proj")[channel].astype(np.float64).reshape(heads, -1)
    # Exact difference in probability-weighted sums (apart from FP32 kernel rounding).
    # Expand with CPU-boundary V as the anchor. The second term uses EP-boundary P.
    prob_terms = np.einsum("hk,hkd,hd->h", pe - pc, vc, wo)
    value_terms = np.einsum("hk,hkd,hd->h", pe, ve - vc, wo)
    head_terms = np.sum(wo * delta("attention_heads").reshape(heads, -1), axis=1)
    top_head = int(np.argmax(np.abs(head_terms)))
    return dict(
        probability_effect=float(prob_terms.sum()),
        value_effect=float(value_terms.sum()),
        projection_delta=float(delta("attention_projection")[channel]),
        projection_roundoff=float(
            delta("attention_projection")[channel] - (prob_terms + value_terms).sum()
        ),
        dominant_head=top_head,
        dominant_head_contribution=float(head_terms[top_head]),
    )


def explain_mlp(deltas, channel, gemms, weights):
    w1, w2 = (weights[gemms[k].input[1]] for k in ("fc1", "fc2"))
    terms = w2[channel].astype(np.float64) * deltas["gelu"]
    top = []
    for j in np.argsort(-np.abs(terms))[:3]:
        fc1_terms = w1[j].astype(np.float64) * deltas["norm2"]
        k = int(np.argmax(np.abs(fc1_terms)))
        top.append(
            dict(
                neuron=int(j),
                fc1_delta=float(deltas["fc1"][j]),
                gelu_delta=float(deltas["gelu"][j]),
                fc2_weight=float(w2[channel, j]),
                contribution=float(terms[j]),
                fc1_weighted_sum=float(fc1_terms.sum()),
                largest_fc1_input=k,
                largest_fc1_input_contribution=float(fc1_terms[k]),
            )
        )
    return dict(
        fc2_weighted_sum=float(terms.sum()),
        fc2_delta=float(deltas["fc2"][channel]),
        top_neurons=top,
    )


def analyze(boundary, fixtures, build, work, receipt):
    model_path = boundary / receipt["model"]
    block = onnx.load(model_path, load_external_data=False)
    values, gemms, node_ids = block_nodes(block, receipt["nodes"])
    shapes = {
        v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
        for v in block.graph.value_info
    }
    image = receipt["outputs"][0]["shape"]
    prob_shapes = [
        shapes[v] for k, v in values.items() if k.startswith("probabilities_")
    ]
    windows, heads, _, keys = prob_shapes[0]
    side = int(np.sqrt(keys))
    require(
        side * side == keys
        and image[0] == 1
        and image[1] % side == image[2] % side == 0
        and (image[1] // side) * (image[2] // side) == windows
        and sum(s[2] for s in prob_shapes) == keys
        and all((s[0], s[1], s[3]) == (windows, heads, keys) for s in prob_shapes),
        "expected square window attention",
    )
    offsets = np.cumsum([0] + [s[2] for s in prob_shapes]).tolist()
    layout = dict(image=image, side=side, chunks=list(zip(offsets[:-1], offsets[1:])))
    arrays = {
        s: tensor_file(boundary / (s + ".bin"), image)
        for s in receipt["boundary_sha256"]
    }
    dy = arrays["ep-output"].astype(np.float64) - arrays["cpu-output"]
    atol, rtol = PROFILES[receipt["profile"]]
    limit = atol + rtol * np.abs(arrays["cpu-output"].astype(np.float64))
    require(all(np.isfinite(a).all() for a in arrays.values()), "nonfinite boundary")
    coords = [tuple(map(int, c)) for c in np.argwhere(np.abs(dy) > limit)]
    require(coords, "selected block has no out-of-tolerance elements")
    points = [
        dict(
            coord=list(c),
            flat_index=int(np.ravel_multi_index(c, image)),
            cpu_output=float(arrays["cpu-output"][c]),
            ep_output=float(arrays["ep-output"][c]),
            input_tolerance=atol + rtol * abs(float(arrays["cpu-input"][c])),
            tolerance=float(limit[c]),
            product_delta=float(dy[c]),
        )
        for c in coords
    ]
    loaded = onnx.load(model_path)
    used_weights = {n.input[1] for n in gemms.values()}
    weights = {
        w.name: onnx.numpy_helper.to_array(w)
        for w in loaded.graph.initializer
        if w.name in used_weights
    }

    for backend in ("cpu", "coreai"):
        folder = work / backend
        folder.mkdir()
        rows, outputs = run_observations(
            model_path,
            boundary,
            folder,
            receipt,
            build,
            coords,
            values,
            layout,
            backend,
            fixtures,
        )
        for pos, (point, c) in enumerate(zip(points, coords)):
            channel = c[-1]
            dx = float(arrays["ep-input"][c]) - float(arrays["cpu-input"][c])
            delta = {
                k: rows["ep"][k][pos] - row[pos]
                for k, row in rows["cpu"].items()
                if row[pos] is not None
            }
            da, dm = float(delta["attention_projection"][channel]), float(
                delta["fc2"][channel]
            )
            inherited = outputs["ep"][pos] - outputs["cpu"][pos]
            # Verify the window index mapping and the two actual FP32 additions before substituting a branch.
            for route in rows:
                a = rows[route]["attention_projection"][pos][channel]
                res = rows[route]["residual"][pos][channel]
                mlp = rows[route]["fc2"][pos][channel]
                require(
                    np.float32(float(arrays[route + "-input"][c]) + a) == res
                    and np.float32(res + mlp) == outputs[route][pos],
                    "residual additions do not reproduce this coordinate",
                )

            swapped = float(
                np.float32(
                    rows["ep"]["residual"][pos][channel]
                    + rows["cpu"]["fc2"][pos][channel]
                )
            )
            point[backend] = dict(
                input_delta=dx,
                attention_delta=da,
                residual_delta=float(delta["residual"][channel]),
                mlp_delta=dm,
                inherited_delta=inherited,
                residual_add_roundoff=inherited - (dx + da + dm),
                on_cpu_input=outputs["cpu"][pos],
                on_ep_input=outputs["ep"][pos],
                delta_with_cpu_input_mlp=swapped - point["cpu_output"],
                within_limit_with_cpu_input_mlp=abs(swapped - point["cpu_output"])
                <= point["tolerance"],
                row_differences={
                    k: row_stats(v) for k, v in delta.items() if k != "values"
                },
                mlp=explain_mlp(delta, channel, gemms, weights),
            )
            if backend == "cpu":
                point["cpu"]["attention"] = explain_attention(
                    rows, pos, channel, gemms, weights
                )
            else:
                point["local_delta_on_ep_input"] = (
                    outputs["ep"][pos] - point["cpu"]["on_ep_input"]
                )
    return dict(
        completed=True,
        **receipt,
        atol=atol,
        rtol=rtol,
        nodes_by_value=node_ids,
        verified_full_output_per_probe=True,
        failing_coordinates=points,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("fixtures", "build", "result", "baseline-cache", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--policy", choices=("cpu_only", "default"), required=True)
    parser.add_argument(
        "--block", required=True, help="Window block asset stem, e.g. block_16"
    )
    parser.add_argument("--input-id", required=True)

    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    try:
        with tempfile.TemporaryDirectory(dir=out) as temp:
            work = Path(temp)
            fixtures, build = args.fixtures.resolve(), args.build.resolve()
            boundary = collect(
                fixtures,
                build,
                args.result.resolve(),
                args.baseline_cache.resolve(),
                args.policy,
                args.block,
                args.input_id,
                work,
            )
            report = analyze(
                boundary,
                fixtures,
                build,
                work,
                json.loads((boundary / "boundary.json").read_text()),
            )
        write(out / "summary.json", report)
        print("Trace complete", out / "summary.json")
    except ERRORS as error:
        write(out / "summary.json", dict(completed=False, error=str(error)))
        raise


if __name__ == "__main__":
    main()
