"""Execute v2 FP32 fixtures on macOS and persist the request before starting inference."""
import argparse
from collections import Counter
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import uuid
from google.protobuf.message import DecodeError

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.common.model_support import runtime_environment
from tools.validation.validation_contract import (
    PROFILES,
    ROLES,
    collect,
    cpu_inputs,
    digest,
    expected_input_hashes,
    file_hash,
    inline_bytes,
    load_suite,
    model_runs,
    read_model_resources,
    require,
    required_checks,
    suite_models,
)

ERRORS = (
    ValueError,
    OSError,
    KeyError,
    IndexError,
    TypeError,
    RuntimeError,
    DecodeError,
    subprocess.SubprocessError,
)


def write(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")
    os.replace(f.name, path)


def native(build, root, job, folder, env):
    folder.mkdir(parents=True)
    inputs = []
    for index, spec in enumerate(job["inputs"]):
        require(
            "job_file" not in spec and ("data_file" in spec) != ("data" in spec),
            "invalid input storage",
        )
        if "data" in spec:
            name = f"input-{index}.f32"
            (folder / name).write_bytes(inline_bytes(spec))
            spec = {k: v for k, v in spec.items() if k != "data"}
            spec["job_file"] = name
        inputs.append(spec)

    write(folder / "job.json", dict(job, inputs=inputs))
    command = [
        build / "coreai_contract_run",
        root,
        folder / "job.json",
        build / "libonnxruntime_providers_coreai.dylib",
        folder / "tensors",
    ]
    with (folder / "execution.log").open("w") as log:
        result = subprocess.run(
            command, env=env, stdout=subprocess.PIPE, stderr=log, timeout=1800
        )
    require(
        result.returncode == 0,
        f"{job['role']} exit {result.returncode}, see {folder.parent.parent.name}/{folder.parent.name}/{folder.name}/execution.log",
    )

    summary = json.loads(result.stdout)
    if "ort_library" in summary:
        summary["ort_library_sha256"] = file_hash(Path(summary.pop("ort_library")))
    require(
        summary["role"] == job["role"]
        and summary["outputs"] == job["outputs"]
        and summary["repeats"] == job["repeats"],
        "native observation mismatch",
    )
    write(folder / "observation.json", summary)
    return summary


def cpu_baseline(cache, build, root, job, input_identity, environment, env):
    """Called after capture for a region. Identity includes its ONNX/weights and actual feed bytes."""
    identity, hashes = cpu_inputs(root, job)
    require(identity == input_identity, "CPU reference input/model hash mismatch")
    key = digest([input_identity, environment, job["outputs"]])
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / key

    def inspect(directory):
        manifest = json.loads((directory / "manifest.json").read_text())
        require(
            manifest["key"] == key
            and manifest["producer"] == "ort_cpu"
            and manifest["input_identity"] == input_identity
            and manifest["input_sha256"] == hashes
            and manifest["environment"] == environment,
            "CPU baseline identity mismatch",
        )

        files = manifest["tensors"]
        require(len(files) == len(job["outputs"]), "CPU baseline output count")
        for i, spec in enumerate(job["outputs"]):
            path = directory / "native/tensors" / f"0-{i}.bin"
            require(
                files[i]["spec"] == spec
                and path.stat().st_size == math.prod(spec["shape"]) * 4
                and files[i]["sha256"] == file_hash(path),
                "CPU baseline output mismatch",
            )
        return directory / "native/tensors", file_hash(directory / "manifest.json")

    with (cache / (key + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        # An interrupted producer can leave a private directory. Only clean this key while holding its lock.
        for stale in cache.glob(".pending-" + key + "-*"):
            shutil.rmtree(stale)
        if target.exists():
            try:
                return inspect(target)
            except ERRORS:
                target.rename(cache / (key + ".invalid-" + uuid.uuid4().hex))

        with tempfile.TemporaryDirectory(
            prefix=".pending-" + key + "-", dir=cache
        ) as temporary:
            staging = Path(temporary) / "baseline"
            try:
                summary = native(
                    build,
                    root,
                    dict(job, role="onnx_cpu", repeats=1),
                    staging / "native",
                    env,
                )
            except ERRORS as error:
                # Preserve the producer log independently of the unpublished tensors.
                log = staging / "native/execution.log"
                if log.is_file():
                    diagnostic = cache / (key + ".failed-" + uuid.uuid4().hex + ".log")
                    log.replace(diagnostic)
                    raise RuntimeError(
                        f"CPU reference failed; see baseline cache log {diagnostic.name}"
                    ) from error
                raise

            for field in ("ort_library_sha256", "ort_version", "ort_api"):
                require(
                    summary[field] == environment[field],
                    "CPU baseline runtime mismatch",
                )
            require(
                summary["input_sha256"] == hashes, "CPU executed input hash mismatch"
            )

            tensors = [
                {
                    "spec": t,
                    "sha256": file_hash(staging / "native/tensors" / f"0-{i}.bin"),
                }
                for i, t in enumerate(job["outputs"])
            ]
            write(
                staging / "manifest.json",
                dict(
                    key=key,
                    producer="ort_cpu",
                    input_identity=input_identity,
                    input_sha256=summary["input_sha256"],
                    environment=environment,
                    tensors=tensors,
                ),
            )

            inspect(staging)
            staging.rename(target)
        return inspect(target)


def compare(build, actual, reference, size, mode, profile):
    return compare_tensors(build, actual, reference, size, mode, *PROFILES[profile])


def compare_tensors(build, actual, reference, size, mode, atol, rtol):
    result = subprocess.run(
        [
            build / "coreai_validation_judge",
            mode,
            str(size),
            str(atol),
            str(rtol),
            actual,
            reference,
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    require(
        result.returncode in (0, 1), result.stderr.strip() or "tensor comparison error"
    )
    row = json.loads(result.stdout)
    require(
        row["status"] == ("pass" if result.returncode == 0 else "fail"),
        "comparator exit mismatch",
    )
    return row


def compare_case(case, directories, build):
    """Always emit every planned comparison, including unavailable observations."""
    rows = []
    profile = case.model["profile_id"]
    for key, size in required_checks(case).items():
        region, r, output, cid = key
        role, ref, mode = ROLES[cid]
        specs = (
            case.run["outputs"]
            if region is None
            else next(p["outputs"] for p in case.model["regions"] if p["id"] == region)
        )
        i = next(i for i, t in enumerate(specs) if t["name"] == output)
        ref_r = 0 if ref == "onnx_cpu" or cid in ("direct_repeat", "ep_repeat") else r
        row = dict(
            region=region,
            repeat_index=r,
            output_name=output,
            comparison_id=cid,
            actual_role=role,
            reference_role=ref,
            mode=mode,
            profile_id=profile,
        )

        try:
            actual = directories[region, role] / f"{r}-{i}.bin"
            # Each mixed region has its own CPU run on this repetition's captured feeds.
            ref_key = (
                (region, ref, r)
                if region is not None and ref == "onnx_cpu"
                else (region, ref)
            )
            reference = directories[ref_key] / f"{ref_r}-{i}.bin"
            row.update(compare(build, actual, reference, size, mode, profile))
        except ERRORS as error:
            row.update(status="not_run", error=str(error))
        rows.append(row)
    return rows


def read_boundary(capture):
    captured = {}
    for role in ("inputs", "outputs"):
        rows = json.loads((capture / (role + ".json")).read_text())
        captured[role] = {t["name"]: t for t in rows}
        require(len(rows) == len(captured[role]), "duplicate captured name")
        require(
            len({t["position"] for t in rows}) == len(rows),
            "duplicate captured position",
        )
        for t in rows:
            require(
                type(t["position"]) is int
                and t["position"] >= 0
                and t["file"] == f"{role}-{t['position']}.bin",
                "invalid boundary position",
            )
            file = capture / t["file"]
            require(
                file.stat().st_size == 4 * math.prod(t["shape"])
                and file_hash(file) == t["sha256"],
                "captured boundary bytes mismatch",
            )
    return captured


def replay_boundaries(
    case,
    build,
    root,
    folder,
    ep_tensors,
    cache,
    environment,
    env,
    policy,
    directories,
    evidence,
    metrics,
):
    """Replay captured ORT inputs against the independent ONNX slice and its selected asset."""
    regions = {
        frozenset(t["name"] for t in r["outputs"]): r for r in case.model["regions"]
    }
    seen = set()
    evidence["boundaries"] = []
    repeats = case.run["repeats"]
    for group_index, group in enumerate(sorted((ep_tensors / "boundaries").iterdir())):
        require(
            {d.name for d in group.iterdir()} == {str(i) for i in range(repeats)},
            "missing boundary repetitions",
        )
        for repeat in range(repeats):
            capture = group / str(repeat)
            captured = read_boundary(capture)
            region = regions[frozenset(captured["outputs"])]
            rid = region["id"]
            require((rid, repeat) not in seen, "duplicate region capture")
            seen.add((rid, repeat))
            for role in ("inputs", "outputs"):
                require(
                    set(captured[role]) == {t["name"] for t in region[role]},
                    "boundary names mismatch",
                )
                for spec in region[role]:
                    actual = captured[role][spec["name"]]
                    require(
                        all(actual[k] == spec[k] for k in ("shape", "dtype")),
                        "boundary type/shape mismatch",
                    )

            base = folder / str(group_index)
            ep_dir = base / "ep"
            direct_dir = base / "direct"
            ep_dir.mkdir(parents=True, exist_ok=True)
            direct_dir.mkdir(exist_ok=True)
            for i, spec in enumerate(region["outputs"]):
                (ep_dir / f"{repeat}-{i}.bin").hardlink_to(
                    capture / captured["outputs"][spec["name"]]["file"]
                )
            directories[rid, "ort_ep"] = ep_dir

            feeds = [
                dict(
                    t,
                    data=(capture / captured["inputs"][t["name"]]["file"]).read_bytes(),
                )
                for t in region["inputs"]
            ]
            receipt = [
                dict(t, sha256=captured["inputs"][t["name"]]["sha256"])
                for t in region["inputs"]
            ]
            identity = digest([case.region_models[rid], receipt])
            job = dict(
                schema_version=2,
                inputs=feeds,
                outputs=region["outputs"],
                model=region["reference_model"],
            )
            local, _ = cpu_baseline(cache, build, root, job, identity, environment, env)
            directories[rid, "onnx_cpu", repeat] = local

            worker = base / str(repeat)
            obs = native(
                build,
                root,
                dict(
                    job,
                    role="coreai_direct",
                    policy=policy,
                    repeats=1,
                    catalog=case.model["catalog"],
                    catalog_key=region["catalog_key"],
                ),
                worker,
                env,
            )
            require(
                obs["input_sha256"] == {t["name"]: t["sha256"] for t in receipt},
                "direct boundary input mismatch",
            )

            asset = [obs["asset_sha256"], obs["function"]]
            require(asset == case.assets[rid], "replayed wrong asset/function")
            metrics["assets"][rid] = asset
            for i in range(len(region["outputs"])):
                (direct_dir / f"{repeat}-{i}.bin").hardlink_to(
                    worker / "tensors" / f"0-{i}.bin"
                )
            directories[rid, "coreai_direct"] = direct_dir
            evidence["boundaries"].append(
                dict(
                    region=rid,
                    repeat_index=repeat,
                    captured_inputs=receipt,
                    cpu_input_identity=identity,
                    direct_input_identity=identity,
                )
            )
    require(
        len(seen) == len(case.model["regions"]) * repeats, "missing region captures"
    )


def pipeline_order(regions, catalog, input_names):
    stages = []
    pending = list(regions)
    available = set(input_names)
    while pending:
        for i, region in enumerate(pending):
            entry = catalog[region["catalog_key"]]
            if available.issuperset(entry["graph_inputs"]):
                break
        else:
            raise ValueError("unresolved direct pipeline inputs or cycle")
        pending.pop(i)
        require(
            available.isdisjoint(entry["graph_outputs"]),
            "duplicate direct pipeline value",
        )
        available.update(entry["graph_outputs"])
        stages.append((region, entry))
    return stages


def direct_pipeline(case, root, build, folder, policy, env, metrics):
    """Replay the catalog DAG. Only live intermediate tensor bytes outlast a stage worker."""
    model, run = case.model, case.run
    catalog = json.loads((root / model["catalog"]).read_text())["entries"]
    input_names = {t["name"] for t in run["inputs"]}
    stages = pipeline_order(model["regions"], catalog, input_names)
    uses = Counter(name for _, entry in stages for name in entry["graph_inputs"])
    finals = {s["name"]: (i, s) for i, s in enumerate(run["outputs"])}
    produced = {name for _, entry in stages for name in entry["graph_outputs"]}
    require(
        (input_names | produced).issuperset(finals), "missing direct pipeline output"
    )

    out = folder / "tensors"
    out.mkdir(parents=True)
    receipts = {}
    counts = {r["id"]: 0 for r, _ in stages}
    for repeat in range(run["repeats"]):
        live = {t["name"]: t for t in run["inputs"]}
        remaining = uses.copy()
        for region, entry in stages:
            rid = region["id"]
            feeds = [live[n] for n in entry["graph_inputs"]]
            job = dict(
                schema_version=2,
                role="coreai_direct",
                inputs=feeds,
                outputs=region["outputs"],
                model=model["model"],
                catalog=model["catalog"],
                catalog_key=region["catalog_key"],
                policy=policy,
                repeats=1,
            )
            with tempfile.TemporaryDirectory(dir=folder) as temp:
                stage = Path(temp) / "stage"
                try:
                    obs = native(build, root, job, stage, env)
                except ERRORS as error:
                    log = stage / "execution.log"
                    if log.is_file():
                        shutil.copyfile(log, folder / "failed-stage.log")
                        raise RuntimeError(
                            f"direct stage {rid} failed on repeat {repeat}, see {folder}/failed-stage.log"
                        ) from error
                    raise
                asset = [obs["asset_sha256"], obs["function"]]
                require(asset == case.assets[rid], "direct pipeline asset mismatch")
                metrics["assets"][rid] = asset
                for feed in feeds:
                    name = feed["name"]
                    expected = (
                        case.input_hashes[name]
                        if name in case.input_hashes
                        else hashlib.sha256(feed["data"]).hexdigest()
                    )
                    require(
                        obs["input_sha256"][name] == expected,
                        "direct pipeline input mismatch",
                    )
                    if name in case.input_hashes:
                        receipts[name] = expected
                    remaining[name] -= 1
                    if remaining[name] == 0:
                        del live[name]
                for i, spec in enumerate(region["outputs"]):
                    name = spec["name"]
                    tensor = stage / "tensors" / f"0-{i}.bin"
                    if name in finals:
                        index, final_spec = finals[name]
                        require(
                            final_spec == spec,
                            "direct pipeline public output type/shape mismatch",
                        )
                        (out / f"{repeat}-{index}.bin").hardlink_to(tensor)
                    if remaining.get(name, 0):
                        live[name] = dict(spec, data=tensor.read_bytes())
                counts[rid] += 1

    require(receipts == case.input_hashes, "direct pipeline model inputs mismatch")
    metrics["input_sha256"]["coreai_direct"] = receipts
    metrics["direct_stage_runs"] = counts
    return out


def native_case_verdict(build, case, evidence):
    checks = []
    for (region, r, output, cid), size in required_checks(case).items():
        actual, reference, mode = ROLES[cid]
        checks.append(
            dict(
                region=region,
                repeat_index=r,
                output_name=output,
                comparison_id=cid,
                elements=size,
                actual_role=actual,
                reference_role=reference,
                mode=mode,
                profile_id=case.model["profile_id"],
            )
        )

    count = len(case.model["regions"])
    expected = dict(
        identity=case.identity,
        checks=checks,
        partitions=count,
        coreai_runs=count * case.run["repeats"],
        assets=case.assets,
        assigned=list(case.assignments.values()),
        input_sha256=expected_input_hashes(case),
        tolerances=PROFILES[case.model["profile_id"]],
        repeats=case.run["repeats"],
        boundaries={
            r["id"]: {"model": case.region_models[r["id"]], "inputs": r["inputs"]}
            for r in case.model["regions"]
            if case.model["scope"] == "mixed"
        },
    )
    if case.model["scope"] == "full" and count > 1:
        expected["direct_stage_runs"] = dict.fromkeys(case.assets, case.run["repeats"])

    result = subprocess.run(
        [build / "coreai_validation_judge", "case"],
        text=True,
        capture_output=True,
        input=json.dumps(dict(expected=expected, evidence=evidence)),
        timeout=60,
    )
    require(result.returncode in (0, 1, 2), "native judge did not complete")
    return result.returncode


def environment_info(build, env):
    data = json.loads(
        subprocess.check_output(
            [build / "coreai_contract_run", "--environment"], env=env
        )
    )
    data["ort_library_sha256"] = file_hash(Path(data.pop("ort_library")))
    return dict(
        data,
        worker_sha256=file_hash(build / "coreai_contract_run"),
        os_build=platform.version(),
        arch=platform.machine(),
        cpu_settings=dict(
            optimization="off", intra=1, inter=1, cpu_arena=False, memory_pattern=False
        ),
    )


def run_reference_only(root, build, output, cache=None):
    """Publish ORT CPU outputs using the same producer and cache keys as run_suite."""
    output.mkdir(parents=True, exist_ok=False)
    summary = dict(
        schema_version=2, stage="cpu_baseline", completed=False, exit_code=2, models=[]
    )
    try:
        suite = json.loads((root / "suite.json").read_text())
        models = suite_models(suite)
        env = runtime_environment(build)
        environment = environment_info(build, env)
        summary.update(validation_id=suite["validation_id"], environment=environment)

        for model in models:
            path, source, resources = read_model_resources(root, model["model"])
            record = dict(
                name=model["name"], model=model["model"], resources=resources, runs=[]
            )
            summary["models"].append(record)
            for run, identity, hashes in model_runs(
                root, model, path, source, digest(resources)
            ):
                print("ORT CPU", model["name"], run["input_id"], flush=True)
                job = dict(
                    schema_version=2,
                    model=model["model"],
                    inputs=run["inputs"],
                    outputs=run["outputs"],
                )
                tensors, receipt = cpu_baseline(
                    cache or output / "baselines",
                    build,
                    root,
                    job,
                    identity,
                    environment,
                    env,
                )
                manifest = tensors.parents[1] / "manifest.json"
                record["runs"].append(
                    dict(
                        input_id=run["input_id"],
                        input_sha256=hashes,
                        manifest=os.path.relpath(manifest, output),
                        manifest_sha256=receipt,
                    )
                )
        summary.update(completed=True, exit_code=0)
    except ERRORS as error:
        summary["error"] = str(error)
        print("ERROR", error, file=sys.stderr)
    finally:
        write(output / "summary.json", summary)
    print(f"CPU baseline exit {summary['exit_code']}  see", output / "summary.json")
    return summary["exit_code"]


def run_suite(root, build, output, policies, cache=None, *, low_memory=False):
    output.mkdir(parents=True, exist_ok=False)
    summary = {
        "schema_version": 2,
        "execution_completed": False,
        "checks_completed": False,
        "product_passed": False,
        "exit_code": 2,
    }
    try:
        suite_bytes = (root / "suite.json").read_bytes()
        suite, cases = load_suite(root, suite=json.loads(suite_bytes))
        env = runtime_environment(build)
        environment = environment_info(build, env)
        request = dict(
            schema_version=2,
            validation_id=suite["validation_id"],
            suite_sha256=hashlib.sha256(suite_bytes).hexdigest(),
            model_cache="per_run" if low_memory else "retain",
            asset_source="precompiled_catalog",
            environment_id=digest(environment),
            environment=environment,
            request_id=uuid.uuid4().hex,
            requested_policies=list(policies),
            attempts={p: uuid.uuid4().hex for p in policies},
        )
        if "softmax_lowering" in suite:
            request["softmax_lowering"] = suite["softmax_lowering"]
        write(output / "request.json", request)

        bases = {}
        baseline_errors = {}
        for case in cases:
            if case.cpu_identity in bases or case.cpu_identity in baseline_errors:
                continue
            job = dict(
                schema_version=2,
                inputs=case.run["inputs"],
                outputs=case.run["outputs"],
                model=case.model["model"],
                catalog=case.model["catalog"],
            )
            try:
                bases[case.cpu_identity] = cpu_baseline(
                    cache or output / "baselines",
                    build,
                    root,
                    job,
                    case.cpu_identity,
                    environment,
                    env,
                )
            except ERRORS as error:
                baseline_errors[case.cpu_identity] = str(error)

        request["baselines"] = {
            c.cpu_identity: bases[c.cpu_identity][1]
            if c.cpu_identity in bases
            else None
            for c in cases
        }
        write(output / "request.json", request)
        summary.update(
            validation_id=suite["validation_id"],
            request_id=request["request_id"],
            requested_policies=policies,
            **{
                k: request[k]
                for k in ("asset_source", "softmax_lowering")
                if k in request
            },
        )

        reports = []
        errors = []
        completed = True
        for policy in policies:
            record = dict(
                stage="inference",
                request_id=request["request_id"],
                attempt_id=request["attempts"][policy],
                schema_version=2,
                suite_sha256=request["suite_sha256"],
                environment_id=request["environment_id"],
                policy=policy,
                cases=[],
            )
            for index, case in enumerate(cases):
                run, model = case.run, case.model
                job = dict(
                    schema_version=2,
                    inputs=run["inputs"],
                    outputs=run["outputs"],
                    model=model["model"],
                    catalog=model["catalog"],
                    policy=policy,
                    repeats=run["repeats"],
                )
                evidence = dict(
                    model_id=case.key[0],
                    input_id=case.key[1],
                    identity=case.identity,
                    errors=[],
                )
                lowering = model.get(
                    "softmax_lowering", request.get("softmax_lowering")
                )
                if lowering is not None:
                    evidence["softmax_lowering"] = lowering

                directories = {}
                metrics = {"assets": {}, "input_sha256": {}}
                if case.cpu_identity in bases:
                    directories[None, "onnx_cpu"], evidence["baseline_sha256"] = bases[
                        case.cpu_identity
                    ]
                else:
                    evidence["errors"].append(baseline_errors[case.cpu_identity])

                roles = (
                    ["coreai_direct", "ort_ep"]
                    if model["scope"] == "full"
                    else ["ort_ep"]
                )
                for role in roles:
                    try:
                        folder = output / policy / str(index) / role
                        if role == "coreai_direct" and len(case.assets) > 1:
                            directories[None, role] = direct_pipeline(
                                case, root, build, folder, policy, env, metrics
                            )
                            continue
                        role_job = dict(job, role=role)
                        if role == "ort_ep":
                            role_job["model_cache"] = request["model_cache"]
                            role_job["capture_boundaries"] = model["scope"] == "mixed"

                        obs = native(build, root, role_job, folder, env)
                        metrics["input_sha256"][role] = obs["input_sha256"]
                        require(
                            obs["input_sha256"] == case.input_hashes,
                            f"{role} executed input hash mismatch",
                        )
                        directories[None, role] = folder / "tensors"

                        if role == "ort_ep":
                            require(
                                obs["ort_library_sha256"]
                                == environment["ort_library_sha256"],
                                "EP runtime mismatch",
                            )
                            metrics.update(
                                {
                                    k: obs[k]
                                    for k in (
                                        "partitions",
                                        "coreai_runs",
                                        "assigned",
                                        "model_cache",
                                    )
                                }
                            )
                            require(
                                metrics["model_cache"] == request["model_cache"],
                                "EP model cache setting mismatch",
                            )

                            if model["scope"] == "mixed":
                                replay_boundaries(
                                    case,
                                    build,
                                    root,
                                    folder.parent / "replay",
                                    folder / "tensors",
                                    cache or output / "baselines",
                                    environment,
                                    env,
                                    policy,
                                    directories,
                                    evidence,
                                    metrics,
                                )
                        else:
                            metrics["assets"][next(iter(case.assets))] = [
                                obs["asset_sha256"],
                                obs["function"],
                            ]
                    except ERRORS as error:
                        evidence["errors"].append(str(error))

                evidence["execution"] = metrics
                evidence["checks"] = compare_case(case, directories, build)
                record["cases"].append(evidence)
                for check in evidence["checks"]:
                    if check["status"] == "fail":
                        print(
                            "FAIL",
                            policy,
                            *case.key,
                            check["comparison_id"],
                            check["output_name"],
                            "reference",
                            check["reference_role"],
                            "failed_elements",
                            check["failed_elements"],
                        )
                if evidence["errors"]:
                    completed = False
                    errors.extend(
                        f"{policy}/{case.key}: {message}"
                        for message in evidence["errors"]
                    )
            write(output / f"{policy}.json", record)
            reports.append(record)

        if errors:
            summary["errors"] = errors
        status = collect(request, file_hash(root / "suite.json"), cases, reports)
        summary.update(
            execution_completed=completed,
            checks_completed=status < 2,
            product_passed=status == 0,
            exit_code=status,
            request_id=request["request_id"],
            requested_policies=policies,
        )
    except ERRORS as error:
        summary["error"] = str(error)
    finally:
        write(output / "summary.json", summary)
    for detail in summary.get("errors", []):
        print("ERROR", detail, file=sys.stderr)
    print(
        f"v2 exit {summary['exit_code']}",
        summary.get("error", ""),
        "see",
        output / "summary.json",
    )
    return summary["exit_code"]


def main():
    parser = argparse.ArgumentParser(
        description="Recheck v2 policy reports against their original request and ONNX."
    )
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("reports", type=Path, nargs="+")
    args = parser.parse_args()
    try:
        _, cases = load_suite(args.fixtures)
        request = json.loads(args.request.read_text())
        result = collect(
            request,
            file_hash(args.fixtures / "suite.json"),
            cases,
            [json.loads(p.read_text()) for p in args.reports],
        )
        print("contract exit", result)
        return result
    except ERRORS as error:
        print("contract error", error, file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
