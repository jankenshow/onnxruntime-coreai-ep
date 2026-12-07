#!/usr/bin/env python3
"""Sign, install, launch and validate the iOS app without opening Xcode's GUI."""
import argparse
import datetime
import fcntl
import hashlib
import tempfile
import json
import os
from pathlib import Path
import plistlib
import re
import shlex
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_APP = (
    ROOT / "build/ios-app/examples/ios/Release-iphoneos/coreai_ios_validation.app"
)
DEFAULT_BUNDLE = "org.onnxruntime.coreai.validation"
DEFAULT_FRAMEWORK = ROOT / "third_packages/onnxruntime-ios/onnxruntime.xcframework"
SMOKE_ATTEMPT = re.compile(
    r"smoke_([0-9]{8}T[0-9]{6}Z-[0-9a-f]{8})_(cpu_only|default)_([0-9a-f]{8})"
)


def validate_run_id(value):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", value):
        raise ValueError(
            "run ID must contain 1–100 letters, digits, underscores or hyphens"
        )
    return value


def launch_and_collect(launch, collect):
    """Keep the app's original failure when its final report is unavailable."""
    launch_error = None
    try:
        launch()
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        launch_error = error

    try:
        collect()
    except (
        OSError,
        ValueError,
        RuntimeError,
        subprocess.SubprocessError,
    ) as collection_error:
        if launch_error:
            details = getattr(launch_error, "output", None) or str(launch_error)
            log = getattr(launch_error, "log_path", "launch log")
            raise RuntimeError(
                f"Application launch/run failed; see {log}:\n{details}\nReport collection/validation also failed: {collection_error}"
            ) from launch_error
        raise
    if launch_error:
        raise launch_error


def run_policy_set(policies, action):
    failures = []
    for policy in policies:
        try:
            action(policy)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            failures.append({"policy": policy, "error": str(error)})
            print(f"FAIL {policy}: {error}", file=sys.stderr)
    return failures


def validate_report(report, run_id, policy=None, suite=None):
    if suite is not None and suite.get("schema_version", 1) != 1:
        raise ValueError("The iOS validation app requires a v1 fixture suite")
    if not isinstance(report, dict):
        raise RuntimeError("Collected report must be a JSON object")
    if report.get("run_id") != run_id:
        raise RuntimeError("Collected report has a different run ID")
    if report.get("policy") not in ("cpu_only", "default"):
        raise RuntimeError("Collected report has no valid compute policy")
    if policy and report.get("policy") != policy:
        raise RuntimeError("Collected report has a different compute policy")
    if (
        report.get("completed") is not True
        or report.get("coreai_direct") != "passed"
        or report.get("ort_ep") != "passed"
        or report.get("ort_cpu_reference") not in (None, "passed")
    ):
        details = {
            key: report[key]
            for key in (
                "error",
                "progress",
                "coreai_direct",
                "ort_ep",
                "ort_cpu_reference",
            )
            if key in report
        }
        failed = [
            {key: case[key] for key in ("stage", "model", "error") if key in case}
            for case in report.get("cases", [])
            if isinstance(case, dict) and case.get("passed") is False
        ]
        if failed:
            details["failed_cases"] = failed
        if not details:
            details = {"cases": report.get("cases", [])}
        raise RuntimeError(
            "Device validation failed or incomplete: " + json.dumps(details)
        )

    expected = {("coreai_direct", model) for model in ("add", "matmul", "relu")}
    expected |= {
        ("ort_ep", model)
        for model in ("add", "matmul", "relu", "mlp", "mixed", "unsupported")
    }
    if suite is not None:
        if report.get("validation_id") != suite.get("validation_id") or not suite.get(
            "validation_id"
        ):
            raise RuntimeError(
                "Collected report differs from the requested validation suite"
            )
        if report.get("model_sha256") != suite.get("model_sha256"):
            raise RuntimeError("Collected report has different model weights")
        expected = {("ort_ep", model["name"]) for model in suite["models"]}
        expected |= {
            ("coreai_direct", model["name"])
            for model in suite["models"]
            if model["direct"]
        }

    cases = report.get("cases", [])
    if (
        not isinstance(cases, list)
        or len(cases) != len(expected)
        or not all(isinstance(case, dict) for case in cases)
    ):
        raise RuntimeError(
            "Expected every requested direct/ORT validation case to pass"
        )
    if {
        (case.get("stage"), case.get("model")) for case in cases
    } != expected or not all(case.get("passed") is True for case in cases):
        raise RuntimeError(
            "Expected every requested direct/ORT validation case to pass"
        )
    if suite is not None:
        models = {model["name"]: model for model in suite["models"]}
        for case in cases:
            model = models[case["model"]]
            if case["stage"] == "ort_ep" and (
                case.get("partitions") != model["expected_partitions"]
                or case.get("coreai_runs")
                != model["expected_partitions"] * len(model["runs"])
            ):
                raise RuntimeError(
                    "Core AI execution counters differ; CPU fallback is not a pass"
                )
            if (
                case["stage"] == "coreai_direct"
                and "pipeline" in model
                and (
                    case.get("stage_count") != len(model["pipeline"])
                    or case.get("stage_runs")
                    != len(model["pipeline"]) * len(model["runs"])
                )
            ):
                raise RuntimeError("Direct pipeline stage execution counts differ")
            if case["stage"] == "coreai_direct" and case.get("runs") != len(
                model["runs"]
            ):
                raise RuntimeError("Direct numerical run count differs")


def save_record(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        json.dump(value, stream, allow_nan=False)
        stream.write("\n")
    os.replace(stream.name, path)


def smoke_request(journal, suite, device, bundle):
    # The existing app persists run_id. Embed the request identity in each unique launch ID.
    request_id = journal.root.name
    request = {
        "request_id": request_id,
        "bundle": bundle,
        "device_hash": hashlib.sha256(device.encode()).hexdigest(),
        "attempts": {
            p: f"smoke_{request_id}_{p}_{uuid.uuid4().hex[:8]}"
            for p in ("cpu_only", "default")
        },
    }

    if not journal.dry_run:
        if suite is not None:
            save_record(journal.root / "requested-suite.json", suite)
            with (journal.root / "requested-suite.json").open("rb") as stream:
                request["suite_sha256"] = hashlib.file_digest(
                    stream, "sha256"
                ).hexdigest()
        save_record(journal.root / "smoke-request.json", request)
    return request


def owner_of_smoke(base, run_id):
    match = SMOKE_ATTEMPT.fullmatch(run_id)
    if not match:
        return None
    owner, policy = base / match[1], match[2]
    request = json.loads((owner / "smoke-request.json").read_text())
    if request["request_id"] != match[1] or request["attempts"].get(policy) != run_id:
        raise ValueError("Report belongs to a different smoke request or attempt")
    return owner, request, policy


def app_termination(log):
    # devicectl returns 1 both for a normal application exit 1 and for SIGKILL.
    for line in reversed(log.splitlines()):
        code = re.fullmatch(
            r"The app terminated with the exit code (\d+)[.]", line.strip()
        )
        if code:
            return {"exit": int(code[1])}
        signal = re.fullmatch(r"App terminated due to signal (\d+)[.]", line.strip())
        if signal:
            return {"signal": int(signal[1])}
    return {"unknown": True}


def recovered_smoke_status(owner, request, policy, report, suite):
    attempt = request["attempts"][policy]
    launch = json.loads((owner / f"launch-{policy}.json").read_text())
    if (
        report.get("run_id") != attempt
        or report.get("policy") != policy
        or launch.get("attempt") != attempt
        or launch.get("request_id") != request["request_id"]
    ):
        raise ValueError(
            "Recovered report or launch has a different smoke request/attempt"
        )
    if suite is not None and (
        report.get("validation_id") != suite.get("validation_id")
        or report.get("model_sha256") != suite.get("model_sha256")
    ):
        raise ValueError("Recovered report has a different validation suite")

    code = launch["termination"].get("exit")
    if code not in (0, 1) or launch.get("devicectl_exit") != code:
        return 2
    if code == 0:
        validate_report(report, attempt, policy, suite)
        return 0
    # Legacy final reports use phase=failed and completed=false. Checkpoints and unknown
    # termination remain execution errors. The recorded 1 here is the legacy app verdict.
    if (
        code == 1
        and report.get("completed") is False
        and report.get("progress", {}).get("phase") == "failed"
    ):
        return 1
    return 2


def smoke_status(owner, request):
    statuses = []
    for policy, attempt in request["attempts"].items():
        path = owner / f"collected-{policy}.json"
        if not path.exists():
            return 2
        record = json.loads(path.read_text())
        if (
            record.get("request_id") != request["request_id"]
            or record.get("attempt") != attempt
            or type(record.get("exit")) is not int
            or record["exit"] not in (0, 1, 2)
        ):
            raise ValueError("Recovered policy record does not match its smoke request")
        statuses.append(record["exit"])
    if set(request["attempts"]) != {"cpu_only", "default"}:
        raise ValueError("Incomplete smoke request")
    return max(statuses)


def save_smoke_result(owner, request, policy, status, path):
    with (owner / "recovery.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        save_record(
            owner / f"collected-{policy}.json",
            {
                "request_id": request["request_id"],
                "attempt": request["attempts"][policy],
                "exit": status,
                "report": str(path.relative_to(owner.parent)),
            },
        )
        overall = smoke_status(owner, request)
        save_record(
            owner / "smoke-result.json",
            {
                "request_id": request["request_id"],
                "exit_code": overall,
                "all_policies_passed": overall == 0,
            },
        )
        return overall


def check_signed_app(app, bundle_id, team=None):
    with (app / "Info.plist").open("rb") as file:
        identifier = plistlib.load(file).get("CFBundleIdentifier")
    if identifier != bundle_id:
        raise RuntimeError("App bundle identifier differs from --bundle-id/settings")

    subprocess.run(["codesign", "--verify", "--deep", "--strict", str(app)], check=True)
    result = subprocess.run(
        ["codesign", "--display", "--verbose=4", str(app)],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    details = result.stdout + result.stderr
    match = re.search(r"^TeamIdentifier=([A-Z0-9]{10})$", details, re.MULTILINE)
    if not match or "Signature=adhoc" in details:
        raise RuntimeError("App is not signed by an Apple development team")
    if team and match[1] != team:
        raise RuntimeError("Signed app belongs to a different development team")

    if not (app / "embedded.mobileprovision").is_file():
        raise RuntimeError(
            "App has no embedded provisioning profile; build it with --team first"
        )
    return identifier


class Journal:
    def __init__(self, *, dry_run=False):
        self.dry_run = dry_run
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.root = ROOT / "build/ios-device" / (stamp + "-" + uuid.uuid4().hex[:8])
        self.sequence = 0
        self.summary = {
            "completed": False,
            "runtime_inference": "not_run",
            "commands": [],
            "runs": [],
        }
        if not dry_run:
            self.root.mkdir(parents=True)

    def call(self, label, command, *, timeout=180):
        self.sequence += 1
        command = [str(value) for value in command]
        log = self.root / f"{self.sequence:02d}-{label}.log"
        print(
            "+ " + shlex.join([s.replace(str(ROOT) + os.sep, "") for s in command]),
            flush=True,
        )
        if self.dry_run:
            return

        entry = {"label": label, "command": command, "log": log.name}
        self.summary["commands"].append(entry)
        try:
            with log.open("w") as file:
                result = subprocess.run(
                    command,
                    cwd=ROOT,
                    stdout=file,
                    stderr=subprocess.STDOUT,
                    timeout=timeout,
                )
            entry["returncode"] = result.returncode
            if result.returncode:
                error = subprocess.CalledProcessError(
                    result.returncode,
                    command,
                    output=log.read_text(errors="replace")[-4000:],
                )
                error.log_path = str(log.relative_to(ROOT))
                raise error
        except subprocess.TimeoutExpired:
            entry["timed_out"] = True
            raise
        print("PASS " + label, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=[
            "devices",
            "build",
            "install",
            "deploy",
            "launch",
            "run",
            "smoke",
            "collect",
        ],
    )
    parser.add_argument(
        "--settings",
        type=Path,
        default=ROOT / "build/ios-device.json",
        help="Ignored local JSON settings",
    )
    parser.add_argument("--team", help="Apple Team ID (or COREAI_TEAM / SAM3_TEAM)")
    parser.add_argument(
        "--device", help="Device ID/name from devicectl (or COREAI_DEVICE)"
    )
    parser.add_argument("--bundle-id", help="App bundle ID (or COREAI_BUNDLE_ID)")
    parser.add_argument("--app", type=Path, default=DEFAULT_APP)
    parser.add_argument("--xcframework", type=Path, default=DEFAULT_FRAMEWORK)
    parser.add_argument(
        "--fixtures",
        type=Path,
        help="Prepared custom fixture directory; also validates collected suite identity",
    )
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument(
        "--timeout",
        type=int,
        default=180,
        help="Device command timeout; build timeout is 1800s",
    )
    parser.add_argument("--run-id", help="Explicit report ID; required for collect")
    parser.add_argument("--policy", choices=["cpu_only", "default"], default="cpu_only")
    parser.add_argument(
        "--increased-memory-limit",
        action="store_true",
        help="Opt in to Increased Memory Limit for build/deploy on supported devices",
    )
    parser.add_argument("--dry-run", action="store_true")

    args = parser.parse_args()
    if (
        args.stage in ("build", "deploy")
        and args.app.resolve() != DEFAULT_APP.resolve()
    ):
        parser.error(
            "--app is for install; build/deploy use the generated validation app"
        )
    if args.increased_memory_limit and args.stage not in ("build", "deploy"):
        parser.error("--increased-memory-limit applies to build/deploy")
    if args.jobs < 1 or args.timeout < 1:
        parser.error("--jobs and --timeout must be positive")
    try:
        settings = (
            json.loads(args.settings.read_text()) if args.settings.is_file() else {}
        )
        if not isinstance(settings, dict) or any(
            not isinstance(settings[key], str)
            for key in ("team", "device", "bundle_id")
            if key in settings
        ):
            raise ValueError(
                "settings must be an object with string team/device/bundle_id fields"
            )
    except (OSError, ValueError) as error:
        parser.error(f"Cannot read local settings: {error}")

    team = (
        args.team
        or os.environ.get("COREAI_TEAM")
        or os.environ.get("SAM3_TEAM")
        or settings.get("team")
    )
    device = args.device or os.environ.get("COREAI_DEVICE") or settings.get("device")
    bundle = (
        args.bundle_id
        or os.environ.get("COREAI_BUNDLE_ID")
        or settings.get("bundle_id")
        or DEFAULT_BUNDLE
    )
    if team and not re.fullmatch(r"[A-Z0-9]{10}", team):
        parser.error("Team ID must contain 10 uppercase letters/digits")
    if not re.fullmatch(r"[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+", bundle):
        parser.error("Invalid bundle identifier")
    if args.stage in ("build", "deploy") and not team:
        if args.dry_run:
            team = "TEAMID0000"
        else:
            parser.error(
                "Set --team / COREAI_TEAM or team in build/ios-device.json; signing needs an Apple development team"
            )
    if args.stage not in ("devices", "build") and not device:
        if args.dry_run:
            device = "DEVICE_ID"
        else:
            parser.error(
                "Set --device / COREAI_DEVICE or device in build/ios-device.json; use the devices command to list IDs"
            )

    try:
        if args.run_id:
            validate_run_id(args.run_id)
            if args.stage == "run" and SMOKE_ATTEMPT.fullmatch(args.run_id):
                parser.error(
                    "This launch ID belongs to smoke. Use collect to recover the original attempt."
                )
        if args.stage == "collect" and not args.run_id:
            parser.error("collect requires --run-id")
        if args.stage == "smoke" and args.run_id:
            parser.error(
                "smoke creates a separate ID for each policy; use run for an explicit ID"
            )
    except ValueError as error:
        parser.error(str(error))

    journal = Journal(dry_run=args.dry_run)
    app = args.app.resolve()
    suite = None
    if args.fixtures:
        try:
            suite = json.loads((args.fixtures / "suite.json").read_text())
            if not isinstance(suite, dict) or suite.get("schema_version", 1) != 1:
                raise ValueError("The iOS validation app requires a v1 fixture suite")
        except (OSError, ValueError) as error:
            parser.error("Cannot read custom fixture suite: " + str(error))

    request = (
        smoke_request(journal, suite, device, bundle) if args.stage == "smoke" else None
    )

    def device_command(label, values):
        journal.call(
            label,
            ["xcrun", "devicectl", "--timeout", str(args.timeout), *values],
            timeout=args.timeout + 10,
        )

    def collect(run_id, policy=None):
        path = journal.root / f"{run_id}.json"
        device_command(
            "collect",
            [
                "device",
                "copy",
                "from",
                "--device",
                device,
                "--source",
                f"Documents/Validation/{run_id}/report.json",
                "--destination",
                path,
                "--domain-type",
                "appDataContainer",
                "--domain-identifier",
                bundle,
            ],
        )

        if not args.dry_run:
            report = json.loads(path.read_text())
            journal.summary["last_report"] = path.name
            if "progress" in report:
                journal.summary["last_progress"] = report["progress"]
            binding = owner_of_smoke(journal.root.parent, run_id)
            if binding:
                owner, original, original_policy = binding
                if (
                    original["device_hash"]
                    != hashlib.sha256(device.encode()).hexdigest()
                    or original["bundle"] != bundle
                ):
                    raise ValueError(
                        "Recovered request has a different device or bundle"
                    )
                requested_suite = None
                if "suite_sha256" in original:
                    raw = (owner / "requested-suite.json").read_bytes()
                    if hashlib.sha256(raw).hexdigest() != original["suite_sha256"]:
                        raise ValueError("Original smoke suite changed")
                    requested_suite = json.loads(raw)
                if suite is not None and suite != requested_suite:
                    raise ValueError("Different fixtures supplied for recovery")
                status = recovered_smoke_status(
                    owner, original, original_policy, report, requested_suite
                )
                journal.summary["smoke_request_id"] = original["request_id"]
                return save_smoke_result(owner, original, original_policy, status, path)

            validate_report(report, run_id, policy, suite)
            journal.summary["runs"].append(
                {
                    "id": run_id,
                    "policy": report["policy"],
                    "passed": True,
                    "report": path.name,
                }
            )

    def run_policy(policy):
        journal.summary["runtime_inference"] = "incomplete"
        run_id = args.run_id or (
            datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            + "_"
            + policy
            + "_"
            + uuid.uuid4().hex[:8]
        )
        if request:
            run_id = request["attempts"][policy]

        environment = json.dumps(
            {"COREAI_VALIDATION_RUN_ID": run_id, "COREAI_VALIDATION_POLICY": policy}
        )

        def launch():
            device_command(
                "run-" + policy,
                [
                    "device",
                    "process",
                    "launch",
                    "--device",
                    device,
                    "--console",
                    "--terminate-existing",
                    "--environment-variables",
                    environment,
                    bundle,
                ],
            )

        if request and not args.dry_run:
            try:
                launch()
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                pass  # Inspect the app outcome and collect even after a nonzero host exit.
            entry = journal.summary["commands"][-1]
            termination = app_termination(
                (journal.root / entry["log"]).read_text(errors="replace")
            )
            if entry.get("timed_out"):
                termination = {"timeout": True}
            save_record(
                journal.root / f"launch-{policy}.json",
                {
                    "request_id": request["request_id"],
                    "attempt": run_id,
                    "termination": termination,
                    "log": entry["log"],
                    "devicectl_exit": entry.get("returncode"),
                },
            )
            collect(run_id, policy)
        else:
            launch_and_collect(launch, lambda: collect(run_id, policy))

    try:
        if args.stage == "devices":
            device_command(
                "devices",
                ["list", "devices", "--json-output", journal.root / "devices.json"],
            )
            if not args.dry_run:
                print((journal.root / "01-devices.log").read_text())
        if args.stage in ("build", "deploy"):
            journal.call(
                "signed-build",
                [
                    sys.executable,
                    ROOT / "scripts/build_onnxruntime_ios.py",
                    "--xcframework",
                    args.xcframework.resolve(),
                    "--with-validation-app",
                    "--team",
                    team,
                    "--bundle-id",
                    bundle,
                    "--jobs",
                    str(args.jobs),
                    *(
                        ["--increased-memory-limit"]
                        if args.increased_memory_limit
                        else []
                    ),
                    *(["--fixtures", args.fixtures.resolve()] if args.fixtures else []),
                ],
                timeout=1800,
            )
            if not args.dry_run:
                check_signed_app(DEFAULT_APP, bundle, team)
            journal.summary["signed_build"] = not args.dry_run
            journal.summary[
                "increased_memory_limit_requested"
            ] = args.increased_memory_limit

        if args.stage in ("install", "deploy"):
            if not args.dry_run:
                check_signed_app(app, bundle, team)
            device_command(
                "install", ["device", "install", "app", "--device", device, app]
            )
            journal.summary["installed"] = not args.dry_run

        if args.stage == "launch":
            device_command(
                "launch",
                [
                    "device",
                    "process",
                    "launch",
                    "--device",
                    device,
                    "--terminate-existing",
                    bundle,
                ],
            )

        if args.stage in ("run", "smoke"):
            failures = run_policy_set(
                ["cpu_only", "default"] if args.stage == "smoke" else [args.policy],
                run_policy,
            )
            if failures:
                journal.summary["policy_failures"] = failures
                journal.summary["runtime_inference"] = "failed"
                raise RuntimeError(
                    "Validation failed for "
                    + ", ".join(f["policy"] for f in failures)
                    + "; see collected reports and logs"
                )
            if request and not args.dry_run:
                status = smoke_status(journal.root, request)
                journal.summary.update(
                    runtime_inference="passed" if status == 0 else "failed",
                    completed=status < 2,
                    exit_code=status,
                )
                return status
            journal.summary["runtime_inference"] = (
                "not_run" if args.dry_run else "passed"
            )

        if args.stage == "collect":
            status = collect(args.run_id)
            if status is not None:
                journal.summary.update(
                    runtime_inference="passed"
                    if status == 0
                    else "failed_or_incomplete",
                    completed=status < 2,
                    exit_code=status,
                )
                return status
            journal.summary["runtime_inference"] = (
                "not_run" if args.dry_run else "passed"
            )

        journal.summary["completed"] = not args.dry_run
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        RuntimeError,
        subprocess.SubprocessError,
    ) as error:
        journal.summary["error"] = str(error)
        print("FAILED: " + str(error), file=sys.stderr)
        return 2 if args.stage in ("collect", "smoke") else 1
    finally:
        if not args.dry_run:
            (journal.root / "summary.json").write_text(
                json.dumps(journal.summary, indent=2) + "\n"
            )
            print("Evidence: " + str(journal.root.relative_to(ROOT)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
