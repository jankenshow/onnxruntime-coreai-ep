#!/usr/bin/env python3
"""Sign, install, launch and validate the iOS app without opening Xcode's GUI."""
import argparse
import datetime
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
DEFAULT_APP = ROOT / "build/ios-app/examples/ios/Release-iphoneos/coreai_ios_validation.app"
DEFAULT_BUNDLE = "org.onnxruntime.coreai.validation"
DEFAULT_FRAMEWORK = ROOT / "third_packages/onnxruntime-ios/onnxruntime.xcframework"


def validate_run_id(value):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", value):
        raise ValueError("run ID must contain 1–100 letters, digits, underscores or hyphens")
    return value


def validate_report(report, run_id, policy=None):
    if not isinstance(report, dict):
        raise RuntimeError("Collected report must be a JSON object")
    if report.get("run_id") != run_id:
        raise RuntimeError("Collected report has a different run ID")
    if report.get("policy") not in ("cpu_only", "default"):
        raise RuntimeError("Collected report has no valid compute policy")
    if policy and report.get("policy") != policy:
        raise RuntimeError("Collected report has a different compute policy")
    if report.get("completed") is not True or report.get("coreai_direct") != "passed" or report.get("ort_ep") != "passed":
        raise RuntimeError("Device validation failed: " + json.dumps(report.get("error", report.get("cases", []))))
    expected = {("coreai_direct", model) for model in ("add", "matmul", "relu")}
    expected |= {("ort_ep", model) for model in ("add", "matmul", "relu", "mlp", "mixed", "unsupported")}
    cases = report.get("cases", [])
    if not isinstance(cases, list) or len(cases) != 9 or not all(isinstance(case, dict) for case in cases):
        raise RuntimeError("Expected all 9 direct/ORT validation cases to pass")
    if {(case.get("stage"), case.get("model")) for case in cases} != expected or not all(case.get("passed") is True for case in cases):
        raise RuntimeError("Expected all 9 direct/ORT validation cases to pass")


def check_signed_app(app, bundle_id, team=None):
    with (app / "Info.plist").open("rb") as file:
        identifier = plistlib.load(file).get("CFBundleIdentifier")
    if identifier != bundle_id:
        raise RuntimeError("App bundle identifier differs from --bundle-id/settings")
    subprocess.run(["codesign", "--verify", "--deep", "--strict", str(app)], check=True)
    result = subprocess.run(["codesign", "--display", "--verbose=4", str(app)], text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    details = result.stdout + result.stderr
    match = re.search(r"^TeamIdentifier=([A-Z0-9]{10})$", details, re.MULTILINE)
    if not match or "Signature=adhoc" in details:
        raise RuntimeError("App is not signed by an Apple development team")
    if team and match[1] != team:
        raise RuntimeError("Signed app belongs to a different development team")
    if not (app / "embedded.mobileprovision").is_file():
        raise RuntimeError("App has no embedded provisioning profile; build it with --team first")
    return identifier


class Journal:
    def __init__(self, *, dry_run=False):
        self.dry_run = dry_run
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.root = ROOT / "build/ios-device" / (stamp + "-" + uuid.uuid4().hex[:8])
        self.sequence = 0
        self.summary = {"completed": False, "runtime_inference": "not_run", "commands": [], "runs": []}
        if not dry_run:
            self.root.mkdir(parents=True)

    def call(self, label, command, *, timeout=180):
        self.sequence += 1
        command = [str(value) for value in command]
        log = self.root / f"{self.sequence:02d}-{label}.log"
        print("+ " + shlex.join([s.replace(str(ROOT) + os.sep, "") for s in command]), flush=True)
        if self.dry_run:
            return
        entry = {"label": label, "command": command, "log": log.name}
        self.summary["commands"].append(entry)
        try:
            with log.open("w") as file:
                result = subprocess.run(command, cwd=ROOT, stdout=file, stderr=subprocess.STDOUT, timeout=timeout)
            entry["returncode"] = result.returncode
            if result.returncode:
                raise subprocess.CalledProcessError(result.returncode, command)
        except subprocess.TimeoutExpired:
            entry["timed_out"] = True
            raise
        print("PASS " + label, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["devices", "build", "install", "deploy", "launch", "run", "smoke", "collect"])
    parser.add_argument("--settings", type=Path, default=ROOT / "build/ios-device.json", help="Ignored local JSON settings")
    parser.add_argument("--team", help="Apple Team ID (or COREAI_TEAM / SAM3_TEAM)")
    parser.add_argument("--device", help="Device ID/name from devicectl (or COREAI_DEVICE)")
    parser.add_argument("--bundle-id", help="App bundle ID (or COREAI_BUNDLE_ID)")
    parser.add_argument("--app", type=Path, default=DEFAULT_APP)
    parser.add_argument("--xcframework", type=Path, default=DEFAULT_FRAMEWORK)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=180, help="Device command timeout; build timeout is 1800s")
    parser.add_argument("--run-id", help="Explicit report ID; required for collect")
    parser.add_argument("--policy", choices=["cpu_only", "default"], default="cpu_only")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.stage in ("build", "deploy") and args.app.resolve() != DEFAULT_APP.resolve():
        parser.error("--app is for install; build/deploy use the generated validation app")
    if args.jobs < 1 or args.timeout < 1:
        parser.error("--jobs and --timeout must be positive")
    try:
        settings = json.loads(args.settings.read_text()) if args.settings.is_file() else {}
        if not isinstance(settings, dict) or any(not isinstance(settings[key], str) for key in ("team", "device", "bundle_id") if key in settings):
            raise ValueError("settings must be an object with string team/device/bundle_id fields")
    except (OSError, ValueError) as error:
        parser.error(f"Cannot read local settings: {error}")
    team = args.team or os.environ.get("COREAI_TEAM") or os.environ.get("SAM3_TEAM") or settings.get("team")
    device = args.device or os.environ.get("COREAI_DEVICE") or settings.get("device")
    bundle = args.bundle_id or os.environ.get("COREAI_BUNDLE_ID") or settings.get("bundle_id") or DEFAULT_BUNDLE
    if team and not re.fullmatch(r"[A-Z0-9]{10}", team):
        parser.error("Team ID must contain 10 uppercase letters/digits")
    if not re.fullmatch(r"[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+", bundle):
        parser.error("Invalid bundle identifier")
    if args.stage in ("build", "deploy") and not team:
        if args.dry_run:
            team = "TEAMID0000"
        else:
            parser.error("Set --team / COREAI_TEAM or team in build/ios-device.json; signing needs an Apple development team")
    if args.stage not in ("devices", "build") and not device:
        if args.dry_run:
            device = "DEVICE_ID"
        else:
            parser.error("Set --device / COREAI_DEVICE or device in build/ios-device.json; use the devices command to list IDs")
    try:
        if args.run_id:
            validate_run_id(args.run_id)
        if args.stage == "collect" and not args.run_id:
            parser.error("collect requires --run-id")
        if args.stage == "smoke" and args.run_id:
            parser.error("smoke creates a separate ID for each policy; use run for an explicit ID")
    except ValueError as error:
        parser.error(str(error))
    journal = Journal(dry_run=args.dry_run)
    app = args.app.resolve()

    def device_command(label, values):
        journal.call(label, ["xcrun", "devicectl", "--timeout", str(args.timeout), *values], timeout=args.timeout + 10)

    def collect(run_id, policy=None):
        path = journal.root / f"{run_id}.json"
        device_command("collect", ["device", "copy", "from", "--device", device, "--source",
                                   f"Documents/Validation/{run_id}/report.json", "--destination", path,
                                   "--domain-type", "appDataContainer", "--domain-identifier", bundle])
        if not args.dry_run:
            report = json.loads(path.read_text())
            validate_report(report, run_id, policy)
            journal.summary["runs"].append({"id": run_id, "policy": report["policy"], "passed": True, "report": path.name})

    def run_policy(policy):
        run_id = args.run_id or (datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + policy + "_" + uuid.uuid4().hex[:8])
        environment = json.dumps({"COREAI_VALIDATION_RUN_ID": run_id, "COREAI_VALIDATION_POLICY": policy})
        launch_error = None
        try:
            device_command("run-" + policy, ["device", "process", "launch", "--device", device, "--console",
                                             "--terminate-existing", "--environment-variables", environment, bundle])
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            launch_error = error
        # Collect a failing report too, rather than losing the app's error details.
        collect(run_id, policy)
        if launch_error:
            raise launch_error

    try:
        if args.stage == "devices":
            device_command("devices", ["list", "devices", "--json-output", journal.root / "devices.json"])
            if not args.dry_run:
                print((journal.root / "01-devices.log").read_text())
        if args.stage in ("build", "deploy"):
            journal.call("signed-build", [sys.executable, ROOT / "scripts/build_onnxruntime_ios.py", "--xcframework",
                                          args.xcframework.resolve(), "--with-validation-app", "--team", team,
                                          "--bundle-id", bundle, "--jobs", str(args.jobs)], timeout=1800)
            if not args.dry_run:
                check_signed_app(DEFAULT_APP, bundle, team)
            journal.summary["signed_build"] = not args.dry_run
        if args.stage in ("install", "deploy"):
            if not args.dry_run:
                check_signed_app(app, bundle, team)
            device_command("install", ["device", "install", "app", "--device", device, app])
            journal.summary["installed"] = not args.dry_run
        if args.stage == "launch":
            device_command("launch", ["device", "process", "launch", "--device", device, "--terminate-existing", bundle])
        if args.stage in ("run", "smoke"):
            for policy in (["cpu_only", "default"] if args.stage == "smoke" else [args.policy]):
                run_policy(policy)
            journal.summary["runtime_inference"] = "not_run" if args.dry_run else "passed"
        if args.stage == "collect":
            collect(args.run_id)
            journal.summary["runtime_inference"] = "not_run" if args.dry_run else "passed"
        journal.summary["completed"] = not args.dry_run
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        journal.summary["error"] = str(error)
        print("FAILED: " + str(error), file=sys.stderr)
        return 1
    finally:
        if not args.dry_run:
            (journal.root / "summary.json").write_text(json.dumps(journal.summary, indent=2) + "\n")
            print("Evidence: " + str(journal.root.relative_to(ROOT)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
