"""Host-side signing guards and collected-report acceptance; no device required."""
import copy
import json
import sys
import importlib.util
from pathlib import Path
import plistlib
import subprocess
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "ios_device", ROOT / "scripts/ios_device.py"
)
device = importlib.util.module_from_spec(spec)
spec.loader.exec_module(device)


def passed_report():
    cases = [
        {"stage": "coreai_direct", "model": name, "passed": True}
        for name in ("add", "matmul", "relu")
    ]
    cases += [
        {"stage": "ort_ep", "model": name, "passed": True}
        for name in ("add", "matmul", "relu", "mlp", "mixed", "unsupported")
    ]
    return {
        "run_id": "run_1",
        "policy": "cpu_only",
        "completed": True,
        "coreai_direct": "passed",
        "ort_ep": "passed",
        "cases": cases,
    }


class DeviceContracts(unittest.TestCase):
    def test_delayed_smoke_recovery_uses_original_journal_in_another_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "build/ios-device"
            attempts = []
            for i in (1, 2):
                owner = base / f"20261206T000000Z-{i:08x}"
                owner.mkdir(parents=True)
                req = device.smoke_request(
                    type("Journal", (), {"dry_run": False, "root": owner})(),
                    None,
                    "test",
                    "test.app",
                )
                attempts.append(req["attempts"])
                for policy, run_id in req["attempts"].items():
                    status = int((i == 1) == (policy == "default"))
                    termination = device.app_termination(
                        f"The app terminated with the exit code {status}."
                    )
                    device.save_record(
                        owner / f"launch-{policy}.json",
                        dict(
                            request_id=owner.name,
                            attempt=run_id,
                            termination=termination,
                            devicectl_exit=status,
                        ),
                    )
                    report = dict(passed_report(), policy=policy, run_id=run_id)
                    if status:
                        report.update(completed=False, progress={"phase": "failed"})
                    device.save_record(root / (run_id + ".json"), report)

            # Exercise the actual standalone collect command, replacing only the device file copy.
            command = """
import sys, shutil
from pathlib import Path
sys.path.insert(0, sys.argv.pop(1))
import ios_device as dev
dev.ROOT = Path(sys.argv.pop(1))
run_id = sys.argv[-1]
def copy_report(self, label, command, **kwargs):
    shutil.copy(dev.ROOT/(run_id+'.json'), command[command.index('--destination')+1])
dev.Journal.call = copy_report
raise SystemExit(dev.main())
"""

            def recover(run_id):
                return subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        "-c",
                        command,
                        str(ROOT / "scripts"),
                        str(root),
                        "collect",
                        "--device",
                        "test",
                        "--bundle-id",
                        "test.app",
                        "--run-id",
                        run_id,
                    ],
                    capture_output=True,
                    text=True,
                ).returncode

            a, b = attempts
            self.assertEqual(recover(a["cpu_only"]), 2)
            self.assertEqual(recover(b["default"]), 2)
            self.assertEqual(recover(a["default"]), 1)
            self.assertEqual(recover(b["cpu_only"]), 1)
            # Even a valid PASS from smoke B cannot complete smoke A.
            (root / (a["cpu_only"] + ".json")).write_bytes(
                (root / (b["default"] + ".json")).read_bytes()
            )
            self.assertEqual(recover(a["cpu_only"]), 2)

            owner = base / "20261206T000000Z-00000002"
            launch = owner / "launch-default.json"
            record = json.loads(launch.read_text())
            record["devicectl_exit"] = 1
            device.save_record(launch, record)
            self.assertEqual(recover(b["default"]), 2)
            record["termination"] = device.app_termination(
                "App terminated due to signal 9."
            )
            self.assertEqual(record["termination"], {"signal": 9})
            device.save_record(launch, record)
            self.assertEqual(recover(b["default"]), 2)
            launch.unlink()
            self.assertEqual(recover(b["default"]), 2)

    def test_smoke_checks_second_policy_after_first_failure(self):
        seen = []

        def run(policy):
            seen.append(policy)
            if policy == "cpu_only":
                raise RuntimeError("CPU reference mismatch")

        with patch("builtins.print"):
            failures = device.run_policy_set(["cpu_only", "default"], run)
        self.assertEqual(seen, ["cpu_only", "default"])
        self.assertEqual(
            failures, [{"policy": "cpu_only", "error": "CPU reference mismatch"}]
        )

    def test_cpu_reference_failure_prevents_overall_acceptance(self):
        report = passed_report()
        report["ort_cpu_reference"] = "failed"
        with self.assertRaisesRegex(RuntimeError, "ort_cpu_reference"):
            device.validate_report(report, "run_1")

    def test_signed_app_without_optional_memory_entitlement_is_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            app = Path(directory)
            (app / "Info.plist").write_bytes(
                plistlib.dumps({"CFBundleIdentifier": device.DEFAULT_BUNDLE})
            )
            (app / "embedded.mobileprovision").write_bytes(b"example-profile")
            responses = [
                subprocess.CompletedProcess([], 0),
                subprocess.CompletedProcess(
                    [], 0, stdout="", stderr="TeamIdentifier=TEAMID0000\n"
                ),
            ]
            with patch.object(device.subprocess, "run", side_effect=responses) as run:
                self.assertEqual(
                    device.check_signed_app(app, device.DEFAULT_BUNDLE, "TEAMID0000"),
                    device.DEFAULT_BUNDLE,
                )
                self.assertEqual(run.call_count, 2)

    def test_launch_failure_is_not_hidden_by_missing_report(self):
        failure = subprocess.CalledProcessError(
            1, ["devicectl"], output="App terminated due to signal 9."
        )

        def launch():
            raise failure

        def collect():
            raise RuntimeError("report.json missing")

        with self.assertRaisesRegex(RuntimeError, "signal 9") as caught:
            device.launch_and_collect(launch, collect)
        self.assertIn("report.json missing", str(caught.exception))
        self.assertIs(caught.exception.__cause__, failure)

    def test_incomplete_progress_report_is_never_a_pass(self):
        report = passed_report()
        report.update(
            completed=False,
            ort_ep="running",
            progress={
                "phase": "cpu_reference_session_create",
                "physical_footprint_bytes": 1234,
            },
        )

        with self.assertRaisesRegex(RuntimeError, "cpu_reference_session_create"):
            device.validate_report(report, "run_1")

    def test_launch_failure_remains_failure_after_a_valid_collection(self):
        failure = subprocess.CalledProcessError(1, ["devicectl"])

        def launch():
            raise failure

        with self.assertRaises(subprocess.CalledProcessError):
            device.launch_and_collect(launch, lambda: None)

    def test_custom_suite_requires_identity_and_execution_counters(self):
        suite = {
            "validation_id": "vit-test",
            "model_sha256": "example-digest",
            "models": [
                {
                    "name": "vit_tiny",
                    "direct": True,
                    "expected_partitions": 1,
                    "runs": [{}, {}, {}],
                }
            ],
        }
        report = passed_report()
        report.update(
            validation_id="vit-test",
            model_sha256="example-digest",
            cases=[
                {
                    "stage": "coreai_direct",
                    "model": "vit_tiny",
                    "passed": True,
                    "runs": 3,
                },
                {
                    "stage": "ort_ep",
                    "model": "vit_tiny",
                    "passed": True,
                    "partitions": 1,
                    "coreai_runs": 3,
                },
            ],
        )

        device.validate_report(report, "run_1", suite=suite)
        for key in ("validation_id", "model_sha256"):
            bad = copy.deepcopy(report)
            bad[key] = "other"
            with self.assertRaises(RuntimeError):
                device.validate_report(bad, "run_1", suite=suite)

        for key, value in (("partitions", 0), ("coreai_runs", 0), ("coreai_runs", 2)):
            bad = copy.deepcopy(report)
            bad["cases"][1][key] = value
            with self.assertRaises(RuntimeError):
                device.validate_report(bad, "run_1", suite=suite)
        with self.assertRaises(RuntimeError):
            device.validate_report(report, "run_1")

    def test_pipeline_report_requires_all_stage_runs(self):
        suite = {
            "validation_id": "pipeline-test",
            "model_sha256": "example-digest",
            "models": [
                {
                    "name": "encoder",
                    "direct": True,
                    "expected_partitions": 2,
                    "runs": [{}, {}, {}],
                    "pipeline": [{}, {}],
                }
            ],
        }
        report = passed_report()
        report.update(
            validation_id="pipeline-test",
            model_sha256="example-digest",
            cases=[
                {
                    "stage": "coreai_direct",
                    "model": "encoder",
                    "passed": True,
                    "runs": 3,
                    "stage_count": 2,
                    "stage_runs": 6,
                },
                {
                    "stage": "ort_ep",
                    "model": "encoder",
                    "passed": True,
                    "partitions": 2,
                    "coreai_runs": 6,
                },
            ],
        )

        device.validate_report(report, "run_1", suite=suite)
        for key, value in (("stage_count", 1), ("stage_runs", 3)):
            bad = copy.deepcopy(report)
            bad["cases"][0][key] = value
            with self.assertRaises(RuntimeError):
                device.validate_report(bad, "run_1", suite=suite)

    def test_accepts_all_nine_cases(self):
        device.validate_report(passed_report(), "run_1", "cpu_only")

    def test_rejects_stale_report_or_wrong_policy(self):
        for run_id, policy in (("other_run", "cpu_only"), ("run_1", "default")):
            with self.assertRaises(RuntimeError):
                device.validate_report(passed_report(), run_id, policy)

    def test_direct_only_is_not_an_ep_pass(self):
        report = passed_report()
        report["ort_ep"] = "not_included"
        report["cases"] = report["cases"][:3]
        with self.assertRaises(RuntimeError):
            device.validate_report(report, "run_1")

    def test_duplicate_case_cannot_replace_missing_model(self):
        report = passed_report()
        report["cases"][-1] = copy.deepcopy(report["cases"][-2])
        with self.assertRaises(RuntimeError):
            device.validate_report(report, "run_1")

    def test_failed_case_overrides_summary_pass(self):
        report = passed_report()
        report["cases"][0]["passed"] = False
        with self.assertRaises(RuntimeError):
            device.validate_report(report, "run_1")

    def test_run_id_cannot_escape_report_directory(self):
        for value in ("../other", "/tmp/file", "x/y", "", "a" * 101, "x\ny"):
            with self.assertRaises(ValueError):
                device.validate_run_id(value)

    def test_rejects_ad_hoc_signed_app_before_install(self):
        with tempfile.TemporaryDirectory() as path:
            app = Path(path)
            with (app / "Info.plist").open("wb") as file:
                plistlib.dump({"CFBundleIdentifier": device.DEFAULT_BUNDLE}, file)
            results = [
                subprocess.CompletedProcess([], 0),
                subprocess.CompletedProcess(
                    [], 0, stdout="", stderr="Signature=adhoc\nTeamIdentifier=not set\n"
                ),
            ]
            with patch.object(device.subprocess, "run", side_effect=results):
                with self.assertRaisesRegex(RuntimeError, "not signed"):
                    device.check_signed_app(app, device.DEFAULT_BUNDLE)

    def test_refuses_unrelated_bundle_before_codesign(self):
        with tempfile.TemporaryDirectory() as path:
            app = Path(path)
            with (app / "Info.plist").open("wb") as file:
                plistlib.dump({"CFBundleIdentifier": "example.other.app"}, file)
            with patch.object(device.subprocess, "run") as run:
                with self.assertRaisesRegex(RuntimeError, "bundle identifier"):
                    device.check_signed_app(app, device.DEFAULT_BUNDLE)
                run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
