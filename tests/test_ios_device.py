"""Host-side signing guards and collected-report acceptance; no device required."""
import copy
import importlib.util
from pathlib import Path
import plistlib
import subprocess
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ios_device", ROOT / "scripts/ios_device.py")
device = importlib.util.module_from_spec(spec)
spec.loader.exec_module(device)


def passed_report():
    cases = [{"stage": "coreai_direct", "model": name, "passed": True} for name in ("add", "matmul", "relu")]
    cases += [{"stage": "ort_ep", "model": name, "passed": True}
              for name in ("add", "matmul", "relu", "mlp", "mixed", "unsupported")]
    return {"run_id": "run_1", "policy": "cpu_only", "completed": True,
            "coreai_direct": "passed", "ort_ep": "passed", "cases": cases}


class DeviceContracts(unittest.TestCase):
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
            results = [subprocess.CompletedProcess([], 0),
                       subprocess.CompletedProcess([], 0, stdout="", stderr="Signature=adhoc\nTeamIdentifier=not set\n")]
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
