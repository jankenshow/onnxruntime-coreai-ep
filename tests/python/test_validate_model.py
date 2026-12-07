"""Validation failures must preserve both policies and diagnostic evidence."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools import validate_model


class ValidationReports(unittest.TestCase):
    def exercise(self, arguments, codes):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        fixtures = root / "fixtures"
        fixtures.mkdir()
        (fixtures / "suite.json").write_text(
            json.dumps({"validation_id": "numerical-diagnostic-test"})
        )

        output = root / "results"
        commands = []

        def run(command, **kwargs):
            commands.append(command)
            return SimpleNamespace(returncode=codes[len(commands) - 1])

        argv = [
            "validate_model.py",
            "--fixtures",
            str(fixtures),
            "--output",
            str(output),
            *arguments,
        ]
        with patch.object(sys, "argv", argv), patch.object(
            validate_model, "runtime_environment", return_value={}
        ), patch.object(
            validate_model.subprocess, "run", side_effect=run
        ), contextlib.redirect_stdout(
            io.StringIO()
        ):
            if any(codes):
                with self.assertRaisesRegex(RuntimeError, "failed"):
                    validate_model.main()
            else:
                validate_model.main()
        return commands, json.loads((output / "summary.json").read_text())

    def test_failed_first_policy_keeps_second_policy_and_saved_outputs(self):
        commands, report = self.exercise(["--save-tensors"], [1, 0])
        self.assertEqual([cmd[3] for cmd in commands], ["cpu_only", "default"])
        self.assertTrue(all(cmd[-1] == "--save-tensors" for cmd in commands))
        self.assertEqual([case["passed"] for case in report["cases"]], [False, True])
        self.assertFalse(report["completed"])
        self.assertEqual(report["runtime_inference"], "failed")

    def test_reference_only_is_separate_from_runtime_acceptance(self):
        commands, report = self.exercise(["--reference-only"], [0])
        self.assertEqual(len(commands), 1)
        self.assertEqual(commands[0][3], "cpu_reference")
        self.assertTrue(report["completed"])
        self.assertEqual(report["runtime_inference"], "reference_only_passed")

    def test_low_memory_mode_is_forwarded(self):
        commands, report = self.exercise(["--policy", "cpu_only", "--low-memory"], [0])
        self.assertEqual(commands[0][-1], "--low-memory")
        self.assertTrue(report["completed"])


if __name__ == "__main__":
    unittest.main()
