"""Local checkout preservation and transactional packaging checks; no network/build."""
import importlib.util
from pathlib import Path
import plistlib
import subprocess
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "ort_ios_build", ROOT / "scripts/build_onnxruntime_ios.py"
)
build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build)


class BuildScriptContracts(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.source = self.root / "source"
        self.source.mkdir()

        self.patches = patch.multiple(
            build,
            ROOT=self.root,
            SOURCE=self.source,
            OUTPUT=self.root / "output",
            XCFRAMEWORK=self.root / "output/onnxruntime.xcframework",
        )
        self.patches.start()
        self.addCleanup(self.patches.stop)

    def git(self, *args):
        return subprocess.check_output(
            ["git", "-C", str(self.source), *args], text=True, stderr=subprocess.PIPE
        ).strip()

    def checkout(self):
        self.git("init", "-q")
        self.git("remote", "add", "origin", build.REPOSITORY)
        self.git("config", "user.name", "Build Script Test")
        self.git("config", "user.email", "build-test@example.invalid")
        self.git("config", "commit.gpgsign", "false")

        header = self.source / "include/onnxruntime/core/session/onnxruntime_c_api.h"
        header.parent.mkdir(parents=True)
        header.write_text("#define ORT_API_VERSION 25\n")
        (self.source / "VERSION_NUMBER").write_text("1.25.1\n")
        driver = self.source / "tools/ci_build/build.py"
        driver.parent.mkdir(parents=True)
        driver.write_text("# Test fixture only, not an ORT build.\n")

        self.git("add", ".")
        self.git("commit", "-qm", "Fixture")
        self.git("tag", "v1.25.1")
        return self.git("rev-parse", "HEAD")

    def test_clean_pinned_checkout_is_reused(self):
        expected = self.checkout()
        self.assertEqual(build.prepare_source(), expected)

    def test_dirty_checkout_is_preserved(self):
        expected = self.checkout()
        version = self.source / "VERSION_NUMBER"
        version.write_text("local work\n")
        with self.assertRaisesRegex(RuntimeError, "local changes"):
            build.prepare_source()
        self.assertEqual(version.read_text(), "local work\n")
        self.assertEqual(self.git("rev-parse", "HEAD"), expected)

    def test_other_commit_is_not_reset(self):
        self.checkout()
        (self.source / "note.txt").write_text("Preserve this commit.\n")
        self.git("add", ".")
        self.git("commit", "-qm", "Local commit")
        expected = self.git("rev-parse", "HEAD")
        with self.assertRaisesRegex(RuntimeError, "not v1.25.1"):
            build.prepare_source()
        self.assertEqual(self.git("rev-parse", "HEAD"), expected)

    def test_failed_package_preserves_previous_artifact(self):
        build.XCFRAMEWORK.mkdir(parents=True)
        previous = build.XCFRAMEWORK / "keep.txt"
        previous.write_text("previous package\n")

        def create_package(command, **kwargs):
            package = Path(command[-1])
            package.mkdir()
            with (package / "Info.plist").open("wb") as file:
                plistlib.dump(
                    {
                        "AvailableLibraries": [
                            {
                                "SupportedPlatform": "ios",
                                "SupportedArchitectures": ["arm64"],
                                "LibraryIdentifier": "ios-arm64",
                                "LibraryPath": "onnxruntime.framework",
                            }
                        ]
                    },
                    file,
                )

        with patch.object(build, "run", side_effect=create_package), patch.object(
            build, "validate_framework", side_effect=RuntimeError("invalid new binary")
        ):
            with self.assertRaisesRegex(RuntimeError, "invalid new binary"):
                build.package_framework()
        self.assertEqual(previous.read_text(), "previous package\n")

    def test_device_selection_skips_arm64_simulator(self):
        with (self.root / "Info.plist").open("wb") as file:
            plistlib.dump(
                {
                    "AvailableLibraries": [
                        {
                            "SupportedPlatform": "ios",
                            "SupportedPlatformVariant": "simulator",
                            "SupportedArchitectures": ["arm64"],
                            "LibraryIdentifier": "ios-arm64-simulator",
                            "LibraryPath": "onnxruntime.framework",
                        },
                        {
                            "SupportedPlatform": "ios",
                            "SupportedArchitectures": ["arm64"],
                            "LibraryIdentifier": "ios-arm64",
                            "LibraryPath": "onnxruntime.framework",
                        },
                    ]
                },
                file,
            )

        self.assertEqual(
            build.device_slice(self.root), Path("ios-arm64/onnxruntime.framework")
        )

    def test_xcframework_path_cannot_escape_package(self):
        with (self.root / "Info.plist").open("wb") as file:
            plistlib.dump(
                {
                    "AvailableLibraries": [
                        {
                            "SupportedPlatform": "ios",
                            "SupportedArchitectures": ["arm64"],
                            "LibraryIdentifier": "../outside",
                            "LibraryPath": "onnxruntime.framework",
                        },
                    ]
                },
                file,
            )

        with self.assertRaisesRegex(RuntimeError, "Invalid XCFramework"):
            build.device_slice(self.root)


if __name__ == "__main__":
    unittest.main()
