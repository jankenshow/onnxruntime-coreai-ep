"""Verify fixture mirroring uses Xcode's actual platform-specific product."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "ios_build", ROOT / "scripts/build_onnxruntime_ios.py"
)
build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build)


class FixturePackaging(unittest.TestCase):
    def test_memory_entitlement_is_explicit_and_default_build_clears_it(self):
        for enabled in [False, True]:
            with self.subTest(enabled=enabled), patch.object(build, "run") as run:
                build.build_validation_app(
                    Path("onnxruntime.framework"),
                    jobs=1,
                    dry_run=True,
                    fixtures=Path("fixtures"),
                    increased_memory_limit=enabled,
                )
                configure = run.call_args_list[0].args[0]
                self.assertIn(
                    "-DCOREAI_IOS_INCREASED_MEMORY_LIMIT="
                    + ("ON" if enabled else "OFF"),
                    configure,
                )

    def test_mirrors_actual_product_and_removes_stale_models(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source = root / "fixtures with spaces"
            source.mkdir()
            (source / "suite.json").write_text(
                json.dumps({"validation_id": "sam3-test"})
            )
            (source / "weights.bin").write_bytes(b"example-weights")

            products = root / "products/Release-iphoneos"
            products.mkdir(parents=True)
            app = products / "coreai_ios_validation.app"
            (app / "fixtures").mkdir(parents=True)
            (app / "fixtures/stale.onnx").write_bytes(b"old-model")
            env = dict(
                os.environ,
                TARGET_BUILD_DIR=str(products),
                UNLOCALIZED_RESOURCES_FOLDER_PATH=app.name,
            )

            result = subprocess.run(
                [
                    "cmake",
                    f"-DFIXTURE_SOURCE={source}",
                    "-P",
                    str(ROOT / "examples/ios/CopyFixtures.cmake"),
                ],
                env=env,
                capture_output=True,
                text=True,
            )

            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertFalse((app / "fixtures/stale.onnx").exists())
            build.validate_fixture_bundle(source, app)
            self.assertFalse(
                (root / "products/Release/coreai_ios_validation.app").exists()
            )

    def test_rejects_wrong_suite_or_missing_weights(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source = root / "source"
            app = root / "app"
            source.mkdir()
            (app / "fixtures").mkdir(parents=True)
            (source / "suite.json").write_text('{"validation_id":"sam3"}')
            (source / "weights.bin").write_bytes(b"weights")
            (app / "fixtures/suite.json").write_text('{"validation_id":"vit"}')
            with self.assertRaisesRegex(RuntimeError, "requested fixture suite"):
                build.validate_fixture_bundle(source, app)
            (app / "fixtures/suite.json").write_bytes(
                (source / "suite.json").read_bytes()
            )
            with self.assertRaisesRegex(RuntimeError, "file set"):
                build.validate_fixture_bundle(source, app)


if __name__ == "__main__":
    unittest.main()
