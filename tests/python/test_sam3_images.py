"""Image contract tests; no checkpoint or Core AI inference required."""
from pathlib import Path
import json
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.sam3.sam3_images import corpus, preprocess
from tools.sam3.prepare_sam3_images import asset_digest, relative_file
from tools.sam3.cpu_fixture import prepare
from tools.sam3.sam3_reference import NAMES

try:
    import torch
    from PIL import Image
    from transformers.models.sam3.image_processing_sam3 import Sam3ImageProcessor
except ImportError:
    torch = None


class CorpusIntegrity(unittest.TestCase):
    def test_cpu_fixture_uses_onnx_order_external_weights_and_only_supplied_inputs(
        self,
    ):
        import numpy as np
        import onnx
        from onnx import helper as h

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model = root / "vision.onnx"
            names = list(reversed(NAMES))

            def info(name):
                return h.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [1])

            w = onnx.numpy_helper.from_array(np.array([1.0], dtype=np.float32), "w")
            graph = h.make_graph(
                [h.make_node("Add", ["pixel_values", "w"], [n]) for n in names],
                "vision",
                [info("pixel_values")],
                [info(n) for n in names],
                [w],
            )
            onnx.save_model(
                h.make_model(graph),
                model,
                save_as_external_data=True,
                location="vision.weights",
                size_threshold=0,
            )

            input_file = root / "photo.bin"
            input_file.write_bytes(b"")
            fixture = root / "fixture"
            with self.assertRaisesRegex(ValueError, "FP32 input size"):
                prepare(model, [input_file], fixture)
            self.assertFalse(fixture.exists())

            input_file.write_bytes(struct.pack("<f", 2.0))
            prepare(model, [input_file], fixture)
            suite = json.loads((fixture / "suite.json").read_text())
            self.assertEqual(suite["purpose"], "cpu_baseline")
            (entry,) = suite["models"]
            self.assertNotIn("catalog", entry)
            (run,) = entry["runs"]
            self.assertEqual([t["name"] for t in run["outputs"]], names)
            self.assertEqual(
                (fixture / run["inputs"][0]["data_file"]).read_bytes(),
                input_file.read_bytes(),
            )

            weights = fixture / "models/vision.weights"
            self.assertEqual(
                weights.read_bytes(), (root / "vision.weights").read_bytes()
            )

    def test_rejects_corruption_without_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "astronaut.png").write_bytes(b"changed image")
            with self.assertRaisesRegex(ValueError, "changed corpus image"):
                corpus(root)

    def test_download_checksum_failure_leaves_no_image(self):
        import io

        with tempfile.TemporaryDirectory() as tmp, patch(
            "urllib.request.urlopen", return_value=io.BytesIO(b"wrong download")
        ):
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "download checksum mismatch"):
                corpus(root, download=True)
            self.assertEqual(list(root.iterdir()), [])

    def test_asset_directory_digest_and_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "main.mlirb").write_bytes(b"bytecode")
            original = asset_digest(root)
            (root / "weights.bin").write_bytes(b"weights")
            self.assertNotEqual(original, asset_digest(root))
            (root / "outside").symlink_to(root / "main.mlirb")
            with self.assertRaisesRegex(ValueError, "symlinks"):
                asset_digest(root)

    def test_resource_cannot_escape_fixture(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "outside fixture"):
                relative_file(Path(tmp), "../outside.bin")


@unittest.skipIf(
    torch is None, "Use the reference/sam3 environment for preprocessing tests"
)
class Preprocessing(unittest.TestCase):
    def test_known_rgb_values_and_layout(self):
        image = Image.new("RGB", (3, 7), (0, 128, 255))
        tensor, _ = preprocess(image)
        self.assertEqual(tuple(tensor.shape), (1, 3, 1008, 1008))
        self.assertEqual(tensor.dtype, torch.float32)
        expected = torch.tensor([-1.0, 0.5 / 127.5, 1.0], dtype=torch.float32)
        torch.testing.assert_close(tensor[0, :, 0, 0], expected, atol=0, rtol=0)
        torch.testing.assert_close(
            tensor[0], expected[:, None, None].expand_as(tensor[0]), atol=0, rtol=0
        )

    def test_portrait_landscape_and_gray_match_official(self):
        import numpy as np

        processor = Sam3ImageProcessor()
        for size in [(37, 23), (23, 37), (1041, 17)]:
            array = np.random.default_rng(42).integers(
                0, 256, (*size, 3), dtype=np.uint8
            )
            for image in (Image.fromarray(array), Image.fromarray(array[:, :, 0])):
                with self.subTest(size=size, mode=image.mode):
                    tensor, rgb = preprocess(image)
                    official = processor(images=rgb, return_tensors="pt")[
                        "pixel_values"
                    ]
                    torch.testing.assert_close(tensor, official, atol=0, rtol=0)

    def test_exif_orientation_and_alpha_policy(self):
        image = Image.new("RGBA", (3, 5), (7, 19, 83, 0))
        image.getexif()[274] = 6  # Rotate 90 degrees clockwise.
        tensor, rgb = preprocess(image)
        self.assertEqual(rgb.size, (5, 3))
        self.assertEqual(rgb.getpixel((0, 0)), (7, 19, 83))
        official = Sam3ImageProcessor()(images=rgb, return_tensors="pt")["pixel_values"]
        torch.testing.assert_close(tensor, official, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
