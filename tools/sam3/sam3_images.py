"""Host-only, reproducible SAM3 RGB preprocessing and public photo corpus."""
import hashlib
import json
from pathlib import Path
import urllib.request

CORPUS = [
    dict(
        file="astronaut.png",
        sha256="88431cd9653ccd539741b555fb0a46b61558b301d4110412b5bc28b5e3ea6cb5",
        credit="NASA / Eileen Collins",
        license="public domain",
    ),
    dict(
        file="chelsea.png",
        sha256="596aa1e7cb875eb79f437e310381d26b338a81c2da23439704a73c4651e8c4bb",
        credit="Stefan van der Walt",
        license="CC0",
    ),
    dict(
        file="coffee.png",
        sha256="cc02f8ca188b167c775a7101b5d767d1e71792cf762c33d6fa15a4599b5a8de7",
        credit="Rachel Michetti",
        license="CC0",
    ),
]
for _entry in CORPUS:
    _entry["url"] = (
        "https://raw.githubusercontent.com/scikit-image/scikit-image/v0.25.2/skimage/data/"
        + _entry["file"]
    )

RECIPE = dict(
    version="sam3-rgb8-torchvision-v1",
    exif="transpose before RGB conversion",
    color="Pillow convert RGB; alpha discarded; no ICC transform",
    resize=dict(
        height=1008,
        width=1008,
        interpolation="bilinear",
        antialias=True,
        input_dtype="uint8",
        aspect_ratio="stretch; no padding or crop",
    ),
    normalize="(float32(resized_uint8) - 127.5) / 127.5",
    output=dict(shape=[1, 3, 1008, 1008], dtype="float32", layout="NCHW"),
)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def corpus(directory, download=False):
    directory = Path(directory)
    if download:
        directory.mkdir(parents=True, exist_ok=True)
    for entry in CORPUS:
        path = directory / entry["file"]
        if not path.exists() and download:
            temporary = path.with_suffix(".download")
            try:
                with urllib.request.urlopen(
                    entry["url"], timeout=120
                ) as source, temporary.open("wb") as target:
                    import shutil

                    shutil.copyfileobj(source, target)
                if digest(temporary) != entry["sha256"]:
                    raise ValueError(
                        "Photo download checksum mismatch: " + entry["file"]
                    )
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        if not path.is_file() or digest(path) != entry["sha256"]:
            raise ValueError("Missing or changed corpus image: " + entry["file"])
    return [dict(entry) for entry in CORPUS]


def preprocess(image):
    """Return project tensor and canonical RGB image used for official cross-check."""
    import torch
    from PIL import ImageOps
    from torchvision.transforms import functional as tv
    from torchvision.transforms import InterpolationMode

    rgb = ImageOps.exif_transpose(image).convert("RGB")
    resized = tv.resize(
        tv.pil_to_tensor(rgb),
        [1008, 1008],
        interpolation=InterpolationMode.BILINEAR,
        antialias=True,
    )

    tensor = (resized.to(torch.float32) - 127.5) / 127.5
    return tensor.unsqueeze(0).contiguous(), rgb


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download missing pinned photos; existing files are verified",
    )

    args = parser.parse_args()
    entries = corpus(args.output, args.download)
    (args.output / "corpus.json").write_text(
        json.dumps(dict(images=entries, preprocessing=RECIPE), indent=2) + "\n"
    )
    print("PASS: verified", len(entries), "photos")


if __name__ == "__main__":
    main()
