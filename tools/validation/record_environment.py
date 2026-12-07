"""Record local SDK/binary provenance without installing or modifying dependencies."""
from pathlib import Path
import argparse
import hashlib
import json
import platform
import subprocess


def run(*command):
    return subprocess.check_output(command, text=True).strip()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ort-root", type=Path, required=True)
    parser.add_argument(
        "--reference-python",
        type=Path,
        default=Path(__file__).resolve().parents[2]
        / "reference/python/.venv/bin/python",
    )
    parser.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()
    ort = args.ort_root.absolute()
    sdk = Path(run("xcrun", "--show-sdk-path"))
    files = {}
    for name in (
        "onnxruntime_c_api.h",
        "onnxruntime_ep_c_api.h",
        "onnxruntime_cxx_api.h",
        "onnxruntime_cxx_inline.h",
    ):
        files[f"onnxruntime/include/{name}"] = digest(
            ort / "include/onnxruntime" / name
        )
    files["onnxruntime/lib/libonnxruntime.1.27.0.dylib"] = digest(
        ort / "lib/libonnxruntime.1.27.0.dylib"
    )
    for name in ("CoreAIAsset", "CoreAICompiler", "CoreAIDelegates", "CoreAIRuntime"):
        interface = (
            sdk
            / f"System/Library/SubFrameworks/{name}.framework/Modules/{name}.swiftmodule/arm64e-apple-macos.swiftinterface"
        )
        files[f"macos-sdk/{name}.swiftinterface"] = digest(interface)

    reference = json.loads(
        run(
            str(args.reference_python.absolute()),
            "-c",
            """
import hashlib, json, pathlib, platform
from importlib.metadata import distribution
package = distribution('coreai-core')
files = {}
for item in package.files:
    name = str(item)
    if name.endswith(('authoring/asset.py', '_mlir.cpython-312-darwin.so', 'licenses/LICENSE')):
        files[name] = hashlib.sha256(pathlib.Path(package.locate_file(item)).read_bytes()).hexdigest()
print(json.dumps({'python': platform.python_version(), 'coreai-core': package.version,
                  'numpy': distribution('numpy').version, 'sha256': files}))
""",
        )
    )

    output = {
        "purpose": "P0/PoC provenance; no native artifact writer or inference success implied",
        "macos": run("sw_vers", "-productVersion"),
        "os_build": run("sw_vers", "-buildVersion"),
        "architecture": platform.machine(),
        "xcode": run("xcodebuild", "-version"),
        "swift": run("xcrun", "swift", "--version"),
        "sdk_version": run("xcrun", "--show-sdk-version"),
        "ort_version": "1.27.0",
        "ort_api_version": 27,
        "ort_source_commit": None,
        "ort_source_commit_note": "installed Homebrew binary; source checkout/commit not available",
        "native_sha256": files,
        "reference": reference,
    }
    args.output.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
