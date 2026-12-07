#!/usr/bin/env python3
"""Build ONNX Runtime v1.25.1 for iOS, or import an existing XCFramework.

Run from any directory with the repository's uv environment:
  uv run python scripts/build_onnxruntime_ios.py --with-validation-app
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import plistlib
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = "https://github.com/microsoft/onnxruntime.git"
TAG = "v1.25.1"
API_VERSION = 25
SOURCE = ROOT / "third_packages/onnxruntime"
OUTPUT = ROOT / "third_packages/onnxruntime-ios"
BUILD = OUTPUT / "build"
FRAMEWORK = BUILD / "Release/Release-iphoneos/onnxruntime.framework"
XCFRAMEWORK = OUTPUT / "onnxruntime.xcframework"


def relative(value):
    return (
        "." if str(value) == str(ROOT) else str(value).replace(str(ROOT) + os.sep, "")
    )


def run(command, *, capture=False, dry_run=False, environment=None):
    command = [str(value) for value in command]
    print("+ " + shlex.join([relative(value) for value in command]), flush=True)
    if dry_run:
        return ""
    result = subprocess.run(
        command,
        cwd=ROOT,
        env=environment,
        text=True,
        check=True,
        stdout=subprocess.PIPE if capture else None,
    )
    return result.stdout.strip() if capture else ""


def prepare_source(*, dry_run=False):
    if dry_run or not SOURCE.exists():
        run(
            [
                "git",
                "clone",
                "--branch",
                TAG,
                "--depth",
                "1",
                "--recurse-submodules",
                "--shallow-submodules",
                REPOSITORY,
                SOURCE,
            ],
            dry_run=dry_run,
        )
    if dry_run:
        return "not_resolved_in_dry_run"

    top = Path(
        run(["git", "-C", SOURCE, "rev-parse", "--show-toplevel"], capture=True)
    ).resolve()
    if top != SOURCE.resolve():
        raise RuntimeError(
            "third_packages/onnxruntime must be a separate ONNX Runtime checkout"
        )
    origin = run(
        ["git", "-C", SOURCE, "config", "--get", "remote.origin.url"], capture=True
    )
    if origin not in (
        REPOSITORY,
        REPOSITORY.removesuffix(".git"),
        "git@github.com:microsoft/onnxruntime.git",
        "ssh://git@github.com/microsoft/onnxruntime.git",
    ):
        raise RuntimeError(
            "Existing checkout does not point to the official microsoft/onnxruntime repository"
        )

    if run(
        ["git", "-C", SOURCE, "status", "--porcelain", "--untracked-files=normal"],
        capture=True,
    ):
        raise RuntimeError(
            "Existing ONNX Runtime checkout has local changes; preserve or resolve them before rebuilding"
        )
    expected = run(
        ["git", "-C", SOURCE, "rev-parse", f"{TAG}^{{commit}}"], capture=True
    )
    actual = run(["git", "-C", SOURCE, "rev-parse", "HEAD"], capture=True)
    if actual != expected:
        raise RuntimeError(
            f"Existing checkout is not {TAG}; it will not be reset automatically"
        )

    run(["git", "-C", SOURCE, "submodule", "sync", "--recursive"])
    run(
        [
            "git",
            "-C",
            SOURCE,
            "submodule",
            "update",
            "--init",
            "--recursive",
            "--depth",
            "1",
        ]
    )

    if (SOURCE / "VERSION_NUMBER").read_text().strip() != TAG.removeprefix("v"):
        raise RuntimeError(f"ONNX Runtime source version does not match {TAG}")
    header = SOURCE / "include/onnxruntime/core/session/onnxruntime_c_api.h"
    if not re.search(
        rf"^#define ORT_API_VERSION {API_VERSION}\s*$", header.read_text(), re.MULTILINE
    ):
        raise RuntimeError(f"ONNX Runtime source does not provide C API {API_VERSION}")
    if not (SOURCE / "tools/ci_build/build.py").is_file():
        raise RuntimeError("Upstream tools/ci_build/build.py is missing")
    return actual


def ort_command(jobs):
    return [
        sys.executable,
        SOURCE / "tools/ci_build/build.py",
        "--config",
        "Release",
        "--update",
        "--build",
        "--parallel",
        str(jobs),
        "--ios",
        "--use_xcode",
        "--apple_sysroot",
        "iphoneos",
        "--osx_arch",
        "arm64",
        "--apple_deploy_target",
        "27.0",
        "--build_dir",
        BUILD,
        "--build_shared_lib",
        "--build_apple_framework",
        "--skip_tests",
        "--no_kleidiai",
        "--cmake_extra_defines",
        "CMAKE_XCODE_ATTRIBUTE_CODE_SIGNING_ALLOWED=NO",
        "onnxruntime_BUILD_UNIT_TESTS=OFF",
        "onnxruntime_MINIMAL_BUILD=OFF",
        "onnxruntime_EXTENDED_MINIMAL_BUILD=OFF",
    ]


def validate_framework(framework, *, exact_minimum=True):
    binary = framework / "onnxruntime"
    if not binary.is_file():
        raise RuntimeError(f"Upstream build did not produce {relative(binary)}")

    run(["xcrun", "lipo", "-verify_arch", "arm64", binary])
    build_version = run(["xcrun", "vtool", "-show-build", binary], capture=True)
    minimum = re.search(r"minos ([\d.]+)", build_version)
    if not re.search(r"platform IOS\s", build_version) or not minimum:
        raise RuntimeError("Expected an iOS device binary")
    parts = [int(part) for part in minimum[1].split(".")]
    version = tuple((parts + [0, 0])[:3])
    if (exact_minimum and version != (27, 0, 0)) or (
        not exact_minimum and version > (27, 0, 0)
    ):
        raise RuntimeError(
            "ORT framework's minimum OS is incompatible with the iOS 27.0 validation target"
        )

    with (framework / "Info.plist").open("rb") as file:
        bundle_version = plistlib.load(file).get("CFBundleShortVersionString")
    if bundle_version != TAG.removeprefix("v"):
        raise RuntimeError(f"Expected ONNX Runtime {TAG}; found {bundle_version}")
    header = framework / "Headers/onnxruntime_c_api.h"
    if not re.search(
        rf"^#define ORT_API_VERSION {API_VERSION}\s*$", header.read_text(), re.MULTILINE
    ):
        raise RuntimeError("Framework headers do not match the expected ORT API")

    kind = run(["file", "-b", binary], capture=True)
    if "dynamically linked shared library" not in kind:
        raise RuntimeError("Expected the requested dynamic ONNX Runtime framework")
    symbols = run(["xcrun", "nm", "-gU", binary], capture=True)
    if not re.search(r"\b_OrtGetApiBase\s*$", symbols, re.MULTILINE):
        raise RuntimeError("ONNX Runtime framework does not export OrtGetApiBase")
    dependencies = run(["otool", "-L", binary], capture=True).splitlines()[1:]
    if any("/opt/homebrew" in line or "/Users/" in line for line in dependencies):
        raise RuntimeError("iOS framework links to host libraries")
    return {
        "version": bundle_version,
        "api_version": API_VERSION,
        "platform": "IOS",
        "architecture": "arm64",
        "minimum_os": minimum[1],
        "kind": "dynamic_framework",
        "sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "dependencies": dependencies,
    }


def package_framework(*, dry_run=False):
    if dry_run:
        run(
            [
                "xcodebuild",
                "-create-xcframework",
                "-framework",
                FRAMEWORK,
                "-output",
                XCFRAMEWORK,
            ],
            dry_run=True,
        )
        return XCFRAMEWORK / "ios-arm64/onnxruntime.framework"
    # Stage first; do not discard an existing package if creation fails.
    with tempfile.TemporaryDirectory(prefix=".package-", dir=OUTPUT) as directory:
        staging = Path(directory)
        packaged = staging / "onnxruntime.xcframework"
        run(
            [
                "xcodebuild",
                "-create-xcframework",
                "-framework",
                FRAMEWORK,
                "-output",
                packaged,
            ]
        )

        with (packaged / "Info.plist").open("rb") as file:
            libraries = plistlib.load(file)["AvailableLibraries"]
        devices = [
            entry
            for entry in libraries
            if entry["SupportedPlatform"] == "ios"
            and not entry.get("SupportedPlatformVariant")
            and entry["SupportedArchitectures"] == ["arm64"]
        ]
        if len(devices) != 1:
            raise RuntimeError(
                "Packaged XCFramework must contain exactly one iOS arm64 device slice"
            )
        entry = devices[0]
        device = Path(entry["LibraryIdentifier"]) / entry["LibraryPath"]
        validate_framework(packaged / device)

        previous = staging / "previous.xcframework"
        if XCFRAMEWORK.exists():
            XCFRAMEWORK.rename(previous)
        try:
            packaged.rename(XCFRAMEWORK)
        except BaseException:
            if previous.exists():
                previous.rename(XCFRAMEWORK)
            raise
    return XCFRAMEWORK / device


def device_slice(package):
    with (package / "Info.plist").open("rb") as file:
        libraries = plistlib.load(file)["AvailableLibraries"]
    devices = [
        entry
        for entry in libraries
        if entry["SupportedPlatform"] == "ios"
        and not entry.get("SupportedPlatformVariant")
        and "arm64" in entry["SupportedArchitectures"]
    ]
    if len(devices) != 1:
        raise RuntimeError("Expected exactly one iOS device slice containing arm64")
    device = Path(devices[0]["LibraryIdentifier"]) / devices[0]["LibraryPath"]
    if device.is_absolute() or ".." in device.parts:
        raise RuntimeError("Invalid XCFramework library path")
    return device


def import_xcframework(source, *, dry_run=False):
    source = source.resolve()
    if dry_run:
        print("Import existing XCFramework into " + relative(XCFRAMEWORK))
        return XCFRAMEWORK / "ios-arm64/onnxruntime.framework"

    device = device_slice(source)
    validate_framework(source / device, exact_minimum=False)
    if source != XCFRAMEWORK.resolve():
        with tempfile.TemporaryDirectory(prefix=".import-", dir=OUTPUT) as directory:
            staging = Path(directory)
            package = staging / "onnxruntime.xcframework"
            shutil.copytree(source, package, symlinks=True)
            validate_framework(package / device, exact_minimum=False)
            previous = staging / "previous.xcframework"
            if XCFRAMEWORK.exists():
                XCFRAMEWORK.rename(previous)
            try:
                package.rename(XCFRAMEWORK)
            except BaseException:
                if previous.exists():
                    previous.rename(XCFRAMEWORK)
                raise
    return XCFRAMEWORK / device


def validate_fixture_bundle(fixtures, app):
    bundled = app / "fixtures"
    if (
        not (bundled / "suite.json").is_file()
        or (bundled / "suite.json").read_bytes()
        != (fixtures / "suite.json").read_bytes()
    ):
        raise RuntimeError("Built app does not contain the requested fixture suite")

    source_files = {
        p.relative_to(fixtures): p for p in fixtures.rglob("*") if p.is_file()
    }
    bundled_files = {
        p.relative_to(bundled): p for p in bundled.rglob("*") if p.is_file()
    }
    if set(source_files) != set(bundled_files):
        raise RuntimeError(
            "Built app fixture file set differs from the requested suite"
        )
    for relative, source in source_files.items():
        if source.stat().st_size != bundled_files[relative].stat().st_size:
            raise RuntimeError("Built app fixture byte count mismatch")

    for source in fixtures.rglob("main.hash"):
        target = bundled / source.relative_to(fixtures)
        if not target.is_file() or target.read_bytes() != source.read_bytes():
            raise RuntimeError("Built app contains a missing or stale native asset")
        bytecode = source.with_name("main.mlirb")
        copied = target.with_name("main.mlirb")
        if not copied.is_file() or copied.stat().st_size != bytecode.stat().st_size:
            raise RuntimeError("Built app native bytecode size mismatch")


def build_validation_app(
    framework,
    *,
    jobs,
    dry_run=False,
    team=None,
    bundle_id=None,
    fixtures=None,
    increased_memory_limit=False,
):
    custom = fixtures is not None
    fixtures = (
        Path(fixtures).resolve() if custom else ROOT / "build/ios-fixtures/fixtures"
    )
    if custom and not dry_run and not (fixtures / "suite.json").is_file():
        raise RuntimeError("Custom --fixtures must contain a prepared suite.json")
    if not custom and (dry_run or not (fixtures / "suite.json").is_file()):
        run(
            [sys.executable, ROOT / "tools/fixtures/prepare_ios_validation.py"],
            dry_run=dry_run,
        )

    app_build = ROOT / "build/ios-app"
    configure = [
        "cmake",
        "-S",
        ROOT,
        "-B",
        app_build,
        "-G",
        "Xcode",
        "-DCMAKE_SYSTEM_NAME=iOS",
        "-DCMAKE_OSX_SYSROOT=iphoneos",
        "-DCMAKE_OSX_ARCHITECTURES=arm64",
        "-DCMAKE_OSX_DEPLOYMENT_TARGET=27.0",
        "-DCMAKE_FIND_ROOT_PATH_MODE_PACKAGE=BOTH",
        "-DCMAKE_PREFIX_PATH=/opt/homebrew",
        "-DBUILD_TESTING=OFF",
        "-DCOREAI_BUILD_TOOLS=OFF",
        "-DCOREAI_BUILD_NATIVE_SERIALIZER=OFF",
        "-DCOREAI_BUILD_NATIVE_PROBE=OFF",
        "-DCOREAI_ENABLE_NATIVE_COMPILATION=OFF",
        "-DCOREAI_BUILD_IOS_VALIDATION=ON",
        f"-DCOREAI_IOS_FIXTURES={fixtures}",
        f"-DCOREAI_IOS_INCREASED_MEMORY_LIMIT={'ON' if increased_memory_limit else 'OFF'}",
        f"-DORT_INCLUDE_DIR={framework / 'Headers'}",
        f"-DCOREAI_IOS_ORT_FRAMEWORK={framework}",
    ]
    if bundle_id:
        configure.append(f"-DCOREAI_IOS_BUNDLE_ID={bundle_id}")
    run(configure, dry_run=dry_run)

    # The app target enables signing and signs each embedded framework on copy.
    # Do not force signing on static libraries or framework build targets.
    signing = (
        [
            f"DEVELOPMENT_TEAM={team}",
            "CODE_SIGN_STYLE=Automatic",
            "-allowProvisioningUpdates",
        ]
        if team
        else ["CODE_SIGNING_ALLOWED=NO"]
    )
    run(
        [
            "xcodebuild",
            "-project",
            app_build / "onnx_coreai_ep.xcodeproj",
            "-scheme",
            "coreai_ios_validation",
            "-configuration",
            "Release",
            "-destination",
            "generic/platform=iOS",
            "-derivedDataPath",
            app_build / "DerivedData",
            "-jobs",
            str(jobs),
            *signing,
            "build",
        ],
        dry_run=dry_run,
    )
    if not dry_run:
        validate_fixture_bundle(
            fixtures,
            app_build / "examples/ios/Release-iphoneos/coreai_ios_validation.app",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--jobs", type=int, default=4, help="Parallel build jobs (default: 4)"
    )
    parser.add_argument(
        "--xcframework",
        type=Path,
        help="Copy/reuse an existing ORT 1.25.1 XCFramework instead of cloning/building",
    )
    parser.add_argument(
        "--with-validation-app",
        action="store_true",
        help="Also configure/build the validation app (signed when --team is given)",
    )
    parser.add_argument(
        "--fixtures", type=Path, help="Prepared custom validation fixtures (e.g. ViT)"
    )
    parser.add_argument(
        "--increased-memory-limit",
        action="store_true",
        help="Opt in to a higher app memory limit on supported devices; requires --with-validation-app",
    )
    parser.add_argument(
        "--team",
        help="Apple development Team ID: sign the validation app automatically",
    )
    parser.add_argument(
        "--bundle-id", help="Override the validation app bundle identifier"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without cloning or building",
    )

    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.team and not re.fullmatch(r"[A-Z0-9]{10}", args.team):
        parser.error("--team must be a 10-character Apple Team ID")
    if (
        args.team or args.bundle_id or args.fixtures or args.increased_memory_limit
    ) and not args.with_validation_app:
        parser.error(
            "--team/--bundle-id/--fixtures/--increased-memory-limit require --with-validation-app"
        )
    if not args.dry_run and platform.system() != "Darwin":
        parser.error("An iOS build requires macOS and Xcode")

    report = {
        "completed": False,
        "repository": REPOSITORY,
        "tag": TAG,
        "runtime_inference": "not_run",
        "mode": "prebuilt_import" if args.xcframework else "source_build",
        "validation_app": "not_requested",
    }
    if not args.dry_run:
        OUTPUT.mkdir(parents=True, exist_ok=True)
    try:
        if not args.dry_run:
            for tool in ("git", "cmake", "xcrun", "xcodebuild", "file", "otool"):
                if not shutil.which(tool):
                    raise RuntimeError(f"Required tool not found: {tool}")
            run(["xcrun", "--sdk", "iphoneos", "--show-sdk-version"])
        if args.xcframework:
            device_framework = import_xcframework(
                args.xcframework, dry_run=args.dry_run
            )
            if not args.dry_run:
                report["framework"] = validate_framework(
                    device_framework, exact_minimum=False
                )
        else:
            report.update(source=relative(SOURCE), build=relative(BUILD))
            report["source_commit"] = prepare_source(dry_run=args.dry_run)
            # Keep generated compiler caches inside third_packages.
            environment = dict(
                os.environ, CLANG_MODULE_CACHE_PATH=str(OUTPUT / "module-cache")
            )
            report["build_command"] = [
                relative(value) for value in ort_command(args.jobs)
            ]
            run(ort_command(args.jobs), dry_run=args.dry_run, environment=environment)
            if not args.dry_run:
                report["framework"] = validate_framework(FRAMEWORK)
            device_framework = package_framework(dry_run=args.dry_run)

        report["device_framework"] = relative(device_framework)
        if args.with_validation_app:
            report["validation_app"] = "not_completed"
            build_validation_app(
                device_framework,
                jobs=args.jobs,
                dry_run=args.dry_run,
                team=args.team,
                bundle_id=args.bundle_id,
                fixtures=args.fixtures,
                increased_memory_limit=args.increased_memory_limit,
            )
            report["increased_memory_limit_requested"] = args.increased_memory_limit
            report["validation_app"] = (
                ("signed_build_passed" if args.team else "unsigned_build_passed")
                if not args.dry_run
                else "dry_run"
            )
        report["completed"] = not args.dry_run
        print("Framework: " + relative(device_framework))
        print("iOS runtime inference: NOT RUN")
    except (subprocess.CalledProcessError, OSError, RuntimeError) as error:
        report["error"] = relative(error)
        print("FAILED: " + relative(error), file=sys.stderr)
        return 1
    finally:
        if not args.dry_run:
            (OUTPUT / "build-report.json").write_text(
                json.dumps(report, indent=2) + "\n"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
