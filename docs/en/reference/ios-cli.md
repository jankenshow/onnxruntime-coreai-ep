# iOS scripts, signing, and device operations

[日本語](../../ja/reference/ios-cli.md) | [English](ios-cli.md)

[Contents](../README.md)

Run commands from the repository root. No Xcode GUI is needed, but its toolchain, a signing environment, and a connected device are required. See [iOS usage](../user/ios.md) for preparation.

## Prepare ORT: build_onnxruntime_ios.py

`third_packages/onnxruntime-ios` is the destination for dependencies prepared by each user; Git clones and repository distributions do not include it. Specify an external package explicitly with `--xcframework`, then reuse the repository-local copy after initial import. The scripts do not discover or automatically refer to another project's installation.

```sh
uv run python scripts/build_onnxruntime_ios.py \
  --xcframework path/to/onnxruntime.xcframework --with-validation-app
# Reuse the copied package
uv run python scripts/build_onnxruntime_ios.py \
  --xcframework third_packages/onnxruntime-ios/onnxruntime.xcframework \
  --with-validation-app --team YOUR_TEAM_ID
```

| Argument | Meaning |
| --- | --- |
| `--xcframework path` | Validate/import an existing dynamic ORT 1.25.1 package; omitted: clone/build official `v1.25.1` source |
| `--with-validation-app` | Prepare fixtures if absent and build the validation app |
| `--team ID` | Automatically sign the app; omitted: unsigned build; requires with-validation-app |
| `--bundle-id ID` | Override app identifier; requires with-validation-app |
| `--jobs N` | Positive parallel-job count; default 4 |
| `--increased-memory-limit` | With the validation app, explicitly request a higher memory limit when needed; disabled by default |
| `--dry-run` | Print commands without cloning/building/copying |

| Location | Contents |
| --- | --- |
| `third_packages/onnxruntime` | Source checkout, source-build mode only |
| `third_packages/onnxruntime-ios/build` | Upstream build |
| `third_packages/onnxruntime-ios/onnxruntime.xcframework` | Imported/generated package |
| `third_packages/onnxruntime-ios/build-report.json` | Mode, versions, hashes, results; distinct from inference status |
| `build/ios-app` | CMake Xcode project and app |

Imported packages may have minimum OS at or below 27.0. Source builds use Release/iphoneos/arm64/minimum 27.0/full build/dynamic framework, without minimal builds, reduced operators, CoreML EP, or Python bindings. Local checkout changes or a different tag cause a stop without automatic reset. Packages replace previous outputs only after staging validation succeeds.

Use `--dry-run` to inspect source-build commands. Successful device validation used an existing XCFramework; it is not proof of a successful source build.

Automatic import only accepts dynamic packages. A static ORT framework requires [direct CMake configuration](../developer/build.md) and is outside the device-validated setup.

## Device CLI: ios_device.py

```sh
uv run python scripts/ios_device.py devices
uv run python scripts/ios_device.py deploy --team YOUR_TEAM_ID --device DEVICE_ID
uv run python scripts/ios_device.py launch --device DEVICE_ID
uv run python scripts/ios_device.py smoke --device DEVICE_ID
```

| Stage | Action |
| --- | --- |
| `devices` | List devices with devicectl; no device argument needed |
| `build` | Build with automatic signing and verify signature; requires team |
| `install` | Install a signature-checked app on the selected device |
| `deploy` | Build then install; requires team and device |
| `launch` | Launch normal UI without automatic validation |
| `run` | Validate one policy and collect JSON |
| `smoke` | Validate/collect CPU-only then default; check both even after one fails, then return failure |
| `collect` | Retrieve/check an existing report; requires run-id |

| Argument | Default/use |
| --- | --- |
| `--settings path` | Local JSON, default `build/ios-device.json` |
| `--team ID` | Ten-character Apple Team ID for build/deploy |
| `--device ID` | devicectl identifier/name; required except devices/build |
| `--bundle-id ID` | Default `org.onnxruntime.coreai.validation` |
| `--app path` | Signed `.app` for install; defaults to generated output below; custom app rejected for build/deploy |
| `--xcframework path` | Package for build/deploy; defaults to user-prepared `third_packages/onnxruntime-ios/onnxruntime.xcframework` |
| `--jobs N` | Build parallelism; default 4 |
| `--increased-memory-limit` | Explicit request for build/deploy when needed; disabled by default and not required for signing/install acceptance |
| `--timeout seconds` | Device-command limit; default 180; build limit 1800 seconds |
| `--run-id ID` | Explicit run ID or required collect ID; incompatible with smoke |
| `--policy cpu_only\|default` | Run policy, default cpu_only; smoke always runs both |
| `--dry-run` | Print commands without executing |

The generated app is `build/ios-app/examples/ios/Release-iphoneos/coreai_ios_validation.app`.

Add `--increased-memory-limit` to `deploy` only when a higher app memory limit is needed. It maps to CMake `COREAI_IOS_INCREASED_MEMORY_LIMIT=ON`. Normal CLI builds explicitly set OFF, clearing any prior ON configuration. This entitlement requests an increased limit on supported devices and does not guarantee unlimited memory. See [Apple's specification](https://developer.apple.com/documentation/bundleresources/entitlements/com.apple.developer.kernel.increased-memory-limit).

## Keep personal settings outside Git

Priority: CLI arguments, then environment, then local JSON. Team environment priority is `COREAI_TEAM` then `SAM3_TEAM`; device uses `COREAI_DEVICE`, bundle uses `COREAI_BUNDLE_ID`.

Example `build/ios-device.json` (replace values):

```json
{
  "team": "TEAMID0000",
  "device": "DEVICE_ID",
  "bundle_id": "org.onnxruntime.coreai.validation"
}
```

Signing uses an existing Apple development account/certificate with `DEVELOPMENT_TEAM`, `CODE_SIGN_STYLE=Automatic`, and `-allowProvisioningUpdates`. Signing is enabled for the app; dynamic frameworks are signed when embedded. Static libraries are not signed. Deploy/install check bundle ID, team, nested signatures, and embedded provisioning.

Complete initial account setup, device Developer Mode, and trust pairing first if needed. Do not hardcode team/device IDs or personal paths in source.

## Automation and results

```sh
uv run python scripts/ios_device.py run --device DEVICE_ID --policy cpu_only
uv run python scripts/ios_device.py collect --device DEVICE_ID --run-id RUN_ID
uv run python scripts/ios_device.py smoke --device DEVICE_ID --timeout 600
```

Only automation passes `COREAI_VALIDATION_RUN_ID` and `COREAI_VALIDATION_POLICY` into the app. It saves `Documents/Validation/<run-id>/report.json` and exits; normal launch keeps the manual UI. Run IDs contain 1–100 ASCII letters/digits/underscores/hyphens.

Logs, collected JSON, and `summary.json` go under `build/ios-device/<timestamp>-<id>`. Deploy success means installation success. Inference acceptance for smoke/run requires matching run ID/policy, both direct Core AI and ORT success, and all nine cases. Collection is attempted after abnormal exits too. Hangs or crashes before saving may leave no report; inspect the console log.

`--fixtures path/to/fixtures` packages and validates a prepared custom suite. Omitting it retains the original nine-case acceptance gate. See the [complete ViT workflow](../user/vit.md).

New `smoke` requests persist both launch IDs in the original journal’s `smoke-request.json`. A later `collect` resolves that launch ID to its request, checks the observed application termination and updates `smoke-result.json` in the original journal. A missing policy, mismatched report or signal termination gives exit 2. With both reports present, a normal validation failure gives 1 and two passes give 0. The iOS app currently uses the v1 numerical protocol.
