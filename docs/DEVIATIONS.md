# Deviations from Initial Specification (`panegrid`)

This file honestly tracks every pin, registry, or platform adjustment relative to the initial kickoff specification.

| Item | Spec Target | Actual Used | Reason |
| :--- | :--- | :--- | :--- |
| `wgpu` patch version | `30.0` | `30.0.2` | Latest non-yanked `30.0.x` patch release on crates.io (Dec 2026). |
| `arrow` / `parquet` | `60.2` | `60.2.0` (`arrow` with `default-features = false, features = ["ipc"]` plus `arrow-array`, `arrow-buffer`, `arrow-ipc`, `arrow-schema`) | Exact target version; minimal feature set keeps `panegrid-core` free of native C compression deps and WASM-friendly. |
| `bytemuck` | `1.21` | `1.25.2` | Latest compatible `1.x` release on crates.io; satisfies `>= 1.21`. |
| `wasm-bindgen` | `0.2` | `0.2.130` (resolved via `"0.2"`) | `wgpu 30.0.2` requires `wasm-bindgen ^0.2.127`; the machine's preinstalled `~/.cargo/bin/wasm-bindgen` CLI is `0.2.118`, so WASM bundling uses matching `wasm-bindgen-cli 0.2.130` (or CI-installed CLI) rather than forcing a downgrade that conflicts with `wgpu 30.0.2`. |
| `@shopify/react-native-skia` | v3 Graphite `importDevice` | Optional peer dependency `>=2.14.0` guarded by `#if PANEGRID_HAS_SKIA_GRAPHITE` | Latest published version on npm (Dec 2026) is `2.14.0`; v3 is not yet published on the npm registry. The C++ Dawn bridge provides the exact `#if PANEGRID_HAS_SKIA_GRAPHITE` zero-copy sharing hook without breaking installs today. |
| `react-native-webgpu` | `>= 0.5.17` | Peer dependency `>=0.5.17` (latest on npm is `0.30.0`) | Satisfies the specification strictly; `react-native-wgpu` is explicitly absent and asserted away in unit tests. |
| `packages/native` C++ compilation & physical iOS/Android Dawn runtime | RN 0.81+ Dawn + Skia Graphite runtime | C++ JSI source, headers, and TS frame scheduler contract tests implemented; hardware iOS/Android runtime validation pending mobile simulator/device CI | Headless macOS/Linux CI builds Rust `panegrid-ffi`, TypeScript `@panegrid/native`, and Vitest contract tests; linking Hermes/JSI and Metal/Vulkan Dawn inside a full RN app requires Xcode/Android SDK project scaffolding. |
| `crates/panegrid-gpu` GPU timing | Sub-4ms across 10M+ values | Measured on Apple M3 Max (Metal); no NVIDIA/Databricks GPU present | Per engineering rules, only actually measured Apple M3 Max figures are reported; any CUDA/H100/A10 figures are labeled "pending Databricks validation" (though `panegrid` itself is pure portable WGSL and requires no CUDA kernels). |
| Local `cargo` path | `cargo` on `PATH` | `/Users/david/.cargo/bin/cargo` | `/opt/homebrew/bin/rustc` on this workstation aborts with missing `libz3.5.3.dylib`; `scripts/verify_gate.sh` prepends `${HOME}/.cargo/bin` when present so rustup's `rustc 1.100.0` is used automatically. |
| Publishing crates/npm/PyPI | Live publish if credentials exist | Dry-run + trusted publishing workflow wired; no local credentials | `~/.cargo/credentials.toml`, `~/.pypirc`, and `~/.npmrc` are absent on this machine; exact remaining publish commands are listed in `NEEDS_USER`. |
| `deny.toml` advisories ignore | `ignore = []` | Ignores `RUSTSEC-2026-0543` (`chrono`) and `RUSTSEC-2026-0555` (`chrono-tz`) | Transitive `unmaintained` advisories pulled directly by pinned `arrow-array 60.2.0` and `pyo3 0.30.1` with no upstream patch release yet; zero security vulnerabilities exist. |
