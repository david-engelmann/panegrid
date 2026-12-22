# Changelog

All notable changes to `panegrid` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-22

### Added
- **`panegrid-core`**: Zero-JSON Apache Arrow 60.2 IPC ingestion, epoch-rebased double-word `(hi_i32, lo_u32)` (`vec2<u32>`) arithmetic preserving 1-nanosecond precision without shader `i64`/`f64`, canonical cross-repo schemas (`chronicle.twin_path.v1`, `proofmark.roofline_cert.v1`, `trammel.step_trace.v1`, `backsplice.causal_dag.v1`, `generic.ts.v1`), deterministic synthetic fixture generators, CPU reference oracles for cross-filtering/M4/L3 heatmap/DAG layout/exact quantiles/Wasserstein-1/SSIM/blue-noise dithering, and `PresentationSurface` trait.
- **`panegrid-protocol`**: Bounded-entropy (`<= 4096` bytes) `PGVP` v1 binary wire codec with CRC32 + SHA-256 digest prefix, budget-enforced JSON serializer, and MCP JSON-RPC 2.0 handler (`inspect_schema`, `set_viewport`, `apply_cross_filter`, `get_viewport_summary`, `list_outlier_witnesses`).
- **`panegrid-gpu`**: Portable WGSL 1.0 compute and render engine on `wgpu 30.0.2` (`cross_filter`, `m4_sorted`, `m4_unsorted`, `viewport_hist`, `viewport_quantile`, `l3_heatmap`, `render_m4`, `render_heatmap`, `render_dag`), 1-LSB triangular PDF blue-noise OLED dithering, `Rgba16Float` support, `HeadlessTextureSurface`, hardware `TIMESTAMP_QUERY` measurement, and independent CPU reference rasterizer for `SSIM >= 0.995` verification.
- **`panegrid-ffi`**: C ABI staticlib/cdylib and `include/panegrid_ffi.h` supporting zero-copy Arrow IPC ingest, borrowed `vec2<u32>` storage buffer export, Dawn/Skia Graphite device binding, explicit present accounting, and iOS `AppState` pause guards.
- **`panegrid-wasm`**: `wasm-bindgen` bindings for Arrow IPC linear-memory ingest, double-word export, and bounded `<= 4 KiB` `PGVP` summary generation.
- **`panegrid-py` & `python/panegrid`**: `PyO3 0.30.1` + `pyo3-arrow 0.21.0` native extension accepting zero-copy `__arrow_c_stream__` `PyCapsule` streams, canonical PyArrow schema helpers, headless PNG export, and stdio MCP server (`panegrid-mcp`).
- **`panegrid` CLI**: `fixture`, `inspect`, `summary`, `render`, `bench`, `mcp`, and `ws` subcommands.
- **`@panegrid/core`, `@panegrid/react`, `@panegrid/native`**: TypeScript monorepo with `BigInt`-exact DW mirror, PGVP CRC32 decoder, React 19 WebGPU canvas with explicit Canvas2D compatibility preview fallback, and React Native 0.81+ `react-native-webgpu` adapter with C++ JSI `HostObject`, optional Skia Graphite `importDevice` hook, explicit `context.present()`, safe buffer map guard, `AppState` pause, and `rgba16float` + blue-noise dithering.
- **`web/`**: Interactive React 19 + Vite demo showcasing all four cross-repo schemas, brush zooming, linked category cross-filters, 64-bin live histogram, and bounded `<= 4 KiB` agent viewport JSON inspector.
