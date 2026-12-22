# Engineering & Visual Query Contract — `panegrid`

License: Apache-2.0

## Hard Invariants
1. **INV-01 (Zero-JSON Arrow Data Plane):** Tabular, order-book, and trace data enter strictly via Apache Arrow IPC streams (`arrow 60.2`), WASM linear-memory Arrow buffers, or Python `pyo3-arrow 0.21.0` `PyCapsule` streams (`__arrow_c_stream__`).
2. **INV-02 (Single-Nanosecond Double-Word WGSL Precision):** `Int64`, `Timestamp(Nanosecond)`, and fixed-point decimal columns rebase at chunk upload against a 64-bit `chunk_origin_i64` into `(hi_i32, lo_u32)` (`vec2<u32>`) GPU storage buffers, preserving 1-nanosecond zoom resolution without non-portable shader `i64`/`f64`.
3. **INV-03 (Sub-4ms Compute Cross-Filter & Outlier-Exact M4 Envelope):** Linked cross-filtering, 2D L3 liquidity accumulation, and M4 pixel-column `(min, max, first, last)` decimation run in portable WGSL (`wgpu 30.0`) in under 4.0 ms across 10M+ resident values, preserving single-tick spikes.
4. **INV-04 (Decoupled `PresentationSurface` Across Web, React Native Dawn, and Headless CI):** Core GPU pipelines decouple from host views via `PresentationSurface`, supporting Browser WebGPU (`@panegrid/react`), React Native 0.81+ `react-native-webgpu` Dawn + zero-copy C++ JSI / Skia Graphite device sharing (`@panegrid/native` with explicit `context.present()` and iOS background guards), and headless offscreen golden rendering (`SSIM >= 0.995`).
5. **INV-05 (Bounded <= 4 KiB Algebraic Agent Viewport Summaries):** Human brush selections and MCP/WebSocket agent queries share the same GPU reduction pass, returning exact viewport quantiles, M4 outlier witnesses, and cross-filter deltas in at most 4 KiB.
