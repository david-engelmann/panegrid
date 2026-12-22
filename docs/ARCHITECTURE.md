# Architecture (`panegrid`)

`panegrid` is organized around a single epoch-rebased double-word (`vec2<u32>`) visual algebra that serves human 120 FPS rendering and bounded-entropy (`<= 4 KiB`) coding/quant agent inspection from the same resident GPU buffers.

## Workspace Layout

```text
panegrid/
├── crates/
│   ├── panegrid-core/      # Arrow 60.2 zero-copy ingest, DW math, schemas, CPU oracle, PresentationSurface trait
│   ├── panegrid-protocol/  # PGVP v1 binary + JSON codec (<= 4096 B) and MCP JSON-RPC 2.0 handler
│   ├── panegrid-gpu/       # wgpu 30.0.2 portable WGSL compute/render pipelines + HeadlessTextureSurface
│   ├── panegrid-ffi/       # extern "C" ABI (include/panegrid_ffi.h) for Dawn / C++ JSI / Skia Graphite
│   ├── panegrid-wasm/      # wasm-bindgen bindings for Arrow IPC linear-memory ingest & PGVP summaries
│   ├── panegrid-py/        # PyO3 0.30.1 + pyo3-arrow 0.21.0 __arrow_c_stream__ native extension
│   └── panegrid-cli/       # `panegrid` binary: fixture, inspect, summary, render, bench, mcp, ws
├── python/panegrid/        # Python SDK, canonical PyArrow schemas, stdio MCP server
├── packages/
│   ├── core/               # @panegrid/core (TS DW mirror, PGVP decoder, demo chunks)
│   ├── react/              # @panegrid/react (React 19 WebGPU canvas + Canvas2D preview fallback)
│   └── native/             # @panegrid/native (RN 0.81+ react-native-webgpu, C++ JSI HostObject & Dawn bridge)
└── web/                    # Interactive React 19 + Vite demo (GitHub Pages)
```

## Data Flow

1. **Ingress (Zero-JSON, INV-01):** Data enters strictly as Apache Arrow IPC streams (`arrow 60.2`), WASM linear-memory Arrow IPC byte arrays, or Python `PyCapsule` streams (`__arrow_c_stream__` via `pyo3-arrow 0.21.0`). Four canonical cross-repo schemas are validated automatically:
   - `chronicle.twin_path.v1`
   - `proofmark.roofline_cert.v1`
   - `trammel.step_trace.v1`
   - `backsplice.causal_dag.v1`
   - plus `generic.ts.v1` for arbitrary timestamped `i64` series.
2. **Epoch Rebasing (INV-02):** Every `Timestamp(Nanosecond)`, `Int64`, or `1e-9` fixed-point price is rebased at chunk upload against `chunk_origin_i64` into `(hi_i32, lo_u32)` packed as `vec2<u32>`. Chunks spanning more than `i64::MAX` are split so rebasing never overflows.
3. **Compute Passes (INV-03):** All shaders are pure WGSL 1.0 (no `shader-int64`, no `shader-f64`, no `atomic<u64>`):
   - `cross_filter.wgsl`: evaluates double-word X/Y bounds and 32-way category bitmasks into a packed 1-bit/row `mask_words` buffer (`1.25 MB` for 10M rows) plus an exact atomic `visible_count`.
   - `m4_sorted.wgsl`: single-pass workgroup-per-column M4 decimation using exact double-word binary searches over sorted timestamps with zero global atomics.
   - `m4_unsorted.wgsl`: 5-pass lock-free portable 32-bit atomic M4 reduction (`hi_i32 -> lo_u32 -> witness idx -> finalize`) for arbitrary unsorted data.
   - `l3_heatmap.wgsl`: 2D L3 liquidity bid/ask depth accumulator.
   - `viewport_hist.wgsl`: shared-memory 64-bin histogram reduction.
   - `viewport_quantile.wgsl`: 8-pass radix-256 double-word histogram selection for exact `p01, p05, p25, p50, p75, p95, p99` order statistics.
4. **Presentation Surfaces (INV-04):**
   - `HeadlessTextureSurface` renders offscreen to `Rgba8UnormSrgb`, `Bgra8UnormSrgb`, or `Rgba16Float` with PNG readback and SSIM checks.
   - `PanegridCanvas` (`@panegrid/react`) renders via Browser WebGPU (`navigator.gpu`), falling back explicitly to a labeled Canvas2D preview when no WebGPU adapter exists.
   - `DawnFrameScheduler` + `PanegridHostObject` (`@panegrid/native`) wraps `react-native-webgpu` on RN 0.81+ with explicit `context.present()`, explicit mapped-state tracking (never `.byteLength === 0` after `unmap()`), `AppState` pause gating, optional Skia Graphite `importDevice` zero-copy sharing, and `rgba16float` + 1-LSB triangular blue-noise dithering.
5. **Agent Viewport Protocol (INV-05):** `PGVP` v1 packs exact quantiles, 64-bin histogram, Wasserstein-1 shift, top-K M4 outlier witnesses, cross-filter attribution deltas, SHA-256 digest prefix, and CRC32 into at most `4096` bytes for both binary and canonical JSON payloads.
