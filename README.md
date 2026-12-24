# panegrid

[![CI](https://github.com/david-engelmann/panegrid/actions/workflows/ci.yml/badge.svg)](https://github.com/david-engelmann/panegrid/actions/workflows/ci.yml)
[![Demo](https://img.shields.io/badge/demo-GitHub%20Pages-0ea5e9.svg)](https://david-engelmann.github.io/panegrid/)
[![Release](https://img.shields.io/github/v/release/david-engelmann/panegrid)](https://github.com/david-engelmann/panegrid/releases/tag/v0.2.0)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-edition%202024-orange.svg)](Cargo.toml)

**120 FPS single-nanosecond Apache Arrow + portable WGSL visual query engine and bounded-entropy (&le; 4 KiB) human-agent shared viewport protocol.**

Existing financial and telemetry canvases either rely on CPU/Emscripten C++ paths or cast 64-bit timestamps into `f32`, silently collapsing nanosecond zooms across 24-hour market and trace streams. Worse, when coding or quant agents inspect charts, they either dump megabytes of raw table rows into context or squint at lossy PNG screenshots.

**panegrid** closes both gaps with one portable WGSL 1.0 algebra:
1. **Epoch-Rebased Double-Word (`vec2<u32>`) Storage:** Every `Int64`, `Timestamp(Nanosecond)`, and `1e-9` fixed-point price rebases at upload relative to `chunk_origin_i64` into `(hi_i32, lo_u32)` with exact 96-bit column division &mdash; preserving 1-nanosecond zoom across multi-year spans with zero non-portable shader `i64`/`f64`.
2. **Bounded-Entropy (&le; 4 KiB) Agent Viewport Protocol (`PGVP` v1):** The exact same GPU reduction pass that renders spike-preserving M4 envelopes for humans emits CRC32-verified binary and JSON summaries (&le; 4096 bytes) containing exact radix-selected quantiles, a 64-bin histogram, Wasserstein-1 shift, top-K M4 outlier witnesses, and cross-filter attribution deltas over MCP and WebSockets.

![panegrid interactive web demo](docs/web_demo.png)

## Architecture

```mermaid
flowchart LR
    A["Apache Arrow IPC / PyCapsule / WASM Buffer"] --> B["panegrid-core: Epoch Rebase (hi_i32, lo_u32)"]
    B --> C["GPU Storage Buffers (vec2&lt;u32&gt;)"]
    C --> D["cross_filter.wgsl (1-bit/row mask)"]
    D --> E["m4_sorted.wgsl / m4_unsorted.wgsl"]
    D --> F["viewport_hist.wgsl + viewport_quantile.wgsl"]
    E --> G["render_m4.wgsl (blue-noise dither / rgba16float)"]
    G --> H["PresentationSurface"]
    H --> H1["HeadlessTextureSurface (CI SSIM >= 0.995)"]
    H --> H2["@panegrid/react (Browser WebGPU)"]
    H --> H3["@panegrid/native (RN 0.81+ Dawn / JSI)"]
    E --> I["PGVP v1 <= 4 KiB Summary"]
    F --> I
    I --> J["MCP stdio / WebSocket Agent"]
```

## Quickstart

Clone and run the complete verification gate (Rust + WGSL + Python + TypeScript + Web demo):

```bash
git clone https://github.com/david-engelmann/panegrid.git
cd panegrid
./scripts/verify_gate.sh
```

Generate a canonical `chronicle.twin_path.v1` Arrow IPC stream, inspect its bounded `&le; 4 KiB` summary, render a headless Metal/Vulkan M4 envelope PNG, or launch the stdio MCP server:

```bash
cargo run --release -p panegrid -- fixture --schema chronicle.twin_path.v1 --rows 65536 --seed 42 --out /tmp/chronicle.arrow
cargo run --release -p panegrid -- inspect --input /tmp/chronicle.arrow
cargo run --release -p panegrid -- summary --input /tmp/chronicle.arrow
cargo run --release -p panegrid -- render --input /tmp/chronicle.arrow --out /tmp/chronicle.png --mode m4
cargo run --release -p panegrid -- mcp --input /tmp/chronicle.arrow
```

Run the Python zero-copy `PyCapsule` (`__arrow_c_stream__`) binding:

```python
import pyarrow as pa
import panegrid

table = pa.ipc.open_stream("/tmp/chronicle.arrow").read_all()
engine = panegrid.Engine.from_arrow(table, width_px=1280, height_px=720)
summary_json = engine.summary_json()       # guaranteed <= 4096 UTF-8 bytes
summary_pgvp = engine.summary_pgvp()       # guaranteed <= 4096 bytes ("PGVP" v1 + CRC32)
```

Start the interactive web demo locally (or visit the [GitHub Pages demo](https://david-engelmann.github.io/panegrid/)):

```bash
pnpm install
pnpm -r build
pnpm --dir web dev
```

### MCP Client Configuration

Expose bounded `&le; 4 KiB` algebraic viewport summaries to any MCP-compatible agent via stdio (`panegrid mcp` or Python `panegrid-mcp`):

```json
{
  "mcpServers": {
    "panegrid": {
      "command": "panegrid",
      "args": ["mcp", "--input", "/path/to/stream.arrow"]
    }
  }
}
```

### React Native Dawn (`@panegrid/native`)

Built strictly on `react-native-webgpu >= 0.5.17` (React Native `>= 0.81.0`, never deprecated `react-native-wgpu`):

```ts
import { AppState } from "react-native";
import { DawnFrameScheduler, DEFAULT_NATIVE_SURFACE_CONFIG } from "@panegrid/native";

const scheduler = new DawnFrameScheduler(device, context, {
  ...DEFAULT_NATIVE_SURFACE_CONFIG,
  format: "rgba16float",
  oledBlueNoiseDither: true,
});
scheduler.configure();
AppState.addEventListener("change", (next) => scheduler.setAppState(next));
scheduler.submitFrame(); // skips when backgrounded; calls context.present() explicitly
```

## Benchmarks (Measured on Real Hardware)

Command:

```bash
cargo run --release -p panegrid -- bench --rows <N> --width 1280 --height 720 --iters 5
```

Hardware: **Apple M3 Max, 16-core CPU, 128 GiB unified memory, Metal backend (`wgpu 30.0.2`, macOS, `TIMESTAMP_QUERY` enabled)**.

| Dataset Size | GPU Compute Median (`cross_filter` + `m4_sorted`) | Wall Median | GPU 64-Bin Hist | GPU 8-Pass Radix Quantiles | SSIM vs CPU | Summary Size (JSON / PGVP) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 65,536 rows (`chronicle.twin_path.v1`, 1280&times;480) | **0.012 ms** | 13.28 ms (cold) | &mdash; | &mdash; | 0.999685 | 2,110 B / &mdash; |
| 1,000,000 rows (`generic.ts.v1`, 1280&times;720) | **0.171 ms** | 3.70 ms | 0.462 ms | 4.415 ms | 0.999696 | 2,170 B / **678 B** |
| 10,000,000 rows (`generic.ts.v1`, 1280&times;720) | **2.384 ms** | 4.86 ms | 1.198 ms | 19.959 ms | 0.999696 | &le; 4,096 B cap |

- Note: NVIDIA CUDA / H100 / A10 measurements are **not applicable / pending Databricks validation** (no NVIDIA GPU is attached to this workstation). Because all `panegrid` kernels are pure portable WGSL 1.0, no CUDA/Triton path is required locally.
- The 65,536-row `chronicle.twin_path.v1` row above reflects our `v0.1.0` cold-render measurement; the 1M and 10M rows were measured with `panegrid bench --rows <N> --width 1280 --height 720 --iters 5` on `v0.2.0` (10M summary byte count omitted because the CLI bench skips CPU reference summary encoding above 1M rows; `PGVP` enforces the same 4,096-byte cap regardless of row count).

## Feature &amp; Status Matrix

| Capability | Status | Notes |
| :--- | :---: | :--- |
| Zero-JSON Arrow 60.2 IPC &amp; 4 cross-repo schemas | Implemented &amp; Tested | `chronicle.twin_path.v1`, `proofmark.roofline_cert.v1`, `trammel.step_trace.v1`, `backsplice.causal_dag.v1`, `generic.ts.v1` |
| Epoch-rebased double-word `(hi_i32, lo_u32)` WGSL algebra | Implemented &amp; Tested | Bit-identical parity across Rust, WGSL Metal, and TS `BigInt` |
| Coalesced WGSL cross-filter &amp; sorted/unsorted M4 decimation | Implemented &amp; Tested | Sub-4ms (`2.384 ms`) on 10M rows on Apple M3 Max Metal |
| 2D L3 liquidity heatmap &amp; causal DAG/flamechart renderer | Implemented &amp; Tested | Pure WGSL compute + render pipelines |
| `HeadlessTextureSurface` (`Rgba8UnormSrgb`, `Rgba16Float`, blue-noise dither) | Implemented &amp; Tested | `SSIM = 0.999696` (&ge; 0.995 required), PNG export |
| Bounded &le; 4 KiB `PGVP` v1 codec + MCP stdio + WebSocket | Implemented &amp; Tested | CRC32 + SHA-256 prefix + 8-pass exact GPU radix-256 quantiles |
| Python `PyO3 0.30.1` + `pyo3-arrow 0.21.0` `PyCapsule` extension | Implemented &amp; Tested | Zero-copy `__arrow_c_stream__` ingress from `pyarrow.Table` |
| `@panegrid/core` &amp; `@panegrid/react` + `web/` demo | Implemented &amp; Tested | Full Browser WebGPU compute-&gt;render pipeline (`cross_filter`, `m4_sorted`, `viewport_hist`, `render_m4`), binary `PGVP` encoder/decoder, wheel-zoom, Shift+drag pan, exact nanosecond crosshair HUD, clickable outlier witnesses, 4-step Agent MCP Loop, live `panegrid ws` connector, and explicit Canvas2D preview when adapter unavailable |
| `@panegrid/native` (`react-native-webgpu` + C++ JSI / `panegrid-ffi`) | Implemented (contract tests) | Device-level iOS/Android Dawn &amp; Skia Graphite `importDevice` pending mobile SDK build (`@shopify/react-native-skia` v3 not yet on npm; see [DEVIATIONS.md](docs/DEVIATIONS.md)) |
| CUDA / H100 / A10 GPU validation | Pending Databricks validation | Not yet executed on NVIDIA hardware |

## Headless Metal Render Outputs

Generated directly by `panegrid render` on Apple M3 Max Metal:

| M4 Flash-Spike Envelope (`chronicle.twin_path.v1`) | 2D L3 Liquidity Heatmap |
| :---: | :---: |
| ![M4 Envelope](docs/headless_m4_chronicle.png) | ![L3 Heatmap](docs/headless_l3_heatmap.png) |

## Documentation

- [CONTRACT.md](CONTRACT.md) &mdash; hard invariants `INV-01` through `INV-05`
- [docs/INVARIANTS.md](docs/INVARIANTS.md) &mdash; invariant-to-test mapping
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) &mdash; workspace layout and pipeline data flow
- [docs/THEORY.md](docs/THEORY.md) &mdash; double-word exactness, M4 spike theorem, Wasserstein-1, radix quantiles, blue-noise dithering
- [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) &mdash; reproducing the gate, fixtures, and benchmarks
- [docs/DEVIATIONS.md](docs/DEVIATIONS.md) &mdash; version pins, registry availability, and platform notes
- [CHANGELOG.md](CHANGELOG.md), [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)

## License

Apache License 2.0 &copy; 2026 David Engelmann. See [LICENSE](LICENSE).
