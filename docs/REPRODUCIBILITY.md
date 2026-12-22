# Reproducibility (`panegrid`)

## Environment Requirements

- Rust `>= 1.88` (verified with `rustc 1.100.0` / `cargo 1.100.0`, `edition = "2024"`)
- `cargo-deny` (for license/advisory/source checks)
- Python `>= 3.12` + `uv` (verified with CPython 3.12 and `maturin`)
- Node.js `>= 20` + `pnpm` (verified with Node `v23.4.0` and `pnpm 12.30.1`)
- A `wgpu 30.0.2`-compatible adapter (Metal on macOS, Vulkan/DX12, or software Vulkan via `lavapipe` / Mesa on headless Linux CI)

## Reproducing the Verification Gate

```bash
git clone https://github.com/david-engelmann/panegrid.git
cd panegrid
./scripts/verify_gate.sh
```

The gate executes six sequential stages:
1. Repository hygiene (forbidden agent files & strict ASCII check on `.rs`/`.lean`/`.ml`/`.mli`).
2. `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo deny check licenses advisories sources`, and `cargo test --workspace` (including 10M-point GPU M4 flash-spike & `SSIM >= 0.995` test).
3. Lean 4 stage (skipped — no Lean subproject in `panegrid`).
4. OCaml stage (skipped — no OCaml subproject in `panegrid`).
5. Python `pytest` suite (`Engine.from_arrow` zero-copy `__arrow_c_stream__` `PyCapsule` tests across all 4 cross-repo schemas, 1-ns precision, MCP roundtrip, headless PNG export).
6. TypeScript/Web tests and production build across `@panegrid/core`, `@panegrid/react`, `@panegrid/native`, and `web/`.

## Reproducing the 10M-Point GPU Benchmark

```bash
cargo run --release -p panegrid -- bench --rows 10000000 --width 1280 --height 720 --iters 9
```

Output is JSON containing the active GPU adapter name, backend, median end-to-end wall latency (`wall_median_ms`), median GPU compute pass timestamp delta (`gpu_compute_median_ms`, when `TIMESTAMP_QUERY` is supported), and measured SSIM against the independent CPU reference rasterizer.

## Deterministic Fixture Generation

```bash
cargo run --release -p panegrid -- fixture --schema chronicle.twin_path.v1 --rows 65536 --seed 42 --out /tmp/chronicle.arrow
cargo run --release -p panegrid -- inspect --input /tmp/chronicle.arrow
cargo run --release -p panegrid -- summary --input /tmp/chronicle.arrow
cargo run --release -p panegrid -- render --input /tmp/chronicle.arrow --out /tmp/chronicle.png --mode m4
```

All synthetic fixtures use explicit fixed-seed xorshift64 PRNG streams so byte layouts, double-word coordinates, M4 buckets, histograms, quantiles, and `PGVP` digests are strictly reproducible across runs and platforms.
