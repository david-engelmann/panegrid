# Theoretical Foundations (`panegrid`)

## 1. Epoch-Rebased Double-Word Arithmetic (`(hi_i32, lo_u32)`)

IEEE-754 `f32` provides 24 bits of significand precision (`~1.67e7` exact integers). A modern Unix nanosecond timestamp (`~1.8e18` ns, ~61 bits) loses over 37 bits when cast to `f32`, collapsing distinct events over intervals exceeding roughly 128 seconds.

`panegrid` avoids non-portable WGSL `i64`/`f64` extensions by choosing a chunk origin `O = chunk_origin_i64` (typically `min_i64`) and storing each value `v` such that `|v - O| <= i64::MAX` as a two's-complement split pair packed into `vec2<u32>`:

```text
d   = v - O  (in [-2^63, 2^63 - 1])
lo  = uint32(uint64(d) & 0xFFFFFFFF)      in [0, 2^32 - 1]
hi  = int32(uint64(d) >> 32)              in [-2^31, 2^31 - 1]
```

**Exactness Lemma:** For all `d in [-2^63, 2^63 - 1]`,

```text
int64(hi) * 2^32 + int64(lo) = d,
```

where `lo` is zero-extended. This holds uniformly for negative offsets because `hi = floor(d / 2^32)` and `lo = d mod 2^32 in [0, 2^32 - 1]`. For example, `d = -1` encodes as `(hi = -1, lo = 2^32 - 1)`, and `(-1) * 2^32 + (2^32 - 1) = -1`.

**Exact Ordering Lemma:** Signed comparison `a < b` holds if and only if:
`(a.hi < b.hi) OR (a.hi == b.hi AND a.lo < b.lo)` (with signed `i32` comparison on `hi` and unsigned `u32` comparison on `lo`).

**Exact Pixel-Column Projection:** For `val in [view_min, view_max]` with unsigned differences `dx = val - view_min` and `S = view_max - view_min`, we compute:

```text
col = floor(dx * W / S)
```

using exact 64x32 -> 96-bit unsigned multiplication (`mul32_to_64` built from 16-bit limbs) and `ceil(log2(W))` binary search iterations (`<= 14` steps for `W <= 16384`). Zero floating-point operations occur in column assignment, ensuring bit-for-bit parity between Rust CPU reference code, TypeScript `BigInt`, and WGSL compute shaders across full 64-bit spans.

## 2. Spike-Exact M4 Pixel-Column Decimation

For each pixel column `c in [0, W)` with visible row index set `R_c != empty`, M4 retains four extreme witnesses:

```text
first(c) = argmin_{i in R_c} i
last(c)  = argmax_{i in R_c} i
min(c)   = argmin_{i in R_c} y[i]   (ties broken by smallest i)
max(c)   = argmax_{i in R_c} y[i]   (ties broken by smallest i)
```

**Flash-Spike Preservation Theorem:** If a dataset contains an arbitrary single-sample outlier `i*` inside column `c`, then `y[i*] <= y[min(c)]` or `y[i*] >= y[max(c)]` implies the vertical pixel interval `[y_px(max(c)), y_px(min(c))]` strictly contains the pixel coordinate of `i*`. Because `render_m4.wgsl` fills every pixel `py` in `[y_top, y_bot]`, no single-sample flash-spike can be dropped regardless of the decimation factor `N / W` (including `10,000,000 / 1280 = 7,812.5x`).

**Lock-Free Unsorted Equivalence:** When timestamps are unsorted, `m4_unsorted.wgsl` executes three pure 32-bit atomic passes:
1. `atomicMin(min_hi)` / `atomicMax(max_hi)` over `bitcast<i32>(y.x)`.
2. `atomicMin(min_lo)` / `atomicMax(max_lo)` restricted to rows attaining the winning `hi`.
3. `atomicMin(min_idx)` / `atomicMin(max_idx)` restricted to rows attaining `(hi, lo)`.

Because `min_hi` is globally exact after Pass 1 and `lo` is order-preserving given fixed `hi`, the result equals the sequential oracle bit-for-bit with zero spinlocks and zero `atomic<u64>`.

## 3. Bounded-Entropy (`<= 4 KiB`) Algebraic Viewport Protocol

Let `P` be the baseline normalized 64-bin empirical PDF over the full chunk and `Q` be the PDF over the active cross-filtered viewport. The normalized discrete 1D Wasserstein-1 (Earth Mover's Distance) shift is:

```text
W1(P, Q) = (1 / B) * sum_{b=0}^{B-1} |F_P(b) - F_Q(b)|  in [0, 1],
```

where `B = 64` and `F_P, F_Q` are cumulative distribution functions.

Exact signed 64-bit order statistics (`p01, p05, p25, p50, p75, p95, p99`) are obtained by toggling the sign bit (`order_key = value ^ (1 << 63)`) and executing 8 byte-level radix-256 counting passes in `viewport_quantile.wgsl`. Each pass refines a single prefix byte per quantile simultaneously, guaranteeing exact integer rank selection without sorting 10M rows.

`ViewportSummary::enforce_budget(4096)` enforces the hard invariant `max(|PGVP_bin|, |PGVP_json|) <= 4096` bytes by retaining mandatory algebraic statistics (`seq_id`, counts, exact quantiles, 64-bin histogram, `W1`, SHA-256 digest prefix) and deterministically capping tail outlier witnesses and dimension deltas (setting explicit `outliers_truncated` / `deltas_truncated` flags whenever truncation occurs).

## 4. 1-LSB Triangular Blue-Noise Dithering

Low-contrast dark-mode gradients on OLED panels exhibit visible 8-bit quantization banding. Combining two phase-offset Interleaved Gradient Noise samples `u, v in [0, 1)` yields a zero-mean triangular PDF `d = u - v in (-1, +1)` scaled to 1 LSB (`1/255` for `rgba8unorm`, `1/1024` for `rgba16float`), decorrelating quantization error without adding spatial low-frequency noise.
