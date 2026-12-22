/**
 * Deterministic synthetic double-word chunk generators + CPU M4 reducer
 * for browser demos, schema previews, and headless verification.
 */

import { type DwU32, dwCmp, dwFromDeltaBigInt, dwPixelCol, dwToAbs } from "./dw.js";
import { type SchemaTag } from "./protocol.js";

export interface RebasedBufferSet {
  schema: SchemaTag;
  rowCount: number;
  xOriginI64: bigint;
  yOriginI64: bigint;
  yScaleI64: bigint;
  xMinDw: DwU32;
  xMaxDw: DwU32;
  yMinDw: DwU32;
  yMaxDw: DwU32;
  /** Packed [hi_u32, lo_u32, ...] matching WGSL array<vec2<u32>>. */
  xDw: Uint32Array;
  /** Packed [hi_u32, lo_u32, ...] matching WGSL array<vec2<u32>>. */
  yDw: Uint32Array;
  categories: Uint32Array;
  spikeRow: number;
  xLabel: string;
  yLabel: string;
  categoryLabels: string[];
}

export interface M4BucketJs {
  count: number;
  firstIdx: number;
  lastIdx: number;
  minIdx: number;
  maxIdx: number;
  firstVal: DwU32;
  lastVal: DwU32;
  minVal: DwU32;
  maxVal: DwU32;
}

export interface LiveViewportDigest {
  schema: SchemaTag;
  totalRows: number;
  visibleRows: number;
  selectivityBps: number;
  xMinNs: string;
  xMaxNs: string;
  p05: string;
  p50: string;
  p95: string;
  minVal: string;
  maxVal: string;
  wasserstein1: number;
  histBins: number[];
  outliers: Array<{ row_idx: number; pixel_col: number; value_i64: string; ts_ns: string; kind: string }>;
  jsonBytes: number;
  payloadJson: string;
}

function xorshift64(state: { s: bigint }): bigint {
  let x = state.s;
  x ^= (x << 13n) & 0xffffffffffffffffn;
  x ^= x >> 7n;
  x ^= (x << 17n) & 0xffffffffffffffffn;
  state.s = x;
  return x;
}

export function generateRebasedDemoChunk(
  schema: SchemaTag,
  rowCount: number,
  seed = 42,
): RebasedBufferSet {
  const n = Math.max(64, rowCount);
  const rng = { s: BigInt(seed) ^ 0x9e3779b97f4a7c15n };
  const xDw = new Uint32Array(n * 2);
  const yDw = new Uint32Array(n * 2);
  const categories = new Uint32Array(n);
  const spikeRow = Math.floor(n * 0.42);

  let xOriginI64 = 1_797_945_600_000_000_000n;
  let yOriginI64 = 185_000_000_000n;
  let yScaleI64 = 1_000_000_000n;
  let xLabel = "ts_event_ns";
  let yLabel = "mid_px_1e9";
  let categoryLabels = ["arm_0", "arm_1", "arm_2", "arm_3"];

  if (schema === "proofmark.roofline_cert.v1") {
    xOriginI64 = 0n;
    yOriginI64 = 0n;
    yScaleI64 = 1_000_000n;
    xLabel = "arithmetic_intensity_1e6";
    yLabel = "achieved_tflops_1e6";
    categoryLabels = ["depth_1", "depth_2", "depth_4", "depth_8"];
  } else if (schema === "trammel.step_trace.v1") {
    xOriginI64 = 0n;
    yOriginI64 = 0n;
    yScaleI64 = 1n;
    xLabel = "step_idx";
    yLabel = "mask_latency_ns";
    categoryLabels = ["normal_step", "jump_forward"];
  } else if (schema === "backsplice.causal_dag.v1") {
    xOriginI64 = 1000n;
    yOriginI64 = 50_000n;
    yScaleI64 = 1n;
    xLabel = "rr_event";
    yLabel = "rr_ticks";
    categoryLabels = ["python", "rust_pyo3", "c_ffi", "arrow_capsule"];
  }

  let curY = schema === "chronicle.twin_path.v1" ? 500_000_000n : 20_000n;
  let maxX = 0n;
  let minY = (1n << 62n);
  let maxY = 0n;
  const rawY: bigint[] = new Array(n);
  const rawX: bigint[] = new Array(n);

  for (let i = 0; i < n; i++) {
    const r = xorshift64(rng);
    let dx = BigInt(i) * 1_250n;
    let dy: bigint;
    if (schema === "chronicle.twin_path.v1") {
      dx = BigInt(i) * 1_250n + (r % 500n);
      const step = (r % 2001n) - 1000n;
      curY += step * 8_000n;
      if (curY < 0n) curY = 10_000_000n;
      dy = i === spikeRow ? curY + 42_000_000_000n : curY;
      categories[i] = i & 3;
    } else if (schema === "proofmark.roofline_cert.v1") {
      dx = BigInt(i) * 1_000n;
      const wave = BigInt(Math.floor(Math.sin(i * 0.008) * 18_000_000 + 20_000_000));
      const base = BigInt(Math.min(312_000_000, Math.floor(Math.sqrt(i + 1) * 900_000)));
      dy = i === spikeRow ? 345_000_000n : base + wave + (r % 8_000_000n);
      categories[i] = i & 3;
    } else if (schema === "trammel.step_trace.v1") {
      dx = BigInt(i);
      const isJump = i % 5 === 0;
      dy = isJump ? 4_500n + (r % 12_000n) : 14_000n + (r % 75_000n);
      if (i === spikeRow) dy = 490_000n;
      categories[i] = isJump ? 1 : 0;
    } else {
      dx = BigInt(i) * 3n;
      dy = 50_000n + BigInt(i) * 419n + (r % 2_400n);
      if (i === spikeRow) dy += 180_000n;
      categories[i] = i & 3;
    }
    rawX[i] = dx;
    rawY[i] = dy;
    if (dx > maxX) maxX = dx;
    if (dy < minY) minY = dy;
    if (dy > maxY) maxY = dy;
  }

  for (let i = 0; i < n; i++) {
    const xd = dwFromDeltaBigInt(rawX[i] ?? 0n);
    const yd = dwFromDeltaBigInt((rawY[i] ?? 0n) - minY);
    xDw[i * 2] = xd.hi;
    xDw[i * 2 + 1] = xd.lo;
    yDw[i * 2] = yd.hi;
    yDw[i * 2 + 1] = yd.lo;
  }

  const shiftedYOrigin = yOriginI64 + minY;
  return {
    schema,
    rowCount: n,
    xOriginI64,
    yOriginI64: shiftedYOrigin,
    yScaleI64,
    xMinDw: dwFromDeltaBigInt(0n),
    xMaxDw: dwFromDeltaBigInt(maxX),
    yMinDw: dwFromDeltaBigInt(0n),
    yMaxDw: dwFromDeltaBigInt(maxY - minY),
    xDw,
    yDw,
    categories,
    spikeRow,
    xLabel,
    yLabel,
    categoryLabels,
  };
}

/** Exact CPU M4 decimation + bounded <= 4096 byte summary mirroring Rust oracle. */
export function computeM4AndDigest(
  chunk: RebasedBufferSet,
  xMinFrac: number,
  xMaxFrac: number,
  categoryMask: number,
  widthPx: number,
  baselineBins?: number[],
): { buckets: M4BucketJs[]; digest: LiveViewportDigest; xMinDw: DwU32; xMaxDw: DwU32 } {
  const w = Math.max(1, Math.floor(widthPx));
  const loF = Math.max(0, Math.min(1, xMinFrac));
  const hiF = Math.max(loF + 1e-6, Math.min(1, xMaxFrac));
  const xSpan = (BigInt(chunk.xMaxDw.hi >>> 0) << 32n) | BigInt(chunk.xMaxDw.lo >>> 0);
  const xMinBig = BigInt(Math.floor(Number(xSpan) * loF));
  const xMaxBig = BigInt(Math.min(Number(xSpan), Math.ceil(Number(xSpan) * hiF)));
  const xMinDw = dwFromDeltaBigInt(xMinBig);
  const xMaxDw = dwFromDeltaBigInt(xMaxBig > xMinBig ? xMaxBig : xMinBig + 1n);

  const buckets: M4BucketJs[] = Array.from({ length: w }, () => ({
    count: 0,
    firstIdx: 0,
    lastIdx: 0,
    minIdx: 0,
    maxIdx: 0,
    firstVal: { hi: 0, lo: 0 },
    lastVal: { hi: 0, lo: 0 },
    minVal: { hi: 0, lo: 0 },
    maxVal: { hi: 0, lo: 0 },
  }));

  const hist = new Array<number>(64).fill(0);
  const visibleVals: bigint[] = [];
  let visibleRows = 0;
  const ySpan = ((BigInt(chunk.yMaxDw.hi >>> 0) << 32n) | BigInt(chunk.yMaxDw.lo >>> 0)) || 1n;

  for (let i = 0; i < chunk.rowCount; i++) {
    const cat = chunk.categories[i] ?? 0;
    if (cat < 32 && ((categoryMask >>> cat) & 1) === 0) continue;
    const x: DwU32 = { hi: chunk.xDw[i * 2] ?? 0, lo: chunk.xDw[i * 2 + 1] ?? 0 };
    const col = dwPixelCol(x, xMinDw, xMaxDw, w);
    if (col === null) continue;
    const y: DwU32 = { hi: chunk.yDw[i * 2] ?? 0, lo: chunk.yDw[i * 2 + 1] ?? 0 };
    const yBig = (BigInt(y.hi >>> 0) << 32n) | BigInt(y.lo >>> 0);
    const bin = Math.min(63, Number((yBig * 64n) / ySpan));
    hist[bin] = (hist[bin] ?? 0) + 1;
    visibleVals.push(yBig);
    visibleRows++;

    const b = buckets[col];
    if (!b) continue;
    if (b.count === 0) {
      b.count = 1;
      b.firstIdx = i;
      b.lastIdx = i;
      b.minIdx = i;
      b.maxIdx = i;
      b.firstVal = y;
      b.lastVal = y;
      b.minVal = y;
      b.maxVal = y;
    } else {
      b.count++;
      if (i > b.lastIdx) {
        b.lastIdx = i;
        b.lastVal = y;
      }
      if (dwCmp(y, b.minVal) < 0) {
        b.minIdx = i;
        b.minVal = y;
      }
      if (dwCmp(y, b.maxVal) > 0) {
        b.maxIdx = i;
        b.maxVal = y;
      }
    }
  }

  visibleVals.sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
  const qAt = (num: number, den: number) => {
    if (visibleVals.length === 0) return 0n;
    return (visibleVals[Math.floor(((visibleVals.length - 1) * num) / den)] ?? 0n) + chunk.yOriginI64;
  };

  let emd = 0;
  if (baselineBins && baselineBins.length === 64 && visibleRows > 0) {
    const bTotal = baselineBins.reduce((s, v) => s + v, 0) || 1;
    let cdfA = 0;
    let cdfB = 0;
    for (let i = 0; i < 64; i++) {
      cdfA += (baselineBins[i] ?? 0) / bTotal;
      cdfB += (hist[i] ?? 0) / visibleRows;
      emd += Math.abs(cdfA - cdfB);
    }
    emd /= 64;
  }

  const median = qAt(50, 100) - chunk.yOriginI64;
  const outlierCands: Array<{ dev: bigint; row_idx: number; pixel_col: number; value_i64: bigint; kind: string }> = [];
  for (let c = 0; c < buckets.length; c++) {
    const b = buckets[c];
    if (!b || b.count === 0) continue;
    const maxBig = (BigInt(b.maxVal.hi >>> 0) << 32n) | BigInt(b.maxVal.lo >>> 0);
    const minBig = (BigInt(b.minVal.hi >>> 0) << 32n) | BigInt(b.minVal.lo >>> 0);
    const dMax = maxBig > median ? maxBig - median : median - maxBig;
    const dMin = minBig > median ? minBig - median : median - minBig;
    outlierCands.push({ dev: dMax, row_idx: b.maxIdx, pixel_col: c, value_i64: maxBig + chunk.yOriginI64, kind: "SpikeUp" });
    outlierCands.push({ dev: dMin, row_idx: b.minIdx, pixel_col: c, value_i64: minBig + chunk.yOriginI64, kind: "SpikeDown" });
  }
  outlierCands.sort((a, b) => (b.dev > a.dev ? 1 : b.dev < a.dev ? -1 : a.row_idx - b.row_idx));
  const seen = new Set<number>();
  const outliers: LiveViewportDigest["outliers"] = [];
  for (const cand of outlierCands) {
    if (outliers.length >= 8) break;
    if (seen.has(cand.row_idx)) continue;
    seen.add(cand.row_idx);
    const x: DwU32 = { hi: chunk.xDw[cand.row_idx * 2] ?? 0, lo: chunk.xDw[cand.row_idx * 2 + 1] ?? 0 };
    outliers.push({
      row_idx: cand.row_idx,
      pixel_col: cand.pixel_col,
      value_i64: cand.value_i64.toString(),
      ts_ns: dwToAbs(x, chunk.xOriginI64).toString(),
      kind: cand.kind,
    });
  }

  const coreObj = {
    schema: chunk.schema,
    total_rows: chunk.rowCount,
    visible_rows: visibleRows,
    selectivity_bps: Math.round((visibleRows / chunk.rowCount) * 10000),
    x_min_ns: (chunk.xOriginI64 + xMinBig).toString(),
    x_max_ns: (chunk.xOriginI64 + xMaxBig).toString(),
    quantiles_exact: true,
    q: {
      min: qAt(0, 1).toString(),
      p05: qAt(5, 100).toString(),
      p50: qAt(50, 100).toString(),
      p95: qAt(95, 100).toString(),
      max: qAt(1, 1).toString(),
    },
    wasserstein1: Number(emd.toFixed(6)),
    hist_64: hist,
    outliers,
  };
  let payloadJson = JSON.stringify(coreObj);
  while (payloadJson.length > 4096 && coreObj.outliers.length > 0) {
    coreObj.outliers.pop();
    payloadJson = JSON.stringify(coreObj);
  }

  return {
    buckets,
    xMinDw,
    xMaxDw,
    digest: {
      schema: chunk.schema,
      totalRows: chunk.rowCount,
      visibleRows,
      selectivityBps: coreObj.selectivity_bps,
      xMinNs: coreObj.x_min_ns,
      xMaxNs: coreObj.x_max_ns,
      p05: coreObj.q.p05,
      p50: coreObj.q.p50,
      p95: coreObj.q.p95,
      minVal: coreObj.q.min,
      maxVal: coreObj.q.max,
      wasserstein1: coreObj.wasserstein1,
      histBins: hist,
      outliers: coreObj.outliers,
      jsonBytes: new TextEncoder().encode(payloadJson).length,
      payloadJson,
    },
  };
}
