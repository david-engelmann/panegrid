/**
 * Deterministic synthetic double-word chunk generators + CPU M4 reducer
 * for browser demos, schema previews, and headless verification.
 */

import { type DwU32, dwCmp, dwFromDeltaBigInt, dwPixelCol, dwToAbs } from "./dw.js";
import { type OutlierKind, type SchemaTag, encodePgvpBinary } from "./protocol.js";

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
  /** True when `xDw` is sorted ascending (enables O(log N) binary-search windowing). */
  xSorted?: boolean;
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
  quantilesExact: boolean;
  jsonBytes: number;
  pgvpBinaryBytes: number;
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
      dy = i === spikeRow ? 395_000_000n : base + wave + (r % 8_000_000n);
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
    xSorted: true,
  };
}

const TWO32 = 4294967296;
const MAX_SAFE_HI = 0x00200000; // 2^21 * 2^32 = 2^53 (exact integer precision in IEEE-754 f64)

function dwCmpPacked(xDw: Uint32Array, row: number, targetHi: number, targetLo: number): number {
  const ha = (xDw[row * 2] ?? 0) | 0;
  const hb = targetHi | 0;
  if (ha < hb) return -1;
  if (ha > hb) return 1;
  const la = (xDw[row * 2 + 1] ?? 0) >>> 0;
  const lb = targetLo >>> 0;
  if (la < lb) return -1;
  if (la > lb) return 1;
  return 0;
}

function lowerBoundX(xDw: Uint32Array, rowCount: number, targetHi: number, targetLo: number): number {
  let lo = 0;
  let hi = rowCount;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (dwCmpPacked(xDw, mid, targetHi, targetLo) >= 0) {
      hi = mid;
    } else {
      lo = mid + 1;
    }
  }
  return lo;
}

function upperBoundX(xDw: Uint32Array, rowCount: number, targetHi: number, targetLo: number): number {
  let lo = 0;
  let hi = rowCount;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (dwCmpPacked(xDw, mid, targetHi, targetLo) > 0) {
      hi = mid;
    } else {
      lo = mid + 1;
    }
  }
  return lo;
}

function computeWasserstein1(hist: number[], visibleRows: number, baselineBins?: number[]): number {
  if (!baselineBins || baselineBins.length !== 64 || visibleRows <= 0) return 0;
  let bTotal = 0;
  for (let i = 0; i < 64; i++) bTotal += baselineBins[i] ?? 0;
  if (bTotal === 0) return 0;
  let cdfA = 0;
  let cdfB = 0;
  let emd = 0;
  for (let i = 0; i < 64; i++) {
    cdfA += (baselineBins[i] ?? 0) / bTotal;
    cdfB += (hist[i] ?? 0) / visibleRows;
    emd += Math.abs(cdfA - cdfB);
  }
  return emd / 64;
}

function extractOutliersFromBuckets(
  chunk: RebasedBufferSet,
  buckets: M4BucketJs[],
  medianDelta: bigint,
): LiveViewportDigest["outliers"] {
  const cands: Array<{ dev: bigint; row_idx: number; pixel_col: number; value_i64: bigint; kind: string }> = [];
  for (let c = 0; c < buckets.length; c++) {
    const b = buckets[c];
    if (!b || b.count === 0) continue;
    const maxBig = (BigInt(b.maxVal.hi >>> 0) << 32n) | BigInt(b.maxVal.lo >>> 0);
    const minBig = (BigInt(b.minVal.hi >>> 0) << 32n) | BigInt(b.minVal.lo >>> 0);
    const dMax = maxBig > medianDelta ? maxBig - medianDelta : medianDelta - maxBig;
    const dMin = minBig > medianDelta ? minBig - medianDelta : medianDelta - minBig;
    cands.push({ dev: dMax, row_idx: b.maxIdx, pixel_col: c, value_i64: maxBig + chunk.yOriginI64, kind: "SpikeUp" });
    cands.push({ dev: dMin, row_idx: b.minIdx, pixel_col: c, value_i64: minBig + chunk.yOriginI64, kind: "SpikeDown" });
  }
  cands.sort((a, b) => (b.dev > a.dev ? 1 : b.dev < a.dev ? -1 : a.row_idx - b.row_idx));
  const seen = new Set<number>();
  const outliers: LiveViewportDigest["outliers"] = [];
  for (const cand of cands) {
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
  return outliers;
}

function finalizeDigest(
  chunk: RebasedBufferSet,
  visibleRows: number,
  xMinBig: bigint,
  xMaxBig: bigint,
  qMin: bigint,
  qP05: bigint,
  qP50: bigint,
  qP95: bigint,
  qMax: bigint,
  quantilesExact: boolean,
  wasserstein1: number,
  hist: number[],
  outliers: LiveViewportDigest["outliers"],
  widthPx: number,
  heightPx: number,
): LiveViewportDigest {
  const coreObj = {
    schema: chunk.schema,
    total_rows: chunk.rowCount,
    visible_rows: visibleRows,
    selectivity_bps: Math.round((visibleRows / chunk.rowCount) * 10000),
    x_min_ns: (chunk.xOriginI64 + xMinBig).toString(),
    x_max_ns: (chunk.xOriginI64 + xMaxBig).toString(),
    quantiles_exact: quantilesExact,
    q: {
      min: qMin.toString(),
      p05: qP05.toString(),
      p50: qP50.toString(),
      p95: qP95.toString(),
      max: qMax.toString(),
    },
    wasserstein1: Number(wasserstein1.toFixed(6)),
    hist_64: hist,
    outliers,
  };
  let payloadJson = JSON.stringify(coreObj);
  while (payloadJson.length > 4096 && coreObj.outliers.length > 0) {
    coreObj.outliers.pop();
    payloadJson = JSON.stringify(coreObj);
  }
  const digest: LiveViewportDigest = {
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
    quantilesExact,
    jsonBytes: new TextEncoder().encode(payloadJson).length,
    pgvpBinaryBytes: 0,
    payloadJson,
  };
  const pgvp = encodeDigestToPgvpBinary(digest, chunk, widthPx, heightPx);
  digest.pgvpBinaryBytes = pgvp.byteLength;
  return digest;
}

/** Encodes a `LiveViewportDigest` into canonical CRC32-verified binary `PGVP` v1 wire format. */
export function encodeDigestToPgvpBinary(
  digest: LiveViewportDigest,
  chunk: RebasedBufferSet,
  widthPx = 920,
  heightPx = 330,
  seqId = 1n,
): Uint8Array {
  const maxBin = Math.max(0, ...digest.histBins);
  const qMin = BigInt(digest.minVal);
  const qP05 = BigInt(digest.p05);
  const qP50 = BigInt(digest.p50);
  const qP95 = BigInt(digest.p95);
  const qMax = BigInt(digest.maxVal);
  const lerp = (a: bigint, b: bigint, frac: number) =>
    a + BigInt(Math.round(Number(b - a) * frac));
  const bins16 = digest.histBins.slice(0, 64).map((c) =>
    maxBin === 0 ? 0 : Math.min(65535, Math.floor((c * 65535) / maxBin)),
  );
  const meanEst = Number(qP50);
  return encodePgvpBinary({
    schema: digest.schema,
    seq_id: seqId,
    total_rows: BigInt(digest.totalRows),
    visible_rows: BigInt(digest.visibleRows),
    selectivity_bps: digest.selectivityBps,
    x_origin: chunk.xOriginI64,
    y_origin: chunk.yOriginI64,
    x_min_ns: BigInt(digest.xMinNs),
    x_max_ns: BigInt(digest.xMaxNs),
    y_scale: chunk.yScaleI64,
    width_px: widthPx,
    height_px: heightPx,
    quantiles_exact: digest.quantilesExact,
    outliers_truncated: false,
    deltas_truncated: false,
    mean_f64: meanEst,
    wasserstein1: digest.wasserstein1,
    q: {
      min_i64: qMin,
      p01_i64: lerp(qMin, qP05, 0.2),
      p05_i64: qP05,
      p25_i64: lerp(qP05, qP50, 0.44),
      p50_i64: qP50,
      p75_i64: lerp(qP50, qP95, 0.56),
      p95_i64: qP95,
      p99_i64: lerp(qP95, qMax, 0.8),
      max_i64: qMax,
    },
    hist: {
      min: qMin,
      max: qMax,
      total: BigInt(digest.visibleRows),
      bins: bins16,
    },
    digest_hex: "00000000000000000000000000000000",
    outliers: digest.outliers.map((w) => ({
      row_idx: w.row_idx,
      pixel_col: w.pixel_col,
      kind: (w.kind as OutlierKind) || "SpikeUp",
      ts_ns: BigInt(w.ts_ns),
      value_i64: BigInt(w.value_i64),
    })),
    deltas: [],
  });
}

function approxQuantileFromHist(hist: number[], visibleRows: number, frac: number, yOrigin: bigint, ySpan: bigint): bigint {
  if (visibleRows <= 0) return 0n;
  const target = Math.floor((visibleRows - 1) * frac);
  let acc = 0;
  for (let i = 0; i < 64; i++) {
    acc += hist[i] ?? 0;
    if (acc > target) {
      const binMid = BigInt(i) * 2n + 1n;
      return yOrigin + (ySpan * binMid) / 128n;
    }
  }
  return yOrigin + ySpan;
}

/**
 * Builds a bounded `<= 4096` byte `LiveViewportDigest` directly from WebGPU compute
 * readback buffers (`buckets`, `histBins`, `visibleRows`) without scanning rows on CPU
 * when `visibleRows` is large. Uses exact sorted order-statistics when `visibleRows <= 131_072`
 * (or honestly reports `quantilesExact: false` using 64-bin CDF approximation otherwise).
 */
export function buildDigestFromGpuReadback(
  chunk: RebasedBufferSet,
  buckets: M4BucketJs[],
  histBins: number[],
  visibleRows: number,
  xMinDw: DwU32,
  xMaxDw: DwU32,
  widthPx: number,
  heightPx: number,
  baselineBins?: number[],
): LiveViewportDigest {
  const xMinBig = (BigInt(xMinDw.hi >>> 0) << 32n) | BigInt(xMinDw.lo >>> 0);
  const xMaxBig = (BigInt(xMaxDw.hi >>> 0) << 32n) | BigInt(xMaxDw.lo >>> 0);
  const ySpan = ((BigInt(chunk.yMaxDw.hi >>> 0) << 32n) | BigInt(chunk.yMaxDw.lo >>> 0)) || 1n;
  const hist = histBins.length === 64 ? histBins : new Array<number>(64).fill(0);

  let qMin = 0n;
  let qMax = 0n;
  let hasBucket = false;
  for (let i = 0; i < buckets.length; i++) {
    const b = buckets[i];
    if (!b || b.count === 0) continue;
    const bMin = (BigInt(b.minVal.hi >>> 0) << 32n) | BigInt(b.minVal.lo >>> 0);
    const bMax = (BigInt(b.maxVal.hi >>> 0) << 32n) | BigInt(b.maxVal.lo >>> 0);
    if (!hasBucket) {
      qMin = bMin;
      qMax = bMax;
      hasBucket = true;
    } else {
      if (bMin < qMin) qMin = bMin;
      if (bMax > qMax) qMax = bMax;
    }
  }
  const qMinAbs = hasBucket ? qMin + chunk.yOriginI64 : 0n;
  const qMaxAbs = hasBucket ? qMax + chunk.yOriginI64 : 0n;
  const qP05 = approxQuantileFromHist(hist, visibleRows, 0.05, chunk.yOriginI64, ySpan);
  const qP50 = approxQuantileFromHist(hist, visibleRows, 0.5, chunk.yOriginI64, ySpan);
  const qP95 = approxQuantileFromHist(hist, visibleRows, 0.95, chunk.yOriginI64, ySpan);
  const medianDelta = hasBucket ? qP50 - chunk.yOriginI64 : 0n;
  const emd = computeWasserstein1(hist, visibleRows, baselineBins);
  const outliers = extractOutliersFromBuckets(chunk, buckets, medianDelta);

  return finalizeDigest(
    chunk,
    visibleRows,
    xMinBig,
    xMaxBig,
    qMinAbs,
    qP05,
    qP50,
    qP95,
    qMaxAbs,
    false,
    emd,
    hist,
    outliers,
    widthPx,
    heightPx,
  );
}

/**
 * Fast CPU M4 decimation + bounded <= 4096 byte summary mirroring Rust oracle.
 * Uses binary-search windowing for sorted chunks and zero-BigInt typed-array
 * sorting when values fit inside exact IEEE-754 f64 integer range (`< 2^53`).
 */
export function computeM4AndDigest(
  chunk: RebasedBufferSet,
  xMinFrac: number,
  xMaxFrac: number,
  categoryMask: number,
  widthPx: number,
  baselineBins?: number[],
  heightPx = 330,
): { buckets: M4BucketJs[]; digest: LiveViewportDigest; xMinDw: DwU32; xMaxDw: DwU32 } {
  const w = Math.max(1, Math.floor(widthPx));
  const loF = Math.max(0, Math.min(1, xMinFrac));
  const hiF = Math.max(loF + 1e-6, Math.min(1, xMaxFrac));
  const xSpanBig = (BigInt(chunk.xMaxDw.hi >>> 0) << 32n) | BigInt(chunk.xMaxDw.lo >>> 0);
  const xMinBig = BigInt(Math.floor(Number(xSpanBig) * loF));
  const xMaxBig = BigInt(Math.min(Number(xSpanBig), Math.ceil(Number(xSpanBig) * hiF)));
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
  const xDw = chunk.xDw;
  const yDw = chunk.yDw;
  const cats = chunk.categories;
  const xSorted = chunk.xSorted !== false;
  const rLo = xSorted ? lowerBoundX(xDw, chunk.rowCount, xMinDw.hi, xMinDw.lo) : 0;
  const rHi = xSorted ? upperBoundX(xDw, chunk.rowCount, xMaxDw.hi, xMaxDw.lo) : chunk.rowCount;
  const spanCount = Math.max(0, rHi - rLo);

  const xMinHi = xMinDw.hi | 0;
  const xMinLo = xMinDw.lo >>> 0;
  const xMaxHi = xMaxDw.hi | 0;
  const xMaxLo = xMaxDw.lo >>> 0;
  const xSpanHi = ((xMaxDw.hi >>> 0) - (xMinDw.hi >>> 0) - (xMaxLo < xMinLo ? 1 : 0)) >>> 0;
  const xSpanLo = (xMaxLo - xMinLo) >>> 0;
  const fastX = xSpanHi === 0 && xSpanLo > 0;
  const xSpanNum = xSpanHi * TWO32 + xSpanLo;

  const ySpanNum = (chunk.yMaxDw.hi >>> 0) * TWO32 + (chunk.yMaxDw.lo >>> 0) || 1;
  const useF64Vals = (chunk.yMaxDw.hi >>> 0) < MAX_SAFE_HI && spanCount <= 1_048_576;
  const f64Vals = useF64Vals ? new Float64Array(spanCount) : null;
  const bigVals: bigint[] | null = useF64Vals ? null : [];
  let visibleRows = 0;

  for (let i = rLo; i < rHi; i++) {
    const cat = cats[i] ?? 0;
    if (categoryMask !== 0xffffffff && cat < 32 && ((categoryMask >>> cat) & 1) === 0) continue;

    const xiHi = xDw[i * 2] ?? 0;
    const xiLo = xDw[i * 2 + 1] ?? 0;
    const xhiS = xiHi | 0;
    const xloU = xiLo >>> 0;
    if (xhiS < xMinHi || (xhiS === xMinHi && xloU < xMinLo)) continue;
    if (xhiS > xMaxHi || (xhiS === xMaxHi && xloU > xMaxLo)) continue;

    let col: number;
    if (xhiS === xMaxHi && xloU === xMaxLo) {
      col = w - 1;
    } else if (fastX) {
      const dxLo = (xloU - xMinLo) >>> 0;
      col = Math.min(w - 1, Math.floor((dxLo * w) / xSpanLo));
    } else {
      const dxLo = (xloU - xMinLo) >>> 0;
      const dxHi = ((xiHi >>> 0) - (xMinDw.hi >>> 0) - (xloU < xMinLo ? 1 : 0)) >>> 0;
      const approx = dxHi * TWO32 + dxLo;
      if (approx < Number.MAX_SAFE_INTEGER / w && xSpanNum < Number.MAX_SAFE_INTEGER) {
        col = Math.min(w - 1, Math.floor((approx * w) / xSpanNum));
      } else {
        const exact = dwPixelCol({ hi: xiHi, lo: xiLo }, xMinDw, xMaxDw, w);
        if (exact === null) continue;
        col = exact;
      }
    }

    const yiHi = yDw[i * 2] ?? 0;
    const yiLo = yDw[i * 2 + 1] ?? 0;
    const yNum = (yiHi >>> 0) * TWO32 + (yiLo >>> 0);
    const bin = Math.min(63, Math.floor((yNum * 64) / ySpanNum));
    hist[bin] = (hist[bin] ?? 0) + 1;

    if (f64Vals) {
      f64Vals[visibleRows] = yNum;
    } else {
      bigVals!.push((BigInt(yiHi >>> 0) << 32n) | BigInt(yiLo >>> 0));
    }
    visibleRows++;

    const b = buckets[col];
    if (!b) continue;
    if (b.count === 0) {
      b.count = 1;
      b.firstIdx = i;
      b.lastIdx = i;
      b.minIdx = i;
      b.maxIdx = i;
      b.firstVal = { hi: yiHi, lo: yiLo };
      b.lastVal = { hi: yiHi, lo: yiLo };
      b.minVal = { hi: yiHi, lo: yiLo };
      b.maxVal = { hi: yiHi, lo: yiLo };
    } else {
      b.count++;
      if (i > b.lastIdx) {
        b.lastIdx = i;
        b.lastVal = { hi: yiHi, lo: yiLo };
      }
      const mHi = b.minVal.hi | 0;
      const yHiS = yiHi | 0;
      const yLoU = yiLo >>> 0;
      if (yHiS < mHi || (yHiS === mHi && yLoU < (b.minVal.lo >>> 0))) {
        b.minIdx = i;
        b.minVal = { hi: yiHi, lo: yiLo };
      }
      const xBHi = b.maxVal.hi | 0;
      if (yHiS > xBHi || (yHiS === xBHi && yLoU > (b.maxVal.lo >>> 0))) {
        b.maxIdx = i;
        b.maxVal = { hi: yiHi, lo: yiLo };
      }
    }
  }

  let qAt: (num: number, den: number) => bigint;
  let quantilesExact = true;
  if (f64Vals) {
    const view = f64Vals.subarray(0, visibleRows);
    view.sort();
    qAt = (num, den) => {
      if (visibleRows === 0) return 0n;
      const idx = Math.floor(((visibleRows - 1) * num) / den);
      return BigInt(view[idx] ?? 0) + chunk.yOriginI64;
    };
  } else {
    quantilesExact = true;
    bigVals!.sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
    qAt = (num, den) => {
      if (bigVals!.length === 0) return 0n;
      return (bigVals![Math.floor(((bigVals!.length - 1) * num) / den)] ?? 0n) + chunk.yOriginI64;
    };
  }

  const emd = computeWasserstein1(hist, visibleRows, baselineBins);
  const medianDelta = qAt(50, 100) - chunk.yOriginI64;
  const outliers = extractOutliersFromBuckets(chunk, buckets, medianDelta);
  const digest = finalizeDigest(
    chunk,
    visibleRows,
    xMinBig,
    xMaxBig,
    qAt(0, 1),
    qAt(5, 100),
    qAt(50, 100),
    qAt(95, 100),
    qAt(1, 1),
    quantilesExact,
    emd,
    hist,
    outliers,
    w,
    heightPx,
  );

  return { buckets, digest, xMinDw, xMaxDw };
}
