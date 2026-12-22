/**
 * Canonical `PGVP` v1 bounded-entropy (<= 4096 bytes) binary decoder and CRC32 verifier.
 */

export const MAX_VIEWPORT_SUMMARY_BYTES = 4096;
export const PGVP_MAGIC = [0x50, 0x47, 0x56, 0x50] as const; // "PGVP"
export const PGVP_VERSION = 1;

export type SchemaTag =
  | "generic.ts.v1"
  | "chronicle.twin_path.v1"
  | "proofmark.roofline_cert.v1"
  | "trammel.step_trace.v1"
  | "backsplice.causal_dag.v1";

export type OutlierKind = "GlobalMin" | "GlobalMax" | "SpikeUp" | "SpikeDown" | "First" | "Last";

export interface QuantileSummary {
  min_i64: bigint;
  p01_i64: bigint;
  p05_i64: bigint;
  p25_i64: bigint;
  p50_i64: bigint;
  p75_i64: bigint;
  p95_i64: bigint;
  p99_i64: bigint;
  max_i64: bigint;
}

export interface OutlierWitness {
  row_idx: number;
  ts_ns: bigint;
  value_i64: bigint;
  pixel_col: number;
  kind: OutlierKind;
}

export interface CrossFilterDelta {
  dimension: string;
  rows_removed: bigint;
  selectivity_delta: number;
  wasserstein_delta: number;
}

export interface ViewportSummary {
  schema: SchemaTag;
  seq_id: bigint;
  total_rows: bigint;
  visible_rows: bigint;
  selectivity_bps: number;
  x_origin: bigint;
  y_origin: bigint;
  x_min_ns: bigint;
  x_max_ns: bigint;
  y_scale: bigint;
  width_px: number;
  height_px: number;
  quantiles_exact: boolean;
  outliers_truncated: boolean;
  deltas_truncated: boolean;
  mean_f64: number;
  wasserstein1: number;
  q: QuantileSummary;
  hist: {
    min: bigint;
    max: bigint;
    total: bigint;
    bins: number[];
  };
  digest_hex: string;
  outliers: OutlierWitness[];
  deltas: CrossFilterDelta[];
}

const CRC32_TABLE = (() => {
  const tbl = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let j = 0; j < 8; j++) {
      c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    tbl[i] = c >>> 0;
  }
  return tbl;
})();

export function crc32(bytes: Uint8Array): number {
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) {
    const idx = (c ^ (bytes[i] ?? 0)) & 0xff;
    c = (CRC32_TABLE[idx] ?? 0) ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

const TAG_TO_SCHEMA: Record<number, SchemaTag> = {
  0: "generic.ts.v1",
  1: "chronicle.twin_path.v1",
  2: "proofmark.roofline_cert.v1",
  3: "trammel.step_trace.v1",
  4: "backsplice.causal_dag.v1",
};

const TAG_TO_OUTLIER: Record<number, OutlierKind> = {
  0: "GlobalMin",
  1: "GlobalMax",
  2: "SpikeUp",
  3: "SpikeDown",
  4: "First",
  5: "Last",
};

export function decodePgvpBinary(bytes: Uint8Array): ViewportSummary {
  if (bytes.length > MAX_VIEWPORT_SUMMARY_BYTES) {
    throw new RangeError(`PGVP frame exceeds 4096 bytes: ${bytes.length}`);
  }
  if (bytes.length < 16) {
    throw new RangeError(`PGVP frame truncated: ${bytes.length}`);
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const payload = bytes.subarray(0, bytes.length - 4);
  const expectedCrc = view.getUint32(bytes.length - 4, true);
  const actualCrc = crc32(payload);
  if (expectedCrc !== actualCrc) {
    throw new Error(`PGVP CRC32 mismatch: expected ${expectedCrc}, got ${actualCrc}`);
  }
  for (let i = 0; i < 4; i++) {
    if (payload[i] !== PGVP_MAGIC[i]) {
      throw new Error("invalid PGVP magic bytes");
    }
  }
  const version = payload[4] ?? 0;
  if (version !== PGVP_VERSION) {
    throw new Error(`unsupported PGVP version: ${version}`);
  }
  let pos = 5;
  const schemaTag = payload[pos++] ?? 0;
  const schema = TAG_TO_SCHEMA[schemaTag];
  if (!schema) throw new Error(`invalid schema tag: ${schemaTag}`);

  const flags = view.getUint16(pos, true);
  pos += 2;
  const u64 = () => {
    const v = view.getBigUint64(pos, true);
    pos += 8;
    return v;
  };
  const i64 = () => {
    const v = view.getBigInt64(pos, true);
    pos += 8;
    return v;
  };
  const u32 = () => {
    const v = view.getUint32(pos, true);
    pos += 4;
    return v;
  };
  const f32 = () => {
    const v = view.getFloat32(pos, true);
    pos += 4;
    return v;
  };

  const seq_id = u64();
  const total_rows = u64();
  const visible_rows = u64();
  const x_origin = i64();
  const y_origin = i64();
  const x_min_ns = i64();
  const x_max_ns = i64();
  const y_scale = i64();
  const width_px = u32();
  const height_px = u32();
  const selectivity_bps = view.getUint16(pos, true);
  pos += 2;
  const emdScaled = u32();
  const mean_f64 = view.getFloat64(pos, true);
  pos += 8;

  const q: QuantileSummary = {
    min_i64: i64(),
    p01_i64: i64(),
    p05_i64: i64(),
    p25_i64: i64(),
    p50_i64: i64(),
    p75_i64: i64(),
    p95_i64: i64(),
    p99_i64: i64(),
    max_i64: i64(),
  };

  const histMin = i64();
  const histMax = i64();
  const histTotal = u64();
  const binCount = payload[pos++] ?? 0;
  const outlierCount = payload[pos++] ?? 0;
  const deltaCount = payload[pos++] ?? 0;
  pos += 1; // reserved

  let digest_hex = "";
  for (let i = 0; i < 16; i++) {
    digest_hex += (payload[pos++] ?? 0).toString(16).padStart(2, "0");
  }

  const bins: number[] = [];
  for (let i = 0; i < binCount; i++) {
    bins.push(view.getUint16(pos, true));
    pos += 2;
  }

  const outliers: OutlierWitness[] = [];
  for (let i = 0; i < outlierCount; i++) {
    const row_idx = u32();
    const pixel_col = u32();
    const kindTag = payload[pos++] ?? 0;
    pos += 3;
    const ts_ns = i64();
    const value_i64 = i64();
    outliers.push({
      row_idx,
      pixel_col,
      kind: TAG_TO_OUTLIER[kindTag] ?? "SpikeUp",
      ts_ns,
      value_i64,
    });
  }

  const decoder = new TextDecoder();
  const deltas: CrossFilterDelta[] = [];
  for (let i = 0; i < deltaCount; i++) {
    const dimLen = payload[pos++] ?? 0;
    const dimension = decoder.decode(payload.subarray(pos, pos + dimLen));
    pos += dimLen;
    const rows_removed = u64();
    const selectivity_delta = f32();
    const wasserstein_delta = f32();
    deltas.push({ dimension, rows_removed, selectivity_delta, wasserstein_delta });
  }

  return {
    schema,
    seq_id,
    total_rows,
    visible_rows,
    selectivity_bps,
    x_origin,
    y_origin,
    x_min_ns,
    x_max_ns,
    y_scale,
    width_px,
    height_px,
    quantiles_exact: (flags & 1) !== 0,
    outliers_truncated: (flags & 2) !== 0,
    deltas_truncated: (flags & 4) !== 0,
    mean_f64,
    wasserstein1: emdScaled / 1_000_000,
    q,
    hist: { min: histMin, max: histMax, total: histTotal, bins },
    digest_hex,
    outliers,
    deltas,
  };
}
