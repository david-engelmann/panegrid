import { describe, expect, it } from "vitest";
import {
  MAX_VIEWPORT_SUMMARY_BYTES,
  PANEGRID_WGSL_CROSS_FILTER,
  PANEGRID_WGSL_DW_COMMON,
  PANEGRID_WGSL_M4_SORTED,
  PANEGRID_WGSL_RENDER_M4,
  PANEGRID_WGSL_VIEWPORT_HIST,
  computeM4AndDigest,
  computeNanosecondMicroscope,
  crc32,
  decodePgvpBinary,
  ditherTriangleBlueNoise,
  dwCmp,
  dwFromAbs,
  dwPixelCol,
  dwSub,
  dwToAbs,
  encodeDigestToPgvpBinary,
  encodePgvpBinary,
  generateRebasedDemoChunk,
} from "../src/index.js";

describe("@panegrid/core double-word precision", () => {
  it("distinguishes 1-nanosecond timestamps 24h past a 2026 epoch", () => {
    const origin = 1_797_945_600_000_000_000n;
    const base = origin + 86_400_000_000_000n;
    const t0 = dwFromAbs(base, origin);
    const t1 = dwFromAbs(base + 1n, origin);
    const t9 = dwFromAbs(base + 9n, origin);
    expect(dwCmp(t0, t1)).toBe(-1);
    expect(dwToAbs(t1, origin)).toBe(base + 1n);
    expect(dwSub(t9, t0).lo).toBe(9);
    for (let i = 0; i < 10; i++) {
      expect(dwPixelCol(dwFromAbs(base + BigInt(i), origin), t0, dwFromAbs(base + 10n, origin), 10)).toBe(i);
    }
  });

  it("preserves single-sample flash spike and keeps digest <= 4 KiB", () => {
    const chunk = generateRebasedDemoChunk("chronicle.twin_path.v1", 2048, 42);
    const { buckets, digest } = computeM4AndDigest(chunk, 0, 1, 0xffffffff, 128);
    expect(digest.jsonBytes).toBeLessThanOrEqual(MAX_VIEWPORT_SUMMARY_BYTES);
    expect(digest.visibleRows).toBe(2048);
    expect(buckets.some((b) => b.maxIdx === chunk.spikeRow)).toBe(true);
    expect(digest.outliers.some((o) => o.row_idx === chunk.spikeRow)).toBe(true);
  });

  it("keeps triangular blue-noise dithering bounded in (-1, +1)", () => {
    for (let y = 0; y < 16; y++) {
      for (let x = 0; x < 16; x++) {
        const d = ditherTriangleBlueNoise(x, y);
        expect(d).toBeGreaterThanOrEqual(-1);
        expect(d).toBeLessThanOrEqual(1);
      }
    }
  });

  it("verifies CRC32 and rejects oversized PGVP frames", () => {
    expect(crc32(new TextEncoder().encode("123456789"))).toBe(0xcbf43926);
    expect(() => decodePgvpBinary(new Uint8Array(MAX_VIEWPORT_SUMMARY_BYTES + 1))).toThrow();
  });

  it("proves 1-ns microscope collapses f32 while preserving 20 unique DW columns", () => {
    const samples = computeNanosecondMicroscope();
    expect(samples).toHaveLength(20);
    const uniqueF32 = new Set(samples.map((s) => s.f32CollapsedNs));
    const uniqueCols = new Set(samples.map((s) => s.exactCol));
    expect(uniqueF32.size).toBe(1);
    expect(uniqueCols.size).toBe(20);
    expect(samples.map((s) => s.exactCol)).toEqual(Array.from({ length: 20 }, (_, i) => i));
  });

  it("roundtrips encodePgvpBinary -> decodePgvpBinary with CRC32 and <= 4096 B", () => {
    const chunk = generateRebasedDemoChunk("chronicle.twin_path.v1", 2048, 7);
    const { digest } = computeM4AndDigest(chunk, 0, 1, 0xffffffff, 256);
    const encoded = encodeDigestToPgvpBinary(digest, chunk, 256, 128, 9n);
    expect(encoded.byteLength).toBeLessThanOrEqual(MAX_VIEWPORT_SUMMARY_BYTES);
    expect(encoded.byteLength).toBe(digest.pgvpBinaryBytes);

    const decoded = decodePgvpBinary(encoded);
    expect(decoded.schema).toBe("chronicle.twin_path.v1");
    expect(decoded.seq_id).toBe(9n);
    expect(decoded.total_rows).toBe(2048n);
    expect(decoded.visible_rows).toBe(2048n);
    expect(decoded.q.min_i64.toString()).toBe(digest.minVal);
    expect(decoded.q.max_i64.toString()).toBe(digest.maxVal);
    expect(decoded.outliers.length).toBe(digest.outliers.length);

    // Direct encodePgvpBinary roundtrip including deltas.
    const withDelta = encodePgvpBinary({
      ...decoded,
      deltas: [
        { dimension: "arm_id", rows_removed: 512n, selectivity_delta: -0.25, wasserstein_delta: 0.04 },
      ],
    });
    const decodedDelta = decodePgvpBinary(withDelta);
    expect(decodedDelta.deltas).toHaveLength(1);
    expect(decodedDelta.deltas[0]?.dimension).toBe("arm_id");
    expect(decodedDelta.deltas[0]?.rows_removed).toBe(512n);
  });

  it("preserves spike on zoomed-in sorted window and 262k-row fast path", () => {
    const chunk = generateRebasedDemoChunk("proofmark.roofline_cert.v1", 262_144, 42);
    const { buckets, digest } = computeM4AndDigest(chunk, 0.35, 0.5, 0xffffffff, 320);
    expect(digest.jsonBytes).toBeLessThanOrEqual(MAX_VIEWPORT_SUMMARY_BYTES);
    expect(digest.pgvpBinaryBytes).toBeLessThanOrEqual(MAX_VIEWPORT_SUMMARY_BYTES);
    expect(digest.visibleRows).toBeGreaterThan(30_000);
    expect(digest.visibleRows).toBeLessThan(45_000);
    expect(buckets.some((b) => b.maxIdx === chunk.spikeRow)).toBe(true);
    expect(digest.outliers.some((o) => o.row_idx === chunk.spikeRow)).toBe(true);
  });

  it("exports portable WGSL 1.0 compute and render shaders", () => {
    expect(PANEGRID_WGSL_DW_COMMON).toContain("fn dw_pixel_col");
    expect(PANEGRID_WGSL_CROSS_FILTER).toContain("@compute @workgroup_size(256)");
    expect(PANEGRID_WGSL_M4_SORTED).toContain("struct M4Bucket");
    expect(PANEGRID_WGSL_VIEWPORT_HIST).toContain("global_bins");
    expect(PANEGRID_WGSL_RENDER_M4).toContain("fn vs_main");
    expect(PANEGRID_WGSL_RENDER_M4).toContain("fn fs_main");
  });
});
