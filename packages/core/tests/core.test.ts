import { describe, expect, it } from "vitest";
import {
  MAX_VIEWPORT_SUMMARY_BYTES,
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
});
