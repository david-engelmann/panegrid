import { describe, expect, it } from "vitest";
import { computeM4AndDigest, generateRebasedDemoChunk } from "@panegrid/core";
import { buildM4StorageArray } from "../src/index.js";

describe("@panegrid/react M4 GPU packing", () => {
  it("packs M4 buckets into 14-u32 (56-byte) aligned WGSL storage layout", () => {
    const chunk = generateRebasedDemoChunk("trammel.step_trace.v1", 512, 11);
    const { buckets } = computeM4AndDigest(chunk, 0, 1, 0xffffffff, 64);
    const packed = buildM4StorageArray(buckets);
    expect(packed.length).toBe(64 * 14);
    const spikeCol = buckets.findIndex((b) => b.maxIdx === chunk.spikeRow);
    expect(spikeCol).toBeGreaterThanOrEqual(0);
    expect(packed[spikeCol * 14 + 4]).toBe(chunk.spikeRow);
  });
});
