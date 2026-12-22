import { describe, expect, it, vi } from "vitest";
import pkg from "../package.json" with { type: "json" };
import {
  DEFAULT_NATIVE_SURFACE_CONFIG,
  DawnFrameScheduler,
  MappedBufferGuard,
  type DawnBufferLike,
  type DawnCanvasContextLike,
  type DawnDeviceLike,
} from "../src/index.js";

describe("@panegrid/native Dawn + RN 0.81+ invariants", () => {
  it("depends on react-native-webgpu >= 0.5.17 and never react-native-wgpu", () => {
    const peers = pkg.peerDependencies as Record<string, string>;
    expect(peers["react-native-webgpu"]).toBe(">=0.5.17");
    expect(peers["react-native"]).toBe(">=0.81.0");
    expect("react-native-wgpu" in peers).toBe(false);
    expect(DEFAULT_NATIVE_SURFACE_CONFIG.format).toBe("rgba16float");
    expect(DEFAULT_NATIVE_SURFACE_CONFIG.oledBlueNoiseDither).toBe(true);
  });

  it("calls context.present() explicitly after submit and pauses on background AppState", () => {
    const order: string[] = [];
    const device: DawnDeviceLike = {
      queue: {
        submit: () => order.push("submit"),
        writeBuffer: () => {},
      },
      createCommandEncoder: () => ({
        beginRenderPass: () => ({ end: () => order.push("endPass") }),
        finish: () => ({}),
      }),
    };
    const context: DawnCanvasContextLike = {
      getCurrentTexture: () => ({ createView: () => ({}) }),
      configure: () => order.push("configure"),
      present: () => order.push("present"),
    };

    const scheduler = new DawnFrameScheduler(device, context);
    scheduler.configure();
    expect(scheduler.submitFrame()).toBe(true);
    expect(order).toEqual(["configure", "endPass", "submit", "present"]);
    expect(scheduler.framesPresented).toBe(1);

    // iOS backgrounding MUST pause GPU submissions cleanly.
    scheduler.setAppState("background");
    expect(scheduler.isPaused).toBe(true);
    expect(scheduler.submitFrame()).toBe(false);
    expect(scheduler.framesPresented).toBe(1);

    scheduler.setAppState("inactive");
    expect(scheduler.submitFrame()).toBe(false);

    scheduler.setAppState("active");
    expect(scheduler.submitFrame()).toBe(true);
    expect(scheduler.framesPresented).toBe(2);
  });

  it("tracks mapped state explicitly without checking ArrayBuffer.byteLength === 0 after unmap", async () => {
    const raw = new Uint8Array([10, 20, 30, 40]).buffer;
    const unmap = vi.fn();
    const buf: DawnBufferLike = {
      mapAsync: async () => {},
      getMappedRange: () => raw,
      unmap,
    };
    const guard = new MappedBufferGuard();
    const copy = await guard.readAndUnmap(buf, 1);
    expect(Array.from(copy)).toEqual([10, 20, 30, 40]);
    expect(unmap).toHaveBeenCalledTimes(1);
    expect(guard.isMapped).toBe(false);
  });
});
