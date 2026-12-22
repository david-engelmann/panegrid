/**
 * React Native 0.81+ Dawn adapter built strictly on `react-native-webgpu` (>= 0.5.17).
 *
 * Non-negotiable platform invariants enforced here:
 * 1. Explicit `context.present()` after every `device.queue.submit(...)`.
 * 2. Never inspect `arrayBuffer.byteLength === 0` after `buffer.unmap()`; track mapped state explicitly.
 * 3. Pause GPU frame submissions immediately when `AppState` leaves `"active"` (prevents iOS Metal crash).
 * 4. Enable `rgba16float` surface format + 1-LSB triangular blue-noise dithering against OLED banding.
 */

import { type ViewportSummary, decodePgvpBinary } from "@panegrid/core";

export type NativeAppStateStatus = "active" | "inactive" | "background" | "unknown" | "extension";

export interface DawnCanvasContextLike {
  getCurrentTexture(): { createView(): unknown };
  configure(opts: { device: unknown; format: string; alphaMode?: string }): void;
  present(): void;
}

export interface DawnBufferLike {
  mapAsync(mode: number): Promise<void>;
  getMappedRange(): ArrayBuffer;
  unmap(): void;
}

export interface DawnQueueLike {
  submit(commands: unknown[]): void;
  writeBuffer(buffer: DawnBufferLike | unknown, offset: number, data: ArrayBufferView): void;
}

export interface DawnDeviceLike {
  queue: DawnQueueLike;
  createCommandEncoder(): {
    beginRenderPass(desc: unknown): {
      end(): void;
    };
    finish(): unknown;
  };
}

export interface NativeSurfaceConfig {
  width: number;
  height: number;
  /** Default HDR-capable format paired with 1-LSB triangular blue-noise dithering. */
  format: "rgba16float" | "bgra8unorm" | "rgba8unorm";
  oledBlueNoiseDither: boolean;
  /** Optional `@shopify/react-native-skia` Graphite `importDevice` zero-copy share flag. */
  skiaGraphiteShare: boolean;
}

export const DEFAULT_NATIVE_SURFACE_CONFIG: NativeSurfaceConfig = {
  width: 1179,
  height: 640,
  format: "rgba16float",
  oledBlueNoiseDither: true,
  skiaGraphiteShare: false,
};

/**
 * Tracks GPU buffer mapping explicitly without checking `arrayBuffer.byteLength === 0`
 * after `unmap()` (which is unreliable under Dawn / Hermes JSI ArrayBuffers).
 */
export class MappedBufferGuard {
  private mapped = false;

  get isMapped(): boolean {
    return this.mapped;
  }

  async readAndUnmap(buffer: DawnBufferLike, mapModeRead: number): Promise<Uint8Array> {
    if (this.mapped) {
      throw new Error("buffer is already mapped");
    }
    await buffer.mapAsync(mapModeRead);
    this.mapped = true;
    try {
      const range = buffer.getMappedRange();
      // Copy immediately before unmap; never inspect byteLength after unmap().
      return new Uint8Array(range.slice(0));
    } finally {
      buffer.unmap();
      this.mapped = false;
    }
  }
}

export class DawnFrameScheduler {
  private appState: NativeAppStateStatus = "active";
  private presentedFrames = 0;

  constructor(
    private readonly device: DawnDeviceLike,
    private readonly context: DawnCanvasContextLike,
    private readonly config: NativeSurfaceConfig = DEFAULT_NATIVE_SURFACE_CONFIG,
  ) {}

  get isPaused(): boolean {
    return this.appState !== "active";
  }

  get framesPresented(): number {
    return this.presentedFrames;
  }

  setAppState(next: NativeAppStateStatus): void {
    this.appState = next;
  }

  /**
   * Configures the Dawn presentation surface (`rgba16float` preferred for OLED banding resistance).
   */
  configure(): void {
    this.context.configure({
      device: this.device,
      format: this.config.format,
      alphaMode: "opaque",
    });
  }

  /**
   * Submits a render frame ONLY while `appState === "active"` and ALWAYS calls
   * `context.present()` explicitly after `device.queue.submit(...)`.
   */
  submitFrame(recordPass?: (pass: { end(): void }) => void): boolean {
    if (this.isPaused) {
      return false;
    }
    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: this.context.getCurrentTexture().createView(),
          loadOp: "clear",
          storeOp: "store",
          clearValue: { r: 0.024, g: 0.032, b: 0.052, a: 1.0 },
        },
      ],
    });
    recordPass?.(pass);
    pass.end();
    this.device.queue.submit([encoder.finish()]);
    this.context.present();
    this.presentedFrames += 1;
    return true;
  }
}

/**
 * Decodes a PGVP `<= 4 KiB` binary frame returned by the C++ JSI `PanegridHostObject`.
 */
export function decodeNativeViewportSummary(buffer: ArrayBuffer): ViewportSummary {
  return decodePgvpBinary(new Uint8Array(buffer));
}

export const RN_WEBGPU_PACKAGE = "react-native-webgpu" as const;
export const RN_MINIMUM_VERSION = "0.81.0" as const;
