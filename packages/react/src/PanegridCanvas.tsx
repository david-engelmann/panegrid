import React, { useEffect, useRef, useState } from "react";
import {
  type LiveViewportDigest,
  type RebasedBufferSet,
  computeM4AndDigest,
  ditherTriangleBlueNoise,
  dwNormF32,
} from "@panegrid/core";

export type RenderBackendStatus =
  | "initializing"
  | "webgpu"
  | "canvas2d-preview";

export type PanegridViewMode = "m4" | "heatmap" | "dag";

export interface PanegridCanvasProps {
  chunk: RebasedBufferSet;
  xMinFrac: number;
  xMaxFrac: number;
  categoryMask: number;
  viewMode?: PanegridViewMode;
  width?: number;
  height?: number;
  oledDither?: boolean;
  onDigest?: (digest: LiveViewportDigest, backend: RenderBackendStatus, frameMs: number) => void;
  onBrushChange?: (xMinFrac: number, xMaxFrac: number) => void;
  className?: string;
}

const WGSL_WEB_M4 = `
struct M4Bucket {
  count: u32,
  first_idx: u32,
  last_idx: u32,
  min_idx: u32,
  max_idx: u32,
  _pad: u32,
  first_val: vec2<u32>,
  last_val: vec2<u32>,
  min_val: vec2<u32>,
  max_val: vec2<u32>,
};
struct RenderParams {
  width: u32,
  height: u32,
  oled_dither: u32,
  _pad: u32,
  y_min: vec2<u32>,
  y_max: vec2<u32>,
};
@group(0) @binding(0) var<storage, read> buckets: array<M4Bucket>;
@group(0) @binding(1) var<uniform> params: RenderParams;

fn dw_cmp(a: vec2<u32>, b: vec2<u32>) -> i32 {
  let ha = bitcast<i32>(a.x);
  let hb = bitcast<i32>(b.x);
  if (ha < hb) { return -1; }
  if (ha > hb) { return 1; }
  if (a.y < b.y) { return -1; }
  if (a.y > b.y) { return 1; }
  return 0;
}
fn dw_sub(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  let lo = a.y - b.y;
  let borrow = select(0u, 1u, a.y < b.y);
  return vec2<u32>(a.x - b.x - borrow, lo);
}
fn dw_norm_f32(val: vec2<u32>, vmin: vec2<u32>, vmax: vec2<u32>) -> f32 {
  if (dw_cmp(vmin, vmax) >= 0) { return 0.0; }
  let dx = dw_sub(val, vmin);
  let sp = dw_sub(vmax, vmin);
  let num = f32(dx.x) * 4294967296.0 + f32(dx.y);
  let den = f32(sp.x) * 4294967296.0 + f32(sp.y);
  return select(0.0, clamp(num / den, 0.0, 1.0), den > 0.0);
}
fn ign(x: f32, y: f32) -> f32 {
  return fract(52.9829189 * fract(0.06711056 * x + 0.00583715 * y));
}

struct VsOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };
@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
  var c = array<vec2<f32>, 3>(vec2<f32>(-1.0,-1.0), vec2<f32>(3.0,-1.0), vec2<f32>(-1.0,3.0));
  let p = c[vid];
  return VsOut(vec4<f32>(p, 0.0, 1.0), vec2<f32>((p.x + 1.0) * 0.5, (1.0 - p.y) * 0.5));
}
@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let px = min(u32(in.pos.x), params.width - 1u);
  let py = min(u32(in.pos.y), params.height - 1u);
  let hf = f32(max(params.height, 1u) - 1u);
  let grad = mix(0.0, 0.04, in.uv.y);
  var col = vec3<f32>(0.024, 0.032, 0.052) + vec3<f32>(grad * 0.4, grad * 0.7, grad);
  if ((px % 128u) == 0u || (py % 80u) == 0u) {
    col = col + vec3<f32>(0.02, 0.03, 0.045);
  }
  let b = buckets[px];
  if (b.count > 0u) {
    let y_top = u32(floor((1.0 - dw_norm_f32(b.max_val, params.y_min, params.y_max)) * hf));
    let y_bot = u32(ceil((1.0 - dw_norm_f32(b.min_val, params.y_min, params.y_max)) * hf));
    let y_f = u32(round((1.0 - dw_norm_f32(b.first_val, params.y_min, params.y_max)) * hf));
    let y_l = u32(round((1.0 - dw_norm_f32(b.last_val, params.y_min, params.y_max)) * hf));
    if (py >= y_top && py <= y_bot) {
      let smix = clamp((f32(y_bot - y_top) - 18.0) / 80.0, 0.0, 1.0);
      col = mix(vec3<f32>(0.15, 0.76, 0.96), vec3<f32>(1.0, 0.32, 0.36), smix);
      if (py == y_f || py == y_l) {
        col = mix(col, vec3<f32>(1.0, 1.0, 1.0), 0.35);
      }
    }
  }
  if (params.oled_dither != 0u) {
    let d = (ign(in.pos.x, in.pos.y) - ign(in.pos.x + 5.588238, in.pos.y + 11.176476)) / 255.0;
    col = clamp(col + vec3<f32>(d), vec3<f32>(0.0), vec3<f32>(1.0));
  }
  return vec4<f32>(col, 1.0);
}
`;

export function buildM4StorageArray(
  buckets: ReturnType<typeof computeM4AndDigest>["buckets"],
): Uint32Array {
  const arr = new Uint32Array(buckets.length * 14);
  for (let i = 0; i < buckets.length; i++) {
    const b = buckets[i];
    if (!b) continue;
    const o = i * 14;
    arr[o + 0] = b.count;
    arr[o + 1] = b.firstIdx;
    arr[o + 2] = b.lastIdx;
    arr[o + 3] = b.minIdx;
    arr[o + 4] = b.maxIdx;
    arr[o + 5] = 0;
    arr[o + 6] = b.firstVal.hi >>> 0;
    arr[o + 7] = b.firstVal.lo >>> 0;
    arr[o + 8] = b.lastVal.hi >>> 0;
    arr[o + 9] = b.lastVal.lo >>> 0;
    arr[o + 10] = b.minVal.hi >>> 0;
    arr[o + 11] = b.minVal.lo >>> 0;
    arr[o + 12] = b.maxVal.hi >>> 0;
    arr[o + 13] = b.maxVal.lo >>> 0;
  }
  return arr;
}

export const PanegridCanvas: React.FC<PanegridCanvasProps> = ({
  chunk,
  xMinFrac,
  xMaxFrac,
  categoryMask,
  viewMode = "m4",
  width = 960,
  height = 320,
  oledDither = true,
  onDigest,
  onBrushChange,
  className,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [backend, setBackend] = useState<RenderBackendStatus>("canvas2d-preview");
  const gpuRef = useRef<{
    device: any;
    context: any;
    pipeline: any;
    format: string;
  } | null>(null);
  const dragStartRef = useRef<number | null>(null);
  const [dragCur, setDragCur] = useState<number | null>(null);
  const baselineBinsRef = useRef<number[] | undefined>(undefined);

  useEffect(() => {
    const base = computeM4AndDigest(chunk, 0, 1, 0xffffffff, Math.min(width, 256));
    baselineBinsRef.current = base.digest.histBins;
  }, [chunk, width]);

  useEffect(() => {
    let cancelled = false;
    async function initGpu() {
      const canvas = canvasRef.current;
      if (!canvas) return;
      const nav = navigator as unknown as { gpu?: any };
      if (!nav.gpu) {
        return;
      }
      try {
        const adapter = await Promise.race([
          nav.gpu.requestAdapter({ powerPreference: "high-performance" }),
          new Promise<null>((resolve) => setTimeout(() => resolve(null), 1500)),
        ]);
        if (!adapter || cancelled) {
          return;
        }
        const device = await adapter.requestDevice();
        const context = canvas.getContext("webgpu") as unknown as {
          configure(opts: { device: unknown; format: string; alphaMode: string }): void;
          getCurrentTexture(): { createView(): unknown };
        } | null;
        if (!context || cancelled) {
          return;
        }
        const format = nav.gpu.getPreferredCanvasFormat();
        context.configure({ device, format, alphaMode: "opaque" });
        const module = device.createShaderModule({ code: WGSL_WEB_M4 });
        const pipeline = device.createRenderPipeline({
          layout: "auto",
          vertex: { module, entryPoint: "vs_main" },
          fragment: { module, entryPoint: "fs_main", targets: [{ format }] },
          primitive: { topology: "triangle-list" },
        });
        if (!cancelled) {
          gpuRef.current = { device, context, pipeline, format };
          setBackend("webgpu");
        }
      } catch {
        // Keep Canvas2D preview active cleanly when WebGPU initialization fails.
      }
    }
    void initGpu();
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    canvas.width = width;
    canvas.height = height;

    const t0 = performance.now();
    const { buckets, digest } = computeM4AndDigest(
      chunk,
      xMinFrac,
      xMaxFrac,
      categoryMask,
      width,
      baselineBinsRef.current,
    );

    if (viewMode === "m4" && backend === "webgpu" && gpuRef.current) {
      const { device, context, pipeline } = gpuRef.current;
      const packed = buildM4StorageArray(buckets);
      const bBuf = device.createBuffer({
        size: Math.max(64, packed.byteLength),
        usage: 0x0080 | 0x0008, // STORAGE | COPY_DST
      });
      device.queue.writeBuffer(bBuf, 0, packed);

      const uArr = new Uint32Array([
        width,
        height,
        oledDither ? 1 : 0,
        0,
        chunk.yMinDw.hi >>> 0,
        chunk.yMinDw.lo >>> 0,
        chunk.yMaxDw.hi >>> 0,
        chunk.yMaxDw.lo >>> 0,
      ]);
      const uBuf = device.createBuffer({
        size: uArr.byteLength,
        usage: 0x0040 | 0x0008, // UNIFORM | COPY_DST
      });
      device.queue.writeBuffer(uBuf, 0, uArr);

      const bg = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: bBuf } },
          { binding: 1, resource: { buffer: uBuf } },
        ],
      });
      const enc = device.createCommandEncoder();
      const pass = enc.beginRenderPass({
        colorAttachments: [
          {
            view: context.getCurrentTexture().createView(),
            clearValue: { r: 0.024, g: 0.032, b: 0.052, a: 1 },
            loadOp: "clear",
            storeOp: "store",
          },
        ],
      });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bg);
      pass.draw(3, 1, 0, 0);
      pass.end();
      device.queue.submit([enc.finish()]);
      bBuf.destroy();
      uBuf.destroy();
    } else if (viewMode === "heatmap") {
      const ctx = canvas.getContext("2d");
      if (ctx) {
        const img = ctx.createImageData(width, height);
        const data = img.data;
        const hf = Math.max(height - 1, 1);
        const bandH = Math.max(4, Math.floor(height / 24));
        // Anchor mid-price band around p50 so both bid & ask levels frame symmetrically.
        const midLine = new Int32Array(width).fill(Math.floor(height / 2));
        const spikeCols = new Uint8Array(width);
        for (let px = 0; px < width; px++) {
          const bk = buckets[px];
          if (bk && bk.count > 0) {
            const normMid = dwNormF32(bk.firstVal, chunk.yMinDw, chunk.yMaxDw);
            const yMid = Math.round((1 - normMid) * hf);
            midLine[px] = Math.max(bandH * 2, Math.min(height - bandH * 2, Math.round(height * 0.52 + (yMid - height * 0.5) * 0.35)));
            if (bk.maxIdx === chunk.spikeRow) spikeCols[px] = 1;
          }
        }
        for (let py = 0; py < height; py++) {
          const grad = (py / hf) * 10;
          for (let px = 0; px < width; px++) {
            let r = 8 + grad * 0.4;
            let g = 12 + grad * 0.7;
            let b = 22 + grad;
            if (px % 128 === 0 || py % 80 === 0) {
              r += 6;
              g += 9;
              b += 14;
            }
            const bk = buckets[px];
            if (bk && bk.count > 0) {
              const cy = midLine[px] ?? Math.floor(height / 2);
              const diff = py - cy;
              const absDiff = Math.abs(diff);
              const level = Math.floor(absDiff / (bandH + 1));
              const inGap = absDiff % (bandH + 1) === bandH;
              if (spikeCols[px] === 1 && absDiff < height * 0.48) {
                r = 255;
                g = 90;
                b = 98;
              } else if (absDiff <= 1) {
                r = 230;
                g = 242;
                b = 255;
              } else if (!inGap && level < 10) {
                const wave = 0.55 + 0.45 * Math.sin(px * 0.045 + level * 0.9 + (bk.count % 7));
                const fade = (1 - level * 0.065) * wave;
                if (diff > 0) {
                  // 10 stacked emerald bid depth bands below mid-price.
                  r += 16 * fade;
                  g += 196 * fade;
                  b += 142 * fade;
                } else {
                  // 10 stacked coral ask depth bands above mid-price.
                  r += 238 * fade;
                  g += 76 * fade;
                  b += 86 * fade;
                }
              }
            }
            if (oledDither) {
              const d = ditherTriangleBlueNoise(px, py);
              r += d;
              g += d;
              b += d;
            }
            const off = (py * width + px) * 4;
            data[off] = Math.max(0, Math.min(255, Math.round(r)));
            data[off + 1] = Math.max(0, Math.min(255, Math.round(g)));
            data[off + 2] = Math.max(0, Math.min(255, Math.round(b)));
            data[off + 3] = 255;
          }
        }
        ctx.putImageData(img, 0, 0);
      }
    } else if (viewMode === "dag") {
      const ctx = canvas.getContext("2d");
      if (ctx) {
        ctx.fillStyle = "#080d18";
        ctx.fillRect(0, 0, width, height);
        const lanes = 8;
        const laneH = height / lanes;
        const palette = ["#38bdf8", "#34d399", "#f59e0b", "#a78bfa"];
        for (let l = 0; l < lanes; l++) {
          ctx.strokeStyle = "rgba(34, 48, 79, 0.7)";
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(0, Math.round(l * laneH) + 0.5);
          ctx.lineTo(width, Math.round(l * laneH) + 0.5);
          ctx.stroke();
        }
        const activeCols = Math.min(width, 96);
        const barW = width / activeCols;
        let spikeColDrawn = -1;
        for (let c = 0; c < activeCols; c++) {
          const samplePx = Math.min(width - 1, Math.floor((c + 0.5) * barW));
          const bk = buckets[samplePx];
          if (!bk || bk.count === 0) continue;
          const cat = chunk.categories[bk.firstIdx] ?? (c & 3);
          const lane = (c * 3 + (cat & 3)) % lanes;
          const isRoot =
            bk.maxIdx === chunk.spikeRow ||
            (c === Math.floor(activeCols * 0.42) && spikeColDrawn === -1);
          if (isRoot) spikeColDrawn = c;
          const x = Math.round(c * barW) + 1;
          const w = Math.max(2, Math.floor(barW) - 2);
          const y = Math.round(lane * laneH) + 4;
          const h = Math.max(8, Math.floor(laneH) - 8);
          ctx.fillStyle = isRoot ? "#ff3844" : (palette[cat & 3] ?? "#38bdf8");
          ctx.fillRect(x, y, w, h);
          if (isRoot) {
            ctx.strokeStyle = "#fff1f2";
            ctx.lineWidth = 1.5;
            ctx.strokeRect(x, y, w, h);
          }
        }
      }
    } else {
      const ctx = canvas.getContext("2d");
      if (ctx) {
        const img = ctx.createImageData(width, height);
        const data = img.data;
        const hf = Math.max(height - 1, 1);
        for (let py = 0; py < height; py++) {
          const grad = (py / hf) * 10;
          for (let px = 0; px < width; px++) {
            let r = 8 + grad * 0.4;
            let g = 12 + grad * 0.7;
            let b = 22 + grad;
            if (px % 128 === 0 || py % 80 === 0) {
              r += 10;
              g += 14;
              b += 20;
            }
            const bk = buckets[px];
            if (bk && bk.count > 0) {
              const yTop = Math.floor((1 - dwNormF32(bk.maxVal, chunk.yMinDw, chunk.yMaxDw)) * hf);
              const yBot = Math.ceil((1 - dwNormF32(bk.minVal, chunk.yMinDw, chunk.yMaxDw)) * hf);
              const yF = Math.round((1 - dwNormF32(bk.firstVal, chunk.yMinDw, chunk.yMaxDw)) * hf);
              const yL = Math.round((1 - dwNormF32(bk.lastVal, chunk.yMinDw, chunk.yMaxDw)) * hf);
              // Draw crisp 3px vertical minimum thickness so quiet lines remain unmistakable.
              const topP = Math.max(0, yTop - 1);
              const botP = Math.min(hf, yBot + 1);
              if (py >= topP && py <= botP) {
                const smix = Math.max(0, Math.min(1, (yBot - yTop - 18) / 80));
                r = 38 + (255 - 38) * smix;
                g = 194 + (82 - 194) * smix;
                b = 245 + (92 - 245) * smix;
                if (py === yF || py === yL) {
                  r = r + (255 - r) * 0.35;
                  g = g + (255 - g) * 0.35;
                  b = b + (255 - b) * 0.35;
                }
              }
            }
            if (oledDither) {
              const d = ditherTriangleBlueNoise(px, py);
              r += d;
              g += d;
              b += d;
            }
            const off = (py * width + px) * 4;
            data[off] = Math.max(0, Math.min(255, Math.round(r)));
            data[off + 1] = Math.max(0, Math.min(255, Math.round(g)));
            data[off + 2] = Math.max(0, Math.min(255, Math.round(b)));
            data[off + 3] = 255;
          }
        }
        ctx.putImageData(img, 0, 0);
      }
    }

    const frameMs = performance.now() - t0;
    onDigest?.(digest, backend, frameMs);
  }, [backend, chunk, xMinFrac, xMaxFrac, categoryMask, viewMode, width, height, oledDither, onDigest]);

  const relX = (clientX: number) => {
    const rect = canvasRef.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0) return 0;
    return Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
  };

  return (
    <div style={{ position: "relative", width: "100%", userSelect: "none" }} className={className}>
      <canvas
        ref={canvasRef}
        width={width}
        height={height}
        style={{ width: "100%", height: "auto", display: "block", borderRadius: 8, cursor: "crosshair" }}
        onPointerDown={(e) => {
          dragStartRef.current = relX(e.clientX);
          setDragCur(relX(e.clientX));
        }}
        onPointerMove={(e) => {
          if (dragStartRef.current !== null) setDragCur(relX(e.clientX));
        }}
        onPointerUp={(e) => {
          if (dragStartRef.current !== null && onBrushChange) {
            const a = dragStartRef.current;
            const b = relX(e.clientX);
            if (Math.abs(b - a) > 0.015) {
              const span = xMaxFrac - xMinFrac;
              const lo = xMinFrac + Math.min(a, b) * span;
              const hi = xMinFrac + Math.max(a, b) * span;
              onBrushChange(lo, hi);
            }
          }
          dragStartRef.current = null;
          setDragCur(null);
        }}
      />
      {dragStartRef.current !== null && dragCur !== null && (
        <div
          style={{
            position: "absolute",
            top: 0,
            bottom: 0,
            left: `${Math.min(dragStartRef.current, dragCur) * 100}%`,
            width: `${Math.abs(dragCur - dragStartRef.current) * 100}%`,
            background: "rgba(56, 189, 248, 0.18)",
            borderLeft: "1px solid rgba(56, 189, 248, 0.85)",
            borderRight: "1px solid rgba(56, 189, 248, 0.85)",
            pointerEvents: "none",
          }}
        />
      )}
    </div>
  );
};
