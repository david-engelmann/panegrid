import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  type LiveViewportDigest,
  type M4BucketJs,
  PANEGRID_WGSL_CROSS_FILTER,
  PANEGRID_WGSL_M4_SORTED,
  PANEGRID_WGSL_RENDER_M4,
  PANEGRID_WGSL_VIEWPORT_HIST,
  type RebasedBufferSet,
  buildDigestFromGpuReadback,
  computeM4AndDigest,
  ditherTriangleBlueNoise,
  dwFromDeltaBigInt,
  dwNormF32,
  dwToAbs,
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
  highlightCol?: number | null;
  onDigest?: (digest: LiveViewportDigest, backend: RenderBackendStatus, frameMs: number) => void;
  onBrushChange?: (xMinFrac: number, xMaxFrac: number) => void;
  onResetBrush?: () => void;
  className?: string;
}

const GPU_USAGE_COPY_SRC = 0x0004;
const GPU_USAGE_COPY_DST = 0x0008;
const GPU_USAGE_MAP_READ = 0x0001;
const GPU_USAGE_UNIFORM = 0x0040;
const GPU_USAGE_STORAGE = 0x0080;
const GPU_MAP_READ = 0x0001;

export function buildM4StorageArray(buckets: M4BucketJs[]): Uint32Array {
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

export function unpackM4StorageArray(arr: Uint32Array, width: number): M4BucketJs[] {
  const out: M4BucketJs[] = new Array(width);
  for (let i = 0; i < width; i++) {
    const o = i * 14;
    out[i] = {
      count: arr[o + 0] ?? 0,
      firstIdx: arr[o + 1] ?? 0,
      lastIdx: arr[o + 2] ?? 0,
      minIdx: arr[o + 3] ?? 0,
      maxIdx: arr[o + 4] ?? 0,
      firstVal: { hi: arr[o + 6] ?? 0, lo: arr[o + 7] ?? 0 },
      lastVal: { hi: arr[o + 8] ?? 0, lo: arr[o + 9] ?? 0 },
      minVal: { hi: arr[o + 10] ?? 0, lo: arr[o + 11] ?? 0 },
      maxVal: { hi: arr[o + 12] ?? 0, lo: arr[o + 13] ?? 0 },
    };
  }
  return out;
}

interface GpuPipelineState {
  device: any;
  context: any;
  format: string;
  crossFilterPipeline: any;
  m4SortedPipeline: any;
  histPipeline: any;
  renderM4Pipeline: any;
}

interface GpuResidentBuffers {
  chunkRef: RebasedBufferSet;
  rowCount: number;
  wordCount: number;
  xBuf: any;
  yBuf: any;
  catBuf: any;
  maskBuf: any;
  visCountBuf: any;
}

interface HoverState {
  relX: number;
  relY: number;
  col: number;
  count: number;
  tsNs: string;
  minVal: string;
  maxVal: string;
  isSpike: boolean;
  spikeRow: number;
}

function renderCanvas2d(
  canvas: HTMLCanvasElement,
  chunk: RebasedBufferSet,
  buckets: M4BucketJs[],
  viewMode: PanegridViewMode,
  width: number,
  height: number,
  oledDither: boolean,
) {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  if (viewMode === "heatmap") {
    const img = ctx.createImageData(width, height);
    const data = img.data;
    const hf = Math.max(height - 1, 1);
    const bandH = Math.max(4, Math.floor(height / 24));
    const midLine = new Int32Array(width).fill(Math.floor(height / 2));
    const spikeCols = new Uint8Array(width);
    for (let px = 0; px < width; px++) {
      const bk = buckets[px];
      if (bk && bk.count > 0) {
        const normMid = dwNormF32(bk.firstVal, chunk.yMinDw, chunk.yMaxDw);
        const yMid = Math.round((1 - normMid) * hf);
        midLine[px] = Math.max(
          bandH * 2,
          Math.min(height - bandH * 2, Math.round(height * 0.52 + (yMid - height * 0.5) * 0.35)),
        );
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
              r += 16 * fade;
              g += 196 * fade;
              b += 142 * fade;
            } else {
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
    return;
  }

  if (viewMode === "dag") {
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
    return;
  }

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

function destroyResident(res: GpuResidentBuffers | null) {
  if (!res) return;
  res.xBuf?.destroy?.();
  res.yBuf?.destroy?.();
  res.catBuf?.destroy?.();
  res.maskBuf?.destroy?.();
  res.visCountBuf?.destroy?.();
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
  highlightCol = null,
  onDigest,
  onBrushChange,
  onResetBrush,
  className,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [backend, setBackend] = useState<RenderBackendStatus>("canvas2d-preview");
  const gpuRef = useRef<GpuPipelineState | null>(null);
  const residentRef = useRef<GpuResidentBuffers | null>(null);
  const frameSeqRef = useRef<number>(0);
  const latestBucketsRef = useRef<M4BucketJs[]>([]);

  const dragStartRef = useRef<number | null>(null);
  const dragModeRef = useRef<"brush" | "pan">("brush");
  const panOriginRef = useRef<{ lo: number; hi: number; startX: number } | null>(null);
  const [dragCur, setDragCur] = useState<number | null>(null);
  const [hover, setHover] = useState<HoverState | null>(null);
  const baselineBinsRef = useRef<number[] | undefined>(undefined);

  useEffect(() => {
    const base = computeM4AndDigest(chunk, 0, 1, 0xffffffff, Math.min(width, 256), undefined, height);
    baselineBinsRef.current = base.digest.histBins;
  }, [chunk, width, height]);

  // Initialize Browser WebGPU with all 4 real compute/render WGSL pipelines.
  useEffect(() => {
    let cancelled = false;
    async function initGpu() {
      const canvas = canvasRef.current;
      if (!canvas) return;
      const nav = navigator as unknown as { gpu?: any };
      if (!nav.gpu) return;
      try {
        const adapter = await Promise.race([
          nav.gpu.requestAdapter({ powerPreference: "high-performance" }),
          new Promise<null>((resolve) => setTimeout(() => resolve(null), 1500)),
        ]);
        if (!adapter || cancelled) return;
        const device = await adapter.requestDevice();
        const context = canvas.getContext("webgpu") as unknown as {
          configure(opts: { device: unknown; format: string; alphaMode: string }): void;
          getCurrentTexture(): { createView(): unknown };
        } | null;
        if (!context || cancelled) return;
        const format = nav.gpu.getPreferredCanvasFormat();
        context.configure({ device, format, alphaMode: "opaque" });

        const cfMod = device.createShaderModule({ code: PANEGRID_WGSL_CROSS_FILTER });
        const m4Mod = device.createShaderModule({ code: PANEGRID_WGSL_M4_SORTED });
        const histMod = device.createShaderModule({ code: PANEGRID_WGSL_VIEWPORT_HIST });
        const renderMod = device.createShaderModule({ code: PANEGRID_WGSL_RENDER_M4 });

        const [crossFilterPipeline, m4SortedPipeline, histPipeline, renderM4Pipeline] =
          await Promise.all([
            device.createComputePipelineAsync({
              layout: "auto",
              compute: { module: cfMod, entryPoint: "main" },
            }),
            device.createComputePipelineAsync({
              layout: "auto",
              compute: { module: m4Mod, entryPoint: "main" },
            }),
            device.createComputePipelineAsync({
              layout: "auto",
              compute: { module: histMod, entryPoint: "main" },
            }),
            device.createRenderPipelineAsync({
              layout: "auto",
              vertex: { module: renderMod, entryPoint: "vs_main" },
              fragment: { module: renderMod, entryPoint: "fs_main", targets: [{ format }] },
              primitive: { topology: "triangle-list" },
            }),
          ]);

        if (!cancelled) {
          gpuRef.current = {
            device,
            context,
            format,
            crossFilterPipeline,
            m4SortedPipeline,
            histPipeline,
            renderM4Pipeline,
          };
          setBackend("webgpu");
        }
      } catch {
        // Keep Canvas2D preview cleanly active when WebGPU is unsupported or fails.
      }
    }
    void initGpu();
    return () => {
      cancelled = true;
      destroyResident(residentRef.current);
      residentRef.current = null;
    };
  }, []);

  // Attach non-passive wheel listener for cursor-centered nanosecond zoom.
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !onBrushChange) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const rect = canvas.getBoundingClientRect();
      if (rect.width <= 0) return;
      const anchor = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
      const span = xMaxFrac - xMinFrac;
      const factor = e.deltaY < 0 ? 0.8 : 1.25;
      const nextSpan = Math.max(1e-6, Math.min(1, span * factor));
      const anchorPos = xMinFrac + anchor * span;
      let nextLo = anchorPos - anchor * nextSpan;
      let nextHi = nextLo + nextSpan;
      if (nextLo < 0) {
        nextLo = 0;
        nextHi = nextSpan;
      }
      if (nextHi > 1) {
        nextHi = 1;
        nextLo = 1 - nextSpan;
      }
      onBrushChange(nextLo, nextHi);
    };
    canvas.addEventListener("wheel", onWheel, { passive: false });
    return () => canvas.removeEventListener("wheel", onWheel);
  }, [xMinFrac, xMaxFrac, onBrushChange]);

  // Execute real WebGPU compute->render pipeline for M4 (or fast CPU + Canvas2D preview).
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    canvas.width = width;
    canvas.height = height;

    const seq = ++frameSeqRef.current;
    const t0 = performance.now();

    const useWebGpuCompute =
      viewMode === "m4" &&
      backend === "webgpu" &&
      gpuRef.current !== null &&
      chunk.xSorted !== false;

    if (useWebGpuCompute && gpuRef.current) {
      const gpu = gpuRef.current;
      const { device, context } = gpu;
      try {
        // Upload chunk storage buffers once per chunk swap.
        let res = residentRef.current;
        if (!res || res.chunkRef !== chunk) {
          destroyResident(res);
          const wordCount = Math.ceil(chunk.rowCount / 32);
          const xBuf = device.createBuffer({
            size: Math.max(16, chunk.xDw.byteLength),
            usage: GPU_USAGE_STORAGE | GPU_USAGE_COPY_DST,
          });
          const yBuf = device.createBuffer({
            size: Math.max(16, chunk.yDw.byteLength),
            usage: GPU_USAGE_STORAGE | GPU_USAGE_COPY_DST,
          });
          const catBuf = device.createBuffer({
            size: Math.max(16, chunk.categories.byteLength),
            usage: GPU_USAGE_STORAGE | GPU_USAGE_COPY_DST,
          });
          const maskBuf = device.createBuffer({
            size: Math.max(16, wordCount * 4),
            usage: GPU_USAGE_STORAGE,
          });
          const visCountBuf = device.createBuffer({
            size: 16,
            usage: GPU_USAGE_STORAGE | GPU_USAGE_COPY_DST | GPU_USAGE_COPY_SRC,
          });
          device.queue.writeBuffer(xBuf, 0, chunk.xDw);
          device.queue.writeBuffer(yBuf, 0, chunk.yDw);
          device.queue.writeBuffer(catBuf, 0, chunk.categories);
          res = {
            chunkRef: chunk,
            rowCount: chunk.rowCount,
            wordCount,
            xBuf,
            yBuf,
            catBuf,
            maskBuf,
            visCountBuf,
          };
          residentRef.current = res;
        }

        const loF = Math.max(0, Math.min(1, xMinFrac));
        const hiF = Math.max(loF + 1e-6, Math.min(1, xMaxFrac));
        const xSpanBig = (BigInt(chunk.xMaxDw.hi >>> 0) << 32n) | BigInt(chunk.xMaxDw.lo >>> 0);
        const xMinBig = BigInt(Math.floor(Number(xSpanBig) * loF));
        const xMaxBig = BigInt(Math.min(Number(xSpanBig), Math.ceil(Number(xSpanBig) * hiF)));
        const xMinDw = dwFromDeltaBigInt(xMinBig);
        const xMaxDw = dwFromDeltaBigInt(xMaxBig > xMinBig ? xMaxBig : xMinBig + 1n);

        // Zero visible counter & histogram bins before dispatching.
        device.queue.writeBuffer(res.visCountBuf, 0, new Uint32Array(4));

        const filterParams = new Uint32Array([
          res.rowCount,
          res.wordCount,
          0,
          0,
          xMinDw.hi >>> 0,
          xMinDw.lo >>> 0,
          xMaxDw.hi >>> 0,
          xMaxDw.lo >>> 0,
          chunk.yMinDw.hi >>> 0,
          chunk.yMinDw.lo >>> 0,
          chunk.yMaxDw.hi >>> 0,
          chunk.yMaxDw.lo >>> 0,
          categoryMask >>> 0,
          0,
          0,
          0,
        ]);
        const filterUbuf = device.createBuffer({
          size: filterParams.byteLength,
          usage: GPU_USAGE_UNIFORM | GPU_USAGE_COPY_DST,
        });
        device.queue.writeBuffer(filterUbuf, 0, filterParams);

        const m4Params = new Uint32Array([
          res.rowCount,
          width,
          0,
          0,
          xMinDw.hi >>> 0,
          xMinDw.lo >>> 0,
          xMaxDw.hi >>> 0,
          xMaxDw.lo >>> 0,
        ]);
        const m4Ubuf = device.createBuffer({
          size: m4Params.byteLength,
          usage: GPU_USAGE_UNIFORM | GPU_USAGE_COPY_DST,
        });
        device.queue.writeBuffer(m4Ubuf, 0, m4Params);

        const histParams = new Uint32Array([
          res.rowCount,
          64,
          0,
          0,
          chunk.yMinDw.hi >>> 0,
          chunk.yMinDw.lo >>> 0,
          chunk.yMaxDw.hi >>> 0,
          chunk.yMaxDw.lo >>> 0,
        ]);
        const histUbuf = device.createBuffer({
          size: histParams.byteLength,
          usage: GPU_USAGE_UNIFORM | GPU_USAGE_COPY_DST,
        });
        device.queue.writeBuffer(histUbuf, 0, histParams);

        // RenderParams = 80 bytes (20 x 4-byte slots).
        const rBuf = new ArrayBuffer(80);
        const rU32 = new Uint32Array(rBuf);
        const rF32 = new Float32Array(rBuf);
        rU32[0] = width;
        rU32[1] = height;
        rU32[2] = oledDither ? 1 : 0;
        rU32[3] = 0;
        rU32[4] = chunk.yMinDw.hi >>> 0;
        rU32[5] = chunk.yMinDw.lo >>> 0;
        rU32[6] = chunk.yMaxDw.hi >>> 0;
        rU32[7] = chunk.yMaxDw.lo >>> 0;
        // bg_color (offset 32 = float idx 8)
        rF32[8] = 0.024; rF32[9] = 0.032; rF32[10] = 0.052; rF32[11] = 1.0;
        // envelope_color (offset 48 = float idx 12)
        rF32[12] = 0.15; rF32[13] = 0.76; rF32[14] = 0.96; rF32[15] = 1.0;
        // spike_color (offset 64 = float idx 16)
        rF32[16] = 1.0; rF32[17] = 0.32; rF32[18] = 0.36; rF32[19] = 1.0;
        const renderUbuf = device.createBuffer({
          size: 80,
          usage: GPU_USAGE_UNIFORM | GPU_USAGE_COPY_DST,
        });
        device.queue.writeBuffer(renderUbuf, 0, rBuf);

        const bucketsByteLen = Math.max(64, width * 56);
        const bucketsBuf = device.createBuffer({
          size: bucketsByteLen,
          usage: GPU_USAGE_STORAGE | GPU_USAGE_COPY_SRC,
        });
        const histBuf = device.createBuffer({
          size: 256,
          usage: GPU_USAGE_STORAGE | GPU_USAGE_COPY_DST | GPU_USAGE_COPY_SRC,
        });
        device.queue.writeBuffer(histBuf, 0, new Uint32Array(64));

        const stageBuckets = device.createBuffer({
          size: bucketsByteLen,
          usage: GPU_USAGE_MAP_READ | GPU_USAGE_COPY_DST,
        });
        const stageHist = device.createBuffer({
          size: 256,
          usage: GPU_USAGE_MAP_READ | GPU_USAGE_COPY_DST,
        });
        const stageVis = device.createBuffer({
          size: 16,
          usage: GPU_USAGE_MAP_READ | GPU_USAGE_COPY_DST,
        });

        const cfBg = device.createBindGroup({
          layout: gpu.crossFilterPipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: res.xBuf } },
            { binding: 1, resource: { buffer: res.yBuf } },
            { binding: 2, resource: { buffer: res.catBuf } },
            { binding: 3, resource: { buffer: filterUbuf } },
            { binding: 4, resource: { buffer: res.maskBuf } },
            { binding: 5, resource: { buffer: res.visCountBuf } },
          ],
        });
        const m4Bg = device.createBindGroup({
          layout: gpu.m4SortedPipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: res.xBuf } },
            { binding: 1, resource: { buffer: res.yBuf } },
            { binding: 2, resource: { buffer: res.maskBuf } },
            { binding: 3, resource: { buffer: m4Ubuf } },
            { binding: 4, resource: { buffer: bucketsBuf } },
          ],
        });
        const histBg = device.createBindGroup({
          layout: gpu.histPipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: res.yBuf } },
            { binding: 1, resource: { buffer: res.maskBuf } },
            { binding: 2, resource: { buffer: histUbuf } },
            { binding: 3, resource: { buffer: histBuf } },
          ],
        });
        const renderBg = device.createBindGroup({
          layout: gpu.renderM4Pipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: bucketsBuf } },
            { binding: 1, resource: { buffer: renderUbuf } },
          ],
        });

        const rowWg = Math.ceil(res.rowCount / 256);
        const enc = device.createCommandEncoder();
        const cpass = enc.beginComputePass();
        cpass.setPipeline(gpu.crossFilterPipeline);
        cpass.setBindGroup(0, cfBg);
        cpass.dispatchWorkgroups(rowWg, 1, 1);

        cpass.setPipeline(gpu.m4SortedPipeline);
        cpass.setBindGroup(0, m4Bg);
        cpass.dispatchWorkgroups(width, 1, 1);

        cpass.setPipeline(gpu.histPipeline);
        cpass.setBindGroup(0, histBg);
        cpass.dispatchWorkgroups(rowWg, 1, 1);
        cpass.end();

        const rpass = enc.beginRenderPass({
          colorAttachments: [
            {
              view: context.getCurrentTexture().createView(),
              clearValue: { r: 0.024, g: 0.032, b: 0.052, a: 1 },
              loadOp: "clear",
              storeOp: "store",
            },
          ],
        });
        rpass.setPipeline(gpu.renderM4Pipeline);
        rpass.setBindGroup(0, renderBg);
        rpass.draw(3, 1, 0, 0);
        rpass.end();

        enc.copyBufferToBuffer(bucketsBuf, 0, stageBuckets, 0, bucketsByteLen);
        enc.copyBufferToBuffer(histBuf, 0, stageHist, 0, 256);
        enc.copyBufferToBuffer(res.visCountBuf, 0, stageVis, 0, 16);

        device.queue.submit([enc.finish()]);

        // Cleanup transient GPU buffers asynchronously after readback completes.
        void Promise.all([
          stageBuckets.mapAsync(GPU_MAP_READ),
          stageHist.mapAsync(GPU_MAP_READ),
          stageVis.mapAsync(GPU_MAP_READ),
        ])
          .then(() => {
            const bRaw = new Uint32Array(stageBuckets.getMappedRange().slice(0));
            const hRaw = new Uint32Array(stageHist.getMappedRange().slice(0));
            const vRaw = new Uint32Array(stageVis.getMappedRange().slice(0));
            stageBuckets.unmap();
            stageHist.unmap();
            stageVis.unmap();
            const buckets = unpackM4StorageArray(bRaw, width);
            const histBins = Array.from(hRaw);
            const visibleRows = vRaw[0] ?? 0;

            if (frameSeqRef.current === seq) {
              latestBucketsRef.current = buckets;
              const digest = buildDigestFromGpuReadback(
                chunk,
                buckets,
                histBins,
                visibleRows,
                xMinDw,
                xMaxDw,
                width,
                height,
                baselineBinsRef.current,
              );
              const frameMs = performance.now() - t0;
              onDigest?.(digest, "webgpu", frameMs);
            }
          })
          .catch(() => {
            // Silently ignore canceled readbacks on rapid viewport changes.
          })
          .finally(() => {
            filterUbuf.destroy();
            m4Ubuf.destroy();
            histUbuf.destroy();
            renderUbuf.destroy();
            bucketsBuf.destroy();
            histBuf.destroy();
            stageBuckets.destroy();
            stageHist.destroy();
            stageVis.destroy();
          });
        return;
      } catch {
        // Fall through cleanly to Canvas2D compatibility preview on GPU error.
      }
    }

    const { buckets, digest } = computeM4AndDigest(
      chunk,
      xMinFrac,
      xMaxFrac,
      categoryMask,
      width,
      baselineBinsRef.current,
      height,
    );
    latestBucketsRef.current = buckets;
    renderCanvas2d(canvas, chunk, buckets, viewMode, width, height, oledDither);
    const frameMs = performance.now() - t0;
    onDigest?.(digest, backend, frameMs);
  }, [backend, chunk, xMinFrac, xMaxFrac, categoryMask, viewMode, width, height, oledDither, onDigest]);

  const relCoords = useCallback((clientX: number, clientY: number) => {
    const rect = canvasRef.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0 || rect.height <= 0) return { rx: 0, ry: 0 };
    return {
      rx: Math.max(0, Math.min(1, (clientX - rect.left) / rect.width)),
      ry: Math.max(0, Math.min(1, (clientY - rect.top) / rect.height)),
    };
  }, []);

  const updateHover = useCallback(
    (clientX: number, clientY: number) => {
      const { rx, ry } = relCoords(clientX, clientY);
      const col = Math.min(width - 1, Math.max(0, Math.floor(rx * width)));
      const b = latestBucketsRef.current[col];
      if (!b || b.count === 0) {
        setHover(null);
        return;
      }
      const xIdx = b.maxIdx === chunk.spikeRow ? b.maxIdx : b.firstIdx;
      const xDw = { hi: chunk.xDw[xIdx * 2] ?? 0, lo: chunk.xDw[xIdx * 2 + 1] ?? 0 };
      const tsNs = dwToAbs(xDw, chunk.xOriginI64).toString();
      const minVal = dwToAbs(b.minVal, chunk.yOriginI64).toString();
      const maxVal = dwToAbs(b.maxVal, chunk.yOriginI64).toString();
      setHover({
        relX: rx,
        relY: ry,
        col,
        count: b.count,
        tsNs,
        minVal,
        maxVal,
        isSpike: b.maxIdx === chunk.spikeRow,
        spikeRow: b.maxIdx,
      });
    },
    [chunk, relCoords, width],
  );

  const highlightPct =
    highlightCol !== null && highlightCol >= 0 && highlightCol < width
      ? ((highlightCol + 0.5) / width) * 100
      : null;

  return (
    <div style={{ position: "relative", width: "100%", userSelect: "none" }} className={className}>
      <canvas
        ref={canvasRef}
        width={width}
        height={height}
        style={{
          width: "100%",
          height: "auto",
          display: "block",
          borderRadius: 8,
          cursor: dragModeRef.current === "pan" && dragStartRef.current !== null ? "grabbing" : "crosshair",
        }}
        onPointerDown={(e) => {
          const { rx } = relCoords(e.clientX, e.clientY);
          dragStartRef.current = rx;
          if (e.shiftKey) {
            dragModeRef.current = "pan";
            panOriginRef.current = { lo: xMinFrac, hi: xMaxFrac, startX: rx };
            setDragCur(null);
          } else {
            dragModeRef.current = "brush";
            panOriginRef.current = null;
            setDragCur(rx);
          }
        }}
        onPointerMove={(e) => {
          const { rx } = relCoords(e.clientX, e.clientY);
          if (dragStartRef.current !== null && dragModeRef.current === "pan" && panOriginRef.current && onBrushChange) {
            const { lo, hi, startX } = panOriginRef.current;
            const span = hi - lo;
            const delta = -(rx - startX) * span;
            let nextLo = lo + delta;
            let nextHi = nextLo + span;
            if (nextLo < 0) {
              nextLo = 0;
              nextHi = span;
            }
            if (nextHi > 1) {
              nextHi = 1;
              nextLo = 1 - span;
            }
            onBrushChange(nextLo, nextHi);
          } else if (dragStartRef.current !== null) {
            setDragCur(rx);
          }
          updateHover(e.clientX, e.clientY);
        }}
        onPointerUp={(e) => {
          if (dragStartRef.current !== null && dragModeRef.current === "brush" && onBrushChange) {
            const a = dragStartRef.current;
            const { rx: b } = relCoords(e.clientX, e.clientY);
            if (Math.abs(b - a) > 0.015) {
              const span = xMaxFrac - xMinFrac;
              const lo = xMinFrac + Math.min(a, b) * span;
              const hi = xMinFrac + Math.max(a, b) * span;
              onBrushChange(lo, hi);
            }
          }
          dragStartRef.current = null;
          panOriginRef.current = null;
          setDragCur(null);
        }}
        onPointerLeave={() => {
          setHover(null);
          dragStartRef.current = null;
          panOriginRef.current = null;
          setDragCur(null);
        }}
        onDoubleClick={() => {
          if (onResetBrush) {
            onResetBrush();
          } else {
            onBrushChange?.(0, 1);
          }
        }}
      />

      {highlightPct !== null && (
        <div
          style={{
            position: "absolute",
            top: 0,
            bottom: 0,
            left: `${highlightPct}%`,
            width: 2,
            background: "rgba(255, 86, 94, 0.9)",
            boxShadow: "0 0 10px rgba(255, 86, 94, 0.75)",
            pointerEvents: "none",
          }}
        />
      )}

      {hover && dragStartRef.current === null && (
        <>
          <div
            style={{
              position: "absolute",
              top: 0,
              bottom: 0,
              left: `${hover.relX * 100}%`,
              width: 1,
              background: "rgba(148, 163, 184, 0.45)",
              pointerEvents: "none",
            }}
          />
          <div
            style={{
              position: "absolute",
              top: 10,
              left: hover.relX > 0.62 ? undefined : `calc(${hover.relX * 100}% + 12px)`,
              right: hover.relX > 0.62 ? `calc(${(1 - hover.relX) * 100}% + 12px)` : undefined,
              background: "rgba(8, 12, 22, 0.92)",
              border: hover.isSpike
                ? "1px solid rgba(255, 86, 94, 0.8)"
                : "1px solid rgba(56, 189, 248, 0.45)",
              borderRadius: 6,
              padding: "6px 9px",
              fontFamily: "ui-monospace, SFMono-Regular, Menlo, monospace",
              fontSize: "0.68rem",
              lineHeight: 1.45,
              color: "#e6edf7",
              pointerEvents: "none",
              whiteSpace: "nowrap",
              zIndex: 5,
            }}
          >
            <div style={{ color: "#8fa3c2" }}>
              col #{hover.col} | {hover.count.toLocaleString()} rows
            </div>
            <div>ts_ns: {hover.tsNs}</div>
            <div>
              max: {hover.maxVal} | min: {hover.minVal}
            </div>
            {hover.isSpike && (
              <div style={{ color: "#ff565e", fontWeight: 700 }}>
                FLASH SPIKE (row #{hover.spikeRow})
              </div>
            )}
          </div>
        </>
      )}

      {dragStartRef.current !== null && dragModeRef.current === "brush" && dragCur !== null && (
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
