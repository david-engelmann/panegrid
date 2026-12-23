/**
 * Epoch-rebased double-word (hi_i32, lo_u32) arithmetic matching Rust `panegrid-core::dw`
 * and WGSL `vec2<u32>` bit-for-bit.
 */

export interface DwU32 {
  /** Bitcast u32 representation of signed hi_i32. */
  readonly hi: number;
  /** Unsigned low 32 bits. */
  readonly lo: number;
}

const MASK32 = 0xffffffffn;
const TWO32 = 0x100000000n;
const I64_MIN = -(1n << 63n);
const I64_MAX = (1n << 63n) - 1n;

export function dwFromDeltaBigInt(delta: bigint): DwU32 {
  const bits = BigInt.asUintN(64, delta);
  const hi = Number((bits >> 32n) & MASK32);
  const lo = Number(bits & MASK32);
  return { hi, lo };
}

export function dwToDeltaBigInt(dw: DwU32): bigint {
  const bits = ((BigInt(dw.hi >>> 0) << 32n) | BigInt(dw.lo >>> 0)) & 0xffffffffffffffffn;
  return BigInt.asIntN(64, bits);
}

export function dwFromAbs(value: bigint, chunkOriginI64: bigint): DwU32 {
  const delta = value - chunkOriginI64;
  if (delta < I64_MIN || delta > I64_MAX) {
    throw new RangeError(`double-word rebase overflow: ${value} - ${chunkOriginI64}`);
  }
  return dwFromDeltaBigInt(delta);
}

export function dwToAbs(dw: DwU32, chunkOriginI64: bigint): bigint {
  return chunkOriginI64 + dwToDeltaBigInt(dw);
}

export function dwCmp(a: DwU32, b: DwU32): -1 | 0 | 1 {
  const ha = a.hi | 0;
  const hb = b.hi | 0;
  if (ha < hb) return -1;
  if (ha > hb) return 1;
  const la = a.lo >>> 0;
  const lb = b.lo >>> 0;
  if (la < lb) return -1;
  if (la > lb) return 1;
  return 0;
}

export function dwSub(a: DwU32, b: DwU32): DwU32 {
  const la = a.lo >>> 0;
  const lb = b.lo >>> 0;
  const lo = (la - lb) >>> 0;
  const borrow = la < lb ? 1 : 0;
  const hi = ((a.hi >>> 0) - (b.hi >>> 0) - borrow) >>> 0;
  return { hi, lo };
}

export function dwAdd(a: DwU32, b: DwU32): DwU32 {
  const la = a.lo >>> 0;
  const lb = b.lo >>> 0;
  const lo = (la + lb) >>> 0;
  const carry = lo < la ? 1 : 0;
  const hi = ((a.hi >>> 0) + (b.hi >>> 0) + carry) >>> 0;
  return { hi, lo };
}

/** Exact integer pixel-column assignment matching WGSL `dw_pixel_col` bit-for-bit. */
export function dwPixelCol(val: DwU32, viewMin: DwU32, viewMax: DwU32, width: number): number | null {
  if (width <= 0) return null;
  if (dwCmp(val, viewMin) < 0 || dwCmp(val, viewMax) > 0) return null;
  if (dwCmp(viewMin, viewMax) === 0) return 0;
  if (dwCmp(val, viewMax) === 0) return width - 1;
  const dx = dwSub(val, viewMin);
  const span = dwSub(viewMax, viewMin);
  const dxBig = (BigInt(dx.hi >>> 0) << 32n) | BigInt(dx.lo >>> 0);
  const spanBig = (BigInt(span.hi >>> 0) << 32n) | BigInt(span.lo >>> 0);
  const col = Number((dxBig * BigInt(width)) / spanBig);
  return Math.min(col, width - 1);
}

/** Normalized [0, 1] float computed AFTER integer DW subtraction so 1-ns zooms remain exact. */
export function dwNormF32(val: DwU32, viewMin: DwU32, viewMax: DwU32): number {
  if (dwCmp(viewMin, viewMax) >= 0) return 0;
  const dx = dwSub(val, viewMin);
  const span = dwSub(viewMax, viewMin);
  const num = (dx.hi >>> 0) * Number(TWO32) + (dx.lo >>> 0);
  const den = (span.hi >>> 0) * Number(TWO32) + (span.lo >>> 0);
  if (den <= 0) return 0;
  return Math.max(0, Math.min(1, num / den));
}

/** Deterministic 1-LSB triangular PDF blue-noise dithering offset in (-1, +1). */
export function ditherTriangleBlueNoise(px: number, py: number): number {
  const fract = (v: number) => v - Math.floor(v);
  const ign = (x: number, y: number) => fract(52.9829189 * fract(0.06711056 * x + 0.00583715 * y));
  return ign(px, py) - ign(px + 5.588238, py + 11.176476);
}

export interface NanosecondMicroscopeSample {
  readonly offsetNs: number;
  readonly exactAbsNs: bigint;
  readonly f32CollapsedNs: number;
  readonly hiI32: number;
  readonly loU32: number;
  readonly exactCol: number;
}

/**
 * Generates 20 consecutive 1-nanosecond timestamps 24 hours past `originNs`,
 * contrasting IEEE-754 `f32` collapse against exact epoch-rebased `(hi_i32, lo_u32)` projection.
 */
export function computeNanosecondMicroscope(
  originNs: bigint = 1_797_945_600_000_000_000n,
): NanosecondMicroscopeSample[] {
  const count = 20;
  const base = originNs + 86_400_000_000_000n;
  const viewMin = dwFromAbs(base, originNs);
  const viewMax = dwFromAbs(base + BigInt(count), originNs);
  const samples: NanosecondMicroscopeSample[] = [];
  for (let i = 0; i < count; i++) {
    const exactAbsNs = base + BigInt(i);
    const dw = dwFromAbs(exactAbsNs, originNs);
    const col = dwPixelCol(dw, viewMin, viewMax, count) ?? 0;
    samples.push({
      offsetNs: i,
      exactAbsNs,
      f32CollapsedNs: Math.fround(Number(exactAbsNs)),
      hiI32: dw.hi | 0,
      loU32: dw.lo >>> 0,
      exactCol: col,
    });
  }
  return samples;
}
