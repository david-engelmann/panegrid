//! Epoch-rebased double-word (`hi_i32`, `lo_u32`) arithmetic packed into
//! `vec2<u32>` GPU storage elements (`[bitcast<u32>(hi_i32), lo_u32]`).
//!
//! This preserves exact 1-nanosecond resolution across multi-year spans without
//! relying on non-portable WGSL `i64` or `f64` extensions.

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

use crate::error::{PanegridError, Result};

/// Maximum signed delta representable relative to a single `chunk_origin_i64`.
/// Equal to `i64::MAX` (~292.47 years in nanoseconds).
pub const MAX_SIGNED_DW_SPAN: i128 = i64::MAX as i128;

/// GPU-layout double-word signed offset packed identically to WGSL `vec2<u32>`.
///
/// Value semantics:
/// `value_i64 = chunk_origin_i64 + (hi_i32 as i64) * 2^32 + (lo_u32 as u64)`.
/// Note that `lo_u32` is always zero-extended in `[0, 2^32 - 1]`, while `hi`
/// stores `bitcast<u32>(hi_i32)` in two's complement.
#[repr(C)]
#[derive(
    Clone, Copy, Debug, Default, Eq, PartialEq, Hash, Pod, Zeroable, Serialize, Deserialize,
)]
pub struct DwU32 {
    /// Two's-complement high 32 bits (`bitcast<u32>(hi_i32)`).
    pub hi: u32,
    /// Unsigned low 32 bits (`lo_u32`).
    pub lo: u32,
}

impl DwU32 {
    pub const ZERO: Self = Self { hi: 0, lo: 0 };

    #[inline]
    pub const fn new(hi_i32: i32, lo_u32: u32) -> Self {
        Self {
            hi: hi_i32.cast_unsigned(),
            lo: lo_u32,
        }
    }

    #[inline]
    pub const fn hi_i32(self) -> i32 {
        self.hi.cast_signed()
    }

    #[inline]
    pub const fn lo_u32(self) -> u32 {
        self.lo
    }

    /// Packs a signed 64-bit delta into `(hi_i32, lo_u32)`.
    #[inline]
    pub const fn from_delta_i64(delta: i64) -> Self {
        let bits = delta.cast_unsigned();
        Self {
            hi: (bits >> 32) as u32,
            lo: bits as u32,
        }
    }

    /// Reconstructs the signed 64-bit delta from `(hi_i32, lo_u32)`.
    #[inline]
    pub const fn to_delta_i64(self) -> i64 {
        let bits = ((self.hi as u64) << 32) | (self.lo as u64);
        bits.cast_signed()
    }

    /// Rebases an absolute `i64` against `chunk_origin_i64`, checking overflow.
    #[inline]
    pub fn from_abs(value: i64, chunk_origin_i64: i64) -> Result<Self> {
        let delta = (value as i128) - (chunk_origin_i64 as i128);
        if delta < (i64::MIN as i128) || delta > (i64::MAX as i128) {
            return Err(PanegridError::RebaseOverflow {
                value,
                origin: chunk_origin_i64,
            });
        }
        Ok(Self::from_delta_i64(delta as i64))
    }

    /// Reconstructs the absolute `i64` value from `chunk_origin_i64`.
    #[inline]
    pub const fn to_abs(self, chunk_origin_i64: i64) -> i64 {
        chunk_origin_i64.wrapping_add(self.to_delta_i64())
    }

    /// Converts to a WGSL `vec2<u32>` array `[hi, lo]`.
    #[inline]
    pub const fn to_words(self) -> [u32; 2] {
        [self.hi, self.lo]
    }

    /// Exact unsigned magnitude when `self` is known non-negative (`hi_i32 >= 0`).
    #[inline]
    pub const fn to_u64_bits(self) -> u64 {
        ((self.hi as u64) << 32) | (self.lo as u64)
    }

    /// Returns `self` encoded as signed-order-preserving `u64` key (`value ^ (1 << 63)`),
    /// useful for radix selection in portable byte passes.
    #[inline]
    pub const fn order_key_u64(self) -> u64 {
        self.to_u64_bits() ^ (1u64 << 63)
    }

    /// Inverts `order_key_u64`.
    #[inline]
    pub const fn from_order_key_u64(key: u64) -> Self {
        let bits = key ^ (1u64 << 63);
        Self {
            hi: (bits >> 32) as u32,
            lo: bits as u32,
        }
    }

    /// Converts a non-negative difference `a - b` to `f64` for display axes.
    #[inline]
    pub fn to_f64_signed(self) -> f64 {
        (self.hi_i32() as f64) * 4_294_967_296.0 + (self.lo as f64)
    }
}

impl Ord for DwU32 {
    #[inline]
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        dw_cmp(*self, *other)
    }
}

impl PartialOrd for DwU32 {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Exact WGSL-identical conversion from signed delta `i64` to `DwU32`.
#[inline]
pub const fn dw_from_i64(delta: i64) -> DwU32 {
    DwU32::from_delta_i64(delta)
}

/// Exact WGSL-identical conversion from `DwU32` back to signed delta `i64`.
#[inline]
pub const fn dw_to_i64(v: DwU32) -> i64 {
    v.to_delta_i64()
}

/// Exact WGSL-identical signed comparison of two double-word values.
#[inline]
pub fn dw_cmp(a: DwU32, b: DwU32) -> std::cmp::Ordering {
    match a.hi_i32().cmp(&b.hi_i32()) {
        std::cmp::Ordering::Equal => a.lo.cmp(&b.lo),
        ord => ord,
    }
}

/// Exact WGSL-identical wrapping double-word addition.
#[inline]
pub const fn dw_add(a: DwU32, b: DwU32) -> DwU32 {
    let (lo, carry) = a.lo.overflowing_add(b.lo);
    let hi = a.hi.wrapping_add(b.hi).wrapping_add(carry as u32);
    DwU32 { hi, lo }
}

/// Exact WGSL-identical wrapping double-word subtraction.
#[inline]
pub const fn dw_sub(a: DwU32, b: DwU32) -> DwU32 {
    let (lo, borrow) = a.lo.overflowing_sub(b.lo);
    let hi = a.hi.wrapping_sub(b.hi).wrapping_sub(borrow as u32);
    DwU32 { hi, lo }
}

/// Exact 96-bit unsigned product `(hi_u32, mid_u32, lo_u32)` of a 64-bit unsigned
/// `a` (`[hi, lo]`) and a `u32` scalar `b`. Mirrors WGSL `dw_mul_u32`.
#[inline]
const fn u64_mul_u32_to_u96(a: DwU32, b: u32) -> [u32; 3] {
    let lo_prod = (a.lo as u64) * (b as u64);
    let lo = lo_prod as u32;
    let carry0 = lo_prod >> 32;
    let hi_prod = (a.hi as u64) * (b as u64) + carry0;
    let mid = hi_prod as u32;
    let top = (hi_prod >> 32) as u32;
    [top, mid, lo]
}

#[inline]
const fn u96_le(a: [u32; 3], b: [u32; 3]) -> bool {
    if a[0] != b[0] {
        return a[0] < b[0];
    }
    if a[1] != b[1] {
        return a[1] < b[1];
    }
    a[2] <= b[2]
}

/// Maps a double-word coordinate `val` within `[view_min, view_max]` to an exact
/// pixel column in `[0, width)` using zero floating-point arithmetic.
///
/// Matches the WGSL `dw_pixel_col` shader function bit-for-bit:
/// `col = min(width - 1, floor((val - view_min) * width / (view_max - view_min)))`.
/// Returns `None` if `val` lies outside `[view_min, view_max]` or `width == 0`.
pub fn dw_pixel_col(val: DwU32, view_min: DwU32, view_max: DwU32, width: u32) -> Option<u32> {
    if width == 0 {
        return None;
    }
    if dw_cmp(val, view_min) == std::cmp::Ordering::Less
        || dw_cmp(val, view_max) == std::cmp::Ordering::Greater
    {
        return None;
    }
    if dw_cmp(view_min, view_max) == std::cmp::Ordering::Equal {
        return Some(0);
    }
    let dx = dw_sub(val, view_min);
    let span = dw_sub(view_max, view_min);
    if dw_cmp(val, view_max) == std::cmp::Ordering::Equal {
        return Some(width - 1);
    }

    // Fast path when both dx and span fit in u32.
    if dx.hi == 0 && span.hi == 0 {
        let col = ((dx.lo as u64) * (width as u64)) / (span.lo as u64);
        return Some((col as u32).min(width - 1));
    }

    // Exact 96-bit binary search matching WGSL `dw_pixel_col`.
    let target = u64_mul_u32_to_u96(dx, width);
    let mut lo = 0u32;
    let mut hi = width - 1;
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        let prod = u64_mul_u32_to_u96(span, mid);
        if u96_le(prod, target) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    Some(lo)
}

/// Computes the exact pixel column as a normalized float in `[0.0, 1.0]` using
/// integer double-word subtraction before float conversion so 1-ns zooms remain exact.
pub fn dw_norm_f32(val: DwU32, view_min: DwU32, view_max: DwU32) -> f32 {
    if dw_cmp(view_min, view_max) != std::cmp::Ordering::Less {
        return 0.0;
    }
    let dx = dw_sub(val, view_min);
    let span = dw_sub(view_max, view_min);
    let num = (dx.hi as f64) * 4_294_967_296.0 + (dx.lo as f64);
    let den = (span.hi as f64) * 4_294_967_296.0 + (span.lo as f64);
    (num / den).clamp(0.0, 1.0) as f32
}

/// Rebases a slice of absolute `i64` values relative to `origin_i64`.
pub fn rebase_i64_slice(values: &[i64], origin_i64: i64) -> Result<Vec<DwU32>> {
    let mut out = Vec::with_capacity(values.len());
    for &v in values {
        out.push(DwU32::from_abs(v, origin_i64)?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dw_roundtrip_extremes_and_carry_boundaries() {
        let cases = [
            i64::MIN,
            i64::MIN + 1,
            -(1i64 << 32) - 1,
            -(1i64 << 32),
            -(1i64 << 32) + 1,
            -1,
            0,
            1,
            (1i64 << 32) - 1,
            1i64 << 32,
            (1i64 << 32) + 1,
            i32::MAX as i64,
            i32::MIN as i64,
            i64::MAX - 1,
            i64::MAX,
        ];
        for v in cases {
            let dw = dw_from_i64(v);
            assert_eq!(dw_to_i64(dw), v, "roundtrip failed for {v}");
            assert_eq!(DwU32::from_order_key_u64(dw.order_key_u64()), dw);
        }
        for &a in &cases {
            for &b in &cases {
                assert_eq!(
                    dw_cmp(dw_from_i64(a), dw_from_i64(b)),
                    a.cmp(&b),
                    "cmp mismatch for {a} vs {b}"
                );
                assert_eq!(
                    dw_from_i64(a)
                        .order_key_u64()
                        .cmp(&dw_from_i64(b).order_key_u64()),
                    a.cmp(&b),
                    "order key mismatch for {a} vs {b}"
                );
                assert_eq!(
                    dw_to_i64(dw_add(dw_from_i64(a), dw_from_i64(b))),
                    a.wrapping_add(b)
                );
                assert_eq!(
                    dw_to_i64(dw_sub(dw_from_i64(a), dw_from_i64(b))),
                    a.wrapping_sub(b)
                );
            }
        }
    }

    #[test]
    fn dw_single_nanosecond_precision_over_24h_epoch() {
        // Year 2026-12-22 epoch in nanoseconds (~1.797e18 ns, destroys f32 precision).
        let origin_ns: i64 = 1_797_945_600_000_000_000;
        let twenty_four_hours_ns: i64 = 86_400_000_000_000;
        let base = origin_ns + twenty_four_hours_ns - 10;

        let t0 = DwU32::from_abs(base, origin_ns).unwrap();
        let t1 = DwU32::from_abs(base + 1, origin_ns).unwrap();
        let t2 = DwU32::from_abs(base + 2, origin_ns).unwrap();
        let t9 = DwU32::from_abs(base + 9, origin_ns).unwrap();

        // Confirm f32 would completely collapse these timestamps.
        assert_eq!(base as f32, (base + 1) as f32);
        assert_eq!(base as f32, (base + 9) as f32);

        // Confirm double-word distinguishes every single nanosecond.
        assert_eq!(dw_cmp(t0, t1), std::cmp::Ordering::Less);
        assert_eq!(dw_cmp(t1, t2), std::cmp::Ordering::Less);
        assert_eq!(dw_to_i64(dw_sub(t1, t0)), 1);
        assert_eq!(dw_to_i64(dw_sub(t9, t0)), 9);
        assert_eq!(t1.to_abs(origin_ns), base + 1);

        // 10-pixel zoom across a 10-nanosecond window maps every ns to its exact column.
        for offset in 0..10i64 {
            let t = DwU32::from_abs(base + offset, origin_ns).unwrap();
            let col = dw_pixel_col(t, t0, DwU32::from_abs(base + 10, origin_ns).unwrap(), 10);
            assert_eq!(col, Some(offset as u32));
        }

        // Fixed-point 1e-9 price check (e.g., $199.999999998 vs $199.999999999).
        let px_origin: i64 = 199_000_000_000;
        let p0 = DwU32::from_abs(199_999_999_998, px_origin).unwrap();
        let p1 = DwU32::from_abs(199_999_999_999, px_origin).unwrap();
        assert_eq!(dw_to_i64(dw_sub(p1, p0)), 1);
        assert_eq!(dw_cmp(p0, p1), std::cmp::Ordering::Less);
    }

    #[test]
    fn dw_pixel_col_matches_i128_oracle_across_64bit_span() {
        let span: u64 = (1u64 << 52) + 123_456_789;
        let vmin = DwU32::from_delta_i64(0);
        let vmax = DwU32::from_delta_i64(span as i64);
        let width = 1920u32;

        for i in 0..=2000u64 {
            let dx = ((i as u128) * (span as u128)) / 2000u128;
            let val = DwU32::from_delta_i64(dx as i64);
            let got = dw_pixel_col(val, vmin, vmax, width).unwrap();
            let expected = if dx == span as u128 {
                width - 1
            } else {
                ((dx * (width as u128)) / (span as u128)) as u32
            };
            assert_eq!(got, expected.min(width - 1), "mismatch at i={i}");
        }

        assert!(dw_pixel_col(DwU32::from_delta_i64(-1), vmin, vmax, width).is_none());
        assert!(
            dw_pixel_col(DwU32::from_delta_i64((span + 1) as i64), vmin, vmax, width).is_none()
        );
    }

    #[test]
    fn dw_from_abs_rejects_overflow() {
        assert!(DwU32::from_abs(i64::MAX, i64::MIN).is_err());
        assert!(DwU32::from_abs(i64::MIN, i64::MAX).is_err());
        assert!(DwU32::from_abs(i64::MAX, 0).is_ok());
        assert!(DwU32::from_abs(i64::MIN, 0).is_ok());
    }
}
