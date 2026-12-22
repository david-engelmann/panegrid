// Shared portable WGSL double-word (hi_i32, lo_u32) arithmetic packed as vec2<u32>.
// x = bitcast<u32>(hi_i32), y = lo_u32.
// Preserves exact 1-nanosecond precision without shader-int64 or shader-f64.

fn dw_cmp(a: vec2<u32>, b: vec2<u32>) -> i32 {
    let ha = bitcast<i32>(a.x);
    let hb = bitcast<i32>(b.x);
    if (ha < hb) {
        return -1;
    }
    if (ha > hb) {
        return 1;
    }
    if (a.y < b.y) {
        return -1;
    }
    if (a.y > b.y) {
        return 1;
    }
    return 0;
}

fn dw_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let lo = a.y + b.y;
    let carry = select(0u, 1u, lo < a.y);
    let hi = a.x + b.x + carry;
    return vec2<u32>(hi, lo);
}

fn dw_sub(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let lo = a.y - b.y;
    let borrow = select(0u, 1u, a.y < b.y);
    let hi = a.x - b.x - borrow;
    return vec2<u32>(hi, lo);
}

// Exact 32x32 -> 64-bit unsigned multiply using 16-bit limbs (portable WGSL).
fn mul32_to_64(a: u32, b: u32) -> vec2<u32> {
    let a0 = a & 0xFFFFu;
    let a1 = a >> 16u;
    let b0 = b & 0xFFFFu;
    let b1 = b >> 16u;

    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let p11 = a1 * b1;

    let mid1 = p01 + (p00 >> 16u);
    let mid2 = (mid1 & 0xFFFFu) + p10;
    let lo = (p00 & 0xFFFFu) | ((mid2 & 0xFFFFu) << 16u);
    let hi = p11 + (mid1 >> 16u) + (mid2 >> 16u);
    return vec2<u32>(hi, lo);
}

// Exact 64x32 -> 96-bit unsigned product (top, mid, lo).
fn dw_mul_u32_u96(a: vec2<u32>, b: u32) -> vec3<u32> {
    let p_lo = mul32_to_64(a.y, b);
    let p_hi = mul32_to_64(a.x, b);
    let mid = p_hi.y + p_lo.x;
    let carry = select(0u, 1u, mid < p_hi.y);
    let top = p_hi.x + carry;
    return vec3<u32>(top, mid, p_lo.y);
}

fn u96_le(a: vec3<u32>, b: vec3<u32>) -> bool {
    if (a.x != b.x) {
        return a.x < b.x;
    }
    if (a.y != b.y) {
        return a.y < b.y;
    }
    return a.z <= b.z;
}

// Bit-identical to Rust `panegrid_core::dw::dw_pixel_col`.
// Returns 0xFFFFFFFFu when val is outside [view_min, view_max] or width == 0.
fn dw_pixel_col(val: vec2<u32>, view_min: vec2<u32>, view_max: vec2<u32>, width: u32) -> u32 {
    if (width == 0u) {
        return 0xFFFFFFFFu;
    }
    if (dw_cmp(val, view_min) < 0 || dw_cmp(val, view_max) > 0) {
        return 0xFFFFFFFFu;
    }
    if (dw_cmp(view_min, view_max) == 0) {
        return 0u;
    }
    if (dw_cmp(val, view_max) == 0) {
        return width - 1u;
    }
    let dx = dw_sub(val, view_min);
    let span = dw_sub(view_max, view_min);

    // Fast path when both dx and span fit inside u32 (e.g. <= 4.29 s nanosecond zoom).
    if (dx.x == 0u && span.x == 0u && span.y > 0u) {
        let p = mul32_to_64(dx.y, width);
        if (p.x == 0u) {
            return min(p.y / span.y, width - 1u);
        }
    }

    // Exact 96-bit binary search (at most 14 iterations for width <= 16384).
    let goal = dw_mul_u32_u96(dx, width);
    var lo: u32 = 0u;
    var hi: u32 = width - 1u;
    while (lo < hi) {
        let mid = lo + ((hi - lo + 1u) >> 1u);
        let prod = dw_mul_u32_u96(span, mid);
        if (u96_le(prod, goal)) {
            lo = mid;
        } else {
            hi = mid - 1u;
        }
    }
    return lo;
}

// Converts val in [view_min, view_max] to normalized [0, 1] AFTER integer DW subtraction.
fn dw_norm_f32(val: vec2<u32>, view_min: vec2<u32>, view_max: vec2<u32>) -> f32 {
    if (dw_cmp(view_min, view_max) >= 0) {
        return 0.0;
    }
    let dx = dw_sub(val, view_min);
    let span = dw_sub(view_max, view_min);
    let num = f32(dx.x) * 4294967296.0 + f32(dx.y);
    let den = f32(span.x) * 4294967296.0 + f32(span.y);
    if (den <= 0.0) {
        return 0.0;
    }
    return clamp(num / den, 0.0, 1.0);
}

// Signed-order-preserving byte extraction matching DwU32::order_key_u64.
// shift in {56, 48, 40, 32, 24, 16, 8, 0}.
fn dw_order_byte(val: vec2<u32>, shift: u32) -> u32 {
    let key_hi = val.x ^ 0x80000000u;
    if (shift >= 32u) {
        return (key_hi >> (shift - 32u)) & 0xFFu;
    }
    return (val.y >> shift) & 0xFFu;
}
