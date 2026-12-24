/**
 * Portable WGSL 1.0 shader library shared across Browser WebGPU (`@panegrid/react`)
 * and React Native Dawn (`@panegrid/native`), mirroring `crates/panegrid-gpu/src/shaders/`
 * bit-for-bit. Requires no `shader-i64` or `shader-f64` extensions.
 */

export const PANEGRID_WGSL_DW_COMMON = `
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

// Bit-identical to Rust panegrid_core::dw::dw_pixel_col.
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

    if (dx.x == 0u && span.x == 0u && span.y > 0u) {
        let p = mul32_to_64(dx.y, width);
        if (p.x == 0u) {
            return min(p.y / span.y, width - 1u);
        }
    }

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
fn dw_order_byte(val: vec2<u32>, shift: u32) -> u32 {
    let key_hi = val.x ^ 0x80000000u;
    if (shift >= 32u) {
        return (key_hi >> (shift - 32u)) & 0xFFu;
    }
    return (val.y >> shift) & 0xFFu;
}
`;

export const PANEGRID_WGSL_CROSS_FILTER = `${PANEGRID_WGSL_DW_COMMON}
struct FilterParams {
    row_count: u32,
    word_count: u32,
    use_y_min: u32,
    use_y_max: u32,
    x_min: vec2<u32>,
    x_max: vec2<u32>,
    y_min: vec2<u32>,
    y_max: vec2<u32>,
    category_mask: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<storage, read> x_dw: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read> y_dw: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> category: array<u32>;
@group(0) @binding(3) var<uniform> params: FilterParams;
@group(0) @binding(4) var<storage, read_write> mask_words: array<u32>;
@group(0) @binding(5) var<storage, read_write> visible_counter: atomic<u32>;

var<workgroup> wg_bits: array<atomic<u32>, 8>;
var<workgroup> wg_sum: array<u32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wgid: vec3<u32>,
) {
    if (lid.x < 8u) {
        atomicStore(&wg_bits[lid.x], 0u);
    }
    workgroupBarrier();

    let row = gid.x;
    var pass_filter: u32 = 0u;
    if (row < params.row_count) {
        let x = x_dw[row];
        var ok = (dw_cmp(x, params.x_min) >= 0) && (dw_cmp(x, params.x_max) <= 0);
        if (ok && (params.use_y_min != 0u || params.use_y_max != 0u)) {
            let y = y_dw[row];
            if (params.use_y_min != 0u && dw_cmp(y, params.y_min) < 0) {
                ok = false;
            }
            if (params.use_y_max != 0u && dw_cmp(y, params.y_max) > 0) {
                ok = false;
            }
        }
        if (ok && params.category_mask != 0xFFFFFFFFu) {
            let cat = category[row];
            if (cat < 32u && ((params.category_mask >> cat) & 1u) == 0u) {
                ok = false;
            }
        }
        if (ok) {
            pass_filter = 1u;
            atomicOr(&wg_bits[lid.x >> 5u], 1u << (lid.x & 31u));
        }
    }

    wg_sum[lid.x] = pass_filter;
    workgroupBarrier();

    if (lid.x < 8u) {
        let word_idx = wgid.x * 8u + lid.x;
        if (word_idx < params.word_count) {
            mask_words[word_idx] = atomicLoad(&wg_bits[lid.x]);
        }
    }

    var stride: u32 = 128u;
    while (stride > 0u) {
        if (lid.x < stride) {
            wg_sum[lid.x] = wg_sum[lid.x] + wg_sum[lid.x + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (lid.x == 0u && wg_sum[0] > 0u) {
        atomicAdd(&visible_counter, wg_sum[0]);
    }
}
`;

export const PANEGRID_WGSL_M4_SORTED = `${PANEGRID_WGSL_DW_COMMON}
struct M4Params {
    row_count: u32,
    width: u32,
    _pad0: u32,
    _pad1: u32,
    x_min: vec2<u32>,
    x_max: vec2<u32>,
};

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

@group(0) @binding(0) var<storage, read> x_dw: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read> y_dw: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> mask_words: array<u32>;
@group(0) @binding(3) var<uniform> params: M4Params;
@group(0) @binding(4) var<storage, read_write> buckets: array<M4Bucket>;

var<workgroup> wg_range: vec2<u32>;
var<workgroup> wg_buckets: array<M4Bucket, 256>;

fn empty_bucket() -> M4Bucket {
    return M4Bucket(
        0u,
        0xFFFFFFFFu,
        0u,
        0xFFFFFFFFu,
        0xFFFFFFFFu,
        0u,
        vec2<u32>(0u, 0u),
        vec2<u32>(0u, 0u),
        vec2<u32>(0u, 0u),
        vec2<u32>(0u, 0u),
    );
}

fn merge_bucket(a: M4Bucket, b: M4Bucket) -> M4Bucket {
    if (a.count == 0u) {
        return b;
    }
    if (b.count == 0u) {
        return a;
    }
    var out = a;
    out.count = a.count + b.count;
    if (b.first_idx < a.first_idx) {
        out.first_idx = b.first_idx;
        out.first_val = b.first_val;
    }
    if (b.last_idx > a.last_idx) {
        out.last_idx = b.last_idx;
        out.last_val = b.last_val;
    }
    let min_c = dw_cmp(b.min_val, a.min_val);
    if (min_c < 0 || (min_c == 0 && b.min_idx < a.min_idx)) {
        out.min_idx = b.min_idx;
        out.min_val = b.min_val;
    }
    let max_c = dw_cmp(b.max_val, a.max_val);
    if (max_c > 0 || (max_c == 0 && b.max_idx < a.max_idx)) {
        out.max_idx = b.max_idx;
        out.max_val = b.max_val;
    }
    return out;
}

fn col_ge_target(x: vec2<u32>, span: vec2<u32>, rhs: vec3<u32>) -> bool {
    if (dw_cmp(x, params.x_min) < 0) {
        return false;
    }
    if (dw_cmp(x, params.x_max) > 0) {
        return true;
    }
    let dx = dw_sub(x, params.x_min);
    let lhs = dw_mul_u32_u96(dx, params.width);
    return u96_le(rhs, lhs);
}

fn lower_bound_col(target_col: u32) -> u32 {
    if (target_col == 0u) {
        var lo: u32 = 0u;
        var hi: u32 = params.row_count;
        while (lo < hi) {
            let mid = lo + ((hi - lo) >> 1u);
            if (dw_cmp(x_dw[mid], params.x_min) >= 0) {
                hi = mid;
            } else {
                lo = mid + 1u;
            }
        }
        return lo;
    }
    if (target_col >= params.width) {
        var lo: u32 = 0u;
        var hi: u32 = params.row_count;
        while (lo < hi) {
            let mid = lo + ((hi - lo) >> 1u);
            if (dw_cmp(x_dw[mid], params.x_max) > 0) {
                hi = mid;
            } else {
                lo = mid + 1u;
            }
        }
        return lo;
    }

    let span = dw_sub(params.x_max, params.x_min);
    let rhs = dw_mul_u32_u96(span, target_col);
    var lo: u32 = 0u;
    var hi: u32 = params.row_count;
    while (lo < hi) {
        let mid = lo + ((hi - lo) >> 1u);
        if (col_ge_target(x_dw[mid], span, rhs)) {
            hi = mid;
        } else {
            lo = mid + 1u;
        }
    }
    return lo;
}

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let col = wgid.x;
    if (col >= params.width) {
        return;
    }
    if (lid.x == 0u) {
        let r_lo = lower_bound_col(col);
        let r_hi = lower_bound_col(col + 1u);
        wg_range = vec2<u32>(r_lo, r_hi);
    }
    workgroupBarrier();

    let r_lo = wg_range.x;
    let r_hi = wg_range.y;
    var acc = empty_bucket();

    var row = r_lo + lid.x;
    while (row < r_hi) {
        let word = mask_words[row >> 5u];
        if (((word >> (row & 31u)) & 1u) != 0u) {
            let v = y_dw[row];
            if (acc.count == 0u) {
                acc.count = 1u;
                acc.first_idx = row;
                acc.last_idx = row;
                acc.min_idx = row;
                acc.max_idx = row;
                acc.first_val = v;
                acc.last_val = v;
                acc.min_val = v;
                acc.max_val = v;
            } else {
                acc.count = acc.count + 1u;
                if (row < acc.first_idx) {
                    acc.first_idx = row;
                    acc.first_val = v;
                }
                if (row > acc.last_idx) {
                    acc.last_idx = row;
                    acc.last_val = v;
                }
                let mc = dw_cmp(v, acc.min_val);
                if (mc < 0 || (mc == 0 && row < acc.min_idx)) {
                    acc.min_idx = row;
                    acc.min_val = v;
                }
                let xc = dw_cmp(v, acc.max_val);
                if (xc > 0 || (xc == 0 && row < acc.max_idx)) {
                    acc.max_idx = row;
                    acc.max_val = v;
                }
            }
        }
        row = row + 256u;
    }

    wg_buckets[lid.x] = acc;
    workgroupBarrier();

    var stride: u32 = 128u;
    while (stride > 0u) {
        if (lid.x < stride) {
            wg_buckets[lid.x] = merge_bucket(wg_buckets[lid.x], wg_buckets[lid.x + stride]);
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if (lid.x == 0u) {
        var out = wg_buckets[0];
        if (out.count == 0u) {
            out = M4Bucket(
                0u, 0u, 0u, 0u, 0u, 0u,
                vec2<u32>(0u, 0u), vec2<u32>(0u, 0u), vec2<u32>(0u, 0u), vec2<u32>(0u, 0u),
            );
        }
        buckets[col] = out;
    }
}
`;

export const PANEGRID_WGSL_VIEWPORT_HIST = `${PANEGRID_WGSL_DW_COMMON}
struct HistParams {
    row_count: u32,
    bins: u32,
    _pad0: u32,
    _pad1: u32,
    y_min: vec2<u32>,
    y_max: vec2<u32>,
};

@group(0) @binding(0) var<storage, read> y_dw: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read> mask_words: array<u32>;
@group(0) @binding(2) var<uniform> params: HistParams;
@group(0) @binding(3) var<storage, read_write> global_bins: array<atomic<u32>>;

var<workgroup> wg_bins: array<atomic<u32>, 64>;

@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    if (lid.x < 64u) {
        atomicStore(&wg_bins[lid.x], 0u);
    }
    workgroupBarrier();

    let row = gid.x;
    if (row < params.row_count) {
        if (((mask_words[row >> 5u] >> (row & 31u)) & 1u) != 0u) {
            let b = dw_pixel_col(y_dw[row], params.y_min, params.y_max, params.bins);
            if (b != 0xFFFFFFFFu && b < 64u) {
                atomicAdd(&wg_bins[b], 1u);
            }
        }
    }
    workgroupBarrier();

    if (lid.x < 64u) {
        let c = atomicLoad(&wg_bins[lid.x]);
        if (c > 0u) {
            atomicAdd(&global_bins[lid.x], c);
        }
    }
}
`;

export const PANEGRID_WGSL_RENDER_M4 = `${PANEGRID_WGSL_DW_COMMON}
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
    oled_dither_enabled: u32,
    is_hdr_target: u32,
    y_min: vec2<u32>,
    y_max: vec2<u32>,
    bg_color: vec4<f32>,
    envelope_color: vec4<f32>,
    spike_color: vec4<f32>,
};

@group(0) @binding(0) var<storage, read> buckets: array<M4Bucket>;
@group(0) @binding(1) var<uniform> params: RenderParams;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    var corners = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    let p = corners[vid];
    var out: VsOut;
    out.pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>((p.x + 1.0) * 0.5, (1.0 - p.y) * 0.5);
    return out;
}

fn ign(x: f32, y: f32) -> f32 {
    return fract(52.9829189 * fract(0.06711056 * x + 0.00583715 * y));
}

fn dither_triangle_blue_noise(frag_xy: vec2<f32>) -> f32 {
    let u = ign(frag_xy.x, frag_xy.y);
    let v = ign(frag_xy.x + 5.588238, frag_xy.y + 11.176476);
    return u - v;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let px = min(u32(in.pos.x), params.width - 1u);
    let py = min(u32(in.pos.y), params.height - 1u);
    let h_f = f32(max(params.height, 1u) - 1u);

    let grad = mix(0.0, 0.04, in.uv.y);
    var color = params.bg_color.rgb + vec3<f32>(grad * 0.4, grad * 0.7, grad);

    if ((px % 128u) == 0u || (py % 96u) == 0u) {
        color = color + vec3<f32>(0.02, 0.03, 0.045);
    }

    let b = buckets[px];
    if (b.count > 0u) {
        let ny_min = dw_norm_f32(b.min_val, params.y_min, params.y_max);
        let ny_max = dw_norm_f32(b.max_val, params.y_min, params.y_max);
        let ny_first = dw_norm_f32(b.first_val, params.y_min, params.y_max);
        let ny_last = dw_norm_f32(b.last_val, params.y_min, params.y_max);

        let y_top = u32(floor((1.0 - ny_max) * h_f));
        let y_bot = u32(ceil((1.0 - ny_min) * h_f));
        let y_f = u32(round((1.0 - ny_first) * h_f));
        let y_l = u32(round((1.0 - ny_last) * h_f));

        let is_in_envelope = (py >= y_top && py <= y_bot);
        let is_endpoint = (py == y_f || py == y_l);
        if (is_in_envelope) {
            let span_px = f32(y_bot - y_top);
            let spike_mix = clamp((span_px - 18.0) / 80.0, 0.0, 1.0);
            color = mix(params.envelope_color.rgb, params.spike_color.rgb, spike_mix);
            if (is_endpoint) {
                color = mix(color, vec3<f32>(1.0, 1.0, 1.0), 0.35);
            }
        }
    }

    if (params.oled_dither_enabled != 0u) {
        let lsb = select(1.0 / 255.0, 1.0 / 1024.0, params.is_hdr_target != 0u);
        let d = dither_triangle_blue_noise(vec2<f32>(f32(px), f32(py))) * lsb;
        color = clamp(color + vec3<f32>(d), vec3<f32>(0.0), vec3<f32>(1.0));
    }

    return vec4<f32>(color, 1.0);
}
`;
