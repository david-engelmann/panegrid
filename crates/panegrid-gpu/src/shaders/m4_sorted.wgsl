// Single-pass exact workgroup-per-column M4 decimation for timestamp-sorted chunks.
// Precomputes exact column boundary thresholds in double-word arithmetic so binary
// searches run simple dw_cmp comparisons, followed by coalesced reads of y_dw only.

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

// Fast exact check: col(x) >= target_col iff (x - x_min) * width >= target_col * (x_max - x_min).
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
