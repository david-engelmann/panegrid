// Multi-pass exact portable WGSL M4 decimation for arbitrary unsorted chunks.
// Uses pure 32-bit atomics (hi_i32 -> lo_u32 -> witness idx), zero spinlocks, zero u64 atomics.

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

struct M4AtomicCol {
    count: atomic<u32>,
    first_idx: atomic<u32>,
    last_idx: atomic<u32>,
    min_hi: atomic<i32>,
    min_lo: atomic<u32>,
    max_hi: atomic<i32>,
    max_lo: atomic<u32>,
    min_idx: atomic<u32>,
    max_idx: atomic<u32>,
};

@group(0) @binding(0) var<storage, read> x_dw: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read> y_dw: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> mask_words: array<u32>;
@group(0) @binding(3) var<uniform> params: M4Params;
@group(0) @binding(4) var<storage, read_write> cols: array<M4AtomicCol>;
@group(0) @binding(5) var<storage, read_write> buckets: array<M4Bucket>;

@compute @workgroup_size(256)
fn clear(@builtin(global_invocation_id) gid: vec3<u32>) {
    let col = gid.x;
    if (col >= params.width) {
        return;
    }
    atomicStore(&cols[col].count, 0u);
    atomicStore(&cols[col].first_idx, 0xFFFFFFFFu);
    atomicStore(&cols[col].last_idx, 0u);
    atomicStore(&cols[col].min_hi, 0x7FFFFFFF);
    atomicStore(&cols[col].min_lo, 0xFFFFFFFFu);
    atomicStore(&cols[col].max_hi, bitcast<i32>(0x80000000u));
    atomicStore(&cols[col].max_lo, 0u);
    atomicStore(&cols[col].min_idx, 0xFFFFFFFFu);
    atomicStore(&cols[col].max_idx, 0xFFFFFFFFu);
}

@compute @workgroup_size(256)
fn pass1_bounds_hi(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    if (row >= params.row_count) {
        return;
    }
    if (((mask_words[row >> 5u] >> (row & 31u)) & 1u) == 0u) {
        return;
    }
    let col = dw_pixel_col(x_dw[row], params.x_min, params.x_max, params.width);
    if (col == 0xFFFFFFFFu) {
        return;
    }
    let hi = bitcast<i32>(y_dw[row].x);
    atomicAdd(&cols[col].count, 1u);
    atomicMin(&cols[col].first_idx, row);
    atomicMax(&cols[col].last_idx, row);
    atomicMin(&cols[col].min_hi, hi);
    atomicMax(&cols[col].max_hi, hi);
}

@compute @workgroup_size(256)
fn pass2_bounds_lo(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    if (row >= params.row_count) {
        return;
    }
    if (((mask_words[row >> 5u] >> (row & 31u)) & 1u) == 0u) {
        return;
    }
    let col = dw_pixel_col(x_dw[row], params.x_min, params.x_max, params.width);
    if (col == 0xFFFFFFFFu) {
        return;
    }
    let y = y_dw[row];
    let hi = bitcast<i32>(y.x);
    if (hi == atomicLoad(&cols[col].min_hi)) {
        atomicMin(&cols[col].min_lo, y.y);
    }
    if (hi == atomicLoad(&cols[col].max_hi)) {
        atomicMax(&cols[col].max_lo, y.y);
    }
}

@compute @workgroup_size(256)
fn pass3_witness_idx(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    if (row >= params.row_count) {
        return;
    }
    if (((mask_words[row >> 5u] >> (row & 31u)) & 1u) == 0u) {
        return;
    }
    let col = dw_pixel_col(x_dw[row], params.x_min, params.x_max, params.width);
    if (col == 0xFFFFFFFFu) {
        return;
    }
    let y = y_dw[row];
    let min_hi = bitcast<u32>(atomicLoad(&cols[col].min_hi));
    let min_lo = atomicLoad(&cols[col].min_lo);
    let max_hi = bitcast<u32>(atomicLoad(&cols[col].max_hi));
    let max_lo = atomicLoad(&cols[col].max_lo);
    if (y.x == min_hi && y.y == min_lo) {
        atomicMin(&cols[col].min_idx, row);
    }
    if (y.x == max_hi && y.y == max_lo) {
        atomicMin(&cols[col].max_idx, row);
    }
}

@compute @workgroup_size(256)
fn finalize(@builtin(global_invocation_id) gid: vec3<u32>) {
    let col = gid.x;
    if (col >= params.width) {
        return;
    }
    let count = atomicLoad(&cols[col].count);
    if (count == 0u) {
        buckets[col] = M4Bucket(
            0u, 0u, 0u, 0u, 0u, 0u,
            vec2<u32>(0u, 0u), vec2<u32>(0u, 0u), vec2<u32>(0u, 0u), vec2<u32>(0u, 0u),
        );
        return;
    }
    let first_idx = atomicLoad(&cols[col].first_idx);
    let last_idx = atomicLoad(&cols[col].last_idx);
    let min_idx = atomicLoad(&cols[col].min_idx);
    let max_idx = atomicLoad(&cols[col].max_idx);
    let min_val = vec2<u32>(bitcast<u32>(atomicLoad(&cols[col].min_hi)), atomicLoad(&cols[col].min_lo));
    let max_val = vec2<u32>(bitcast<u32>(atomicLoad(&cols[col].max_hi)), atomicLoad(&cols[col].max_lo));
    buckets[col] = M4Bucket(
        count,
        first_idx,
        last_idx,
        min_idx,
        max_idx,
        0u,
        y_dw[first_idx],
        y_dw[last_idx],
        min_val,
        max_val,
    );
}
