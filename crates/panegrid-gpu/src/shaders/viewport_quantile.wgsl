// Exact multi-pass radix-256 GPU histogram for 7 simultaneous order statistics
// (p01, p05, p25, p50, p75, p95, p99) over signed double-word values.
// Matches Rust exact quantiles bit-for-bit without sorting 10M rows.

const NUM_QUANTILES: u32 = 7u;

struct QuantileParams {
    row_count: u32,
    shift: u32,
    mask_hi: u32,
    mask_lo: u32,
    prefix: array<vec4<u32>, 4>, // packed 7 x vec2<u32> prefixes (hi_key, lo_key) in 4 vec4s
};

@group(0) @binding(0) var<storage, read> y_dw: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read> mask_words: array<u32>;
@group(0) @binding(2) var<uniform> params: QuantileParams;
@group(0) @binding(3) var<storage, read_write> global_hist: array<atomic<u32>>;

var<workgroup> wg_hist: array<atomic<u32>, 1792>; // 7 * 256

fn get_prefix(q: u32) -> vec2<u32> {
    let slot = q >> 1u;
    let v = params.prefix[slot];
    if ((q & 1u) == 0u) {
        return v.xy;
    }
    return v.zw;
}

@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    // Initialize 7 * 256 = 1792 shared bins (7 writes per thread).
    for (var q: u32 = 0u; q < NUM_QUANTILES; q = q + 1u) {
        atomicStore(&wg_hist[q * 256u + lid.x], 0u);
    }
    workgroupBarrier();

    let row = gid.x;
    if (row < params.row_count) {
        if (((mask_words[row >> 5u] >> (row & 31u)) & 1u) != 0u) {
            let y = y_dw[row];
            let key_hi = y.x ^ 0x80000000u;
            let key_lo = y.y;
            let masked_hi = key_hi & params.mask_hi;
            let masked_lo = key_lo & params.mask_lo;
            let bucket = dw_order_byte(y, params.shift);

            for (var q: u32 = 0u; q < NUM_QUANTILES; q = q + 1u) {
                let p = get_prefix(q);
                if (masked_hi == p.x && masked_lo == p.y) {
                    atomicAdd(&wg_hist[q * 256u + bucket], 1u);
                }
            }
        }
    }
    workgroupBarrier();

    for (var q: u32 = 0u; q < NUM_QUANTILES; q = q + 1u) {
        let idx = q * 256u + lid.x;
        let c = atomicLoad(&wg_hist[idx]);
        if (c > 0u) {
            atomicAdd(&global_hist[idx], c);
        }
    }
}
