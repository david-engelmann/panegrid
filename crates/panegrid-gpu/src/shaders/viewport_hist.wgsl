// Shared GPU 64-bin value histogram reduction powering bounded <= 4 KiB
// viewport summaries and Wasserstein-1 shift computation (INV-05).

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
