// Coalesced portable WGSL cross-filter compute shader.
// Each workgroup of 256 threads loads 256 contiguous rows (100% coalesced DRAM access),
// packs 8 u32 mask words in workgroup shared memory, and emits one atomic count per workgroup.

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
