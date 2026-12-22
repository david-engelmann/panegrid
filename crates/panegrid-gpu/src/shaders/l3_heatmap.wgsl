// 2D L3 liquidity depth accumulator on GPU using exact double-word coordinate mapping.

struct L3Entry {
    ts_dw: vec2<u32>,
    mid_px_dw: vec2<u32>,
    bid_sum: f32,
    ask_sum: f32,
    level: u32,
    qty: u32,
};

struct HeatmapParams {
    entry_count: u32,
    width: u32,
    height: u32,
    _pad: u32,
    x_min: vec2<u32>,
    x_max: vec2<u32>,
    y_min: vec2<u32>,
    y_max: vec2<u32>,
};

@group(0) @binding(0) var<storage, read> entries: array<L3Entry>;
@group(0) @binding(1) var<uniform> params: HeatmapParams;
@group(0) @binding(2) var<storage, read_write> bid_grid: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> ask_grid: array<atomic<u32>>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.entry_count) {
        return;
    }
    let e = entries[idx];
    let col = dw_pixel_col(e.ts_dw, params.x_min, params.x_max, params.width);
    if (col == 0xFFFFFFFFu) {
        return;
    }
    let ny = dw_norm_f32(e.mid_px_dw, params.y_min, params.y_max);
    let cy = i32(round((1.0 - ny) * f32(max(params.height, 1u) - 1u)));
    let span = max(i32(params.height / 2u / 10u), 1);
    let band = max(span - 2, 1);
    let base_offset = i32(e.level + 1u) * span;
    for (var dy: i32 = 0; dy < band; dy = dy + 1) {
        let bid_y = u32(clamp(cy + base_offset - dy, 0, i32(params.height) - 1));
        let ask_y = u32(clamp(cy - base_offset + dy, 0, i32(params.height) - 1));
        if (e.bid_sum > 0.0) {
            atomicAdd(&bid_grid[bid_y * params.width + col], u32(e.bid_sum));
        }
        if (e.ask_sum > 0.0) {
            atomicAdd(&ask_grid[ask_y * params.width + col], u32(e.ask_sum));
        }
    }
}
