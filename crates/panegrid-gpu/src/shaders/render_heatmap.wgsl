// Fullscreen 2D L3 liquidity depth heatmap renderer with optional 1-LSB
// triangular PDF blue-noise dithering against OLED gradient banding.

struct HeatmapRenderParams {
    width: u32,
    height: u32,
    oled_dither_enabled: u32,
    is_hdr_target: u32,
    max_density: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
};

@group(0) @binding(0) var<storage, read> bid_grid: array<u32>;
@group(0) @binding(1) var<storage, read> ask_grid: array<u32>;
@group(0) @binding(2) var<uniform> params: HeatmapRenderParams;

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
    return ign(frag_xy.x, frag_xy.y) - ign(frag_xy.x + 5.588238, frag_xy.y + 11.176476);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let px = min(u32(in.pos.x), params.width - 1u);
    let py = min(u32(in.pos.y), params.height - 1u);
    let idx = py * params.width + px;

    let denom = log(1.0 + max(params.max_density, 1.0));
    let bid_n = clamp(log(1.0 + f32(bid_grid[idx])) / denom, 0.0, 1.0);
    let ask_n = clamp(log(1.0 + f32(ask_grid[idx])) / denom, 0.0, 1.0);

    var color = vec3<f32>(0.02, 0.03, 0.05) + vec3<f32>(0.0, 0.02 * in.uv.y, 0.035 * in.uv.y);
    color = color + vec3<f32>(0.06, 0.78, 0.55) * bid_n;
    color = color + vec3<f32>(0.95, 0.30, 0.32) * ask_n;

    if (params.oled_dither_enabled != 0u) {
        let lsb = select(1.0 / 255.0, 1.0 / 1024.0, params.is_hdr_target != 0u);
        color = color + vec3<f32>(dither_triangle_blue_noise(in.pos.xy) * lsb);
    }
    return vec4<f32>(clamp(color, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
