// Fullscreen M4 envelope + flash-spike render shader with optional
// 1-LSB triangular PDF blue-noise dithering against OLED gradient banding.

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

    // Subtle dark gradient backdrop to demonstrate OLED banding protection.
    let grad = mix(0.0, 0.04, in.uv.y);
    var color = params.bg_color.rgb + vec3<f32>(grad * 0.4, grad * 0.7, grad);

    // Subtle horizontal/vertical reference grid lines.
    if ((px % 128u) == 0u || (py % 96u) == 0u) {
        color = color + vec3<f32>(0.02, 0.03, 0.045);
    }

    let b = buckets[px];
    if (b.count > 0u) {
        let ny_min = dw_norm_f32(b.min_val, params.y_min, params.y_max);
        let ny_max = dw_norm_f32(b.max_val, params.y_min, params.y_max);
        let ny_first = dw_norm_f32(b.first_val, params.y_min, params.y_max);
        let ny_last = dw_norm_f32(b.last_val, params.y_min, params.y_max);

        // Invert y so higher values appear near the top of the frame.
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
