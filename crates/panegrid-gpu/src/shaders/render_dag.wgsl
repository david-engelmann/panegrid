// Instanced causal DAG / flamechart renderer highlighting divergence roots.

struct DagBox {
    node_id: u32,
    depth: u32,
    category: u32,
    is_root: u32,
    x0: f32,
    x1: f32,
    y0: f32,
    y1: f32,
};

@group(0) @binding(0) var<storage, read> boxes: array<DagBox>;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) color: vec3<f32>,
};

@vertex
fn vs_main(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> VsOut {
    let b = boxes[iid];
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(b.x0, b.y0),
        vec2<f32>(b.x1, b.y0),
        vec2<f32>(b.x1, b.y1),
        vec2<f32>(b.x0, b.y0),
        vec2<f32>(b.x1, b.y1),
        vec2<f32>(b.x0, b.y1),
    );
    let p = corners[vid];
    let ndc = vec2<f32>(p.x * 2.0 - 1.0, 1.0 - p.y * 2.0);
    var col = vec3<f32>(0.22, 0.56, 0.92);
    if (b.category == 1u) {
        col = vec3<f32>(0.18, 0.78, 0.56);
    } else if (b.category == 2u) {
        col = vec3<f32>(0.90, 0.64, 0.18);
    } else if (b.category == 3u) {
        col = vec3<f32>(0.68, 0.42, 0.92);
    }
    if (b.is_root != 0u) {
        col = vec3<f32>(0.98, 0.08, 0.12);
    }
    var out: VsOut;
    out.pos = vec4<f32>(ndc, 0.0, 1.0);
    out.color = col;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    return vec4<f32>(in.color, 1.0);
}
