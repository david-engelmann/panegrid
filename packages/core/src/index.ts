export * from "./dw.js";
export * from "./protocol.js";
export * from "./fixtures.js";

/** Portable WGSL double-word library shared across Browser WebGPU and RN Dawn. */
export const PANEGRID_WGSL_DW_COMMON = `
fn dw_cmp(a: vec2<u32>, b: vec2<u32>) -> i32 {
    let ha = bitcast<i32>(a.x);
    let hb = bitcast<i32>(b.x);
    if (ha < hb) { return -1; }
    if (ha > hb) { return 1; }
    if (a.y < b.y) { return -1; }
    if (a.y > b.y) { return 1; }
    return 0;
}
fn dw_sub(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let lo = a.y - b.y;
    let borrow = select(0u, 1u, a.y < b.y);
    return vec2<u32>(a.x - b.x - borrow, lo);
}
fn dw_norm_f32(val: vec2<u32>, view_min: vec2<u32>, view_max: vec2<u32>) -> f32 {
    if (dw_cmp(view_min, view_max) >= 0) { return 0.0; }
    let dx = dw_sub(val, view_min);
    let span = dw_sub(view_max, view_min);
    let num = f32(dx.x) * 4294967296.0 + f32(dx.y);
    let den = f32(span.x) * 4294967296.0 + f32(span.y);
    return select(0.0, clamp(num / den, 0.0, 1.0), den > 0.0);
}
`;
