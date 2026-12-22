//! Portable WGSL GPU visual query engine built on `wgpu 30.0.2`.

pub mod engine;
pub mod surface;

pub use engine::{GpuEngine, GpuError, GpuResidentChunk, GpuTimingReport, render_m4_cpu_reference};
pub use surface::{HeadlessTextureSurface, write_rgba8_png};
