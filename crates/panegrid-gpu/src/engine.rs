//! Core `GpuEngine` executing portable WGSL compute & render pipelines over
//! epoch-rebased double-word Arrow chunks (`wgpu 30.0.2`).

use std::sync::mpsc;
use std::time::Instant;

use bytemuck::{Pod, Zeroable};
use panegrid_core::{
    DagLayoutBox, DwU32, HISTOGRAM_BINS, M4Bucket, PixelFormat, PresentationSurface, RebasedChunk,
    SurfaceError, dw_norm_f32,
};
use thiserror::Error;
use wgpu::util::DeviceExt;

use crate::surface::{HeadlessTextureSurface, to_wgpu_format};

const SHADER_DW_COMMON: &str = include_str!("shaders/dw_common.wgsl");
const SHADER_CROSS_FILTER: &str = include_str!("shaders/cross_filter.wgsl");
const SHADER_M4_SORTED: &str = include_str!("shaders/m4_sorted.wgsl");
const SHADER_M4_UNSORTED: &str = include_str!("shaders/m4_unsorted.wgsl");
const SHADER_VIEWPORT_HIST: &str = include_str!("shaders/viewport_hist.wgsl");
const SHADER_VIEWPORT_QUANTILE: &str = include_str!("shaders/viewport_quantile.wgsl");
const SHADER_L3_HEATMAP: &str = include_str!("shaders/l3_heatmap.wgsl");
const SHADER_RENDER_M4: &str = include_str!("shaders/render_m4.wgsl");
const SHADER_RENDER_HEATMAP: &str = include_str!("shaders/render_heatmap.wgsl");
const SHADER_RENDER_DAG: &str = include_str!("shaders/render_dag.wgsl");

const NUM_QUANTILES: usize = 7;

#[derive(Debug, Error)]
pub enum GpuError {
    #[error("no compatible WebGPU/wgpu adapter available: {0}")]
    NoAdapter(String),

    #[error("failed to request GPU device: {0}")]
    RequestDevice(String),

    #[error("GPU buffer map failed: {0}")]
    BufferMap(String),

    #[error("surface error: {0}")]
    Surface(#[from] SurfaceError),

    #[error("invalid parameters: {0}")]
    InvalidParams(String),
}

/// Real measured timings from a GPU compute pass execution.
#[derive(Clone, Debug)]
pub struct GpuTimingReport {
    pub adapter_name: String,
    pub backend: String,
    pub row_count: u32,
    pub width_px: u32,
    pub visible_count: u32,
    /// End-to-end wall clock time from queue submit through completion poll (ms).
    pub wall_ms: f64,
    /// Hardware GPU timestamp delta (ms) for compute passes when `TIMESTAMP_QUERY` is enabled.
    pub gpu_compute_ms: Option<f64>,
    pub used_sorted_m4: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FilterParams {
    row_count: u32,
    word_count: u32,
    use_y_min: u32,
    use_y_max: u32,
    x_min: [u32; 2],
    x_max: [u32; 2],
    y_min: [u32; 2],
    y_max: [u32; 2],
    category_mask: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct M4Params {
    row_count: u32,
    width: u32,
    _pad0: u32,
    _pad1: u32,
    x_min: [u32; 2],
    x_max: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct HistParams {
    row_count: u32,
    bins: u32,
    _pad0: u32,
    _pad1: u32,
    y_min: [u32; 2],
    y_max: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct QuantileParams {
    row_count: u32,
    shift: u32,
    mask_hi: u32,
    mask_lo: u32,
    prefix: [[u32; 4]; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RenderParams {
    width: u32,
    height: u32,
    oled_dither_enabled: u32,
    is_hdr_target: u32,
    y_min: [u32; 2],
    y_max: [u32; 2],
    bg_color: [f32; 4],
    envelope_color: [f32; 4],
    spike_color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct L3EntryGpu {
    ts_dw: [u32; 2],
    mid_px_dw: [u32; 2],
    bid_sum: f32,
    ask_sum: f32,
    level: u32,
    qty: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct HeatmapParams {
    entry_count: u32,
    width: u32,
    height: u32,
    _pad: u32,
    x_min: [u32; 2],
    x_max: [u32; 2],
    y_min: [u32; 2],
    y_max: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct HeatmapRenderParams {
    width: u32,
    height: u32,
    oled_dither_enabled: u32,
    is_hdr_target: u32,
    max_density: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
}

/// GPU-resident epoch-rebased double-word storage buffers for a `RebasedChunk`.
pub struct GpuResidentChunk {
    pub row_count: u32,
    pub word_count: u32,
    pub x_sorted: bool,
    pub x_origin_i64: i64,
    pub y_origin_i64: i64,
    pub x_min_dw: DwU32,
    pub x_max_dw: DwU32,
    pub y_min_dw: DwU32,
    pub y_max_dw: DwU32,
    pub(crate) x_buf: wgpu::Buffer,
    pub(crate) y_buf: wgpu::Buffer,
    pub(crate) cat_buf: wgpu::Buffer,
    pub(crate) mask_buf: wgpu::Buffer,
    pub(crate) visible_count_buf: wgpu::Buffer,
    pub(crate) l3_buf: Option<(wgpu::Buffer, u32)>,
}

/// Portable WGSL compute and render engine shared across headless tests and apps.
pub struct GpuEngine {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter_name: String,
    pub backend: String,
    supports_timestamps: bool,
    timestamp_period_ns: f32,
    cross_filter_pipeline: wgpu::ComputePipeline,
    m4_sorted_pipeline: wgpu::ComputePipeline,
    m4_unsorted_clear: wgpu::ComputePipeline,
    m4_unsorted_p1: wgpu::ComputePipeline,
    m4_unsorted_p2: wgpu::ComputePipeline,
    m4_unsorted_p3: wgpu::ComputePipeline,
    m4_unsorted_fin: wgpu::ComputePipeline,
    hist_pipeline: wgpu::ComputePipeline,
    quantile_pipeline: wgpu::ComputePipeline,
    l3_heatmap_pipeline: wgpu::ComputePipeline,
    render_m4_rgba8: wgpu::RenderPipeline,
    render_m4_f16: wgpu::RenderPipeline,
    render_heatmap_rgba8: wgpu::RenderPipeline,
    render_dag_rgba8: wgpu::RenderPipeline,
}

impl GpuEngine {
    /// Initializes a headless `GpuEngine` synchronously using `pollster`.
    pub fn new_headless() -> Result<Self, GpuError> {
        pollster::block_on(Self::new_headless_async())
    }

    pub async fn new_headless_async() -> Result<Self, GpuError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            })
            .await
            .map_err(|e| GpuError::NoAdapter(e.to_string()))?;

        let info = adapter.get_info();
        let adapter_name = info.name.clone();
        let backend = format!("{:?}", info.backend);

        let supports_timestamps = adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let mut required_features = wgpu::Features::empty();
        if supports_timestamps {
            required_features |= wgpu::Features::TIMESTAMP_QUERY;
        }

        let adapter_limits = adapter.limits();
        let required_limits = wgpu::Limits {
            max_storage_buffer_binding_size: adapter_limits
                .max_storage_buffer_binding_size
                .min(512 * 1024 * 1024),
            max_buffer_size: adapter_limits.max_buffer_size.min(512 * 1024 * 1024),
            ..Default::default()
        };

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("panegrid_device"),
                required_features,
                required_limits,
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
            })
            .await
            .map_err(|e| GpuError::RequestDevice(e.to_string()))?;

        let timestamp_period_ns = queue.get_timestamp_period();

        let mk_compute = |label: &str, body: &str, entry: &str| {
            let src = format!("{SHADER_DW_COMMON}\n{body}");
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };

        let cross_filter_pipeline = mk_compute("cross_filter", SHADER_CROSS_FILTER, "main");
        let m4_sorted_pipeline = mk_compute("m4_sorted", SHADER_M4_SORTED, "main");

        let m4_unsorted_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("m4_unsorted"),
            source: wgpu::ShaderSource::Wgsl(
                format!("{SHADER_DW_COMMON}\n{SHADER_M4_UNSORTED}").into(),
            ),
        });
        let mk_unsorted = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &m4_unsorted_mod,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };
        let m4_unsorted_clear = mk_unsorted("clear");
        let m4_unsorted_p1 = mk_unsorted("pass1_bounds_hi");
        let m4_unsorted_p2 = mk_unsorted("pass2_bounds_lo");
        let m4_unsorted_p3 = mk_unsorted("pass3_witness_idx");
        let m4_unsorted_fin = mk_unsorted("finalize");

        let hist_pipeline = mk_compute("viewport_hist", SHADER_VIEWPORT_HIST, "main");
        let quantile_pipeline = mk_compute("viewport_quantile", SHADER_VIEWPORT_QUANTILE, "main");
        let l3_heatmap_pipeline = mk_compute("l3_heatmap", SHADER_L3_HEATMAP, "main");

        let render_m4_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("render_m4"),
            source: wgpu::ShaderSource::Wgsl(
                format!("{SHADER_DW_COMMON}\n{SHADER_RENDER_M4}").into(),
            ),
        });
        let mk_render = |label: &str, module: &wgpu::ShaderModule, fmt: PixelFormat| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: None,
                vertex: wgpu::VertexState {
                    module,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: to_wgpu_format(fmt),
                        blend: Some(wgpu::BlendState::REPLACE),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };

        let render_m4_rgba8 = mk_render(
            "render_m4_rgba8",
            &render_m4_mod,
            PixelFormat::Rgba8UnormSrgb,
        );
        let render_m4_f16 = mk_render("render_m4_f16", &render_m4_mod, PixelFormat::Rgba16Float);

        let heatmap_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("render_heatmap"),
            source: wgpu::ShaderSource::Wgsl(SHADER_RENDER_HEATMAP.into()),
        });
        let render_heatmap_rgba8 = mk_render(
            "render_heatmap_rgba8",
            &heatmap_mod,
            PixelFormat::Rgba8UnormSrgb,
        );

        let dag_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("render_dag"),
            source: wgpu::ShaderSource::Wgsl(SHADER_RENDER_DAG.into()),
        });
        let render_dag_rgba8 = mk_render("render_dag_rgba8", &dag_mod, PixelFormat::Rgba8UnormSrgb);

        Ok(Self {
            device,
            queue,
            adapter_name,
            backend,
            supports_timestamps,
            timestamp_period_ns,
            cross_filter_pipeline,
            m4_sorted_pipeline,
            m4_unsorted_clear,
            m4_unsorted_p1,
            m4_unsorted_p2,
            m4_unsorted_p3,
            m4_unsorted_fin,
            hist_pipeline,
            quantile_pipeline,
            l3_heatmap_pipeline,
            render_m4_rgba8,
            render_m4_f16,
            render_heatmap_rgba8,
            render_dag_rgba8,
        })
    }

    /// Uploads a `RebasedChunk` into GPU double-word storage buffers (`vec2<u32>`).
    pub fn upload_chunk(&self, chunk: &RebasedChunk) -> GpuResidentChunk {
        let row_count = chunk.x_dw.len() as u32;
        let word_count = chunk.x_dw.len().div_ceil(32).max(1) as u32;
        let (x_min_dw, x_max_dw) = chunk.x_bounds_dw();
        let (y_min_dw, y_max_dw) = chunk.y_bounds_dw();

        let x_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("panegrid_x_dw"),
                contents: bytemuck::cast_slice(&chunk.x_dw),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            });
        let y_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("panegrid_y_dw"),
                contents: bytemuck::cast_slice(&chunk.y_dw),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            });
        let cat_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("panegrid_category"),
                contents: bytemuck::cast_slice(&chunk.category),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            });
        let mask_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("panegrid_mask_words"),
            size: (word_count as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let visible_count_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("panegrid_visible_count"),
            size: 4,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let l3_buf = if !chunk.columns.l3_depth.is_empty() {
            let mut entries = Vec::with_capacity(chunk.columns.l3_depth.len() * 10);
            for row in &chunk.columns.l3_depth {
                for lvl in 0..10 {
                    entries.push(L3EntryGpu {
                        ts_dw: row.ts_dw.to_words(),
                        mid_px_dw: row.mid_px_dw.to_words(),
                        bid_sum: row.bid_depth[lvl].max(0) as f32,
                        ask_sum: row.ask_depth[lvl].max(0) as f32,
                        level: lvl as u32,
                        qty: row.child_fill_qty.max(0) as u32,
                    });
                }
            }
            let buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("panegrid_l3_entries"),
                    contents: bytemuck::cast_slice(&entries),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            Some((buf, entries.len() as u32))
        } else {
            None
        };

        GpuResidentChunk {
            row_count,
            word_count,
            x_sorted: chunk.meta.x_sorted,
            x_origin_i64: chunk.meta.x_origin_i64,
            y_origin_i64: chunk.meta.y_origin_i64,
            x_min_dw,
            x_max_dw,
            y_min_dw,
            y_max_dw,
            x_buf,
            y_buf,
            cat_buf,
            mask_buf,
            visible_count_buf,
            l3_buf,
        }
    }

    fn read_buffer_vec<T: Pod>(
        &self,
        src: &wgpu::Buffer,
        count: usize,
    ) -> Result<Vec<T>, GpuError> {
        let byte_len = (count * std::mem::size_of::<T>()) as u64;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("panegrid_read_staging"),
            size: byte_len.max(4),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("panegrid_read_enc"),
            });
        encoder.copy_buffer_to_buffer(src, 0, &staging, 0, byte_len);
        self.queue.submit(Some(encoder.finish()));

        let slice = staging.slice(0..byte_len);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| GpuError::BufferMap(e.to_string()))?;
        rx.recv()
            .map_err(|e| GpuError::BufferMap(e.to_string()))?
            .map_err(|e| GpuError::BufferMap(e.to_string()))?;
        let view = slice
            .get_mapped_range()
            .map_err(|e| GpuError::BufferMap(e.to_string()))?;
        let out: Vec<T> = bytemuck::cast_slice(&view).to_vec();
        drop(view);
        staging.unmap();
        Ok(out)
    }

    /// Runs GPU cross-filtering and exact M4 pixel-column decimation on `resident`.
    /// Returns the exact M4 buckets, the GPU-resident bucket buffer (for zero-copy rendering),
    /// and measured timing information.
    #[allow(clippy::too_many_arguments)]
    pub fn run_cross_filter_and_m4(
        &self,
        resident: &GpuResidentChunk,
        x_min_dw: DwU32,
        x_max_dw: DwU32,
        y_min_filter: Option<DwU32>,
        y_max_filter: Option<DwU32>,
        category_mask: u32,
        width_px: u32,
    ) -> Result<(Vec<M4Bucket>, wgpu::Buffer, GpuTimingReport), GpuError> {
        if width_px == 0 {
            return Err(GpuError::InvalidParams("width_px must be > 0".into()));
        }
        let buckets_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("panegrid_m4_buckets"),
            size: (width_px as u64) * (std::mem::size_of::<M4Bucket>() as u64),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let filter_params = FilterParams {
            row_count: resident.row_count,
            word_count: resident.word_count,
            use_y_min: u32::from(y_min_filter.is_some()),
            use_y_max: u32::from(y_max_filter.is_some()),
            x_min: x_min_dw.to_words(),
            x_max: x_max_dw.to_words(),
            y_min: y_min_filter.unwrap_or(DwU32::ZERO).to_words(),
            y_max: y_max_filter.unwrap_or(DwU32::ZERO).to_words(),
            category_mask,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let filter_ubuf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("panegrid_filter_params"),
                contents: bytemuck::bytes_of(&filter_params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let m4_params = M4Params {
            row_count: resident.row_count,
            width: width_px,
            _pad0: 0,
            _pad1: 0,
            x_min: x_min_dw.to_words(),
            x_max: x_max_dw.to_words(),
        };
        let m4_ubuf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("panegrid_m4_params"),
                contents: bytemuck::bytes_of(&m4_params),
                usage: wgpu::BufferUsages::UNIFORM,
            });

        self.queue
            .write_buffer(&resident.visible_count_buf, 0, &[0u8; 4]);

        let filter_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cross_filter_bg"),
            layout: &self.cross_filter_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: resident.x_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: resident.y_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: resident.cat_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: filter_ubuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: resident.mask_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: resident.visible_count_buf.as_entire_binding(),
                },
            ],
        });

        let ts_resources = if self.supports_timestamps {
            let qs = self.device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("panegrid_ts_qs"),
                ty: wgpu::QueryType::Timestamp,
                count: 4,
            });
            let resolve = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("panegrid_ts_resolve"),
                size: 32,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            Some((qs, resolve))
        } else {
            None
        };

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("panegrid_filter_m4_enc"),
            });

        let filter_ts = ts_resources
            .as_ref()
            .map(|(qs, _)| wgpu::ComputePassTimestampWrites {
                query_set: qs,
                beginning_of_pass_write_index: Some(0),
                end_of_pass_write_index: Some(1),
            });
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cross_filter_pass"),
                timestamp_writes: filter_ts,
            });
            cpass.set_pipeline(&self.cross_filter_pipeline);
            cpass.set_bind_group(0, &filter_bg, &[]);
            cpass.dispatch_workgroups(resident.row_count.div_ceil(256), 1, 1);
        }

        let m4_ts = ts_resources
            .as_ref()
            .map(|(qs, _)| wgpu::ComputePassTimestampWrites {
                query_set: qs,
                beginning_of_pass_write_index: Some(2),
                end_of_pass_write_index: Some(3),
            });

        if resident.x_sorted {
            let m4_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("m4_sorted_bg"),
                layout: &self.m4_sorted_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: resident.x_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: resident.y_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: resident.mask_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: m4_ubuf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: buckets_buf.as_entire_binding(),
                    },
                ],
            });
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("m4_sorted_pass"),
                timestamp_writes: m4_ts,
            });
            cpass.set_pipeline(&self.m4_sorted_pipeline);
            cpass.set_bind_group(0, &m4_bg, &[]);
            cpass.dispatch_workgroups(width_px, 1, 1);
        } else {
            let atomic_cols = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("m4_atomic_cols"),
                size: (width_px as u64) * 36,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let mk_bg = |pipeline: &wgpu::ComputePipeline| {
                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("m4_unsorted_bg"),
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: resident.x_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: resident.y_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: resident.mask_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: m4_ubuf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: atomic_cols.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: buckets_buf.as_entire_binding(),
                        },
                    ],
                })
            };
            let bg_clear = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("m4_unsorted_clear_bg"),
                layout: &self.m4_unsorted_clear.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: m4_ubuf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: atomic_cols.as_entire_binding(),
                    },
                ],
            });
            let bg_p1 = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("m4_unsorted_p1_bg"),
                layout: &self.m4_unsorted_p1.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: resident.x_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: resident.y_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: resident.mask_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: m4_ubuf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: atomic_cols.as_entire_binding(),
                    },
                ],
            });
            let bg_p2 = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("m4_unsorted_p2_bg"),
                layout: &self.m4_unsorted_p2.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: resident.x_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: resident.y_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: resident.mask_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: m4_ubuf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: atomic_cols.as_entire_binding(),
                    },
                ],
            });
            let bg_p3 = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("m4_unsorted_p3_bg"),
                layout: &self.m4_unsorted_p3.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: resident.x_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: resident.y_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: resident.mask_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: m4_ubuf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: atomic_cols.as_entire_binding(),
                    },
                ],
            });
            let bg_fin = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("m4_unsorted_fin_bg"),
                layout: &self.m4_unsorted_fin.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: resident.y_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: m4_ubuf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: atomic_cols.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: buckets_buf.as_entire_binding(),
                    },
                ],
            });
            let _ = mk_bg;
            let row_wg = resident.row_count.div_ceil(256);
            let col_wg = width_px.div_ceil(256);
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("m4_unsorted_pass"),
                timestamp_writes: m4_ts,
            });
            cpass.set_pipeline(&self.m4_unsorted_clear);
            cpass.set_bind_group(0, &bg_clear, &[]);
            cpass.dispatch_workgroups(col_wg, 1, 1);

            cpass.set_pipeline(&self.m4_unsorted_p1);
            cpass.set_bind_group(0, &bg_p1, &[]);
            cpass.dispatch_workgroups(row_wg, 1, 1);

            cpass.set_pipeline(&self.m4_unsorted_p2);
            cpass.set_bind_group(0, &bg_p2, &[]);
            cpass.dispatch_workgroups(row_wg, 1, 1);

            cpass.set_pipeline(&self.m4_unsorted_p3);
            cpass.set_bind_group(0, &bg_p3, &[]);
            cpass.dispatch_workgroups(row_wg, 1, 1);

            cpass.set_pipeline(&self.m4_unsorted_fin);
            cpass.set_bind_group(0, &bg_fin, &[]);
            cpass.dispatch_workgroups(col_wg, 1, 1);
        }

        if let Some((qs, resolve)) = &ts_resources {
            encoder.resolve_query_set(qs, 0..4, resolve, 0);
        }

        let t0 = Instant::now();
        self.queue.submit(Some(encoder.finish()));
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| GpuError::BufferMap(e.to_string()))?;
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let gpu_compute_ms = if let Some((_, resolve)) = &ts_resources {
            let stamps: Vec<u64> = self.read_buffer_vec(resolve, 4)?;
            let cf_ns = stamps[1].saturating_sub(stamps[0]);
            let m4_ns = stamps[3].saturating_sub(stamps[2]);
            let total_ns = cf_ns + m4_ns;
            if total_ns > 0 {
                Some((total_ns as f64) * (self.timestamp_period_ns as f64) / 1e6)
            } else {
                None
            }
        } else {
            None
        };

        let visible_count = self.read_buffer_vec::<u32>(&resident.visible_count_buf, 1)?[0];
        let buckets = self.read_buffer_vec::<M4Bucket>(&buckets_buf, width_px as usize)?;

        let report = GpuTimingReport {
            adapter_name: self.adapter_name.clone(),
            backend: self.backend.clone(),
            row_count: resident.row_count,
            width_px,
            visible_count,
            wall_ms,
            gpu_compute_ms,
            used_sorted_m4: resident.x_sorted,
        };
        Ok((buckets, buckets_buf, report))
    }

    /// Computes an exact 64-bin value histogram on the GPU using the active cross-filter mask.
    pub fn run_gpu_histogram(
        &self,
        resident: &GpuResidentChunk,
        y_min_dw: DwU32,
        y_max_dw: DwU32,
    ) -> Result<[u32; HISTOGRAM_BINS], GpuError> {
        let hist_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("panegrid_hist_bins"),
            size: (HISTOGRAM_BINS as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue
            .write_buffer(&hist_buf, 0, &[0u8; HISTOGRAM_BINS * 4]);

        let params = HistParams {
            row_count: resident.row_count,
            bins: HISTOGRAM_BINS as u32,
            _pad0: 0,
            _pad1: 0,
            y_min: y_min_dw.to_words(),
            y_max: y_max_dw.to_words(),
        };
        let ubuf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("panegrid_hist_params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("viewport_hist_bg"),
            layout: &self.hist_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: resident.y_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: resident.mask_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: ubuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: hist_buf.as_entire_binding(),
                },
            ],
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("viewport_hist_enc"),
            });
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("viewport_hist_pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.hist_pipeline);
            cpass.set_bind_group(0, &bg, &[]);
            cpass.dispatch_workgroups(resident.row_count.div_ceil(256), 1, 1);
        }
        self.queue.submit(Some(encoder.finish()));
        let vec = self.read_buffer_vec::<u32>(&hist_buf, HISTOGRAM_BINS)?;
        let mut out = [0u32; HISTOGRAM_BINS];
        out.copy_from_slice(&vec);
        Ok(out)
    }

    /// Computes exact signed 64-bit order statistics (`p01, p05, p25, p50, p75, p95, p99`)
    /// directly on the GPU via 8-pass radix-256 double-word selection (INV-05).
    pub fn run_gpu_exact_quantiles(
        &self,
        resident: &GpuResidentChunk,
        visible_count: u32,
    ) -> Result<[DwU32; NUM_QUANTILES], GpuError> {
        if visible_count == 0 {
            return Ok([DwU32::ZERO; NUM_QUANTILES]);
        }
        let nums = [1u64, 5, 25, 50, 75, 95, 99];
        let mut ranks: [u64; NUM_QUANTILES] =
            std::array::from_fn(|i| (((visible_count as u64) - 1) * nums[i]) / 100);
        let mut prefixes = [0u64; NUM_QUANTILES];

        let hist_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("panegrid_quantile_hist"),
            size: (NUM_QUANTILES * 256 * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let zeros = vec![0u8; NUM_QUANTILES * 256 * 4];
        let params_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("panegrid_quantile_params"),
            size: std::mem::size_of::<QuantileParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("viewport_quantile_bg"),
            layout: &self.quantile_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: resident.y_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: resident.mask_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: hist_buf.as_entire_binding(),
                },
            ],
        });

        let mut mask_u64 = 0u64;
        for pass in 0..8u32 {
            let shift = 56 - pass * 8;
            let mut packed_prefix = [[0u32; 4]; 4];
            for (q, &pref) in prefixes.iter().enumerate() {
                let p_hi = (pref >> 32) as u32;
                let p_lo = pref as u32;
                let slot = q >> 1;
                if (q & 1) == 0 {
                    packed_prefix[slot][0] = p_hi;
                    packed_prefix[slot][1] = p_lo;
                } else {
                    packed_prefix[slot][2] = p_hi;
                    packed_prefix[slot][3] = p_lo;
                }
            }
            let qp = QuantileParams {
                row_count: resident.row_count,
                shift,
                mask_hi: (mask_u64 >> 32) as u32,
                mask_lo: mask_u64 as u32,
                prefix: packed_prefix,
            };
            self.queue.write_buffer(&hist_buf, 0, &zeros);
            self.queue
                .write_buffer(&params_buf, 0, bytemuck::bytes_of(&qp));

            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("viewport_quantile_enc"),
                });
            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("viewport_quantile_pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.quantile_pipeline);
                cpass.set_bind_group(0, &bg, &[]);
                cpass.dispatch_workgroups(resident.row_count.div_ceil(256), 1, 1);
            }
            self.queue.submit(Some(encoder.finish()));

            let counts = self.read_buffer_vec::<u32>(&hist_buf, NUM_QUANTILES * 256)?;
            for q in 0..NUM_QUANTILES {
                let slice = &counts[q * 256..(q + 1) * 256];
                let mut cum = 0u64;
                let mut chosen = 255u64;
                for (b, &cnt) in slice.iter().enumerate() {
                    let c = cnt as u64;
                    if cum + c > ranks[q] {
                        ranks[q] -= cum;
                        chosen = b as u64;
                        break;
                    }
                    cum += c;
                }
                prefixes[q] |= chosen << shift;
            }
            mask_u64 |= 0xFFu64 << shift;
        }

        Ok(std::array::from_fn(|q| {
            DwU32::from_order_key_u64(prefixes[q])
        }))
    }

    /// Renders a GPU-resident `M4Bucket` buffer onto `surface` with optional
    /// 1-LSB triangular blue-noise dithering against OLED gradient banding.
    pub fn render_m4_to_surface(
        &self,
        surface: &mut HeadlessTextureSurface,
        buckets_buf: &wgpu::Buffer,
        y_min_dw: DwU32,
        y_max_dw: DwU32,
    ) -> Result<(), GpuError> {
        let frame = surface.acquire_frame()?;
        let cfg = surface.config();
        let is_hdr = matches!(cfg.format, PixelFormat::Rgba16Float);
        let pipeline = if is_hdr {
            &self.render_m4_f16
        } else {
            &self.render_m4_rgba8
        };

        let rp = RenderParams {
            width: cfg.width,
            height: cfg.height,
            oled_dither_enabled: u32::from(cfg.oled_dither_enabled),
            is_hdr_target: u32::from(is_hdr),
            y_min: y_min_dw.to_words(),
            y_max: y_max_dw.to_words(),
            bg_color: [0.025, 0.032, 0.052, 1.0],
            envelope_color: [0.16, 0.72, 0.96, 1.0],
            spike_color: [1.0, 0.34, 0.36, 1.0],
        };
        let ubuf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("render_m4_params"),
                contents: bytemuck::bytes_of(&rp),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("render_m4_bg"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buckets_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: ubuf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("render_m4_enc"),
            });
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("render_m4_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: surface.view(),
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rpass.set_pipeline(pipeline);
            rpass.set_bind_group(0, &bg, &[]);
            rpass.draw(0..3, 0..1);
        }
        self.queue.submit(Some(encoder.finish()));
        surface.present(frame)?;
        Ok(())
    }

    /// Accumulates and renders a 2D L3 liquidity depth heatmap onto `surface`.
    pub fn render_l3_heatmap_to_surface(
        &self,
        surface: &mut HeadlessTextureSurface,
        resident: &GpuResidentChunk,
        x_min_dw: DwU32,
        x_max_dw: DwU32,
        y_min_dw: DwU32,
        y_max_dw: DwU32,
    ) -> Result<u32, GpuError> {
        let Some((l3_buf, entry_count)) = &resident.l3_buf else {
            return Err(GpuError::InvalidParams("chunk has no L3 depth rows".into()));
        };
        let frame = surface.acquire_frame()?;
        let cfg = surface.config();
        let cells = (cfg.width as usize) * (cfg.height as usize);
        let bid_grid = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("l3_bid_grid"),
            size: (cells * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let ask_grid = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("l3_ask_grid"),
            size: (cells * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let zeros = vec![0u8; cells * 4];
        self.queue.write_buffer(&bid_grid, 0, &zeros);
        self.queue.write_buffer(&ask_grid, 0, &zeros);

        let hp = HeatmapParams {
            entry_count: *entry_count,
            width: cfg.width,
            height: cfg.height,
            _pad: 0,
            x_min: x_min_dw.to_words(),
            x_max: x_max_dw.to_words(),
            y_min: y_min_dw.to_words(),
            y_max: y_max_dw.to_words(),
        };
        let h_ubuf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("l3_heatmap_params"),
                contents: bytemuck::bytes_of(&hp),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let cbg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("l3_compute_bg"),
            layout: &self.l3_heatmap_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: l3_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: h_ubuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: bid_grid.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: ask_grid.as_entire_binding(),
                },
            ],
        });

        let mut enc1 = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("l3_accum_enc"),
            });
        {
            let mut cpass = enc1.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("l3_accum_pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.l3_heatmap_pipeline);
            cpass.set_bind_group(0, &cbg, &[]);
            cpass.dispatch_workgroups(entry_count.div_ceil(256), 1, 1);
        }
        self.queue.submit(Some(enc1.finish()));

        let bid_vals = self.read_buffer_vec::<u32>(&bid_grid, cells)?;
        let ask_vals = self.read_buffer_vec::<u32>(&ask_grid, cells)?;
        let max_d = bid_vals
            .iter()
            .chain(ask_vals.iter())
            .copied()
            .max()
            .unwrap_or(1)
            .max(1);

        let hrp = HeatmapRenderParams {
            width: cfg.width,
            height: cfg.height,
            oled_dither_enabled: u32::from(cfg.oled_dither_enabled),
            is_hdr_target: u32::from(matches!(cfg.format, PixelFormat::Rgba16Float)),
            max_density: max_d as f32,
            _pad0: 0.0,
            _pad1: 0.0,
            _pad2: 0.0,
        };
        let r_ubuf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("l3_render_params"),
                contents: bytemuck::bytes_of(&hrp),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let rbg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("l3_render_bg"),
            layout: &self.render_heatmap_rgba8.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: bid_grid.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: ask_grid.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: r_ubuf.as_entire_binding(),
                },
            ],
        });
        let mut enc2 = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("l3_render_enc"),
            });
        {
            let mut rpass = enc2.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("l3_render_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: surface.view(),
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rpass.set_pipeline(&self.render_heatmap_rgba8);
            rpass.set_bind_group(0, &rbg, &[]);
            rpass.draw(0..3, 0..1);
        }
        self.queue.submit(Some(enc2.finish()));
        surface.present(frame)?;
        Ok(max_d)
    }

    /// Renders instanced causal DAG / flamechart bounding boxes onto `surface`.
    pub fn render_dag_to_surface(
        &self,
        surface: &mut HeadlessTextureSurface,
        boxes: &[DagLayoutBox],
    ) -> Result<(), GpuError> {
        if boxes.is_empty() {
            return Err(GpuError::InvalidParams(
                "DAG layout box slice is empty".into(),
            ));
        }
        let frame = surface.acquire_frame()?;
        let box_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("dag_boxes"),
                contents: bytemuck::cast_slice(boxes),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("render_dag_bg"),
            layout: &self.render_dag_rgba8.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: box_buf.as_entire_binding(),
            }],
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("render_dag_enc"),
            });
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("render_dag_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: surface.view(),
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.025,
                            g: 0.032,
                            b: 0.052,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rpass.set_pipeline(&self.render_dag_rgba8);
            rpass.set_bind_group(0, &bg, &[]);
            rpass.draw(0..6, 0..(boxes.len() as u32));
        }
        self.queue.submit(Some(encoder.finish()));
        surface.present(frame)?;
        Ok(())
    }
}

/// Independent pure-CPU reference rasterizer mirroring `render_m4.wgsl` for
/// deterministic headless `SSIM >= 0.995` validation (INV-04).
pub fn render_m4_cpu_reference(
    buckets: &[M4Bucket],
    width: u32,
    height: u32,
    y_min_dw: DwU32,
    y_max_dw: DwU32,
    oled_dither_enabled: bool,
) -> Vec<u8> {
    let mut out = vec![0u8; (width as usize) * (height as usize) * 4];
    let h_f = (height.max(1) - 1) as f32;
    let bg = [0.025f32, 0.032, 0.052];
    let env_c = [0.16f32, 0.72, 0.96];
    let spk_c = [1.0f32, 0.34, 0.36];

    // Convert linear color to sRGB byte matching Rgba8UnormSrgb attachment encoding.
    let to_srgb_u8 = |lin: f32| -> u8 {
        let x = lin.clamp(0.0, 1.0);
        let s = if x <= 0.003_130_8 {
            x * 12.92
        } else {
            1.055 * x.powf(1.0 / 2.4) - 0.055
        };
        (s.clamp(0.0, 1.0) * 255.0).round() as u8
    };

    for py in 0..height {
        let uv_y = ((py as f32) + 0.5) / (height as f32);
        let grad = 0.04 * uv_y;
        for px in 0..width {
            let mut r = bg[0] + grad * 0.4;
            let mut g = bg[1] + grad * 0.7;
            let mut b = bg[2] + grad;
            if (px % 128) == 0 || (py % 96) == 0 {
                r += 0.02;
                g += 0.03;
                b += 0.045;
            }
            if let Some(bk) = buckets.get(px as usize)
                && bk.count > 0
            {
                let ny_min = dw_norm_f32(bk.min_val, y_min_dw, y_max_dw);
                let ny_max = dw_norm_f32(bk.max_val, y_min_dw, y_max_dw);
                let ny_first = dw_norm_f32(bk.first_val, y_min_dw, y_max_dw);
                let ny_last = dw_norm_f32(bk.last_val, y_min_dw, y_max_dw);
                let y_top = ((1.0 - ny_max) * h_f).floor() as u32;
                let y_bot = ((1.0 - ny_min) * h_f).ceil() as u32;
                let y_f = ((1.0 - ny_first) * h_f).round() as u32;
                let y_l = ((1.0 - ny_last) * h_f).round() as u32;
                if py >= y_top && py <= y_bot {
                    let span_px = (y_bot - y_top) as f32;
                    let smix = ((span_px - 18.0) / 80.0).clamp(0.0, 1.0);
                    r = env_c[0] + (spk_c[0] - env_c[0]) * smix;
                    g = env_c[1] + (spk_c[1] - env_c[1]) * smix;
                    b = env_c[2] + (spk_c[2] - env_c[2]) * smix;
                    if py == y_f || py == y_l {
                        r += (1.0 - r) * 0.35;
                        g += (1.0 - g) * 0.35;
                        b += (1.0 - b) * 0.35;
                    }
                }
            }
            if oled_dither_enabled {
                let d = panegrid_core::dither_triangle_blue_noise(px, py) / 255.0;
                r = (r + d).clamp(0.0, 1.0);
                g = (g + d).clamp(0.0, 1.0);
                b = (b + d).clamp(0.0, 1.0);
            }
            let off = ((py * width + px) * 4) as usize;
            out[off] = to_srgb_u8(r);
            out[off + 1] = to_srgb_u8(g);
            out[off + 2] = to_srgb_u8(b);
            out[off + 3] = 255;
        }
    }
    out
}
