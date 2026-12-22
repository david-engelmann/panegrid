//! Core data plane, epoch-rebased double-word arithmetic, cross-repo Apache Arrow
//! schemas, reference M4 / cross-filter / quantile / Wasserstein algebra, and
//! decoupled `PresentationSurface` contracts for `panegrid`.

pub mod chunk;
pub mod dw;
pub mod error;
pub mod oracle;
pub mod schema;
pub mod surface;

pub use chunk::{
    ChunkColumnSet, ChunkMetadata, DagNodeRow, L3DepthRow, RebasedChunk, SeriesPoint,
    encode_arrow_ipc_stream, ingest_arrow_ipc_stream, ingest_record_batches,
};
pub use dw::{
    DwU32, MAX_SIGNED_DW_SPAN, dw_add, dw_cmp, dw_from_i64, dw_norm_f32, dw_pixel_col, dw_sub,
    dw_to_i64, rebase_i64_slice,
};
pub use error::{PanegridError, Result};
pub use oracle::{
    CrossFilterDelta, CrossFilterMask, DagLayoutBox, HISTOGRAM_BINS, HeatmapGrid, HistogramSummary,
    M4Bucket, M4OracleOutput, OutlierKind, OutlierWitness, QuantileSummary, ViewportMetrics,
    compute_baseline_histogram, compute_cross_filter, compute_dag_layout, compute_l3_heatmap,
    compute_m4_oracle, compute_ssim_rgba8, compute_viewport_metrics, compute_wasserstein1,
    dither_triangle_blue_noise,
};
pub use schema::{
    SCHEMA_BACKSPLICE_CAUSAL_DAG_V1, SCHEMA_CHRONICLE_TWIN_PATH_V1, SCHEMA_GENERIC_TS_V1,
    SCHEMA_PROOFMARK_ROOFLINE_CERT_V1, SCHEMA_TRAMMEL_STEP_TRACE_V1, SchemaKind,
    backsplice_causal_dag_schema, chronicle_twin_path_schema, detect_schema_kind,
    generate_backsplice_fixture, generate_chronicle_fixture, generate_proofmark_fixture,
    generate_trammel_fixture, generic_ts_schema, proofmark_roofline_cert_schema,
    trammel_step_trace_schema, validate_schema,
};
pub use surface::{
    AppLifecycleState, PixelFormat, PresentationSurface, SurfaceCapabilities, SurfaceConfig,
    SurfaceError, SurfaceFrame,
};
