//! PyO3 0.30.1 + pyo3-arrow 0.21.0 zero-copy `PyCapsule` native extension
//! (`panegrid._native`) exposing Arrow ingestion, double-word inspection,
//! GPU/CPU M4 + viewport summaries (`<= 4 KiB`), and MCP JSON-RPC dispatch.

use arrow_array::RecordBatch;
use panegrid_core::{
    DwU32, HistogramSummary, PixelFormat, RebasedChunk, SurfaceConfig, compute_baseline_histogram,
    compute_cross_filter, compute_m4_oracle, compute_viewport_metrics, encode_arrow_ipc_stream,
    generate_backsplice_fixture, generate_chronicle_fixture, generate_proofmark_fixture,
    generate_trammel_fixture, ingest_arrow_ipc_stream, ingest_record_batches,
};
use panegrid_gpu::{GpuEngine, HeadlessTextureSurface, write_rgba8_png};
use panegrid_protocol::{
    MAX_VIEWPORT_SUMMARY_BYTES, McpEngineState, ViewportSummary, encode_pgvp_binary,
    encode_pgvp_json, handle_mcp_request,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use pyo3_arrow::PyRecordBatchReader;

fn err_to_py<E: std::fmt::Display>(e: E) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

/// Zero-copy Apache Arrow-backed `panegrid` engine in Python.
#[pyclass(name = "Engine")]
pub struct PyEngine {
    chunk: RebasedChunk,
    baseline: HistogramSummary,
    seq_id: u64,
    width_px: u32,
    height_px: u32,
}

#[pymethods]
impl PyEngine {
    /// Constructs an engine zero-copy from any Python object implementing `__arrow_c_stream__`
    /// (e.g., `pyarrow.Table`, `pyarrow.RecordBatchReader`, `polars.DataFrame`, `duckdb` relation).
    #[staticmethod]
    #[pyo3(signature = (stream, width_px=1280, height_px=720))]
    fn from_arrow(stream: PyRecordBatchReader, width_px: u32, height_px: u32) -> PyResult<Self> {
        let reader = stream.into_reader()?;
        let schema = reader.schema();
        let mut batches: Vec<RecordBatch> = Vec::new();
        for item in reader {
            batches.push(item.map_err(|e| PyValueError::new_err(e.to_string()))?);
        }
        let chunk = ingest_record_batches(schema.as_ref(), &batches)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let baseline = compute_baseline_histogram(&chunk);
        Ok(Self {
            chunk,
            baseline,
            seq_id: 1,
            width_px: width_px.max(1),
            height_px: height_px.max(1),
        })
    }

    /// Constructs an engine from raw Apache Arrow IPC stream bytes.
    #[staticmethod]
    #[pyo3(signature = (ipc_bytes, width_px=1280, height_px=720))]
    fn from_arrow_ipc(ipc_bytes: &[u8], width_px: u32, height_px: u32) -> PyResult<Self> {
        let chunk =
            ingest_arrow_ipc_stream(ipc_bytes).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let baseline = compute_baseline_histogram(&chunk);
        Ok(Self {
            chunk,
            baseline,
            seq_id: 1,
            width_px: width_px.max(1),
            height_px: height_px.max(1),
        })
    }

    #[getter]
    fn schema_name(&self) -> String {
        self.chunk.meta.schema.as_str().to_string()
    }

    #[getter]
    fn row_count(&self) -> u32 {
        self.chunk.meta.row_count
    }

    #[getter]
    fn x_origin_i64(&self) -> i64 {
        self.chunk.meta.x_origin_i64
    }

    #[getter]
    fn y_origin_i64(&self) -> i64 {
        self.chunk.meta.y_origin_i64
    }

    #[getter]
    fn x_sorted(&self) -> bool {
        self.chunk.meta.x_sorted
    }

    /// Computes a bounded `<= 4096` byte JSON viewport summary.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (x_min_ns=None, x_max_ns=None, y_min=None, y_max=None, category_mask=u32::MAX, max_outliers=12))]
    fn summary_json(
        &mut self,
        x_min_ns: Option<i64>,
        x_max_ns: Option<i64>,
        y_min: Option<i64>,
        y_max: Option<i64>,
        category_mask: u32,
        max_outliers: usize,
    ) -> PyResult<String> {
        let summary = self.compute_summary(
            x_min_ns,
            x_max_ns,
            y_min,
            y_max,
            category_mask,
            max_outliers,
        )?;
        encode_pgvp_json(&summary).map_err(err_to_py)
    }

    /// Computes a bounded `<= 4096` byte binary `PGVP` v1 viewport summary.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (x_min_ns=None, x_max_ns=None, y_min=None, y_max=None, category_mask=u32::MAX, max_outliers=12))]
    fn summary_pgvp<'py>(
        &mut self,
        py: Python<'py>,
        x_min_ns: Option<i64>,
        x_max_ns: Option<i64>,
        y_min: Option<i64>,
        y_max: Option<i64>,
        category_mask: u32,
        max_outliers: usize,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let summary = self.compute_summary(
            x_min_ns,
            x_max_ns,
            y_min,
            y_max,
            category_mask,
            max_outliers,
        )?;
        let bytes = encode_pgvp_binary(&summary).map_err(err_to_py)?;
        Ok(PyBytes::new(py, &bytes))
    }

    /// Renders the resident chunk onto the headless WebGPU/wgpu surface and saves a PNG.
    #[pyo3(signature = (out_path, width_px=None, height_px=None, category_mask=u32::MAX, oled_dither=true))]
    fn render_png(
        &self,
        out_path: String,
        width_px: Option<u32>,
        height_px: Option<u32>,
        category_mask: u32,
        oled_dither: bool,
    ) -> PyResult<(f64, Option<f64>)> {
        let width = width_px.unwrap_or(self.width_px);
        let height = height_px.unwrap_or(self.height_px);
        let gpu = GpuEngine::new_headless().map_err(err_to_py)?;
        let resident = gpu.upload_chunk(&self.chunk);
        let (xmin, xmax) = self.chunk.x_bounds_dw();
        let (ymin, ymax) = self.chunk.y_bounds_dw();
        let (_, m4_buf, report) = gpu
            .run_cross_filter_and_m4(&resident, xmin, xmax, None, None, category_mask, width)
            .map_err(err_to_py)?;
        let mut surface = HeadlessTextureSurface::new(
            gpu.device.clone(),
            gpu.queue.clone(),
            SurfaceConfig {
                width,
                height,
                format: PixelFormat::Rgba8UnormSrgb,
                oled_dither_enabled: oled_dither,
                explicit_present: true,
            },
        )
        .map_err(err_to_py)?;
        gpu.render_m4_to_surface(&mut surface, &m4_buf, ymin, ymax)
            .map_err(err_to_py)?;
        use panegrid_core::PresentationSurface;
        let rgba = surface.readback_rgba8().map_err(err_to_py)?;
        write_rgba8_png(std::path::Path::new(&out_path), &rgba, width, height)
            .map_err(err_to_py)?;
        Ok((report.wall_ms, report.gpu_compute_ms))
    }

    /// Handles a single MCP JSON-RPC 2.0 request string, returning JSON response or `None`.
    fn handle_mcp(&mut self, request_json: &str) -> PyResult<Option<String>> {
        let msg: serde_json::Value =
            serde_json::from_str(request_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let mut state = McpEngineState::new(self.chunk.clone(), self.width_px, self.height_px);
        state.seq_id = self.seq_id;
        let resp = handle_mcp_request(&mut state, &msg);
        self.seq_id = state.seq_id;
        Ok(resp.map(|v| v.to_string()))
    }
}

impl PyEngine {
    fn compute_summary(
        &mut self,
        x_min_ns: Option<i64>,
        x_max_ns: Option<i64>,
        y_min: Option<i64>,
        y_max: Option<i64>,
        category_mask: u32,
        max_outliers: usize,
    ) -> PyResult<ViewportSummary> {
        let xmin_i = x_min_ns
            .unwrap_or(self.chunk.meta.x_min_i64)
            .clamp(self.chunk.meta.x_min_i64, self.chunk.meta.x_max_i64);
        let xmax_i = x_max_ns
            .unwrap_or(self.chunk.meta.x_max_i64)
            .clamp(xmin_i, self.chunk.meta.x_max_i64);
        let xmin_dw = DwU32::from_abs(xmin_i, self.chunk.meta.x_origin_i64).map_err(err_to_py)?;
        let xmax_dw = DwU32::from_abs(xmax_i, self.chunk.meta.x_origin_i64).map_err(err_to_py)?;
        let ymin_dw = y_min
            .map(|v| {
                DwU32::from_abs(
                    v.clamp(self.chunk.meta.y_min_i64, self.chunk.meta.y_max_i64),
                    self.chunk.meta.y_origin_i64,
                )
            })
            .transpose()
            .map_err(err_to_py)?;
        let ymax_dw = y_max
            .map(|v| {
                DwU32::from_abs(
                    v.clamp(self.chunk.meta.y_min_i64, self.chunk.meta.y_max_i64),
                    self.chunk.meta.y_origin_i64,
                )
            })
            .transpose()
            .map_err(err_to_py)?;

        let mask = compute_cross_filter(
            &self.chunk,
            xmin_dw,
            xmax_dw,
            ymin_dw,
            ymax_dw,
            category_mask,
        );
        let m4 = compute_m4_oracle(&self.chunk, &mask, xmin_dw, xmax_dw, self.width_px);
        let metrics = compute_viewport_metrics(
            &self.chunk,
            &mask,
            &m4,
            &self.baseline,
            xmin_dw,
            xmax_dw,
            ymin_dw,
            ymax_dw,
            category_mask,
            max_outliers.clamp(1, 64),
        );
        let summary = ViewportSummary::from_metrics(
            self.chunk.meta.schema,
            self.seq_id,
            self.chunk.meta.x_origin_i64,
            self.chunk.meta.y_origin_i64,
            self.chunk.meta.y_scale_i64,
            self.width_px,
            self.height_px,
            true,
            &metrics,
        )
        .enforce_budget(MAX_VIEWPORT_SUMMARY_BYTES);
        self.seq_id += 1;
        Ok(summary)
    }
}

#[pyfunction]
#[pyo3(signature = (schema_tag, num_rows=1024, seed=42))]
fn generate_fixture_ipc<'py>(
    py: Python<'py>,
    schema_tag: &str,
    num_rows: usize,
    seed: u64,
) -> PyResult<Bound<'py, PyBytes>> {
    let batch = match schema_tag {
        "chronicle.twin_path.v1" => {
            generate_chronicle_fixture(num_rows, seed, Some(num_rows / 3), 25_000_000_000)
        }
        "proofmark.roofline_cert.v1" => generate_proofmark_fixture(num_rows, seed),
        "trammel.step_trace.v1" => generate_trammel_fixture(num_rows, seed),
        "backsplice.causal_dag.v1" => generate_backsplice_fixture(num_rows, seed),
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown schema tag: {other}"
            )));
        }
    }
    .map_err(err_to_py)?;
    let bytes = encode_arrow_ipc_stream(&[batch]).map_err(err_to_py)?;
    Ok(PyBytes::new(py, &bytes))
}

#[pyfunction]
fn max_summary_bytes() -> usize {
    MAX_VIEWPORT_SUMMARY_BYTES
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyEngine>()?;
    m.add_function(wrap_pyfunction!(generate_fixture_ipc, m)?)?;
    m.add_function(wrap_pyfunction!(max_summary_bytes, m)?)?;
    Ok(())
}
