//! WebAssembly bindings exposing `panegrid` zero-JSON Arrow IPC linear-memory ingest,
//! epoch-rebased double-word coordinates, spike-exact M4 decimation, and bounded
//! `<= 4 KiB` `PGVP` algebraic summaries to `@panegrid/core` and `@panegrid/react`.

use panegrid_core::{
    DwU32, HistogramSummary, RebasedChunk, compute_baseline_histogram, compute_cross_filter,
    compute_m4_oracle, compute_viewport_metrics, encode_arrow_ipc_stream,
    generate_backsplice_fixture, generate_chronicle_fixture, generate_proofmark_fixture,
    generate_trammel_fixture, ingest_arrow_ipc_stream,
};
use panegrid_protocol::{
    MAX_VIEWPORT_SUMMARY_BYTES, ViewportSummary, encode_pgvp_binary, encode_pgvp_json,
};
use wasm_bindgen::prelude::*;

/// Stateful WASM handle ingesting Arrow IPC bytes directly from linear memory.
#[wasm_bindgen]
pub struct WasmPanegridEngine {
    chunk: RebasedChunk,
    baseline: HistogramSummary,
    seq_id: u64,
}

#[wasm_bindgen]
impl WasmPanegridEngine {
    /// Constructs an engine from a raw Apache Arrow IPC stream buffer (INV-01).
    #[wasm_bindgen(constructor)]
    pub fn from_arrow_ipc(ipc_bytes: &[u8]) -> Result<WasmPanegridEngine, JsValue> {
        let chunk =
            ingest_arrow_ipc_stream(ipc_bytes).map_err(|e| JsValue::from_str(&e.to_string()))?;
        let baseline = compute_baseline_histogram(&chunk);
        Ok(Self {
            chunk,
            baseline,
            seq_id: 1,
        })
    }

    pub fn schema_name(&self) -> String {
        self.chunk.meta.schema.as_str().to_string()
    }

    pub fn row_count(&self) -> u32 {
        self.chunk.meta.row_count
    }

    pub fn x_origin_i64_str(&self) -> String {
        self.chunk.meta.x_origin_i64.to_string()
    }

    pub fn y_origin_i64_str(&self) -> String {
        self.chunk.meta.y_origin_i64.to_string()
    }

    /// Exports interleaved `[hi_u32, lo_u32, ...]` double-word X coordinates for WebGPU upload.
    pub fn export_x_dw(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.chunk.x_dw.len() * 2);
        for d in &self.chunk.x_dw {
            out.push(d.hi);
            out.push(d.lo);
        }
        out
    }

    /// Exports interleaved `[hi_u32, lo_u32, ...]` double-word Y coordinates for WebGPU upload.
    pub fn export_y_dw(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.chunk.y_dw.len() * 2);
        for d in &self.chunk.y_dw {
            out.push(d.hi);
            out.push(d.lo);
        }
        out
    }

    pub fn export_categories(&self) -> Vec<u32> {
        self.chunk.category.clone()
    }

    /// Computes a bounded `<= 4096` byte binary `PGVP` summary over the active window.
    pub fn summarize_pgvp_binary(
        &mut self,
        x_min_frac: f64,
        x_max_frac: f64,
        category_mask: u32,
        width_px: u32,
        height_px: u32,
    ) -> Result<Vec<u8>, JsValue> {
        let summary =
            self.build_summary(x_min_frac, x_max_frac, category_mask, width_px, height_px);
        encode_pgvp_binary(&summary).map_err(|e| JsValue::from_str(&e.to_string()))
    }

    /// Computes a bounded `<= 4096` byte JSON summary over the active window.
    pub fn summarize_pgvp_json(
        &mut self,
        x_min_frac: f64,
        x_max_frac: f64,
        category_mask: u32,
        width_px: u32,
        height_px: u32,
    ) -> Result<String, JsValue> {
        let summary =
            self.build_summary(x_min_frac, x_max_frac, category_mask, width_px, height_px);
        encode_pgvp_json(&summary).map_err(|e| JsValue::from_str(&e.to_string()))
    }

    fn build_summary(
        &mut self,
        x_min_frac: f64,
        x_max_frac: f64,
        category_mask: u32,
        width_px: u32,
        height_px: u32,
    ) -> ViewportSummary {
        let xmin_f = x_min_frac.clamp(0.0, 1.0);
        let xmax_f = x_max_frac.clamp(xmin_f, 1.0);
        let span = (self.chunk.meta.x_max_i64 as i128) - (self.chunk.meta.x_min_i64 as i128);
        let x0 = self.chunk.meta.x_min_i64 + ((span as f64) * xmin_f).round() as i64;
        let x1 = self.chunk.meta.x_min_i64 + ((span as f64) * xmax_f).round() as i64;
        let x_min_dw = DwU32::from_abs(x0, self.chunk.meta.x_origin_i64).unwrap_or(DwU32::ZERO);
        let x_max_dw = DwU32::from_abs(x1, self.chunk.meta.x_origin_i64).unwrap_or(DwU32::ZERO);

        let mask = compute_cross_filter(&self.chunk, x_min_dw, x_max_dw, None, None, category_mask);
        let w = width_px.max(1);
        let h = height_px.max(1);
        let m4 = compute_m4_oracle(&self.chunk, &mask, x_min_dw, x_max_dw, w);
        let metrics = compute_viewport_metrics(
            &self.chunk,
            &mask,
            &m4,
            &self.baseline,
            x_min_dw,
            x_max_dw,
            None,
            None,
            category_mask,
            12,
        );
        let summary = ViewportSummary::from_metrics(
            self.chunk.meta.schema,
            self.seq_id,
            self.chunk.meta.x_origin_i64,
            self.chunk.meta.y_origin_i64,
            self.chunk.meta.y_scale_i64,
            w,
            h,
            true,
            &metrics,
        )
        .enforce_budget(MAX_VIEWPORT_SUMMARY_BYTES);
        self.seq_id += 1;
        summary
    }
}

/// Generates a deterministic Arrow IPC stream fixture directly inside WASM for browser demos.
#[wasm_bindgen]
pub fn generate_demo_arrow_ipc(
    schema_tag: &str,
    num_rows: u32,
    seed: u32,
) -> Result<Vec<u8>, JsValue> {
    let n = num_rows.clamp(16, 200_000) as usize;
    let s = seed as u64;
    let batch = match schema_tag {
        "chronicle.twin_path.v1" => generate_chronicle_fixture(n, s, Some(n / 3), 25_000_000_000),
        "proofmark.roofline_cert.v1" => generate_proofmark_fixture(n, s),
        "trammel.step_trace.v1" => generate_trammel_fixture(n, s),
        "backsplice.causal_dag.v1" => generate_backsplice_fixture(n, s),
        other => {
            return Err(JsValue::from_str(&format!("unknown schema tag: {other}")));
        }
    }
    .map_err(|e| JsValue::from_str(&e.to_string()))?;
    encode_arrow_ipc_stream(&[batch]).map_err(|e| JsValue::from_str(&e.to_string()))
}

#[wasm_bindgen]
pub fn max_viewport_summary_bytes() -> u32 {
    MAX_VIEWPORT_SUMMARY_BYTES as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wasm_engine_roundtrips_arrow_ipc_and_4kib_summary() {
        let batch = generate_chronicle_fixture(128, 5, Some(40), 50_000_000_000).unwrap();
        let ipc = encode_arrow_ipc_stream(&[batch]).unwrap();
        let mut engine = WasmPanegridEngine::from_arrow_ipc(&ipc).unwrap();
        assert_eq!(engine.schema_name(), "chronicle.twin_path.v1");
        assert_eq!(engine.row_count(), 128);
        assert_eq!(engine.export_x_dw().len(), 256);
        let json = engine
            .summarize_pgvp_json(0.0, 1.0, u32::MAX, 320, 180)
            .unwrap();
        assert!(json.len() <= MAX_VIEWPORT_SUMMARY_BYTES);
        let bin = engine
            .summarize_pgvp_binary(0.0, 1.0, u32::MAX, 320, 180)
            .unwrap();
        assert!(bin.len() <= MAX_VIEWPORT_SUMMARY_BYTES);
    }
}
