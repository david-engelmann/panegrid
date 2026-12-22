//! Zero-JSON Apache Arrow IPC ingestion and epoch-rebased GPU chunk layout.

use std::io::Cursor;

use arrow_array::{
    Array, BooleanArray, FixedSizeListArray, Float32Array, Int64Array, ListArray, RecordBatch,
    TimestampNanosecondArray, UInt8Array, UInt16Array, UInt32Array, UInt64Array,
};
use arrow_ipc::reader::StreamReader;
use arrow_ipc::writer::StreamWriter;
use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

use crate::dw::{DwU32, dw_cmp};
use crate::error::{PanegridError, Result};
use crate::schema::{SchemaKind, detect_schema_kind, validate_schema};

/// Canonical per-point metadata carried alongside rebased `DwU32` coordinates.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct SeriesPoint {
    pub row_idx: u32,
    pub category: u32,
    pub aux_u32: u32,
    pub flags: u32,
}

/// Optional L3 liquidity depth observation extracted from `chronicle.twin_path.v1`.
#[derive(Clone, Debug, PartialEq)]
pub struct L3DepthRow {
    pub row_idx: u32,
    pub ts_dw: DwU32,
    pub mid_px_dw: DwU32,
    pub bid_depth: [i64; 10],
    pub ask_depth: [i64; 10],
    pub child_fill_qty: i64,
}

/// Optional causal DAG node extracted from `backsplice.causal_dag.v1` or `trammel.step_trace.v1`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DagNodeRow {
    pub node_id: u32,
    pub parent_ids: Vec<u32>,
    pub event_dw: DwU32,
    pub ticks_or_lat: u64,
    pub category: u32,
    pub is_root: bool,
    pub label: String,
    pub runtime_kind: String,
}

/// Chunk-level origin and domain metadata required to reconstruct exact 64-bit values.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChunkMetadata {
    pub schema: SchemaKind,
    pub row_count: u32,
    pub x_origin_i64: i64,
    pub y_origin_i64: i64,
    pub x_min_i64: i64,
    pub x_max_i64: i64,
    pub y_min_i64: i64,
    pub y_max_i64: i64,
    /// Fixed-point denominator for `y` values (`1` for raw ns/qty, `1_000_000_000` for `1e-9` prices).
    pub y_scale_i64: i64,
    pub x_label: String,
    pub y_label: String,
    pub x_sorted: bool,
    pub category_count: u32,
}

/// Typed optional payload columns aligned with the rebased coordinate buffers.
#[derive(Clone, Debug, Default)]
pub struct ChunkColumnSet {
    pub l3_depth: Vec<L3DepthRow>,
    pub dag_nodes: Vec<DagNodeRow>,
}

/// Epoch-rebased double-word chunk ready for direct upload into WGSL storage buffers.
#[derive(Clone, Debug)]
pub struct RebasedChunk {
    pub meta: ChunkMetadata,
    pub x_dw: Vec<DwU32>,
    pub y_dw: Vec<DwU32>,
    pub category: Vec<u32>,
    pub flags: Vec<u32>,
    pub columns: ChunkColumnSet,
}

impl RebasedChunk {
    /// Returns the exact absolute `x` value for `row_idx`.
    #[inline]
    pub fn abs_x(&self, row_idx: usize) -> i64 {
        self.x_dw[row_idx].to_abs(self.meta.x_origin_i64)
    }

    /// Returns the exact absolute `y` value for `row_idx`.
    #[inline]
    pub fn abs_y(&self, row_idx: usize) -> i64 {
        self.y_dw[row_idx].to_abs(self.meta.y_origin_i64)
    }

    /// Returns `x_min` / `x_max` in double-word coordinates relative to `x_origin_i64`.
    #[inline]
    pub fn x_bounds_dw(&self) -> (DwU32, DwU32) {
        (
            DwU32::from_abs(self.meta.x_min_i64, self.meta.x_origin_i64).unwrap_or(DwU32::ZERO),
            DwU32::from_abs(self.meta.x_max_i64, self.meta.x_origin_i64).unwrap_or(DwU32::ZERO),
        )
    }

    /// Returns `y_min` / `y_max` in double-word coordinates relative to `y_origin_i64`.
    #[inline]
    pub fn y_bounds_dw(&self) -> (DwU32, DwU32) {
        (
            DwU32::from_abs(self.meta.y_min_i64, self.meta.y_origin_i64).unwrap_or(DwU32::ZERO),
            DwU32::from_abs(self.meta.y_max_i64, self.meta.y_origin_i64).unwrap_or(DwU32::ZERO),
        )
    }

    /// Builds a chunk directly from raw slices, verifying signed double-word span bounds.
    pub fn from_raw_series(
        x_abs: &[i64],
        y_abs: &[i64],
        categories: &[u32],
        y_scale_i64: i64,
    ) -> Result<Self> {
        if x_abs.is_empty() {
            return Err(PanegridError::EmptyStream);
        }
        if x_abs.len() != y_abs.len() || x_abs.len() != categories.len() {
            return Err(PanegridError::SchemaMismatch {
                schema: SchemaKind::GenericTsV1.as_str().to_string(),
                reason: "mismatched slice lengths".to_string(),
            });
        }
        let x_min = *x_abs.iter().min().unwrap();
        let x_max = *x_abs.iter().max().unwrap();
        let y_min = *y_abs.iter().min().unwrap();
        let y_max = *y_abs.iter().max().unwrap();
        let x_origin = x_min;
        let y_origin = y_min;

        let mut x_dw = Vec::with_capacity(x_abs.len());
        let mut y_dw = Vec::with_capacity(y_abs.len());
        let mut max_cat = 0u32;
        let mut x_sorted = true;
        for i in 0..x_abs.len() {
            let xd = DwU32::from_abs(x_abs[i], x_origin)?;
            let yd = DwU32::from_abs(y_abs[i], y_origin)?;
            if i > 0 && dw_cmp(x_dw[i - 1], xd) == std::cmp::Ordering::Greater {
                x_sorted = false;
            }
            max_cat = max_cat.max(categories[i]);
            x_dw.push(xd);
            y_dw.push(yd);
        }
        let flags = vec![0u32; x_abs.len()];
        Ok(Self {
            meta: ChunkMetadata {
                schema: SchemaKind::GenericTsV1,
                row_count: x_abs.len() as u32,
                x_origin_i64: x_origin,
                y_origin_i64: y_origin,
                x_min_i64: x_min,
                x_max_i64: x_max,
                y_min_i64: y_min,
                y_max_i64: y_max,
                y_scale_i64,
                x_label: "ts_ns".to_string(),
                y_label: "value_i64".to_string(),
                x_sorted,
                category_count: max_cat + 1,
            },
            x_dw,
            y_dw,
            category: categories.to_vec(),
            flags,
            columns: ChunkColumnSet::default(),
        })
    }

    /// Splits a raw `i64` stream into one or more chunks guaranteed never to overflow
    /// signed `(hi_i32, lo_u32)` rebasing even if timestamps span `[i64::MIN, i64::MAX]`.
    pub fn split_from_raw_if_needed(
        x_abs: &[i64],
        y_abs: &[i64],
        categories: &[u32],
        y_scale_i64: i64,
    ) -> Result<Vec<Self>> {
        if x_abs.is_empty() {
            return Err(PanegridError::EmptyStream);
        }
        let mut chunks = Vec::new();
        let mut start = 0usize;
        while start < x_abs.len() {
            let mut end = start;
            let mut xmin = x_abs[start];
            let mut xmax = x_abs[start];
            let mut ymin = y_abs[start];
            let mut ymax = y_abs[start];
            while end < x_abs.len() {
                let nxmin = xmin.min(x_abs[end]);
                let nxmax = xmax.max(x_abs[end]);
                let nymin = ymin.min(y_abs[end]);
                let nymax = ymax.max(y_abs[end]);
                let x_span = (nxmax as i128) - (nxmin as i128);
                let y_span = (nymax as i128) - (nymin as i128);
                if (x_span > i64::MAX as i128 || y_span > i64::MAX as i128) && end > start {
                    break;
                }
                xmin = nxmin;
                xmax = nxmax;
                ymin = nymin;
                ymax = nymax;
                end += 1;
            }
            chunks.push(Self::from_raw_series(
                &x_abs[start..end],
                &y_abs[start..end],
                &categories[start..end],
                y_scale_i64,
            )?);
            start = end;
        }
        Ok(chunks)
    }
}

/// Encodes one or more Arrow `RecordBatch` values into an IPC stream byte buffer.
pub fn encode_arrow_ipc_stream(batches: &[RecordBatch]) -> Result<Vec<u8>> {
    if batches.is_empty() {
        return Err(PanegridError::EmptyStream);
    }
    let mut buf = Vec::new();
    {
        let mut writer = StreamWriter::try_new(&mut buf, batches[0].schema().as_ref())?;
        for batch in batches {
            writer.write(batch)?;
        }
        writer.finish()?;
    }
    Ok(buf)
}

/// Strictly decodes an Apache Arrow IPC stream (zero-JSON data plane, INV-01)
/// into a rebased double-word `RebasedChunk`.
pub fn ingest_arrow_ipc_stream(ipc_bytes: &[u8]) -> Result<RebasedChunk> {
    let cursor = Cursor::new(ipc_bytes);
    let reader = StreamReader::try_new(cursor, None)?;
    let schema = reader.schema();
    let mut batches = Vec::new();
    for item in reader {
        batches.push(item?);
    }
    ingest_record_batches(schema.as_ref(), &batches)
}

/// Ingests validated Arrow `RecordBatch` slices (also used by `pyo3-arrow` `PyCapsule`
/// ingestion) into an epoch-rebased double-word `RebasedChunk`.
pub fn ingest_record_batches(
    schema: &arrow_schema::Schema,
    batches: &[RecordBatch],
) -> Result<RebasedChunk> {
    let kind = detect_schema_kind(schema)?;
    validate_schema(schema, kind)?;
    let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    if total_rows == 0 {
        return Err(PanegridError::EmptyStream);
    }

    match kind {
        SchemaKind::ChronicleTwinPathV1 => ingest_chronicle(batches, total_rows),
        SchemaKind::ProofmarkRooflineCertV1 => ingest_proofmark(batches, total_rows),
        SchemaKind::TrammelStepTraceV1 => ingest_trammel(batches, total_rows),
        SchemaKind::BackspliceCausalDagV1 => ingest_backsplice(batches, total_rows),
        SchemaKind::GenericTsV1 => ingest_generic_ts(batches, total_rows),
    }
}

fn downcast<'a, T: Array + 'static>(batch: &'a RecordBatch, name: &str) -> Result<&'a T> {
    let col = batch
        .column_by_name(name)
        .ok_or_else(|| PanegridError::MissingColumn(name.to_string()))?;
    col.as_any()
        .downcast_ref::<T>()
        .ok_or_else(|| PanegridError::ColumnTypeMismatch {
            column: name.to_string(),
            expected: std::any::type_name::<T>().to_string(),
            actual: format!("{:?}", col.data_type()),
        })
}

#[allow(clippy::too_many_arguments)]
fn build_rebased_chunk(
    schema: SchemaKind,
    x_abs: Vec<i64>,
    y_abs: Vec<i64>,
    category: Vec<u32>,
    flags: Vec<u32>,
    y_scale_i64: i64,
    x_label: &str,
    y_label: &str,
    mut columns: ChunkColumnSet,
) -> Result<RebasedChunk> {
    let x_min = *x_abs.iter().min().unwrap();
    let x_max = *x_abs.iter().max().unwrap();
    let y_min = *y_abs.iter().min().unwrap();
    let y_max = *y_abs.iter().max().unwrap();
    let x_origin = x_min;
    let y_origin = y_min;

    let mut x_dw = Vec::with_capacity(x_abs.len());
    let mut y_dw = Vec::with_capacity(y_abs.len());
    let mut x_sorted = true;
    let mut max_cat = 0u32;
    for i in 0..x_abs.len() {
        let xd = DwU32::from_abs(x_abs[i], x_origin)?;
        let yd = DwU32::from_abs(y_abs[i], y_origin)?;
        if i > 0 && dw_cmp(x_dw[i - 1], xd) == std::cmp::Ordering::Greater {
            x_sorted = false;
        }
        max_cat = max_cat.max(category[i]);
        x_dw.push(xd);
        y_dw.push(yd);
    }

    // Rebase optional L3 depth and DAG event timestamps with the exact same chunk origins.
    for row in &mut columns.l3_depth {
        let idx = row.row_idx as usize;
        row.ts_dw = x_dw[idx];
        row.mid_px_dw = y_dw[idx];
    }
    for node in &mut columns.dag_nodes {
        let idx = node.node_id as usize;
        if idx < x_dw.len() {
            node.event_dw = x_dw[idx];
        }
    }

    Ok(RebasedChunk {
        meta: ChunkMetadata {
            schema,
            row_count: x_abs.len() as u32,
            x_origin_i64: x_origin,
            y_origin_i64: y_origin,
            x_min_i64: x_min,
            x_max_i64: x_max,
            y_min_i64: y_min,
            y_max_i64: y_max,
            y_scale_i64,
            x_label: x_label.to_string(),
            y_label: y_label.to_string(),
            x_sorted,
            category_count: max_cat + 1,
        },
        x_dw,
        y_dw,
        category,
        flags,
        columns,
    })
}

fn ingest_chronicle(batches: &[RecordBatch], total_rows: usize) -> Result<RebasedChunk> {
    let mut x_abs = Vec::with_capacity(total_rows);
    let mut y_abs = Vec::with_capacity(total_rows);
    let mut category = Vec::with_capacity(total_rows);
    let mut flags = Vec::with_capacity(total_rows);
    let mut l3_depth = Vec::with_capacity(total_rows.min(65_536));
    let mut row_cursor = 0u32;

    for batch in batches {
        let ts = downcast::<TimestampNanosecondArray>(batch, "ts_event_ns")?;
        let arm = downcast::<UInt8Array>(batch, "arm_id")?;
        let mid = downcast::<Int64Array>(batch, "mid_px_1e9")?;
        let bids = downcast::<FixedSizeListArray>(batch, "bid_depth_l1_l10")?;
        let asks = downcast::<FixedSizeListArray>(batch, "ask_depth_l1_l10")?;
        let fills = downcast::<Int64Array>(batch, "child_fill_qty")?;
        for i in 0..batch.num_rows() {
            if ts.is_null(i) {
                return Err(PanegridError::UnexpectedNull("ts_event_ns".into(), i));
            }
            if mid.is_null(i) {
                return Err(PanegridError::UnexpectedNull("mid_px_1e9".into(), i));
            }
            let fill_qty = if fills.is_null(i) { 0 } else { fills.value(i) };
            x_abs.push(ts.value(i));
            y_abs.push(mid.value(i));
            category.push(arm.value(i) as u32);
            flags.push(if fill_qty > 0 { 1 } else { 0 });

            // Keep compact L3 snapshots for heatmap rendering (bounded memory on huge 10M runs).
            if total_rows <= 65_536 || (i & 127) == 0 {
                let mut bid_arr = [0i64; 10];
                let mut ask_arr = [0i64; 10];
                let b_val = bids.value(i);
                let a_val = asks.value(i);
                if let (Some(bi), Some(ai)) = (
                    b_val.as_any().downcast_ref::<Int64Array>(),
                    a_val.as_any().downcast_ref::<Int64Array>(),
                ) {
                    for lvl in 0..10 {
                        bid_arr[lvl] = bi.value(lvl);
                        ask_arr[lvl] = ai.value(lvl);
                    }
                }
                l3_depth.push(L3DepthRow {
                    row_idx: row_cursor,
                    ts_dw: DwU32::ZERO,
                    mid_px_dw: DwU32::ZERO,
                    bid_depth: bid_arr,
                    ask_depth: ask_arr,
                    child_fill_qty: fill_qty,
                });
            }
            row_cursor += 1;
        }
    }

    build_rebased_chunk(
        SchemaKind::ChronicleTwinPathV1,
        x_abs,
        y_abs,
        category,
        flags,
        1_000_000_000,
        "ts_event_ns",
        "mid_px_1e9",
        ChunkColumnSet {
            l3_depth,
            dag_nodes: Vec::new(),
        },
    )
}

fn ingest_proofmark(batches: &[RecordBatch], total_rows: usize) -> Result<RebasedChunk> {
    let mut x_abs = Vec::with_capacity(total_rows);
    let mut y_abs = Vec::with_capacity(total_rows);
    let mut category = Vec::with_capacity(total_rows);
    let mut flags = Vec::with_capacity(total_rows);

    for batch in batches {
        let ai = downcast::<Float32Array>(batch, "arithmetic_intensity")?;
        let tflops = downcast::<Float32Array>(batch, "achieved_tflops")?;
        let depth = downcast::<UInt16Array>(batch, "tree_depth")?;
        let cert = downcast::<BooleanArray>(batch, "certified")?;
        for i in 0..batch.num_rows() {
            // Scale arithmetic intensity and TFLOPS to 1e6 fixed-point integers for exact DW algebra.
            x_abs.push((ai.value(i) as f64 * 1_000_000.0).round() as i64);
            y_abs.push((tflops.value(i) as f64 * 1_000_000.0).round() as i64);
            category.push(depth.value(i) as u32);
            flags.push(if cert.value(i) { 1 } else { 0 });
        }
    }

    build_rebased_chunk(
        SchemaKind::ProofmarkRooflineCertV1,
        x_abs,
        y_abs,
        category,
        flags,
        1_000_000,
        "arithmetic_intensity_1e6",
        "achieved_tflops_1e6",
        ChunkColumnSet::default(),
    )
}

fn ingest_trammel(batches: &[RecordBatch], total_rows: usize) -> Result<RebasedChunk> {
    let mut x_abs = Vec::with_capacity(total_rows);
    let mut y_abs = Vec::with_capacity(total_rows);
    let mut category = Vec::with_capacity(total_rows);
    let mut flags = Vec::with_capacity(total_rows);
    let mut dag_nodes = Vec::with_capacity(total_rows.min(16_384));

    for batch in batches {
        let step = downcast::<UInt32Array>(batch, "step_idx")?;
        let vocab = downcast::<UInt32Array>(batch, "allowed_vocab_count")?;
        let jf = downcast::<UInt32Array>(batch, "jump_forward_bytes")?;
        let lat = downcast::<UInt64Array>(batch, "mask_latency_ns")?;
        let tid = downcast::<UInt32Array>(batch, "token_id")?;
        for i in 0..batch.num_rows() {
            let s = step.value(i);
            let l = lat.value(i) as i64;
            let j = jf.value(i);
            x_abs.push(s as i64);
            y_abs.push(l);
            category.push(if j > 0 { 1 } else { 0 });
            flags.push(vocab.value(i));
            if dag_nodes.len() < 16_384 {
                dag_nodes.push(DagNodeRow {
                    node_id: s,
                    parent_ids: if s > 0 { vec![s - 1] } else { Vec::new() },
                    event_dw: DwU32::ZERO,
                    ticks_or_lat: l as u64,
                    category: if j > 0 { 1 } else { 0 },
                    is_root: j > 0,
                    label: format!("tok:{}", tid.value(i)),
                    runtime_kind: "trammel_dfa".to_string(),
                });
            }
        }
    }

    build_rebased_chunk(
        SchemaKind::TrammelStepTraceV1,
        x_abs,
        y_abs,
        category,
        flags,
        1,
        "step_idx",
        "mask_latency_ns",
        ChunkColumnSet {
            l3_depth: Vec::new(),
            dag_nodes,
        },
    )
}

fn ingest_backsplice(batches: &[RecordBatch], total_rows: usize) -> Result<RebasedChunk> {
    let mut x_abs = Vec::with_capacity(total_rows);
    let mut y_abs = Vec::with_capacity(total_rows);
    let mut category = Vec::with_capacity(total_rows);
    let mut flags = Vec::with_capacity(total_rows);
    let mut dag_nodes = Vec::with_capacity(total_rows.min(16_384));

    for batch in batches {
        let nid = downcast::<UInt32Array>(batch, "node_id")?;
        let parents = downcast::<ListArray>(batch, "parent_ids")?;
        let rr_ev = downcast::<UInt64Array>(batch, "rr_event")?;
        let rr_tk = downcast::<UInt64Array>(batch, "rr_ticks")?;
        let rkind = downcast::<arrow_array::StringArray>(batch, "runtime_kind")?;
        let sym = downcast::<arrow_array::StringArray>(batch, "symbol")?;
        let root = downcast::<BooleanArray>(batch, "is_divergence_root")?;

        for i in 0..batch.num_rows() {
            let rk = rkind.value(i);
            let cat = match rk {
                "python" => 0,
                "rust_pyo3" => 1,
                "c_ffi" => 2,
                "arrow_capsule" => 3,
                _ => 4,
            };
            let is_root = root.value(i);
            let ev = rr_ev.value(i) as i64;
            let tk = rr_tk.value(i) as i64;
            x_abs.push(ev);
            y_abs.push(tk);
            category.push(cat);
            flags.push(if is_root { 1 } else { 0 });

            if dag_nodes.len() < 16_384 {
                let mut p_vec = Vec::new();
                let pv = parents.value(i);
                if let Some(pu) = pv.as_any().downcast_ref::<UInt32Array>() {
                    for j in 0..pu.len() {
                        if !pu.is_null(j) {
                            p_vec.push(pu.value(j));
                        }
                    }
                }
                dag_nodes.push(DagNodeRow {
                    node_id: nid.value(i),
                    parent_ids: p_vec,
                    event_dw: DwU32::ZERO,
                    ticks_or_lat: tk as u64,
                    category: cat,
                    is_root,
                    label: sym.value(i).to_string(),
                    runtime_kind: rk.to_string(),
                });
            }
        }
    }

    build_rebased_chunk(
        SchemaKind::BackspliceCausalDagV1,
        x_abs,
        y_abs,
        category,
        flags,
        1,
        "rr_event",
        "rr_ticks",
        ChunkColumnSet {
            l3_depth: Vec::new(),
            dag_nodes,
        },
    )
}

fn ingest_generic_ts(batches: &[RecordBatch], total_rows: usize) -> Result<RebasedChunk> {
    let mut x_abs = Vec::with_capacity(total_rows);
    let mut y_abs = Vec::with_capacity(total_rows);
    let mut category = Vec::with_capacity(total_rows);
    let flags = vec![0u32; total_rows];

    for batch in batches {
        let ts = downcast::<TimestampNanosecondArray>(batch, "ts_ns")?;
        let val = downcast::<Int64Array>(batch, "value_i64")?;
        let cat_col = batch.column_by_name("category");
        for i in 0..batch.num_rows() {
            x_abs.push(ts.value(i));
            y_abs.push(val.value(i));
            let c = if let Some(arr) = cat_col {
                if let Some(u8a) = arr.as_any().downcast_ref::<UInt8Array>() {
                    u8a.value(i) as u32
                } else if let Some(u32a) = arr.as_any().downcast_ref::<UInt32Array>() {
                    u32a.value(i)
                } else {
                    0
                }
            } else {
                0
            };
            category.push(c);
        }
    }

    build_rebased_chunk(
        SchemaKind::GenericTsV1,
        x_abs,
        y_abs,
        category,
        flags,
        1,
        "ts_ns",
        "value_i64",
        ChunkColumnSet::default(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::{
        generate_backsplice_fixture, generate_chronicle_fixture, generate_proofmark_fixture,
        generate_trammel_fixture,
    };

    #[test]
    fn ipc_roundtrip_all_schemas() {
        for (batch, expected_kind) in [
            (
                generate_chronicle_fixture(64, 7, Some(31), 25_000_000_000).unwrap(),
                SchemaKind::ChronicleTwinPathV1,
            ),
            (
                generate_proofmark_fixture(48, 8).unwrap(),
                SchemaKind::ProofmarkRooflineCertV1,
            ),
            (
                generate_trammel_fixture(40, 9).unwrap(),
                SchemaKind::TrammelStepTraceV1,
            ),
            (
                generate_backsplice_fixture(32, 10).unwrap(),
                SchemaKind::BackspliceCausalDagV1,
            ),
        ] {
            let bytes = encode_arrow_ipc_stream(&[batch]).unwrap();
            let chunk = ingest_arrow_ipc_stream(&bytes).unwrap();
            assert_eq!(chunk.meta.schema, expected_kind);
            assert!(chunk.meta.row_count > 0);
        }
    }

    #[test]
    fn split_handles_full_i64_span_without_overflow() {
        let xs = [i64::MIN, i64::MIN + 100, 0, i64::MAX - 10, i64::MAX];
        let ys = [10i64, 20, 30, 40, 50];
        let cats = [0u32; 5];
        let chunks = RebasedChunk::split_from_raw_if_needed(&xs, &ys, &cats, 1).unwrap();
        assert!(chunks.len() >= 2);
        let recovered: Vec<i64> = chunks
            .iter()
            .flat_map(|c| (0..c.x_dw.len()).map(|i| c.abs_x(i)))
            .collect();
        assert_eq!(recovered, xs);
    }
}
