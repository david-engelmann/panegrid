//! Canonical cross-repo Apache Arrow schemas and deterministic synthetic fixtures.
//!
//! Matches `CROSS_REPO_CONTRACTS.md`:
//! - `chronicle.twin_path.v1`
//! - `proofmark.roofline_cert.v1`
//! - `trammel.step_trace.v1`
//! - `backsplice.causal_dag.v1`
//! - plus `generic.ts.v1` for arbitrary timestamped numeric streams.

use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_array::builder::{
    BinaryBuilder, BooleanBuilder, FixedSizeListBuilder, Float32Builder, Int64Builder, ListBuilder,
    StringBuilder, TimestampNanosecondBuilder, UInt8Builder, UInt16Builder, UInt32Builder,
    UInt64Builder,
};
use arrow_schema::{DataType, Field, Schema, SchemaRef, TimeUnit};
use serde::{Deserialize, Serialize};

use crate::error::{PanegridError, Result};

pub const SCHEMA_CHRONICLE_TWIN_PATH_V1: &str = "chronicle.twin_path.v1";
pub const SCHEMA_PROOFMARK_ROOFLINE_CERT_V1: &str = "proofmark.roofline_cert.v1";
pub const SCHEMA_TRAMMEL_STEP_TRACE_V1: &str = "trammel.step_trace.v1";
pub const SCHEMA_BACKSPLICE_CAUSAL_DAG_V1: &str = "backsplice.causal_dag.v1";
pub const SCHEMA_GENERIC_TS_V1: &str = "generic.ts.v1";

/// Recognized Arrow schema contracts supported natively by `panegrid`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum SchemaKind {
    ChronicleTwinPathV1,
    ProofmarkRooflineCertV1,
    TrammelStepTraceV1,
    BackspliceCausalDagV1,
    GenericTsV1,
}

impl SchemaKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ChronicleTwinPathV1 => SCHEMA_CHRONICLE_TWIN_PATH_V1,
            Self::ProofmarkRooflineCertV1 => SCHEMA_PROOFMARK_ROOFLINE_CERT_V1,
            Self::TrammelStepTraceV1 => SCHEMA_TRAMMEL_STEP_TRACE_V1,
            Self::BackspliceCausalDagV1 => SCHEMA_BACKSPLICE_CAUSAL_DAG_V1,
            Self::GenericTsV1 => SCHEMA_GENERIC_TS_V1,
        }
    }

    pub fn from_tag(tag: &str) -> Option<Self> {
        match tag {
            SCHEMA_CHRONICLE_TWIN_PATH_V1 => Some(Self::ChronicleTwinPathV1),
            SCHEMA_PROOFMARK_ROOFLINE_CERT_V1 => Some(Self::ProofmarkRooflineCertV1),
            SCHEMA_TRAMMEL_STEP_TRACE_V1 => Some(Self::TrammelStepTraceV1),
            SCHEMA_BACKSPLICE_CAUSAL_DAG_V1 => Some(Self::BackspliceCausalDagV1),
            SCHEMA_GENERIC_TS_V1 => Some(Self::GenericTsV1),
            _ => None,
        }
    }
}

/// Canonical schema for `chronicle.twin_path.v1`.
pub fn chronicle_twin_path_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new(
            "ts_event_ns",
            DataType::Timestamp(TimeUnit::Nanosecond, None),
            false,
        ),
        Field::new("arm_id", DataType::UInt8, false),
        Field::new("mid_px_1e9", DataType::Int64, false),
        Field::new("efficient_px_1e9", DataType::Int64, false),
        Field::new(
            "bid_depth_l1_l10",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Int64, false)), 10),
            false,
        ),
        Field::new(
            "ask_depth_l1_l10",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Int64, false)), 10),
            false,
        ),
        Field::new("child_fill_qty", DataType::Int64, false),
    ]))
}

/// Canonical schema for `proofmark.roofline_cert.v1`.
pub fn proofmark_roofline_cert_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("kernel_id", DataType::Utf8, false),
        Field::new("variant", DataType::Utf8, false),
        Field::new("batch_size", DataType::UInt32, false),
        Field::new("arithmetic_intensity", DataType::Float32, false),
        Field::new("achieved_tflops", DataType::Float32, false),
        Field::new("hbm_gbps", DataType::Float32, false),
        Field::new("tree_depth", DataType::UInt16, false),
        Field::new("certified", DataType::Boolean, false),
    ]))
}

/// Canonical schema for `trammel.step_trace.v1`.
pub fn trammel_step_trace_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("step_idx", DataType::UInt32, false),
        Field::new("token_id", DataType::UInt32, false),
        Field::new("token_bytes", DataType::Binary, false),
        Field::new("allowed_vocab_count", DataType::UInt32, false),
        Field::new("pruned_prob_mass", DataType::Float32, false),
        Field::new("jump_forward_bytes", DataType::UInt32, false),
        Field::new("mask_latency_ns", DataType::UInt64, false),
    ]))
}

/// Canonical schema for `backsplice.causal_dag.v1`.
pub fn backsplice_causal_dag_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("node_id", DataType::UInt32, false),
        Field::new(
            "parent_ids",
            DataType::List(Arc::new(Field::new("item", DataType::UInt32, false))),
            false,
        ),
        Field::new("rr_event", DataType::UInt64, false),
        Field::new("rr_ticks", DataType::UInt64, false),
        Field::new("runtime_kind", DataType::Utf8, false),
        Field::new("symbol", DataType::Utf8, false),
        Field::new("file", DataType::Utf8, false),
        Field::new("line", DataType::UInt32, false),
        Field::new("addr", DataType::UInt64, false),
        Field::new("value_before", DataType::Utf8, false),
        Field::new("value_after", DataType::Utf8, false),
        Field::new("is_divergence_root", DataType::Boolean, false),
    ]))
}

/// Canonical generic time-series schema for arbitrary streams.
pub fn generic_ts_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new(
            "ts_ns",
            DataType::Timestamp(TimeUnit::Nanosecond, None),
            false,
        ),
        Field::new("value_i64", DataType::Int64, false),
        Field::new("category", DataType::UInt8, false),
    ]))
}

fn has_fields(schema: &Schema, names: &[&str]) -> bool {
    names.iter().all(|name| schema.index_of(name).is_ok())
}

/// Detects the canonical `SchemaKind` from an Arrow schema.
pub fn detect_schema_kind(schema: &Schema) -> Result<SchemaKind> {
    if has_fields(
        schema,
        &[
            "ts_event_ns",
            "arm_id",
            "mid_px_1e9",
            "efficient_px_1e9",
            "bid_depth_l1_l10",
            "ask_depth_l1_l10",
            "child_fill_qty",
        ],
    ) {
        return Ok(SchemaKind::ChronicleTwinPathV1);
    }
    if has_fields(
        schema,
        &[
            "kernel_id",
            "variant",
            "batch_size",
            "arithmetic_intensity",
            "achieved_tflops",
            "hbm_gbps",
            "tree_depth",
            "certified",
        ],
    ) {
        return Ok(SchemaKind::ProofmarkRooflineCertV1);
    }
    if has_fields(
        schema,
        &[
            "step_idx",
            "token_id",
            "token_bytes",
            "allowed_vocab_count",
            "pruned_prob_mass",
            "jump_forward_bytes",
            "mask_latency_ns",
        ],
    ) {
        return Ok(SchemaKind::TrammelStepTraceV1);
    }
    if has_fields(
        schema,
        &[
            "node_id",
            "parent_ids",
            "rr_event",
            "rr_ticks",
            "runtime_kind",
            "symbol",
            "file",
            "line",
            "addr",
            "value_before",
            "value_after",
            "is_divergence_root",
        ],
    ) {
        return Ok(SchemaKind::BackspliceCausalDagV1);
    }
    if has_fields(schema, &["ts_ns", "value_i64"]) {
        return Ok(SchemaKind::GenericTsV1);
    }
    let cols: Vec<&str> = schema.fields().iter().map(|f| f.name().as_str()).collect();
    Err(PanegridError::UnsupportedSchema(cols.join(", ")))
}

fn check_field_type(schema: &Schema, name: &str, expected: &DataType) -> Result<()> {
    let field = schema
        .field_with_name(name)
        .map_err(|_| PanegridError::MissingColumn(name.to_string()))?;
    let actual = field.data_type();
    // Allow minor FixedSizeList/List inner nullability differences while enforcing physical type.
    let compatible = match (expected, actual) {
        (DataType::FixedSizeList(ef, en), DataType::FixedSizeList(af, an)) => {
            en == an && ef.data_type() == af.data_type()
        }
        (DataType::List(ef), DataType::List(af)) => ef.data_type() == af.data_type(),
        (
            DataType::Timestamp(TimeUnit::Nanosecond, _),
            DataType::Timestamp(TimeUnit::Nanosecond, _),
        ) => true,
        _ => expected == actual,
    };
    if !compatible {
        return Err(PanegridError::ColumnTypeMismatch {
            column: name.to_string(),
            expected: format!("{expected:?}"),
            actual: format!("{actual:?}"),
        });
    }
    Ok(())
}

/// Strictly validates column names and physical Arrow data types for `kind`.
pub fn validate_schema(schema: &Schema, kind: SchemaKind) -> Result<()> {
    let expected = match kind {
        SchemaKind::ChronicleTwinPathV1 => chronicle_twin_path_schema(),
        SchemaKind::ProofmarkRooflineCertV1 => proofmark_roofline_cert_schema(),
        SchemaKind::TrammelStepTraceV1 => trammel_step_trace_schema(),
        SchemaKind::BackspliceCausalDagV1 => backsplice_causal_dag_schema(),
        SchemaKind::GenericTsV1 => generic_ts_schema(),
    };
    for field in expected.fields() {
        if kind == SchemaKind::GenericTsV1
            && field.name() == "category"
            && schema.index_of("category").is_err()
        {
            continue;
        }
        check_field_type(schema, field.name(), field.data_type())?;
    }
    Ok(())
}

#[inline]
fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

/// Generates a deterministic synthetic `chronicle.twin_path.v1` Arrow `RecordBatch`.
/// Includes a single-sample flash-spike when `spike_row` is `Some(idx)`.
pub fn generate_chronicle_fixture(
    num_rows: usize,
    seed: u64,
    spike_row: Option<usize>,
    spike_delta_1e9: i64,
) -> Result<RecordBatch> {
    let mut rng = seed ^ 0x9E37_79B9_7F4A_7C15;
    let origin_ns: i64 = 1_797_945_600_000_000_000; // 2026-12-22T00:00:00Z
    let mut ts = TimestampNanosecondBuilder::with_capacity(num_rows);
    let mut arm = UInt8Builder::with_capacity(num_rows);
    let mut mid = Int64Builder::with_capacity(num_rows);
    let mut eff = Int64Builder::with_capacity(num_rows);
    let mut bid = FixedSizeListBuilder::new(Int64Builder::with_capacity(num_rows * 10), 10)
        .with_field(Field::new("item", DataType::Int64, false));
    let mut ask = FixedSizeListBuilder::new(Int64Builder::with_capacity(num_rows * 10), 10)
        .with_field(Field::new("item", DataType::Int64, false));
    let mut fill = Int64Builder::with_capacity(num_rows);

    let mut cur_mid: i64 = 185_500_000_000; // $185.500000000
    let mut cur_eff: i64 = 185_500_000_000;

    for i in 0..num_rows {
        // Sub-microsecond spacing across realistic intraday market timestamps.
        let dt_ns = 1_000i64 + (xorshift64(&mut rng) % 500) as i64;
        let t = origin_ns + (i as i64) * 1_250 + (dt_ns - 1_000);
        let step = ((xorshift64(&mut rng) % 2001) as i64) - 1000;
        cur_mid += step * 1_000;
        cur_eff += (step * 7) * 100;
        let mut row_mid = cur_mid;
        let arm_id = (i % 4) as u8;
        if Some(i) == spike_row {
            row_mid += spike_delta_1e9;
        }
        ts.append_value(t);
        arm.append_value(arm_id);
        mid.append_value(row_mid);
        eff.append_value(cur_eff);

        let bid_vals = bid.values();
        let ask_vals = ask.values();
        for lvl in 0..10i64 {
            let b_qty = 100 + lvl * 75 + ((xorshift64(&mut rng) % 400) as i64);
            let a_qty = 100 + lvl * 72 + ((xorshift64(&mut rng) % 400) as i64);
            bid_vals.append_value(b_qty);
            ask_vals.append_value(a_qty);
        }
        bid.append(true);
        ask.append(true);
        fill.append_value(if i % 17 == 0 {
            ((xorshift64(&mut rng) % 250) + 1) as i64
        } else {
            0
        });
    }

    let batch = RecordBatch::try_new(
        chronicle_twin_path_schema(),
        vec![
            Arc::new(ts.finish()),
            Arc::new(arm.finish()),
            Arc::new(mid.finish()),
            Arc::new(eff.finish()),
            Arc::new(bid.finish()),
            Arc::new(ask.finish()),
            Arc::new(fill.finish()),
        ],
    )?;
    Ok(batch)
}

/// Generates a deterministic synthetic `proofmark.roofline_cert.v1` Arrow `RecordBatch`.
pub fn generate_proofmark_fixture(num_rows: usize, seed: u64) -> Result<RecordBatch> {
    let mut rng = seed ^ 0xA24B_AED4_963E_E407;
    let kernels = [
        "selective_ssm_associative_scan",
        "rolling_lob_ofi_imbalance",
    ];
    let variants = [
        "baseline_fp32",
        "tree_certified_fp32",
        "tree_certified_bf16",
    ];
    let batches = [1u32, 4, 8, 16, 32, 64, 128, 256];

    let mut kid = StringBuilder::with_capacity(num_rows, num_rows * 28);
    let mut var = StringBuilder::with_capacity(num_rows, num_rows * 20);
    let mut bsz = UInt32Builder::with_capacity(num_rows);
    let mut ai = Float32Builder::with_capacity(num_rows);
    let mut tflops = Float32Builder::with_capacity(num_rows);
    let mut hbm = Float32Builder::with_capacity(num_rows);
    let mut depth = UInt16Builder::with_capacity(num_rows);
    let mut cert = BooleanBuilder::with_capacity(num_rows);

    for i in 0..num_rows {
        let k = kernels[i % kernels.len()];
        let v_idx = (i / kernels.len()) % variants.len();
        let v = variants[v_idx];
        let b = batches[(i / 6) % batches.len()];
        let jitter = ((xorshift64(&mut rng) % 100) as f32) * 0.01;
        let intensity = 2.0 + (b as f32) * 0.35 + jitter;
        let achieved = (intensity * 1.9).min(312.0) * (0.88 + jitter * 0.12);
        let bw = (achieved / intensity) * 1000.0;
        let d = (b.next_power_of_two().trailing_zeros() as u16).max(1);
        kid.append_value(k);
        var.append_value(v);
        bsz.append_value(b);
        ai.append_value(intensity);
        tflops.append_value(achieved);
        hbm.append_value(bw.min(3350.0));
        depth.append_value(d);
        cert.append_value(v_idx > 0);
    }

    Ok(RecordBatch::try_new(
        proofmark_roofline_cert_schema(),
        vec![
            Arc::new(kid.finish()),
            Arc::new(var.finish()),
            Arc::new(bsz.finish()),
            Arc::new(ai.finish()),
            Arc::new(tflops.finish()),
            Arc::new(hbm.finish()),
            Arc::new(depth.finish()),
            Arc::new(cert.finish()),
        ],
    )?)
}

/// Generates a deterministic synthetic `trammel.step_trace.v1` Arrow `RecordBatch`.
pub fn generate_trammel_fixture(num_rows: usize, seed: u64) -> Result<RecordBatch> {
    let mut rng = seed ^ 0x517C_C1B7_2722_0A95;
    let tokens = [
        b"{" as &[u8],
        b"\"id\"",
        b":",
        b"42",
        b",",
        b"\"ok\"",
        b":true",
        b"}",
    ];

    let mut step = UInt32Builder::with_capacity(num_rows);
    let mut tid = UInt32Builder::with_capacity(num_rows);
    let mut tbytes = BinaryBuilder::with_capacity(num_rows, num_rows * 6);
    let mut vocab = UInt32Builder::with_capacity(num_rows);
    let mut pruned = Float32Builder::with_capacity(num_rows);
    let mut jf = UInt32Builder::with_capacity(num_rows);
    let mut lat = UInt64Builder::with_capacity(num_rows);

    for i in 0..num_rows {
        let tok = tokens[i % tokens.len()];
        let r = xorshift64(&mut rng);
        step.append_value(i as u32);
        tid.append_value((100 + (r % 32000)) as u32);
        tbytes.append_value(tok);
        vocab.append_value((8 + (r % 1200)) as u32);
        pruned.append_value(((r % 990) as f32) / 1000.0);
        jf.append_value(if i % 5 == 0 { ((r % 16) + 1) as u32 } else { 0 });
        lat.append_value(4_500 + (r % 85_000));
    }

    Ok(RecordBatch::try_new(
        trammel_step_trace_schema(),
        vec![
            Arc::new(step.finish()),
            Arc::new(tid.finish()),
            Arc::new(tbytes.finish()),
            Arc::new(vocab.finish()),
            Arc::new(pruned.finish()),
            Arc::new(jf.finish()),
            Arc::new(lat.finish()),
        ],
    )?)
}

/// Generates a deterministic synthetic `backsplice.causal_dag.v1` Arrow `RecordBatch`.
pub fn generate_backsplice_fixture(num_rows: usize, seed: u64) -> Result<RecordBatch> {
    let mut rng = seed ^ 0xBF58_476D_1CE4_E5B9;
    let runtimes = ["python", "rust_pyo3", "c_ffi", "arrow_capsule"];
    let syms = [
        "eval_frame",
        "__arrow_c_stream__",
        "step_dfa_mask",
        "apply_lob_delta",
        "ffi_unwind_boundary",
    ];
    let files = [
        "python/driver.py",
        "crates/ffi/src/lib.rs",
        "src/mask.c",
        "crates/core/src/book.rs",
    ];

    let mut nid = UInt32Builder::with_capacity(num_rows);
    let mut parents = ListBuilder::new(UInt32Builder::with_capacity(num_rows * 2))
        .with_field(Field::new("item", DataType::UInt32, false));
    let mut rr_ev = UInt64Builder::with_capacity(num_rows);
    let mut rr_tk = UInt64Builder::with_capacity(num_rows);
    let mut rkind = StringBuilder::with_capacity(num_rows, num_rows * 12);
    let mut sym = StringBuilder::with_capacity(num_rows, num_rows * 20);
    let mut file = StringBuilder::with_capacity(num_rows, num_rows * 24);
    let mut line = UInt32Builder::with_capacity(num_rows);
    let mut addr = UInt64Builder::with_capacity(num_rows);
    let mut vbef = StringBuilder::with_capacity(num_rows, num_rows * 16);
    let mut vaft = StringBuilder::with_capacity(num_rows, num_rows * 16);
    let mut root = BooleanBuilder::with_capacity(num_rows);

    let div_idx = if num_rows > 0 { num_rows / 3 } else { 0 };
    for i in 0..num_rows {
        let r = xorshift64(&mut rng);
        nid.append_value(i as u32);
        if i > 0 {
            parents.values().append_value((i - 1) as u32);
            if i > 3 && i % 4 == 0 {
                parents.values().append_value((i - 3) as u32);
            }
        }
        parents.append(true);
        rr_ev.append_value(1000 + (i as u64) * 3);
        rr_tk.append_value(50_000 + (i as u64) * 419 + (r % 97));
        rkind.append_value(runtimes[i % runtimes.len()]);
        sym.append_value(syms[i % syms.len()]);
        file.append_value(files[i % files.len()]);
        line.append_value(20 + ((r % 240) as u32));
        addr.append_value(0x0000_7FFF_0010_0000 + ((i as u64) * 0x40));
        vbef.append_value(format!("{}", i * 2));
        vaft.append_value(format!("{}", if i == div_idx { 999999 } else { i * 2 + 1 }));
        root.append_value(i == div_idx);
    }

    Ok(RecordBatch::try_new(
        backsplice_causal_dag_schema(),
        vec![
            Arc::new(nid.finish()),
            Arc::new(parents.finish()),
            Arc::new(rr_ev.finish()),
            Arc::new(rr_tk.finish()),
            Arc::new(rkind.finish()),
            Arc::new(sym.finish()),
            Arc::new(file.finish()),
            Arc::new(line.finish()),
            Arc::new(addr.finish()),
            Arc::new(vbef.finish()),
            Arc::new(vaft.finish()),
            Arc::new(root.finish()),
        ],
    )?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_four_cross_repo_schemas_validate_and_detect() {
        let c = generate_chronicle_fixture(32, 1, Some(10), 500_000_000).unwrap();
        assert_eq!(
            detect_schema_kind(c.schema().as_ref()).unwrap(),
            SchemaKind::ChronicleTwinPathV1
        );
        validate_schema(c.schema().as_ref(), SchemaKind::ChronicleTwinPathV1).unwrap();

        let p = generate_proofmark_fixture(24, 2).unwrap();
        assert_eq!(
            detect_schema_kind(p.schema().as_ref()).unwrap(),
            SchemaKind::ProofmarkRooflineCertV1
        );
        validate_schema(p.schema().as_ref(), SchemaKind::ProofmarkRooflineCertV1).unwrap();

        let t = generate_trammel_fixture(20, 3).unwrap();
        assert_eq!(
            detect_schema_kind(t.schema().as_ref()).unwrap(),
            SchemaKind::TrammelStepTraceV1
        );
        validate_schema(t.schema().as_ref(), SchemaKind::TrammelStepTraceV1).unwrap();

        let b = generate_backsplice_fixture(16, 4).unwrap();
        assert_eq!(
            detect_schema_kind(b.schema().as_ref()).unwrap(),
            SchemaKind::BackspliceCausalDagV1
        );
        validate_schema(b.schema().as_ref(), SchemaKind::BackspliceCausalDagV1).unwrap();
    }
}
