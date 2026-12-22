//! Deterministic binary (`PGVP` v1) and compact JSON codecs guaranteed to fit
//! inside `MAX_VIEWPORT_SUMMARY_BYTES` (4096 bytes).

use crc32fast::Hasher as Crc32Hasher;
use panegrid_core::{
    CrossFilterDelta, HISTOGRAM_BINS, OutlierKind, OutlierWitness, QuantileSummary, SchemaKind,
    ViewportMetrics,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

/// Hard upper bound on serialized viewport summary size in bytes (INV-05).
pub const MAX_VIEWPORT_SUMMARY_BYTES: usize = 4096;

/// 4-byte binary wire magic header ("PGVP").
pub const PGVP_MAGIC: [u8; 4] = *b"PGVP";

/// Wire format version byte.
pub const PGVP_VERSION: u8 = 1;

const FLAG_QUANTILES_EXACT: u16 = 1 << 0;
const FLAG_OUTLIERS_TRUNCATED: u16 = 1 << 1;
const FLAG_DELTAS_TRUNCATED: u16 = 1 << 2;

/// Protocol encoding/decoding errors.
#[derive(Debug, Error)]
pub enum ProtocolError {
    #[error("payload exceeds 4096-byte budget: {0} bytes")]
    BudgetExceeded(usize),

    #[error("invalid PGVP magic bytes")]
    InvalidMagic,

    #[error("unsupported PGVP version: {0}")]
    UnsupportedVersion(u8),

    #[error("truncated PGVP frame: expected at least {expected} bytes, got {actual}")]
    Truncated { expected: usize, actual: usize },

    #[error("PGVP CRC32 mismatch: expected {expected:#010x}, got {actual:#010x}")]
    CrcMismatch { expected: u32, actual: u32 },

    #[error("invalid enum tag in {field}: {tag}")]
    InvalidTag { field: &'static str, tag: u8 },

    #[error("invalid UTF-8 in dimension label: {0}")]
    InvalidUtf8(#[from] std::string::FromUtf8Error),

    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
}

/// Compact quantized 64-bin histogram inside a `ViewportSummary`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct CompactHistogram {
    pub min: i64,
    pub max: i64,
    pub total: u64,
    pub bins: Vec<u16>,
}

/// Algebraic viewport summary shared between human UI and coding/quant agents.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ViewportSummary {
    pub schema: String,
    pub seq_id: u64,
    pub total_rows: u64,
    pub visible_rows: u64,
    pub selectivity_bps: u16,
    pub x_origin: i64,
    pub y_origin: i64,
    pub x_min_ns: i64,
    pub x_max_ns: i64,
    pub y_scale: i64,
    pub width_px: u32,
    pub height_px: u32,
    pub quantiles_exact: bool,
    pub outliers_truncated: bool,
    pub deltas_truncated: bool,
    pub mean_f64: f64,
    pub wasserstein1: f64,
    pub q: QuantileSummary,
    pub hist: CompactHistogram,
    pub digest_hex: String,
    pub outliers: Vec<OutlierWitness>,
    pub deltas: Vec<CrossFilterDelta>,
}

impl ViewportSummary {
    /// Constructs a `ViewportSummary` directly from `ViewportMetrics` computed by the
    /// same reduction pipeline that drives rendering.
    #[allow(clippy::too_many_arguments)]
    pub fn from_metrics(
        schema: SchemaKind,
        seq_id: u64,
        x_origin: i64,
        y_origin: i64,
        y_scale: i64,
        width_px: u32,
        height_px: u32,
        quantiles_exact: bool,
        metrics: &ViewportMetrics,
    ) -> Self {
        let max_bin = metrics.histogram.bins.iter().copied().max().unwrap_or(0);
        let bins: Vec<u16> = metrics
            .histogram
            .bins
            .iter()
            .map(|&c| {
                if max_bin == 0 {
                    0
                } else {
                    (((c as u64) * 65535) / (max_bin as u64)) as u16
                }
            })
            .collect();

        let selectivity_bps = (metrics.selectivity.clamp(0.0, 1.0) * 10_000.0).round() as u16;
        let digest_hex = compute_digest_hex(schema, seq_id, metrics);

        Self {
            schema: schema.as_str().to_string(),
            seq_id,
            total_rows: metrics.total_rows,
            visible_rows: metrics.visible_rows,
            selectivity_bps,
            x_origin,
            y_origin,
            x_min_ns: metrics.x_min_ns,
            x_max_ns: metrics.x_max_ns,
            y_scale,
            width_px,
            height_px,
            quantiles_exact,
            outliers_truncated: false,
            deltas_truncated: false,
            mean_f64: metrics.mean_f64,
            wasserstein1: metrics.wasserstein1_norm,
            q: metrics.quantiles,
            hist: CompactHistogram {
                min: metrics.histogram.min_i64,
                max: metrics.histogram.max_i64,
                total: metrics.histogram.total,
                bins,
            },
            digest_hex,
            outliers: metrics.outliers.clone(),
            deltas: metrics.deltas.clone(),
        }
    }

    /// Returns a copy with outlier witnesses and deltas bounded to fit inside 4 KiB JSON & binary.
    pub fn enforce_budget(&self, max_bytes: usize) -> Self {
        let mut bounded = self.clone();
        if bounded.hist.bins.len() > HISTOGRAM_BINS {
            bounded.hist.bins.truncate(HISTOGRAM_BINS);
        }
        for d in &mut bounded.deltas {
            if d.dimension.len() > 48 {
                d.dimension.truncate(48);
            }
        }
        while let Ok(bytes) = encode_pgvp_binary_unchecked(&bounded) {
            let json_len = serde_json::to_vec(&bounded)
                .map(|v| v.len())
                .unwrap_or(usize::MAX);
            if bytes.len() <= max_bytes && json_len <= max_bytes {
                break;
            }
            if !bounded.outliers.is_empty() && bounded.outliers.len() >= bounded.deltas.len() {
                bounded.outliers.pop();
                bounded.outliers_truncated = true;
            } else if !bounded.deltas.is_empty() {
                bounded.deltas.pop();
                bounded.deltas_truncated = true;
            } else {
                // Absolute last resort: downsample histogram bins symmetrically if max_bytes tiny.
                if bounded.hist.bins.len() > 8 {
                    let half = bounded.hist.bins.len() / 2;
                    let mut collapsed = Vec::with_capacity(half);
                    for pair in bounded.hist.bins.chunks(2) {
                        let a = pair[0] as u32;
                        let b = pair.get(1).copied().unwrap_or(0) as u32;
                        collapsed.push(((a + b) / 2) as u16);
                    }
                    bounded.hist.bins = collapsed;
                } else {
                    break;
                }
            }
        }
        bounded
    }
}

fn compute_digest_hex(schema: SchemaKind, seq_id: u64, metrics: &ViewportMetrics) -> String {
    let mut hasher = Sha256::new();
    hasher.update(schema.as_str().as_bytes());
    hasher.update(seq_id.to_le_bytes());
    hasher.update(metrics.total_rows.to_le_bytes());
    hasher.update(metrics.visible_rows.to_le_bytes());
    hasher.update(metrics.x_min_ns.to_le_bytes());
    hasher.update(metrics.x_max_ns.to_le_bytes());
    hasher.update(metrics.quantiles.min_i64.to_le_bytes());
    hasher.update(metrics.quantiles.p50_i64.to_le_bytes());
    hasher.update(metrics.quantiles.max_i64.to_le_bytes());
    for w in &metrics.outliers {
        hasher.update(w.row_idx.to_le_bytes());
        hasher.update(w.value_i64.to_le_bytes());
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(32);
    for byte in &digest[..16] {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    hex
}

fn schema_to_tag(schema: &str) -> u8 {
    match SchemaKind::from_tag(schema) {
        Some(SchemaKind::ChronicleTwinPathV1) => 1,
        Some(SchemaKind::ProofmarkRooflineCertV1) => 2,
        Some(SchemaKind::TrammelStepTraceV1) => 3,
        Some(SchemaKind::BackspliceCausalDagV1) => 4,
        Some(SchemaKind::GenericTsV1) | None => 0,
    }
}

fn tag_to_schema(tag: u8) -> Result<SchemaKind, ProtocolError> {
    match tag {
        0 => Ok(SchemaKind::GenericTsV1),
        1 => Ok(SchemaKind::ChronicleTwinPathV1),
        2 => Ok(SchemaKind::ProofmarkRooflineCertV1),
        3 => Ok(SchemaKind::TrammelStepTraceV1),
        4 => Ok(SchemaKind::BackspliceCausalDagV1),
        other => Err(ProtocolError::InvalidTag {
            field: "schema_kind",
            tag: other,
        }),
    }
}

fn outlier_kind_to_tag(kind: OutlierKind) -> u8 {
    match kind {
        OutlierKind::GlobalMin => 0,
        OutlierKind::GlobalMax => 1,
        OutlierKind::SpikeUp => 2,
        OutlierKind::SpikeDown => 3,
        OutlierKind::First => 4,
        OutlierKind::Last => 5,
    }
}

fn tag_to_outlier_kind(tag: u8) -> Result<OutlierKind, ProtocolError> {
    match tag {
        0 => Ok(OutlierKind::GlobalMin),
        1 => Ok(OutlierKind::GlobalMax),
        2 => Ok(OutlierKind::SpikeUp),
        3 => Ok(OutlierKind::SpikeDown),
        4 => Ok(OutlierKind::First),
        5 => Ok(OutlierKind::Last),
        other => Err(ProtocolError::InvalidTag {
            field: "outlier_kind",
            tag: other,
        }),
    }
}

fn parse_digest_hex16(hex: &str) -> [u8; 16] {
    let mut out = [0u8; 16];
    let bytes = hex.as_bytes();
    for (i, slot) in out.iter_mut().enumerate() {
        if i * 2 + 1 < bytes.len()
            && let Ok(v) = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16)
        {
            *slot = v;
        }
    }
    out
}

fn encode_pgvp_binary_unchecked(summary: &ViewportSummary) -> Result<Vec<u8>, ProtocolError> {
    let mut out = Vec::with_capacity(512);
    out.extend_from_slice(&PGVP_MAGIC);
    out.push(PGVP_VERSION);
    out.push(schema_to_tag(&summary.schema));
    let mut flags = 0u16;
    if summary.quantiles_exact {
        flags |= FLAG_QUANTILES_EXACT;
    }
    if summary.outliers_truncated {
        flags |= FLAG_OUTLIERS_TRUNCATED;
    }
    if summary.deltas_truncated {
        flags |= FLAG_DELTAS_TRUNCATED;
    }
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&summary.seq_id.to_le_bytes());
    out.extend_from_slice(&summary.total_rows.to_le_bytes());
    out.extend_from_slice(&summary.visible_rows.to_le_bytes());
    out.extend_from_slice(&summary.x_origin.to_le_bytes());
    out.extend_from_slice(&summary.y_origin.to_le_bytes());
    out.extend_from_slice(&summary.x_min_ns.to_le_bytes());
    out.extend_from_slice(&summary.x_max_ns.to_le_bytes());
    out.extend_from_slice(&summary.y_scale.to_le_bytes());
    out.extend_from_slice(&summary.width_px.to_le_bytes());
    out.extend_from_slice(&summary.height_px.to_le_bytes());
    out.extend_from_slice(&summary.selectivity_bps.to_le_bytes());
    let emd_scaled = (summary.wasserstein1.clamp(0.0, 1.0) * 1_000_000.0).round() as u32;
    out.extend_from_slice(&emd_scaled.to_le_bytes());
    out.extend_from_slice(&summary.mean_f64.to_le_bytes());

    for v in [
        summary.q.min_i64,
        summary.q.p01_i64,
        summary.q.p05_i64,
        summary.q.p25_i64,
        summary.q.p50_i64,
        summary.q.p75_i64,
        summary.q.p95_i64,
        summary.q.p99_i64,
        summary.q.max_i64,
    ] {
        out.extend_from_slice(&v.to_le_bytes());
    }

    out.extend_from_slice(&summary.hist.min.to_le_bytes());
    out.extend_from_slice(&summary.hist.max.to_le_bytes());
    out.extend_from_slice(&summary.hist.total.to_le_bytes());
    let bin_count = summary.hist.bins.len().min(u8::MAX as usize);
    out.push(bin_count as u8);
    out.push(summary.outliers.len().min(u8::MAX as usize) as u8);
    out.push(summary.deltas.len().min(u8::MAX as usize) as u8);
    out.push(0u8); // reserved
    out.extend_from_slice(&parse_digest_hex16(&summary.digest_hex));

    for &b in summary.hist.bins.iter().take(bin_count) {
        out.extend_from_slice(&b.to_le_bytes());
    }
    for w in summary.outliers.iter().take(u8::MAX as usize) {
        out.extend_from_slice(&w.row_idx.to_le_bytes());
        out.extend_from_slice(&w.pixel_col.to_le_bytes());
        out.push(outlier_kind_to_tag(w.kind));
        out.extend_from_slice(&[0u8; 3]);
        out.extend_from_slice(&w.ts_ns.to_le_bytes());
        out.extend_from_slice(&w.value_i64.to_le_bytes());
    }
    for d in summary.deltas.iter().take(u8::MAX as usize) {
        let dim = d.dimension.as_bytes();
        let dim_len = dim.len().min(255);
        out.push(dim_len as u8);
        out.extend_from_slice(&dim[..dim_len]);
        out.extend_from_slice(&d.rows_removed.to_le_bytes());
        out.extend_from_slice(&(d.selectivity_delta as f32).to_le_bytes());
        out.extend_from_slice(&(d.wasserstein_delta as f32).to_le_bytes());
    }

    let mut crc = Crc32Hasher::new();
    crc.update(&out);
    out.extend_from_slice(&crc.finalize().to_le_bytes());
    Ok(out)
}

/// Encodes a `ViewportSummary` in binary `PGVP` v1 format, enforcing `<= 4096` bytes.
pub fn encode_pgvp_binary(summary: &ViewportSummary) -> Result<Vec<u8>, ProtocolError> {
    let bounded = summary.enforce_budget(MAX_VIEWPORT_SUMMARY_BYTES);
    let bytes = encode_pgvp_binary_unchecked(&bounded)?;
    if bytes.len() > MAX_VIEWPORT_SUMMARY_BYTES {
        return Err(ProtocolError::BudgetExceeded(bytes.len()));
    }
    Ok(bytes)
}

/// Encodes a `ViewportSummary` in compact canonical JSON, enforcing `<= 4096` bytes.
pub fn encode_pgvp_json(summary: &ViewportSummary) -> Result<String, ProtocolError> {
    let bounded = summary.enforce_budget(MAX_VIEWPORT_SUMMARY_BYTES);
    let json = serde_json::to_string(&bounded)?;
    if json.len() > MAX_VIEWPORT_SUMMARY_BYTES {
        return Err(ProtocolError::BudgetExceeded(json.len()));
    }
    Ok(json)
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], ProtocolError> {
        if self.pos + n > self.buf.len() {
            return Err(ProtocolError::Truncated {
                expected: self.pos + n,
                actual: self.buf.len(),
            });
        }
        let slice = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8, ProtocolError> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16, ProtocolError> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }

    fn u32(&mut self) -> Result<u32, ProtocolError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64, ProtocolError> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn i64(&mut self) -> Result<i64, ProtocolError> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn f32(&mut self) -> Result<f32, ProtocolError> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn f64(&mut self) -> Result<f64, ProtocolError> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
}

/// Decodes and CRC-verifies a binary `PGVP` v1 frame, rejecting frames > 4096 bytes.
pub fn decode_pgvp_binary(bytes: &[u8]) -> Result<ViewportSummary, ProtocolError> {
    if bytes.len() > MAX_VIEWPORT_SUMMARY_BYTES {
        return Err(ProtocolError::BudgetExceeded(bytes.len()));
    }
    if bytes.len() < 4 + 4 {
        return Err(ProtocolError::Truncated {
            expected: 8,
            actual: bytes.len(),
        });
    }
    let payload = &bytes[..bytes.len() - 4];
    let expected_crc = u32::from_le_bytes(bytes[bytes.len() - 4..].try_into().unwrap());
    let mut hasher = Crc32Hasher::new();
    hasher.update(payload);
    let actual_crc = hasher.finalize();
    if actual_crc != expected_crc {
        return Err(ProtocolError::CrcMismatch {
            expected: expected_crc,
            actual: actual_crc,
        });
    }

    let mut c = Cursor {
        buf: payload,
        pos: 0,
    };
    let magic = c.take(4)?;
    if magic != PGVP_MAGIC {
        return Err(ProtocolError::InvalidMagic);
    }
    let version = c.u8()?;
    if version != PGVP_VERSION {
        return Err(ProtocolError::UnsupportedVersion(version));
    }
    let schema = tag_to_schema(c.u8()?)?.as_str().to_string();
    let flags = c.u16()?;
    let seq_id = c.u64()?;
    let total_rows = c.u64()?;
    let visible_rows = c.u64()?;
    let x_origin = c.i64()?;
    let y_origin = c.i64()?;
    let x_min_ns = c.i64()?;
    let x_max_ns = c.i64()?;
    let y_scale = c.i64()?;
    let width_px = c.u32()?;
    let height_px = c.u32()?;
    let selectivity_bps = c.u16()?;
    let emd_scaled = c.u32()?;
    let mean_f64 = c.f64()?;

    let q = QuantileSummary {
        min_i64: c.i64()?,
        p01_i64: c.i64()?,
        p05_i64: c.i64()?,
        p25_i64: c.i64()?,
        p50_i64: c.i64()?,
        p75_i64: c.i64()?,
        p95_i64: c.i64()?,
        p99_i64: c.i64()?,
        max_i64: c.i64()?,
    };

    let hist_min = c.i64()?;
    let hist_max = c.i64()?;
    let hist_total = c.u64()?;
    let bin_count = c.u8()? as usize;
    let outlier_count = c.u8()? as usize;
    let delta_count = c.u8()? as usize;
    let _reserved = c.u8()?;
    let digest_bytes = c.take(16)?;
    let mut digest_hex = String::with_capacity(32);
    for byte in digest_bytes {
        use std::fmt::Write;
        let _ = write!(&mut digest_hex, "{byte:02x}");
    }

    let mut bins = Vec::with_capacity(bin_count);
    for _ in 0..bin_count {
        bins.push(c.u16()?);
    }

    let mut outliers = Vec::with_capacity(outlier_count);
    for _ in 0..outlier_count {
        let row_idx = c.u32()?;
        let pixel_col = c.u32()?;
        let kind = tag_to_outlier_kind(c.u8()?)?;
        let _pad = c.take(3)?;
        let ts_ns = c.i64()?;
        let value_i64 = c.i64()?;
        outliers.push(OutlierWitness {
            row_idx,
            ts_ns,
            value_i64,
            pixel_col,
            kind,
        });
    }

    let mut deltas = Vec::with_capacity(delta_count);
    for _ in 0..delta_count {
        let dim_len = c.u8()? as usize;
        let dim = String::from_utf8(c.take(dim_len)?.to_vec())?;
        let rows_removed = c.u64()?;
        let selectivity_delta = c.f32()? as f64;
        let wasserstein_delta = c.f32()? as f64;
        deltas.push(CrossFilterDelta {
            dimension: dim,
            rows_removed,
            selectivity_delta,
            wasserstein_delta,
        });
    }

    Ok(ViewportSummary {
        schema,
        seq_id,
        total_rows,
        visible_rows,
        selectivity_bps,
        x_origin,
        y_origin,
        x_min_ns,
        x_max_ns,
        y_scale,
        width_px,
        height_px,
        quantiles_exact: (flags & FLAG_QUANTILES_EXACT) != 0,
        outliers_truncated: (flags & FLAG_OUTLIERS_TRUNCATED) != 0,
        deltas_truncated: (flags & FLAG_DELTAS_TRUNCATED) != 0,
        mean_f64,
        wasserstein1: (emd_scaled as f64) / 1_000_000.0,
        q,
        hist: CompactHistogram {
            min: hist_min,
            max: hist_max,
            total: hist_total,
            bins,
        },
        digest_hex,
        outliers,
        deltas,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use panegrid_core::{
        CrossFilterMask, compute_baseline_histogram, compute_cross_filter, compute_m4_oracle,
        compute_viewport_metrics, generate_chronicle_fixture, ingest_record_batches,
    };

    #[test]
    fn pgvp_binary_and_json_roundtrip_under_4kib() {
        let batch = generate_chronicle_fixture(1024, 99, Some(512), 80_000_000_000).unwrap();
        let chunk = ingest_record_batches(batch.schema().as_ref(), &[batch]).unwrap();
        let (xmin, xmax) = chunk.x_bounds_dw();
        let base = compute_baseline_histogram(&chunk);
        let mask = compute_cross_filter(&chunk, xmin, xmax, None, None, 0b0011);
        let m4 = compute_m4_oracle(&chunk, &mask, xmin, xmax, 256);
        let metrics = compute_viewport_metrics(
            &chunk, &mask, &m4, &base, xmin, xmax, None, None, 0b0011, 16,
        );
        let summary = ViewportSummary::from_metrics(
            chunk.meta.schema,
            1,
            chunk.meta.x_origin_i64,
            chunk.meta.y_origin_i64,
            chunk.meta.y_scale_i64,
            256,
            128,
            true,
            &metrics,
        );

        let bin = encode_pgvp_binary(&summary).unwrap();
        assert!(bin.len() <= MAX_VIEWPORT_SUMMARY_BYTES);
        let decoded = decode_pgvp_binary(&bin).unwrap();
        assert_eq!(decoded.schema, summary.schema);
        assert_eq!(decoded.visible_rows, summary.visible_rows);
        assert_eq!(decoded.q, summary.q);
        assert_eq!(decoded.outliers, summary.outliers);
        assert_eq!(decoded.digest_hex, summary.digest_hex);

        let json = encode_pgvp_json(&summary).unwrap();
        assert!(json.len() <= MAX_VIEWPORT_SUMMARY_BYTES);

        // Corrupt a single byte and confirm CRC rejects it.
        let mut corrupted = bin.clone();
        corrupted[10] ^= 0xFF;
        assert!(matches!(
            decode_pgvp_binary(&corrupted),
            Err(ProtocolError::CrcMismatch { .. })
        ));
    }

    #[test]
    fn budget_truncates_pathological_1000_outliers_and_deltas_to_4kib() {
        let mut summary = ViewportSummary {
            schema: SchemaKind::ChronicleTwinPathV1.as_str().to_string(),
            seq_id: 7,
            total_rows: 10_000_000,
            visible_rows: 500_000,
            selectivity_bps: 500,
            x_origin: 1_797_945_600_000_000_000,
            y_origin: 185_000_000_000,
            x_min_ns: 1_797_945_600_000_000_000,
            x_max_ns: 1_797_945_686_400_000_000,
            y_scale: 1_000_000_000,
            width_px: 1920,
            height_px: 1080,
            quantiles_exact: true,
            outliers_truncated: false,
            deltas_truncated: false,
            mean_f64: 185_500_000_000.0,
            wasserstein1: 0.123456,
            q: QuantileSummary::default(),
            hist: CompactHistogram {
                min: 0,
                max: 1000,
                total: 500_000,
                bins: vec![1000; HISTOGRAM_BINS],
            },
            digest_hex: "0123456789abcdef0123456789abcdef".to_string(),
            outliers: (0..1000)
                .map(|i| OutlierWitness {
                    row_idx: i,
                    ts_ns: i as i64 * 1000,
                    value_i64: i as i64 * 100,
                    pixel_col: i % 1920,
                    kind: OutlierKind::SpikeUp,
                })
                .collect(),
            deltas: (0..200)
                .map(|i| CrossFilterDelta {
                    dimension: format!("predicate_dimension_name_{i}"),
                    rows_removed: i * 10,
                    selectivity_delta: -0.001,
                    wasserstein_delta: 0.002,
                })
                .collect(),
        };
        let bin = encode_pgvp_binary(&summary).unwrap();
        let json = encode_pgvp_json(&summary).unwrap();
        assert!(bin.len() <= MAX_VIEWPORT_SUMMARY_BYTES);
        assert!(json.len() <= MAX_VIEWPORT_SUMMARY_BYTES);
        let dec = decode_pgvp_binary(&bin).unwrap();
        assert!(dec.outliers_truncated || dec.deltas_truncated);
        summary.outliers.clear();
        assert!(encode_pgvp_binary(&summary).unwrap().len() <= MAX_VIEWPORT_SUMMARY_BYTES);

        // Reject oversized incoming frame directly.
        let oversized = vec![0u8; MAX_VIEWPORT_SUMMARY_BYTES + 1];
        assert!(matches!(
            decode_pgvp_binary(&oversized),
            Err(ProtocolError::BudgetExceeded(_))
        ));
        let _ = CrossFilterMask::all_visible(1);
    }
}
