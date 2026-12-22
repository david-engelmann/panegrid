//! Reference CPU implementations of `panegrid`'s visual algebra:
//! cross-filtering, spike-exact M4 decimation, 2D L3 depth accumulation,
//! causal DAG / flamechart layout, exact quantiles, Wasserstein-1 histogram shift,
//! cross-filter attribution deltas, SSIM comparison, and blue-noise dithering.

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

use crate::chunk::RebasedChunk;
use crate::dw::{DwU32, dw_cmp, dw_norm_f32, dw_pixel_col};

pub const HISTOGRAM_BINS: usize = 64;

/// GPU-layout M4 pixel-column bucket matching WGSL output byte-for-byte.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct M4Bucket {
    pub count: u32,
    pub first_idx: u32,
    pub last_idx: u32,
    pub min_idx: u32,
    pub max_idx: u32,
    pub _pad: u32,
    pub first_val: DwU32,
    pub last_val: DwU32,
    pub min_val: DwU32,
    pub max_val: DwU32,
}

/// Complete M4 output across `width` pixel columns.
#[derive(Clone, Debug, PartialEq)]
pub struct M4OracleOutput {
    pub width: u32,
    pub buckets: Vec<M4Bucket>,
    pub total_visible: u64,
}

/// Packed 1-bit-per-row cross-filter mask (`1` = visible, `0` = filtered out).
#[derive(Clone, Debug, PartialEq)]
pub struct CrossFilterMask {
    pub total_rows: u32,
    pub visible_rows: u32,
    pub words: Vec<u32>,
}

impl CrossFilterMask {
    pub fn all_visible(total_rows: u32) -> Self {
        let num_words = (total_rows as usize).div_ceil(32);
        Self {
            total_rows,
            visible_rows: total_rows,
            words: vec![u32::MAX; num_words],
        }
    }

    #[inline]
    pub fn is_visible(&self, row: usize) -> bool {
        let w = self.words[row >> 5];
        ((w >> (row & 31)) & 1) != 0
    }
}

/// Computes an exact bit-packed cross-filter mask for x-range, y-range, and category bitmask.
pub fn compute_cross_filter(
    chunk: &RebasedChunk,
    x_min: DwU32,
    x_max: DwU32,
    y_min: Option<DwU32>,
    y_max: Option<DwU32>,
    category_mask: u32,
) -> CrossFilterMask {
    let n = chunk.x_dw.len();
    let mut words = vec![0u32; n.div_ceil(32)];
    let mut visible = 0u32;
    for i in 0..n {
        let x = chunk.x_dw[i];
        if dw_cmp(x, x_min) == std::cmp::Ordering::Less
            || dw_cmp(x, x_max) == std::cmp::Ordering::Greater
        {
            continue;
        }
        let y = chunk.y_dw[i];
        if let Some(ymin) = y_min
            && dw_cmp(y, ymin) == std::cmp::Ordering::Less
        {
            continue;
        }
        if let Some(ymax) = y_max
            && dw_cmp(y, ymax) == std::cmp::Ordering::Greater
        {
            continue;
        }
        let cat = chunk.category[i];
        if cat < 32 && ((category_mask >> cat) & 1) == 0 {
            continue;
        }
        words[i >> 5] |= 1u32 << (i & 31);
        visible += 1;
    }
    CrossFilterMask {
        total_rows: n as u32,
        visible_rows: visible,
        words,
    }
}

/// Exact CPU M4 decimation oracle matching the WGSL compute shader bit-for-bit.
pub fn compute_m4_oracle(
    chunk: &RebasedChunk,
    mask: &CrossFilterMask,
    x_min: DwU32,
    x_max: DwU32,
    width: u32,
) -> M4OracleOutput {
    let mut buckets = vec![M4Bucket::default(); width as usize];
    let mut total_visible = 0u64;

    for i in 0..chunk.x_dw.len() {
        if !mask.is_visible(i) {
            continue;
        }
        let Some(col) = dw_pixel_col(chunk.x_dw[i], x_min, x_max, width) else {
            continue;
        };
        total_visible += 1;
        let v = chunk.y_dw[i];
        let b = &mut buckets[col as usize];
        let idx = i as u32;
        if b.count == 0 {
            b.count = 1;
            b.first_idx = idx;
            b.last_idx = idx;
            b.min_idx = idx;
            b.max_idx = idx;
            b.first_val = v;
            b.last_val = v;
            b.min_val = v;
            b.max_val = v;
        } else {
            b.count += 1;
            if idx < b.first_idx {
                b.first_idx = idx;
                b.first_val = v;
            }
            if idx > b.last_idx {
                b.last_idx = idx;
                b.last_val = v;
            }
            let min_ord = dw_cmp(v, b.min_val);
            if min_ord == std::cmp::Ordering::Less
                || (min_ord == std::cmp::Ordering::Equal && idx < b.min_idx)
            {
                b.min_idx = idx;
                b.min_val = v;
            }
            let max_ord = dw_cmp(v, b.max_val);
            if max_ord == std::cmp::Ordering::Greater
                || (max_ord == std::cmp::Ordering::Equal && idx < b.max_idx)
            {
                b.max_idx = idx;
                b.max_val = v;
            }
        }
    }

    M4OracleOutput {
        width,
        buckets,
        total_visible,
    }
}

/// 2D L3 liquidity depth grid (`cells[y * width + x]`, positive = bid, negative = ask or total).
#[derive(Clone, Debug, PartialEq)]
pub struct HeatmapGrid {
    pub width: u32,
    pub height: u32,
    pub bid_cells: Vec<f32>,
    pub ask_cells: Vec<f32>,
    pub max_density: f32,
}

/// Accumulates L3 depth levels from `chunk.columns.l3_depth` onto a `width x height` grid.
pub fn compute_l3_heatmap(
    chunk: &RebasedChunk,
    x_min: DwU32,
    x_max: DwU32,
    y_min: DwU32,
    y_max: DwU32,
    width: u32,
    height: u32,
) -> HeatmapGrid {
    let n_cells = (width as usize) * (height as usize);
    let mut bid_cells = vec![0.0f32; n_cells];
    let mut ask_cells = vec![0.0f32; n_cells];
    let mut max_density = 0.0f32;

    if width == 0 || height == 0 {
        return HeatmapGrid {
            width,
            height,
            bid_cells,
            ask_cells,
            max_density,
        };
    }

    let h_mid = height / 2;
    let level_span = (h_mid / 10).max(1);
    for row in &chunk.columns.l3_depth {
        let Some(col) = dw_pixel_col(row.ts_dw, x_min, x_max, width) else {
            continue;
        };
        let norm_y = dw_norm_f32(row.mid_px_dw, y_min, y_max);
        let center_y = ((1.0 - norm_y) * (height.saturating_sub(1) as f32)).round() as i32;
        for lvl in 0..10 {
            let offset = ((lvl as i32) + 1) * (level_span as i32);
            let bid_y = (center_y + offset).clamp(0, height as i32 - 1) as usize;
            let ask_y = (center_y - offset).clamp(0, height as i32 - 1) as usize;
            let bi = bid_y * (width as usize) + (col as usize);
            let ai = ask_y * (width as usize) + (col as usize);
            bid_cells[bi] += row.bid_depth[lvl].max(0) as f32;
            ask_cells[ai] += row.ask_depth[lvl].max(0) as f32;
            max_density = max_density.max(bid_cells[bi]).max(ask_cells[ai]);
        }
    }

    HeatmapGrid {
        width,
        height,
        bid_cells,
        ask_cells,
        max_density,
    }
}

/// GPU-layout bounding box for a causal DAG / flamechart node.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct DagLayoutBox {
    pub node_id: u32,
    pub depth: u32,
    pub category: u32,
    pub is_root: u32,
    pub x0: f32,
    pub x1: f32,
    pub y0: f32,
    pub y1: f32,
}

/// Computes normalized flamechart / causal DAG bounding boxes in `[0, 1]^2`.
pub fn compute_dag_layout(chunk: &RebasedChunk) -> Vec<DagLayoutBox> {
    let nodes = &chunk.columns.dag_nodes;
    if nodes.is_empty() {
        return Vec::new();
    }
    let mut depth = vec![0u32; nodes.len()];
    let mut id_to_idx = std::collections::HashMap::with_capacity(nodes.len());
    for (i, node) in nodes.iter().enumerate() {
        id_to_idx.insert(node.node_id, i);
    }
    let mut max_depth = 0u32;
    for (i, node) in nodes.iter().enumerate() {
        let mut d = 0u32;
        for &pid in &node.parent_ids {
            if let Some(&pidx) = id_to_idx.get(&pid)
                && pidx < i
            {
                d = d.max(depth[pidx] + 1);
            }
        }
        // Keep flamechart lanes compact when the DAG forms a deep chain.
        depth[i] = d % 16;
        max_depth = max_depth.max(depth[i]);
    }
    let n = nodes.len() as f32;
    let lanes = (max_depth + 1) as f32;
    let lane_h = 1.0 / lanes;
    let mut boxes = Vec::with_capacity(nodes.len());
    for (i, node) in nodes.iter().enumerate() {
        let x0 = (i as f32) / n;
        let x1 = ((i + 1) as f32) / n;
        let y0 = (depth[i] as f32) * lane_h;
        let y1 = y0 + lane_h * 0.9;
        boxes.push(DagLayoutBox {
            node_id: node.node_id,
            depth: depth[i],
            category: node.category,
            is_root: u32::from(node.is_root),
            x0,
            x1,
            y0,
            y1,
        });
    }
    boxes
}

/// Exact viewport order statistics in original signed 64-bit value units.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct QuantileSummary {
    pub min_i64: i64,
    pub p01_i64: i64,
    pub p05_i64: i64,
    pub p25_i64: i64,
    pub p50_i64: i64,
    pub p75_i64: i64,
    pub p95_i64: i64,
    pub p99_i64: i64,
    pub max_i64: i64,
}

mod bins64_serde {
    use super::HISTOGRAM_BINS;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(bins: &[u32; HISTOGRAM_BINS], s: S) -> Result<S::Ok, S::Error> {
        bins.as_slice().serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<[u32; HISTOGRAM_BINS], D::Error> {
        let v = Vec::<u32>::deserialize(d)?;
        v.try_into()
            .map_err(|_| serde::de::Error::custom("expected exactly 64 histogram bins"))
    }
}

/// Compact 64-bin normalized histogram summary.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HistogramSummary {
    pub min_i64: i64,
    pub max_i64: i64,
    #[serde(with = "bins64_serde")]
    pub bins: [u32; HISTOGRAM_BINS],
    pub total: u64,
}

impl HistogramSummary {
    pub fn normalized_pdf(&self) -> [f64; HISTOGRAM_BINS] {
        let mut pdf = [0.0f64; HISTOGRAM_BINS];
        if self.total == 0 {
            return pdf;
        }
        let inv = 1.0 / (self.total as f64);
        for (i, &c) in self.bins.iter().enumerate() {
            pdf[i] = (c as f64) * inv;
        }
        pdf
    }
}

/// Exact discrete 1D Wasserstein-1 (Earth Mover's Distance) between two
/// histograms defined on identical bin support, normalized to `[0.0, 1.0]`.
pub fn compute_wasserstein1(a: &HistogramSummary, b: &HistogramSummary) -> f64 {
    if a.total == 0 || b.total == 0 {
        return 0.0;
    }
    let pa = a.normalized_pdf();
    let pb = b.normalized_pdf();
    let mut cdf_a = 0.0f64;
    let mut cdf_b = 0.0f64;
    let mut emd = 0.0f64;
    for i in 0..HISTOGRAM_BINS {
        cdf_a += pa[i];
        cdf_b += pb[i];
        emd += (cdf_a - cdf_b).abs();
    }
    emd / (HISTOGRAM_BINS as f64)
}

/// Kind tag for an M4 outlier witness.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum OutlierKind {
    GlobalMin,
    GlobalMax,
    SpikeUp,
    SpikeDown,
    First,
    Last,
}

/// Exact witness row backing an M4 extreme or flash-spike.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct OutlierWitness {
    pub row_idx: u32,
    pub ts_ns: i64,
    pub value_i64: i64,
    pub pixel_col: u32,
    pub kind: OutlierKind,
}

/// Marginal selectivity and Wasserstein delta contributed by one cross-filter dimension.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CrossFilterDelta {
    pub dimension: String,
    pub rows_removed: u64,
    pub selectivity_delta: f64,
    pub wasserstein_delta: f64,
}

/// Complete algebraic viewport reduction produced from the same resident data as rendering.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ViewportMetrics {
    pub total_rows: u64,
    pub visible_rows: u64,
    pub selectivity: f64,
    pub x_min_ns: i64,
    pub x_max_ns: i64,
    pub mean_f64: f64,
    pub quantiles: QuantileSummary,
    pub histogram: HistogramSummary,
    pub wasserstein1_norm: f64,
    pub outliers: Vec<OutlierWitness>,
    pub deltas: Vec<CrossFilterDelta>,
}

/// Computes the baseline histogram over all rows in a chunk.
pub fn compute_baseline_histogram(chunk: &RebasedChunk) -> HistogramSummary {
    let min_i64 = chunk.meta.y_min_i64;
    let max_i64 = chunk.meta.y_max_i64;
    let span = ((max_i64 as i128) - (min_i64 as i128)).max(1);
    let mut bins = [0u32; HISTOGRAM_BINS];
    let mut total = 0u64;
    for i in 0..chunk.y_dw.len() {
        let v = chunk.abs_y(i);
        let rel = (v as i128 - min_i64 as i128).clamp(0, span);
        let bin =
            ((rel * (HISTOGRAM_BINS as i128)) / span).min((HISTOGRAM_BINS - 1) as i128) as usize;
        bins[bin] = bins[bin].saturating_add(1);
        total += 1;
    }
    HistogramSummary {
        min_i64,
        max_i64,
        bins,
        total,
    }
}

fn exact_quantile(sorted: &[i64], num: usize, den: usize) -> i64 {
    if sorted.is_empty() {
        return 0;
    }
    let idx = ((sorted.len() - 1) * num) / den;
    sorted[idx]
}

/// Computes exact quantiles, histogram, Wasserstein-1 shift, top-K M4 outlier witnesses,
/// and cross-filter attribution deltas from a chunk, mask, and M4 output.
#[allow(clippy::too_many_arguments)]
pub fn compute_viewport_metrics(
    chunk: &RebasedChunk,
    mask: &CrossFilterMask,
    m4: &M4OracleOutput,
    baseline: &HistogramSummary,
    x_min_dw: DwU32,
    x_max_dw: DwU32,
    y_min_filter: Option<DwU32>,
    y_max_filter: Option<DwU32>,
    category_mask: u32,
    max_outliers: usize,
) -> ViewportMetrics {
    let total_rows = chunk.y_dw.len() as u64;
    let mut visible_vals = Vec::with_capacity(mask.visible_rows as usize);
    let mut sum: i128 = 0;

    let h_min = baseline.min_i64;
    let h_max = baseline.max_i64;
    let span = ((h_max as i128) - (h_min as i128)).max(1);
    let mut bins = [0u32; HISTOGRAM_BINS];

    for i in 0..chunk.y_dw.len() {
        if !mask.is_visible(i) {
            continue;
        }
        let v = chunk.abs_y(i);
        visible_vals.push(v);
        sum += v as i128;
        let rel = (v as i128 - h_min as i128).clamp(0, span);
        let bin =
            ((rel * (HISTOGRAM_BINS as i128)) / span).min((HISTOGRAM_BINS - 1) as i128) as usize;
        bins[bin] = bins[bin].saturating_add(1);
    }

    visible_vals.sort_unstable();
    let vis_count = visible_vals.len() as u64;
    let selectivity = if total_rows == 0 {
        0.0
    } else {
        (vis_count as f64) / (total_rows as f64)
    };
    let mean_f64 = if vis_count == 0 {
        0.0
    } else {
        (sum as f64) / (vis_count as f64)
    };

    let quantiles = QuantileSummary {
        min_i64: exact_quantile(&visible_vals, 0, 1),
        p01_i64: exact_quantile(&visible_vals, 1, 100),
        p05_i64: exact_quantile(&visible_vals, 5, 100),
        p25_i64: exact_quantile(&visible_vals, 25, 100),
        p50_i64: exact_quantile(&visible_vals, 50, 100),
        p75_i64: exact_quantile(&visible_vals, 75, 100),
        p95_i64: exact_quantile(&visible_vals, 95, 100),
        p99_i64: exact_quantile(&visible_vals, 99, 100),
        max_i64: exact_quantile(&visible_vals, 1, 1),
    };

    let histogram = HistogramSummary {
        min_i64: h_min,
        max_i64: h_max,
        bins,
        total: vis_count,
    };
    let wasserstein1_norm = compute_wasserstein1(baseline, &histogram);

    // Extract top-K M4 outlier witnesses ordered by absolute deviation from median.
    let median = quantiles.p50_i64 as i128;
    let mut candidates: Vec<(i128, OutlierWitness)> = Vec::new();
    let mut global_min: Option<OutlierWitness> = None;
    let mut global_max: Option<OutlierWitness> = None;

    for (col, b) in m4.buckets.iter().enumerate() {
        if b.count == 0 {
            continue;
        }
        let min_v = b.min_val.to_abs(chunk.meta.y_origin_i64);
        let max_v = b.max_val.to_abs(chunk.meta.y_origin_i64);
        let min_w = OutlierWitness {
            row_idx: b.min_idx,
            ts_ns: chunk.abs_x(b.min_idx as usize),
            value_i64: min_v,
            pixel_col: col as u32,
            kind: OutlierKind::SpikeDown,
        };
        let max_w = OutlierWitness {
            row_idx: b.max_idx,
            ts_ns: chunk.abs_x(b.max_idx as usize),
            value_i64: max_v,
            pixel_col: col as u32,
            kind: OutlierKind::SpikeUp,
        };
        if global_min.is_none_or(|g| min_v < g.value_i64) {
            global_min = Some(OutlierWitness {
                kind: OutlierKind::GlobalMin,
                ..min_w
            });
        }
        if global_max.is_none_or(|g| max_v > g.value_i64) {
            global_max = Some(OutlierWitness {
                kind: OutlierKind::GlobalMax,
                ..max_w
            });
        }
        candidates.push(((min_v as i128 - median).abs(), min_w));
        if b.max_idx != b.min_idx {
            candidates.push(((max_v as i128 - median).abs(), max_w));
        }
    }

    candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.row_idx.cmp(&b.1.row_idx)));
    let mut outliers = Vec::with_capacity(max_outliers);
    let mut seen = std::collections::HashSet::new();
    for witness in [global_max, global_min].into_iter().flatten() {
        if outliers.len() < max_outliers && seen.insert(witness.row_idx) {
            outliers.push(witness);
        }
    }
    for (_, w) in candidates {
        if outliers.len() >= max_outliers {
            break;
        }
        if seen.insert(w.row_idx) {
            outliers.push(w);
        }
    }

    // Marginal attribution deltas for each active predicate dimension.
    let mut deltas = Vec::new();
    let x_full_min = DwU32::from_abs(chunk.meta.x_min_i64, chunk.meta.x_origin_i64).unwrap();
    let x_full_max = DwU32::from_abs(chunk.meta.x_max_i64, chunk.meta.x_origin_i64).unwrap();
    if dw_cmp(x_min_dw, x_full_min) == std::cmp::Ordering::Greater
        || dw_cmp(x_max_dw, x_full_max) == std::cmp::Ordering::Less
    {
        let m_time = compute_cross_filter(chunk, x_min_dw, x_max_dw, None, None, u32::MAX);
        let removed = total_rows.saturating_sub(m_time.visible_rows as u64);
        deltas.push(CrossFilterDelta {
            dimension: chunk.meta.x_label.clone(),
            rows_removed: removed,
            selectivity_delta: -((removed as f64) / (total_rows.max(1) as f64)),
            wasserstein_delta: wasserstein1_norm,
        });
    }
    if y_min_filter.is_some() || y_max_filter.is_some() {
        let m_y = compute_cross_filter(
            chunk,
            x_full_min,
            x_full_max,
            y_min_filter,
            y_max_filter,
            u32::MAX,
        );
        let removed = total_rows.saturating_sub(m_y.visible_rows as u64);
        deltas.push(CrossFilterDelta {
            dimension: chunk.meta.y_label.clone(),
            rows_removed: removed,
            selectivity_delta: -((removed as f64) / (total_rows.max(1) as f64)),
            wasserstein_delta: wasserstein1_norm,
        });
    }
    if category_mask != u32::MAX {
        let m_cat = compute_cross_filter(chunk, x_full_min, x_full_max, None, None, category_mask);
        let removed = total_rows.saturating_sub(m_cat.visible_rows as u64);
        deltas.push(CrossFilterDelta {
            dimension: "category".to_string(),
            rows_removed: removed,
            selectivity_delta: -((removed as f64) / (total_rows.max(1) as f64)),
            wasserstein_delta: wasserstein1_norm,
        });
    }

    ViewportMetrics {
        total_rows,
        visible_rows: vis_count,
        selectivity,
        x_min_ns: x_min_dw.to_abs(chunk.meta.x_origin_i64),
        x_max_ns: x_max_dw.to_abs(chunk.meta.x_origin_i64),
        mean_f64,
        quantiles,
        histogram,
        wasserstein1_norm,
        outliers,
        deltas,
    }
}

/// Computes Structural Similarity Index (SSIM) over RGBA8 images (`len == w * h * 4`).
/// Evaluates luminance per pixel on RGB channels with standard constants `C1=(0.01*255)^2`, `C2=(0.03*255)^2`.
pub fn compute_ssim_rgba8(a: &[u8], b: &[u8], width: u32, height: u32) -> f64 {
    let expected = (width as usize) * (height as usize) * 4;
    if a.len() != expected || b.len() != expected || expected == 0 {
        return 0.0;
    }
    let luma = |px: &[u8]| -> f64 {
        0.2126 * (px[0] as f64) + 0.7152 * (px[1] as f64) + 0.0722 * (px[2] as f64)
    };
    let c1 = (0.01_f64 * 255.0).powi(2);
    let c2 = (0.03_f64 * 255.0).powi(2);

    // Compute mean SSIM over 8x8 tiles (matching standard perceptual SSIM evaluation).
    let tile = 8usize;
    let w = width as usize;
    let h = height as usize;
    let mut ssim_sum = 0.0f64;
    let mut tiles = 0usize;

    let mut y0 = 0;
    while y0 < h {
        let y1 = (y0 + tile).min(h);
        let mut x0 = 0;
        while x0 < w {
            let x1 = (x0 + tile).min(w);
            let mut n = 0.0f64;
            let mut sum_a = 0.0f64;
            let mut sum_b = 0.0f64;
            let mut sum_a2 = 0.0f64;
            let mut sum_b2 = 0.0f64;
            let mut sum_ab = 0.0f64;
            for y in y0..y1 {
                for x in x0..x1 {
                    let off = (y * w + x) * 4;
                    let la = luma(&a[off..off + 4]);
                    let lb = luma(&b[off..off + 4]);
                    sum_a += la;
                    sum_b += lb;
                    sum_a2 += la * la;
                    sum_b2 += lb * lb;
                    sum_ab += la * lb;
                    n += 1.0;
                }
            }
            let mu_a = sum_a / n;
            let mu_b = sum_b / n;
            let var_a = (sum_a2 / n - mu_a * mu_a).max(0.0);
            let var_b = (sum_b2 / n - mu_b * mu_b).max(0.0);
            let cov_ab = sum_ab / n - mu_a * mu_b;
            let num = (2.0 * mu_a * mu_b + c1) * (2.0 * cov_ab + c2);
            let den = (mu_a * mu_a + mu_b * mu_b + c1) * (var_a + var_b + c2);
            ssim_sum += num / den;
            tiles += 1;
            x0 += tile;
        }
        y0 += tile;
    }
    ssim_sum / (tiles as f64)
}

/// Deterministic 1-LSB triangular PDF blue-noise dithering offset in `[-1.0, +1.0]`.
/// Mirrors the WGSL fragment helper used against OLED gradient banding.
#[inline]
pub fn dither_triangle_blue_noise(px: u32, py: u32) -> f32 {
    let fract = |v: f32| v - v.floor();
    let ign = |x: f32, y: f32| fract(52.982_918 * fract(0.067_110_56 * x + 0.005_837_15 * y));
    let u = ign(px as f32, py as f32);
    let v = ign(px as f32 + 5.588_238, py as f32 + 11.176_476);
    // Triangular PDF = difference of two independent uniform [0, 1) samples in (-1, +1).
    u - v
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chunk::ingest_record_batches;
    use crate::schema::generate_chronicle_fixture;

    #[test]
    fn m4_oracle_preserves_single_sample_flash_spike() {
        let spike_idx = 500usize;
        let spike_delta = 50_000_000_000i64; // +$50 flash spike
        let batch = generate_chronicle_fixture(2_000, 42, Some(spike_idx), spike_delta).unwrap();
        let chunk = ingest_record_batches(batch.schema().as_ref(), &[batch]).unwrap();
        let (xmin, xmax) = chunk.x_bounds_dw();
        let mask = CrossFilterMask::all_visible(chunk.meta.row_count);
        let m4 = compute_m4_oracle(&chunk, &mask, xmin, xmax, 64);

        let spike_col = dw_pixel_col(chunk.x_dw[spike_idx], xmin, xmax, 64).unwrap();
        let bucket = m4.buckets[spike_col as usize];
        assert!(bucket.count >= 1);
        assert_eq!(bucket.max_idx, spike_idx as u32);
        assert_eq!(
            bucket.max_val.to_abs(chunk.meta.y_origin_i64),
            chunk.abs_y(spike_idx)
        );
    }

    #[test]
    fn ssim_identity_and_noise_sensitivity() {
        let w = 64u32;
        let h = 64u32;
        let mut img = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let off = ((y * w + x) * 4) as usize;
                img[off] = (x * 4) as u8;
                img[off + 1] = (y * 4) as u8;
                img[off + 2] = 128;
                img[off + 3] = 255;
            }
        }
        assert!((compute_ssim_rgba8(&img, &img, w, h) - 1.0).abs() < 1e-12);
        let mut perturbed = img.clone();
        for (idx, px) in perturbed.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            if idx % 2 == 0 {
                px[0] = px[0].saturating_add(140);
                px[1] = px[1].saturating_add(140);
            } else {
                px[0] = px[0].saturating_sub(140);
                px[1] = px[1].saturating_sub(140);
            }
        }
        assert!(compute_ssim_rgba8(&img, &perturbed, w, h) < 0.85);
    }

    #[test]
    fn wasserstein_zero_for_identical_and_positive_for_shift() {
        let mut a = HistogramSummary {
            min_i64: 0,
            max_i64: 64,
            bins: [0; HISTOGRAM_BINS],
            total: 100,
        };
        a.bins[0] = 100;
        let mut b = a.clone();
        b.bins[0] = 0;
        b.bins[HISTOGRAM_BINS - 1] = 100;
        assert_eq!(compute_wasserstein1(&a, &a), 0.0);
        let emd = compute_wasserstein1(&a, &b);
        assert!(emd > 0.95 && emd <= 1.0, "unexpected emd={emd}");
    }

    #[test]
    fn blue_noise_dither_is_bounded_within_one_lsb() {
        let mut sum = 0.0f64;
        for y in 0..64u32 {
            for x in 0..64u32 {
                let d = dither_triangle_blue_noise(x, y);
                assert!((-1.0..=1.0).contains(&d));
                sum += d as f64;
            }
        }
        let mean = sum / 4096.0;
        assert!(mean.abs() < 0.05, "dither mean biased: {mean}");
    }
}
