//! End-to-end GPU invariant tests verifying INV-02, INV-03, INV-04, and INV-05
//! on the active wgpu hardware/software adapter.

use panegrid_core::{
    AppLifecycleState, CrossFilterMask, DwU32, PixelFormat, PresentationSurface, RebasedChunk,
    SurfaceConfig, SurfaceError, compute_baseline_histogram, compute_cross_filter,
    compute_dag_layout, compute_m4_oracle, compute_ssim_rgba8, compute_viewport_metrics,
    dw_pixel_col, generate_backsplice_fixture, generate_chronicle_fixture, ingest_record_batches,
};
use panegrid_gpu::{GpuEngine, HeadlessTextureSurface, render_m4_cpu_reference};
use panegrid_protocol::{MAX_VIEWPORT_SUMMARY_BYTES, ViewportSummary, encode_pgvp_binary};

#[test]
fn inv02_dw_shader_matches_cpu_oracle_on_24h_nanosecond_and_carry_boundaries() {
    let origin_ns: i64 = 1_797_945_600_000_000_000;
    let base_24h = origin_ns + 86_400_000_000_000;
    let xs = vec![
        origin_ns,
        origin_ns + (1i64 << 32) - 1,
        origin_ns + (1i64 << 32),
        origin_ns + (1i64 << 32) + 1,
        base_24h,
        base_24h + 1,
        base_24h + 2,
        base_24h + 3,
        base_24h + 9,
    ];
    let ys = vec![
        185_000_000_000i64,
        185_000_000_000 + (1i64 << 32) - 1,
        185_000_000_000 + (1i64 << 32),
        185_000_000_000 + (1i64 << 32) + 1,
        185_000_000_001,
        185_000_000_002,
        185_999_999_999,
        185_000_000_000,
        185_000_000_005,
    ];
    let cats = vec![0u32, 1, 2, 3, 0, 1, 2, 3, 0];
    let chunk = RebasedChunk::from_raw_series(&xs, &ys, &cats, 1_000_000_000).unwrap();

    let engine = GpuEngine::new_headless().expect("headless wgpu adapter required");
    let resident = engine.upload_chunk(&chunk);

    // Zoom into a 10-ns window 24 hours past chunk origin.
    let zoom_min = DwU32::from_abs(base_24h, chunk.meta.x_origin_i64).unwrap();
    let zoom_max = DwU32::from_abs(base_24h + 10, chunk.meta.x_origin_i64).unwrap();
    let (gpu_m4, _, report) = engine
        .run_cross_filter_and_m4(&resident, zoom_min, zoom_max, None, None, u32::MAX, 10)
        .unwrap();
    let cpu_mask = compute_cross_filter(&chunk, zoom_min, zoom_max, None, None, u32::MAX);
    let cpu_m4 = compute_m4_oracle(&chunk, &cpu_mask, zoom_min, zoom_max, 10);

    assert_eq!(report.visible_count, cpu_mask.visible_rows);
    assert_eq!(gpu_m4, cpu_m4.buckets);
    // Exact 1-ns spike at offset +2ns must land in pixel column 2.
    assert_eq!(gpu_m4[2].count, 1);
    assert_eq!(
        gpu_m4[2].max_val.to_abs(chunk.meta.y_origin_i64),
        185_999_999_999
    );
}

#[test]
fn inv03_m4_unsorted_matches_cpu_oracle_bit_for_bit() {
    let n = 4096usize;
    let mut xs = Vec::with_capacity(n);
    let mut ys = Vec::with_capacity(n);
    let mut cats = Vec::with_capacity(n);
    let mut state = 0xDEAD_BEEF_CAFE_BABEu64;
    for i in 0..n {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        xs.push((state % 1_000_000) as i64);
        ys.push(((state >> 12) % 100_000) as i64 - 50_000);
        cats.push((i % 4) as u32);
    }
    let chunk = RebasedChunk::from_raw_series(&xs, &ys, &cats, 1).unwrap();
    assert!(!chunk.meta.x_sorted);

    let engine = GpuEngine::new_headless().unwrap();
    let resident = engine.upload_chunk(&chunk);
    let (xmin, xmax) = chunk.x_bounds_dw();
    let (gpu_m4, _, report) = engine
        .run_cross_filter_and_m4(&resident, xmin, xmax, None, None, 0b1011, 128)
        .unwrap();
    assert!(!report.used_sorted_m4);
    let cpu_mask = compute_cross_filter(&chunk, xmin, xmax, None, None, 0b1011);
    let cpu_m4 = compute_m4_oracle(&chunk, &cpu_mask, xmin, xmax, 128);
    assert_eq!(report.visible_count, cpu_mask.visible_rows);
    assert_eq!(gpu_m4, cpu_m4.buckets);
}

#[test]
fn inv03_inv04_10m_point_flash_spike_ssim_and_lifecycle_guard() {
    let n = 10_000_000usize;
    let spike_idx = 4_321_987usize;
    let width = 1280u32;
    let height = 360u32;
    let origin_ns = 1_797_945_600_000_000_000i64;
    let y_origin = 100_000_000_000i64;
    let spike_val = 250_000_000_000i64;

    let mut x_dw = Vec::with_capacity(n);
    let mut y_dw = Vec::with_capacity(n);
    let mut category = Vec::with_capacity(n);
    let flags = vec![0u32; n];
    for i in 0..n {
        x_dw.push(DwU32::from_delta_i64((i as i64) * 100));
        let y_delta = if i == spike_idx {
            spike_val - y_origin
        } else {
            50_000_000_000i64 + (((i * 37) % 10_000) as i64) * 1_000_000
        };
        y_dw.push(DwU32::from_delta_i64(y_delta));
        category.push((i & 3) as u32);
    }
    let chunk = RebasedChunk {
        meta: panegrid_core::ChunkMetadata {
            schema: panegrid_core::SchemaKind::GenericTsV1,
            row_count: n as u32,
            x_origin_i64: origin_ns,
            y_origin_i64: y_origin,
            x_min_i64: origin_ns,
            x_max_i64: origin_ns + ((n - 1) as i64) * 100,
            y_min_i64: y_origin + 50_000_000_000,
            y_max_i64: spike_val,
            y_scale_i64: 1_000_000_000,
            x_label: "ts_ns".into(),
            y_label: "mid_px_1e9".into(),
            x_sorted: true,
            category_count: 4,
        },
        x_dw,
        y_dw,
        category,
        flags,
        columns: Default::default(),
    };

    let engine = GpuEngine::new_headless().unwrap();
    let resident = engine.upload_chunk(&chunk);
    let (xmin, xmax) = chunk.x_bounds_dw();
    let (ymin, ymax) = chunk.y_bounds_dw();

    // Warmup dispatch before measuring latency.
    let _ = engine
        .run_cross_filter_and_m4(&resident, xmin, xmax, None, None, u32::MAX, width)
        .unwrap();
    let (gpu_m4, m4_buf, report) = engine
        .run_cross_filter_and_m4(&resident, xmin, xmax, None, None, u32::MAX, width)
        .unwrap();

    eprintln!(
        "10M GPU report: adapter={} backend={} wall_ms={:.3} gpu_compute_ms={:?} visible={}",
        report.adapter_name,
        report.backend,
        report.wall_ms,
        report.gpu_compute_ms,
        report.visible_count
    );

    assert_eq!(report.visible_count, n as u32);
    let spike_col = dw_pixel_col(chunk.x_dw[spike_idx], xmin, xmax, width).unwrap();
    let sb = gpu_m4[spike_col as usize];
    assert_eq!(sb.max_idx, spike_idx as u32);
    assert_eq!(sb.max_val.to_abs(chunk.meta.y_origin_i64), spike_val);

    // Render onto HeadlessTextureSurface (Rgba8UnormSrgb) and compare SSIM vs CPU reference.
    let cfg = SurfaceConfig {
        width,
        height,
        format: PixelFormat::Rgba8UnormSrgb,
        oled_dither_enabled: true,
        explicit_present: true,
    };
    let mut surface =
        HeadlessTextureSurface::new(engine.device.clone(), engine.queue.clone(), cfg).unwrap();
    engine
        .render_m4_to_surface(&mut surface, &m4_buf, ymin, ymax)
        .unwrap();
    assert_eq!(surface.presented_frames(), 1);
    let gpu_rgba = surface.readback_rgba8().unwrap();
    let ref_rgba = render_m4_cpu_reference(&gpu_m4, width, height, ymin, ymax, true);
    let ssim = compute_ssim_rgba8(&gpu_rgba, &ref_rgba, width, height);
    eprintln!("10M headless SSIM={ssim:.6}");
    assert!(ssim >= 0.995, "SSIM below 0.995 threshold: {ssim}");

    // Confirm the 1-sample flash-spike pixel at (spike_col, y=0) is visually bright red/hot.
    let top_off = (spike_col as usize) * 4;
    assert!(
        gpu_rgba[top_off] > 200,
        "1-pixel flash spike vanished at col={spike_col}, rgba={:?}",
        &gpu_rgba[top_off..top_off + 4]
    );

    // Verify Rgba16Float + blue-noise dithering target renders cleanly.
    let mut hdr_surface = HeadlessTextureSurface::new(
        engine.device.clone(),
        engine.queue.clone(),
        SurfaceConfig {
            width: 320,
            height: 180,
            format: PixelFormat::Rgba16Float,
            oled_dither_enabled: true,
            explicit_present: true,
        },
    )
    .unwrap();
    engine
        .render_m4_to_surface(&mut hdr_surface, &m4_buf, ymin, ymax)
        .unwrap();
    let hdr_rgba = hdr_surface.readback_rgba8().unwrap();
    assert_eq!(hdr_rgba.len(), 320 * 180 * 4);

    // Verify AppState background pause guard blocks frame acquisition.
    surface.set_lifecycle_state(AppLifecycleState::Background);
    assert!(matches!(
        surface.acquire_frame(),
        Err(SurfaceError::Paused(AppLifecycleState::Background))
    ));
}

#[test]
fn inv05_gpu_hist_quantiles_l3_heatmap_and_dag_render() {
    let batch = generate_chronicle_fixture(2048, 314, Some(777), 30_000_000_000).unwrap();
    let chunk = ingest_record_batches(batch.schema().as_ref(), &[batch]).unwrap();
    let engine = GpuEngine::new_headless().unwrap();
    let resident = engine.upload_chunk(&chunk);
    let (xmin, xmax) = chunk.x_bounds_dw();
    let (ymin, ymax) = chunk.y_bounds_dw();

    let (gpu_m4, _, report) = engine
        .run_cross_filter_and_m4(&resident, xmin, xmax, None, None, 0b0101, 256)
        .unwrap();
    let cpu_mask = compute_cross_filter(&chunk, xmin, xmax, None, None, 0b0101);
    let cpu_m4 = compute_m4_oracle(&chunk, &cpu_mask, xmin, xmax, 256);
    assert_eq!(gpu_m4, cpu_m4.buckets);

    let gpu_hist = engine.run_gpu_histogram(&resident, ymin, ymax).unwrap();
    let gpu_quants = engine
        .run_gpu_exact_quantiles(&resident, report.visible_count)
        .unwrap();
    let baseline = compute_baseline_histogram(&chunk);
    let metrics = compute_viewport_metrics(
        &chunk, &cpu_mask, &cpu_m4, &baseline, xmin, xmax, None, None, 0b0101, 12,
    );
    assert_eq!(gpu_hist.iter().sum::<u32>(), cpu_mask.visible_rows);
    assert_eq!(gpu_hist, metrics.histogram.bins);

    let expected_q = [
        metrics.quantiles.p01_i64,
        metrics.quantiles.p05_i64,
        metrics.quantiles.p25_i64,
        metrics.quantiles.p50_i64,
        metrics.quantiles.p75_i64,
        metrics.quantiles.p95_i64,
        metrics.quantiles.p99_i64,
    ];
    let got_q: Vec<i64> = gpu_quants
        .iter()
        .map(|d| d.to_abs(chunk.meta.y_origin_i64))
        .collect();
    assert_eq!(got_q.as_slice(), &expected_q);

    // Confirm PGVP summary stays strictly <= 4096 bytes.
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
    let pgvp = encode_pgvp_binary(&summary).unwrap();
    assert!(pgvp.len() <= MAX_VIEWPORT_SUMMARY_BYTES);

    // Render L3 depth heatmap.
    let mut hm_surface = HeadlessTextureSurface::new(
        engine.device.clone(),
        engine.queue.clone(),
        SurfaceConfig {
            width: 320,
            height: 180,
            format: PixelFormat::Rgba8UnormSrgb,
            oled_dither_enabled: true,
            explicit_present: true,
        },
    )
    .unwrap();
    let max_d = engine
        .render_l3_heatmap_to_surface(&mut hm_surface, &resident, xmin, xmax, ymin, ymax)
        .unwrap();
    assert!(max_d > 0);
    let hm_rgba = hm_surface.readback_rgba8().unwrap();
    assert!(
        hm_rgba
            .as_chunks::<4>()
            .0
            .iter()
            .any(|px| px[1] > 80 || px[0] > 80)
    );

    // Render backsplice causal DAG.
    let dag_batch = generate_backsplice_fixture(64, 42).unwrap();
    let dag_chunk = ingest_record_batches(dag_batch.schema().as_ref(), &[dag_batch]).unwrap();
    let boxes = compute_dag_layout(&dag_chunk);
    let mut dag_surface = HeadlessTextureSurface::new(
        engine.device.clone(),
        engine.queue.clone(),
        SurfaceConfig {
            width: 320,
            height: 180,
            format: PixelFormat::Rgba8UnormSrgb,
            oled_dither_enabled: false,
            explicit_present: true,
        },
    )
    .unwrap();
    engine
        .render_dag_to_surface(&mut dag_surface, &boxes)
        .unwrap();
    let dag_rgba = dag_surface.readback_rgba8().unwrap();
    // Root divergence box should draw red pixels.
    assert!(
        dag_rgba
            .as_chunks::<4>()
            .0
            .iter()
            .any(|px| px[0] > 200 && px[1] < 100)
    );

    let _ = CrossFilterMask::all_visible(1);
}
