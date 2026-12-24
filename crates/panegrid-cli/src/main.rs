//! `panegrid` CLI: inspect Arrow IPC streams, render headless WebGPU PNGs,
//! emit <= 4 KiB PGVP summaries, run reproducible 10M-point GPU benchmarks,
//! serve stdio MCP JSON-RPC 2.0, and stream live WebSocket viewport summaries.

use std::io::{self, BufRead, Write};
use std::path::PathBuf;

use clap::{Parser, Subcommand};
use futures_util::{SinkExt, StreamExt};
use panegrid_core::{
    DwU32, PixelFormat, PresentationSurface, RebasedChunk, SurfaceConfig,
    compute_baseline_histogram, compute_cross_filter, compute_dag_layout, compute_m4_oracle,
    compute_ssim_rgba8, compute_viewport_metrics, encode_arrow_ipc_stream,
    generate_backsplice_fixture, generate_chronicle_fixture, generate_proofmark_fixture,
    generate_trammel_fixture, ingest_arrow_ipc_stream,
};
use panegrid_gpu::{GpuEngine, HeadlessTextureSurface, render_m4_cpu_reference, write_rgba8_png};
use panegrid_protocol::{
    MAX_VIEWPORT_SUMMARY_BYTES, McpEngineState, ViewportSummary, encode_pgvp_binary,
    encode_pgvp_json, handle_mcp_request,
};
use tokio::net::TcpListener;
use tokio_tungstenite::accept_async;
use tokio_tungstenite::tungstenite::Message;

#[derive(Parser)]
#[command(
    name = "panegrid",
    version,
    about = "120 FPS Arrow + portable WGSL visual query engine"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Generate a deterministic Arrow IPC fixture for one of the four cross-repo schemas.
    Fixture {
        #[arg(long, default_value = "chronicle.twin_path.v1")]
        schema: String,
        #[arg(long, default_value_t = 65536)]
        rows: usize,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long)]
        out: PathBuf,
    },
    /// Inspect an Arrow IPC stream's canonical schema, row count, and chunk origins.
    Inspect {
        #[arg(long)]
        input: PathBuf,
    },
    /// Emit a bounded <= 4 KiB algebraic viewport summary as JSON or binary PGVP.
    Summary {
        #[arg(long)]
        input: PathBuf,
        #[arg(long, default_value_t = 1280)]
        width: u32,
        #[arg(long, default_value_t = 720)]
        height: u32,
        #[arg(long, default_value_t = u32::MAX)]
        category_mask: u32,
        #[arg(long)]
        binary_out: Option<PathBuf>,
    },
    /// Render an Arrow IPC stream via portable WGSL onto a headless surface PNG.
    Render {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value = "m4")]
        mode: String,
        #[arg(long, default_value_t = 1280)]
        width: u32,
        #[arg(long, default_value_t = 720)]
        height: u32,
        #[arg(long, default_value_t = true)]
        dither: bool,
    },
    /// Run a reproducible GPU benchmark across 10M points and report measured latency.
    Bench {
        #[arg(long, default_value = "generic.ts.v1")]
        schema: String,
        #[arg(long, default_value_t = 10_000_000)]
        rows: usize,
        #[arg(long, default_value_t = 1280)]
        width: u32,
        #[arg(long, default_value_t = 720)]
        height: u32,
        #[arg(long, default_value_t = 5)]
        iters: usize,
    },
    /// Serve bounded <= 4 KiB MCP JSON-RPC 2.0 viewport tools over stdio.
    Mcp {
        #[arg(long)]
        input: Option<PathBuf>,
        #[arg(long, default_value = "chronicle.twin_path.v1")]
        schema: String,
        #[arg(long, default_value_t = 65536)]
        rows: usize,
    },
    /// Stream bounded <= 4 KiB algebraic viewport summaries over WebSockets.
    Ws {
        #[arg(long, default_value = "127.0.0.1:8787")]
        bind: String,
        #[arg(long)]
        input: Option<PathBuf>,
        #[arg(long, default_value = "chronicle.twin_path.v1")]
        schema: String,
        #[arg(long, default_value_t = 65536)]
        rows: usize,
    },
}

fn load_or_generate(
    input: Option<PathBuf>,
    schema: &str,
    rows: usize,
) -> Result<RebasedChunk, String> {
    if let Some(path) = input {
        let bytes = std::fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
        return ingest_arrow_ipc_stream(&bytes).map_err(|e| e.to_string());
    }
    let batch = match schema {
        "chronicle.twin_path.v1" => {
            generate_chronicle_fixture(rows, 42, Some(rows / 3), 25_000_000_000)
        }
        "proofmark.roofline_cert.v1" => generate_proofmark_fixture(rows, 42),
        "trammel.step_trace.v1" => generate_trammel_fixture(rows, 42),
        "backsplice.causal_dag.v1" => generate_backsplice_fixture(rows, 42),
        other => return Err(format!("unknown schema: {other}")),
    }
    .map_err(|e| e.to_string())?;
    let ipc = encode_arrow_ipc_stream(&[batch]).map_err(|e| e.to_string())?;
    ingest_arrow_ipc_stream(&ipc).map_err(|e| e.to_string())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Fixture {
            schema,
            rows,
            seed,
            out,
        } => {
            let batch = match schema.as_str() {
                "chronicle.twin_path.v1" => {
                    generate_chronicle_fixture(rows, seed, Some(rows / 3), 25_000_000_000)
                }
                "proofmark.roofline_cert.v1" => generate_proofmark_fixture(rows, seed),
                "trammel.step_trace.v1" => generate_trammel_fixture(rows, seed),
                "backsplice.causal_dag.v1" => generate_backsplice_fixture(rows, seed),
                other => return Err(format!("unknown schema: {other}").into()),
            }?;
            let bytes = encode_arrow_ipc_stream(&[batch])?;
            if let Some(parent) = out.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::write(&out, &bytes)?;
            println!(
                "wrote {} bytes ({rows} rows, {schema}) to {}",
                bytes.len(),
                out.display()
            );
        }
        Commands::Inspect { input } => {
            let bytes = std::fs::read(&input)?;
            let chunk = ingest_arrow_ipc_stream(&bytes)?;
            println!("{}", serde_json::to_string_pretty(&chunk.meta)?);
        }
        Commands::Summary {
            input,
            width,
            height,
            category_mask,
            binary_out,
        } => {
            let bytes = std::fs::read(&input)?;
            let chunk = ingest_arrow_ipc_stream(&bytes)?;
            let baseline = compute_baseline_histogram(&chunk);
            let (xmin, xmax) = chunk.x_bounds_dw();
            let mask = compute_cross_filter(&chunk, xmin, xmax, None, None, category_mask);
            let m4 = compute_m4_oracle(&chunk, &mask, xmin, xmax, width);
            let metrics = compute_viewport_metrics(
                &chunk,
                &mask,
                &m4,
                &baseline,
                xmin,
                xmax,
                None,
                None,
                category_mask,
                12,
            );
            let summary = ViewportSummary::from_metrics(
                chunk.meta.schema,
                1,
                chunk.meta.x_origin_i64,
                chunk.meta.y_origin_i64,
                chunk.meta.y_scale_i64,
                width,
                height,
                true,
                &metrics,
            );
            if let Some(path) = binary_out {
                let bin = encode_pgvp_binary(&summary)?;
                std::fs::write(&path, &bin)?;
                println!(
                    "wrote {} bytes (<= {MAX_VIEWPORT_SUMMARY_BYTES}) to {}",
                    bin.len(),
                    path.display()
                );
            } else {
                let json = encode_pgvp_json(&summary)?;
                println!("{json}");
            }
        }
        Commands::Render {
            input,
            out,
            mode,
            width,
            height,
            dither,
        } => {
            let bytes = std::fs::read(&input)?;
            let chunk = ingest_arrow_ipc_stream(&bytes)?;
            let engine = GpuEngine::new_headless()?;
            let resident = engine.upload_chunk(&chunk);
            let (xmin, xmax) = chunk.x_bounds_dw();
            let (ymin, ymax) = chunk.y_bounds_dw();
            let mut surface = HeadlessTextureSurface::new(
                engine.device.clone(),
                engine.queue.clone(),
                SurfaceConfig {
                    width,
                    height,
                    format: PixelFormat::Rgba8UnormSrgb,
                    oled_dither_enabled: dither,
                    explicit_present: true,
                },
            )?;
            match mode.as_str() {
                "m4" => {
                    let (buckets, m4_buf, report) = engine.run_cross_filter_and_m4(
                        &resident,
                        xmin,
                        xmax,
                        None,
                        None,
                        u32::MAX,
                        width,
                    )?;
                    engine.render_m4_to_surface(&mut surface, &m4_buf, ymin, ymax)?;
                    let rgba = surface.readback_rgba8()?;
                    let ref_rgba =
                        render_m4_cpu_reference(&buckets, width, height, ymin, ymax, dither);
                    let ssim = compute_ssim_rgba8(&rgba, &ref_rgba, width, height);
                    write_rgba8_png(&out, &rgba, width, height)?;
                    println!(
                        "rendered {}x{} m4 via {} ({}) wall_ms={:.3} gpu_compute_ms={:?} ssim={:.6}",
                        width,
                        height,
                        report.adapter_name,
                        report.backend,
                        report.wall_ms,
                        report.gpu_compute_ms,
                        ssim
                    );
                }
                "heatmap" => {
                    let max_d = engine.render_l3_heatmap_to_surface(
                        &mut surface,
                        &resident,
                        xmin,
                        xmax,
                        ymin,
                        ymax,
                    )?;
                    let rgba = surface.readback_rgba8()?;
                    write_rgba8_png(&out, &rgba, width, height)?;
                    println!(
                        "rendered {}x{} l3 heatmap (max_density={max_d})",
                        width, height
                    );
                }
                "dag" => {
                    let boxes = compute_dag_layout(&chunk);
                    engine.render_dag_to_surface(&mut surface, &boxes)?;
                    let rgba = surface.readback_rgba8()?;
                    write_rgba8_png(&out, &rgba, width, height)?;
                    println!("rendered {}x{} dag ({} nodes)", width, height, boxes.len());
                }
                other => return Err(format!("unknown render mode: {other}").into()),
            }
        }
        Commands::Bench {
            schema,
            rows,
            width,
            height,
            iters,
        } => {
            let chunk = if schema == "generic.ts.v1" {
                let origin_ns = 1_797_945_600_000_000_000i64;
                let y_origin = 100_000_000_000i64;
                let spike_idx = rows / 3;
                let mut x_dw = Vec::with_capacity(rows);
                let mut y_dw = Vec::with_capacity(rows);
                let mut category = Vec::with_capacity(rows);
                for i in 0..rows {
                    x_dw.push(DwU32::from_delta_i64((i as i64) * 100));
                    let delta = if i == spike_idx {
                        150_000_000_000i64
                    } else {
                        50_000_000_000i64 + (((i * 37) % 10_000) as i64) * 1_000_000
                    };
                    y_dw.push(DwU32::from_delta_i64(delta));
                    category.push((i & 3) as u32);
                }
                RebasedChunk {
                    meta: panegrid_core::ChunkMetadata {
                        schema: panegrid_core::SchemaKind::GenericTsV1,
                        row_count: rows as u32,
                        x_origin_i64: origin_ns,
                        y_origin_i64: y_origin,
                        x_min_i64: origin_ns,
                        x_max_i64: origin_ns + ((rows - 1) as i64) * 100,
                        y_min_i64: y_origin + 50_000_000_000,
                        y_max_i64: y_origin + 150_000_000_000,
                        y_scale_i64: 1_000_000_000,
                        x_label: "ts_ns".into(),
                        y_label: "mid_px_1e9".into(),
                        x_sorted: true,
                        category_count: 4,
                    },
                    x_dw,
                    y_dw,
                    category,
                    flags: vec![0u32; rows],
                    columns: Default::default(),
                }
            } else {
                load_or_generate(None, &schema, rows)?
            };
            let engine = GpuEngine::new_headless()?;
            let resident = engine.upload_chunk(&chunk);
            let (xmin, xmax) = chunk.x_bounds_dw();
            let (ymin, ymax) = chunk.y_bounds_dw();

            // Warmup pass.
            let _ = engine.run_cross_filter_and_m4(
                &resident,
                xmin,
                xmax,
                None,
                None,
                u32::MAX,
                width,
            )?;

            let mut walls = Vec::with_capacity(iters);
            let mut gpus = Vec::with_capacity(iters);
            let mut last_buf = None;
            let mut last_buckets = Vec::new();
            let mut last_visible = 0u32;
            for _ in 0..iters {
                let (b, buf, report) = engine.run_cross_filter_and_m4(
                    &resident,
                    xmin,
                    xmax,
                    None,
                    None,
                    u32::MAX,
                    width,
                )?;
                walls.push(report.wall_ms);
                if let Some(g) = report.gpu_compute_ms {
                    gpus.push(g);
                }
                last_visible = report.visible_count;
                last_buf = Some(buf);
                last_buckets = b;
            }
            walls.sort_by(f64::total_cmp);
            gpus.sort_by(f64::total_cmp);
            let wall_med = walls[walls.len() / 2];
            let gpu_med = if gpus.is_empty() {
                None
            } else {
                Some(gpus[gpus.len() / 2])
            };

            let t_hist = std::time::Instant::now();
            let _gpu_hist = engine.run_gpu_histogram(&resident, ymin, ymax)?;
            let gpu_hist_wall_ms = t_hist.elapsed().as_secs_f64() * 1000.0;

            let t_quant = std::time::Instant::now();
            let _gpu_q = engine.run_gpu_exact_quantiles(&resident, last_visible)?;
            let gpu_quantile_wall_ms = t_quant.elapsed().as_secs_f64() * 1000.0;

            let mut surface = HeadlessTextureSurface::new(
                engine.device.clone(),
                engine.queue.clone(),
                SurfaceConfig {
                    width,
                    height,
                    format: PixelFormat::Rgba8UnormSrgb,
                    oled_dither_enabled: true,
                    explicit_present: true,
                },
            )?;
            engine.render_m4_to_surface(&mut surface, last_buf.as_ref().unwrap(), ymin, ymax)?;
            let rgba = surface.readback_rgba8()?;
            let ref_rgba = render_m4_cpu_reference(&last_buckets, width, height, ymin, ymax, true);
            let ssim = compute_ssim_rgba8(&rgba, &ref_rgba, width, height);

            // Verify <= 4096 B PGVP summary budget on this schema & viewport.
            let mut summary_json_bytes = 0usize;
            let mut summary_pgvp_binary_bytes = 0usize;
            if rows <= 1_000_000 {
                let baseline = compute_baseline_histogram(&chunk);
                let mask = compute_cross_filter(&chunk, xmin, xmax, None, None, u32::MAX);
                let m4 = compute_m4_oracle(&chunk, &mask, xmin, xmax, width);
                let metrics = compute_viewport_metrics(
                    &chunk,
                    &mask,
                    &m4,
                    &baseline,
                    xmin,
                    xmax,
                    None,
                    None,
                    u32::MAX,
                    12,
                );
                let summary = ViewportSummary::from_metrics(
                    chunk.meta.schema,
                    1,
                    chunk.meta.x_origin_i64,
                    chunk.meta.y_origin_i64,
                    chunk.meta.y_scale_i64,
                    width,
                    height,
                    true,
                    &metrics,
                );
                let json = encode_pgvp_json(&summary)?;
                let bin = encode_pgvp_binary(&summary)?;
                assert!(json.len() <= MAX_VIEWPORT_SUMMARY_BYTES);
                assert!(bin.len() <= MAX_VIEWPORT_SUMMARY_BYTES);
                summary_json_bytes = json.len();
                summary_pgvp_binary_bytes = bin.len();
            }

            let out = serde_json::json!({
                "adapter": engine.adapter_name,
                "backend": engine.backend,
                "schema": chunk.meta.schema.as_str(),
                "rows": rows,
                "width_px": width,
                "height_px": height,
                "iters": iters,
                "wall_median_ms": wall_med,
                "gpu_compute_median_ms": gpu_med,
                "gpu_hist_wall_ms": gpu_hist_wall_ms,
                "gpu_quantile_wall_ms": gpu_quantile_wall_ms,
                "summary_json_bytes": summary_json_bytes,
                "summary_pgvp_binary_bytes": summary_pgvp_binary_bytes,
                "ssim": ssim,
            });
            println!("{}", serde_json::to_string_pretty(&out)?);
        }
        Commands::Mcp {
            input,
            schema,
            rows,
        } => {
            let chunk = load_or_generate(input, &schema, rows)?;
            let mut state = McpEngineState::new(chunk, 1280, 720);
            let stdin = io::stdin();
            let mut stdout = io::stdout();
            for line in stdin.lock().lines() {
                let line = line?;
                if line.trim().is_empty() {
                    continue;
                }
                let msg: serde_json::Value = match serde_json::from_str(&line) {
                    Ok(v) => v,
                    Err(e) => {
                        let err = serde_json::json!({
                            "jsonrpc": "2.0",
                            "id": null,
                            "error": { "code": -32700, "message": format!("parse error: {e}") }
                        });
                        writeln!(stdout, "{err}")?;
                        stdout.flush()?;
                        continue;
                    }
                };
                if let Some(resp) = handle_mcp_request(&mut state, &msg) {
                    writeln!(stdout, "{resp}")?;
                    stdout.flush()?;
                }
            }
        }
        Commands::Ws {
            bind,
            input,
            schema,
            rows,
        } => {
            let chunk = load_or_generate(input, &schema, rows)?;
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(async move {
                let listener = TcpListener::bind(&bind).await?;
                println!("panegrid ws listening on ws://{bind}");
                loop {
                    let (stream, _) = listener.accept().await?;
                    let c = chunk.clone();
                    tokio::spawn(async move {
                        let Ok(ws) = accept_async(stream).await else {
                            return;
                        };
                        let (mut write, mut read) = ws.split();
                        let mut state = McpEngineState::new(c, 1280, 720);
                        let init_json = encode_pgvp_json(&state.summary(12)).unwrap_or_default();
                        let _ = write.send(Message::Text(init_json.into())).await;
                        while let Some(Ok(msg)) = read.next().await {
                            if let Message::Text(txt) = msg
                                && let Ok(val) = serde_json::from_str::<serde_json::Value>(&txt)
                                && let Some(resp) = handle_mcp_request(&mut state, &val)
                            {
                                let _ = write.send(Message::Text(resp.to_string().into())).await;
                            }
                        }
                    });
                }
                #[allow(unreachable_code)]
                Ok::<(), Box<dyn std::error::Error>>(())
            })?;
        }
    }
    Ok(())
}
