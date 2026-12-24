//! End-to-end integration tests for the `panegrid` CLI binary covering
//! Arrow IPC fixture/inspect, bounded <= 4 KiB PGVP summaries (JSON + binary),
//! stdio MCP JSON-RPC 2.0 roundtrip, and headless rendering across all modes.

use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener as StdTcpListener;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use futures_util::{SinkExt, StreamExt};
use panegrid_protocol::{MAX_VIEWPORT_SUMMARY_BYTES, PGVP_MAGIC, decode_pgvp_binary};
use serde_json::{Value, json};
use tokio_tungstenite::connect_async;
use tokio_tungstenite::tungstenite::Message;

struct ChildGuard(Child);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

const BIN: &str = env!("CARGO_BIN_EXE_panegrid");
const PNG_MAGIC: &[u8; 8] = b"\x89PNG\r\n\x1a\n";

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("panegrid_cli_{label}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn cli_fixture_inspect_and_bounded_summary() {
    let tmp = TempDir::new("summary");
    let arrow_path = tmp.path("chronicle.arrow");
    let bin_path = tmp.path("summary.pgvp");

    let fix = Command::new(BIN)
        .args([
            "fixture",
            "--schema",
            "chronicle.twin_path.v1",
            "--rows",
            "256",
            "--seed",
            "42",
            "--out",
            arrow_path.to_str().unwrap(),
        ])
        .output()
        .expect("run panegrid fixture");
    assert!(
        fix.status.success(),
        "fixture failed: {}",
        String::from_utf8_lossy(&fix.stderr)
    );

    let insp = Command::new(BIN)
        .args(["inspect", "--input", arrow_path.to_str().unwrap()])
        .output()
        .expect("run panegrid inspect");
    assert!(
        insp.status.success(),
        "inspect failed: {}",
        String::from_utf8_lossy(&insp.stderr)
    );
    let meta: Value = serde_json::from_slice(&insp.stdout).expect("parse inspect JSON");
    assert_eq!(meta["schema"], "ChronicleTwinPathV1");
    assert_eq!(meta["row_count"], 256);

    let sum_json = Command::new(BIN)
        .args(["summary", "--input", arrow_path.to_str().unwrap()])
        .output()
        .expect("run panegrid summary json");
    assert!(
        sum_json.status.success(),
        "summary json failed: {}",
        String::from_utf8_lossy(&sum_json.stderr)
    );
    let trimmed = String::from_utf8(sum_json.stdout).expect("utf8 summary");
    let json_bytes = trimmed.trim().as_bytes();
    assert!(
        json_bytes.len() <= MAX_VIEWPORT_SUMMARY_BYTES,
        "summary JSON exceeded 4096 bytes: {}",
        json_bytes.len()
    );
    let parsed: Value = serde_json::from_slice(json_bytes).expect("parse summary JSON");
    assert_eq!(parsed["schema"], "chronicle.twin_path.v1");
    assert_eq!(parsed["visible_rows"], 256);

    let sum_bin = Command::new(BIN)
        .args([
            "summary",
            "--input",
            arrow_path.to_str().unwrap(),
            "--binary-out",
            bin_path.to_str().unwrap(),
        ])
        .output()
        .expect("run panegrid summary binary");
    assert!(
        sum_bin.status.success(),
        "summary binary failed: {}",
        String::from_utf8_lossy(&sum_bin.stderr)
    );
    let raw = fs::read(&bin_path).expect("read pgvp file");
    assert!(raw.len() <= MAX_VIEWPORT_SUMMARY_BYTES);
    assert_eq!(&raw[..4], &PGVP_MAGIC);
    let decoded = decode_pgvp_binary(&raw).expect("decode PGVP binary");
    assert_eq!(decoded.schema, "chronicle.twin_path.v1");
    assert_eq!(decoded.total_rows, 256);
    assert_eq!(decoded.visible_rows, 256);
}

#[test]
fn cli_mcp_stdio_roundtrip() {
    let mut child = Command::new(BIN)
        .args(["mcp", "--schema", "chronicle.twin_path.v1", "--rows", "256"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn panegrid mcp");

    {
        let mut stdin = child.stdin.take().expect("open stdin");
        let reqs = [
            json!({"jsonrpc": "2.0", "id": 1, "method": "initialize"}),
            json!({"jsonrpc": "2.0", "method": "notifications/initialized"}),
            json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "get_viewport_summary",
                    "arguments": { "max_outliers": 12 }
                }
            }),
        ];
        for req in reqs {
            writeln!(stdin, "{req}").expect("write mcp line");
        }
        stdin.flush().expect("flush stdin");
    }

    let stdout = child.stdout.take().expect("open stdout");
    let lines: Vec<String> = BufReader::new(stdout)
        .lines()
        .map(|l| l.expect("read stdout line"))
        .collect();
    let status = child.wait().expect("wait mcp child");
    assert!(status.success(), "panegrid mcp exited with {status}");
    assert_eq!(lines.len(), 2, "expected 2 MCP responses, got: {lines:?}");

    let init_resp: Value = serde_json::from_str(&lines[0]).expect("parse init response");
    assert_eq!(init_resp["id"], 1);
    assert_eq!(init_resp["result"]["serverInfo"]["name"], "panegrid-mcp");

    let summary_resp: Value = serde_json::from_str(&lines[1]).expect("parse summary response");
    assert_eq!(summary_resp["id"], 2);
    let text = summary_resp["result"]["content"][0]["text"]
        .as_str()
        .expect("summary text field");
    assert!(
        text.len() <= MAX_VIEWPORT_SUMMARY_BYTES,
        "MCP summary exceeded 4096 bytes: {}",
        text.len()
    );
    let parsed: Value = serde_json::from_str(text).expect("parse MCP summary payload");
    assert_eq!(parsed["visible_rows"], 256);
}

#[test]
fn cli_render_all_modes_png() {
    let tmp = TempDir::new("render");
    let chron_path = tmp.path("chronicle.arrow");
    let dag_path = tmp.path("dag.arrow");

    for (schema, rows, out) in [
        ("chronicle.twin_path.v1", "256", &chron_path),
        ("backsplice.causal_dag.v1", "64", &dag_path),
    ] {
        let fix = Command::new(BIN)
            .args([
                "fixture",
                "--schema",
                schema,
                "--rows",
                rows,
                "--seed",
                "42",
                "--out",
                out.to_str().unwrap(),
            ])
            .output()
            .expect("generate render fixture");
        assert!(
            fix.status.success(),
            "fixture {schema} failed: {}",
            String::from_utf8_lossy(&fix.stderr)
        );
    }

    for (input, mode, png_name) in [
        (&chron_path, "m4", "m4.png"),
        (&chron_path, "heatmap", "heatmap.png"),
        (&dag_path, "dag", "dag.png"),
    ] {
        let out_png = tmp.path(png_name);
        let res = Command::new(BIN)
            .args([
                "render",
                "--input",
                input.to_str().unwrap(),
                "--out",
                out_png.to_str().unwrap(),
                "--mode",
                mode,
                "--width",
                "320",
                "--height",
                "180",
            ])
            .output()
            .expect("run panegrid render");
        assert!(
            res.status.success(),
            "render --mode {mode} failed: {}",
            String::from_utf8_lossy(&res.stderr)
        );
        let bytes = fs::read(&out_png).expect("read rendered PNG");
        assert!(
            bytes.len() > 200,
            "PNG for mode {mode} unexpectedly small: {} bytes",
            bytes.len()
        );
        assert_eq!(&bytes[..8], PNG_MAGIC, "invalid PNG header for mode {mode}");
    }
}

#[test]
fn cli_ws_live_mcp_roundtrip() {
    let listener = StdTcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    let addr = listener.local_addr().expect("local addr");
    drop(listener);
    let bind = addr.to_string();

    let child = Command::new(BIN)
        .args([
            "ws",
            "--bind",
            &bind,
            "--schema",
            "chronicle.twin_path.v1",
            "--rows",
            "256",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn panegrid ws");
    let _guard = ChildGuard(child);

    let url = format!("ws://{bind}");
    let rt = tokio::runtime::Runtime::new().expect("tokio runtime");
    rt.block_on(async move {
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut ws = loop {
            match connect_async(&url).await {
                Ok((stream, _)) => break stream,
                Err(_) if Instant::now() < deadline => {
                    tokio::time::sleep(Duration::from_millis(50)).await;
                }
                Err(e) => panic!("failed to connect to panegrid ws at {url}: {e}"),
            }
        };

        let first = ws
            .next()
            .await
            .expect("initial ws frame")
            .expect("ws frame ok");
        let Message::Text(init_txt) = first else {
            panic!("expected initial text frame");
        };
        assert!(init_txt.len() <= MAX_VIEWPORT_SUMMARY_BYTES);
        let init_val: Value = serde_json::from_str(&init_txt).expect("parse init json");
        assert_eq!(init_val["visible_rows"], 256);

        let req = json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {
                "name": "apply_cross_filter",
                "arguments": { "category_mask": 1 }
            }
        });
        ws.send(Message::Text(req.to_string().into()))
            .await
            .expect("send ws request");

        let reply = ws
            .next()
            .await
            .expect("ws reply frame")
            .expect("ws reply ok");
        let Message::Text(reply_txt) = reply else {
            panic!("expected text reply frame");
        };
        let reply_val: Value = serde_json::from_str(&reply_txt).expect("parse reply json");
        assert_eq!(reply_val["id"], 7);
        let text = reply_val["result"]["content"][0]["text"]
            .as_str()
            .expect("reply summary text");
        assert!(text.len() <= MAX_VIEWPORT_SUMMARY_BYTES);
        let filtered: Value = serde_json::from_str(text).expect("parse filtered summary");
        assert_eq!(filtered["visible_rows"], 64);

        let _ = ws.close(None).await;
    });
}
