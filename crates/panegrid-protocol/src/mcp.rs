//! Model Context Protocol (MCP) JSON-RPC 2.0 handler serving compact `<= 4 KiB`
//! algebraic viewport summaries over stdio or WebSocket without row dumps or screenshots.

use panegrid_core::{
    DwU32, HistogramSummary, RebasedChunk, compute_baseline_histogram, compute_cross_filter,
    compute_m4_oracle, compute_viewport_metrics,
};
use serde_json::{Value, json};

use crate::codec::{MAX_VIEWPORT_SUMMARY_BYTES, ViewportSummary, encode_pgvp_json};

/// Stateful session backing an MCP viewport server.
pub struct McpEngineState {
    pub chunk: RebasedChunk,
    pub baseline: HistogramSummary,
    pub x_min_ns: i64,
    pub x_max_ns: i64,
    pub y_min_filter: Option<i64>,
    pub y_max_filter: Option<i64>,
    pub category_mask: u32,
    pub width_px: u32,
    pub height_px: u32,
    pub seq_id: u64,
}

impl McpEngineState {
    pub fn new(chunk: RebasedChunk, width_px: u32, height_px: u32) -> Self {
        let baseline = compute_baseline_histogram(&chunk);
        let x_min_ns = chunk.meta.x_min_i64;
        let x_max_ns = chunk.meta.x_max_i64;
        Self {
            chunk,
            baseline,
            x_min_ns,
            x_max_ns,
            y_min_filter: None,
            y_max_filter: None,
            category_mask: u32::MAX,
            width_px,
            height_px,
            seq_id: 1,
        }
    }

    pub fn summary(&mut self, max_outliers: usize) -> ViewportSummary {
        let x_min_dw = DwU32::from_abs(
            self.x_min_ns
                .clamp(self.chunk.meta.x_min_i64, self.chunk.meta.x_max_i64),
            self.chunk.meta.x_origin_i64,
        )
        .unwrap_or(DwU32::ZERO);
        let x_max_dw = DwU32::from_abs(
            self.x_max_ns
                .clamp(self.chunk.meta.x_min_i64, self.chunk.meta.x_max_i64),
            self.chunk.meta.x_origin_i64,
        )
        .unwrap_or(DwU32::ZERO);
        let y_min_dw = self.y_min_filter.and_then(|v| {
            DwU32::from_abs(
                v.clamp(self.chunk.meta.y_min_i64, self.chunk.meta.y_max_i64),
                self.chunk.meta.y_origin_i64,
            )
            .ok()
        });
        let y_max_dw = self.y_max_filter.and_then(|v| {
            DwU32::from_abs(
                v.clamp(self.chunk.meta.y_min_i64, self.chunk.meta.y_max_i64),
                self.chunk.meta.y_origin_i64,
            )
            .ok()
        });

        let mask = compute_cross_filter(
            &self.chunk,
            x_min_dw,
            x_max_dw,
            y_min_dw,
            y_max_dw,
            self.category_mask,
        );
        let m4 = compute_m4_oracle(&self.chunk, &mask, x_min_dw, x_max_dw, self.width_px);
        let metrics = compute_viewport_metrics(
            &self.chunk,
            &mask,
            &m4,
            &self.baseline,
            x_min_dw,
            x_max_dw,
            y_min_dw,
            y_max_dw,
            self.category_mask,
            max_outliers,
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
        summary
    }
}

/// Returns the MCP tool manifest exposed by `panegrid`.
pub fn mcp_tool_definitions() -> Value {
    json!([
        {
            "name": "inspect_schema",
            "description": "Return the active Arrow schema contract, row count, exact chunk origins, and bounds.",
            "inputSchema": { "type": "object", "properties": {} }
        },
        {
            "name": "set_viewport",
            "description": "Set exact 64-bit nanosecond viewport bounds and pixel dimensions, returning a <= 4 KiB algebraic summary.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "x_min_ns": { "type": "integer" },
                    "x_max_ns": { "type": "integer" },
                    "width_px": { "type": "integer", "minimum": 1 },
                    "height_px": { "type": "integer", "minimum": 1 }
                }
            }
        },
        {
            "name": "apply_cross_filter",
            "description": "Apply linked value range and category bitmask cross-filters, returning a <= 4 KiB summary with attribution deltas.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "y_min": { "type": ["integer", "null"] },
                    "y_max": { "type": ["integer", "null"] },
                    "category_mask": { "type": "integer" }
                }
            }
        },
        {
            "name": "get_viewport_summary",
            "description": "Return the bounded <= 4 KiB PGVP algebraic summary (exact quantiles, histogram, Wasserstein-1 shift, M4 witnesses, cross-filter deltas).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "max_outliers": { "type": "integer", "minimum": 1, "maximum": 64 }
                }
            }
        },
        {
            "name": "list_outlier_witnesses",
            "description": "Return exact M4 flash-spike and extreme witness rows within the 4 KiB protocol budget.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "limit": { "type": "integer", "minimum": 1, "maximum": 64 }
                }
            }
        }
    ])
}

fn tool_text_response(id: Value, text: String, is_error: bool) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": {
            "content": [{ "type": "text", "text": text }],
            "isError": is_error
        }
    })
}

/// Processes a single JSON-RPC 2.0 MCP message and returns an optional response
/// (`None` for notifications such as `notifications/initialized`).
pub fn handle_mcp_request(state: &mut McpEngineState, msg: &Value) -> Option<Value> {
    let method = msg.get("method").and_then(Value::as_str).unwrap_or("");
    let id = msg.get("id").cloned();

    if method == "notifications/initialized" || id.is_none() {
        return None;
    }
    let id = id.unwrap();

    match method {
        "initialize" => Some(json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {
                "protocolVersion": "2025-03-26",
                "capabilities": { "tools": {} },
                "serverInfo": {
                    "name": "panegrid-mcp",
                    "version": env!("CARGO_PKG_VERSION")
                }
            }
        })),
        "ping" => Some(json!({ "jsonrpc": "2.0", "id": id, "result": {} })),
        "tools/list" => Some(json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": { "tools": mcp_tool_definitions() }
        })),
        "tools/call" => {
            let params = msg.get("params").cloned().unwrap_or(Value::Null);
            let name = params.get("name").and_then(Value::as_str).unwrap_or("");
            let args = params
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| json!({}));
            match name {
                "inspect_schema" => {
                    let meta = serde_json::to_string(&state.chunk.meta).unwrap_or_default();
                    Some(tool_text_response(id, meta, false))
                }
                "set_viewport" => {
                    if let Some(v) = args.get("x_min_ns").and_then(Value::as_i64) {
                        state.x_min_ns = v;
                    }
                    if let Some(v) = args.get("x_max_ns").and_then(Value::as_i64) {
                        state.x_max_ns = v;
                    }
                    if let Some(v) = args.get("width_px").and_then(Value::as_u64) {
                        state.width_px = (v as u32).clamp(1, 16_384);
                    }
                    if let Some(v) = args.get("height_px").and_then(Value::as_u64) {
                        state.height_px = (v as u32).clamp(1, 16_384);
                    }
                    let summary = state.summary(12);
                    match encode_pgvp_json(&summary) {
                        Ok(text) => Some(tool_text_response(id, text, false)),
                        Err(e) => Some(tool_text_response(id, e.to_string(), true)),
                    }
                }
                "apply_cross_filter" => {
                    if let Some(v) = args.get("y_min") {
                        state.y_min_filter = v.as_i64();
                    }
                    if let Some(v) = args.get("y_max") {
                        state.y_max_filter = v.as_i64();
                    }
                    if let Some(v) = args.get("category_mask").and_then(Value::as_u64) {
                        state.category_mask = v as u32;
                    }
                    let summary = state.summary(12);
                    match encode_pgvp_json(&summary) {
                        Ok(text) => Some(tool_text_response(id, text, false)),
                        Err(e) => Some(tool_text_response(id, e.to_string(), true)),
                    }
                }
                "get_viewport_summary" => {
                    let max_outliers = args
                        .get("max_outliers")
                        .and_then(Value::as_u64)
                        .unwrap_or(12) as usize;
                    let summary = state.summary(max_outliers.clamp(1, 64));
                    match encode_pgvp_json(&summary) {
                        Ok(text) => Some(tool_text_response(id, text, false)),
                        Err(e) => Some(tool_text_response(id, e.to_string(), true)),
                    }
                }
                "list_outlier_witnesses" => {
                    let limit = args.get("limit").and_then(Value::as_u64).unwrap_or(12) as usize;
                    let summary = state.summary(limit.clamp(1, 64));
                    let text = serde_json::to_string(&summary.outliers).unwrap_or_default();
                    let bounded = if text.len() <= MAX_VIEWPORT_SUMMARY_BYTES {
                        text
                    } else {
                        encode_pgvp_json(&summary).unwrap_or_default()
                    };
                    Some(tool_text_response(id, bounded, false))
                }
                other => Some(tool_text_response(
                    id,
                    format!("unknown tool: {other}"),
                    true,
                )),
            }
        }
        other => Some(json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": {
                "code": -32601,
                "message": format!("method not found: {other}")
            }
        })),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use panegrid_core::{generate_chronicle_fixture, ingest_record_batches};

    #[test]
    fn mcp_lifecycle_and_4kib_summary_tool() {
        let batch = generate_chronicle_fixture(512, 123, Some(200), 90_000_000_000).unwrap();
        let chunk = ingest_record_batches(batch.schema().as_ref(), &[batch]).unwrap();
        let mut state = McpEngineState::new(chunk, 320, 180);

        let init = handle_mcp_request(
            &mut state,
            &json!({"jsonrpc":"2.0","id":1,"method":"initialize"}),
        )
        .unwrap();
        assert_eq!(init["result"]["serverInfo"]["name"], "panegrid-mcp");

        assert!(
            handle_mcp_request(
                &mut state,
                &json!({"jsonrpc":"2.0","method":"notifications/initialized"})
            )
            .is_none()
        );

        let tools = handle_mcp_request(
            &mut state,
            &json!({"jsonrpc":"2.0","id":2,"method":"tools/list"}),
        )
        .unwrap();
        assert_eq!(tools["result"]["tools"].as_array().unwrap().len(), 5);

        let summary_resp = handle_mcp_request(
            &mut state,
            &json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": { "name": "get_viewport_summary", "arguments": { "max_outliers": 16 } }
            }),
        )
        .unwrap();
        let text = summary_resp["result"]["content"][0]["text"]
            .as_str()
            .unwrap();
        assert!(text.len() <= MAX_VIEWPORT_SUMMARY_BYTES);
        let parsed: ViewportSummary = serde_json::from_str(text).unwrap();
        assert!(parsed.outliers.iter().any(|w| w.row_idx == 200));
    }
}
