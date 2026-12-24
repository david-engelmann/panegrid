import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  type LiveViewportDigest,
  MAX_VIEWPORT_SUMMARY_BYTES,
  type SchemaTag,
  computeNanosecondMicroscope,
  encodeDigestToPgvpBinary,
  generateRebasedDemoChunk,
} from "@panegrid/core";
import { PanegridCanvas, type PanegridViewMode, type RenderBackendStatus } from "@panegrid/react";

const SCHEMAS: Array<{ tag: SchemaTag; label: string; desc: string }> = [
  { tag: "chronicle.twin_path.v1", label: "chronicle.twin_path.v1", desc: "L3 mid-price + flash spike" },
  { tag: "proofmark.roofline_cert.v1", label: "proofmark.roofline_cert.v1", desc: "Certified kernel roofline" },
  { tag: "trammel.step_trace.v1", label: "trammel.step_trace.v1", desc: "DFA mask latency trace" },
  { tag: "backsplice.causal_dag.v1", label: "backsplice.causal_dag.v1", desc: "Cross-FFI rr ticks" },
];

const VIEW_MODES: Array<{ mode: PanegridViewMode; label: string }> = [
  { mode: "m4", label: "M4 Envelope" },
  { mode: "heatmap", label: "L3 Heatmap" },
  { mode: "dag", label: "Causal DAG" },
];

const ROW_PRESETS: Array<{ label: string; count: number }> = [
  { label: "16K", count: 16_384 },
  { label: "65K", count: 65_536 },
  { label: "262K", count: 262_144 },
  { label: "1M", count: 1_000_000 },
];

interface AgentLogEntry {
  step: number;
  method: string;
  detail: string;
  bytes: number;
}

const toHex8 = (v: number) => `0x${(v >>> 0).toString(16).padStart(8, "0")}`;

export const App: React.FC = () => {
  const [schema, setSchema] = useState<SchemaTag>("chronicle.twin_path.v1");
  const [viewMode, setViewMode] = useState<PanegridViewMode>("m4");
  const [rowCount, setRowCount] = useState<number>(65_536);
  const [xMinFrac, setXMinFrac] = useState<number>(0);
  const [xMaxFrac, setXMaxFrac] = useState<number>(1);
  const [categoryMask, setCategoryMask] = useState<number>(0xffffffff);
  const [oledDither, setOledDither] = useState<boolean>(true);
  const [showMicroscope, setShowMicroscope] = useState<boolean>(true);
  const [copied, setCopied] = useState<boolean>(false);
  const [highlightCol, setHighlightCol] = useState<number | null>(null);
  const [digest, setDigest] = useState<LiveViewportDigest | null>(null);
  const [backend, setBackend] = useState<RenderBackendStatus>("canvas2d-preview");
  const [frameMs, setFrameMs] = useState<number>(0);

  // Interactive 4-step Agent MCP Loop state.
  const [agentRunning, setAgentRunning] = useState<boolean>(false);
  const [agentLog, setAgentLog] = useState<AgentLogEntry[]>([]);
  const agentTimersRef = useRef<number[]>([]);

  // Live local `panegrid ws` WebSocket connector state.
  const [wsUrl, setWsUrl] = useState<string>("ws://127.0.0.1:8787");
  const [wsStatus, setWsStatus] = useState<"disconnected" | "connecting" | "connected" | "error">("disconnected");
  const [wsLastBytes, setWsLastBytes] = useState<number | null>(null);
  const [wsLastLatencyMs, setWsLastLatencyMs] = useState<number | null>(null);
  const [wsLastSummary, setWsLastSummary] = useState<string>("");
  const wsRef = useRef<WebSocket | null>(null);
  const wsSentAtRef = useRef<number>(0);

  const chunk = useMemo(() => generateRebasedDemoChunk(schema, rowCount, 42), [schema, rowCount]);
  const microscope = useMemo(() => computeNanosecondMicroscope(), []);
  const uniqueF32Count = useMemo(
    () => new Set(microscope.map((s) => s.f32CollapsedNs)).size,
    [microscope],
  );
  const uniqueDwCount = useMemo(
    () => new Set(microscope.map((s) => s.exactCol)).size,
    [microscope],
  );

  const clearAgentTimers = useCallback(() => {
    for (const id of agentTimersRef.current) window.clearTimeout(id);
    agentTimersRef.current = [];
  }, []);

  useEffect(() => {
    return () => {
      clearAgentTimers();
      wsRef.current?.close();
    };
  }, [clearAgentTimers]);

  const selectSchema = useCallback(
    (tag: SchemaTag) => {
      clearAgentTimers();
      setAgentRunning(false);
      setSchema(tag);
      setViewMode(tag === "backsplice.causal_dag.v1" ? "dag" : "m4");
      setXMinFrac(0);
      setXMaxFrac(1);
      setCategoryMask(0xffffffff);
      setHighlightCol(null);
    },
    [clearAgentTimers],
  );

  const resetBrush = useCallback(() => {
    setXMinFrac(0);
    setXMaxFrac(1);
    setCategoryMask(0xffffffff);
    setHighlightCol(null);
  }, []);

  const zoomToRow = useCallback(
    (rowIdx: number) => {
      const center = Math.max(0, Math.min(1, rowIdx / Math.max(1, chunk.rowCount)));
      const half = 0.015;
      let lo = center - half;
      let hi = center + half;
      if (lo < 0) {
        lo = 0;
        hi = Math.min(1, half * 2);
      }
      if (hi > 1) {
        hi = 1;
        lo = Math.max(0, 1 - half * 2);
      }
      setXMinFrac(lo);
      setXMaxFrac(hi);
    },
    [chunk.rowCount],
  );

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.key === "1" || e.key === "2" || e.key === "3" || e.key === "4") {
        const entry = SCHEMAS[Number(e.key) - 1];
        if (entry) selectSchema(entry.tag);
      } else if (e.key.toLowerCase() === "r") {
        resetBrush();
      } else if (e.key.toLowerCase() === "m") {
        setShowMicroscope((v) => !v);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [selectSchema, resetBrush]);

  const handleDigest = useCallback(
    (d: LiveViewportDigest, status: RenderBackendStatus, ms: number) => {
      setDigest(d);
      setBackend(status);
      setFrameMs(ms);
    },
    [],
  );

  // Sync brush & cross-filter changes to live local `panegrid ws` server if connected.
  useEffect(() => {
    const ws = wsRef.current;
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    wsSentAtRef.current = performance.now();
    const req = {
      jsonrpc: "2.0",
      id: Date.now(),
      method: "tools/call",
      params: {
        name: "apply_cross_filter",
        arguments: { category_mask: categoryMask >>> 0 },
      },
    };
    ws.send(JSON.stringify(req));
  }, [categoryMask, xMinFrac, xMaxFrac]);

  const toggleWs = () => {
    if (wsStatus === "connected" || wsStatus === "connecting") {
      wsRef.current?.close();
      wsRef.current = null;
      setWsStatus("disconnected");
      return;
    }
    setWsStatus("connecting");
    try {
      const ws = new WebSocket(wsUrl);
      wsRef.current = ws;
      ws.onopen = () => {
        setWsStatus("connected");
      };
      ws.onmessage = (evt) => {
        const text = typeof evt.data === "string" ? evt.data : "";
        const bytes = new TextEncoder().encode(text).length;
        setWsLastBytes(bytes);
        if (wsSentAtRef.current > 0) {
          setWsLastLatencyMs(performance.now() - wsSentAtRef.current);
        }
        setWsLastSummary(text.slice(0, 260));
      };
      ws.onerror = () => {
        setWsStatus("error");
      };
      ws.onclose = () => {
        wsRef.current = null;
        setWsStatus((prev) => (prev === "error" ? "error" : "disconnected"));
      };
    } catch {
      setWsStatus("error");
    }
  };

  const playAgentLoop = () => {
    clearAgentTimers();
    if (agentRunning) {
      setAgentRunning(false);
      return;
    }
    setAgentRunning(true);
    setAgentLog([]);
    resetBrush();

    const schemaBytes = new TextEncoder().encode(
      JSON.stringify({ schema: chunk.schema, rows: chunk.rowCount, x_label: chunk.xLabel, y_label: chunk.yLabel }),
    ).length;

    const push = (entry: AgentLogEntry) => {
      setAgentLog((prev) => [...prev, entry]);
    };

    const t1 = window.setTimeout(() => {
      push({
        step: 1,
        method: "tools/call inspect_schema",
        detail: `schema=${chunk.schema}, rows=${chunk.rowCount.toLocaleString()}, x_origin=${chunk.xOriginI64}`,
        bytes: schemaBytes,
      });
    }, 150);

    const t2 = window.setTimeout(() => {
      const jsonB = digest?.jsonBytes ?? 0;
      const binB = digest?.pgvpBinaryBytes ?? 0;
      push({
        step: 2,
        method: "tools/call get_viewport_summary",
        detail: `zero screenshots; received ${jsonB} B JSON (${binB} B binary PGVP <= 4096 B)`,
        bytes: jsonB,
      });
    }, 850);

    const t3 = window.setTimeout(() => {
      const top = digest?.outliers[0];
      const row = top?.row_idx ?? chunk.spikeRow;
      if (top) setHighlightCol(top.pixel_col);
      push({
        step: 3,
        method: "tools/call list_outlier_witnesses",
        detail: `flagged spike row #${row} (${top?.value_i64 ?? "peak"}) at col ${top?.pixel_col ?? "-"}`,
        bytes: top ? new TextEncoder().encode(JSON.stringify(top)).length : 120,
      });
    }, 1550);

    const t4 = window.setTimeout(() => {
      const targetRow = digest?.outliers[0]?.row_idx ?? chunk.spikeRow;
      zoomToRow(targetRow);
      push({
        step: 4,
        method: "tools/call set_viewport",
        detail: `zoomed canvas to +/-1.5% window around spike row #${targetRow} (shared human+agent cursor)`,
        bytes: 148,
      });
      setAgentRunning(false);
    }, 2250);

    agentTimersRef.current = [t1, t2, t3, t4];
  };

  const toggleCategory = (idx: number) => {
    setCategoryMask((prev) => prev ^ (1 << idx));
  };

  const handleCopyJson = async () => {
    if (!digest) return;
    try {
      await navigator.clipboard.writeText(digest.payloadJson);
      setCopied(true);
      setTimeout(() => setCopied(false), 1600);
    } catch {
      // Clipboard API may be unavailable in restricted contexts.
    }
  };

  const handleDownloadJson = () => {
    if (!digest) return;
    const blob = new Blob([digest.payloadJson], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `panegrid-${digest.schema}-summary.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleDownloadPgvp = () => {
    if (!digest) return;
    const bytes = encodeDigestToPgvpBinary(digest, chunk, 920, 330, 1n);
    const copy = new Uint8Array(bytes.byteLength);
    copy.set(bytes);
    const blob = new Blob([copy], { type: "application/octet-stream" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `panegrid-${digest.schema}-summary.pgvp`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const budgetPct = digest ? Math.min(100, (digest.jsonBytes / MAX_VIEWPORT_SUMMARY_BYTES) * 100) : 0;
  const maxBin = digest ? Math.max(1, ...digest.histBins) : 1;
  const modeTitle =
    viewMode === "heatmap"
      ? "2D L3 Liquidity Depth Heatmap"
      : viewMode === "dag"
        ? "Causal DAG / Flamechart (Divergence Root Highlighted)"
        : "Spike-Exact M4 Envelope";

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <h1>
            <span>panegrid</span>
            <span className="badge">v0.2.0</span>
          </h1>
          <p>
            Single-nanosecond double-word (<code>vec2&lt;u32&gt;</code>) WGSL visual algebra &amp;
            bounded &le; 4 KiB human-agent viewport protocol
          </p>
        </div>
        <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
          <span className={`badge ${backend === "webgpu" ? "ok" : "warn"}`}>
            {backend === "webgpu"
              ? "WebGPU Compute Active"
              : "Canvas2D Preview (No WebGPU Adapter)"}
          </span>
          <span className="badge ok">
            {digest ? `${digest.pgvpBinaryBytes} B PGVP / ${digest.jsonBytes} B JSON` : "... / 4096 B"}
          </span>
        </div>
      </header>

      <section className="controls">
        {SCHEMAS.map((s, idx) => (
          <button
            key={s.tag}
            className={`btn ${schema === s.tag ? "active" : ""}`}
            onClick={() => selectSchema(s.tag)}
            title={`${s.desc} (shortcut: ${idx + 1})`}
          >
            {s.label}
          </button>
        ))}
        <div className="row-preset-group" role="group" aria-label="Row scale">
          {ROW_PRESETS.map((p) => (
            <button
              key={p.count}
              className={`btn btn-sm ${rowCount === p.count ? "active" : ""}`}
              onClick={() => setRowCount(p.count)}
            >
              {p.label}
            </button>
          ))}
        </div>
        <button
          className={`btn ${oledDither ? "active" : ""}`}
          onClick={() => setOledDither((v) => !v)}
        >
          OLED Dither: {oledDither ? "ON" : "OFF"}
        </button>
        <button
          className={`btn ${showMicroscope ? "active" : ""}`}
          onClick={() => setShowMicroscope((v) => !v)}
          title="Shortcut: M"
        >
          1-ns Microscope: {showMicroscope ? "ON" : "OFF"}
        </button>
        <button className="btn" onClick={resetBrush} title="Shortcut: R or double-click chart">
          Reset Brush
        </button>
      </section>

      <div className="controls">
        <span className="ctrl-label">View mode:</span>
        {VIEW_MODES.map((vm) => (
          <button
            key={vm.mode}
            className={`btn ${viewMode === vm.mode ? "active" : ""}`}
            onClick={() => setViewMode(vm.mode)}
          >
            {vm.label}
          </button>
        ))}
        <span className="ctrl-label" style={{ marginLeft: 10 }}>
          Cross-filter categories:
        </span>
        {chunk.categoryLabels.map((lbl, idx) => {
          const enabled = ((categoryMask >>> idx) & 1) !== 0;
          return (
            <button
              key={lbl}
              className={`btn ${enabled ? "active" : "cat-off"}`}
              onClick={() => toggleCategory(idx)}
            >
              {lbl}
            </button>
          );
        })}
        <span className="shortcuts-hint">
          Drag: brush-zoom | Wheel: zoom | Shift+drag: pan | Dbl-click: reset | Keys: 1-4, M, R
        </span>
      </div>

      <main className="grid">
        <section className="card">
          <div className="card-header">
            <h2 className="card-title">
              {modeTitle} ({chunk.xLabel} vs {chunk.yLabel})
            </h2>
            <span className="mono-meta">
              frame: {frameMs.toFixed(2)} ms | spike row #{chunk.spikeRow.toLocaleString()}
            </span>
          </div>

          <PanegridCanvas
            chunk={chunk}
            xMinFrac={xMinFrac}
            xMaxFrac={xMaxFrac}
            categoryMask={categoryMask}
            viewMode={viewMode}
            width={920}
            height={330}
            oledDither={oledDither}
            highlightCol={highlightCol}
            onDigest={handleDigest}
            onBrushChange={(lo, hi) => {
              setXMinFrac(lo);
              setXMaxFrac(hi);
            }}
            onResetBrush={resetBrush}
          />

          <div className="metrics-row">
            <div className="metric">
              <div className="metric-label">Visible Rows</div>
              <div className="metric-val">
                {digest ? `${digest.visibleRows.toLocaleString()} / ${digest.totalRows.toLocaleString()}` : "-"}
              </div>
            </div>
            <div className="metric">
              <div className="metric-label">Selectivity</div>
              <div className="metric-val">
                {digest ? `${(digest.selectivityBps / 100).toFixed(2)}%` : "-"}
              </div>
            </div>
            <div className="metric">
              <div className="metric-label">Wasserstein-1 Shift</div>
              <div className="metric-val">{digest ? digest.wasserstein1.toFixed(4) : "-"}</div>
            </div>
            <div className="metric">
              <div className="metric-label">Chunk X Origin (i64)</div>
              <div className="metric-val" style={{ fontSize: "0.76rem" }}>
                {chunk.xOriginI64.toString()}
              </div>
            </div>
          </div>

          <div style={{ marginTop: 14 }}>
            <h3 className="card-title">64-Bin Shared-Pass Value Histogram</h3>
            <div className="hist">
              {(digest?.histBins ?? []).map((c, idx) => (
                <div
                  key={idx}
                  className="hist-bar"
                  style={{ height: `${Math.max(2, (c / maxBin) * 100)}%` }}
                  title={`bin ${idx}: ${c}`}
                />
              ))}
            </div>
          </div>
        </section>

        <aside className="card">
          <div className="card-header">
            <h2 className="card-title">Agent Viewport Summary (&le; 4 KiB)</h2>
            <span className="mono-ok">
              {digest ? `${budgetPct.toFixed(1)}% JSON | ${digest.pgvpBinaryBytes} B PGVP` : "-"}
            </span>
          </div>
          <div className="budget-bar">
            <div className="budget-fill" style={{ width: `${budgetPct}%` }} />
          </div>

          <div className="summary-actions">
            <button className="btn btn-sm" onClick={() => void handleCopyJson()} disabled={!digest}>
              {copied ? "Copied!" : "Copy JSON"}
            </button>
            <button className="btn btn-sm" onClick={handleDownloadJson} disabled={!digest}>
              Download JSON
            </button>
            <button className="btn btn-sm" onClick={handleDownloadPgvp} disabled={!digest}>
              Download .pgvp
            </button>
          </div>

          <h3 className="card-title" style={{ marginTop: 12 }}>
            Top M4 Outlier Witnesses (Click to Zoom)
          </h3>
          <ul className="witness-list">
            {(digest?.outliers ?? []).slice(0, 4).map((w) => (
              <li key={`${w.row_idx}-${w.kind}`}>
                <button
                  type="button"
                  className="witness-item witness-btn"
                  onMouseEnter={() => setHighlightCol(w.pixel_col)}
                  onMouseLeave={() => setHighlightCol(null)}
                  onClick={() => zoomToRow(w.row_idx)}
                >
                  <span>
                    row #{w.row_idx.toLocaleString()} (col {w.pixel_col})
                  </span>
                  <span style={{ color: w.row_idx === chunk.spikeRow ? "var(--hot)" : "var(--text)" }}>
                    {w.value_i64}
                  </span>
                </button>
              </li>
            ))}
          </ul>

          <h3 className="card-title" style={{ marginTop: 14 }}>
            Bounded MCP / PGVP Payload
          </h3>
          <pre className="json-box">
            {digest ? JSON.stringify(JSON.parse(digest.payloadJson), null, 2) : "loading..."}
          </pre>
        </aside>
      </main>

      <section className="card agent-ws-card">
        <div className="agent-ws-grid">
          <div>
            <div className="card-header">
              <h2 className="card-title">Human-Agent MCP Shared Viewport Loop</h2>
              <button className="btn btn-sm active" onClick={playAgentLoop}>
                {agentRunning ? "Stop Loop" : "Play Agent MCP Loop"}
              </button>
            </div>
            <div className="agent-log">
              {agentLog.length === 0 ? (
                <div className="agent-log-empty">
                  Run the 4-step MCP loop to watch an agent inspect the schema, read a &le; 4 KiB
                  summary, locate the M4 spike witness, and zoom the shared canvas &mdash; zero screenshots.
                </div>
              ) : (
                agentLog.map((e) => (
                  <div key={e.step} className="agent-log-row">
                    <span className="agent-step">#{e.step}</span>
                    <span className="agent-method">{e.method}</span>
                    <span className="agent-detail">{e.detail}</span>
                    <span className="mono-ok">{e.bytes} B</span>
                  </div>
                ))
              )}
            </div>
          </div>

          <div>
            <div className="card-header">
              <h2 className="card-title">Live Local <code>panegrid ws</code> Stream</h2>
              <span className={`badge ${wsStatus === "connected" ? "ok" : wsStatus === "error" ? "warn" : ""}`}>
                {wsStatus}
              </span>
            </div>
            <div className="ws-row">
              <input
                type="text"
                className="ws-input"
                value={wsUrl}
                onChange={(e) => setWsUrl(e.target.value)}
                aria-label="panegrid WebSocket URL"
              />
              <button className="btn btn-sm" onClick={toggleWs}>
                {wsStatus === "connected" || wsStatus === "connecting" ? "Disconnect" : "Connect"}
              </button>
            </div>
            <div className="mono-meta" style={{ marginTop: 8 }}>
              Run <code>cargo run --release -p panegrid -- ws --bind 127.0.0.1:8787</code> locally.
              {wsLastBytes !== null && ` Last frame: ${wsLastBytes} B`}
              {wsLastLatencyMs !== null && ` (${wsLastLatencyMs.toFixed(1)} ms RTT)`}
            </div>
            {wsLastSummary && <pre className="ws-preview">{wsLastSummary}</pre>}
          </div>
        </div>
      </section>

      {showMicroscope && (
        <section className="card microscope-card">
          <div className="card-header">
            <h2 className="card-title">1-ns Microscope (24h Past 2026-12-22 Epoch)</h2>
            <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
              <span className="badge warn">
                f32 collapsed: {uniqueF32Count} unique bucket
              </span>
              <span className="badge ok">
                panegrid vec2&lt;u32&gt;: {uniqueDwCount} / {microscope.length} unique nanosecond columns
              </span>
            </div>
          </div>

          <div className="micro-grid">
            <div>
              <div className="micro-lane-label">Naive IEEE-754 f32 (24-bit significand)</div>
              <div className="micro-strip">
                {microscope.map((s) => (
                  <div
                    key={`f32-${s.offsetNs}`}
                    className="micro-cell micro-collapsed"
                    title={`+${s.offsetNs} ns -> f32 ${s.f32CollapsedNs}`}
                  >
                    0
                  </div>
                ))}
              </div>
              <div className="micro-lane-label" style={{ marginTop: 10 }}>
                panegrid epoch-rebased (hi_i32, lo_u32)
              </div>
              <div className="micro-strip">
                {microscope.map((s) => (
                  <div
                    key={`dw-${s.offsetNs}`}
                    className="micro-cell micro-exact"
                    title={`+${s.offsetNs} ns -> col ${s.exactCol} (${toHex8(s.hiI32)}, ${toHex8(s.loU32)})`}
                  >
                    {s.exactCol}
                  </div>
                ))}
              </div>
            </div>

            <div className="micro-table-wrap">
              <table className="micro-table">
                <thead>
                  <tr>
                    <th>Offset</th>
                    <th>Exact Timestamp (ns)</th>
                    <th>hi_i32</th>
                    <th>lo_u32</th>
                    <th>Col</th>
                  </tr>
                </thead>
                <tbody>
                  {[microscope[0], microscope[1], microscope[2], microscope[19]]
                    .filter((s): s is NonNullable<typeof s> => s !== undefined)
                    .map((s) => (
                      <tr key={s.offsetNs}>
                        <td>+{s.offsetNs} ns</td>
                        <td>{s.exactAbsNs.toString()}</td>
                        <td>{toHex8(s.hiI32)}</td>
                        <td>{toHex8(s.loU32)}</td>
                        <td className="mono-ok">{s.exactCol}</td>
                      </tr>
                    ))}
                </tbody>
              </table>
            </div>
          </div>
        </section>
      )}

      <footer className="footer-note">
        <span>Apache-2.0 | Built with Rust, portable WGSL (wgpu 30.0), Apache Arrow 60.2, React 19</span>
        <span>
          Synthetic deterministic fixtures (offline demo); zero screenshots or raw table dumps sent to agents
        </span>
      </footer>
    </div>
  );
};
