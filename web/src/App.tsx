import React, { useCallback, useMemo, useState } from "react";
import {
  type LiveViewportDigest,
  MAX_VIEWPORT_SUMMARY_BYTES,
  type SchemaTag,
  generateRebasedDemoChunk,
} from "@panegrid/core";
import { PanegridCanvas, type RenderBackendStatus } from "@panegrid/react";

const SCHEMAS: Array<{ tag: SchemaTag; label: string; desc: string }> = [
  { tag: "chronicle.twin_path.v1", label: "chronicle.twin_path.v1", desc: "L3 mid-price + flash spike" },
  { tag: "proofmark.roofline_cert.v1", label: "proofmark.roofline_cert.v1", desc: "Certified kernel roofline" },
  { tag: "trammel.step_trace.v1", label: "trammel.step_trace.v1", desc: "DFA mask latency trace" },
  { tag: "backsplice.causal_dag.v1", label: "backsplice.causal_dag.v1", desc: "Cross-FFI rr ticks" },
];

export const App: React.FC = () => {
  const [schema, setSchema] = useState<SchemaTag>("chronicle.twin_path.v1");
  const [rowCount, setRowCount] = useState<number>(65_536);
  const [xMinFrac, setXMinFrac] = useState<number>(0);
  const [xMaxFrac, setXMaxFrac] = useState<number>(1);
  const [categoryMask, setCategoryMask] = useState<number>(0xffffffff);
  const [oledDither, setOledDither] = useState<boolean>(true);
  const [digest, setDigest] = useState<LiveViewportDigest | null>(null);
  const [backend, setBackend] = useState<RenderBackendStatus>("initializing");
  const [frameMs, setFrameMs] = useState<number>(0);

  const chunk = useMemo(() => generateRebasedDemoChunk(schema, rowCount, 42), [schema, rowCount]);

  const handleDigest = useCallback(
    (d: LiveViewportDigest, status: RenderBackendStatus, ms: number) => {
      setDigest(d);
      setBackend(status);
      setFrameMs(ms);
    },
    [],
  );

  const toggleCategory = (idx: number) => {
    setCategoryMask((prev) => prev ^ (1 << idx));
  };

  const budgetPct = digest ? Math.min(100, (digest.jsonBytes / MAX_VIEWPORT_SUMMARY_BYTES) * 100) : 0;
  const maxBin = digest ? Math.max(1, ...digest.histBins) : 1;

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <h1>
            <span>panegrid</span>
            <span className="badge">v0.1.0</span>
          </h1>
          <p>
            Single-nanosecond double-word (<code>vec2&lt;u32&gt;</code>) WGSL visual algebra &amp;
            bounded &le; 4 KiB human-agent viewport protocol
          </p>
        </div>
        <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
          <span className={`badge ${backend === "webgpu" ? "ok" : "warn"}`}>
            {backend === "webgpu"
              ? "WebGPU Active"
              : backend === "canvas2d-preview"
                ? "Canvas2D Preview (No WebGPU Adapter)"
                : "Initializing GPU"}
          </span>
          <span className="badge ok">
            {digest ? `${digest.jsonBytes} / 4096 B` : "... / 4096 B"}
          </span>
        </div>
      </header>

      <section className="controls">
        {SCHEMAS.map((s) => (
          <button
            key={s.tag}
            className={`btn ${schema === s.tag ? "active" : ""}`}
            onClick={() => {
              setSchema(s.tag);
              setXMinFrac(0);
              setXMaxFrac(1);
              setCategoryMask(0xffffffff);
            }}
            title={s.desc}
          >
            {s.label}
          </button>
        ))}
        <button
          className="btn"
          onClick={() => setRowCount((prev) => (prev === 65_536 ? 16_384 : 65_536))}
        >
          Rows: {rowCount.toLocaleString()}
        </button>
        <button className={`btn ${oledDither ? "active" : ""}`} onClick={() => setOledDither((v) => !v)}>
          OLED Blue-Noise Dither: {oledDither ? "ON" : "OFF"}
        </button>
        <button
          className="btn"
          onClick={() => {
            setXMinFrac(0);
            setXMaxFrac(1);
            setCategoryMask(0xffffffff);
          }}
        >
          Reset Brush
        </button>
      </section>

      <div className="controls">
        <span style={{ fontSize: "0.78rem", color: "var(--muted)" }}>Cross-filter categories:</span>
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
        <span style={{ marginLeft: "auto", fontSize: "0.76rem", color: "var(--muted)" }}>
          Drag horizontally on the chart to brush-zoom
        </span>
      </div>

      <main className="grid">
        <section className="card">
          <div className="card-header">
            <h2 className="card-title">
              Spike-Exact M4 Envelope ({chunk.xLabel} vs {chunk.yLabel})
            </h2>
            <span style={{ fontSize: "0.76rem", color: "var(--muted)", fontFamily: "ui-monospace, monospace" }}>
              frame: {frameMs.toFixed(2)} ms | spike row #{chunk.spikeRow}
            </span>
          </div>

          <PanegridCanvas
            chunk={chunk}
            xMinFrac={xMinFrac}
            xMaxFrac={xMaxFrac}
            categoryMask={categoryMask}
            width={920}
            height={330}
            oledDither={oledDither}
            onDigest={handleDigest}
            onBrushChange={(lo, hi) => {
              setXMinFrac(lo);
              setXMaxFrac(hi);
            }}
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
            <span style={{ fontSize: "0.76rem", color: "var(--ok)", fontFamily: "ui-monospace, monospace" }}>
              {digest ? `${budgetPct.toFixed(1)}% budget` : "-"}
            </span>
          </div>
          <div className="budget-bar">
            <div className="budget-fill" style={{ width: `${budgetPct}%` }} />
          </div>

          <h3 className="card-title" style={{ marginTop: 14 }}>
            Top M4 Outlier Witnesses
          </h3>
          <ul className="witness-list">
            {(digest?.outliers ?? []).slice(0, 4).map((w) => (
              <li key={`${w.row_idx}-${w.kind}`} className="witness-item">
                <span>
                  row #{w.row_idx} (col {w.pixel_col})
                </span>
                <span style={{ color: w.row_idx === chunk.spikeRow ? "var(--hot)" : "var(--text)" }}>
                  {w.value_i64}
                </span>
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

      <footer className="footer-note">
        <span>Apache-2.0 | Built with Rust, portable WGSL (wgpu 30.0), Apache Arrow 60.2, React 19</span>
        <span>
          Synthetic deterministic fixtures (offline demo); zero screenshots or raw table dumps sent to agents
        </span>
      </footer>
    </div>
  );
};
