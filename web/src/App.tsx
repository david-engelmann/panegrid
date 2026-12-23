import React, { useCallback, useEffect, useMemo, useState } from "react";
import {
  type LiveViewportDigest,
  MAX_VIEWPORT_SUMMARY_BYTES,
  type SchemaTag,
  computeNanosecondMicroscope,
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
  const [digest, setDigest] = useState<LiveViewportDigest | null>(null);
  const [backend, setBackend] = useState<RenderBackendStatus>("canvas2d-preview");
  const [frameMs, setFrameMs] = useState<number>(0);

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

  const selectSchema = useCallback((tag: SchemaTag) => {
    setSchema(tag);
    setViewMode(tag === "backsplice.causal_dag.v1" ? "dag" : "m4");
    setXMinFrac(0);
    setXMaxFrac(1);
    setCategoryMask(0xffffffff);
  }, []);

  const resetBrush = useCallback(() => {
    setXMinFrac(0);
    setXMaxFrac(1);
    setCategoryMask(0xffffffff);
  }, []);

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
              : "Canvas2D Preview (No WebGPU Adapter)"}
          </span>
          <span className="badge ok">
            {digest ? `${digest.jsonBytes} / 4096 B` : "... / 4096 B"}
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
        <button
          className="btn"
          onClick={() => setRowCount((prev) => (prev === 65_536 ? 16_384 : 65_536))}
        >
          Rows: {rowCount.toLocaleString()}
        </button>
        <button
          className={`btn ${oledDither ? "active" : ""}`}
          onClick={() => setOledDither((v) => !v)}
        >
          OLED Blue-Noise Dither: {oledDither ? "ON" : "OFF"}
        </button>
        <button
          className={`btn ${showMicroscope ? "active" : ""}`}
          onClick={() => setShowMicroscope((v) => !v)}
          title="Shortcut: M"
        >
          1-ns Microscope: {showMicroscope ? "ON" : "OFF"}
        </button>
        <button className="btn" onClick={resetBrush} title="Shortcut: R">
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
          Drag chart to brush-zoom | Keys: 1-4 schema, M microscope, R reset
        </span>
      </div>

      <main className="grid">
        <section className="card">
          <div className="card-header">
            <h2 className="card-title">
              {modeTitle} ({chunk.xLabel} vs {chunk.yLabel})
            </h2>
            <span className="mono-meta">
              frame: {frameMs.toFixed(2)} ms | spike row #{chunk.spikeRow}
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
            <span className="mono-ok">
              {digest ? `${budgetPct.toFixed(1)}% budget` : "-"}
            </span>
          </div>
          <div className="budget-bar">
            <div className="budget-fill" style={{ width: `${budgetPct}%` }} />
          </div>

          <div className="summary-actions">
            <button className="btn btn-sm" onClick={() => void handleCopyJson()} disabled={!digest}>
              {copied ? "Copied!" : "Copy <= 4 KiB JSON"}
            </button>
            <button className="btn btn-sm" onClick={handleDownloadJson} disabled={!digest}>
              Download JSON
            </button>
          </div>

          <h3 className="card-title" style={{ marginTop: 12 }}>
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
