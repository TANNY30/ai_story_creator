"""Interactive HTML + SVG token usage and context-window dashboard generator."""

from __future__ import annotations

import html
import json
import unicodedata
from pathlib import Path
from typing import Any

from story_narrator.usage import fetch_usd_to_inr_rate


def load_run_manifests(output_base_dir: Path) -> list[dict[str, Any]]:
    """Scan output/[storyname_date]/manifest.json files sorted newest-first."""
    if not output_base_dir.is_dir():
        return []

    runs: list[dict[str, Any]] = []
    for manifest_path in output_base_dir.glob("*/manifest.json"):
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        res = data.get("result") or {}
        run_status = data.get("status", "completed")
        llm_status = data.get("llm_status") or (
            "ENDED" if run_status == "completed" else ("FAILED" if run_status == "failed" else "RUNNING")
        )
        run_id_nfc = unicodedata.normalize("NFC", manifest_path.parent.name)
        runs.append(
            {
                "run_id": run_id_nfc,
                "story_name": res.get("story_name", run_id_nfc),
                "created_at": res.get("created_at", ""),
                "status": run_status,
                "llm_status": llm_status,
                "llm_calls_ended": bool(data.get("llm_calls_ended", llm_status == "ENDED")),
                "current_stage": data.get("current_stage", "completed"),
                "usd_to_inr_rate": data.get("usd_to_inr_rate"),
                "fx_source": data.get("fx_source"),
                "manifest_path": str(manifest_path.resolve()),
                "result": res,
            }
        )

    runs.sort(key=lambda r: r.get("created_at") or r["run_id"], reverse=True)
    return runs


def render_dashboard_html(
    runs: list[dict[str, Any]],
    *,
    initial_run_id: str | None = None,
    expected_story_name: str | None = None,
    live_api_mode: bool = False,
) -> str:
    """Render a self-contained HTML+SVG analytics dashboard titled for the active story."""
    fx_rate, fx_source = fetch_usd_to_inr_rate()
    norm_initial_id = unicodedata.normalize("NFC", initial_run_id) if initial_run_id else None
    running_default = next((r["run_id"] for r in runs if r.get("status") == "running"), None)
    effective_run_id = norm_initial_id or running_default or (runs[0]["run_id"] if runs else None)
    matched_run = next((r for r in runs if r["run_id"] == effective_run_id), None)

    initial_story_name = (
        (matched_run.get("story_name") if matched_run else None)
        or (expected_story_name.strip() if expected_story_name else None)
        or "StoryNarrator Usage Dashboard"
    )
    escaped_story_title = html.escape(initial_story_name)
    page_title = (
        f"{escaped_story_title} — StoryNarrator Usage Dashboard"
        if initial_story_name != "StoryNarrator Usage Dashboard"
        else "StoryNarrator Usage Dashboard"
    )

    payload = {
        "runs": runs,
        "initial_run_id": effective_run_id,
        "pinned_run_id": norm_initial_id,
        "expected_story_name": expected_story_name.strip() if expected_story_name else None,
        "live_api_mode": live_api_mode,
        "fx": {"rate": fx_rate, "source": fx_source},
    }
    # Escape closing script tags defensively when embedding JSON in HTML
    safe_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{page_title}</title>
  <style>
    :root {{
      --bg: #0b0e14;
      --panel: #131822;
      --panel-2: #19202e;
      --border: #263044;
      --text: #e6edf7;
      --muted: #8b9bb4;
      --audio-in: #38bdf8;
      --audio-out: #a855f7;
      --img-in: #f59e0b;
      --img-out: #ef4444;
      --green: #22c55e;
      --accent: #e11d48;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
      background: radial-gradient(circle at top right, #181326 0%, var(--bg) 55%);
      color: var(--text);
      min-height: 100vh;
    }}
    .wrap {{
      max-width: 1480px;
      margin: 0 auto;
      padding: 16px 20px 28px;
    }}
    header {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      margin-bottom: 14px;
      padding-bottom: 12px;
      border-bottom: 1px solid var(--border);
    }}
    .brand-kicker {{
      font-size: 11px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--muted);
      margin-bottom: 3px;
    }}
    .title-group h1 {{
      margin: 0 0 4px;
      font-size: 20px;
      letter-spacing: -0.02em;
      display: flex;
      align-items: center;
      flex-wrap: wrap;
      gap: 10px;
    }}
    .llm-pill {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      font-size: 11px;
      font-weight: 700;
      letter-spacing: 0.05em;
      text-transform: uppercase;
      padding: 4px 10px;
      border-radius: 999px;
    }}
    .llm-ended {{
      background: rgba(34, 197, 94, 0.18);
      color: #86efac;
      border: 1px solid rgba(34, 197, 94, 0.45);
    }}
    .llm-running {{
      background: rgba(245, 158, 11, 0.18);
      color: #fde68a;
      border: 1px solid rgba(245, 158, 11, 0.45);
    }}
    .llm-failed {{
      background: rgba(239, 68, 68, 0.18);
      color: #fca5a5;
      border: 1px solid rgba(239, 68, 68, 0.45);
    }}
    .fx-pill {{
      font-size: 11px;
      color: #cbd5e1;
      background: var(--panel-2);
      border: 1px solid var(--border);
      padding: 4px 10px;
      border-radius: 999px;
    }}
    .live-dot {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      font-size: 11px;
      font-weight: 600;
      padding: 3px 9px;
      border-radius: 999px;
      background: rgba(34, 197, 94, 0.16);
      color: #86efac;
      border: 1px solid rgba(34, 197, 94, 0.35);
    }}
    .live-dot::before {{
      content: "";
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background: #22c55e;
      animation: pulse 1.4s infinite;
    }}
    @keyframes pulse {{
      0%, 100% {{ opacity: 1; transform: scale(1); }}
      50% {{ opacity: 0.35; transform: scale(0.8); }}
    }}
    .pill {{
      font-size: 11px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      padding: 4px 9px;
      border-radius: 999px;
      background: rgba(225, 29, 72, 0.18);
      color: #fda4af;
      border: 1px solid rgba(225, 29, 72, 0.35);
    }}
    .subtitle {{
      color: var(--muted);
      font-size: 13px;
      margin: 0;
    }}
    .controls {{
      display: flex;
      align-items: center;
      gap: 10px;
      flex-wrap: wrap;
    }}
    select, button {{
      background: var(--panel);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 8px 12px;
      font-size: 13px;
      cursor: pointer;
    }}
    button:hover {{ border-color: #4b5d80; }}
    .totals-strip {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
      background: linear-gradient(90deg, rgba(225, 29, 72, 0.14) 0%, rgba(19, 24, 34, 0.96) 55%, rgba(34, 197, 94, 0.12) 100%);
      border: 1px solid #334155;
      border-radius: 10px;
      padding: 12px 18px;
      margin-bottom: 12px;
    }}
    .totals-group {{
      display: flex;
      flex-wrap: wrap;
      align-items: baseline;
      gap: 28px;
    }}
    .totals-metric {{
      display: flex;
      flex-direction: column;
      gap: 2px;
    }}
    .totals-label {{
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--muted);
      font-weight: 600;
    }}
    .totals-num {{
      font-size: 24px;
      font-weight: 800;
      letter-spacing: -0.02em;
      font-variant-numeric: tabular-nums;
    }}
    .totals-meta {{
      font-size: 12px;
      color: var(--muted);
      display: flex;
      gap: 14px;
      flex-wrap: wrap;
    }}
    .totals-meta strong {{ color: var(--text); }}
    .kpis {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 10px;
      margin-bottom: 12px;
    }}
    .card {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 11px 14px;
    }}
    .kpi-label {{
      font-size: 11px;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.05em;
      margin-bottom: 4px;
    }}
    .kpi-value {{
      font-size: 21px;
      font-weight: 700;
      letter-spacing: -0.02em;
      margin-bottom: 3px;
    }}
    .kpi-sub {{
      font-size: 11.5px;
      color: var(--muted);
      display: flex;
      gap: 8px;
      flex-wrap: wrap;
    }}
    .kpi-sub strong {{ color: var(--text); }}
    .grid-2 {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 12px;
      margin-bottom: 12px;
    }}
    .chart-card {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px 14px 10px;
      margin-bottom: 12px;
    }}
    .grid-2 .chart-card {{ margin-bottom: 0; }}
    .chart-header {{
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 6px;
    }}
    .chart-title {{
      font-size: 14px;
      font-weight: 600;
      margin: 0;
    }}
    .chart-desc {{
      font-size: 11px;
      color: var(--muted);
      margin: 2px 0 0;
    }}
    .legend {{
      display: flex;
      gap: 12px;
      font-size: 11px;
      color: var(--muted);
      flex-wrap: wrap;
    }}
    .legend-item {{
      display: inline-flex;
      align-items: center;
      gap: 5px;
    }}
    .swatch {{
      width: 9px;
      height: 9px;
      border-radius: 3px;
      display: inline-block;
    }}
    .chart-box {{
      width: 100%;
      overflow: hidden;
    }}
    .table-box {{
      width: 100%;
      overflow-x: auto;
    }}
    svg {{
      display: block;
      width: 100%;
      height: auto;
    }}
    svg text {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 12px;
    }}
    th, td {{
      padding: 6px 9px;
      border-bottom: 1px solid var(--border);
      text-align: left;
      white-space: nowrap;
    }}
    th {{
      color: var(--muted);
      font-weight: 600;
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      background: var(--panel-2);
    }}
    tr:hover td {{ background: rgba(255, 255, 255, 0.02); }}
    .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
    .badge {{
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 600;
    }}
    .badge-audio {{ background: rgba(168, 85, 247, 0.16); color: #d8b4fe; border: 1px solid rgba(168, 85, 247, 0.35); }}
    .badge-image {{ background: rgba(239, 68, 68, 0.16); color: #fca5a5; border: 1px solid rgba(239, 68, 68, 0.35); }}
    .badge-api {{ background: rgba(34, 197, 94, 0.15); color: #86efac; }}
    .badge-est {{ background: rgba(245, 158, 11, 0.15); color: #fcd34d; }}
    .badge-cached {{ background: rgba(56, 189, 248, 0.15); color: #7dd3fc; }}
    .tooltip {{
      position: fixed;
      pointer-events: none;
      background: #0f1420;
      border: 1px solid #3c4d6e;
      color: var(--text);
      padding: 10px 12px;
      border-radius: 8px;
      font-size: 12px;
      line-height: 1.5;
      box-shadow: 0 12px 30px rgba(0, 0, 0, 0.45);
      opacity: 0;
      transition: opacity 0.12s ease;
      z-index: 999;
      max-width: 280px;
    }}
    .empty {{
      text-align: center;
      padding: 56px 20px;
      color: var(--muted);
      background: var(--panel);
      border: 1px dashed var(--border);
      border-radius: 12px;
    }}
    @media (max-width: 960px) {{
      .kpis {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
      .grid-2 {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div class="title-group">
        <div class="brand-kicker">StoryNarrator Usage Dashboard</div>
        <h1>
          <span id="dashboardTitle">{escaped_story_title}</span>
          <span id="llmStatusBadge" class="llm-pill llm-ended">LLM CALLS: ENDED</span>
          <span id="liveBadge" class="live-dot" style="display:none;">LIVE</span>
          <span id="fxBadge" class="fx-pill"></span>
        </h1>
        <p class="subtitle" id="runMeta">Loading story run...</p>
      </div>
      <div class="controls">
        <select id="runSelect" style="display:none;"></select>
        <button id="refreshBtn" style="display:none;">Refresh Runs</button>
      </div>
    </header>

    <div id="appRoot"></div>
  </div>
  <div id="tooltip" class="tooltip"></div>

  <script>
    const BOOTSTRAP = {safe_json};
    let allRuns = BOOTSTRAP.runs || [];
    let activeRunId = BOOTSTRAP.initial_run_id;
    let pinnedRunId = BOOTSTRAP.pinned_run_id || null;
    let expectedStoryName = BOOTSTRAP.expected_story_name || null;
    let userSelectedRun = false;
    let liveFx = BOOTSTRAP.fx || {{ rate: 86.5, source: "fallback" }};

    function escapeHtml(s) {{
      return String(s ?? "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
    }}

    function updateDashboardTitle(storyName) {{
      const clean = (storyName || "").trim();
      const titleEl = document.getElementById("dashboardTitle");
      if (clean) {{
        titleEl.textContent = clean;
        document.title = clean + " — StoryNarrator Usage Dashboard";
      }} else {{
        titleEl.textContent = "StoryNarrator Usage Dashboard";
        document.title = "StoryNarrator Usage Dashboard";
      }}
    }}

    const fmtInt = (n) => Number(n || 0).toLocaleString("en-US");
    const getInrRate = (run) => Number(liveFx.rate || run?.usd_to_inr_rate || run?.result?.usage?.usd_to_inr_rate || 86.5);
    const fmtInr = (usd, rate) => {{
      const inr = Number(usd || 0) * Number(rate || liveFx.rate || 86.5);
      return "₹" + inr.toLocaleString("en-IN", {{ minimumFractionDigits: 2, maximumFractionDigits: 2 }});
    }};
    const fmtSec = (n) => Number(n || 0).toFixed(2) + "s";

    const tooltipEl = document.getElementById("tooltip");
    function showTip(evt, html) {{
      tooltipEl.innerHTML = html;
      tooltipEl.style.opacity = "1";
      const pad = 14;
      const x = Math.min(window.innerWidth - tooltipEl.offsetWidth - pad, evt.clientX + pad);
      const y = Math.min(window.innerHeight - tooltipEl.offsetHeight - pad, evt.clientY + pad);
      tooltipEl.style.left = Math.max(pad, x) + "px";
      tooltipEl.style.top = Math.max(pad, y) + "px";
    }}
    function hideTip() {{
      tooltipEl.style.opacity = "0";
    }}

    function niceMax(val) {{
      if (!val || val <= 0) return 100;
      const exp = Math.pow(10, Math.floor(Math.log10(val)));
      const norm = val / exp;
      const step = norm <= 1.5 ? 1.5 : norm <= 2 ? 2 : norm <= 3 ? 3 : norm <= 5 ? 5 : 10;
      return Math.ceil(val / (step * exp / 5)) * (step * exp / 5);
    }}

    function shortStageLabel(label) {{
      if (label === "Ending Narration") return "Ending";
      if (label === "End Screen") return "End Scr";
      if (label === "Thumbnail") return "Thumb";
      const m = /^Scene\\s+(\\d+)$/i.exec(label);
      if (m) return "S" + m[1];
      return label.length > 10 ? label.slice(0, 9) + "…" : label;
    }}

    function renderGroupedBarSVG(container, items, opts) {{
      if (!items.length) {{
        container.innerHTML = '<div class="empty">Waiting for ' + opts.modality + ' token data...</div>';
        return;
      }}
      // Fixed responsive aspect so ALL scenes fit side-by-side on one page without horizontal scroll
      const W = 680;
      const H = 220;
      const m = {{ top: 16, right: 14, bottom: 44, left: 56 }};
      const pw = W - m.left - m.right;
      const ph = H - m.top - m.bottom;

      const maxVal = niceMax(Math.max(...items.flatMap((d) => [d.input_tokens, d.output_tokens]), 10));
      const yOf = (v) => m.top + ph - (v / maxVal) * ph;
      const slotW = pw / items.length;
      const barW = Math.min(20, Math.max(5, slotW * 0.34));

      let grid = "";
      for (let i = 0; i <= 4; i++) {{
        const v = (maxVal / 4) * i;
        const y = yOf(v);
        grid += `<line x1="${{m.left}}" y1="${{y}}" x2="${{W - m.right}}" y2="${{y}}" stroke="#232c3f" stroke-dasharray="3,3" />`;
        grid += `<text x="${{m.left - 8}}" y="${{y + 4}}" fill="#8b9bb4" font-size="10" text-anchor="end">${{fmtInt(Math.round(v))}}</text>`;
      }}

      let bars = "";
      items.forEach((d, idx) => {{
        const cx = m.left + idx * slotW + slotW / 2;
        const inH = ph - (yOf(d.input_tokens) - m.top);
        const outH = ph - (yOf(d.output_tokens) - m.top);
        const isCached = d.is_cached || d.usage_source === "cached";
        const op = isCached ? ' fill-opacity="0.52" stroke="#94a3b8" stroke-width="1" stroke-dasharray="3,2"' : '';

        bars += `<rect class="bar-hit" data-idx="${{idx}}" x="${{cx - barW - 1.5}}" y="${{yOf(d.input_tokens)}}" width="${{barW}}" height="${{Math.max(1, inH)}}" rx="2.5" fill="${{opts.inColor}}"${{op}} />`;
        bars += `<rect class="bar-hit" data-idx="${{idx}}" x="${{cx + 1.5}}" y="${{yOf(d.output_tokens)}}" width="${{barW}}" height="${{Math.max(1, outH)}}" rx="2.5" fill="${{opts.outColor}}"${{op}} />`;

        const lbl = items.length > 7 ? shortStageLabel(d.stage_label) : d.stage_label;
        bars += `<text x="${{cx}}" y="${{H - m.bottom + 16}}" fill="${{isCached ? '#7dd3fc' : '#cbd5e1'}}" font-size="10" text-anchor="middle">${{lbl}}</text>`;
      }});

      const yAxisLabel = `<text x="13" y="${{m.top + ph / 2}}" fill="#8b9bb4" font-size="10" text-anchor="middle" transform="rotate(-90 13 ${{m.top + ph / 2}})">Token Count</text>`;
      const xAxisLine = `<line x1="${{m.left}}" y1="${{m.top + ph}}" x2="${{W - m.right}}" y2="${{m.top + ph}}" stroke="#394867" />`;

      container.innerHTML = `<svg viewBox="0 0 ${{W}} ${{H}}">${{grid}}${{xAxisLine}}${{yAxisLabel}}${{bars}}</svg>`;
      container.querySelectorAll(".bar-hit").forEach((el) => {{
        const d = items[Number(el.dataset.idx)];
        el.addEventListener("mousemove", (e) => {{
          const isCached = d.is_cached || d.usage_source === "cached";
          const refs = d.reference_images_count ? `<br/>Ref Images in Context: <strong>${{d.reference_images_count}}</strong>` : "";
          const cachedNote = isCached
            ? `<br/><span style="color:#7dd3fc">Cached from previous run (0 new tokens this run; tokens above were used in prior run)</span>`
            : "";
          showTip(e, `<strong>${{d.stage_label}}</strong> (${{d.modality.toUpperCase()}})<br/>Model: ${{d.model}}<br/>Input Tokens: <strong>${{fmtInt(d.input_tokens)}}</strong><br/>Output Tokens: <strong>${{fmtInt(d.output_tokens)}}</strong><br/>Total: <strong>${{fmtInt(d.total_tokens)}}</strong>${{refs}}<br/>Est. Cost: <strong>${{fmtInr(d.estimated_cost_usd, opts.fxRate)}}</strong>${{cachedNote}}`);
        }});
        el.addEventListener("mouseleave", hideTip);
      }});
    }}

    function renderContextLineSVG(container, entries) {{
      if (!entries.length) {{
        container.innerHTML = '<div class="empty">Waiting for context window telemetry...</div>';
        return;
      }}
      const stageMap = new Map();
      entries.forEach((e) => {{
        if (!stageMap.has(e.stage_id)) {{
          stageMap.set(e.stage_id, {{
            stage_id: e.stage_id,
            stage_label: e.stage_label,
            stage_order: e.stage_order,
            audio: null,
            image: null,
          }});
        }}
        stageMap.get(e.stage_id)[e.modality] = e;
      }});
      const stages = Array.from(stageMap.values()).sort((a, b) => a.stage_order - b.stage_order);

      // Full-width responsive SVG so every scene + Ending + End Screen + Thumbnail fit on one page
      const W = 1360;
      const H = 225;
      const m = {{ top: 18, right: 28, bottom: 44, left: 64 }};
      const pw = W - m.left - m.right;
      const ph = H - m.top - m.bottom;

      const vals = stages.flatMap((s) => [
        s.audio ? s.audio.context_window_tokens : 0,
        s.image ? s.image.context_window_tokens : 0,
      ]);
      const maxVal = niceMax(Math.max(...vals, 10));
      const yOf = (v) => m.top + ph - (v / maxVal) * ph;
      const xOf = (idx) => stages.length === 1 ? m.left + pw / 2 : m.left + (idx / (stages.length - 1)) * pw;

      let grid = "";
      for (let i = 0; i <= 4; i++) {{
        const v = (maxVal / 4) * i;
        const y = yOf(v);
        grid += `<line x1="${{m.left}}" y1="${{y}}" x2="${{W - m.right}}" y2="${{y}}" stroke="#232c3f" stroke-dasharray="3,3" />`;
        grid += `<text x="${{m.left - 8}}" y="${{y + 4}}" fill="#8b9bb4" font-size="11" text-anchor="end">${{fmtInt(Math.round(v))}}</text>`;
      }}

      const audioPts = [];
      const imagePts = [];
      let xLabels = "";
      stages.forEach((s, idx) => {{
        const x = xOf(idx);
        if (s.audio) audioPts.push({{ idx, x, y: yOf(s.audio.context_window_tokens), entry: s.audio }});
        if (s.image) imagePts.push({{ idx, x, y: yOf(s.image.context_window_tokens), entry: s.image }});
        const lbl = stages.length > 12 ? shortStageLabel(s.stage_label) : s.stage_label;
        xLabels += `<text x="${{x}}" y="${{H - m.bottom + 18}}" fill="#cbd5e1" font-size="11" text-anchor="middle">${{lbl}}</text>`;
      }});

      const toPath = (pts) => pts.map((p, i) => (i === 0 ? "M" : "L") + p.x.toFixed(1) + "," + p.y.toFixed(1)).join(" ");
      let paths = "";
      if (audioPts.length > 1) {{
        paths += `<path d="${{toPath(audioPts)}}" fill="none" stroke="#38bdf8" stroke-width="2.5" />`;
      }}
      if (imagePts.length > 1) {{
        paths += `<path d="${{toPath(imagePts)}}" fill="none" stroke="#f59e0b" stroke-width="2.5" />`;
      }}

      let dots = "";
      audioPts.forEach((p, i) => {{
        dots += `<circle class="ctx-dot" data-kind="audio" data-idx="${{i}}" cx="${{p.x}}" cy="${{p.y}}" r="5" fill="#38bdf8" stroke="#0b0e14" stroke-width="2" />`;
      }});
      imagePts.forEach((p, i) => {{
        dots += `<circle class="ctx-dot" data-kind="image" data-idx="${{i}}" cx="${{p.x}}" cy="${{p.y}}" r="5" fill="#f59e0b" stroke="#0b0e14" stroke-width="2" />`;
      }});

      const yAxisLabel = `<text x="15" y="${{m.top + ph / 2}}" fill="#8b9bb4" font-size="11" text-anchor="middle" transform="rotate(-90 15 ${{m.top + ph / 2}})">Context Tokens</text>`;
      const xAxisLine = `<line x1="${{m.left}}" y1="${{m.top + ph}}" x2="${{W - m.right}}" y2="${{m.top + ph}}" stroke="#394867" />`;

      container.innerHTML = `<svg viewBox="0 0 ${{W}} ${{H}}">${{grid}}${{xAxisLine}}${{yAxisLabel}}${{xLabels}}${{paths}}${{dots}}</svg>`;

      container.querySelectorAll(".ctx-dot").forEach((el) => {{
        const kind = el.dataset.kind;
        const p = kind === "audio" ? audioPts[Number(el.dataset.idx)] : imagePts[Number(el.dataset.idx)];
        const d = p.entry;
        const pct = d.context_window_limit > 0 ? ((d.context_window_tokens / d.context_window_limit) * 100).toFixed(2) + "%" : "—";
        el.addEventListener("mousemove", (e) => {{
          const refInfo = d.modality === "image"
            ? `<br/>Reference Images Attached: <strong>${{d.reference_images_count}}</strong>` + (d.reference_scene_numbers?.length ? ` (Scenes ${{d.reference_scene_numbers.join(", ")}})` : "")
            : "";
          showTip(e, `<strong>${{d.stage_label}}</strong> — ${{d.modality.toUpperCase()}} Context<br/>Context Window Used: <strong>${{fmtInt(d.context_window_tokens)}}</strong> / ${{fmtInt(d.context_window_limit)}} (${{pct}})${{refInfo}}<br/>Latency: <strong>${{fmtSec(d.latency_sec)}}</strong>`);
        }});
        el.addEventListener("mouseleave", hideTip);
      }});
    }}

    function renderRun(run) {{
      const root = document.getElementById("appRoot");
      const meta = document.getElementById("runMeta");
      const llmBadge = document.getElementById("llmStatusBadge");
      const fxBadge = document.getElementById("fxBadge");

      const fxRate = getInrRate(run);
      const fxSource = liveFx.source || run?.fx_source || run?.result?.usage?.fx_source || "fallback";
      fxBadge.textContent = `1 USD = ₹${{fxRate.toFixed(2)}} (${{fxSource}})`;

      if (!run || !run.result) {{
        if (pinnedRunId && expectedStoryName) {{
          updateDashboardTitle(expectedStoryName);
          llmBadge.className = "llm-pill llm-running";
          llmBadge.textContent = "LLM CALLS: STARTING";
          meta.innerHTML = `Story: <strong>${{escapeHtml(expectedStoryName)}}</strong> &nbsp;·&nbsp; Run: <code>${{escapeHtml(pinnedRunId)}}</code> &nbsp;·&nbsp; Stage: <code>initializing_telemetry</code>`;
          root.innerHTML = `
            <section class="totals-strip" aria-label="Total Usage and Cost Summary">
              <div class="totals-group">
                <div class="totals-metric">
                  <span class="totals-label">Total Tokens Used</span>
                  <span class="totals-num" style="color:#f8fafc">0</span>
                </div>
                <div class="totals-metric">
                  <span class="totals-label">Total Cost Incurred (INR)</span>
                  <span class="totals-num" style="color:#4ade80">₹0.00</span>
                </div>
              </div>
              <div class="totals-meta">
                <span>Initializing fresh telemetry tracking for <strong>${{escapeHtml(expectedStoryName)}}</strong>...</span>
              </div>
            </section>
            <div class="empty">Starting new story pipeline for <strong>${{escapeHtml(expectedStoryName)}}</strong>. Live audio, image, context-window, and INR cost metrics will appear here automatically as each scene runs.</div>
          `;
          return;
        }}
        updateDashboardTitle("");
        llmBadge.className = "llm-pill llm-ended";
        llmBadge.textContent = "LLM CALLS: IDLE";
        meta.textContent = "No generated story runs found yet.";
        root.innerHTML = '<div class="empty">Run <code>./run_all.sh</code> or <code>POST /generate</code> to create a story and populate usage telemetry.</div>';
        return;
      }}

      const res = run.result;
      updateDashboardTitle(res.story_name || run.story_name || expectedStoryName || run.run_id);

      const llmStatus = (run.llm_status || (run.status === "completed" ? "ENDED" : run.status === "failed" ? "FAILED" : "RUNNING")).toUpperCase();
      if (llmStatus === "ENDED") {{
        llmBadge.className = "llm-pill llm-ended";
        llmBadge.textContent = "LLM CALLS: ENDED";
      }} else if (llmStatus === "FAILED") {{
        llmBadge.className = "llm-pill llm-failed";
        llmBadge.textContent = "LLM CALLS: FAILED";
      }} else {{
        llmBadge.className = "llm-pill llm-running";
        llmBadge.textContent = "LLM CALLS: RUNNING";
      }}

      const usage = res.usage || {{ entries: [], timing: {{}} }};
      const entries = usage.entries || [];
      const timing = usage.timing || {{}};
      const audioEntries = entries.filter((e) => e.modality === "audio");
      const imageEntries = entries.filter((e) => e.modality === "image");

      const stageTxt = run.current_stage ? ` · Stage: <code>${{run.current_stage}}</code>` : "";
      meta.innerHTML = `Story: <strong>${{res.story_name}}</strong> &nbsp;·&nbsp; TTS: <code>${{res.tts_model}}</code> (${{res.tts_voice}}) &nbsp;·&nbsp; Image: <code>${{res.image_model}}</code> &nbsp;·&nbsp; Resolution: ${{res.video_resolution}}${{stageTxt}}`;

      const cachedTok = Number(usage.cached_tokens_previous_run || 0);
      const newTok = Number(usage.new_tokens_this_run || (Number(usage.grand_total_tokens || 0) - cachedTok));
      const thisRunUsd = usage.this_run_estimated_cost_usd != null ? usage.this_run_estimated_cost_usd : usage.grand_estimated_cost_usd;
      const prevRunUsd = Number(usage.previous_run_estimated_cost_usd || 0);

      const parallelLabel = timing.parallel_enabled ? "Parallel Audio + Image" : "Sequential";
      const savedTxt = timing.parallel_enabled ? `Saved ~<strong>${{fmtSec(timing.estimated_time_saved_sec)}}</strong>` : "Parallel disabled";

      root.innerHTML = `
        <section class="totals-strip" aria-label="Total Usage and Cost Summary">
          <div class="totals-group">
            <div class="totals-metric">
              <span class="totals-label">Total Tokens Used</span>
              <span class="totals-num" style="color:#f8fafc">${{fmtInt(usage.grand_total_tokens)}}</span>
            </div>
            <div class="totals-metric">
              <span class="totals-label">Total Cost Incurred (INR)</span>
              <span class="totals-num" style="color:#4ade80">${{fmtInr(usage.grand_estimated_cost_usd, fxRate)}}</span>
            </div>
          </div>
          <div class="totals-meta">
            <span>Audio: <strong>${{fmtInt(usage.audio_total_tokens)}}</strong> tok (${{fmtInr(usage.audio_estimated_cost_usd, fxRate)}})</span>
            <span>Images: <strong>${{fmtInt(usage.image_total_tokens)}}</strong> tok (${{fmtInr(usage.image_estimated_cost_usd, fxRate)}})</span>
            <span>This Run: <strong>${{fmtInr(thisRunUsd, fxRate)}}</strong></span>
            <span>Prior Run Cached: <strong style="color:#7dd3fc">${{fmtInr(prevRunUsd, fxRate)}}</strong></span>
          </div>
        </section>

        <section class="kpis">
          <div class="card">
            <div class="kpi-label">Audio (TTS) Full Story Usage</div>
            <div class="kpi-value" style="color:var(--audio-out)">${{fmtInt(usage.audio_total_tokens)}} <span style="font-size:13px;font-weight:500;color:var(--muted)">tok</span></div>
            <div class="kpi-sub">
              <span>In: <strong>${{fmtInt(usage.audio_input_tokens)}}</strong></span>
              <span>Out: <strong>${{fmtInt(usage.audio_output_tokens)}}</strong></span>
              <span>Est: <strong>${{fmtInr(usage.audio_estimated_cost_usd, fxRate)}}</strong></span>
            </div>
          </div>
          <div class="card">
            <div class="kpi-label">Image Full Story Usage</div>
            <div class="kpi-value" style="color:var(--img-out)">${{fmtInt(usage.image_total_tokens)}} <span style="font-size:13px;font-weight:500;color:var(--muted)">tok</span></div>
            <div class="kpi-sub">
              <span>In: <strong>${{fmtInt(usage.image_input_tokens)}}</strong></span>
              <span>Out: <strong>${{fmtInt(usage.image_output_tokens)}}</strong></span>
              <span>Est: <strong>${{fmtInr(usage.image_estimated_cost_usd, fxRate)}}</strong></span>
            </div>
          </div>
          <div class="card">
            <div class="kpi-label">Full Story Cost (INR)</div>
            <div class="kpi-value">${{fmtInr(usage.grand_estimated_cost_usd, fxRate)}}</div>
            <div class="kpi-sub">
              <span>This Run: <strong>${{fmtInr(thisRunUsd, fxRate)}}</strong> (${{fmtInt(newTok)}} tok)</span>
              <span>Prior Run Cached: <strong style="color:#7dd3fc">${{fmtInr(prevRunUsd, fxRate)}}</strong> (${{fmtInt(cachedTok)}} tok)</span>
            </div>
          </div>
          <div class="card">
            <div class="kpi-label">Execution Time (${{parallelLabel}})</div>
            <div class="kpi-value" style="color:var(--green)">${{fmtSec(timing.total_wall_sec)}}</div>
            <div class="kpi-sub">
              <span>Audio: <strong>${{fmtSec(timing.audio_track_sec)}}</strong></span>
              <span>Images: <strong>${{fmtSec(timing.image_track_sec)}}</strong></span>
              <span>${{savedTxt}}</span>
            </div>
          </div>
        </section>

        <section class="grid-2">
          <div class="chart-card">
            <div class="chart-header">
              <div>
                <h2 class="chart-title">Audio (TTS) Input vs Output Tokens</h2>
                <p class="chart-desc">Y-axis: Token Count · X-axis: Scene 1..N &amp; Ending Narration (dashed = cached from previous run)</p>
              </div>
              <div class="legend">
                <span class="legend-item"><span class="swatch" style="background:var(--audio-in)"></span>Input</span>
                <span class="legend-item"><span class="swatch" style="background:var(--audio-out)"></span>Output (Audio)</span>
              </div>
            </div>
            <div id="audioBarChart" class="chart-box"></div>
          </div>

          <div class="chart-card">
            <div class="chart-header">
              <div>
                <h2 class="chart-title">Image Input vs Output Tokens</h2>
                <p class="chart-desc">Y-axis: Token Count · X-axis: Scene 1..N, End Screen &amp; Thumbnail (dashed = cached from previous run)</p>
              </div>
              <div class="legend">
                <span class="legend-item"><span class="swatch" style="background:var(--img-in)"></span>Input (Prompt + Refs)</span>
                <span class="legend-item"><span class="swatch" style="background:var(--img-out)"></span>Output (Image)</span>
              </div>
            </div>
            <div id="imageBarChart" class="chart-box"></div>
          </div>
        </section>

        <section class="chart-card">
          <div class="chart-header">
            <div>
              <h2 class="chart-title">Context Window Size Scene by Scene</h2>
              <p class="chart-desc">Y-axis: Current Context Window Tokens Sent · X-axis: Every Scene, Ending Narration, End Screen &amp; Thumbnail</p>
            </div>
            <div class="legend">
              <span class="legend-item"><span class="swatch" style="background:var(--audio-in)"></span>Audio Context Window (Limit: 8,192)</span>
              <span class="legend-item"><span class="swatch" style="background:var(--img-in)"></span>Image Context Window (Prompt + Previous Reference Images)</span>
            </div>
          </div>
          <div id="contextLineChart" class="chart-box"></div>
        </section>

        <section class="chart-card">
          <div class="chart-header">
            <div>
              <h2 class="chart-title">Per-Stage Token &amp; Context Breakdown (Full Story Telemetry)</h2>
              <p class="chart-desc">Cached rows preserve token counts &amp; INR cost spent in previous unfinished run(s) so full story usage is never lost</p>
            </div>
          </div>
          <div class="table-box">
            <table>
              <thead>
                <tr>
                  <th>Stage</th>
                  <th>Modality</th>
                  <th>Model</th>
                  <th class="num">Refs</th>
                  <th class="num">Input Tokens</th>
                  <th class="num">Output Tokens</th>
                  <th class="num">Total Tokens</th>
                  <th class="num">Context Used</th>
                  <th class="num">Latency</th>
                  <th>Run Source</th>
                  <th class="num">Est. Cost (INR)</th>
                </tr>
              </thead>
              <tbody>
                ${{entries.map((e) => {{
                  const pct = e.context_window_limit > 0 ? ((e.context_window_tokens / e.context_window_limit) * 100).toFixed(1) + "%" : "—";
                  const modBadge = e.modality === "audio" ? '<span class="badge badge-audio">Audio</span>' : '<span class="badge badge-image">Image</span>';
                  const isCached = e.is_cached || e.usage_source === "cached";
                  const srcBadge = isCached
                    ? '<span class="badge badge-cached">Cached (Prev Run)</span>'
                    : e.usage_source === "api"
                      ? '<span class="badge badge-api">API (This Run)</span>'
                      : '<span class="badge badge-est">Est (This Run)</span>';
                  return `<tr>
                    <td><strong>${{e.stage_label}}</strong></td>
                    <td>${{modBadge}}</td>
                    <td><code>${{e.model}}</code></td>
                    <td class="num">${{e.modality === "image" ? e.reference_images_count : "—"}}</td>
                    <td class="num">${{fmtInt(e.input_tokens)}}</td>
                    <td class="num">${{fmtInt(e.output_tokens)}}</td>
                    <td class="num"><strong>${{fmtInt(e.total_tokens)}}</strong></td>
                    <td class="num">${{fmtInt(e.context_window_tokens)}} <span style="color:var(--muted)">(${{pct}})</span></td>
                    <td class="num">${{isCached ? "0.00s (cached)" : fmtSec(e.latency_sec)}}</td>
                    <td>${{srcBadge}}</td>
                    <td class="num"><strong>${{fmtInr(e.estimated_cost_usd, fxRate)}}</strong></td>
                  </tr>`;
                }}).join("")}}
              </tbody>
            </table>
          </div>
        </section>
      `;

      renderGroupedBarSVG(document.getElementById("audioBarChart"), audioEntries, {{
        modality: "audio",
        inColor: "#38bdf8",
        outColor: "#a855f7",
        fxRate,
      }});
      renderGroupedBarSVG(document.getElementById("imageBarChart"), imageEntries, {{
        modality: "image",
        inColor: "#f59e0b",
        outColor: "#ef4444",
        fxRate,
      }});
      renderContextLineSVG(document.getElementById("contextLineChart"), entries);
    }}

    function getActiveRun() {{
      if (activeRunId) {{
        const matched = allRuns.find((r) => r.run_id === activeRunId);
        if (matched) return matched;
        // If this tab is pinned to a brand-new story starting up, do NOT fall back to an older story
        if (pinnedRunId && activeRunId === pinnedRunId) return null;
      }}
      return allRuns[0] || null;
    }}

    function syncSelector() {{
      const sel = document.getElementById("runSelect");
      const refreshBtn = document.getElementById("refreshBtn");
      const hasPendingPinned = Boolean(
        pinnedRunId && expectedStoryName && !allRuns.some((r) => r.run_id === pinnedRunId)
      );
      if (allRuns.length > 1 || BOOTSTRAP.live_api_mode || hasPendingPinned) {{
        sel.style.display = "inline-block";
        const options = [];
        if (hasPendingPinned) {{
          options.push(`<option value="${{escapeHtml(pinnedRunId)}}" ${{activeRunId === pinnedRunId ? "selected" : ""}}>${{escapeHtml(expectedStoryName)}} (Starting...)</option>`);
        }}
        allRuns.forEach((r) => {{
          options.push(`<option value="${{escapeHtml(r.run_id)}}" ${{r.run_id === activeRunId ? "selected" : ""}}>${{escapeHtml(r.story_name)}} (${{escapeHtml(r.run_id)}})</option>`);
        }});
        sel.innerHTML = options.join("");
      }}
      if (BOOTSTRAP.live_api_mode) {{
        refreshBtn.style.display = "inline-block";
      }}
    }}

    document.getElementById("runSelect").addEventListener("change", (e) => {{
      activeRunId = e.target.value;
      userSelectedRun = true;
      pinnedRunId = activeRunId;
      const selected = getActiveRun();
      if (selected && selected.story_name) {{
        expectedStoryName = selected.story_name;
      }}
      try {{
        const url = new URL(window.location.href);
        url.searchParams.set("run_id", activeRunId);
        if (expectedStoryName) url.searchParams.set("story_name", expectedStoryName);
        window.history.replaceState(null, "", url.toString());
      }} catch (_e) {{}}
      renderRun(selected);
    }});

    async function pollRuns() {{
      try {{
        const resp = await fetch("/api/runs", {{ cache: "no-store" }});
        if (!resp.ok) return;
        const fresh = await resp.json();
        allRuns = fresh;

        if (pinnedRunId) {{
          // Keep this story-dedicated tab locked on its story (new or resumed)
          activeRunId = pinnedRunId;
        }} else if (!userSelectedRun) {{
          // Auto-switch unpinned tabs to any actively running story (new or resumed)
          const runningRun = allRuns.find((r) => r.status === "running");
          if (runningRun) {{
            activeRunId = runningRun.run_id;
          }} else if (!allRuns.find((r) => r.run_id === activeRunId) && allRuns.length) {{
            activeRunId = allRuns[0].run_id;
          }}
        }} else if (!allRuns.find((r) => r.run_id === activeRunId) && allRuns.length) {{
          activeRunId = allRuns[0].run_id;
        }}

        syncSelector();
        renderRun(getActiveRun());
      }} catch (_e) {{
        // Ignore transient network errors during reload
      }}
    }}

    document.getElementById("refreshBtn").addEventListener("click", pollRuns);

    syncSelector();
    renderRun(getActiveRun());

    if (BOOTSTRAP.live_api_mode) {{
      document.getElementById("liveBadge").style.display = "inline-flex";
      setInterval(pollRuns, 2000);
    }}
  </script>
</body>
</html>
"""


def write_run_dashboard(
    output_dir: Path,
    result_dict: dict[str, Any],
    *,
    status: str = "completed",
    llm_status: str = "ENDED",
    current_stage: str = "completed",
) -> Path:
    """Write standalone interactive dashboard.html into output/[storyname_date]/."""
    run_id = output_dir.name
    usage = result_dict.get("usage") or {}
    run_record = {
        "run_id": run_id,
        "story_name": result_dict.get("story_name", run_id),
        "created_at": result_dict.get("created_at", ""),
        "status": status,
        "llm_status": llm_status,
        "llm_calls_ended": (llm_status == "ENDED"),
        "current_stage": current_stage,
        "usd_to_inr_rate": usage.get("usd_to_inr_rate"),
        "fx_source": usage.get("fx_source"),
        "result": result_dict,
    }
    html_str = render_dashboard_html(
        [run_record],
        initial_run_id=run_id,
        expected_story_name=result_dict.get("story_name", run_id),
        live_api_mode=False,
    )
    dashboard_path = output_dir / "dashboard.html"
    dashboard_path.write_text(html_str, encoding="utf-8")
    return dashboard_path
