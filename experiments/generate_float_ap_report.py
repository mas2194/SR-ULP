"""Generate self-contained HTML report for FloatBitAP and fp16/bf16 PackedBoolAP benchmarks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def build_float_report_html(data: dict) -> str:
    by_name = {e["name"]: e for e in data["experiments"]}
    bp32 = by_name["bp_adam_fp32"]
    bp16 = by_name["bp_adam_fp16"]
    fp16_ulp = by_name["fp16_ulp_inplace"]
    fp32_ulp = by_name["fp32_ulp_inplace"]
    fp8_ulp16 = by_name["fp8_ulp_fp16fwd"]
    fp8_ulp32 = by_name["fp8_ulp_fp32fwd"]
    u32_fp16 = by_name["u32_pop32_sp_fp16fwd"]
    u8_fp16 = by_name["u8_pop8_sp_fp16fwd"]

    n4096 = data["scaling"]["batch_sweep"][-1]
    fp16u_n4096 = n4096["results"]["fp16_ulp"]["ms_per_step"]
    speedup_vs_bp32_n4096 = n4096["bp_fp32_ms"] / fp16u_n4096
    ratio_vs_bp16_n4096 = fp16u_n4096 / n4096["bp_fp16_ms"]

    payload_json = json.dumps(data)

    return f"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>FloatBitAP (fp8 / fp16 / bf16 / fp32) & fp16 Packed AP Report</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: var(--font-sans, system-ui, -apple-system, sans-serif);
    color: var(--foreground);
    font-size: 13px;
    line-height: 1.45;
  }}
  .stack {{
    display: flex;
    flex-direction: column;
    gap: 10px;
    width: 100%;
  }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 10px;
  }}
  @media (max-width: 560px) {{
    .kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  }}
  .box {{
    background: var(--card);
    color: var(--card-foreground, var(--foreground));
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 13px 15px;
  }}
  .kpi-label {{
    font-size: 11px;
    opacity: 0.72;
    margin-bottom: 4px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }}
  .kpi-val {{
    font-size: 18.5px;
    font-weight: 700;
    font-family: var(--font-mono, ui-monospace, monospace);
    letter-spacing: -0.02em;
  }}
  .kpi-sub {{
    font-size: 10.2px;
    opacity: 0.76;
    margin-top: 3px;
  }}
  .chart-head {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    flex-wrap: wrap;
    gap: 6px;
    margin-bottom: 6px;
  }}
  .chart-title {{ font-size: 13.5px; font-weight: 600; }}
  .chart-note {{ font-size: 10.8px; opacity: 0.72; }}
  .legend {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px 14px;
    margin-top: 7px;
    font-size: 10.8px;
  }}
  .legend-item {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
  }}
  .swatch {{
    width: 10px;
    height: 10px;
    border-radius: 2px;
    display: inline-block;
    flex-shrink: 0;
  }}
  svg.chart {{ width: 100%; display: block; overflow: visible; }}
  .table-wrap {{ overflow-x: auto; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 10.8px;
  }}
  th, td {{
    text-align: left;
    padding: 3px 4.5px;
    border-bottom: 1px solid var(--border);
  }}
  th {{
    font-weight: 600;
    opacity: 0.78;
    font-size: 10px;
    white-space: nowrap;
  }}
  td.num, th.num {{
    text-align: right;
    font-family: var(--font-mono, ui-monospace, monospace);
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
  }}
  tr:last-child td {{ border-bottom: none; }}
  .pill {{
    display: inline-block;
    padding: 1px 5px;
    border-radius: 4px;
    font-size: 9.6px;
    font-weight: 600;
    background: var(--secondary);
    color: var(--secondary-foreground, var(--foreground));
    white-space: nowrap;
  }}
</style>
</head>
<body>
<div class="stack">
  <div class="kpi-grid">
    <div class="box">
      <div class="kpi-label">fp16 ULP (最速 / 0MB)</div>
      <div class="kpi-val" style="color: var(--chart-1);">{fp16_ulp["avg_epoch_sec"]:.3f} s/ep</div>
      <div class="kpi-sub">Best {fp16_ulp["best_test_acc"]*100:.2f}% / Final {fp16_ulp["final_test_acc"]*100:.2f}% / uint8比 {u8_fp16["avg_epoch_sec"]/fp16_ulp["avg_epoch_sec"]:.2f}x</div>
    </div>
    <div class="box">
      <div class="kpi-label">fp8_e4m3fn ULP (1 B/w)</div>
      <div class="kpi-val" style="color: var(--chart-2);">{fp8_ulp16["avg_epoch_sec"]:.3f} s/ep</div>
      <div class="kpi-sub">Best {fp8_ulp16["best_test_acc"]*100:.2f}% (fp32推論 {fp8_ulp32["best_test_acc"]*100:.2f}%) / 状態 {fp8_ulp16["extra_state_mb"]:.2f}MB</div>
    </div>
    <div class="box">
      <div class="kpi-label">fp32 ULP &amp; uint32 fp16演算</div>
      <div class="kpi-val" style="color: var(--chart-4);">{fp32_ulp["best_test_acc"]*100:.2f}% / {u32_fp16["best_test_acc"]*100:.2f}%</div>
      <div class="kpi-sub">fp32U {fp32_ulp["avg_epoch_sec"]:.3f}s(追加0MB) / u32 {u32_fp16["avg_epoch_sec"]:.3f}s</div>
    </div>
    <div class="box">
      <div class="kpi-label">大バッチ N=4096 (対BP32)</div>
      <div class="kpi-val" style="color: var(--chart-3);">{speedup_vs_bp32_n4096:.2f}x vs BP32</div>
      <div class="kpi-sub">{fp16u_n4096:.2f}ms (BP32 {n4096["bp_fp32_ms"]:.2f}ms / BP16の {ratio_vs_bp16_n4096:.2f}x)</div>
    </div>
  </div>

  <div class="box">
    <div class="chart-head">
      <div class="chart-title">MNIST 15エポック 1エポック学習時間 (秒/ep — Apple M5 MPS)</div>
      <div class="chart-note">点線: BP+Adam fp16 ({bp16["avg_epoch_sec"]:.3f}s) &amp; fp32 ({bp32["avg_epoch_sec"]:.3f}s) — ordered_ulp が in-place 更新で最速</div>
    </div>
    <svg id="speed-svg" class="chart" height="270" viewBox="0 0 680 270" preserveAspectRatio="none"></svg>
    <div id="speed-legend" class="legend"></div>
  </div>

  <div class="box">
    <div class="chart-head">
      <div class="chart-title">速度 vs Best Test Accuracy トレードオフ (MNIST 15 Epochs, MPS)</div>
      <div class="chart-note">白抜き丸: bitflip (指数崖で 70〜80%) / 塗り潰し: ordered_ulp (82〜86%) &amp; Packed Popcount (82〜86.5%)</div>
    </div>
    <svg id="scatter-svg" class="chart" height="215" viewBox="0 0 680 215" preserveAspectRatio="none"></svg>
    <div id="scatter-legend" class="legend"></div>
  </div>

  <div class="box">
    <div class="chart-head">
      <div class="chart-title">スケーリング: 対 BP+Adam (fp32 = 1.0x 破線) ステップ所要時間倍率</div>
      <div class="chart-note">バッチ N≥512 では fp16_ulp / fp8_ulp_fp16fwd / u8_sp_fp16fwd 全てが BP+Adam(fp32) を上回る (0.68x = 1.46倍速)</div>
    </div>
    <svg id="scaling-svg" class="chart" height="200" viewBox="0 0 680 200" preserveAspectRatio="none"></svg>
    <div id="scaling-legend" class="legend"></div>
  </div>

  <div class="box">
    <div class="chart-head">
      <div class="chart-title">全 22 条件サマリー (MNIST 784→500→500→10, bs=128, 15 Epochs, MPS)</div>
      <div class="chart-note">追加RAM=0.00MB は param.data をそのまま in-place 更新（オプティマイザ追加状態ゼロ）</div>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>手法</th>
            <th>重み / 演算型</th>
            <th>モード</th>
            <th class="num">追加RAM</th>
            <th class="num">秒/ep</th>
            <th class="num">対BP32</th>
            <th class="num">対BP16</th>
            <th class="num">Best</th>
            <th class="num">Final</th>
          </tr>
        </thead>
        <tbody id="summary-tbody"></tbody>
      </table>
    </div>
  </div>
</div>

<script>
const DATA = {payload_json};
const byName = Object.fromEntries(DATA.experiments.map(e => [e.name, e]));

function svgEl(tag, attrs = {{}}) {{
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
  return el;
}}

(function renderSpeed() {{
  const svg = document.getElementById("speed-svg");
  const legend = document.getElementById("speed-legend");
  const rows = [
    {{ key: "bp_adam_fp16", label: "BP + Adam (fp16, eps=1e-4)", color: "var(--muted-foreground, var(--foreground))" }},
    {{ key: "bp_adam_bf16", label: "BP + Adam (bf16, eps=1e-5)", color: "var(--muted-foreground, var(--foreground))" }},
    {{ key: "bp_adam_fp32", label: "BP + Adam (fp32 基準)", color: "var(--foreground)" }},
    {{ key: "fp16_ulp_inplace", label: "fp16 ordered_ulp (in-place)", color: "var(--chart-1)" }},
    {{ key: "bf16_ulp_inplace", label: "bf16 ordered_ulp (in-place)", color: "var(--chart-1)" }},
    {{ key: "fp8_ulp_fp16fwd", label: "fp8_e4m3 ordered_ulp (fp16 fwd)", color: "var(--chart-2)" }},
    {{ key: "fp8_ulp_fp32fwd", label: "fp8_e4m3 ordered_ulp (fp32 fwd)", color: "var(--chart-2)" }},
    {{ key: "fp16_bitflip_unif_inplace", label: "fp16 bitflip (in-place)", color: "var(--chart-3)" }},
    {{ key: "u16_pop16_sp_fp16fwd", label: "uint16 Pop16 sparse (fp16 fwd)", color: "var(--chart-4)" }},
    {{ key: "fp32_ulp_inplace", label: "fp32 ordered_ulp (in-place)", color: "var(--chart-1)" }},
    {{ key: "u8_pop8_sp_fp16fwd", label: "uint8 Pop8 sparse (fp16 fwd)", color: "var(--chart-4)" }},
    {{ key: "u8_pop8_sp_fp32fwd", label: "uint8 Pop8 sparse (fp32 fwd)", color: "var(--chart-5)" }},
    {{ key: "fp8_bitflip_unif_fp16fwd", label: "fp8_e4m3 bitflip (fp16 fwd)", color: "var(--chart-3)" }},
    {{ key: "fp32_bitflip_unif_inplace", label: "fp32 bitflip (in-place)", color: "var(--chart-3)" }},
    {{ key: "u32_pop32_sp_fp16fwd", label: "uint32 Pop32 sparse (fp16 fwd)", color: "var(--chart-4)" }},
    {{ key: "u32_red32_invw_sp_fp16fwd", label: "uint32 Red32 inv_w (fp16 fwd)", color: "var(--chart-4)" }},
  ].filter(r => byName[r.key]);

  const W = 680, H = 270;
  const pad = {{ l: 204, r: 96, t: 10, b: 20 }};
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;
  const maxS = 1.25;
  const xPos = v => pad.l + (v / maxS) * pw;

  for (let v = 0; v <= maxS + 0.01; v += 0.25) {{
    const x = xPos(v);
    svg.appendChild(svgEl("line", {{ x1: x, y1: pad.t, x2: x, y2: H - pad.b, stroke: "var(--border)", "stroke-width": 1 }}));
    const lbl = svgEl("text", {{ x, y: H - 5, "text-anchor": "middle", fill: "var(--foreground)", opacity: 0.72, "font-size": 9.8 }});
    lbl.textContent = v.toFixed(2) + "s";
    svg.appendChild(lbl);
  }}

  const bp16X = xPos(byName["bp_adam_fp16"].avg_epoch_sec);
  const bp32X = xPos(byName["bp_adam_fp32"].avg_epoch_sec);
  svg.appendChild(svgEl("line", {{ x1: bp16X, y1: pad.t, x2: bp16X, y2: H - pad.b, stroke: "var(--foreground)", "stroke-width": 1.1, "stroke-dasharray": "3,3", opacity: 0.55 }}));
  svg.appendChild(svgEl("line", {{ x1: bp32X, y1: pad.t, x2: bp32X, y2: H - pad.b, stroke: "var(--foreground)", "stroke-width": 1.2, "stroke-dasharray": "5,3", opacity: 0.65 }}));

  const slotH = ph / rows.length;
  const barH = Math.max(7.5, slotH * 0.65);
  rows.forEach((r, i) => {{
    const e = byName[r.key];
    const cy = pad.t + slotH * (i + 0.5);
    const lbl = svgEl("text", {{ x: pad.l - 7, y: cy + 3.4, "text-anchor": "end", fill: "var(--foreground)", opacity: 0.9, "font-size": 9.8 }});
    lbl.textContent = r.label;
    svg.appendChild(lbl);

    const wB = (e.avg_epoch_sec / maxS) * pw;
    svg.appendChild(svgEl("rect", {{ x: pad.l, y: cy - barH / 2, width: wB, height: barH, rx: 2.5, fill: r.color, opacity: 0.9 }}));

    const valTxt = svgEl("text", {{
      x: pad.l + wB + 5, y: cy + 3.4, fill: "var(--foreground)", opacity: 0.9,
      "font-size": 9.4, "font-family": "var(--font-mono, monospace)",
      style: "paint-order:stroke;stroke:var(--card);stroke-width:3px;"
    }});
    valTxt.textContent = `${{e.avg_epoch_sec.toFixed(3)}}s (${{(e.best_test_acc*100).toFixed(1)}}%)`;
    svg.appendChild(valTxt);
  }});

  [
    ["FloatBit ordered_ulp (追加0MB)", "var(--chart-1)"],
    ["Float8 e4m3fn ordered_ulp", "var(--chart-2)"],
    ["FloatBit bitflip", "var(--chart-3)"],
    ["uint8/16/32 (fp16演算)", "var(--chart-4)"],
    ["uint8 (fp32演算)", "var(--chart-5)"],
  ].forEach(([text, color]) => {{
    const item = document.createElement("div");
    item.className = "legend-item";
    item.innerHTML = `<span class="swatch" style="background:${{color}};"></span><span>${{text}}</span>`;
    legend.appendChild(item);
  }});
}})();

(function renderScatter() {{
  const svg = document.getElementById("scatter-svg");
  const legend = document.getElementById("scatter-legend");
  const W = 680, H = 215;
  const pad = {{ l: 44, r: 22, t: 14, b: 26 }};
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;

  const minX = 0.2, maxX = 1.15;
  const minY = 68, maxY = 100;
  const xPos = v => pad.l + ((v - minX) / (maxX - minX)) * pw;
  const yPos = v => pad.t + ((maxY - v) / (maxY - minY)) * ph;

  for (let v = 70; v <= 100; v += 10) {{
    const y = yPos(v);
    svg.appendChild(svgEl("line", {{ x1: pad.l, y1: y, x2: W - pad.r, y2: y, stroke: "var(--border)", "stroke-width": 1 }}));
    const lbl = svgEl("text", {{ x: pad.l - 6, y: y + 3.5, "text-anchor": "end", fill: "var(--foreground)", opacity: 0.72, "font-size": 9.8 }});
    lbl.textContent = v + "%";
    svg.appendChild(lbl);
  }}
  for (let v = 0.2; v <= 1.16; v += 0.1) {{
    const x = xPos(v);
    svg.appendChild(svgEl("line", {{ x1: x, y1: pad.t, x2: x, y2: H - pad.b, stroke: "var(--border)", "stroke-width": 1, opacity: 0.42 }}));
    const lbl = svgEl("text", {{ x, y: H - 6, "text-anchor": "middle", fill: "var(--foreground)", opacity: 0.8, "font-size": 9.6 }});
    lbl.textContent = v.toFixed(1) + "s";
    svg.appendChild(lbl);
  }}

  const getStyle = e => {{
    if (e.kind === "bp_adam") return {{ col: "var(--foreground)", hollow: false }};
    if (e.kind === "packed") return {{ col: e.compute_dtype === "float16" ? "var(--chart-4)" : "var(--chart-5)", hollow: false }};
    if (e.mode.startsWith("bitflip")) return {{ col: "var(--chart-3)", hollow: true }};
    if (e.weight_dtype === "float8_e4m3fn") return {{ col: "var(--chart-2)", hollow: false }};
    return {{ col: "var(--chart-1)", hollow: false }};
  }};

  const labelOffsets = {{
    "bp_adam_fp16": [-8, 13, "middle", "BP fp16 (98.3%)"],
    "bp_adam_fp32": [9, 3, "start", "BP fp32 (98.2%)"],
    "fp16_ulp_inplace": [-22, -10, "end", "fp16 ULP (86.0%)"],
    "bf16_ulp_inplace": [-14, 10, "end", "bf16 ULP (84.6%)"],
    "fp8_ulp_fp16fwd": [-14, 26, "end", "fp8 ULP fp16fwd (82.2%)"],
    "fp8_ulp_fp32fwd": [46, 10, "start", "fp8 ULP fp32fwd (83.8%)"],
    "fp32_ulp_inplace": [16, -24, "start", "fp32 ULP (84.7%)"],
    "u16_pop16_sp_fp16fwd": [46, -12, "start", "u16 Pop16 fp16fwd (83.1%)"],
    "u32_pop32_sp_fp32fwd": [8, -10, "start", "u32 Pop32 fp32fwd (86.5%)"],
    "u32_pop32_sp_fp16fwd": [8, 12, "start", "u32 Pop32 fp16fwd (86.1%)"],
    "fp8_bitflip_unif_fp16fwd": [14, 12, "start", "fp8 bitflip (80.1%)"],
    "fp16_bitflip_unif_inplace": [-9, 4, "end", "fp16 bitflip (74.7%)"],
    "bf16_bitflip_unif_inplace": [8, 4, "start", "bf16 bitflip (70.4%)"],
    "fp32_bitflip_unif_inplace": [8, 4, "start", "fp32 bitflip (72.7%)"],
  }};

  DATA.experiments.forEach(e => {{
    const acc = e.best_test_acc * 100;
    if (acc < minY || e.avg_epoch_sec > maxX) return;
    const x = xPos(e.avg_epoch_sec);
    const y = yPos(acc);
    const st = getStyle(e);
    svg.appendChild(svgEl("circle", {{
      cx: x, cy: y, r: e.kind === "bp_adam" ? 4.6 : 4.2,
      fill: st.hollow ? "var(--card)" : st.col,
      stroke: st.col, "stroke-width": 1.9,
    }}));
    if (labelOffsets[e.name]) {{
      const [dx, dy, anchor, text] = labelOffsets[e.name];
      if (Math.hypot(dx, dy) > 15) {{
        svg.appendChild(svgEl("line", {{
          x1: x, y1: y, x2: x + dx * 0.72, y2: y + dy * 0.78,
          stroke: "var(--muted-foreground, var(--foreground))", "stroke-width": 0.9, opacity: 0.58
        }}));
      }}
      const t = svgEl("text", {{
        x: x + dx, y: y + dy, "text-anchor": anchor,
        fill: "var(--foreground)", opacity: 0.92, "font-size": 8.9,
        style: "paint-order:stroke;stroke:var(--card);stroke-width:3px;"
      }});
      t.textContent = text;
      svg.appendChild(t);
    }}
  }});

  [
    ["Float16/BF16/FP32 ULP", "var(--chart-1)", false],
    ["Float8 e4m3 ULP", "var(--chart-2)", false],
    ["Float bitflip (白抜き)", "var(--chart-3)", true],
    ["uint8/16/32 (fp16演算)", "var(--chart-4)", false],
    ["uint8/16/32 (fp32演算)", "var(--chart-5)", false],
  ].forEach(([text, color, hollow]) => {{
    const item = document.createElement("div");
    item.className = "legend-item";
    const sw = hollow ? `border:2px solid ${{color}};background:transparent;` : `background:${{color}};`;
    item.innerHTML = `<span class="swatch" style="border-radius:50%;${{sw}}"></span><span>${{text}}</span>`;
    legend.appendChild(item);
  }});
}})();

(function renderScaling() {{
  const svg = document.getElementById("scaling-svg");
  const legend = document.getElementById("scaling-legend");
  const W = 680, H = 200;
  const panels = [
    {{ key: "depth_sweep", title: "深さ L (H=512, N=128)", xLabel: r => "L" + r.depth }},
    {{ key: "width_sweep", title: "幅 H (L=4, N=128)", xLabel: r => r.width >= 1024 ? (r.width/1024)+"K" : String(r.width) }},
    {{ key: "batch_sweep", title: "バッチ N (L=4, H=1024)", xLabel: r => String(r.batch_size) }},
  ];
  const linesSpec = [
    {{ m: "bp_adam_fp16", label: "BP + Adam (fp16)", color: "var(--foreground)", dash: "2,2" }},
    {{ m: "fp16_ulp", label: "fp16 ordered_ulp (追加0MB)", color: "var(--chart-1)", dash: "" }},
    {{ m: "fp8_ulp_fp16fwd", label: "fp8_e4m3 ULP (fp16 fwd)", color: "var(--chart-2)", dash: "" }},
    {{ m: "u8_sp_fp16fwd", label: "uint8 sparse (fp16 fwd)", color: "var(--chart-4)", dash: "" }},
    {{ m: "u32_sp_fp16fwd", label: "uint32 sparse (fp16 fwd)", color: "var(--chart-3)", dash: "" }},
    {{ m: "fp32_ulp", label: "fp32 ordered_ulp (追加0MB)", color: "var(--chart-5)", dash: "4,2" }},
  ];

  const panelW = 192, gap = 28, leftPad = 36, topPad = 24, botPad = 24;
  const ph = H - topPad - botPad;
  const maxRatio = 3.0;
  const yPos = ratio => topPad + ((maxRatio - Math.min(ratio, maxRatio)) / maxRatio) * ph;

  panels.forEach((pSpec, pi) => {{
    const rows = DATA.scaling[pSpec.key];
    const px0 = leftPad + pi * (panelW + gap);
    const px1 = px0 + panelW;

    const ttl = svgEl("text", {{ x: px0 + panelW / 2, y: 13, "text-anchor": "middle", fill: "var(--foreground)", "font-size": 10.6, "font-weight": 600 }});
    ttl.textContent = pSpec.title;
    svg.appendChild(ttl);

    [0.5, 1.0, 1.5, 2.0, 2.5, 3.0].forEach(r => {{
      const y = yPos(r);
      svg.appendChild(svgEl("line", {{
        x1: px0, y1: y, x2: px1, y2: y,
        stroke: r === 1.0 ? "var(--foreground)" : "var(--border)",
        "stroke-width": r === 1.0 ? 1.3 : 1,
        "stroke-dasharray": r === 1.0 ? "4,3" : "",
        opacity: r === 1.0 ? 0.72 : 0.85,
      }}));
      if (pi === 0 && (r === 0.5 || r === 1.0 || r === 2.0 || r === 3.0)) {{
        const yl = svgEl("text", {{ x: px0 - 5, y: y + 3.4, "text-anchor": "end", fill: "var(--foreground)", opacity: 0.75, "font-size": 9.3 }});
        yl.textContent = r.toFixed(1) + "x";
        svg.appendChild(yl);
      }}
    }});

    const xAt = i => px0 + (i / (rows.length - 1)) * panelW;
    rows.forEach((row, i) => {{
      const x = xAt(i);
      const xl = svgEl("text", {{ x, y: H - 6, "text-anchor": "middle", fill: "var(--foreground)", opacity: 0.8, "font-size": 9.4 }});
      xl.textContent = pSpec.xLabel(row);
      svg.appendChild(xl);
    }});

    linesSpec.forEach(ls => {{
      const pts = [];
      rows.forEach((row, i) => {{
        const c = row.results[ls.m];
        if (c && c.ms_per_step !== null && row.bp_fp32_ms) {{
          pts.push([xAt(i), yPos(c.ms_per_step / row.bp_fp32_ms), c.ms_per_step / row.bp_fp32_ms]);
        }}
      }});
      if (!pts.length) return;
      const d = pts.map((pt, idx) => `${{idx === 0 ? "M" : "L"}}${{pt[0].toFixed(1)}},${{pt[1].toFixed(1)}}`).join(" ");
      const attrs = {{ d, fill: "none", stroke: ls.color, "stroke-width": 1.9, "stroke-linecap": "round" }};
      if (ls.dash) attrs["stroke-dasharray"] = ls.dash;
      svg.appendChild(svgEl("path", attrs));
      pts.forEach(pt => svg.appendChild(svgEl("circle", {{ cx: pt[0], cy: pt[1], r: 2.3, fill: ls.color }})));

      const lastPt = pts[pts.length - 1];
      if ((pi === 2 && (ls.m === "fp16_ulp" || ls.m === "bp_adam_fp16")) || (pi === 1 && ls.m === "fp8_ulp_fp16fwd")) {{
        const dy = ls.m === "fp16_ulp" ? -7 : 12;
        const tag = svgEl("text", {{
          x: lastPt[0] - 4, y: lastPt[1] + dy, "text-anchor": "end",
          fill: ls.color, "font-size": 8.6, "font-family": "var(--font-mono, monospace)",
          style: "paint-order:stroke;stroke:var(--card);stroke-width:3px;"
        }});
        tag.textContent = lastPt[2].toFixed(2) + "x";
        svg.appendChild(tag);
      }}
    }});
  }});

  linesSpec.forEach(ls => {{
    const item = document.createElement("div");
    item.className = "legend-item";
    item.innerHTML = `<span class="swatch" style="background:${{ls.color}};"></span><span>${{ls.label}}</span>`;
    legend.appendChild(item);
  }});
}})();

(function renderTable() {{
  const tbody = document.getElementById("summary-tbody");
  const bp32Sec = byName["bp_adam_fp32"].avg_epoch_sec;
  const bp16Sec = byName["bp_adam_fp16"].avg_epoch_sec;

  for (const e of DATA.experiments) {{
    const tr = document.createElement("tr");
    const extraStr = e.extra_state_mb === 0 ? "0.00 MB" : `${{e.extra_state_mb.toFixed(2)}} MB`;
    tr.innerHTML = `
      <td>${{e.name}}</td>
      <td><span class="pill">${{e.weight_dtype}} / ${{e.compute_dtype}}</span></td>
      <td>${{e.mode}}</td>
      <td class="num">${{extraStr}}</td>
      <td class="num">${{e.avg_epoch_sec.toFixed(3)}}s</td>
      <td class="num">${{(e.avg_epoch_sec / bp32Sec).toFixed(2)}}x</td>
      <td class="num">${{(e.avg_epoch_sec / bp16Sec).toFixed(2)}}x</td>
      <td class="num">${{(e.best_test_acc * 100).toFixed(2)}}%</td>
      <td class="num">${{(e.final_test_acc * 100).toFixed(2)}}%</td>
    `;
    tbody.appendChild(tr);
  }}
}})();
</script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("results/mnist_float_ap_results.json"))
    parser.add_argument("--output", type=Path, default=Path("results/mnist_float_ap_report.html"))
    args = parser.parse_args()

    data = json.loads(args.input.read_text(encoding="utf-8"))
    args.output.write_text(build_float_report_html(data), encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
