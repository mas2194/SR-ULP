"""Generate self-contained HTML report for uint8/uint16/uint32 bit-packed AP benchmarks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def build_packed_report_html(data: dict) -> str:
    exps_by_name = {e["name"]: e for e in data["experiments"]}
    bp = exps_by_name["bp_adam_fp32"]
    u8_red = exps_by_name["u8_red8_unif_sparse"]
    u8_pop = exps_by_name["u8_pop8_sparse"]
    u16_pop = exps_by_name["u16_pop16_sparse"]
    u32_pop = exps_by_name["u32_pop32_sparse"]
    b8 = exps_by_name["bool3d_pop8"]
    b16 = exps_by_name["bool3d_pop16"]
    b32 = exps_by_name["bool3d_pop32"]

    batch_rows = data["scaling"]["batch_sweep"]
    n4096 = batch_rows[-1]
    u8_n4096_ratio = n4096["results"]["u8_sparse"]["ms_per_step"] / n4096["bp_ms"]

    payload_json = json.dumps(data)

    return f"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Bit-Packed Bool AP (uint8 / uint16 / uint32) Speed & Accuracy Report</title>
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
    padding: 14px 16px;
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
    font-size: 19px;
    font-weight: 700;
    font-family: var(--font-mono, ui-monospace, monospace);
    letter-spacing: -0.02em;
  }}
  .kpi-sub {{
    font-size: 10.5px;
    opacity: 0.75;
    margin-top: 3px;
  }}
  .chart-head {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 8px;
  }}
  .chart-title {{ font-size: 13.5px; font-weight: 600; }}
  .chart-note {{ font-size: 11px; opacity: 0.72; }}
  .legend {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px 14px;
    margin-top: 8px;
    font-size: 11px;
  }}
  .legend-item {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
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
    font-size: 11px;
  }}
  th, td {{
    text-align: left;
    padding: 3.5px 5px;
    border-bottom: 1px solid var(--border);
  }}
  th {{
    font-weight: 600;
    opacity: 0.78;
    font-size: 10.2px;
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
    font-size: 9.8px;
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
      <div class="kpi-label">uint8 sparse (8b 最速)</div>
      <div class="kpi-val" style="color: var(--chart-1);">{u8_red["avg_epoch_sec"]:.3f} s/ep</div>
      <div class="kpi-sub">Bool3D比 {b8["avg_epoch_sec"]/u8_red["avg_epoch_sec"]:.2f}x 速 / Best {u8_red["best_test_acc"]*100:.2f}% / {u8_red["state_mb"]:.2f}MB</div>
    </div>
    <div class="box">
      <div class="kpi-label">uint16 sparse (16b)</div>
      <div class="kpi-val" style="color: var(--chart-2);">{u16_pop["avg_epoch_sec"]:.3f} s/ep</div>
      <div class="kpi-sub">Bool3D比 {b16["avg_epoch_sec"]/u16_pop["avg_epoch_sec"]:.2f}x 速 / Best {u16_pop["best_test_acc"]*100:.2f}% / {u16_pop["state_mb"]:.2f}MB</div>
    </div>
    <div class="box">
      <div class="kpi-label">uint32 sparse (32b 最良)</div>
      <div class="kpi-val" style="color: var(--chart-4);">{u32_pop["best_test_acc"]*100:.2f}%</div>
      <div class="kpi-sub">{u32_pop["avg_epoch_sec"]:.3f} s/ep (Bool3D比 {b32["avg_epoch_sec"]/u32_pop["avg_epoch_sec"]:.2f}x) / {u32_pop["state_mb"]:.2f}MB</div>
    </div>
    <div class="box">
      <div class="kpi-label">大バッチ時 (N=4096)</div>
      <div class="kpi-val" style="color: var(--chart-3);">{u8_n4096_ratio:.2f}x BP</div>
      <div class="kpi-sub">BP {bp["avg_epoch_sec"]:.3f}s/ep に対し MNIST は {u8_pop["avg_epoch_sec"]/bp["avg_epoch_sec"]:.2f}x (状態RAM 1/8)</div>
    </div>
  </div>

  <div class="box">
    <div class="chart-head">
      <div class="chart-title">MNIST 15エポック 1エポック学習時間比較 (秒/ep — 短いほど高速, Apple M5 MPS)</div>
      <div class="chart-note">参照点線: BP + Adam ({bp["avg_epoch_sec"]:.3f} s/ep) — 状態メモリは全bit幅で Bool3D の 1/8</div>
    </div>
    <svg id="speed-svg" class="chart" height="285" viewBox="0 0 680 285" preserveAspectRatio="none"></svg>
    <div id="speed-legend" class="legend"></div>
  </div>

  <div class="box">
    <div class="chart-head">
      <div class="chart-title">速度 vs Best Test Accuracy トレードオフ (MNIST 15 Epochs, MPS)</div>
      <div class="chart-note">左上ほど高速度・高精度 — Calibrated sparse_1bit が全 bit 幅でパレート最前線</div>
    </div>
    <svg id="scatter-svg" class="chart" height="230" viewBox="0 0 680 230" preserveAspectRatio="none"></svg>
    <div id="scatter-legend" class="legend"></div>
  </div>

  <div class="box">
    <div class="chart-head">
      <div class="chart-title">スケーリング特性: BP+Adam 比ステップ所要時間倍率 (対 BP=1.0x 破線)</div>
      <div class="chart-note">3D bool (32b) は H=4096 で作業メモリ過大(4.8GB)のためスキップ / uint32 は 140MB で動作</div>
    </div>
    <svg id="scaling-svg" class="chart" height="210" viewBox="0 0 680 210" preserveAspectRatio="none"></svg>
    <div id="scaling-legend" class="legend"></div>
  </div>

  <div class="box">
    <div class="chart-head">
      <div class="chart-title">全条件サマリー (MNIST 784→500→500→10, bs=128, 15 Epochs, MPS)</div>
      <div class="chart-note">対Bool倍率は同 bit 幅 (8 / 16 / 32b) の 3D BoolFlipAP との速度比</div>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>手法</th>
            <th>Dtype</th>
            <th>符号化 / サンプル</th>
            <th class="num">RAM</th>
            <th class="num">秒/ep</th>
            <th class="num">対BP</th>
            <th class="num">対Bool</th>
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

(function renderSpeedBars() {{
  const svg = document.getElementById("speed-svg");
  const legend = document.getElementById("speed-legend");
  const rows = [
    {{ key: "bp_adam_fp32", label: "BP + Adam (float32 基準)", color: "var(--muted-foreground, var(--foreground))" }},
    {{ key: "u8_red8_unif_sparse", label: "uint8 Redundant 8b (sparse)", color: "var(--chart-1)" }},
    {{ key: "u8_pop8_sparse", label: "uint8 Popcount 8b (sparse)", color: "var(--chart-1)" }},
    {{ key: "u16_pop8_sparse", label: "uint16 Popcount 8b (sparse)", color: "var(--chart-2)" }},
    {{ key: "u16_pop16_sparse", label: "uint16 Popcount 16b (sparse)", color: "var(--chart-2)" }},
    {{ key: "u32_pop8_sparse", label: "uint32 Popcount 8b (sparse)", color: "var(--chart-4)" }},
    {{ key: "u32_pop32_sparse", label: "uint32 Popcount 32b (sparse)", color: "var(--chart-4)" }},
    {{ key: "u16_pop16_stoch_sparse", label: "uint16 Pop16 stoch (sparse)", color: "var(--chart-2)" }},
    {{ key: "u32_red32_invw_sparse", label: "uint32 Redundant 32b (sparse)", color: "var(--chart-4)" }},
    {{ key: "bool3d_pop8", label: "旧 Bool3D Popcount 8b", color: "var(--warning)" }},
    {{ key: "u8_pop8_dyadic", label: "uint8 Popcount 8b (dyadic)", color: "var(--chart-3)" }},
    {{ key: "u16_pop16_dyadic", label: "uint16 Popcount 16b (dyadic)", color: "var(--chart-3)" }},
    {{ key: "bool3d_pop16", label: "旧 Bool3D Popcount 16b", color: "var(--warning)" }},
    {{ key: "u32_pop32_dyadic", label: "uint32 Popcount 32b (dyadic)", color: "var(--chart-3)" }},
    {{ key: "bool3d_pop32", label: "旧 Bool3D Popcount 32b", color: "var(--destructive)" }},
  ].filter(r => byName[r.key]);

  const W = 680, H = 285;
  const pad = {{ l: 196, r: 92, t: 10, b: 20 }};
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;
  const maxS = 4.0;
  const xPos = v => pad.l + (v / maxS) * pw;
  const bpSec = byName["bp_adam_fp32"].avg_epoch_sec;

  for (let v = 0; v <= maxS + 0.01; v += 0.5) {{
    const x = xPos(v);
    svg.appendChild(svgEl("line", {{ x1: x, y1: pad.t, x2: x, y2: H - pad.b, stroke: "var(--border)", "stroke-width": 1 }}));
    const lbl = svgEl("text", {{ x, y: H - 5, "text-anchor": "middle", fill: "var(--foreground)", opacity: 0.72, "font-size": 10 }});
    lbl.textContent = v.toFixed(1) + "s";
    svg.appendChild(lbl);
  }}

  const bpX = xPos(bpSec);
  svg.appendChild(svgEl("line", {{ x1: bpX, y1: pad.t, x2: bpX, y2: H - pad.b, stroke: "var(--foreground)", "stroke-width": 1.3, "stroke-dasharray": "4,3", opacity: 0.65 }}));

  const slotH = ph / rows.length;
  const barH = Math.max(8, slotH * 0.66);
  const boolRef = {{ 8: byName["bool3d_pop8"].avg_epoch_sec, 16: byName["bool3d_pop16"].avg_epoch_sec, 32: byName["bool3d_pop32"].avg_epoch_sec }};

  rows.forEach((r, i) => {{
    const e = byName[r.key];
    const cy = pad.t + slotH * (i + 0.5);
    const lbl = svgEl("text", {{ x: pad.l - 7, y: cy + 3.5, "text-anchor": "end", fill: "var(--foreground)", opacity: 0.9, "font-size": 10.1 }});
    lbl.textContent = r.label;
    svg.appendChild(lbl);

    const wB = (e.avg_epoch_sec / maxS) * pw;
    svg.appendChild(svgEl("rect", {{ x: pad.l, y: cy - barH / 2, width: wB, height: barH, rx: 2.5, fill: r.color, opacity: 0.9 }}));

    const bRef = boolRef[e.n_bits];
    const spdStr = (e.kind === "packed" && bRef)
      ? `${{e.avg_epoch_sec.toFixed(3)}}s (${{(bRef / e.avg_epoch_sec).toFixed(2)}}x)`
      : `${{e.avg_epoch_sec.toFixed(3)}}s`;
    const valTxt = svgEl("text", {{
      x: pad.l + wB + 5, y: cy + 3.5, fill: "var(--foreground)", opacity: 0.9,
      "font-size": 9.8, "font-family": "var(--font-mono, monospace)",
      style: "paint-order:stroke;stroke:var(--card);stroke-width:3px;"
    }});
    valTxt.textContent = spdStr;
    svg.appendChild(valTxt);
  }});

  [
    ["uint8 (1 B/w)", "var(--chart-1)"],
    ["uint16 (2 B/w)", "var(--chart-2)"],
    ["uint32 (4 B/w)", "var(--chart-4)"],
    ["exact_dyadic", "var(--chart-3)"],
    ["旧 Bool3D (8/16/32 B/w)", "var(--warning)"],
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
  const W = 680, H = 230;
  const pad = {{ l: 46, r: 24, t: 16, b: 28 }};
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;

  const maxX = 4.0;
  const minY = 60, maxY = 100;
  const xPos = v => pad.l + (v / maxX) * pw;
  const yPos = v => pad.t + ((maxY - v) / (maxY - minY)) * ph;

  for (let v = 60; v <= 100; v += 10) {{
    const y = yPos(v);
    svg.appendChild(svgEl("line", {{ x1: pad.l, y1: y, x2: W - pad.r, y2: y, stroke: "var(--border)", "stroke-width": 1 }}));
    const lbl = svgEl("text", {{ x: pad.l - 7, y: y + 3.5, "text-anchor": "end", fill: "var(--foreground)", opacity: 0.72, "font-size": 10 }});
    lbl.textContent = v + "%";
    svg.appendChild(lbl);
  }}
  for (let v = 0; v <= 4.01; v += 0.5) {{
    const x = xPos(v);
    svg.appendChild(svgEl("line", {{ x1: x, y1: pad.t, x2: x, y2: H - pad.b, stroke: "var(--border)", "stroke-width": 1, opacity: 0.45 }}));
    const lbl = svgEl("text", {{ x, y: H - 7, "text-anchor": "middle", fill: "var(--foreground)", opacity: 0.8, "font-size": 10 }});
    lbl.textContent = v.toFixed(1) + "s/ep";
    svg.appendChild(lbl);
  }}

  const colorMap = {{
    bp_adam: "var(--foreground)",
    bool3d: "var(--warning)",
    uint8: "var(--chart-1)",
    uint16: "var(--chart-2)",
    uint32: "var(--chart-4)",
  }};

  // Connect same-bitwidth Bool3D -> Packed sparse arrows to highlight dual improvement
  [
    ["bool3d_pop8", "u8_pop8_sparse", "var(--chart-1)"],
    ["bool3d_pop16", "u16_pop16_sparse", "var(--chart-2)"],
    ["bool3d_pop32", "u32_pop32_sparse", "var(--chart-4)"],
  ].forEach(([aKey, bKey, col]) => {{
    const a = byName[aKey], b = byName[bKey];
    svg.appendChild(svgEl("line", {{
      x1: xPos(a.avg_epoch_sec), y1: yPos(a.best_test_acc * 100),
      x2: xPos(b.avg_epoch_sec), y2: yPos(b.best_test_acc * 100),
      stroke: col, "stroke-width": 1.6, "stroke-dasharray": "3,2", opacity: 0.75,
    }}));
  }});

  // Custom non-overlapping label positions [targetOffsetX, targetOffsetY, anchor, text]
  const labelOffsets = {{
    "bp_adam_fp32": [9, 4, "start", "BP+Adam (98.2%)"],
    "u8_red8_unif_sparse": [-9, -18, "end", "u8 Red8 sp (82.5%)"],
    "u8_pop8_sparse": [-9, 4, "end", "u8 Pop8 sp (82.4%)"],
    "u16_pop16_sparse": [-9, -28, "end", "u16 Pop16 sp (83.7%)"],
    "u32_pop32_sparse": [8, -14, "start", "u32 Pop32 sp (86.5%)"],
    "u32_red32_invw_sparse": [10, 14, "start", "u32 Red32 sp (84.3%)"],
    "u16_pop16_dyadic": [0, -14, "middle", "u16 Pop16 dy (82.7%)"],
    "u32_pop32_dyadic": [8, -10, "start", "u32 Pop32 dy (84.8%)"],
    "bool3d_pop8": [-8, 12, "end", "Bool3D 8b (77.6%)"],
    "bool3d_pop16": [8, 12, "start", "Bool3D 16b (83.0%)"],
    "bool3d_pop32": [-8, -9, "end", "Bool3D 32b (79.2%)"],
    "u8_gray8_xor_exp_dyadic": [-8, 13, "end", "u8 Gray8+XOR (77.1%)"],
    "u16_bin16_exp_dyadic": [8, 4, "start", "u16 Bin16 exp (77.0%)"],
  }};

  DATA.experiments.forEach(e => {{
    const acc = e.best_test_acc * 100;
    if (acc < minY) return;
    const x = xPos(e.avg_epoch_sec);
    const y = yPos(acc);
    const col = e.kind === "packed" ? colorMap[e.pack_dtype] : colorMap[e.kind];
    const isDyadic = e.flip_sampling === "exact_dyadic";
    svg.appendChild(svgEl("circle", {{
      cx: x, cy: y, r: e.kind === "bp_adam" ? 4.8 : 4.2,
      fill: isDyadic ? "var(--card)" : col,
      stroke: col, "stroke-width": 1.9,
    }}));
    if (labelOffsets[e.name]) {{
      const [dx, dy, anchor, text] = labelOffsets[e.name];
      if (Math.hypot(dx, dy) > 15) {{
        svg.appendChild(svgEl("line", {{
          x1: x, y1: y, x2: x + dx * 0.72, y2: y + dy * 0.78,
          stroke: "var(--muted-foreground, var(--foreground))", "stroke-width": 0.9, opacity: 0.6
        }}));
      }}
      const t = svgEl("text", {{
        x: x + dx, y: y + dy, "text-anchor": anchor,
        fill: "var(--foreground)", opacity: 0.92, "font-size": 9.1,
        style: "paint-order:stroke;stroke:var(--card);stroke-width:3px;"
      }});
      t.textContent = text;
      svg.appendChild(t);
    }}
  }});

  [
    ["塗り潰し: sparse_1bit / Bool3D", "var(--chart-1)", false],
    ["白抜き丸: exact_dyadic", "var(--chart-1)", true],
    ["uint8", "var(--chart-1)", false],
    ["uint16", "var(--chart-2)", false],
    ["uint32", "var(--chart-4)", false],
    ["旧 Bool3D", "var(--warning)", false],
  ].forEach(([text, color, hollow]) => {{
    const item = document.createElement("div");
    item.className = "legend-item";
    const st = hollow ? `border:2px solid ${{color}};background:transparent;` : `background:${{color}};`;
    item.innerHTML = `<span class="swatch" style="border-radius:50%;${{st}}"></span><span>${{text}}</span>`;
    legend.appendChild(item);
  }});
}})();

(function renderScaling() {{
  const svg = document.getElementById("scaling-svg");
  const legend = document.getElementById("scaling-legend");
  const W = 680, H = 210;
  const panels = [
    {{ key: "depth_sweep", title: "深さ L (H=512, N=128)", xLabel: r => "L" + r.depth }},
    {{ key: "width_sweep", title: "幅 H (L=4, N=128)", xLabel: r => r.width >= 1024 ? (r.width/1024)+"K" : String(r.width) }},
    {{ key: "batch_sweep", title: "バッチ N (L=4, H=1024)", xLabel: r => String(r.batch_size) }},
  ];
  const linesSpec = [
    {{ m: "u8_sparse", label: "uint8 sparse (8b)", color: "var(--chart-1)", dash: "" }},
    {{ m: "u16_sparse", label: "uint16 sparse (16b)", color: "var(--chart-2)", dash: "" }},
    {{ m: "u32_sparse", label: "uint32 sparse (32b)", color: "var(--chart-4)", dash: "" }},
    {{ m: "bool3d_pop8", label: "旧 Bool3D (8b)", color: "var(--warning)", dash: "3,2" }},
    {{ m: "bool3d_pop32", label: "旧 Bool3D (32b)", color: "var(--destructive)", dash: "3,2" }},
  ];

  const panelW = 192, gap = 28, leftPad = 36, topPad = 24, botPad = 24;
  const ph = H - topPad - botPad;
  const maxRatio = 12.0;
  const yPos = ratio => topPad + ((maxRatio - Math.min(ratio, maxRatio)) / maxRatio) * ph;

  panels.forEach((pSpec, pi) => {{
    const rows = DATA.scaling[pSpec.key];
    const px0 = leftPad + pi * (panelW + gap);
    const px1 = px0 + panelW;

    const ttl = svgEl("text", {{ x: px0 + panelW / 2, y: 13, "text-anchor": "middle", fill: "var(--foreground)", "font-size": 10.8, "font-weight": 600 }});
    ttl.textContent = pSpec.title;
    svg.appendChild(ttl);

    [1, 3, 6, 9, 12].forEach(r => {{
      const y = yPos(r);
      svg.appendChild(svgEl("line", {{
        x1: px0, y1: y, x2: px1, y2: y,
        stroke: r === 1 ? "var(--foreground)" : "var(--border)",
        "stroke-width": r === 1 ? 1.2 : 1,
        "stroke-dasharray": r === 1 ? "3,3" : "",
        opacity: r === 1 ? 0.65 : 1,
      }}));
      if (pi === 0) {{
        const yl = svgEl("text", {{ x: px0 - 5, y: y + 3.5, "text-anchor": "end", fill: "var(--foreground)", opacity: 0.72, "font-size": 9.5 }});
        yl.textContent = r + "x";
        svg.appendChild(yl);
      }}
    }});

    const xAt = i => px0 + (i / (rows.length - 1)) * panelW;
    rows.forEach((row, i) => {{
      const x = xAt(i);
      const xl = svgEl("text", {{ x, y: H - 6, "text-anchor": "middle", fill: "var(--foreground)", opacity: 0.8, "font-size": 9.5 }});
      xl.textContent = pSpec.xLabel(row);
      svg.appendChild(xl);
    }});

    linesSpec.forEach(ls => {{
      const pts = [];
      rows.forEach((row, i) => {{
        const c = row.results[ls.m];
        if (c && c.ms_per_step !== null && row.bp_ms) {{
          pts.push([xAt(i), yPos(c.ms_per_step / row.bp_ms), c.ms_per_step / row.bp_ms]);
        }}
      }});
      if (!pts.length) return;
      const d = pts.map((pt, idx) => `${{idx === 0 ? "M" : "L"}}${{pt[0].toFixed(1)}},${{pt[1].toFixed(1)}}`).join(" ");
      const attrs = {{ d, fill: "none", stroke: ls.color, "stroke-width": 2.0, "stroke-linecap": "round" }};
      if (ls.dash) attrs["stroke-dasharray"] = ls.dash;
      svg.appendChild(svgEl("path", attrs));
      pts.forEach(pt => {{
        svg.appendChild(svgEl("circle", {{ cx: pt[0], cy: pt[1], r: 2.5, fill: ls.color }}));
      }});
      const lastPt = pts[pts.length - 1];
      if (ls.m === "u8_sparse" || ls.m === "u32_sparse") {{
        const tag = svgEl("text", {{
          x: lastPt[0] - 4, y: lastPt[1] + (ls.m === "u8_sparse" ? 12 : -7),
          "text-anchor": "end",
          fill: ls.color, "font-size": 8.8, "font-family": "var(--font-mono, monospace)",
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
  const bpSec = byName["bp_adam_fp32"].avg_epoch_sec;
  const boolRef = {{ 8: byName["bool3d_pop8"].avg_epoch_sec, 16: byName["bool3d_pop16"].avg_epoch_sec, 32: byName["bool3d_pop32"].avg_epoch_sec }};

  const order = [
    "bp_adam_fp32",
    "u8_red8_unif_sparse",
    "u8_pop8_sparse",
    "u8_red8_invw_sparse",
    "u8_pop8_dyadic",
    "u8_bin8_exp_dyadic",
    "u8_gray8_xor_exp_dyadic",
    "bool3d_pop8",
    "u16_pop8_sparse",
    "u16_pop16_sparse",
    "u16_pop16_sparse_fp025",
    "u16_pop16_stoch_sparse",
    "u16_red16_invw_sparse",
    "u16_pop16_dyadic",
    "u16_bin16_exp_dyadic",
    "u16_gray16_xor_exp_dyadic",
    "bool3d_pop16",
    "u32_pop8_sparse",
    "u32_pop32_sparse",
    "u32_pop32_sparse_fp025",
    "u32_red32_invw_sparse",
    "u32_pop32_dyadic",
    "bool3d_pop32",
  ];
  for (const key of order) {{
    const e = byName[key];
    if (!e) continue;
    const bRef = boolRef[e.n_bits];
    const vsBool = (e.kind === "packed" && bRef) ? `${{(bRef / e.avg_epoch_sec).toFixed(2)}}x 速` : "-";
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${{e.name}}</td>
      <td><span class="pill">${{e.pack_dtype}} (${{e.n_bits}}b)</span></td>
      <td>${{e.encoding}} / ${{e.flip_sampling}}</td>
      <td class="num">${{e.state_mb.toFixed(2)}} MB</td>
      <td class="num">${{e.avg_epoch_sec.toFixed(3)}}s</td>
      <td class="num">${{(e.avg_epoch_sec / bpSec).toFixed(2)}}x</td>
      <td class="num">${{vsBool}}</td>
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
    parser.add_argument("--input", type=Path, default=Path("results/mnist_packed_ap_results.json"))
    parser.add_argument("--output", type=Path, default=Path("results/mnist_packed_ap_report.html"))
    args = parser.parse_args()

    data = json.loads(args.input.read_text(encoding="utf-8"))
    args.output.write_text(build_packed_report_html(data), encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
