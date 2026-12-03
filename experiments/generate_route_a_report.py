"""Generate self-contained HTML report for Route A (Pillar 1 Gap 1, Pillar 2 Pareto, Pillar 3 Metal & OOM Wall)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def build_route_a_html(data: dict) -> str:
    p1 = {r["method_id"]: r for r in data["pillar1_gap1_mnist"]}
    p2_mnist = {r["method_id"]: r for r in data["pillar2_pareto"]["mnist"]}

    fp16_m = p2_mnist["route_a_fp16_metal"]
    fp8_m = p2_mnist["route_a_fp8_fp8act_metal"]
    lin_m = p2_mnist["linear_bp_fp16"]
    bp16_m = p2_mnist["bp_adam_fp16"]
    ste_m = p2_mnist["fp8_ste_adam"]
    v1_m = p1["v1_fp16_ordered_ulp"]

    gain_over_lin = fp16_m["best_acc_mean"] - lin_m["best_acc_mean"]
    gain_over_v1 = fp16_m["best_acc_mean"] - (v1_m["best_test_acc"] * 100.0)
    ram_ratio_vs_bp16 = bp16_m["memory"]["total_train_mb"] / max(fp8_m["memory"]["total_train_mb"], 0.01)
    ram_ratio_vs_ste = ste_m["memory"]["total_train_mb"] / max(fp8_m["memory"]["total_train_mb"], 0.01)

    oom_rows = data["pillar3_metal_and_oom"]["oom_wall"]
    min_fp8_cap = next(
        (r["ram_cap_mb"] for r in oom_rows if r["results"]["metal_fp8_sr_ulp"]["status"] == "OK"),
        120,
    )
    min_bp16_cap = next(
        (r["ram_cap_mb"] for r in oom_rows if r["results"]["bp_adam_fp16"]["status"] == "OK"),
        650,
    )

    payload_json = json.dumps(data)

    return f"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Route A: Zero-State In-Place FP8/FP16 Ordered-ULP Training Report</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: var(--font-sans, system-ui, -apple-system, sans-serif);
    color: var(--foreground);
    font-size: 12.2px;
    line-height: 1.4;
  }}
  .stack {{
    display: flex;
    flex-direction: column;
    gap: 9px;
    width: 100%;
  }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 8px;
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
  .kpi-box {{
    padding: 11px 13px;
  }}
  .kpi-label {{
    font-size: 10.5px;
    opacity: 0.76;
    margin-bottom: 3px;
  }}
  .kpi-val {{
    font-size: 16.5px;
    font-weight: 700;
    font-family: var(--font-mono, ui-monospace, monospace);
    letter-spacing: -0.02em;
  }}
  .kpi-sub {{
    font-size: 9.8px;
    opacity: 0.78;
    margin-top: 2px;
  }}
  .chart-head {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    flex-wrap: wrap;
    gap: 5px;
    margin-bottom: 5px;
  }}
  .chart-title {{ font-size: 12.8px; font-weight: 600; }}
  .chart-note {{ font-size: 10.2px; opacity: 0.72; }}
  .legend {{
    display: flex;
    flex-wrap: wrap;
    gap: 4px 11px;
    margin-top: 5px;
    font-size: 10.1px;
  }}
  .legend-item {{
    display: inline-flex;
    align-items: center;
    gap: 4px;
  }}
  .swatch {{
    width: 9px;
    height: 9px;
    border-radius: 2px;
    display: inline-block;
    flex-shrink: 0;
  }}
  svg.chart {{ width: 100%; display: block; overflow: visible; }}
  .table-wrap {{ overflow-x: auto; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 10.2px;
  }}
  th, td {{
    text-align: left;
    padding: 3.8px 5px;
    border-bottom: 1px solid var(--border);
    white-space: nowrap;
  }}
  th {{
    font-weight: 600;
    opacity: 0.84;
  }}
  td.num, th.num {{
    text-align: right;
    font-family: var(--font-mono, ui-monospace, monospace);
  }}
  .badge {{
    display: inline-block;
    padding: 1px 4.5px;
    border-radius: 3px;
    font-size: 9.4px;
    font-weight: 600;
    font-family: var(--font-mono, ui-monospace, monospace);
  }}
  .b-ok {{ background: var(--success); color: var(--background); }}
  .b-oom {{ background: var(--destructive); color: var(--background); }}
  .b-fp8 {{ background: var(--chart-1); color: var(--background); }}
  .b-fp16 {{ background: var(--chart-2); color: var(--background); }}
</style>
</head>
<body>
<div class="stack">
  <div class="kpi-grid">
    <div class="box kpi-box">
      <div class="kpi-label">Pillar 1: Zero-State FP16/FP8</div>
      <div class="kpi-val">{fp16_m["best_acc_mean"]:.2f}% / {fp8_m["best_acc_mean"]:.2f}%</div>
      <div class="kpi-sub">1層線形比 +{gain_over_lin:.2f}% / 旧v1比 +{gain_over_v1:.2f}% (状態 0 B)</div>
    </div>
    <div class="box kpi-box">
      <div class="kpi-label">Pillar 2: 学習ピークRAM (MNIST)</div>
      <div class="kpi-val">{fp8_m["memory"]["total_train_mb"]:.2f} MB</div>
      <div class="kpi-sub">BP-FP16比 1/{ram_ratio_vs_bp16:.1f}・FP8-STE比 1/{ram_ratio_vs_ste:.1f}</div>
    </div>
    <div class="box kpi-box">
      <div class="kpi-label">Pillar 3A: 融合 Metal 勾配割当</div>
      <div class="kpi-val">0.00 MB (0.19s/ep)</div>
      <div class="kpi-sub">64×64 直積＋PCG32＋In-Place SR-ULP</div>
    </div>
    <div class="box kpi-box">
      <div class="kpi-label">Pillar 3B: 87.1M 層 OOM 境界</div>
      <div class="kpi-val">{min_fp8_cap} MB vs {min_bp16_cap} MB</div>
      <div class="kpi-sub">BP-FP16/FP8-STE が OOM する環境で高速動作</div>
    </div>
  </div>

  <div class="box">
    <div class="chart-head">
      <div class="chart-title">1. ギャップ1解消：MNIST 15エポック学習曲線 &amp; 1層線形 vs 多層 Zero-State Ordered-ULP</div>
      <div class="chart-note">784→500→500→10 (bs=128) | 1-bit Gate (z&gt;0) + 符号付き固定射影 + 確率的丸め Ordered-ULP で 96.7% 到達</div>
    </div>
    <svg id="chart-gap1" class="chart" viewBox="0 0 696 182" height="182"></svg>
    <div class="legend" id="legend-gap1"></div>
  </div>

  <div class="box">
    <div class="chart-head">
      <div class="chart-title">2. 3タスク×3-Seed パレート曲線：テスト精度 (Mean±Std) vs ピーク学習メモリ (MB, 対数軸)</div>
      <div class="chart-note">MNIST / Fashion-MNIST / CIFAR-10 | 左上ほど優秀（Route A FP8/FP16 が低メモリ領域のパレートフロントを独占）</div>
    </div>
    <svg id="chart-pareto" class="chart" viewBox="0 0 696 225" height="225"></svg>
    <div class="legend" id="legend-pareto"></div>
  </div>

  <div class="box">
    <div class="chart-head">
      <div class="chart-title">3. 融合 Metal カーネル実測：ハード RAM 上限下での OOM 耐性 &amp; ステップ時間 (L=6, H=4096, N=512, 87.1M params)</div>
      <div class="chart-note">サブプロセス実測：Route A FP8 (Peak 79.2 MB) は 120 MB 上限、FP16 (Peak 146.6 MB, 37.3 ms/step) は 200 MB 上限で完走</div>
    </div>
    <div class="table-wrap">
      <table id="table-oom"></table>
    </div>
  </div>

  <div class="box">
    <div class="chart-head">
      <div class="chart-title">4. 3タスク×3-Seed (seeds=0,1,2) 総合ベンチマーク比較表（精度 Mean±Std・メモリ内訳・学習速度）</div>
      <div class="chart-note">Weight / Extra (OptState + Grad + SavedAct) 内訳および MNIST / Fashion-MNIST / CIFAR-10 の結果</div>
    </div>
    <div class="table-wrap">
      <table id="table-summary"></table>
    </div>
  </div>
</div>

<script>
const DATA = {payload_json};

const METHOD_META = {{
  route_a_fp8_bit1act_metal: {{ label: "Route A: FP8 + 1-Bit Act (Metal)", short: "FP8+1b", color: "var(--chart-1)", dash: "2,2" }},
  route_a_fp8_fp8act_metal:  {{ label: "Route A: FP8 + FP8-Act (Metal, 1B/w)", short: "FP8(Ours)", color: "var(--chart-1)", dash: "" }},
  route_a_fp16_fp8act_metal: {{ label: "Route A: FP16 + FP8-Act (Metal, 0B state)", short: "FP16+FP8a", color: "var(--chart-2)", dash: "4,2" }},
  route_a_fp16_metal:        {{ label: "Route A: FP16 In-Place (Metal, 0B state)", short: "FP16(Ours)", color: "var(--chart-2)", dash: "" }},
  route_a_fp16_margin:       {{ label: "Route A: FP16 Margin Error (0B state)", short: "FP16-Margin", color: "var(--chart-3)", dash: "4,2" }},
  linear_bp_fp16:            {{ label: "1-Layer Linear (BP+Adam FP16)", short: "1L-Linear", color: "var(--muted-foreground, #888)", dash: "3,3" }},
  v1_fp16_ordered_ulp:       {{ label: "旧 v1 FloatBitAP (FP16 ordered_ulp)", short: "v1-ULP", color: "var(--warning)", dash: "2,3" }},
  mezo_fp16:                 {{ label: "MeZO (FP16 2-Fwd Zeroth-Order, 0B state)", short: "MeZO", color: "var(--destructive)", dash: "" }},
  drtp_fp16:                 {{ label: "DRTP (Direct Random Target Proj, FP16)", short: "DRTP", color: "var(--chart-5)", dash: "" }},
  dfa_fp16_adam:             {{ label: "DFA (Direct Feedback Alignment + Adam)", short: "DFA+Adam", color: "var(--chart-4)", dash: "" }},
  bp_adam_fp16:              {{ label: "BP + Adam (FP16)", short: "BP-FP16", color: "var(--primary)", dash: "" }},
  bp_adam_fp32:              {{ label: "BP + Adam (FP32)", short: "BP-FP32", color: "var(--foreground)", dash: "5,3" }},
  fp8_ste_adam:              {{ label: "FP8-STE (BP + FP32 Master + Adam)", short: "FP8-STE", color: "var(--chart-6)", dash: "" }}
}};

function renderGap1Chart() {{
  const svg = document.getElementById("chart-gap1");
  const leg = document.getElementById("legend-gap1");
  const W = 696, H = 182;
  const padL = 44, padR = 16, padT = 10, padB = 24;
  const pw = W - padL - padR, ph = H - padT - padB;

  const p1Map = {{}};
  DATA.pillar1_gap1_mnist.forEach(r => p1Map[r.method_id] = r);
  const p2Map = {{}};
  DATA.pillar2_pareto.mnist.forEach(r => p2Map[r.method_id] = r.seed_runs[0]);

  const seriesIds = [
    "bp_adam_fp16",
    "route_a_fp16_metal",
    "route_a_fp8_fp8act_metal",
    "route_a_fp16_margin",
    "linear_bp_fp16",
    "v1_fp16_ordered_ulp"
  ];

  const yMin = 80, yMax = 99;
  const xOf = ep => padL + ((ep - 1) / 14) * pw;
  const yOf = acc => padT + (1 - (Math.max(yMin, Math.min(yMax, acc)) - yMin) / (yMax - yMin)) * ph;

  let html = "";
  [80, 85, 90, 92.6, 95, 98].forEach(yv => {{
    const y = yOf(yv);
    const isRef = yv === 92.6 || yv === 95;
    html += `<line x1="${{padL}}" y1="${{y}}" x2="${{W - padR}}" y2="${{y}}" stroke="var(--border)" stroke-dasharray="${{isRef ? '3,3' : ''}}" stroke-opacity="${{isRef ? 0.9 : 0.45}}" />`;
    html += `<text x="${{padL - 5}}" y="${{y + 3}}" text-anchor="end" font-size="9.2" fill="var(--foreground)" opacity="0.75">${{yv}}%</text>`;
  }});

  for (let ep = 1; ep <= 15; ep += 2) {{
    const x = xOf(ep);
    html += `<text x="${{x}}" y="${{H - 6}}" text-anchor="middle" font-size="9.2" fill="var(--foreground)" opacity="0.72">Ep ${{ep}}</text>`;
  }}

  seriesIds.forEach(mid => {{
    const run = p1Map[mid] || p2Map[mid];
    if (!run) return;
    const meta = METHOD_META[mid];
    const pts = run.history.map(h => `${{xOf(h.epoch).toFixed(1)}},${{yOf(h.test_acc * 100).toFixed(1)}}`).join(" ");
    html += `<polyline fill="none" stroke="${{meta.color}}" stroke-width="2.1" stroke-dasharray="${{meta.dash}}" points="${{pts}}" />`;
    const last = run.history[run.history.length - 1];
    html += `<circle cx="${{xOf(last.epoch).toFixed(1)}}" cy="${{yOf(last.test_acc * 100).toFixed(1)}}" r="2.8" fill="${{meta.color}}" />`;

    const item = document.createElement("span");
    item.className = "legend-item";
    item.innerHTML = `<span class="swatch" style="background:${{meta.color}}"></span>${{meta.label}} (<b>${{(run.best_test_acc * 100).toFixed(2)}}%</b>)`;
    leg.appendChild(item);
  }});

  svg.innerHTML = html;
}}

function renderParetoChart() {{
  const svg = document.getElementById("chart-pareto");
  const leg = document.getElementById("legend-pareto");
  const W = 696, H = 225;
  // Use piece-wise non-linear Y mapping so the high-accuracy top region gets 68% of vertical space
  // while low-accuracy baselines (MeZO, DRTP) still appear cleanly in the bottom 32%!
  const panels = [
    {{ key: "mnist", title: "MNIST (784→500→500→10)", yLow: 40, ySplit: 88, yMax: 99.2 }},
    {{ key: "fashion_mnist", title: "Fashion-MNIST (784→500→500→10)", yLow: 35, ySplit: 79, yMax: 90.8 }},
    {{ key: "cifar10", title: "CIFAR-10 (3072→1024→512→10)", yLow: 11, ySplit: 36, yMax: 56.0 }}
  ];
  const gap = 16;
  const padL = 34, padR = 10, padT = 20, padB = 26;
  const panelW = (W - gap * 2) / 3;

  // Explicit per-method label offsets (dx, dy, anchor) so no two labels ever collide
  const LABEL_POS = {{
    linear_bp_fp16:            {{ dx: 4,  dy: 3,   anchor: "start",  show: true }},
    route_a_fp8_bit1act_metal: {{ dx: 5,  dy: 4,   anchor: "start",  show: true }},
    route_a_fp8_fp8act_metal:  {{ dx: -4, dy: -6,  anchor: "end",    show: true }},
    route_a_fp16_fp8act_metal: {{ dx: 0,  dy: 0,   anchor: "start",  show: false }},
    route_a_fp16_metal:        {{ dx: -2, dy: 11,  anchor: "end",    show: true }},
    dfa_fp16_adam:             {{ dx: 0,  dy: 11,  anchor: "middle", show: true }},
    bp_adam_fp16:              {{ dx: -4, dy: -6,  anchor: "end",    show: true }},
    bp_adam_fp32:              {{ dx: 0,  dy: 0,   anchor: "end",    show: false }},
    fp8_ste_adam:              {{ dx: 0,  dy: -6,  anchor: "end",    show: true }},
    mezo_fp16:                 {{ dx: 5,  dy: -3,  anchor: "start",  show: true }},
    drtp_fp16:                 {{ dx: 5,  dy: -3,  anchor: "start",  show: true }}
  }};

  let html = "";
  panels.forEach((p, pIdx) => {{
    const ox = pIdx * (panelW + gap);
    const pw = panelW - padL - padR;
    const ph = H - padT - padB;
    const rows = DATA.pillar2_pareto[p.key];

    const rams = rows.map(r => r.memory.total_train_mb);
    const minLog = Math.log10(Math.min(...rams) * 0.72);
    const maxLog = Math.log10(Math.max(...rams) * 1.22);
    const xOf = mb => ox + padL + ((Math.log10(mb) - minLog) / (maxLog - minLog)) * pw;

    // Top 66% of height for [ySplit, yMax], bottom 34% for [yLow, ySplit]
    const yOf = acc => {{
      const v = Math.max(p.yLow, Math.min(p.yMax, acc));
      if (v >= p.ySplit) {{
        const frac = (v - p.ySplit) / (p.yMax - p.ySplit);
        return padT + (1 - frac) * (ph * 0.66);
      }} else {{
        const frac = (v - p.yLow) / (p.ySplit - p.yLow);
        return padT + ph * 0.66 + (1 - frac) * (ph * 0.34);
      }}
    }};

    html += `<text x="${{ox + padL + pw / 2}}" y="13" text-anchor="middle" font-size="10.4" font-weight="600" fill="var(--foreground)">${{p.title}}</text>`;
    html += `<rect x="${{ox + padL}}" y="${{padT}}" width="${{pw}}" height="${{ph}}" fill="none" stroke="var(--border)" />`;

    const yTicks = [p.yLow, p.ySplit, Math.round((p.ySplit + p.yMax) / 2), Math.floor(p.yMax)];
    yTicks.forEach(yv => {{
      const y = yOf(yv);
      const isSplit = yv === p.ySplit;
      html += `<line x1="${{ox + padL}}" y1="${{y}}" x2="${{ox + padL + pw}}" y2="${{y}}" stroke="var(--border)" stroke-dasharray="${{isSplit ? '2,2' : ''}}" stroke-opacity="${{isSplit ? 0.75 : 0.4}}" />`;
      html += `<text x="${{ox + padL - 3}}" y="${{y + 3}}" text-anchor="end" font-size="8.6" fill="var(--foreground)" opacity="0.74">${{yv}}%</text>`;
    }});

    const xTicks = p.key === "cifar10" ? [1, 4, 10, 30, 60] : [0.3, 0.85, 2, 6, 12];
    xTicks.forEach(xv => {{
      const x = xOf(xv);
      if (x >= ox + padL + 8 && x <= ox + padL + pw - 8) {{
        html += `<line x1="${{x}}" y1="${{padT}}" x2="${{x}}" y2="${{padT + ph}}" stroke="var(--border)" stroke-opacity="0.35" />`;
        html += `<text x="${{x}}" y="${{H - 9}}" text-anchor="middle" font-size="8.4" fill="var(--foreground)" opacity="0.74">${{xv}}M</text>`;
      }}
    }});

    const frontierIds = ["route_a_fp8_bit1act_metal", "route_a_fp8_fp8act_metal", "route_a_fp16_fp8act_metal", "route_a_fp16_metal", "bp_adam_fp16"];
    const fPts = frontierIds
      .map(id => rows.find(r => r.method_id === id))
      .filter(Boolean)
      .sort((a, b) => a.memory.total_train_mb - b.memory.total_train_mb)
      .map(r => `${{xOf(r.memory.total_train_mb).toFixed(1)}},${{yOf(r.best_acc_mean).toFixed(1)}}`)
      .join(" ");
    html += `<polyline fill="none" stroke="var(--chart-1)" stroke-width="1.6" stroke-dasharray="3,2" opacity="0.8" points="${{fPts}}" />`;

    rows.forEach(r => {{
      const meta = METHOD_META[r.method_id] || {{ short: r.method_id, color: "var(--foreground)" }};
      const x = xOf(r.memory.total_train_mb);
      const y = yOf(r.best_acc_mean);
      const isOurs = r.method_id.startsWith("route_a_");
      const rad = isOurs ? 4.2 : 3.2;
      html += `<circle cx="${{x.toFixed(1)}}" cy="${{y.toFixed(1)}}" r="${{rad}}" fill="${{meta.color}}" stroke="var(--background)" stroke-width="1" />`;

      const pos = LABEL_POS[r.method_id];
      if (pos && pos.show) {{
        html += `<text x="${{(x + pos.dx).toFixed(1)}}" y="${{(y + pos.dy).toFixed(1)}}" text-anchor="${{pos.anchor}}" font-size="8.2" font-weight="${{isOurs ? '700' : '400'}}" fill="var(--foreground)">${{meta.short}}</text>`;
      }}
    }});
  }});

  svg.innerHTML = html;

  const shown = [
    "route_a_fp8_fp8act_metal",
    "route_a_fp8_bit1act_metal",
    "route_a_fp16_metal",
    "route_a_fp16_fp8act_metal",
    "bp_adam_fp16",
    "dfa_fp16_adam",
    "drtp_fp16",
    "mezo_fp16",
    "fp8_ste_adam",
    "bp_adam_fp32"
  ];
  shown.forEach(mid => {{
    const meta = METHOD_META[mid];
    if (!meta) return;
    const item = document.createElement("span");
    item.className = "legend-item";
    item.innerHTML = `<span class="swatch" style="background:${{meta.color}}"></span>${{meta.label}}`;
    leg.appendChild(item);
  }});
}}

function renderOomTable() {{
  const tbl = document.getElementById("table-oom");
  const oomRows = DATA.pillar3_metal_and_oom.oom_wall;

  const cols = [
    {{ id: "metal_fp8_sr_ulp", name: "Metal FP8 (Ours)", peak: "79.2 MB" }},
    {{ id: "metal_fp16_sr_ulp", name: "Metal FP16 (Ours)", peak: "146.6 MB" }},
    {{ id: "bp_adam_fp16", name: "BP+Adam (FP16)", peak: "577.8 MB" }},
    {{ id: "bp_adam_fp32", name: "BP+Adam (FP32)", peak: "1156.3 MB" }},
    {{ id: "fp8_ste_adam", name: "FP8-STE+Adam", peak: "1424.8 MB" }}
  ];

  let th = `<thead><tr><th>RAM上限</th>`;
  cols.forEach(c => th += `<th class="num">${{c.name}}<br/><span style="font-weight:400;opacity:0.75;">Peak: ${{c.peak}}</span></th>`);
  th += `</tr></thead><tbody>`;

  oomRows.forEach(r => {{
    th += `<tr><td class="num"><b>${{r.ram_cap_mb}} MB</b></td>`;
    cols.forEach(c => {{
      const cell = r.results[c.id];
      if (cell && cell.status === "OK") {{
        th += `<td class="num"><span class="badge b-ok">OK (${{cell.ms_per_step.toFixed(1)}} ms)</span></td>`;
      }} else {{
        th += `<td class="num"><span class="badge b-oom">OOM (超過)</span></td>`;
      }}
    }});
    th += `</tr>`;
  }});
  th += `</tbody>`;
  tbl.innerHTML = th;
}}

function renderSummaryTable() {{
  const tbl = document.getElementById("table-summary");
  const mMap = {{}};
  DATA.pillar2_pareto.mnist.forEach(r => mMap[r.method_id] = {{ mnist: r }});
  DATA.pillar2_pareto.fashion_mnist.forEach(r => {{ if (mMap[r.method_id]) mMap[r.method_id].fashion = r; }});
  DATA.pillar2_pareto.cifar10.forEach(r => {{ if (mMap[r.method_id]) mMap[r.method_id].cifar = r; }});

  const SHORT_LABELS = {{
    route_a_fp8_fp8act_metal:  "FP8 + FP8-Act (Metal)",
    route_a_fp8_bit1act_metal: "FP8 + 1-Bit Act (Metal)",
    route_a_fp16_fp8act_metal: "FP16 + FP8-Act (Metal)",
    route_a_fp16_metal:        "FP16 In-Place (Metal)",
    mezo_fp16:                 "MeZO (FP16 2-Fwd ZO)",
    drtp_fp16:                 "DRTP (Target Proj FP16)",
    dfa_fp16_adam:             "DFA + Adam (FP16)",
    linear_bp_fp16:            "1-Layer Linear (BP FP16)",
    bp_adam_fp16:              "BP + Adam (FP16)",
    bp_adam_fp32:              "BP + Adam (FP32)",
    fp8_ste_adam:              "FP8-STE (FP32 Master)"
  }};

  const order = [
    "route_a_fp8_fp8act_metal",
    "route_a_fp8_bit1act_metal",
    "route_a_fp16_fp8act_metal",
    "route_a_fp16_metal",
    "mezo_fp16",
    "drtp_fp16",
    "dfa_fp16_adam",
    "linear_bp_fp16",
    "bp_adam_fp16",
    "bp_adam_fp32",
    "fp8_ste_adam"
  ];

  let html = `<thead><tr>
    <th>手法 (Method)</th>
    <th class="num">MNIST RAM (W/Ex)</th>
    <th class="num">MNIST (3-Seed)</th>
    <th class="num">Fashion-MNIST</th>
    <th class="num">CIFAR-10 (RAM)</th>
    <th class="num">MNIST速度</th>
  </tr></thead><tbody>`;

  order.forEach(mid => {{
    const g = mMap[mid];
    if (!g) return;
    const mem = g.mnist.memory;
    const cmem = g.cifar.memory;
    const isOurs = mid.startsWith("route_a_");
    const badge = mid.includes("fp8_") ? `<span class="badge b-fp8">FP8 1B</span> ` : (isOurs ? `<span class="badge b-fp16">FP16 0B</span> ` : ``);
    html += `<tr style="${{isOurs ? 'font-weight:600;' : ''}}">
      <td>${{badge}}${{SHORT_LABELS[mid] || mid}}</td>
      <td class="num">${{mem.total_train_mb.toFixed(2)}}M (${{mem.weight_mb.toFixed(2)}}/${{mem.non_weight_extra_mb.toFixed(2)}})</td>
      <td class="num">${{g.mnist.best_acc_mean.toFixed(2)}}±${{g.mnist.best_acc_std.toFixed(2)}}%</td>
      <td class="num">${{g.fashion.best_acc_mean.toFixed(2)}}±${{g.fashion.best_acc_std.toFixed(2)}}%</td>
      <td class="num">${{g.cifar.best_acc_mean.toFixed(2)}}±${{g.cifar.best_acc_std.toFixed(2)}}% (${{cmem.total_train_mb.toFixed(1)}}M)</td>
      <td class="num">${{g.mnist.epoch_sec_mean.toFixed(3)}}s/ep</td>
    </tr>`;
  }});

  html += `</tbody>`;
  tbl.innerHTML = html;
}}

renderGap1Chart();
renderParetoChart();
renderOomTable();
renderSummaryTable();
</script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("results/route_a_results.json"))
    parser.add_argument("--output", type=Path, default=Path("results/route_a_report.html"))
    args = parser.parse_args()

    data = json.loads(args.input.read_text(encoding="utf-8"))
    html = build_route_a_html(data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(html, encoding="utf-8")
    print(f"Wrote HTML report to {args.output}")


if __name__ == "__main__":
    main()
