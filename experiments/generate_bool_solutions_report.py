"""Generate a self-contained HTML report comparing all 4 BoolFlipAP solutions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def build_solutions_report_html(
    sol_data: dict, bool_data: dict | None = None, base_data: dict | None = None
) -> str:
    sol_by_name = {e["name"]: e for e in sol_data["experiments"]}
    bool_by_name = {e["name"]: e for e in bool_data.get("experiments", [])} if bool_data else {}
    base_by_name = {e["name"]: e for e in base_data.get("experiments", [])} if base_data else {}

    s1_pop16 = sol_by_name["s1_popcount_16bit_maj"]
    s1_red_invw = sol_by_name["s1_redundant_8bit_invw_maj"]
    s3_gray_8b = sol_by_name["s3_gray_xor_exp_8bit_maj"]
    s4_keep = sol_by_name["s4_gray_keep_or_revert_8bit"]

    ref_gray_ap = base_by_name.get("gray_ap_group_8bit_hard", {}).get("final_test_acc_hard", 0.9738)
    ref_bp_adam = base_by_name.get("bp_adam_float32", {}).get("final_test_acc_hard", 0.9782)

    all_exps = {}
    all_exps.update(bool_by_name)
    all_exps.update(sol_by_name)

    payload = {
        "byName": all_exps,
        "ref_gray_ap": ref_gray_ap,
        "ref_bp_adam": ref_bp_adam,
    }
    payload_json = json.dumps(payload)

    return f"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>BoolFlipAP 4 Solutions MNIST Benchmark</title>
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
    gap: 12px;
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
    padding: 16px;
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
    opacity: 0.72;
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
    padding: 5px 5px;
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
      <div class="kpi-label">解決策1: Popcount (16b)</div>
      <div class="kpi-val" style="color: var(--chart-1);">{s1_pop16["best_test_acc"]*100:.2f}%</div>
      <div class="kpi-sub">最良ピーク / 最終 {s1_pop16["final_test_acc"]*100:.2f}% (完全独立)</div>
    </div>
    <div class="box">
      <div class="kpi-label">解決策1b: Redundant (8b)</div>
      <div class="kpi-val" style="color: var(--chart-2);">{s1_red_invw["final_test_acc"]*100:.2f}%</div>
      <div class="kpi-sub">inv_w 最終 (振動幅 {(s1_red_invw["best_test_acc"]-s1_red_invw["final_test_acc"])*100:.2f}pt!)</div>
    </div>
    <div class="box">
      <div class="kpi-label">解決策3: Gray+XOR+慣性</div>
      <div class="kpi-val" style="color: var(--chart-4);">{s3_gray_8b["best_test_acc"]*100:.2f}%</div>
      <div class="kpi-sub">8b 最終 {s3_gray_8b["final_test_acc"]*100:.2f}% (旧Gray比+34.3pt)</div>
    </div>
    <div class="box">
      <div class="kpi-label">解決策4: 極性非仮定 (8b)</div>
      <div class="kpi-val" style="color: var(--warning);">{s4_keep["best_test_acc"]*100:.2f}%</div>
      <div class="kpi-sub">KeepRevert 最終 {s4_keep["final_test_acc"]*100:.2f}% (高ノイズ)</div>
    </div>
  </div>

  <div class="box">
    <div class="chart-head">
      <div class="chart-title">4つの解決策 Best vs Final Test Accuracy 比較 (15 Epochs, MPS)</div>
      <div class="chart-note">濃い棒: Best / 薄い棒: Final (Epoch 15) — 差が小さいほど終盤が安定</div>
    </div>
    <svg id="bars-svg" class="chart" height="290" viewBox="0 0 680 290" preserveAspectRatio="none"></svg>
    <div id="bars-legend" class="legend"></div>
  </div>

  <div class="box">
    <div class="chart-head">
      <div class="chart-title">エポック別 Test Accuracy 推移 — 収束安定性と振動抑制</div>
      <div class="chart-note">純粋 bool 状態のみ・3層 MLP (784→500→500→10)</div>
    </div>
    <svg id="curves-svg" class="chart" height="230" viewBox="0 0 680 230" preserveAspectRatio="none"></svg>
    <div id="curves-legend" class="legend"></div>
  </div>

  <div class="box">
    <div class="chart-head">
      <div class="chart-title">代表設定の詳細比較 (独立性・振動幅・L0重み平均・学習速度)</div>
      <div class="chart-note">参照: 旧 GrayAP 97.38% / BP Adam 97.82%</div>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>手法 / 設定</th>
            <th>独立性</th>
            <th class="num">Best</th>
            <th class="num">Final</th>
            <th class="num">振動幅</th>
            <th class="num">L0 平均</th>
            <th class="num">秒/ep</th>
          </tr>
        </thead>
        <tbody id="summary-tbody"></tbody>
      </table>
    </div>
  </div>
</div>

<script>
const PAYLOAD = {payload_json};
const byName = PAYLOAD.byName;

function svgEl(tag, attrs = {{}}) {{
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
  return el;
}}

(function renderBars() {{
  const svg = document.getElementById("bars-svg");
  const legend = document.getElementById("bars-legend");
  const rows = [
    {{ key: "s1_popcount_16bit_maj", label: "S1 Popcount 16b (majority)", color: "var(--chart-1)" }},
    {{ key: "s1_popcount_16bit_1layer", label: "S1 Popcount 16b (1層線形)", color: "var(--chart-1)" }},
    {{ key: "s1_popcount_16bit_stoch", label: "S1 Popcount 16b (stochastic)", color: "var(--chart-3)" }},
    {{ key: "s1_redundant_8bit_uniform_maj", label: "S1b Redundant 8b (uniform)", color: "var(--chart-2)" }},
    {{ key: "s1_redundant_8bit_invw_maj", label: "S1b Redundant 8b (inv_weight)", color: "var(--chart-2)" }},
    {{ key: "binary_bool_routed_maj_8bit", label: "対照: 旧 Bool Binary 8b", color: "var(--muted-foreground, var(--foreground))" }},
    {{ key: "s2_binary_exp_8bit_1layer", label: "S2 Binary+Exp 8b (1層線形)", color: "var(--chart-5)" }},
    {{ key: "s3_gray_xor_exp_8bit_maj", label: "S3 Gray+XOR+Exp 8b (maj)", color: "var(--chart-4)" }},
    {{ key: "s2_binary_exp_8bit_maj", label: "S2 Binary+Exp 8b (3層 maj)", color: "var(--chart-5)" }},
    {{ key: "gray_bool_routed_maj_8bit", label: "対照: 旧 Bool Gray 8b", color: "var(--destructive)" }},
    {{ key: "s4_gray_keep_or_revert_8bit", label: "S4 Gray Keep-or-Revert 8b", color: "var(--warning)" }},
    {{ key: "s4_gray_polarity_memory_8bit", label: "S4 Gray PolarityMemory 8b", color: "var(--destructive)" }},
  ].filter(r => byName[r.key]);

  const W = 680, H = 290;
  const pad = {{ l: 196, r: 58, t: 16, b: 22 }};
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;
  const xPos = v => pad.l + (v / 100) * pw;

  for (let v = 0; v <= 100; v += 20) {{
    const x = xPos(v);
    svg.appendChild(svgEl("line", {{ x1: x, y1: pad.t, x2: x, y2: H - pad.b, stroke: "var(--border)", "stroke-width": 1 }}));
    const lbl = svgEl("text", {{ x, y: H - 5, "text-anchor": "middle", fill: "var(--foreground)", opacity: 0.72, "font-size": 10 }});
    lbl.textContent = v + "%";
    svg.appendChild(lbl);
  }}

  const refGrayX = xPos(PAYLOAD.ref_gray_ap * 100);
  svg.appendChild(svgEl("line", {{ x1: refGrayX, y1: pad.t, x2: refGrayX, y2: H - pad.b, stroke: "var(--chart-3)", "stroke-width": 1.3, "stroke-dasharray": "4,3", opacity: 0.85 }}));
  const refTxt = svgEl("text", {{ x: refGrayX - 3, y: pad.t - 4, "text-anchor": "end", fill: "var(--chart-3)", "font-size": 9.3 }});
  refTxt.textContent = `旧GrayAP ${{(PAYLOAD.ref_gray_ap*100).toFixed(1)}}% / BP ${{(PAYLOAD.ref_bp_adam*100).toFixed(1)}}%`;
  svg.appendChild(refTxt);

  const slotH = ph / rows.length;
  const barH = Math.max(6, slotH * 0.34);
  rows.forEach((r, i) => {{
    const exp = byName[r.key];
    const bestV = exp.best_test_acc * 100;
    const finalV = exp.final_test_acc * 100;
    const cy = pad.t + slotH * (i + 0.5);

    const lbl = svgEl("text", {{ x: pad.l - 7, y: cy + 3.5, "text-anchor": "end", fill: "var(--foreground)", opacity: 0.88, "font-size": 10.2 }});
    lbl.textContent = r.label;
    svg.appendChild(lbl);

    const wB = (bestV / 100) * pw;
    const wF = (finalV / 100) * pw;
    svg.appendChild(svgEl("rect", {{ x: pad.l, y: cy - barH - 0.8, width: wB, height: barH, rx: 2, fill: r.color }}));
    svg.appendChild(svgEl("rect", {{ x: pad.l, y: cy + 0.8, width: wF, height: barH, rx: 2, fill: r.color, opacity: 0.42 }}));

    const valTxt = svgEl("text", {{ x: pad.l + Math.max(wB, wF) + 5, y: cy + 3.5, fill: "var(--foreground)", opacity: 0.9, "font-size": 9.8, "font-family": "var(--font-mono, monospace)", style: "paint-order:stroke;stroke:var(--card);stroke-width:3px;" }});
    valTxt.textContent = `${{bestV.toFixed(1)}} / ${{finalV.toFixed(1)}}%`;
    svg.appendChild(valTxt);
  }});

  [
    ["Best Test Acc (上段・濃)", "var(--chart-1)", 1.0],
    ["Final Test Acc at Ep15 (下段・薄)", "var(--chart-1)", 0.42],
  ].forEach(([text, color, op]) => {{
    const item = document.createElement("div");
    item.className = "legend-item";
    item.innerHTML = `<span class="swatch" style="background:${{color}};opacity:${{op}};"></span><span>${{text}}</span>`;
    legend.appendChild(item);
  }});
}})();

(function renderCurves() {{
  const svg = document.getElementById("curves-svg");
  const legend = document.getElementById("curves-legend");
  const series = [
    {{ key: "s1_redundant_8bit_invw_maj", label: "S1b Redundant inv_w (81.2%)", color: "var(--chart-2)", dash: "" }},
    {{ key: "s1_popcount_16bit_maj", label: "S1 Popcount 16b (73.3% / Best 83.0%)", color: "var(--chart-1)", dash: "" }},
    {{ key: "s3_gray_xor_exp_8bit_maj", label: "S3 Gray+XOR+Exp 8b (69.8% / Best 76.1%)", color: "var(--chart-4)", dash: "" }},
    {{ key: "s2_binary_exp_8bit_maj", label: "S2 Binary+Exp 8b (66.9% / Best 73.6%)", color: "var(--chart-5)", dash: "4,3" }},
    {{ key: "gray_bool_routed_maj_8bit", label: "旧 Bool Gray 8b (35.5%)", color: "var(--destructive)", dash: "3,3" }},
    {{ key: "s4_gray_keep_or_revert_8bit", label: "S4 Keep-or-Revert 8b (22.6%)", color: "var(--warning)", dash: "" }},
  ].filter(s => byName[s.key]);

  const W = 680, H = 230;
  const pad = {{ l: 44, r: 20, t: 14, b: 28 }};
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;
  const epochs = 15;
  const xPos = ep => pad.l + ((ep - 1) / (epochs - 1)) * pw;
  const yPos = v => pad.t + ((100 - v) / 100) * ph;

  for (let v = 0; v <= 100; v += 20) {{
    const y = yPos(v);
    svg.appendChild(svgEl("line", {{ x1: pad.l, y1: y, x2: W - pad.r, y2: y, stroke: "var(--border)", "stroke-width": 1 }}));
    const lbl = svgEl("text", {{ x: pad.l - 7, y: y + 4, "text-anchor": "end", fill: "var(--foreground)", opacity: 0.72, "font-size": 10.5 }});
    lbl.textContent = v + "%";
    svg.appendChild(lbl);
  }}
  for (let ep = 1; ep <= epochs; ep += 2) {{
    const x = xPos(ep);
    svg.appendChild(svgEl("line", {{ x1: x, y1: pad.t, x2: x, y2: H - pad.b, stroke: "var(--border)", "stroke-width": 1, opacity: 0.4 }}));
    const lbl = svgEl("text", {{ x, y: H - 7, "text-anchor": "middle", fill: "var(--foreground)", opacity: 0.8, "font-size": 10.5 }});
    lbl.textContent = "E" + ep;
    svg.appendChild(lbl);
  }}

  series.forEach(s => {{
    const hist = byName[s.key].history;
    const d = hist.map((h, i) => `${{i === 0 ? "M" : "L"}}${{xPos(h.epoch).toFixed(1)}},${{yPos(h.test_acc * 100).toFixed(1)}}`).join(" ");
    const attrs = {{ d, fill: "none", stroke: s.color, "stroke-width": 2.2, "stroke-linecap": "round", "stroke-linejoin": "round" }};
    if (s.dash) attrs["stroke-dasharray"] = s.dash;
    svg.appendChild(svgEl("path", attrs));
    const last = hist[hist.length - 1];
    svg.appendChild(svgEl("circle", {{ cx: xPos(last.epoch), cy: yPos(last.test_acc * 100), r: 3.2, fill: s.color }}));

    const item = document.createElement("div");
    item.className = "legend-item";
    item.innerHTML = `<span class="swatch" style="background:${{s.color}};"></span><span>${{s.label}}</span>`;
    legend.appendChild(item);
  }});
}})();

(function renderTable() {{
  const tbody = document.getElementById("summary-tbody");
  const rows = [
    ["s1_popcount_16bit_maj", "S1 Popcount 16b (majority)", "完全独立"],
    ["s1_popcount_16bit_stoch", "S1 Popcount 16b (stochastic)", "完全独立"],
    ["s1_popcount_16bit_1layer", "S1 Popcount 16b (1層線形)", "完全独立"],
    ["s1_redundant_8bit_invw_maj", "S1b Redundant 8b (inv_weight)", "完全独立"],
    ["s2_binary_exp_8bit_maj", "S2 Binary+Exp 8b (3層 maj)", "完全独立"],
    ["s2_binary_exp_8bit_1layer", "S2 Binary+Exp 8b (1層線形)", "完全独立"],
    ["s3_gray_xor_exp_8bit_maj", "S3 Gray+XOR+Exp 8b (maj)", "1b XOR配線"],
    ["gray_bool_routed_maj_8bit", "対照: 旧 Bool Gray 8b", "完全独立"],
    ["s4_gray_keep_or_revert_8bit", "S4 Gray Keep-or-Revert 8b", "完全独立"],
    ["s4_gray_polarity_memory_8bit", "S4 Gray PolarityMemory 8b", "完全独立"],
  ];
  for (const [key, title, indep] of rows) {{
    const exp = byName[key];
    if (!exp) continue;
    const ws = exp.integer_weight_stats;
    const w0Key = Object.keys(ws).find(k => k.endsWith(".weight"));
    const w0 = ws[w0Key];
    const gap = (exp.best_test_acc - exp.final_test_acc) * 100;
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${{title}}</td>
      <td><span class="pill">${{indep}}</span></td>
      <td class="num">${{(exp.best_test_acc * 100).toFixed(2)}}%</td>
      <td class="num">${{(exp.final_test_acc * 100).toFixed(2)}}%</td>
      <td class="num">${{gap.toFixed(2)}}pt</td>
      <td class="num">${{w0.mean.toFixed(2)}}</td>
      <td class="num">${{exp.avg_epoch_sec.toFixed(2)}}s</td>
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
    parser.add_argument(
        "--input", type=Path, default=Path("results/mnist_bool_solutions_results.json")
    )
    parser.add_argument(
        "--bool-baseline", type=Path, default=Path("results/mnist_bool_ap_results.json")
    )
    parser.add_argument(
        "--base-baseline", type=Path, default=Path("results/mnist_results.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("results/mnist_bool_solutions_report.html")
    )
    args = parser.parse_args()

    sol_data = json.loads(args.input.read_text(encoding="utf-8"))
    bool_data = (
        json.loads(args.bool_baseline.read_text(encoding="utf-8"))
        if args.bool_baseline.exists()
        else None
    )
    base_data = (
        json.loads(args.base_baseline.read_text(encoding="utf-8"))
        if args.base_baseline.exists()
        else None
    )
    html_str = build_solutions_report_html(sol_data, bool_data, base_data)
    args.output.write_text(html_str, encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
