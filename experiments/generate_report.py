"""Generate a self-contained HTML benchmark report from results/mnist_results.json."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path


def build_report_html(data: dict) -> str:
    exps_by_name = {e["name"]: e for e in data["experiments"]}

    primary = exps_by_name["gray_ap_group_8bit_hard"]
    sparse_ap = exps_by_name["gray_ap_sparse_ap_k2_8bit_hard"]
    binary = exps_by_name["binary_ap_group_8bit_hard"]
    bp = exps_by_name["bp_adam_float32"]

    payload_json = json.dumps(data)

    return f"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Gray-AP MNIST Benchmark Report</title>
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
    gap: 14px;
    width: 100%;
  }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 10px;
  }}
  @media (max-width: 560px) {{
    .kpi-grid {{
      grid-template-columns: repeat(2, minmax(0, 1fr));
    }}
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
    font-size: 20px;
    font-weight: 700;
    font-family: var(--font-mono, ui-monospace, monospace);
    letter-spacing: -0.02em;
  }}
  .kpi-sub {{
    font-size: 11px;
    opacity: 0.7;
    margin-top: 2px;
  }}
  .chart-head {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 10px;
  }}
  .chart-title {{
    font-size: 14px;
    font-weight: 600;
  }}
  .chart-note {{
    font-size: 11px;
    opacity: 0.7;
  }}
  .legend {{
    display: flex;
    flex-wrap: wrap;
    gap: 10px 14px;
    margin-top: 8px;
    font-size: 11.5px;
  }}
  .legend-item {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }}
  .swatch {{
    width: 11px;
    height: 11px;
    border-radius: 2px;
    display: inline-block;
    flex-shrink: 0;
  }}
  svg.chart {{
    width: 100%;
    display: block;
    overflow: visible;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 11.5px;
  }}
  th, td {{
    text-align: left;
    padding: 6px 6px;
    border-bottom: 1px solid var(--border);
  }}
  th {{
    font-weight: 600;
    opacity: 0.78;
    font-size: 10.5px;
    white-space: nowrap;
  }}
  td.num, th.num {{
    text-align: right;
    font-family: var(--font-mono, ui-monospace, monospace);
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
  }}
  tr:last-child td {{
    border-bottom: none;
  }}
  .table-wrap {{
    overflow-x: auto;
  }}
  .pill {{
    display: inline-block;
    padding: 1px 6px;
    border-radius: 4px;
    font-size: 10.5px;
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
      <div class="kpi-label">Gray-AP (8-bit, group)</div>
      <div class="kpi-val" style="color: var(--chart-1);">{primary["final_test_acc_hard"]*100:.2f}%</div>
      <div class="kpi-sub">BPなし・層並列・整数重み</div>
    </div>
    <div class="box">
      <div class="kpi-label">Gray-AP (8-bit, sparse)</div>
      <div class="kpi-val" style="color: var(--chart-4);">{sparse_ap["final_test_acc_hard"]*100:.2f}%</div>
      <div class="kpi-sub">符号なし疎到達 (k=2)</div>
    </div>
    <div class="box">
      <div class="kpi-label">Binary-AP (8-bit, 対照)</div>
      <div class="kpi-val" style="color: var(--destructive);">{binary["final_test_acc_hard"]*100:.2f}%</div>
      <div class="kpi-sub">通常2進 (ハミング崖で崩壊)</div>
    </div>
    <div class="box">
      <div class="kpi-label">BP + Adam (float32)</div>
      <div class="kpi-val" style="color: var(--chart-3);">{bp["final_test_acc_hard"]*100:.2f}%</div>
      <div class="kpi-sub">標準誤差逆伝播ベースライン</div>
    </div>
  </div>

  <div class="box">
    <div class="chart-head">
      <div class="chart-title">MNIST Test Accuracy 推移 (15 Epochs, 784→500→500→10)</div>
      <div class="chart-note">Hard 量子化推論精度 (lr={html.escape(str(data.get("chosen_lr", "")))}, max_w_step_frac=0.01)</div>
    </div>
    <svg id="curve-svg" class="chart" height="270" viewBox="0 0 680 270" preserveAspectRatio="none"></svg>
    <div id="curve-legend" class="legend"></div>
  </div>

  <div class="box">
    <div class="chart-head">
      <div class="chart-title">ビット幅スイープ (2/4/6/8-bit) &amp; Soft / Hard・構造比較</div>
      <div class="chart-note">最終エポック Test Accuracy (%)</div>
    </div>
    <svg id="bar-svg" class="chart" height="240" viewBox="0 0 680 240" preserveAspectRatio="none"></svg>
    <div id="bar-legend" class="legend"></div>
  </div>

  <div class="box">
    <div class="chart-head">
      <div class="chart-title">全実験サマリー &amp; 1ステップ最大整数跳躍幅 (L1)</div>
      <div class="chart-note">Device: {html.escape(str(data.get("device_info", {}).get("selected_device", "")))}</div>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>手法 / 条件</th>
            <th>符号・ルーティング</th>
            <th class="num">Hard 最終</th>
            <th class="num">Soft 最終</th>
            <th class="num">Hard Best</th>
            <th class="num">最大跳躍 (|Δq|&gt;1)</th>
            <th class="num">秒/ep</th>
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

(function renderCurves() {{
  const svg = document.getElementById("curve-svg");
  const legend = document.getElementById("curve-legend");
  const series = [
    {{ key: "bp_adam_float32", label: "BP + Adam (float32)", color: "var(--chart-3)", dash: "5,4" }},
    {{ key: "gray_ap_sparse_ap_k2_8bit_hard", label: "Gray-AP (8-bit, sparse_ap)", color: "var(--chart-4)", dash: "3,3" }},
    {{ key: "gray_ap_group_8bit_hard", label: "Gray-AP (8-bit, group)", color: "var(--chart-1)", dash: "" }},
    {{ key: "gray_ap_dfa_8bit_hard", label: "Gray-AP (8-bit, DFA)", color: "var(--chart-2)", dash: "" }},
    {{ key: "gray_no_parity_ap_group_8bit_hard", label: "Gray-AP (parityなし)", color: "var(--warning)", dash: "" }},
    {{ key: "binary_ap_group_6bit_hard", label: "Binary-AP (6-bit, 通常2進)", color: "var(--chart-6)", dash: "4,3" }},
    {{ key: "binary_ap_group_8bit_hard", label: "Binary-AP (8-bit, 通常2進)", color: "var(--destructive)", dash: "" }},
  ].filter(s => byName[s.key]);

  const W = 680, H = 270;
  const pad = {{ l: 46, r: 16, t: 14, b: 30 }};
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;

  const allVals = series.flatMap(s => byName[s.key].history.map(h => h.test_acc_hard * 100));
  const minY = Math.max(0, Math.floor(Math.min(...allVals) / 10) * 10);
  const maxY = 100;
  const epochs = byName[series[0].key].history.length;

  const xPos = ep => pad.l + ((ep - 1) / Math.max(epochs - 1, 1)) * pw;
  const yPos = v => pad.t + ((maxY - v) / Math.max(maxY - minY, 1)) * ph;

  const stepY = (maxY - minY) <= 40 ? 10 : 20;
  for (let v = minY; v <= maxY; v += stepY) {{
    const y = yPos(v);
    svg.appendChild(svgEl("line", {{ x1: pad.l, y1: y, x2: W - pad.r, y2: y, stroke: "var(--border)", "stroke-width": 1 }}));
    const lbl = svgEl("text", {{ x: pad.l - 7, y: y + 4, "text-anchor": "end", fill: "var(--foreground)", opacity: 0.7, "font-size": 11 }});
    lbl.textContent = v + "%";
    svg.appendChild(lbl);
  }}
  for (let ep = 1; ep <= epochs; ep += (epochs > 10 ? 2 : 1)) {{
    const x = xPos(ep);
    const lbl = svgEl("text", {{ x: x, y: H - 8, "text-anchor": "middle", fill: "var(--foreground)", opacity: 0.7, "font-size": 11 }});
    lbl.textContent = "E" + ep;
    svg.appendChild(lbl);
  }}

  for (const s of series) {{
    const hist = byName[s.key].history;
    const d = hist.map((h, i) => `${{i === 0 ? "M" : "L"}}${{xPos(h.epoch).toFixed(1)}},${{yPos(h.test_acc_hard * 100).toFixed(1)}}`).join(" ");
    const pathAttrs = {{ d, fill: "none", stroke: s.color, "stroke-width": 2.4, "stroke-linejoin": "round", "stroke-linecap": "round" }};
    if (s.dash) pathAttrs["stroke-dasharray"] = s.dash;
    svg.appendChild(svgEl("path", pathAttrs));

    const last = hist[hist.length - 1];
    svg.appendChild(svgEl("circle", {{ cx: xPos(last.epoch), cy: yPos(last.test_acc_hard * 100), r: 3.4, fill: s.color }}));

    const item = document.createElement("div");
    item.className = "legend-item";
    item.innerHTML = `<span class="swatch" style="background:${{s.color}};"></span><span>${{s.label}} (${{(last.test_acc_hard * 100).toFixed(2)}}%)</span>`;
    legend.appendChild(item);
  }}
}})();

(function renderBars() {{
  const svg = document.getElementById("bar-svg");
  const legend = document.getElementById("bar-legend");
  const items = [
    {{ key: "gray_ap_group_2bit_hard", label: "Gray 2-bit" }},
    {{ key: "gray_ap_group_4bit_hard", label: "Gray 4-bit" }},
    {{ key: "gray_ap_group_6bit_hard", label: "Gray 6-bit" }},
    {{ key: "gray_ap_group_8bit_hard", label: "Gray 8-bit" }},
    {{ key: "gray_ap_group_8bit_soft", label: "Gray 8b Soft" }},
    {{ key: "gray_ap_linear_1layer_8bit_hard", label: "1層線形 8b" }},
  ].filter(it => byName[it.key]);

  const W = 680, H = 240;
  const pad = {{ l: 46, r: 16, t: 18, b: 36 }};
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;

  const vals = items.flatMap(it => [byName[it.key].final_test_acc_hard * 100, byName[it.key].final_test_acc_soft * 100]);
  const minY = Math.max(0, Math.floor(Math.min(...vals) / 10) * 10 - 10);
  const maxY = 100;
  const yPos = v => pad.t + ((maxY - v) / Math.max(maxY - minY, 1)) * ph;

  const stepY = (maxY - minY) <= 50 ? 10 : 20;
  for (let v = Math.ceil(minY / stepY) * stepY; v <= 100; v += stepY) {{
    const y = yPos(v);
    svg.appendChild(svgEl("line", {{ x1: pad.l, y1: y, x2: W - pad.r, y2: y, stroke: "var(--border)", "stroke-width": 1 }}));
    const lbl = svgEl("text", {{ x: pad.l - 7, y: y + 4, "text-anchor": "end", fill: "var(--foreground)", opacity: 0.7, "font-size": 11 }});
    lbl.textContent = v + "%";
    svg.appendChild(lbl);
  }}

  const slotW = pw / items.length;
  const barW = Math.min(26, slotW * 0.3);
  items.forEach((it, idx) => {{
    const exp = byName[it.key];
    const cx = pad.l + slotW * (idx + 0.5);
    const hardV = exp.final_test_acc_hard * 100;
    const softV = exp.final_test_acc_soft * 100;

    const yH = yPos(hardV);
    svg.appendChild(svgEl("rect", {{ x: cx - barW - 2, y: yH, width: barW, height: pad.t + ph - yH, rx: 3, fill: "var(--chart-1)" }}));
    const tH = svgEl("text", {{ x: cx - barW / 2 - 2, y: yH - 4, "text-anchor": "middle", fill: "var(--foreground)", "font-size": 10, "font-weight": 600 }});
    tH.textContent = hardV.toFixed(1);
    svg.appendChild(tH);

    const yS = yPos(softV);
    svg.appendChild(svgEl("rect", {{ x: cx + 2, y: yS, width: barW, height: pad.t + ph - yS, rx: 3, fill: "var(--chart-5)" }}));
    const tS = svgEl("text", {{ x: cx + barW / 2 + 2, y: yS - 4, "text-anchor": "middle", fill: "var(--foreground)", opacity: 0.85, "font-size": 10 }});
    tS.textContent = softV.toFixed(1);
    svg.appendChild(tS);

    const xLbl = svgEl("text", {{ x: cx, y: H - 10, "text-anchor": "middle", fill: "var(--foreground)", opacity: 0.8, "font-size": 10.5 }});
    xLbl.textContent = it.label;
    svg.appendChild(xLbl);
  }});

  [
    ["Hard 量子化評価", "var(--chart-1)"],
    ["Soft 確率期待値評価", "var(--chart-5)"],
  ].forEach(([text, color]) => {{
    const item = document.createElement("div");
    item.className = "legend-item";
    item.innerHTML = `<span class="swatch" style="background:${{color}};"></span><span>${{text}}</span>`;
    legend.appendChild(item);
  }});
}})();

(function renderTable() {{
  const tbody = document.getElementById("summary-tbody");
  const metaMap = {{
    gray_ap_group_8bit_hard: ["Gray-AP (8-bit, group, hard)", "Gray / group"],
    gray_ap_group_8bit_soft: ["Gray-AP (8-bit, group, soft)", "Gray / group"],
    gray_ap_group_6bit_hard: ["Gray-AP (6-bit, group, hard)", "Gray / group"],
    gray_ap_group_4bit_hard: ["Gray-AP (4-bit, group, hard)", "Gray / group"],
    gray_ap_group_2bit_hard: ["Gray-AP (2-bit, group, hard)", "Gray / group"],
    binary_ap_group_6bit_hard: ["Binary-AP (6-bit, group, hard)", "通常2進 / group"],
    binary_ap_group_8bit_hard: ["Binary-AP (8-bit, group, hard)", "通常2進 / group"],
    gray_no_parity_ap_group_8bit_hard: ["Gray-AP (8-bit, parityなし)", "Gray(符号無) / group"],
    gray_ap_linear_1layer_8bit_hard: ["Gray-AP (1層線形 784→10)", "Gray / 1層"],
    gray_ap_sparse_ap_k2_8bit_hard: ["Gray-AP (8-bit, sparse_ap k=2)", "Gray / sparse_ap"],
    gray_ap_dfa_8bit_hard: ["Gray-AP (8-bit, DFA)", "Gray / DFA"],
    bp_adam_float32: ["BP + Adam (float32)", "Backprop"],
  }};
  for (const exp of DATA.experiments) {{
    const [title, tag] = metaMap[exp.name] || [exp.name, exp.type];
    const js = exp.jump_stats
      ? `${{exp.jump_stats.max_int_jump}} (${{(exp.jump_stats.frac_jump_gt1 * 100).toFixed(1)}}%)`
      : "—";
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${{title}}</td>
      <td><span class="pill">${{tag}}</span></td>
      <td class="num">${{(exp.final_test_acc_hard * 100).toFixed(2)}}%</td>
      <td class="num">${{(exp.final_test_acc_soft * 100).toFixed(2)}}%</td>
      <td class="num">${{(exp.best_test_acc_hard * 100).toFixed(2)}}%</td>
      <td class="num">${{js}}</td>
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
    parser.add_argument("--input", type=Path, default=Path("results/mnist_results.json"))
    parser.add_argument("--output", type=Path, default=Path("results/mnist_report.html"))
    args = parser.parse_args()

    data = json.loads(args.input.read_text(encoding="utf-8"))
    html_str = build_report_html(data)
    args.output.write_text(html_str, encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
