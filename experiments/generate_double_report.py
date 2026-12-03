"""Generate self-contained HTML report from results/mnist_double_results.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def build_double_report_html(data: dict) -> str:
    by_name = {e["name"]: e for e in data["experiments"]}
    f53 = by_name["gray_ap_f64_53bit_reflect"]
    f64 = by_name["gray_ap_f64_64bit_reflect"]
    ieee = by_name["gray_ap_ieee_float64"]
    bp = by_name["bp_adam_float64"]

    payload_json = json.dumps(data)

    return f"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Gray-AP Double Precision (float64) Report</title>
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
      <div class="kpi-label">Gray-AP 53-bit (reflect)</div>
      <div class="kpi-val" style="color: var(--chart-1);">{f53["final_test_acc_hard"]*100:.2f}%</div>
      <div class="kpi-sub">float64 仮数部相当精度</div>
    </div>
    <div class="box">
      <div class="kpi-label">Gray-AP 64-bit (reflect)</div>
      <div class="kpi-val" style="color: var(--chart-2);">{f64["final_test_acc_hard"]*100:.2f}%</div>
      <div class="kpi-sub">64-bit 下駄履き Gray</div>
    </div>
    <div class="box">
      <div class="kpi-label">Gray-AP IEEE-754 float64</div>
      <div class="kpi-val" style="color: var(--chart-4);">{ieee["final_test_acc_hard"]*100:.2f}%</div>
      <div class="kpi-sub">64-bit IEEE754 ビット表現</div>
    </div>
    <div class="box">
      <div class="kpi-label">BP + Adam (float64)</div>
      <div class="kpi-val" style="color: var(--chart-3);">{bp["final_test_acc_hard"]*100:.2f}%</div>
      <div class="kpi-sub">倍精度 Backprop 基準線</div>
    </div>
  </div>

  <div class="box">
    <div class="chart-head">
      <div class="chart-title">倍精度 (float64) MNIST Test Accuracy 推移 (10 Epochs, 784→256→256→10)</div>
      <div class="chart-note">CPU float64 / batch=256 / lr={data["lr"]}</div>
    </div>
    <svg id="curve-svg" class="chart" height="270" viewBox="0 0 680 270" preserveAspectRatio="none"></svg>
    <div id="curve-legend" class="legend"></div>
  </div>

  <div class="box">
    <div class="chart-head">
      <div class="chart-title">ビット幅スケーリング (8→64-bit &amp; IEEE-754 float64): 精度・エポック時間・メモリ</div>
      <div class="chart-note">棒: Hard Accuracy (%) / 破線: 平均秒/epoch</div>
    </div>
    <svg id="scale-svg" class="chart" height="240" viewBox="0 0 680 240" preserveAspectRatio="none"></svg>
    <div id="scale-legend" class="legend"></div>
  </div>

  <div class="box">
    <div class="chart-head">
      <div class="chart-title">倍精度実験サマリー (全 8 条件)</div>
      <div class="chart-note">64-bit では 1 重みあたり 64 個の float64 確率を保持 (512 B/weight)</div>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>手法 / 条件</th>
            <th>更新則</th>
            <th class="num">Hard 最終</th>
            <th class="num">Soft 最終</th>
            <th class="num">L1 解像度</th>
            <th class="num">状態メモリ</th>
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
    {{ key: "bp_adam_float64", label: "BP + Adam (float64)", color: "var(--chart-3)", dash: "5,4" }},
    {{ key: "gray_ap_f64_64bit_reflect", label: "Gray-AP 64-bit (reflect)", color: "var(--chart-2)", dash: "" }},
    {{ key: "gray_ap_f64_53bit_reflect", label: "Gray-AP 53-bit (reflect)", color: "var(--chart-1)", dash: "" }},
    {{ key: "gray_ap_f64_32bit_reflect", label: "Gray-AP 32-bit (reflect)", color: "var(--chart-5)", dash: "4,3" }},
    {{ key: "gray_ap_f64_16bit_reflect", label: "Gray-AP 16-bit (reflect)", color: "var(--chart-6)", dash: "2,3" }},
    {{ key: "gray_ap_f64_8bit_reflect", label: "Gray-AP 8-bit (reflect)", color: "var(--info)", dash: "2,2" }},
    {{ key: "gray_ap_ieee_float64", label: "Gray-AP IEEE-754 float64", color: "var(--chart-4)", dash: "" }},
    {{ key: "gray_ap_f64_64bit_clamp", label: "Gray-AP 64-bit (clamp・凍結)", color: "var(--destructive)", dash: "" }},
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

  const stepY = (maxY - minY) <= 50 ? 10 : 20;
  for (let v = minY; v <= maxY; v += stepY) {{
    const y = yPos(v);
    svg.appendChild(svgEl("line", {{ x1: pad.l, y1: y, x2: W - pad.r, y2: y, stroke: "var(--border)", "stroke-width": 1 }}));
    const lbl = svgEl("text", {{ x: pad.l - 7, y: y + 4, "text-anchor": "end", fill: "var(--foreground)", opacity: 0.7, "font-size": 11 }});
    lbl.textContent = v + "%";
    svg.appendChild(lbl);
  }}
  for (let ep = 1; ep <= epochs; ep++) {{
    const x = xPos(ep);
    const lbl = svgEl("text", {{ x: x, y: H - 8, "text-anchor": "middle", fill: "var(--foreground)", opacity: 0.7, "font-size": 11 }});
    lbl.textContent = "E" + ep;
    svg.appendChild(lbl);
  }}

  for (const s of series) {{
    const hist = byName[s.key].history;
    const d = hist.map((h, i) => `${{i === 0 ? "M" : "L"}}${{xPos(h.epoch).toFixed(1)}},${{yPos(h.test_acc_hard * 100).toFixed(1)}}`).join(" ");
    const pathAttrs = {{ d, fill: "none", stroke: s.color, "stroke-width": 2.3, "stroke-linejoin": "round", "stroke-linecap": "round" }};
    if (s.dash) pathAttrs["stroke-dasharray"] = s.dash;
    svg.appendChild(svgEl("path", pathAttrs));

    const last = hist[hist.length - 1];
    svg.appendChild(svgEl("circle", {{ cx: xPos(last.epoch), cy: yPos(last.test_acc_hard * 100), r: 3.3, fill: s.color }}));

    const item = document.createElement("div");
    item.className = "legend-item";
    item.innerHTML = `<span class="swatch" style="background:${{s.color}};"></span><span>${{s.label}} (${{(last.test_acc_hard * 100).toFixed(2)}}%)</span>`;
    legend.appendChild(item);
  }}
}})();

(function renderScale() {{
  const svg = document.getElementById("scale-svg");
  const legend = document.getElementById("scale-legend");
  const items = [
    {{ key: "gray_ap_f64_8bit_reflect", label: "8-bit" }},
    {{ key: "gray_ap_f64_16bit_reflect", label: "16-bit" }},
    {{ key: "gray_ap_f64_32bit_reflect", label: "32-bit" }},
    {{ key: "gray_ap_f64_53bit_reflect", label: "53-bit" }},
    {{ key: "gray_ap_f64_64bit_reflect", label: "64-bit" }},
    {{ key: "gray_ap_ieee_float64", label: "IEEE-f64" }},
  ].filter(it => byName[it.key]);

  const W = 680, H = 240;
  const pad = {{ l: 46, r: 46, t: 18, b: 36 }};
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;

  const minAcc = 90, maxAcc = 100;
  const yAcc = v => pad.t + ((maxAcc - Math.max(minAcc, Math.min(maxAcc, v))) / (maxAcc - minAcc)) * ph;

  const maxSec = Math.max(...items.map(it => byName[it.key].avg_epoch_sec), 1.0) * 1.15;
  const ySec = s => pad.t + ((maxSec - s) / maxSec) * ph;

  for (let v = 90; v <= 100; v += 2) {{
    const y = yAcc(v);
    svg.appendChild(svgEl("line", {{ x1: pad.l, y1: y, x2: W - pad.r, y2: y, stroke: "var(--border)", "stroke-width": 1 }}));
    const lbl = svgEl("text", {{ x: pad.l - 7, y: y + 4, "text-anchor": "end", fill: "var(--foreground)", opacity: 0.7, "font-size": 11 }});
    lbl.textContent = v + "%";
    svg.appendChild(lbl);
  }}
  const rLbl = svgEl("text", {{ x: W - pad.r + 7, y: pad.t + 4, "text-anchor": "start", fill: "var(--warning)", "font-size": 10.5 }});
  rLbl.textContent = maxSec.toFixed(1) + "s";
  svg.appendChild(rLbl);
  const rLbl0 = svgEl("text", {{ x: W - pad.r + 7, y: pad.t + ph + 4, "text-anchor": "start", fill: "var(--warning)", "font-size": 10.5 }});
  rLbl0.textContent = "0s";
  svg.appendChild(rLbl0);

  const slotW = pw / items.length;
  const barW = Math.min(36, slotW * 0.45);
  const pts = [];
  items.forEach((it, idx) => {{
    const exp = byName[it.key];
    const cx = pad.l + slotW * (idx + 0.5);
    const acc = exp.final_test_acc_hard * 100;
    const yB = yAcc(acc);

    svg.appendChild(svgEl("rect", {{ x: cx - barW / 2, y: yB, width: barW, height: pad.t + ph - yB, rx: 3, fill: "var(--chart-1)" }}));
    const tA = svgEl("text", {{ x: cx, y: yB - 5, "text-anchor": "middle", fill: "var(--foreground)", "font-size": 10.5, "font-weight": 600 }});
    tA.textContent = acc.toFixed(2) + "%";
    svg.appendChild(tA);

    const xLbl = svgEl("text", {{ x: cx, y: H - 10, "text-anchor": "middle", fill: "var(--foreground)", opacity: 0.85, "font-size": 11 }});
    xLbl.textContent = it.label + " (" + exp.gray_bits_memory_mb.toFixed(0) + "MB)";
    svg.appendChild(xLbl);

    pts.push([cx, ySec(exp.avg_epoch_sec), exp.avg_epoch_sec]);
  }});

  const dSec = pts.map((p, i) => `${{i === 0 ? "M" : "L"}}${{p[0].toFixed(1)}},${{p[1].toFixed(1)}}`).join(" ");
  svg.appendChild(svgEl("path", {{ d: dSec, fill: "none", stroke: "var(--warning)", "stroke-width": 2.2, "stroke-dasharray": "4,3" }}));
  pts.forEach(([x, y, sec]) => {{
    svg.appendChild(svgEl("circle", {{ cx: x, cy: y, r: 3.5, fill: "var(--warning)" }}));
  }});

  [
    ["Test Accuracy (%) [左軸]", "var(--chart-1)"],
    ["平均エポック時間 (s) [右軸]", "var(--warning)"],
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
    gray_ap_f64_8bit_reflect: ["Gray-AP 8-bit (float64)", "reflect"],
    gray_ap_f64_16bit_reflect: ["Gray-AP 16-bit (float64)", "reflect"],
    gray_ap_f64_32bit_reflect: ["Gray-AP 32-bit (float64)", "reflect"],
    gray_ap_f64_53bit_reflect: ["Gray-AP 53-bit (float64)", "reflect"],
    gray_ap_f64_64bit_reflect: ["Gray-AP 64-bit (float64)", "reflect"],
    gray_ap_ieee_float64: ["Gray-AP IEEE-754 float64", "IEEE-754 + sub-ULP"],
    gray_ap_f64_64bit_clamp: ["Gray-AP 64-bit (対照)", "clamp (凍結)"],
    bp_adam_float64: ["BP + Adam (float64)", "Backprop"],
  }};
  for (const exp of DATA.experiments) {{
    const [title, tag] = metaMap[exp.name] || [exp.name, exp.type];
    const softStr = exp.final_test_acc_soft === null ? "—" : `${{(exp.final_test_acc_soft * 100).toFixed(2)}}%`;
    const resStr = exp.effective_resolution_l1 === null
      ? (exp.name === "gray_ap_ieee_float64" ? "1 ULP (2^-52 相対)" : "float64")
      : exp.effective_resolution_l1.toExponential(1);
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${{title}}</td>
      <td><span class="pill">${{tag}}</span></td>
      <td class="num">${{(exp.final_test_acc_hard * 100).toFixed(2)}}%</td>
      <td class="num">${{softStr}}</td>
      <td class="num">${{resStr}}</td>
      <td class="num">${{exp.gray_bits_memory_mb.toFixed(1)}} MB</td>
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
    parser.add_argument("--input", type=Path, default=Path("results/mnist_double_results.json"))
    parser.add_argument("--output", type=Path, default=Path("results/mnist_double_report.html"))
    args = parser.parse_args()

    data = json.loads(args.input.read_text(encoding="utf-8"))
    args.output.write_text(build_double_report_html(data), encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
