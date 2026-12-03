"""Generate a self-contained HTML report from results/mnist_bool_ap_results.json."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path


def build_bool_ap_report_html(bool_data: dict, base_data: dict | None = None) -> str:
    exps_by_name = {e["name"]: e for e in bool_data["experiments"]}

    best_bin_3l = max(
        (e for e in bool_data["experiments"] if e["config"]["encoding"] == "binary" and e["config"]["hidden_dims"]),
        key=lambda e: e["best_test_acc"],
    )
    best_gray_3l = max(
        (e for e in bool_data["experiments"] if e["config"]["encoding"] == "gray" and e["config"]["hidden_dims"]),
        key=lambda e: e["best_test_acc"],
    )
    local_gray_8 = exps_by_name["gray_bool_local_maj_8bit"]
    local_bin_8 = exps_by_name["binary_bool_local_maj_8bit"]

    base_by_name = {e["name"]: e for e in base_data.get("experiments", [])} if base_data else {}
    ref_gray_ap = base_by_name.get("gray_ap_group_8bit_hard", {}).get("final_test_acc_hard", 0.9738)
    ref_bp_adam = base_by_name.get("bp_adam_float32", {}).get("final_test_acc_hard", 0.9782)

    payload = {
        "experiments": bool_data["experiments"],
        "chosen_flip_probs": bool_data.get("chosen_flip_probs", {}),
        "device": bool_data.get("device_info", {}).get("selected_device", ""),
        "ref_gray_ap": ref_gray_ap,
        "ref_bp_adam": ref_bp_adam,
    }
    payload_json = json.dumps(payload)

    return f"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>BoolFlipAP MNIST Benchmark Report</title>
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
  .chart-title {{
    font-size: 13.5px;
    font-weight: 600;
  }}
  .chart-note {{
    font-size: 11px;
    opacity: 0.72;
  }}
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
  svg.chart {{
    width: 100%;
    display: block;
    overflow: visible;
  }}
  .table-wrap {{
    overflow-x: auto;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 11.2px;
  }}
  th, td {{
    text-align: left;
    padding: 5px 6px;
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
  .pill {{
    display: inline-block;
    padding: 1px 6px;
    border-radius: 4px;
    font-size: 10px;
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
      <div class="kpi-label">Binary Bool-AP (最良 3層)</div>
      <div class="kpi-val" style="color: var(--chart-1);">{best_bin_3l["best_test_acc"]*100:.2f}%</div>
      <div class="kpi-sub">8-bit routed / 最終 {best_bin_3l["final_test_acc"]*100:.2f}%</div>
    </div>
    <div class="box">
      <div class="kpi-label">Gray Bool-AP (最良 3層)</div>
      <div class="kpi-val" style="color: var(--chart-2);">{best_gray_3l["best_test_acc"]*100:.2f}%</div>
      <div class="kpi-sub">6-bit routed / 最終 {best_gray_3l["final_test_acc"]*100:.2f}%</div>
    </div>
    <div class="box">
      <div class="kpi-label">厳密1bit local_io (8-bit)</div>
      <div class="kpi-val" style="color: var(--warning);">{local_bin_8["best_test_acc"]*100:.2f}%</div>
      <div class="kpi-sub">Bin 最終{local_bin_8["final_test_acc"]*100:.1f}% / Gray 最終{local_gray_8["final_test_acc"]*100:.1f}%</div>
    </div>
    <div class="box">
      <div class="kpi-label">参照: 旧 Gray-AP (8b)</div>
      <div class="kpi-val" style="color: var(--chart-3);">{ref_gray_ap*100:.2f}%</div>
      <div class="kpi-sub">BP Adam {ref_bp_adam*100:.2f}% (旧Binaryは15.01%)</div>
    </div>
  </div>

  <div class="box">
    <div class="chart-head">
      <div class="chart-title">ビット幅 (2/4/6/8-bit) 別の到達精度 (Best Test Accuracy, io_majority)</div>
      <div class="chart-note">完全ビット独立・純粋 bool フリップ (15 Epochs, MPS)</div>
    </div>
    <svg id="bits-svg" class="chart" height="230" viewBox="0 0 680 230" preserveAspectRatio="none"></svg>
    <div id="bits-legend" class="legend"></div>
  </div>

  <div class="box">
    <div class="chart-head">
      <div class="chart-title">8-bit 更新則・I/O配線別 精度比較 (Best vs Final Test Accuracy)</div>
      <div class="chart-note">濃い棒: Best / 薄い棒: Final (Epoch 15)</div>
    </div>
    <svg id="rules-svg" class="chart" height="250" viewBox="0 0 680 250" preserveAspectRatio="none"></svg>
    <div id="rules-legend" class="legend"></div>
  </div>

  <div class="box">
    <div class="chart-head">
      <div class="chart-title">学習後整数重みの偏り (Layer 0) — Gray 負側ドリフト vs Binary 対称性</div>
      <div class="chart-note">Device: {html.escape(str(bool_data.get("device_info", {}).get("selected_device", "")))} | fp(Gray/Bin): {html.escape(str(bool_data.get("chosen_flip_probs", {}).get("gray_maj")))} / {html.escape(str(bool_data.get("chosen_flip_probs", {}).get("binary_maj")))}</div>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>実験条件</th>
            <th>符号 / I/O</th>
            <th class="num">Best</th>
            <th class="num">Final</th>
            <th class="num">L0 平均 (mean)</th>
            <th class="num">正 / 負 / 0 比率</th>
            <th class="num">フリップ率</th>
          </tr>
        </thead>
        <tbody id="stats-tbody"></tbody>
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

(function renderBitWidthChart() {{
  const svg = document.getElementById("bits-svg");
  const legend = document.getElementById("bits-legend");
  const bits = [2, 4, 6, 8];
  const series = [
    {{ prefix: "binary_bool_routed_maj_", label: "Binary 3層 routed", color: "var(--chart-1)", dash: "" }},
    {{ prefix: "binary_bool_1layer_maj_", label: "Binary 1層線形", color: "var(--chart-4)", dash: "4,3" }},
    {{ prefix: "gray_bool_1layer_maj_", label: "Gray 1層線形", color: "var(--chart-5)", dash: "4,3" }},
    {{ prefix: "gray_bool_routed_maj_", label: "Gray 3層 routed", color: "var(--chart-2)", dash: "" }},
    {{ prefix: "gray_bool_local_maj_", label: "Gray 3層 local_io", color: "var(--destructive)", dash: "" }},
  ];

  const W = 680, H = 230;
  const pad = {{ l: 44, r: 24, t: 18, b: 30 }};
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;

  const xPos = idx => pad.l + (idx / (bits.length - 1)) * pw;
  const yPos = v => pad.t + ((100 - v) / 100) * ph;

  for (let v = 0; v <= 100; v += 20) {{
    const y = yPos(v);
    svg.appendChild(svgEl("line", {{ x1: pad.l, y1: y, x2: W - pad.r, y2: y, stroke: "var(--border)", "stroke-width": 1 }}));
    const lbl = svgEl("text", {{ x: pad.l - 7, y: y + 4, "text-anchor": "end", fill: "var(--foreground)", opacity: 0.72, "font-size": 10.5 }});
    lbl.textContent = v + "%";
    svg.appendChild(lbl);
  }}
  bits.forEach((b, i) => {{
    const x = xPos(i);
    svg.appendChild(svgEl("line", {{ x1: x, y1: pad.t, x2: x, y2: H - pad.b, stroke: "var(--border)", "stroke-width": 1, opacity: 0.5 }}));
    const lbl = svgEl("text", {{ x, y: H - 8, "text-anchor": "middle", fill: "var(--foreground)", opacity: 0.85, "font-size": 11 }});
    lbl.textContent = b + "-bit";
    svg.appendChild(lbl);
  }});

  // Reference lines for earlier Gray-AP and BP Adam
  const refs = [
    {{ val: DATA.ref_bp_adam * 100, label: `BP Adam (${{(DATA.ref_bp_adam*100).toFixed(2)}}%)`, color: "var(--chart-3)", dy: -4 }},
    {{ val: DATA.ref_gray_ap * 100, label: `旧GrayAP (${{(DATA.ref_gray_ap*100).toFixed(2)}}%)`, color: "var(--muted-foreground, var(--foreground))", dy: 11 }},
  ];
  refs.forEach(r => {{
    const ry = yPos(r.val);
    svg.appendChild(svgEl("line", {{ x1: pad.l, y1: ry, x2: W - pad.r, y2: ry, stroke: r.color, "stroke-width": 1.3, "stroke-dasharray": "5,4", opacity: 0.8 }}));
    const t = svgEl("text", {{ x: pad.l + 4, y: ry + r.dy, fill: r.color, "font-size": 9.5, opacity: 0.9 }});
    t.textContent = r.label;
    svg.appendChild(t);
  }});

  series.forEach(s => {{
    const pts = bits.map((b, i) => {{
      const exp = byName[s.prefix + b + "bit"];
      return {{ x: xPos(i), y: yPos(exp.best_test_acc * 100), val: exp.best_test_acc * 100 }};
    }});
    const d = pts.map((p, i) => `${{i === 0 ? "M" : "L"}}${{p.x.toFixed(1)}},${{p.y.toFixed(1)}}`).join(" ");
    const attrs = {{ d, fill: "none", stroke: s.color, "stroke-width": 2.4, "stroke-linecap": "round", "stroke-linejoin": "round" }};
    if (s.dash) attrs["stroke-dasharray"] = s.dash;
    svg.appendChild(svgEl("path", attrs));
    pts.forEach(p => {{
      svg.appendChild(svgEl("circle", {{ cx: p.x, cy: p.y, r: 3.4, fill: s.color }}));
    }});
    const last = pts[pts.length - 1];
    const item = document.createElement("div");
    item.className = "legend-item";
    item.innerHTML = `<span class="swatch" style="background:${{s.color}};"></span><span>${{s.label}} (8b: ${{last.val.toFixed(1)}}%)</span>`;
    legend.appendChild(item);
  }});
}})();

(function renderRulesChart() {{
  const svg = document.getElementById("rules-svg");
  const legend = document.getElementById("rules-legend");
  const rows = [
    {{ key: "binary_bool_routed_maj_8bit", label: "Binary 3層 routed (majority)", color: "var(--chart-1)" }},
    {{ key: "binary_bool_1layer_maj_8bit", label: "Binary 1層線形 (majority)", color: "var(--chart-1)" }},
    {{ key: "binary_bool_routed_stoch_8bit", label: "Binary 3層 routed (stochastic)", color: "var(--chart-4)" }},
    {{ key: "gray_bool_1layer_maj_8bit", label: "Gray 1層線形 (majority)", color: "var(--chart-2)" }},
    {{ key: "gray_bool_routed_maj_8bit", label: "Gray 3層 routed (majority)", color: "var(--chart-2)" }},
    {{ key: "gray_bool_routed_stoch_8bit", label: "Gray 3層 routed (stochastic)", color: "var(--chart-5)" }},
    {{ key: "binary_bool_local_maj_8bit", label: "Binary 3層 local_io (majority)", color: "var(--warning)" }},
    {{ key: "gray_bool_local_maj_8bit", label: "Gray 3層 local_io (majority)", color: "var(--destructive)" }},
    {{ key: "gray_bool_blind_toggle_8bit", label: "Gray 3層 blind_toggle", color: "var(--destructive)" }},
  ].filter(r => byName[r.key]);

  const W = 680, H = 250;
  const pad = {{ l: 210, r: 44, t: 10, b: 22 }};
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

  const slotH = ph / rows.length;
  const barH = Math.max(7, slotH * 0.34);
  rows.forEach((r, i) => {{
    const exp = byName[r.key];
    const bestV = exp.best_test_acc * 100;
    const finalV = exp.final_test_acc * 100;
    const cy = pad.t + slotH * (i + 0.5);

    const lbl = svgEl("text", {{ x: pad.l - 8, y: cy + 3.5, "text-anchor": "end", fill: "var(--foreground)", opacity: 0.88, "font-size": 10.5 }});
    lbl.textContent = r.label;
    svg.appendChild(lbl);

    const wB = (bestV / 100) * pw;
    const wF = (finalV / 100) * pw;
    svg.appendChild(svgEl("rect", {{ x: pad.l, y: cy - barH - 1, width: wB, height: barH, rx: 2, fill: r.color }}));
    svg.appendChild(svgEl("rect", {{ x: pad.l, y: cy + 1, width: wF, height: barH, rx: 2, fill: r.color, opacity: 0.42 }}));

    const valTxt = svgEl("text", {{ x: pad.l + Math.max(wB, wF) + 5, y: cy + 3.5, fill: "var(--foreground)", opacity: 0.85, "font-size": 10, "font-family": "var(--font-mono, monospace)" }});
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

(function renderTable() {{
  const tbody = document.getElementById("stats-tbody");
  const rows = [
    ["binary_bool_routed_maj_8bit", "Binary 8-bit (routed, maj)", "Bin / routed"],
    ["gray_bool_routed_maj_8bit", "Gray 8-bit (routed, maj)", "Gray / routed"],
    ["binary_bool_routed_maj_2bit", "Binary 2-bit (routed, maj)", "Bin / routed"],
    ["gray_bool_routed_maj_2bit", "Gray 2-bit (routed, maj)", "Gray / routed"],
    ["binary_bool_1layer_maj_4bit", "Binary 4-bit (1層, maj)", "Bin / 1層"],
    ["gray_bool_1layer_maj_4bit", "Gray 4-bit (1層, maj)", "Gray / 1層"],
    ["binary_bool_local_maj_8bit", "Binary 8-bit (local_io, maj)", "Bin / local"],
    ["gray_bool_local_maj_8bit", "Gray 8-bit (local_io, maj)", "Gray / local"],
  ];
  for (const [key, title, tag] of rows) {{
    const exp = byName[key];
    if (!exp) continue;
    const ws = exp.integer_weight_stats;
    const w0Key = Object.keys(ws).find(k => k.endsWith(".weight"));
    const w0 = ws[w0Key];
    const flip = exp.history[exp.history.length - 1].avg_flip_rate;
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${{title}}</td>
      <td><span class="pill">${{tag}}</span></td>
      <td class="num">${{(exp.best_test_acc * 100).toFixed(2)}}%</td>
      <td class="num">${{(exp.final_test_acc * 100).toFixed(2)}}%</td>
      <td class="num">${{w0.mean.toFixed(2)}}</td>
      <td class="num">${{(w0.frac_positive*100).toFixed(1)}} / ${{(w0.frac_negative*100).toFixed(1)}} / ${{(w0.frac_zero*100).toFixed(1)}}%</td>
      <td class="num">${{(flip * 100).toFixed(3)}}%</td>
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
    parser.add_argument("--input", type=Path, default=Path("results/mnist_bool_ap_results.json"))
    parser.add_argument("--baseline", type=Path, default=Path("results/mnist_results.json"))
    parser.add_argument("--output", type=Path, default=Path("results/mnist_bool_ap_report.html"))
    args = parser.parse_args()

    bool_data = json.loads(args.input.read_text(encoding="utf-8"))
    base_data = json.loads(args.baseline.read_text(encoding="utf-8")) if args.baseline.exists() else None
    html_str = build_bool_ap_report_html(bool_data, base_data)
    args.output.write_text(html_str, encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
