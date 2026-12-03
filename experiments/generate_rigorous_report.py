"""Generate all 12 publication-ready SVG figures and interactive HTML report for SR-ULP.

Reads ``results/rigorous_evaluation_results.json`` and writes:
  - ``results/figures/01_loss_vs_tokens.svg`` ... ``12_memory_breakdown_stacked.svg``
  - ``results/rigorous_evaluation_report.html``
"""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any


PALETTE = [
    "#2563eb",  # blue
    "#059669",  # emerald
    "#dc2626",  # red
    "#7c3aed",  # violet
    "#d97706",  # amber
    "#0891b2",  # cyan
    "#db2777",  # pink
    "#4b5563",  # slate
    "#65a30d",  # lime
    "#ea580c",  # orange
    "#0d9488",  # teal
    "#9333ea",  # purple
    "#be123c",  # rose
    "#0369a1",  # sky
    "#15803d",  # green
    "#b45309",  # ochre
    "#4338ca",  # indigo
    "#0f766e",  # dark teal
    "#a21caf",  # fuchsia
    "#334155",  # dark slate
]


def _esc(v: Any) -> str:
    return html.escape(str(v))


def _svg_line_chart(
    title: str,
    xlabel: str,
    ylabel: str,
    series: list[dict[str, Any]],
    *,
    width: int = 740,
    height: int = 400,
    log_x: bool = False,
    log_y: bool = False,
) -> str:
    """Render a clean SVG multi-line chart with optional log axes and legend."""
    pad_l, pad_r, pad_t, pad_b = 70, 240, 42, 52
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b

    all_x: list[float] = []
    all_y: list[float] = []
    for s in series:
        for x, y in zip(s["x"], s["y"]):
            if x is None or y is None:
                continue
            xf = math.log10(max(float(x), 1e-12)) if log_x else float(x)
            yf = math.log10(max(float(y), 1e-12)) if log_y else float(y)
            if math.isfinite(xf) and math.isfinite(yf):
                all_x.append(xf)
                all_y.append(yf)

    if not all_x or not all_y:
        all_x = [0.0, 1.0]
        all_y = [0.0, 1.0]

    xmin, xmax = min(all_x), max(all_x)
    ymin, ymax = min(all_y), max(all_y)
    if xmax - xmin < 1e-9:
        xmax = xmin + 1.0
    if ymax - ymin < 1e-9:
        ymax = ymin + 1.0
    ymarg = (ymax - ymin) * 0.08
    ymin -= ymarg
    ymax += ymarg

    def _px(xv: float) -> float:
        t = math.log10(max(float(xv), 1e-12)) if log_x else float(xv)
        return pad_l + (t - xmin) / (xmax - xmin) * pw

    def _py(yv: float) -> float:
        t = math.log10(max(float(yv), 1e-12)) if log_y else float(yv)
        return pad_t + ph - (t - ymin) / (ymax - ymin) * ph

    def _fmt(v: float, is_log: bool) -> str:
        val = (10 ** v) if is_log else v
        if abs(val) >= 1e9:
            return f"{val/1e9:.1f}G"
        if abs(val) >= 1e6:
            return f"{val/1e6:.1f}M"
        if abs(val) >= 1e3:
            return f"{val/1e3:.1f}k"
        if abs(val) >= 10:
            return f"{val:.1f}"
        return f"{val:.2f}"

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" style="background:#fff;border:1px solid #e5e7eb;border-radius:6px">',
        f'<text x="{pad_l + pw/2:.1f}" y="24" text-anchor="middle" font-family="system-ui,sans-serif" font-size="14" font-weight="700" fill="#111827">{_esc(title)}</text>',
    ]
    # Gridlines & ticks
    for i in range(5):
        frac = i / 4.0
        gy = pad_t + ph - frac * ph
        yv = ymin + frac * (ymax - ymin)
        parts.append(f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{pad_l+pw}" y2="{gy:.1f}" stroke="#f3f4f6" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l-8}" y="{gy+4:.1f}" text-anchor="end" font-family="system-ui,sans-serif" font-size="10" fill="#6b7280">{_esc(_fmt(yv, log_y))}</text>')
        gx = pad_l + frac * pw
        xv = xmin + frac * (xmax - xmin)
        parts.append(f'<line x1="{gx:.1f}" y1="{pad_t}" x2="{gx:.1f}" y2="{pad_t+ph}" stroke="#f3f4f6" stroke-width="1"/>')
        parts.append(f'<text x="{gx:.1f}" y="{pad_t+ph+16}" text-anchor="middle" font-family="system-ui,sans-serif" font-size="10" fill="#6b7280">{_esc(_fmt(xv, log_x))}</text>')

    parts.append(f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="none" stroke="#9ca3af" stroke-width="1"/>')
    parts.append(f'<text x="{pad_l+pw/2:.1f}" y="{height-10}" text-anchor="middle" font-family="system-ui,sans-serif" font-size="11" fill="#374151">{_esc(xlabel)}</text>')
    parts.append(f'<text x="16" y="{pad_t+ph/2:.1f}" text-anchor="middle" transform="rotate(-90 16 {pad_t+ph/2:.1f})" font-family="system-ui,sans-serif" font-size="11" fill="#374151">{_esc(ylabel)}</text>')

    # Series lines + markers + legend
    for idx, s in enumerate(series):
        col = s.get("color", PALETTE[idx % len(PALETTE)])
        dash = ' stroke-dasharray="5,3"' if s.get("dashed") else ""
        pts = []
        for x, y in zip(s["x"], s["y"]):
            if x is None or y is None:
                continue
            pts.append((_px(float(x)), _py(float(y))))
        if pts:
            d_attr = " ".join(("M" if j == 0 else "L") + f"{px:.1f},{py:.1f}" for j, (px, py) in enumerate(pts))
            parts.append(f'<path d="{d_attr}" fill="none" stroke="{col}" stroke-width="2.2"{dash}/>')
            for px, py in pts:
                parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3" fill="{col}"/>')
        legend_step = 15 if len(series) > 15 else 18
        ly = pad_t + 12 + idx * legend_step
        lx = pad_l + pw + 12
        if ly < height - 10:
            parts.append(f'<line x1="{lx}" y1="{ly-4}" x2="{lx+16}" y2="{ly-4}" stroke="{col}" stroke-width="2.5"{dash}/>')
            parts.append(f'<text x="{lx+22}" y="{ly}" font-family="system-ui,sans-serif" font-size="10" fill="#1f2937">{_esc(s["label"][:32])}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def _svg_scatter_pareto(
    title: str,
    xlabel: str,
    ylabel: str,
    points: list[dict[str, Any]],
    pareto_names: set[str],
    *,
    width: int = 680,
    height: int = 380,
) -> str:
    pad_l, pad_r, pad_t, pad_b = 70, 30, 42, 52
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b
    xs = [float(p["x"]) for p in points if math.isfinite(float(p["x"]))]
    ys = [float(p["y"]) for p in points if math.isfinite(float(p["y"]))]
    if not xs:
        xs, ys = [0.0, 1.0], [0.0, 1.0]
    xmin, xmax = 0.0, max(xs) * 1.1
    ymin, ymax = min(ys) * 0.96, min(max(ys) * 1.04, 15.0)
    if ymax - ymin < 0.1:
        ymax = ymin + 1.0

    def _px(v: float) -> float:
        return pad_l + (v - xmin) / max(xmax - xmin, 1e-9) * pw

    def _py(v: float) -> float:
        return pad_t + ph - (v - ymin) / max(ymax - ymin, 1e-9) * ph

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" style="background:#fff;border:1px solid #e5e7eb;border-radius:6px">',
        f'<text x="{pad_l + pw/2:.1f}" y="24" text-anchor="middle" font-family="system-ui,sans-serif" font-size="14" font-weight="700" fill="#111827">{_esc(title)}</text>',
    ]
    for i in range(5):
        f = i / 4.0
        gy = pad_t + ph - f * ph
        gx = pad_l + f * pw
        parts.append(f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{pad_l+pw}" y2="{gy:.1f}" stroke="#f3f4f6"/>')
        parts.append(f'<text x="{pad_l-8}" y="{gy+4:.1f}" text-anchor="end" font-family="system-ui,sans-serif" font-size="10" fill="#6b7280">{ymin + f*(ymax-ymin):.2f}</text>')
        parts.append(f'<line x1="{gx:.1f}" y1="{pad_t}" x2="{gx:.1f}" y2="{pad_t+ph}" stroke="#f3f4f6"/>')
        parts.append(f'<text x="{gx:.1f}" y="{pad_t+ph+16}" text-anchor="middle" font-family="system-ui,sans-serif" font-size="10" fill="#6b7280">{xmin + f*(xmax-xmin):.0f}</text>')

    parts.append(f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="none" stroke="#9ca3af"/>')
    parts.append(f'<text x="{pad_l+pw/2:.1f}" y="{height-10}" text-anchor="middle" font-family="system-ui,sans-serif" font-size="11" fill="#374151">{_esc(xlabel)}</text>')
    parts.append(f'<text x="16" y="{pad_t+ph/2:.1f}" text-anchor="middle" transform="rotate(-90 16 {pad_t+ph/2:.1f})" font-family="system-ui,sans-serif" font-size="11" fill="#374151">{_esc(ylabel)}</text>')

    # Pareto curve
    p_front = sorted([p for p in points if p["name"] in pareto_names], key=lambda z: float(z["x"]))
    if len(p_front) >= 2:
        d_p = " ".join(("M" if i == 0 else "L") + f"{_px(float(p['x'])):.1f},{_py(float(p['y'])):.1f}" for i, p in enumerate(p_front))
        parts.append(f'<path d="{d_p}" fill="none" stroke="#059669" stroke-width="2" stroke-dasharray="5,3"/>')

    for p in points:
        xv, yv = float(p["x"]), float(p["y"])
        if yv > ymax * 1.1:
            continue
        px, py = _px(xv), _py(yv)
        is_sr = str(p["name"]).startswith("sr_ulp")
        is_par = p["name"] in pareto_names
        col = "#059669" if is_sr else "#2563eb"
        r = 6 if is_par else 4.5
        stroke = ' stroke="#111827" stroke-width="1.5"' if is_par else ""
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r}" fill="{col}"{stroke}/>')
        parts.append(f'<text x="{px+6:.1f}" y="{py+3:.1f}" font-family="system-ui,sans-serif" font-size="9" fill="#374151">{_esc(p["name"].replace("sr_ulp_", "SR:").replace("bp_adamw_", "BP:")[:16])}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def _svg_bar_chart(
    title: str,
    ylabel: str,
    bars: list[dict[str, Any]],
    *,
    width: int = 680,
    height: int = 360,
    stacked: bool = False,
) -> str:
    pad_l, pad_r, pad_t, pad_b = 70, 20, 42, 95
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b
    if not bars:
        bars = [{"label": "none", "value": 0.0}]
    if stacked:
        max_v = max(sum(float(s["val"]) for s in b["segments"]) for b in bars) * 1.15
    else:
        max_v = max(float(b["value"]) for b in bars) * 1.15
    max_v = max(max_v, 1.0)
    bw = pw / max(len(bars), 1)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" style="background:#fff;border:1px solid #e5e7eb;border-radius:6px">',
        f'<text x="{pad_l + pw/2:.1f}" y="24" text-anchor="middle" font-family="system-ui,sans-serif" font-size="14" font-weight="700" fill="#111827">{_esc(title)}</text>',
    ]
    for i in range(5):
        f = i / 4.0
        gy = pad_t + ph - f * ph
        parts.append(f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{pad_l+pw}" y2="{gy:.1f}" stroke="#f3f4f6"/>')
        parts.append(f'<text x="{pad_l-8}" y="{gy+4:.1f}" text-anchor="end" font-family="system-ui,sans-serif" font-size="10" fill="#6b7280">{f*max_v:.1f}</text>')
    parts.append(f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="none" stroke="#9ca3af"/>')
    parts.append(f'<text x="16" y="{pad_t+ph/2:.1f}" text-anchor="middle" transform="rotate(-90 16 {pad_t+ph/2:.1f})" font-family="system-ui,sans-serif" font-size="11" fill="#374151">{_esc(ylabel)}</text>')

    for idx, b in enumerate(bars):
        x0 = pad_l + idx * bw + bw * 0.16
        w_bar = bw * 0.68
        if stacked:
            cur_y = pad_t + ph
            for si, seg in enumerate(b["segments"]):
                vh = (float(seg["val"]) / max_v) * ph
                cur_y -= vh
                col = seg.get("color", PALETTE[si % len(PALETTE)])
                parts.append(f'<rect x="{x0:.1f}" y="{cur_y:.1f}" width="{w_bar:.1f}" height="{max(vh, 0.5):.1f}" fill="{col}"/>')
        else:
            val = float(b["value"])
            vh = (val / max_v) * ph
            y0 = pad_t + ph - vh
            col = b.get("color", PALETTE[idx % len(PALETTE)])
            parts.append(f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{w_bar:.1f}" height="{max(vh, 0.5):.1f}" fill="{col}"/>')
            parts.append(f'<text x="{x0+w_bar/2:.1f}" y="{y0-4:.1f}" text-anchor="middle" font-family="system-ui,sans-serif" font-size="9.5" fill="#111827">{val:.1f}</text>')
        lx = x0 + w_bar / 2
        ly = pad_t + ph + 12
        parts.append(f'<text x="{lx:.1f}" y="{ly}" text-anchor="end" transform="rotate(-35 {lx:.1f} {ly})" font-family="system-ui,sans-serif" font-size="9.5" fill="#374151">{_esc(b["label"][:18])}</text>')

    if stacked and bars and bars[0].get("segments"):
        for si, seg in enumerate(bars[0]["segments"]):
            lx = pad_l + 10 + si * 110
            col = seg.get("color", PALETTE[si % len(PALETTE)])
            parts.append(f'<rect x="{lx}" y="30" width="10" height="10" fill="{col}"/>')
            parts.append(f'<text x="{lx+14}" y="39" font-family="system-ui,sans-serif" font-size="9.5" fill="#374151">{_esc(seg["name"])}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def generate_all_12_figures(data: dict[str, Any], fig_dir: Path) -> dict[str, str]:
    """Create all 12 Section-10 SVGs and return mapping filename -> svg XML string."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    svgs: dict[str, str] = {}

    s1 = data.get("suite1_core_pareto_multiseed", {})
    methods = s1.get("methods", {})
    key_mids = [
        "bp_adamw_fp32",
        "bp_adamw_fp16",
        "bp_activation_checkpointing",
        "muon",
        "galore",
        "lomo",
        "sr_ulp_e2e_fp32",
        "sr_ulp_e2e_fp8_row_e8m0",
        "sr_ulp_streaming_fp8",
        "sr_ulp_4pillar_fp8",
        "sr_ulp_e2e_fp16_anneal",
        "sr_ulp_streaming_fp8_anneal",
        "sr_ulp_4pillar_fp8_anneal",
        "sr_ulp_sdfa_ortho_fp8_anneal",
        "sr_ulp_sdfa_subspace_fp8_anneal",
        "sr_ulp_ndfa_top_anchor_fp8_anneal",
        "sr_ulp_e2e_fp8_row_e8m0_anneal_ln",
        "sr_ulp_4pillar_fp8_anneal_ln",
        "sr_ulp_step_eff_fp8_anneal",
    ]
    present_keys = [k for k in key_mids if k in methods]

    def _traj_series(x_field: str) -> list[dict[str, Any]]:
        out = []
        for k in present_keys:
            sr = methods[k].get("seed_runs", [])
            if not sr:
                continue
            tr = sr[0].get("trajectory", [])
            out.append(
                {
                    "label": k,
                    "x": [pt.get(x_field, 0.0) for pt in tr],
                    "y": [pt.get("val_loss", 10.0) for pt in tr],
                    "dashed": k.startswith("sr_ulp"),
                }
            )
        return out

    svgs["01_loss_vs_tokens.svg"] = _svg_line_chart("1. Validation Loss vs Training Tokens", "Cumulative Tokens", "Val Loss", _traj_series("tokens"))
    svgs["02_loss_vs_time.svg"] = _svg_line_chart("2. Validation Loss vs Wall-Clock Time", "Wall Time (s)", "Val Loss", _traj_series("time_sec"))
    svgs["05_loss_vs_flops.svg"] = _svg_line_chart("5. Validation Loss vs Cumulative FLOPs", "Cumulative FLOPs", "Val Loss", _traj_series("flops"), log_x=True)
    svgs["07_loss_vs_energy.svg"] = _svg_line_chart("7. Validation Loss vs Cumulative Energy (J)", "Energy (Joules)", "Val Loss", _traj_series("energy_j"))

    # 3 & 4: Memory & Throughput vs Parameters (Suite 4)
    s4 = data.get("suite4_subprocess_memory_and_max_model_size", {}).get("scale_sweep", {})
    sc_order = ["pythia-14m", "pythia-31m", "pythia-70m", "pythia-160m", "pythia-410m", "pythia-1b", "pythia-2.8b", "pythia-6.9b"]
    mem_series = []
    thr_series = []
    for mid in ("bp_adamw_fp32", "bp_adamw_fp16", "bp_activation_checkpointing", "sr_ulp_e2e_fp16", "sr_ulp_streaming_fp8"):
        xs_m, ys_m, xs_t, ys_t = [], [], [], []
        for sc in sc_order:
            r = s4.get(sc, {}).get(mid, {})
            if r.get("status") == "ok":
                p_m = r["memory"]["total_params"] / 1e6
                xs_m.append(p_m)
                ys_m.append(r["memory"]["mps_intra_step_peak_mb"])
                xs_t.append(p_m)
                ys_t.append(r["tokens_per_sec"])
        if xs_m:
            mem_series.append({"label": mid, "x": xs_m, "y": ys_m, "dashed": mid.startswith("sr_ulp")})
            thr_series.append({"label": mid, "x": xs_t, "y": ys_t, "dashed": mid.startswith("sr_ulp")})
    svgs["03_memory_vs_parameters.svg"] = _svg_line_chart("3. Live Peak Memory vs Model Parameters (14M-2.8B)", "Parameters (Millions)", "Live Peak MPS (MB)", mem_series, log_x=True, log_y=True)
    svgs["04_throughput_vs_parameters.svg"] = _svg_line_chart("4. Throughput vs Model Parameters", "Parameters (Millions)", "Tokens / sec", thr_series, log_x=True, log_y=True)

    # 6: Memory vs Depth (Suite 5)
    d_sw = data.get("suite5_scalability_sweeps", {}).get("depth_sweep", {})
    depths = sorted([int(k.split("_")[1]) for k in d_sw.keys()]) if d_sw else []
    d_series = []
    for mid in ("bp_adamw_fp16", "bp_activation_checkpointing", "sr_ulp_e2e_fp8", "sr_ulp_block_local_fp8", "sr_ulp_streaming_fp8"):
        xs, ys = [], []
        for L in depths:
            r = d_sw.get(f"L_{L}", {}).get(mid)
            if r:
                xs.append(L)
                ys.append(r["physical_activation_mb"])
        if xs:
            d_series.append({"label": mid, "x": xs, "y": ys, "dashed": mid.startswith("sr_ulp")})
    svgs["06_memory_vs_depth.svg"] = _svg_line_chart("6. Activation Memory vs Transformer Depth (O(1) Streaming)", "Transformer Layers (L)", "Physical Activation MB", d_series)

    # 8: Quality vs Memory Pareto
    par_pts = [
        {
            "name": mid,
            "x": m["memory"]["mps_intra_step_peak_mb"],
            "y": m["aggregate"].get("best_val_loss", {}).get("mean", float("nan")),
        }
        for mid, m in methods.items()
        if math.isfinite(m["aggregate"].get("best_val_loss", {}).get("mean", float("nan")))
        and m["aggregate"].get("best_val_loss", {}).get("mean", 99.0) < 12.0
    ]
    par_front = set(s1.get("pareto_frontiers", {}).get("pareto_2d_loss_vs_mem", []))
    svgs["08_pareto_quality_vs_memory.svg"] = _svg_scatter_pareto("8. Quality vs Live Peak Memory Pareto Frontier", "Live Intra-Step Peak MPS (MB)", "Best Val Loss", par_pts, par_front)

    # 9: Layer-wise Gradient Alignment (Suite 8)
    s8_al = data.get("suite8_theoretical_properties_and_audit", {}).get("gradient_alignment_and_theory", {})
    al_series = []
    for mid in ("sr_ulp_e2e_fp32", "sr_ulp_e2e_fp8_row_e8m0", "sr_ulp_streaming_fp8", "sr_ulp_ndfa_subspace_fp8"):
        lw = s8_al.get(mid, {}).get("layerwise", [])
        if lw:
            al_series.append({"label": f"{mid[:14]} (pre)", "x": [r["layer_idx"] for r in lw], "y": [r["align_pre"] for r in lw], "dashed": False})
            al_series.append({"label": f"{mid[:14]} (post)", "x": [r["layer_idx"] for r in lw], "y": [r["align_post"] for r in lw], "dashed": True})
    svgs["09_layerwise_grad_alignment.svg"] = _svg_line_chart("9. Layer-Wise Gradient Alignment (Pre vs Post Rounding)", "Linear Layer Index", "Cosine Alignment vs -g_BP", al_series[:8])

    # 10: Final PPL across Precisions (Suite 7)
    s7_sw = data.get("suite7_numerical_stability_and_precision", {}).get("lr_precision_sweep", {})
    prec_bars = []
    for label, row in s7_sw.items():
        ppls = [float(v["val_ppl"]) for v in row.values() if not v.get("diverged") and v.get("val_ppl")]
        if ppls:
            prec_bars.append({"label": label.replace("sr_ulp_e2e_", ""), "value": min(ppls)})
    svgs["10_precision_final_ppl.svg"] = _svg_bar_chart("10. Best Stable Validation PPL by Precision", "Validation PPL (lower=better)", prec_bars)

    # 11: Time-to-Loss (dynamic primary target)
    tgt_key = s1.get("primary_target_key", "tgt_7.60")
    tgt_label = tgt_key.replace("tgt_", "")
    ttl_bars = []
    for k in present_keys:
        kpi = methods[k].get("kpis", {}).get(tgt_key, {})
        if kpi.get("reached"):
            ttl_bars.append({"label": k.replace("sr_ulp_", "SR:").replace("bp_adamw_", "BP:"), "value": float(kpi["time_sec"]), "color": "#059669" if k.startswith("sr_ulp") else "#2563eb"})
    svgs["11_time_flops_energy_to_loss.svg"] = _svg_bar_chart(f"11. Time-to-Loss (Target Val Loss <= {tgt_label})", "Seconds to Target", ttl_bars)

    # 12: Stacked Memory Breakdown
    mem_bars = []
    for k in present_keys:
        m = methods[k].get("memory", {})
        if m:
            mem_bars.append(
                {
                    "label": k.replace("sr_ulp_", "SR:").replace("bp_adamw_", "BP:"),
                    "segments": [
                        {"name": "Weights", "val": m["parameter_mb"], "color": "#2563eb"},
                        {"name": "Opt+Surr", "val": m["optimizer_state_mb"] + m["surrogate_mb"], "color": "#7c3aed"},
                        {"name": "Grads", "val": m["gradient_mb"], "color": "#dc2626"},
                        {"name": "Act", "val": m["physical_activation_mb"], "color": "#d97706"},
                        {"name": "Temp/Logits", "val": m["temporary_buffer_mb"], "color": "#0891b2"},
                    ],
                }
            )
    svgs["12_memory_breakdown_stacked.svg"] = _svg_bar_chart("12. Training Memory Component Breakdown (MB)", "Memory (MB)", mem_bars, stacked=True)

    for fname, content in svgs.items():
        (fig_dir / fname).write_text(content, encoding="utf-8")
    return svgs


def generate_html_report(data: dict[str, Any], svgs: dict[str, str], out_html: Path) -> None:
    man = data.get("manifest", {})
    ck = data.get("checklist_31", {})
    s1 = data.get("suite1_core_pareto_multiseed", {})
    methods = s1.get("methods", {})
    s4 = data.get("suite4_subprocess_memory_and_max_model_size", {})
    s8 = data.get("suite8_theoretical_properties_and_audit", {})
    s9 = data.get("suite9_ablation_16_pairs", {})

    # 5 Core KPI Summary Cards
    tgt_key = s1.get("primary_target_key", "tgt_7.60")
    tgt_label = tgt_key.replace("tgt_", "")
    sr_best = methods.get("sr_ulp_streaming_fp8", methods.get("sr_ulp_e2e_fp8_row_e8m0", {}))
    bp_ref = methods.get("bp_adamw_fp16", {})
    sr_ttl = sr_best.get("kpis", {}).get(tgt_key, {})
    bp_ttl = bp_ref.get("kpis", {}).get(tgt_key, {})

    kpi_cards = f"""
    <div class="kpi-grid">
      <div class="kpi-card"><div class="kpi-t">01 Time-to-Loss ({tgt_label})</div><div class="kpi-v">{sr_ttl.get('time_sec', 'N/A')}s vs {bp_ttl.get('time_sec', 'N/A')}s</div><div class="kpi-s">SR-ULP Streaming FP8 vs BP+AdamW FP16</div></div>
      <div class="kpi-card"><div class="kpi-t">02 Peak MPS Memory</div><div class="kpi-v">{sr_best.get('memory', {}).get('mps_intra_step_peak_mb', 'N/A')} MB vs {bp_ref.get('memory', {}).get('mps_intra_step_peak_mb', 'N/A')} MB</div><div class="kpi-s">Pers: {sr_best.get('memory', {}).get('persistent_bytes_per_param', '?')} B/param</div></div>
      <div class="kpi-card"><div class="kpi-t">03 FLOPs-to-Loss ({tgt_label})</div><div class="kpi-v">{(sr_ttl.get('flops', 0) or 0)/1e9:.2f}G vs {(bp_ttl.get('flops', 0) or 0)/1e9:.2f}G</div><div class="kpi-s">Cumulative FLOPs to target</div></div>
      <div class="kpi-card"><div class="kpi-t">04 Energy-to-Loss ({tgt_label})</div><div class="kpi-v">{sr_ttl.get('energy_j', 'N/A')} J vs {bp_ttl.get('energy_j', 'N/A')} J</div><div class="kpi-s">Measured via Apple libIOReport</div></div>
      <div class="kpi-card"><div class="kpi-t">05 Max Model (3.5 GB Cap)</div><div class="kpi-v">{s4.get('max_trainable_model_size', {}).get('budget_3584mb', {}).get('sr_ulp_streaming_fp8', '?')} vs {s4.get('max_trainable_model_size', {}).get('budget_3584mb', {}).get('bp_adamw_fp16', '?')}</div><div class="kpi-s">Isolated subprocess OOM verified</div></div>
    </div>
    """

    # Suite 1 Table
    s1_rows = []
    for mid, m in methods.items():
        agg = m["aggregate"]
        mem = m["memory"]
        lat = m["latency"]
        hw = m["hardware_flops"]
        ttl = m["kpis"].get(tgt_key, {})
        s1_rows.append(
            f"<tr><td><code>{_esc(mid)}</code></td>"
            f"<td>{agg.get('best_val_loss', {}).get('mean', float('nan')):.3f}&plusmn;{agg.get('best_val_loss', {}).get('std', 0.0):.3f}</td>"
            f"<td>{agg.get('final_test_ppl', {}).get('mean', float('nan')):.1f}</td>"
            f"<td>{agg.get('generalization_gap', {}).get('mean', float('nan')):+.3f}</td>"
            f"<td>{mem['analytical_persistent_mb']:.1f}</td>"
            f"<td><b>{mem['mps_intra_step_peak_mb']:.1f}</b></td>"
            f"<td>{mem['persistent_bytes_per_param']:.2f} / {mem['live_peak_bytes_per_param']:.2f}</td>"
            f"<td>{lat['mean_ms']:.1f} ({lat['p95_ms']:.1f})</td>"
            f"<td>{hw['flops_per_token']/1e6:.1f}M</td>"
            f"<td>{agg.get('total_energy_j', {}).get('mean', 0.0):.2f} J</td>"
            f"<td>{ttl.get('time_sec', '-') if ttl.get('reached') else 'NR'}</td></tr>"
        )

    # Checklist Table
    ck_rows = "".join(
        f"<tr><td><code>{_esc(it['id'])}</code></td><td>{'PASS' if it['verified'] else 'FAIL'}</td><td>{_esc(it['summary'])}</td></tr>"
        for it in ck.get("items", [])
    )

    # Suite 9 Ablation Table
    abl_rows = "".join(
        f"<tr><td><code>{_esc(c['pair_id'])}</code></td><td>{_esc(c['description'])}</td>"
        f"<td>{c['val_loss_a']:.4f}</td><td>{c['val_loss_b']:.4f}</td>"
        f"<td>{c['delta_val_loss_b_minus_a']:+.4f}</td><td>{c['delta_peak_mb_b_minus_a']:+.2f} MB</td>"
        f"<td>{c['delta_ms_b_minus_a']:+.2f} ms</td></tr>"
        for c in s9.get("comparisons", [])
    )

    fig_grid = "".join(
        f'<div class="fig-box">{svg}</div>' for svg in svgs.values()
    )

    audit = s8.get("autograd_purity_audit", {})
    html_str = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>SR-ULP Rigorous 7-Axis Evaluation Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 24px; background: #f8fafc; color: #0f172a; }}
  h1, h2 {{ color: #0f172a; }}
  .meta {{ background: #fff; border: 1px solid #cbd5e1; padding: 12px 16px; border-radius: 8px; font-size: 13px; margin-bottom: 20px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin-bottom: 22px; }}
  .kpi-card {{ background: #fff; border: 1px solid #cbd5e1; border-left: 4px solid #059669; border-radius: 8px; padding: 12px; }}
  .kpi-t {{ font-size: 12px; color: #475569; font-weight: 600; }}
  .kpi-v {{ font-size: 18px; font-weight: 700; margin: 4px 0; }}
  .kpi-s {{ font-size: 11px; color: #64748b; }}
  .fig-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(640px, 1fr)); gap: 16px; margin-bottom: 24px; }}
  .fig-box {{ background: #fff; padding: 8px; border-radius: 8px; border: 1px solid #e2e8f0; overflow-x: auto; }}
  table {{ border-collapse: collapse; width: 100%; background: #fff; margin-bottom: 24px; font-size: 12.5px; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 6px 8px; text-align: right; }}
  th {{ background: #f1f5f9; text-align: center; }}
  td:first-child {{ text-align: left; }}
  .note {{ background: #ecfdf5; border: 1px solid #6ee7b7; padding: 12px; border-radius: 8px; margin-bottom: 20px; font-size: 13px; }}
</style>
</head>
<body>
<h1>SR-ULP Rigorous 7-Axis Evaluation &amp; 4D Pareto Report</h1>
<div class="meta">
  <b>Commit:</b> <code>{_esc(man.get('git_commit'))}</code> (dirty={_esc(man.get('git_dirty'))}) |
  <b>Hardware:</b> {_esc(man.get('cpu_brand'))} ({_esc(man.get('system_ram_gb'))} GB Unified) |
  <b>PyTorch:</b> {_esc(man.get('pytorch_version'))} ({_esc(man.get('device'))}/{_esc(man.get('kernel_backend'))}) |
  <b>Seeds:</b> {_esc(man.get('seeds'))} |
  <b>Checklist:</b> <b>{ck.get('passed', 0)}/{ck.get('total', 0)}</b> |
  <b>Autograd Purity:</b> <code>bp_free_verified={_esc(audit.get('bp_free_verified'))}</code> (autograd_tensors={_esc(audit.get('autograd_tensors_observed'))})
</div>
{kpi_cards}
<div class="note">
  <b>Pareto Frontiers (Suite 1):</b>
  2D (Val Loss vs Peak MPS): <code>{_esc(s1.get('pareto_frontiers', {}).get('pareto_2d_loss_vs_mem', []))}</code><br/>
  4D (Time, Peak Mem, FLOPs, Energy @ Target {tgt_label}): <code>{_esc(s1.get('pareto_frontiers', {}).get('pareto_4d_at_target', []))}</code>
</div>
<h2>Section 10: 12 Benchmark Visualizations</h2>
<div class="fig-grid">{fig_grid}</div>
<h2>Suite 1: Multi-Seed Core Comparison &amp; Section 9 Baselines</h2>
<table>
  <thead><tr><th>Method</th><th>Best Val Loss</th><th>Test PPL</th><th>Gen Gap</th><th>Persist MB</th><th>Peak MPS MB</th><th>B/param (Pers/Peak)</th><th>Step ms (P95)</th><th>FLOPs/tok</th><th>Energy</th><th>Time-to-{tgt_label}</th></tr></thead>
  <tbody>{''.join(s1_rows)}</tbody>
</table>
<h2>Section 8: 16 Controlled Single-Factor Ablations</h2>
<table>
  <thead><tr><th>Pair</th><th>Factor</th><th>Val A</th><th>Val B</th><th>&Delta; Loss</th><th>&Delta; Peak MB</th><th>&Delta; Step ms</th></tr></thead>
  <tbody>{abl_rows}</tbody>
</table>
<h2>Section 11: 31-Item Priority Checklist Verification</h2>
<table>
  <thead><tr><th>Item</th><th>Status</th><th>Measured Evidence</th></tr></thead>
  <tbody>{ck_rows}</tbody>
</table>
</body>
</html>"""
    out_html.write_text(html_str, encoding="utf-8")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    in_path = root / "results" / "rigorous_evaluation_results.json"
    fig_dir = root / "results" / "figures"
    out_html = root / "results" / "rigorous_evaluation_report.html"
    with open(in_path) as f:
        data = json.load(f)
    svgs = generate_all_12_figures(data, fig_dir)
    generate_html_report(data, svgs, out_html)
    print(f"Generated {len(svgs)} SVGs in {fig_dir} and HTML report at {out_html}")


if __name__ == "__main__":
    main()
