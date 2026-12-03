"""Generate 7 SVG figures and an interactive HTML report for the 1B FineWeb-Edu investigation.

Reads ``results/fineweb_edu_1b_results.json`` and writes:
  - ``results/figures_1b/01_1b_loss_vs_tokens.svg``
  - ``results/figures_1b/02_1b_loss_vs_time.svg``
  - ``results/figures_1b/03_1b_memory_breakdown.svg``
  - ``results/figures_1b/04_1b_seq_len_scaling.svg``
  - ``results/figures_1b/05_model_size_scaling_law.svg``
  - ``results/figures_1b/06_1b_layerwise_alignment.svg``
  - ``results/figures_1b/07_1b_ablations.svg``
  - ``results/fineweb_edu_1b_report.html``
"""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any


PALETTE = [
    "#2563eb",
    "#059669",
    "#dc2626",
    "#7c3aed",
    "#d97706",
    "#0891b2",
    "#db2777",
    "#4b5563",
    "#0d9488",
    "#ea580c",
    "#4f46e5",
    "#65a30d",
    "#9333ea",
    "#be123c",
    "#0284c7",
    "#b45309",
    "#15803d",
    "#6d28d9",
    "#0f766e",
    "#c2410c",
    "#1d4ed8",
    "#a21caf",
]


def _short_method_label(mid: str) -> str:
    mapping = {
        "sr_ulp_4pillar_fp16_anneal": "4P-FP16",
        "sr_ulp_4pillar_fp16_adamw_anneal": "4P-FP16+AdamW",
        "sr_ulp_4pillar_fp16_apollo_anneal": "4P-FP16+APOLLO",
        "sr_ulp_4pillar_fp16_sketch_trust_anneal": "4P-FP16+SketchTrust",
        "sr_ulp_4pillar_fp16_act8_anneal": "4P-FP16+Act8",
        "sr_ulp_4pillar_fp8_anneal": "4P-FP8",
        "sr_ulp_4pillar_fp8_ema_anneal": "4P-FP8+EMA",
        "sr_ulp_4pillar_fp8_adamw_anneal": "4P-FP8+AdamW",
        "sr_ulp_4pillar_fp8_apollo_anneal": "4P-FP8+APOLLO(r32)",
        "sr_ulp_4pillar_fp8_apollo_bf16sr_anneal": "4P-FP8+APOLLO(BF16-SR)",
        "sr_ulp_4pillar_fp8_apollo_bf16mom_anneal": "4P-FP8+APOLLO(BF16-RNE)",
        "sr_ulp_4pillar_fp16_apollo_bf16sr_anneal": "4P-FP16+APOLLO(BF16-SR)",
        "sr_ulp_4pillar_fp16_apollo_bf16mom_anneal": "4P-FP16+APOLLO(BF16-RNE)",
        "sr_ulp_4pillar_fp8_apollo_all2d_anneal": "4P-FP8+APOLLO-All2D",
        "sr_ulp_4pillar_fp8_apollo_all2d_bf16mom_anneal": "4P-FP8+All2D(BF16-RNE)",
        "sr_ulp_4pillar_fp8_sketch_trust_anneal": "4P-FP8+SketchTrust",
        "sr_ulp_4pillar_fp8_sketch_trust_r16_legacy": "4P-FP8+SketchTrust(r16)",
        "sr_ulp_4pillar_fp16_sketch_trust_r16_legacy": "4P-FP16+SketchTrust(r16)",
        "sr_ulp_4pillar_fp8_apollo_r16_legacy": "4P-FP8+SketchTrust(r16)",
        "sr_ulp_4pillar_fp16_apollo_r16_legacy": "4P-FP16+SketchTrust(r16)",
        "sr_ulp_4pillar_fp8_sketch_trust_qstep_anneal": "4P-FP8+SketchTrust+QStep",
        "sr_ulp_4pillar_fp8_sketch_trust_qctrl_anneal": "4P-FP8+SketchTrust+QCtrl",
        "sr_ulp_4pillar_fp8_apollo_qstep_anneal": "4P-FP8+SketchTrust+QStep",
        "sr_ulp_4pillar_fp8_apollo_qctrl_anneal": "4P-FP8+SketchTrust+QCtrl",
        "sr_ulp_skip_sdfa_fp8_anneal": "Skip-SDFA-FP8",
        "sr_ulp_skip_sdfa_fp8_sketch_trust_anneal": "Skip-SDFA+SketchTrust",
        "sr_ulp_skip_sdfa_fp8_apollo_anneal": "Skip-SDFA+SketchTrust",
        "sr_ulp_skip_sdfa_recomp_fp8_anneal": "Skip-SDFA-Recomp",
        "sr_ulp_skip_sdfa_recomp_fp8_sketch_trust_anneal": "Skip-Recomp+SketchTrust",
        "sr_ulp_skip_sdfa_k2_fp8_sketch_trust_anneal": "Skip-K2+SketchTrust",
        "sr_ulp_skip_sdfa_k2_recomp_fp8_sketch_trust_anneal": "Skip-K2Re+SketchTrust",
        "sr_ulp_skip_sdfa_k4_fp8_sketch_trust_anneal": "Skip-K4+SketchTrust",
        "sr_ulp_td_ndfa_fp8_anneal": "TD-NDFA-FP8",
        "sr_ulp_td_ndfa_fp8_sketch_trust_anneal": "TD-NDFA+SketchTrust",
        "sr_ulp_td_ndfa_fp8_anneal_w40": "TD-NDFA-FP8(w40)",
        "sr_ulp_streaming_fp8_anneal": "Stream-FP8",
        "sr_ulp_sdfa_subspace_fp8_anneal": "SDFA-FP8",
        "sr_ulp_e2e_fp16": "E2E-FP16",
        "bp_adamw_fp16": "BP:AdamW",
        "bp_adamw_fp16_fp32mom": "BP:AdamW-FP32m",
        "bp_adamw_fp16_wide_mom": "BP:AdamW-WideM",
        "bp_activation_checkpointing": "BP:Ckpt",
        "apollo_fp16": "APOLLO (Canonical)",
        "apollo_all2d_fp16": "APOLLO-All2D",
        "apollo_mini_fp16": "APOLLO-Mini",
        "apollo_clamped10_legacy_fp16": "APOLLO-Clamp10(Legacy)",
        "lowrank_all2d_fp16": "LowRank-All2D",
        "apollo_pure_fp16": "LowRank-All2D",
        "eco_fp8": "ECO-FP8",
        "adafactor": "Adafactor",
        "lomo": "LOMO",
    }
    return mapping.get(mid, mid)


def _esc(v: Any) -> str:
    return html.escape(str(v))


def _svg_line_chart(
    title: str,
    xlabel: str,
    ylabel: str,
    series: list[dict[str, Any]],
    *,
    width: int = 760,
    height: int = 400,
    log_x: bool = False,
    log_y: bool = False,
) -> str:
    pad_l, pad_r, pad_t, pad_b = 72, 245, 44, 54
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
        all_x, all_y = [0.0, 1.0], [0.0, 1.0]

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
            return f"{val/1e9:.1f}B"
        if abs(val) >= 1e6:
            return f"{val/1e6:.2f}M"
        if abs(val) >= 1e3:
            return f"{val/1e3:.0f}K"
        if abs(val) >= 10:
            return f"{val:.1f}"
        return f"{val:.2f}"

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" style="background:#fff;border:1px solid #e5e7eb;border-radius:6px">',
        f'<text x="{pad_l + pw/2:.1f}" y="24" text-anchor="middle" font-family="system-ui,sans-serif" font-size="14" font-weight="700" fill="#111827">{_esc(title)}</text>',
    ]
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

    for idx, s in enumerate(series):
        col = s.get("color", PALETTE[idx % len(PALETTE)])
        dash = ' stroke-dasharray="6,3"' if s.get("dashed") else ""
        pts = []
        for x, y in zip(s["x"], s["y"]):
            if x is None or y is None or not (math.isfinite(float(x)) and math.isfinite(float(y))):
                continue
            pts.append((_px(float(x)), _py(float(y))))
        if pts:
            d_attr = " ".join(("M" if j == 0 else "L") + f"{px:.1f},{py:.1f}" for j, (px, py) in enumerate(pts))
            parts.append(f'<path d="{d_attr}" fill="none" stroke="{col}" stroke-width="2.2"{dash}/>')
            if len(pts) <= 32:
                for px, py in pts:
                    parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3" fill="{col}"/>')
        ly = pad_t + 14 + idx * 18
        lx = pad_l + pw + 12
        if ly < height - 10:
            parts.append(f'<line x1="{lx}" y1="{ly-4}" x2="{lx+16}" y2="{ly-4}" stroke="{col}" stroke-width="2.5"{dash}/>')
            parts.append(f'<text x="{lx+22}" y="{ly}" font-family="system-ui,sans-serif" font-size="10" fill="#1f2937">{_esc(s["label"][:32])}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def _svg_bar_chart(
    title: str,
    ylabel: str,
    bars: list[dict[str, Any]],
    *,
    width: int = 760,
    height: int = 380,
    stacked: bool = False,
) -> str:
    pad_l, pad_r, pad_t, pad_b = 72, 24, 48, 105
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
        f'<text x="{pad_l + pw/2:.1f}" y="22" text-anchor="middle" font-family="system-ui,sans-serif" font-size="14" font-weight="700" fill="#111827">{_esc(title)}</text>',
    ]
    for i in range(5):
        f = i / 4.0
        gy = pad_t + ph - f * ph
        parts.append(f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{pad_l+pw}" y2="{gy:.1f}" stroke="#f3f4f6"/>')
        parts.append(f'<text x="{pad_l-8}" y="{gy+4:.1f}" text-anchor="end" font-family="system-ui,sans-serif" font-size="10" fill="#6b7280">{f*max_v:.0f}</text>')
    parts.append(f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="none" stroke="#9ca3af"/>')
    parts.append(f'<text x="16" y="{pad_t+ph/2:.1f}" text-anchor="middle" transform="rotate(-90 16 {pad_t+ph/2:.1f})" font-family="system-ui,sans-serif" font-size="11" fill="#374151">{_esc(ylabel)}</text>')

    for idx, b in enumerate(bars):
        x0 = pad_l + idx * bw + bw * 0.16
        w_bar = bw * 0.68
        if stacked:
            cur_y = pad_t + ph
            tot_v = sum(float(seg["val"]) for seg in b["segments"])
            for si, seg in enumerate(b["segments"]):
                vh = (float(seg["val"]) / max_v) * ph
                cur_y -= vh
                col = seg.get("color", PALETTE[si % len(PALETTE)])
                parts.append(f'<rect x="{x0:.1f}" y="{cur_y:.1f}" width="{w_bar:.1f}" height="{max(vh, 0.5):.1f}" fill="{col}"/>')
            parts.append(f'<text x="{x0+w_bar/2:.1f}" y="{cur_y-4:.1f}" text-anchor="middle" font-family="system-ui,sans-serif" font-size="9.5" fill="#111827">{tot_v:.0f}</text>')
        else:
            val = float(b["value"])
            vh = (val / max_v) * ph
            y0 = pad_t + ph - vh
            col = b.get("color", PALETTE[idx % len(PALETTE)])
            parts.append(f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{w_bar:.1f}" height="{max(vh, 0.5):.1f}" fill="{col}"/>')
            lbl_txt = b.get("val_text", f"{val:.2f}")
            parts.append(f'<text x="{x0+w_bar/2:.1f}" y="{y0-4:.1f}" text-anchor="middle" font-family="system-ui,sans-serif" font-size="9.5" fill="#111827">{_esc(lbl_txt)}</text>')
        lx = x0 + w_bar / 2
        ly = pad_t + ph + 12
        parts.append(f'<text x="{lx:.1f}" y="{ly}" text-anchor="end" transform="rotate(-35 {lx:.1f} {ly})" font-family="system-ui,sans-serif" font-size="9.5" fill="#374151">{_esc(b["label"][:20])}</text>')

    if stacked and bars and bars[0].get("segments"):
        for si, seg in enumerate(bars[0]["segments"]):
            lx = pad_l + 10 + si * 125
            col = seg.get("color", PALETTE[si % len(PALETTE)])
            parts.append(f'<rect x="{lx}" y="31" width="10" height="10" fill="{col}"/>')
            parts.append(f'<text x="{lx+14}" y="40" font-family="system-ui,sans-serif" font-size="9.5" fill="#374151">{_esc(seg["name"])}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def generate_figures(data: dict[str, Any], fig_dir: Path) -> dict[str, str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    svgs: dict[str, str] = {}

    s1 = data.get("suite1_feasibility", {})
    s2 = data.get("suite2_head_to_head", {}).get("runs", {})
    s3 = data.get("suite3_long_horizon", {})
    s3_runs = s3.get("runs", {})
    s4 = data.get("suite4_scaling_law", {})
    s5 = data.get("suite5_ablations", {})

    # 01 & 02: Loss vs Tokens & Loss vs Time (combining Suite 3 long horizon + Suite 2 baselines)
    tok_series: list[dict[str, Any]] = []
    time_series: list[dict[str, Any]] = []
    for k, r in s3_runs.items():
        tr = r.get("trajectory", [])
        tok_series.append(
            {
                "label": f"S3:{k}",
                "x": [p["tokens"] for p in tr],
                "y": [p["val_loss"] for p in tr],
                "dashed": k.startswith("sr_ulp"),
            }
        )
        time_series.append(
            {
                "label": f"S3:{k}",
                "x": [p["time_sec"] for p in tr],
                "y": [p["val_loss"] for p in tr],
                "dashed": k.startswith("sr_ulp"),
            }
        )
    for k in ("adafactor", "lomo"):
        if k in s2:
            tr = s2[k].get("trajectory", [])
            tok_series.append(
                {
                    "label": f"S2:{k}",
                    "x": [p["tokens"] for p in tr],
                    "y": [p["val_loss"] for p in tr],
                    "dashed": k.startswith("sr_ulp"),
                }
            )
            time_series.append(
                {
                    "label": f"S2:{k}",
                    "x": [p["time_sec"] for p in tr],
                    "y": [p["val_loss"] for p in tr],
                    "dashed": k.startswith("sr_ulp"),
                }
            )
    svgs["01_1b_loss_vs_tokens.svg"] = _svg_line_chart(
        "1. Pythia-1B (1.012B) FineWeb-Edu Val Loss vs Tokens",
        "Training Tokens",
        "Validation Cross-Entropy Loss",
        tok_series,
    )
    svgs["02_1b_loss_vs_time.svg"] = _svg_line_chart(
        "2. Pythia-1B (1.012B) FineWeb-Edu Val Loss vs Wall Time",
        "Elapsed Wall Time (s)",
        "Validation Cross-Entropy Loss",
        time_series,
    )

    # 03: 1B Stacked Memory Breakdown
    mem_bars: list[dict[str, Any]] = []
    for mid, v in s1.get("mem_1b_b4_t256", {}).items():
        if v.get("status") != "ok":
            continue
        m = v["memory"]
        extra_peak = max(
            0.0,
            float(m["mps_intra_step_peak_mb"])
            - (
                float(m["parameter_mb"])
                + float(m["optimizer_state_mb"])
                + float(m["gradient_mb"])
                + float(m["physical_activation_mb"])
            ),
        )
        mem_bars.append(
            {
                "label": _short_method_label(mid),
                "segments": [
                    {"name": "Weights", "val": m["parameter_mb"], "color": "#2563eb"},
                    {"name": "OptState", "val": m["optimizer_state_mb"], "color": "#dc2626"},
                    {"name": "Grad", "val": m["gradient_mb"], "color": "#d97706"},
                    {"name": "ActCache", "val": m["physical_activation_mb"], "color": "#059669"},
                    {"name": "Workspace", "val": extra_peak, "color": "#6b7280"},
                ],
            }
        )
    svgs["03_1b_memory_breakdown.svg"] = _svg_bar_chart(
        "3. Pythia-1B (B=4, T=256) Peak MPS Memory Breakdown (MB)",
        "MPS Memory (MB)",
        mem_bars,
        stacked=True,
    )

    # 04: Sequence Length Scaling
    seq_sw = s1.get("seq_len_sweep", {})
    t_vals = sorted([int(k.split("_")[1]) for k in seq_sw.keys()])
    seq_series: list[dict[str, Any]] = []
    for mid in (
        "bp_adamw_fp16",
        "bp_activation_checkpointing",
        "sr_ulp_4pillar_fp16_anneal",
        "sr_ulp_4pillar_fp16_act8_anneal",
        "sr_ulp_4pillar_fp8_anneal",
        "sr_ulp_4pillar_fp8_adamw_anneal",
        "sr_ulp_4pillar_fp8_apollo_anneal",
        "sr_ulp_4pillar_fp8_apollo_bf16sr_anneal",
        "sr_ulp_4pillar_fp8_apollo_bf16mom_anneal",
        "sr_ulp_4pillar_fp8_apollo_all2d_anneal",
        "sr_ulp_4pillar_fp8_sketch_trust_anneal",
        "sr_ulp_skip_sdfa_fp8_sketch_trust_anneal",
        "sr_ulp_skip_sdfa_recomp_fp8_sketch_trust_anneal",
        "sr_ulp_streaming_fp8_anneal",
        "sr_ulp_sdfa_subspace_fp8_anneal",
    ):
        xs, ys = [], []
        for t in t_vals:
            r = seq_sw.get(f"T_{t}", {}).get(mid, {})
            if r.get("status") == "ok":
                xs.append(t)
                ys.append(r["memory"]["physical_activation_mb"])
        if xs:
            seq_series.append({"label": _short_method_label(mid), "x": xs, "y": ys, "dashed": mid.startswith("sr_ulp")})
    svgs["04_1b_seq_len_scaling.svg"] = _svg_line_chart(
        "4. Pythia-1B Activation Cache Memory vs Context Length (T=128..2048)",
        "Sequence Length T",
        "Physical Activation Cache (MB)",
        seq_series,
    )

    # 05: Model Size Scaling Law (70M -> 160M -> 410M -> 1.01B)
    sc_series: list[dict[str, Any]] = []
    sc_order = ["pythia-70m", "pythia-160m", "pythia-410m", "pythia-1b"]
    for mid in (
        "sr_ulp_4pillar_fp8_adamw_anneal",
        "sr_ulp_4pillar_fp8_apollo_anneal",
        "sr_ulp_4pillar_fp8_apollo_bf16sr_anneal",
        "sr_ulp_4pillar_fp8_apollo_bf16mom_anneal",
        "sr_ulp_4pillar_fp8_apollo_all2d_anneal",
        "sr_ulp_4pillar_fp8_sketch_trust_anneal",
        "sr_ulp_4pillar_fp16_anneal",
        "sr_ulp_4pillar_fp8_anneal",
        "bp_adamw_fp16",
    ):
        xs, ys = [], []
        for sc in sc_order:
            r = s4.get(sc, {}).get(mid)
            if r and math.isfinite(r.get("final_val_loss", float("nan"))):
                xs.append(r["total_params"])
                ys.append(r["final_val_loss"])
        if xs:
            sc_series.append({"label": _short_method_label(mid), "x": xs, "y": ys, "dashed": mid.startswith("sr_ulp")})
    svgs["05_model_size_scaling_law.svg"] = _svg_line_chart(
        "5. FineWeb-Edu Scaling Law Across Model Size (70M -> 1.01B)",
        "Parameters N (log scale)",
        "Final Validation Loss (102K tok)",
        sc_series,
        log_x=True,
    )

    # 06: 1B Layerwise Alignment (65 Linear layers)
    al = s3.get("alignment_1b", {})
    al_series: list[dict[str, Any]] = []
    for mid in (
        "sr_ulp_4pillar_fp16_adamw_anneal",
        "sr_ulp_4pillar_fp16_apollo_anneal",
        "sr_ulp_4pillar_fp16_sketch_trust_anneal",
        "sr_ulp_4pillar_fp8_adamw_anneal",
        "sr_ulp_4pillar_fp8_apollo_anneal",
        "sr_ulp_4pillar_fp8_apollo_bf16sr_anneal",
        "sr_ulp_4pillar_fp8_apollo_bf16mom_anneal",
        "sr_ulp_4pillar_fp8_apollo_all2d_anneal",
        "sr_ulp_4pillar_fp8_sketch_trust_anneal",
        "sr_ulp_4pillar_fp8_ema_anneal",
        "sr_ulp_4pillar_fp16_anneal",
        "sr_ulp_4pillar_fp8_anneal",
        "sr_ulp_skip_sdfa_fp8_sketch_trust_anneal",
        "sr_ulp_skip_sdfa_k2_fp8_sketch_trust_anneal",
        "sr_ulp_td_ndfa_fp8_sketch_trust_anneal",
        "sr_ulp_streaming_fp8_anneal",
        "sr_ulp_sdfa_subspace_fp8_anneal",
    ):
        lw = al.get(mid, {}).get("layerwise", [])
        if lw:
            slbl = _short_method_label(mid)
            al_series.append(
                {
                    "label": f"{slbl} (pre)",
                    "x": [r["idx"] for r in lw],
                    "y": [r["cos_pre"] for r in lw],
                    "dashed": False,
                }
            )
            al_series.append(
                {
                    "label": f"{slbl} (post)",
                    "x": [r["idx"] for r in lw],
                    "y": [r["cos_post"] for r in lw],
                    "dashed": True,
                }
            )
    svgs["06_1b_layerwise_alignment.svg"] = _svg_line_chart(
        "6. Pythia-1B Layerwise Gradient Alignment vs Exact BP (65 Linear Layers)",
        "Linear Layer Index (0=L0.qkv .. 64=lm_head)",
        "Cosine Similarity vs -g_BP",
        al_series,
    )

    # 07: Suite 5 Ablations
    abl_bars: list[dict[str, Any]] = []
    init_ab = s5.get("init_ablation", {})
    for k, lbl, col in [
        ("wang_smallinit", "Init: Wang+FanIn", "#059669"),
        ("std002_legacy", "Init: std=0.02", "#dc2626"),
    ]:
        if k in init_ab:
            v = init_ab[k]["final_val_loss"]
            abl_bars.append({"label": lbl, "value": v, "val_text": f"{v:.3f}", "color": col})
    wrms_ab = s5.get("w_rms_scaling_ablation", {})
    for k, lbl, col in [
        ("fan_in_035_sqrt_d", "w_rms:0.35/sqrt(I)", "#0891b2"),
        ("legacy_fixed_003", "w_rms:fixed 0.03", "#ea580c"),
    ]:
        if k in wrms_ab:
            v = wrms_ab[k]["final_val_loss"]
            abl_bars.append({"label": lbl, "value": v, "val_text": f"{v:.3f}", "color": col})
    bs_ab = s5.get("batch_size_iso_tokens", {})
    for bk in ("B_1", "B_4", "B_8"):
        if bk in bs_ab:
            v = bs_ab[bk]["final_val_loss"]
            abl_bars.append({"label": f"IsoTok {bk}", "value": v, "val_text": f"{v:.3f}", "color": "#2563eb"})
    ch_ab = s5.get("channel_adapt_ablation", {})
    for ck, clbl, ccol in [
        ("zero_state_col_row_rms", "Ch:Col+Row(0B)", "#4b5563"),
        ("sublinear_row_rms_ema", "Ch:RowEMA", "#0d9488"),
        ("sublinear_sketch_trust_r16", "Ch:SketchTrust-r16", "#7c3aed"),
        ("sublinear_sketch_apollo_r16", "Ch:SketchTrust-r16", "#7c3aed"),
        ("sublinear_sketch_apollo_r4", "Ch:SketchTrust-r4", "#7c3aed"),
        ("stateful_adamw_bf16", "Ch:AdamW(4B)", "#be123c"),
    ]:
        if ck in ch_ab:
            v = ch_ab[ck]["final_val_loss"]
            abl_bars.append({"label": clbl, "value": v, "val_text": f"{v:.3f}", "color": ccol})
    svgs["07_1b_ablations.svg"] = _svg_bar_chart(
        "7. Pythia-1B Width, Init, Batch & Channel-Adapt Ablations (65.5K tok)",
        "Validation Loss (lower = better)",
        abl_bars,
    )

    # 08: In-Training Same-State Update Alignment Trajectory (cos_update & relative_error_update)
    ap_rec = s5.get("apollo_scaling_reconciliation", {})
    upd_traj_series: list[dict[str, Any]] = []
    for k, r in ap_rec.items():
        if not isinstance(r, dict):
            continue
        ut = r.get("update_alignment_trajectory", [])
        if not ut:
            continue
        lbl = _short_method_label(str(r.get("method_id", k)))
        steps_x = [p["step"] for p in ut]
        upd_traj_series.append(
            {"label": f"{lbl} cos_upd(pre)", "x": steps_x, "y": [p["cos_update_pre"] for p in ut], "dashed": False}
        )
        upd_traj_series.append(
            {"label": f"{lbl} cos_upd(oracle)", "x": steps_x, "y": [p["cos_update_oracle_grad"] for p in ut], "dashed": True}
        )
        upd_traj_series.append(
            {"label": f"{lbl} rel_err(pre)", "x": steps_x, "y": [p["relative_error_update_pre"] for p in ut], "dashed": True}
        )
    if upd_traj_series:
        svgs["08_1b_update_alignment_trajectory.svg"] = _svg_line_chart(
            "8. 1B In-Training Same-State Update Conversion Trajectory (U_SR vs U_APOLLO)",
            "Training Step",
            "cos_update / relative_error_update",
            upd_traj_series,
        )

    # 09: 1B FP8 Stochastic Rounding 1/sqrt(K) Monte-Carlo Expected-Update Convergence
    fp8_exp = s5.get("fp8_expected_update_verification", {})
    mc_series: list[dict[str, Any]] = []
    for k, rec_e in fp8_exp.items():
        if not isinstance(rec_e, dict):
            continue
        curve = rec_e.get("mc_convergence_curve", [])
        if not curve:
            continue
        ks = [float(pt["k"]) for pt in curve]
        mc_series.append(
            {
                "label": f"{k} emp rel_err",
                "x": ks,
                "y": [float(pt["rel_err_mc_vs_pre"]) for pt in curve],
                "dashed": False,
            }
        )
        mc_series.append(
            {
                "label": f"{k} theo 1/sqrt(K)",
                "x": ks,
                "y": [float(pt["theoretical_rel_err_1_over_sqrt_k"]) for pt in curve],
                "dashed": True,
            }
        )
    if mc_series:
        svgs["09_1b_fp8_mc_convergence.svg"] = _svg_line_chart(
            "9. 1B FP8 SR-ULP Monte-Carlo Expected Update Convergence (Empirical vs 1/sqrt(K))",
            "Monte-Carlo Samples K",
            "Relative Error ||E_K[dW_post] - dW_pre|| / ||dW_pre||",
            mc_series,
        )

    for fname, content in svgs.items():
        (fig_dir / fname).write_text(content, encoding="utf-8")
    return svgs


def generate_html_report(data: dict[str, Any], svgs: dict[str, str], out_html: Path) -> None:
    man = data.get("manifest", {})
    ds = man.get("dataset", {})
    s1 = data.get("suite1_feasibility", {})
    s2_full = data.get("suite2_head_to_head", {})
    s2 = s2_full.get("runs", {})
    s2_ms = s2_full.get("multi_seed_summary", {})
    s3 = data.get("suite3_long_horizon", {})
    s5 = data.get("suite5_ablations", {})

    rows_s1 = []
    for mid, v in s1.get("mem_1b_b4_t256", {}).items():
        if v.get("status") == "ok":
            m = v["memory"]
            rows_s1.append(
                f"<tr><td><code>{_esc(mid)}</code></td><td>OK</td>"
                f"<td>{m['analytical_persistent_mb']:.1f} MB</td>"
                f"<td><b>{m['mps_intra_step_peak_mb']:.1f} MB</b></td>"
                f"<td>{m['os_phys_footprint_mb']:.1f} MB</td>"
                f"<td>{m['live_peak_bytes_per_param']:.2f} B/p</td>"
                f"<td>{v['ms_per_step']:.1f} ms</td><td>{v['tokens_per_sec']:.1f}</td></tr>"
            )
        else:
            rows_s1.append(
                f"<tr><td><code>{_esc(mid)}</code></td><td>{_esc(v.get('status'))}</td>"
                f"<td colspan='6'>Analytical min: {_esc(v.get('analytical_min_mb', '?'))} MB</td></tr>"
            )

    rows_s2 = []
    for mid, v in s2.items():
        rows_s2.append(
            f"<tr><td><code>{_esc(mid)}</code></td><td>{v['lr']}</td>"
            f"<td>{v['init_val_loss']:.4f}</td><td><b>{v['final_val_loss']:.4f}</b></td>"
            f"<td>{v['final_val_ppl']:.2f}</td><td>{v['final_test_ppl']:.2f}</td>"
            f"<td>{v['tokens_per_sec']:.1f}</td>"
            f"<td>{v['total_energy_j']:.1f} J ({v['avg_power_w']:.2f}W / pk {v['peak_power_w']:.2f}W)</td></tr>"
        )

    rows_s2_ms = []
    for mid, ms in s2_ms.items():
        rows_s2_ms.append(
            f"<tr><td><code>{_esc(mid)}</code></td><td>{_esc(ms.get('seeds'))}</td>"
            f"<td>{ms['mean_val_loss']:.4f} &plusmn; {ms['std_val_loss']:.4f}</td>"
            f"<td><b>{ms['mean_val_ppl']:.2f} &plusmn; {ms['std_val_ppl']:.2f}</b></td>"
            f"<td>{ms['mean_test_ppl']:.2f} &plusmn; {ms['std_test_ppl']:.2f}</td></tr>"
        )

    rows_s3 = []
    for mid, v in s3.get("runs", {}).items():
        pw = s3.get("power_laws", {}).get(mid, {})
        al = s3.get("alignment_1b", {}).get(mid, {})
        rows_s3.append(
            f"<tr><td><code>{_esc(mid)}</code></td><td>{v['total_tokens']:,}</td>"
            f"<td><b>{v['final_val_loss']:.4f}</b></td><td>{v['final_val_ppl']:.2f}</td>"
            f"<td>{v['final_test_ppl']:.2f}</td>"
            f"<td>{_esc(pw.get('alpha', '-'))} (R2={_esc(pw.get('r2', '-'))})</td>"
            f"<td>{v['avg_power_w']:.2f}W / pk {v['peak_power_w']:.2f}W</td>"
            f"<td>{_esc(al.get('global_cos_pre', '-'))} / {_esc(al.get('global_cos_post', '-'))}</td></tr>"
        )

    rows_s5_wrms = []
    wrms_ab = s5.get("w_rms_scaling_ablation", {})
    wrms_al = s5.get("w_rms_alignment_probe", {})
    for k, v in wrms_ab.items():
        al = wrms_al.get(k, {})
        rows_s5_wrms.append(
            f"<tr><td><code>{_esc(k)}</code></td><td>{v['total_tokens']:,}</td>"
            f"<td><b>{v['final_val_loss']:.4f}</b></td><td>{v['final_val_ppl']:.2f}</td>"
            f"<td>{v['final_test_ppl']:.2f}</td>"
            f"<td>{_esc(al.get('global_cos_pre', '-'))} / {_esc(al.get('global_cos_post', '-'))}</td>"
            f"<td>{_esc(al.get('parameter_update_coverage', '-'))}</td></tr>"
        )

    rows_4p_decomp = []
    mem_s1 = s1.get("mem_1b_b4_t256", {})
    s3_runs = s3.get("runs", {})
    s3_al = s3.get("alignment_1b", {})
    for mid in (
        "apollo_fp16",
        "apollo_all2d_fp16",
        "apollo_clamped10_legacy_fp16",
        "lowrank_all2d_fp16",
        "bp_adamw_fp16_wide_mom",
        "bp_adamw_fp16",
        "sr_ulp_4pillar_fp16_adamw_anneal",
        "sr_ulp_4pillar_fp16_apollo_anneal",
        "sr_ulp_4pillar_fp16_sketch_trust_anneal",
        "sr_ulp_4pillar_fp8_adamw_anneal",
        "sr_ulp_4pillar_fp8_apollo_anneal",
        "sr_ulp_4pillar_fp8_apollo_bf16sr_anneal",
        "sr_ulp_4pillar_fp8_apollo_bf16mom_anneal",
        "sr_ulp_4pillar_fp8_apollo_all2d_anneal",
        "sr_ulp_4pillar_fp8_sketch_trust_anneal",
        "sr_ulp_4pillar_fp8_sketch_trust_qctrl_anneal",
        "sr_ulp_4pillar_fp8_sketch_trust_qstep_anneal",
        "sr_ulp_4pillar_fp8_ema_anneal",
        "sr_ulp_4pillar_fp16_anneal",
        "sr_ulp_4pillar_fp16_act8_anneal",
        "sr_ulp_4pillar_fp8_anneal",
        "sr_ulp_skip_sdfa_k2_fp8_sketch_trust_anneal",
        "sr_ulp_skip_sdfa_recomp_fp8_sketch_trust_anneal",
        "sr_ulp_skip_sdfa_fp8_sketch_trust_anneal",
        "sr_ulp_td_ndfa_fp8_sketch_trust_anneal",
        "sr_ulp_skip_sdfa_recomp_fp8_anneal",
        "sr_ulp_skip_sdfa_fp8_anneal",
        "sr_ulp_td_ndfa_fp8_anneal",
    ):
        m1 = mem_s1.get(mid, {})
        mem_d = m1.get("memory", {}) if m1.get("status") == "ok" else {}
        ms2 = s2_ms.get(mid, {})
        r3 = s3_runs.get(mid, {})
        al3 = s3_al.get(mid, {})
        pers_str = f"{mem_d['analytical_persistent_mb']:.1f} MB" if mem_d else "-"
        peak_str = f"{mem_d['mps_intra_step_peak_mb']:.1f} MB" if mem_d else "-"
        act_str = f"{mem_d['physical_activation_mb']:.1f} MB" if mem_d else "-"
        spd_str = (
            f"{m1['ms_per_step']:.1f} ms ({m1['tokens_per_sec']:.1f})"
            if m1.get("status") == "ok"
            else "-"
        )
        s2_str = (
            f"{ms2['mean_val_ppl']:.2f} &plusmn; {ms2['std_val_ppl']:.2f} / "
            f"{ms2['mean_test_ppl']:.2f} &plusmn; {ms2['std_test_ppl']:.2f}"
            if ms2
            else "-"
        )
        s3_str = f"{r3['final_val_ppl']:.2f} / {r3['final_test_ppl']:.2f}" if r3 else "-"
        al_str = (
            f"{al3.get('global_cos_credit', al3['global_cos_pre']):+.4f} / "
            f"{al3.get('global_cos_opt_pre_round', '-')} / "
            f"{al3['global_cos_post']:+.4f} / {al3['parameter_update_coverage']:.4f}"
            if al3
            else "-"
        )
        rows_4p_decomp.append(
            f"<tr><td><code>{_esc(mid)}</code></td><td>{pers_str}</td><td><b>{peak_str}</b></td>"
            f"<td>{act_str}</td><td>{spd_str}</td><td>{s2_str}</td><td><b>{s3_str}</b></td><td>{al_str}</td></tr>"
        )

    rows_s5_ap = []
    for k, v in s5.get("apollo_rank_ablation", {}).items():
        if not isinstance(v, dict) or "final_val_loss" not in v:
            continue
        rows_s5_ap.append(
            f"<tr><td><code>{_esc(k)}</code></td><td>{v.get('lr', '-')}</td>"
            f"<td>{v.get('total_tokens', 0):,}</td>"
            f"<td><b>{v['final_val_loss']:.4f}</b></td><td>{v['final_val_ppl']:.2f}</td>"
            f"<td>{v.get('final_test_ppl', 0.0):.2f}</td></tr>"
        )
    ap_rank_section = (
        f"<h2>Suite 5: 1B Sketch-Trust Rank &amp; LR Ablation</h2>"
        f"<table><tr><th>Config</th><th>LR</th><th>Tokens</th><th>Final Val</th><th>Val PPL</th><th>Test PPL</th></tr>"
        f"{''.join(rows_s5_ap)}</table>"
        if rows_s5_ap
        else ""
    )

    rows_s5_tdlr = []
    for k, v in s5.get("td_lr_ablation", {}).items():
        if not isinstance(v, dict) or "final_val_loss" not in v:
            continue
        rows_s5_tdlr.append(
            f"<tr><td><code>{_esc(k)}</code></td><td>{v.get('td_lr', '-')}</td>"
            f"<td>{_esc(v.get('w40_cos_credit', '-'))}</td>"
            f"<td>{_esc(v.get('max_sigma_r', '-'))}</td>"
            f"<td>{_esc(v.get('max_contraction_mod', '-'))}</td>"
            f"<td>{v.get('total_tokens', 0):,}</td>"
            f"<td><b>{v['final_val_loss']:.4f}</b></td><td>{v['final_val_ppl']:.2f}</td></tr>"
        )
    td_lr_section = (
        f"<h2>Suite 5: 1B TD-NDFA Surrogate <code>td_lr</code> &amp; Spectral Contraction Ablation</h2>"
        f"<table><tr><th>Config</th><th><code>td_lr</code></th><th>w40 cos_credit</th>"
        f"<th>max sigma(R)</th><th>Contraction mod</th><th>Tokens</th><th>Final Val</th><th>Val PPL</th></tr>"
        f"{''.join(rows_s5_tdlr)}</table>"
        if rows_s5_tdlr
        else ""
    )

    rows_s5_aprec = []
    for k, v in s5.get("apollo_scaling_reconciliation", {}).items():
        if not isinstance(v, dict) or "final_val_loss" not in v:
            continue
        rows_s5_aprec.append(
            f"<tr><td><code>{_esc(k)}</code></td><td><code>{_esc(v.get('method_id', '-'))}</code></td>"
            f"<td>{v.get('lr', '-')}</td>"
            f"<td>{v.get('total_tokens', 0):,}</td>"
            f"<td><b>{v['final_val_loss']:.4f}</b></td><td>{v['final_val_ppl']:.2f}</td>"
            f"<td>{v.get('final_test_ppl', 0.0):.2f}</td></tr>"
        )
    ap_reconcile_section = (
        f"<h2>Suite 5: 1B Standard APOLLO vs SR-ULP APOLLO Scaling Reconciliation</h2>"
        f"<table><tr><th>Config</th><th>Method</th><th>LR</th><th>Tokens</th>"
        f"<th>Final Val</th><th>Val PPL</th><th>Test PPL</th></tr>"
        f"{''.join(rows_s5_aprec)}</table>"
        if rows_s5_aprec
        else ""
    )

    rows_s5_skip = []
    for k, v in s5.get("skip_sdfa_ablation", {}).items():
        if not isinstance(v, dict) or "final_val_loss" not in v:
            continue
        rows_s5_skip.append(
            f"<tr><td><code>{_esc(k)}</code></td><td><code>{_esc(v.get('method_id', '-'))}</code></td>"
            f"<td>{_esc(v.get('skip_hop_blocks', '-'))}</td>"
            f"<td>{_esc(v.get('skip_recompute', False))}</td>"
            f"<td>{_esc(v.get('feedback_mb', 0.0))} MB</td>"
            f"<td>{_esc(v.get('cos_credit', '-'))}</td>"
            f"<td>{_esc(v.get('physical_activation_mb', '-'))} MB</td>"
            f"<td>{v.get('ms_per_step', '-')} ms</td>"
            f"<td>{v.get('total_tokens', 0):,}</td>"
            f"<td><b>{v['final_val_loss']:.4f}</b></td><td>{v['final_val_ppl']:.2f}</td>"
            f"<td>{v.get('final_test_ppl', 0.0):.2f}</td></tr>"
        )
    skip_sdfa_section = (
        f"<h2>Suite 5: 1B Surrogate-Free Skip-SDFA (K-Hop &amp; Boundary Recompute) vs TD-NDFA Ablation</h2>"
        f"<table><tr><th>Config</th><th>Method</th><th>K-Hop</th><th>Recomp</th>"
        f"<th>Feedback Mem</th><th>cos_credit</th><th>ActCache</th><th>Step Time</th>"
        f"<th>Tokens</th><th>Final Val</th><th>Val PPL</th><th>Test PPL</th></tr>"
        f"{''.join(rows_s5_skip)}</table>"
        if rows_s5_skip
        else ""
    )

    figs_html = "\n".join(
        f'<div class="fig-box"><h3>{_esc(k)}</h3>{svg}</div>' for k, svg in svgs.items()
    )
    rows_6m = []
    for mid, al_m in s3_al.items():
        if not isinstance(al_m, dict):
            continue
        rows_6m.append(
            f"<tr><td><code>{_esc(mid)}</code></td>"
            f"<td>{_esc(al_m.get('global_cos_credit', al_m.get('global_cos_pre', '-')))}</td>"
            f"<td>{_esc(al_m.get('global_cos_opt_pre_round', '-'))}</td>"
            f"<td>{_esc(al_m.get('global_cos_post', '-'))}</td>"
            f"<td>{_esc(al_m.get('first_order_descent_dot', '-'))}</td>"
            f"<td>{_esc(al_m.get('realized_descent_dot', '-'))}</td>"
            f"<td>{_esc(al_m.get('relative_update_norm_post', '-'))}</td>"
            f"<td>{_esc(al_m.get('expected_rounding_noise_var', '-'))}</td>"
            f"<td>{_esc(al_m.get('one_step_loss_delta', '-'))}</td></tr>"
        )
    rows_upd_conv = []
    for mid, al_m in s3_al.items():
        if not isinstance(al_m, dict) or "cos_update_pre" not in al_m:
            continue
        rows_upd_conv.append(
            f"<tr><td><code>{_esc(mid)}</code></td>"
            f"<td><b>{_esc(al_m.get('cos_update_pre', '-'))}</b></td>"
            f"<td>{_esc(al_m.get('relative_error_update_pre', '-'))}</td>"
            f"<td><b>{_esc(al_m.get('cos_expected_vs_pre', '-'))}</b></td>"
            f"<td>{_esc(al_m.get('relative_error_expected_vs_pre', '-'))}</td>"
            f"<td>{_esc(al_m.get('cos_update_post', '-'))}</td>"
            f"<td>{_esc(al_m.get('relative_error_update_post', '-'))}</td>"
            f"<td><b>{_esc(al_m.get('cos_update_oracle_grad', '-'))}</b></td>"
            f"<td>{_esc(al_m.get('relative_error_update_oracle_grad', '-'))}</td>"
            f"<td>{_esc(al_m.get('update_norm_ratio_pre', '-'))}</td></tr>"
        )
    upd_conv_section = (
        f"<h2>1B Same-State Update Conversion Metrics vs Canonical APOLLO (<code>U_SR</code> vs <code>U_APOLLO</code>)</h2>"
        f"<p class=\"note\">Measured under identical <code>(W_t, batch, OptState_t)</code> across all parameters including <code>embed_in</code>, <code>LayerNorm</code>, and biases. <code>oracle_grad</code> isolates pure update-conversion error from credit-assignment error; <code>E[post] vs pre</code> verifies closed-form SR-ULP unbiasedness.</p>"
        f"<table><tr><th>Method</th><th>cos_update (pre)</th><th>rel_err (pre)</th>"
        f"<th>cos(E[post], pre)</th><th>rel(E[post], pre)</th>"
        f"<th>cos_update (post)</th><th>rel_err (post)</th>"
        f"<th>cos_update (oracle_grad)</th><th>rel_err (oracle_grad)</th><th>||U_SR||/||U_APOLLO||</th></tr>"
        f"{''.join(rows_upd_conv)}</table>"
        if rows_upd_conv
        else ""
    )

    rows_upd_traj = []
    for k, v in s5.get("apollo_scaling_reconciliation", {}).items():
        if not isinstance(v, dict):
            continue
        ut = v.get("update_alignment_trajectory", [])
        for pt in ut:
            rows_upd_traj.append(
                f"<tr><td><code>{_esc(k)}</code></td><td>{pt['step']}</td>"
                f"<td>{_esc(pt.get('cos_credit', '-'))}</td>"
                f"<td><b>{_esc(pt.get('cos_update_pre', '-'))}</b></td>"
                f"<td>{_esc(pt.get('relative_error_update_pre', '-'))}</td>"
                f"<td>{_esc(pt.get('cos_expected_vs_pre', '-'))}</td>"
                f"<td>{_esc(pt.get('cos_update_post', '-'))}</td>"
                f"<td>{_esc(pt.get('relative_error_update_post', '-'))}</td>"
                f"<td>{_esc(pt.get('cos_update_oracle_grad', '-'))}</td>"
                f"<td>{_esc(pt.get('relative_error_update_oracle_grad', '-'))}</td></tr>"
            )
    upd_traj_section = (
        f"<h3>1B In-Training Same-State Update Alignment Trajectory</h3>"
        f"<table><tr><th>Config</th><th>Step</th><th>cos_credit</th><th>cos_upd(pre)</th><th>rel_err(pre)</th>"
        f"<th>cos(E[post],pre)</th><th>cos_upd(post)</th><th>rel_err(post)</th><th>cos_upd(oracle)</th><th>rel_err(oracle)</th></tr>"
        f"{''.join(rows_upd_traj)}</table>"
        if rows_upd_traj
        else ""
    )

    # Suite 5b: Moment Precision & Rounding Ablation
    mom_ab = s5.get("apollo_moment_ablation", {})
    rows_mom = []
    for k, v in mom_ab.get("runs", {}).items():
        if not isinstance(v, dict) or "final_val_loss" not in v:
            continue
        ut_last = (v.get("update_alignment_trajectory") or [{}])[-1]
        rows_mom.append(
            f"<tr><td><code>{_esc(k)}</code></td><td><code>{_esc(v.get('moment_dtype', '-'))}</code></td>"
            f"<td>{_esc(v.get('optimizer_state_mb', '-'))} MB</td>"
            f"<td>{_esc(v.get('mps_intra_step_peak_mb', '-'))} MB</td>"
            f"<td>{_esc(v.get('probe_ms_per_step', '-'))} ms</td>"
            f"<td><b>{v['final_val_loss']:.4f}</b></td><td>{v['final_val_ppl']:.2f}</td>"
            f"<td>{v.get('final_test_ppl', 0.0):.2f}</td>"
            f"<td>{_esc(ut_last.get('cos_update_pre', '-'))}</td>"
            f"<td>{_esc(ut_last.get('relative_error_update_pre', '-'))}</td></tr>"
        )
    live_drift = mom_ab.get("live_1b_same_grad_drift", {})
    rows_live_drift = []
    for pt in live_drift.get("trajectory", []):
        rows_live_drift.append(
            f"<tr><td>{pt['step']}</td>"
            f"<td>{pt['cos_bf16_rne_vs_fp32']}</td><td>{pt['rel_err_bf16_rne_vs_fp32']}</td>"
            f"<td>{pt['cos_bf16_sr_vs_fp32']}</td><td>{pt['rel_err_bf16_sr_vs_fp32']}</td>"
            f"<td>{pt['lowrank_rel_bf16_rne']} / {pt['lowrank_rel_bf16_sr']}</td>"
            f"<td>{pt['vocab_rel_bf16_rne']} / {pt['vocab_rel_bf16_sr']}</td></tr>"
        )
    inact_v = live_drift.get("inactive_embed_v_ratio", {})
    live_drift_html = (
        f"<h3>Live 1B FineWeb-Edu Same-Gradient Moment Drift vs FP32</h3>"
        f"<p class=\"note\">Identical BP gradients &amp; weights across representative 1B low-rank and vocab slices; "
        f"inactive <code>embed_in</code> rows seen in steps 1..{len(live_drift.get('trajectory', [])) and 32} and silent afterward (<code>n={_esc(inact_v.get('n_inactive_rows', 0))}</code>) "
        f"second-moment decay ratio <code>v_t / v_FP32</code>: <code>bfloat16_rne={_esc(inact_v.get('bfloat16_rne', '-'))}x</code>, "
        f"<code>bfloat16_sr={_esc(inact_v.get('bfloat16_sr', '-'))}x</code>.</p>"
        f"<table><tr><th>Step</th><th>cos (BF16-RNE)</th><th>rel_err (BF16-RNE)</th>"
        f"<th>cos (BF16-SR)</th><th>rel_err (BF16-SR)</th>"
        f"<th>LowRank rel (RNE / SR)</th><th>Vocab rel (RNE / SR)</th></tr>{''.join(rows_live_drift)}</table>"
        if rows_live_drift
        else ""
    )
    stag_audit = mom_ab.get("stagnation_audit", {})
    rows_stag = []
    for pt in stag_audit.get("projected_nonstationary_500", []):
        rows_stag.append(
            f"<tr><td>{pt['step']}</td><td>{pt['v_ratio_bf16_rne']}x</td><td>{pt['v_ratio_bf16_sr']}x</td>"
            f"<td>{pt['scale_rel_err_bf16_rne']}</td><td>{pt['scale_rel_err_bf16_sr']}</td>"
            f"<td>{pt['scale_ratio_bf16_rne']}x</td><td>{pt['scale_ratio_bf16_sr']}x</td></tr>"
        )
    emb_decay = stag_audit.get("inactive_emb_200steps_v_ratio", {})
    mom_section = (
        f"<h2>Suite 5b: 1B APOLLO Moment Precision &amp; Rounding Ablation (FP32 vs BF16-SR vs BF16-RNE)</h2>"
        f"<p class=\"note\">Evaluates <code>apollo_moment_dtype</code> across <code>float32</code> (new default), <code>bfloat16_sr</code> (stochastic rounding), and legacy <code>bfloat16</code> (deterministic RNE) with symmetric same-state <code>cos_update_pre</code> probing.</p>"
        f"<table><tr><th>Config</th><th>Moment Dtype</th><th>OptState</th><th>MPS Peak</th><th>Step Time</th>"
        f"<th>Final Val</th><th>Val PPL</th><th>Test PPL</th><th>cos_upd_pre(step 64)</th><th>rel_err_pre(step 64)</th></tr>"
        f"{''.join(rows_mom)}</table>"
        f"{live_drift_html}"
        + (
            f"<h3>Moment Decay-Freeze &amp; Upward-Ratchet Audit (500 Non-Stationary Steps)</h3>"
            f"<p class=\"note\">Inactive embedding row 200-step decay ratio (<code>v_t / v_FP32</code>): "
            f"<code>float32={_esc(emb_decay.get('float32', 1.0))}x</code>, "
            f"<code>bfloat16_sr={_esc(emb_decay.get('bfloat16_sr', '-'))}x</code>, "
            f"<code>bfloat16_rne={_esc(emb_decay.get('bfloat16_rne', '-'))}x</code>.</p>"
            f"<table><tr><th>Step</th><th>v/v_FP32 (BF16-RNE)</th><th>v/v_FP32 (BF16-SR)</th>"
            f"<th>scale rel_err (RNE)</th><th>scale rel_err (SR)</th>"
            f"<th>scale/scale_FP32 (RNE)</th><th>scale/scale_FP32 (SR)</th></tr>{''.join(rows_stag)}</table>"
            if rows_stag
            else ""
        )
        if rows_mom
        else ""
    )

    # Suite 5c: FP8 Expected-Update Verification
    fp8_exp = s5.get("fp8_expected_update_verification", {})
    rows_fp8_exp = []
    for k, rec_e in fp8_exp.items():
        if not isinstance(rec_e, dict):
            continue
        an = rec_e.get("analytical_expected_vs_pre", {})
        curve = rec_e.get("mc_convergence_curve", [])
        k1 = curve[0] if curve else {}
        kl = curve[-1] if curve else {}
        rows_fp8_exp.append(
            f"<tr><td><code>{_esc(k)}</code></td><td>{_esc(rec_e.get('min_fp8_lim', '-'))} / {_esc(rec_e.get('min_fp8_ord_max', '-'))}</td>"
            f"<td>{_esc(rec_e.get('pre_round_clip_rate', '-'))}</td>"
            f"<td><b>{_esc(an.get('cos', '-'))}</b></td><td>{_esc(an.get('rel_err', '-'))}</td>"
            f"<td>{_esc(k1.get('cos_mc_vs_pre', '-'))} / {_esc(k1.get('rel_err_mc_vs_pre', '-'))}</td>"
            f"<td><b>{_esc(kl.get('cos_mc_vs_pre', '-'))} / {_esc(kl.get('rel_err_mc_vs_pre', '-'))}</b> (K={_esc(kl.get('k', '-'))})</td>"
            f"<td>{_esc(kl.get('theoretical_rel_err_1_over_sqrt_k', '-'))}</td></tr>"
        )
    fp8_exp_section = (
        f"<h2>Suite 5c: 1B FP8 Stochastic Rounding Expected-Update &amp; 1/&radic;K MC Verification</h2>"
        f"<p class=\"note\">Checks exact closed-form conditional expectation <code>E[Delta W_post | X_cached]</code> and independent multi-sample Monte-Carlo averages (up to K={_esc(next(iter(fp8_exp.values())).get('max_k', 64) if fp8_exp else 64)}) both before and after step-25 <code>row_e8m0</code> rescaling.</p>"
        f"<table><tr><th>Probe</th><th>min(lim / ord_max)</th><th>Clip Rate</th>"
        f"<th>Analytical E[post] cos</th><th>Analytical rel_err</th>"
        f"<th>K=1 (cos / rel_err)</th><th>Final MC (cos / rel_err)</th><th>Theo 1/&radic;K rel_err</th></tr>"
        f"{''.join(rows_fp8_exp)}</table>"
        if rows_fp8_exp
        else ""
    )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>SR-ULP 1B FineWeb-Edu Pretraining Investigation</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 28px auto; max-width: 1120px; color: #111827; line-height: 1.5; }}
  h1, h2 {{ border-bottom: 1px solid #e5e7eb; padding-bottom: 6px; }}
  table {{ border-collapse: collapse; width: 100%; margin: 14px 0 24px; font-size: 13px; }}
  th, td {{ border: 1px solid #d1d5db; padding: 6px 10px; text-align: left; }}
  th {{ background: #f9fafb; }}
  .meta {{ background: #f3f4f6; padding: 12px 16px; border-radius: 6px; font-size: 13px; }}
  .note {{ font-size: 12px; color: #4b5563; margin-top: -12px; margin-bottom: 18px; }}
  .fig-box {{ margin: 20px 0; }}
</style>
</head>
<body>
<h1>SR-ULP 1B-Parameter LLM Pretraining Investigation on FineWeb-Edu</h1>
<div class="meta">
  <b>Hardware:</b> {_esc(man.get('cpu_brand'))} ({_esc(man.get('system_ram_gb'))} GB Unified RAM, device={_esc(man.get('device'))}, backend={_esc(man.get('kernel_backend'))}) |
  <b>Profile:</b> {_esc(man.get('profile'))} | <b>Seeds:</b> {_esc(man.get('seeds'))} |
  <b>Dataset:</b> {_esc(ds.get('dataset'))} ({_esc(ds.get('subset'))}, Train={ds.get('train_tokens', 0):,} tok, Val={ds.get('val_tokens', 0):,} tok, Test={ds.get('test_tokens', 0):,} tok)
</div>
<h2>Suite 1: 1.012B Feasibility & Memory (B=4, T=256)</h2>
<table><tr><th>Method</th><th>Status</th><th>Persistent</th><th>MPS Peak (Hook)</th><th>OS Phys Footprint</th><th>Bytes/Param</th><th>Step Time</th><th>Tok/s</th></tr>{''.join(rows_s1)}</table>
<p class="note">Note: <i>MPS Peak (Hook)</i> is sampled across all module forward/backward hooks by <code>IntraStepMPSPeakHook</code>; <i>OS Phys Footprint</i> is the macOS Mach <code>task_vm_info</code> kernel-tracked peak process memory inside isolated per-method subprocesses.</p>
<h2>Suite 2: 1.012B Head-to-Head Pretraining on FineWeb-Edu</h2>
<table><tr><th>Method</th><th>LR</th><th>Init Val</th><th>Final Val</th><th>Val PPL</th><th>Test PPL</th><th>Tok/s</th><th>Energy / Power</th></tr>{''.join(rows_s2)}</table>
<h3>Multi-Seed Repeatability Summary</h3>
<table><tr><th>Method</th><th>Seeds</th><th>Val Loss (Mean &plusmn; Std)</th><th>Val PPL (Mean &plusmn; Std)</th><th>Test PPL (Mean &plusmn; Std)</th></tr>{''.join(rows_s2_ms)}</table>
<h2>4-Pillar Precision &amp; Quantization Decomposition (FP16 vs FP16+Act8 vs FP8)</h2>
<table><tr><th>Method</th><th>Persistent</th><th>MPS Peak</th><th>ActCache</th><th>Step Time (Tok/s)</th><th>Suite 2 3-Seed (Val / Test PPL)</th><th>Suite 3 307K (Val / Test PPL)</th><th>Align (credit / opt_pre / post / cov)</th></tr>{''.join(rows_4p_decomp)}</table>
<h2>1B Separated Alignment, Descent &amp; Rounding Noise Decomposition</h2>
<table><tr><th>Method</th><th>cos_credit</th><th>cos_opt_pre</th><th>cos_post</th><th>1st-Order Descent</th><th>Realized Descent</th><th>Rel ||&Delta;W||/||W||</th><th>E[||&xi;||&sup2;]</th><th>1-Step &Delta;L</th></tr>{''.join(rows_6m)}</table>
{upd_conv_section}
{upd_traj_section}
<h2>Suite 3: Matched-Token Extended Horizon, Power-Law Fit &amp; 1B Alignment</h2>
<table><tr><th>Method</th><th>Tokens</th><th>Final Val</th><th>Val PPL</th><th>Test PPL</th><th>Power-Law alpha</th><th>Power (Avg / Peak)</th><th>Align pre/post</th></tr>{''.join(rows_s3)}</table>
<h2>Suite 5: Single-Factor Width-Scaling <code>w_rms</code> Ablation (Same Wang Init)</h2>
<table><tr><th>Config</th><th>Tokens</th><th>Final Val</th><th>Val PPL</th><th>Test PPL</th><th>Align pre/post</th><th>Update Cov</th></tr>{''.join(rows_s5_wrms)}</table>
{ap_rank_section}
{ap_reconcile_section}
{mom_section}
{fp8_exp_section}
{td_lr_section}
{skip_sdfa_section}
<h2>Figures</h2>
{figs_html}
</body>
</html>"""
    out_html.write_text(doc, encoding="utf-8")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    res_path = root / "results" / "fineweb_edu_1b_results.json"
    fig_dir = root / "results" / "figures_1b"
    out_html = root / "results" / "fineweb_edu_1b_report.html"
    with open(res_path) as f:
        data = json.load(f)
    svgs = generate_figures(data, fig_dir)
    generate_html_report(data, svgs, out_html)
    print(f"Generated {len(svgs)} SVGs in {fig_dir} and HTML report at {out_html}")


if __name__ == "__main__":
    main()
