"""Generate interactive HTML report from results/pythia_llm_results.json."""

from __future__ import annotations

import html
import json
from pathlib import Path
import sys


def _esc(val: object) -> str:
    return html.escape(str(val))


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    in_path = root / "results" / "pythia_llm_results.json"
    out_path = root / "results" / "pythia_llm_report.html"
    with open(in_path) as f:
        data = json.load(f)

    sections: list[str] = []

    s1 = data.get("suite1_scratch_pythia14m", {}).get("runs", {})
    if s1:
        rows = []
        for name, r in s1.items():
            m = r["memory"]
            rows.append(
                f"<tr><td><code>{_esc(name)}</code></td>"
                f"<td>{_esc(r['prec'])}</td>"
                f"<td>{_esc(r['feedback_mode'])}</td>"
                f"<td>{_esc(r['parallel_mode'])}</td>"
                f"<td>{_esc(r['lr'])}</td>"
                f"<td>{r['init_val_loss']:.4f} &rarr; <b>{r['best_val_loss']:.4f}</b></td>"
                f"<td>{r['init_val_ppl']:.1f} &rarr; <b>{r['best_val_ppl']:.1f}</b></td>"
                f"<td>{r['best_val_acc']:.2f}%</td>"
                f"<td>{r['ms_per_step']:.1f} ms</td>"
                f"<td>{r['tokens_per_sec']:.0f}</td>"
                f"<td>{m['weight_mb']:.2f}</td>"
                f"<td>{m['opt_state_mb']:.2f}</td>"
                f"<td>{m['grad_mb']:.2f}</td>"
                f"<td>{m['act_mb']:.2f}</td>"
                f"<td><b>{m['total_train_mb']:.2f}</b></td>"
                f"<td>{m['extra_state_bytes']}</td></tr>"
            )
        sections.append(
            "<h2>Suite 1: Scratch Pre-training — Pythia-14M (14.07M params, V=50,304, WikiText-2)</h2>"
            "<table><thead><tr><th>Method</th><th>Prec</th><th>Feedback</th><th>Parallel</th><th>LR</th>"
            "<th>Val Loss (Init&rarr;Best)</th><th>Val PPL (Init&rarr;Best)</th><th>Best Acc</th>"
            "<th>Step</th><th>Tok/s</th><th>W MB</th><th>Opt MB</th><th>Grad MB</th><th>Act MB</th>"
            "<th>Total MB</th><th>Extra State B</th></tr></thead><tbody>"
            + "".join(rows)
            + "</tbody></table>"
        )

    s2 = data.get("suite2_pretrained_finetune", {})
    if s2:
        for repo_id, block in s2.items():
            zs_rows = []
            for z_tag, z in block.get("zeroshot_eval", {}).items():
                zs_rows.append(
                    f"<tr><td><code>{_esc(z_tag)}</code></td><td>{z['val_loss']:.4f}</td>"
                    f"<td>{z['val_ppl']:.2f}</td><td>{z['val_acc']:.2f}%</td></tr>"
                )
            ft_rows = []
            for name, r in block.get("finetune_runs", {}).items():
                m = r["memory"]
                ft_rows.append(
                    f"<tr><td><code>{_esc(name)}</code></td>"
                    f"<td>{_esc(r['lr'])}</td>"
                    f"<td>{r['init_val_ppl']:.2f} &rarr; <b>{r['best_val_ppl']:.2f}</b></td>"
                    f"<td>{r['final_val_ppl']:.2f}</td>"
                    f"<td>{r['best_val_acc']:.2f}%</td>"
                    f"<td>{r['ms_per_step']:.1f} ms</td>"
                    f"<td><b>{m['total_train_mb']:.2f}</b></td>"
                    f"<td>{m['act_mb']:.2f}</td>"
                    f"<td>{m['extra_state_bytes']}</td></tr>"
                )
            sections.append(
                f"<h2>Suite 2: Pretrained {_esc(repo_id)}</h2>"
                "<h3>Zero-Shot Quantization Fidelity</h3>"
                "<table><thead><tr><th>Dtype</th><th>Val Loss</th><th>Val PPL</th><th>Val Acc</th></tr></thead><tbody>"
                + "".join(zs_rows)
                + "</tbody></table>"
                "<h3>Continual Pre-training / Fine-Tuning</h3>"
                "<table><thead><tr><th>Method</th><th>LR</th><th>Val PPL (Init&rarr;Best)</th><th>Final PPL</th>"
                "<th>Best Acc</th><th>Step</th><th>Total MB</th><th>Act MB</th><th>Extra State B</th></tr></thead><tbody>"
                + "".join(ft_rows)
                + "</tbody></table>"
            )

    s3 = data.get("suite3_model_scaling", {})
    if s3:
        sc_rows = []
        for model_name, methods in s3.items():
            for m_name, r in methods.items():
                if r.get("status") != "ok":
                    sc_rows.append(
                        f"<tr><td><code>{_esc(model_name)}</code></td><td><code>{_esc(m_name)}</code></td>"
                        f"<td colspan='6'>OOM / Error: {_esc(r.get('error', ''))}</td></tr>"
                    )
                else:
                    m = r["memory"]
                    sc_rows.append(
                        f"<tr><td><code>{_esc(model_name)}</code></td><td><code>{_esc(m_name)}</code></td>"
                        f"<td>{m['total_params']:,}</td>"
                        f"<td>{r['ms_per_step']:.1f} ms</td>"
                        f"<td>{r['tokens_per_sec']:.0f}</td>"
                        f"<td><b>{m['total_train_mb']:.1f} MB</b></td>"
                        f"<td>{m.get('mps_peak_delta_mb', 0.0):.1f} MB</td>"
                        f"<td>{m['extra_state_bytes']}</td></tr>"
                    )
        sections.append(
            "<h2>Suite 3: Pythia Scale Sweep (14M &rarr; 410M)</h2>"
            "<table><thead><tr><th>Model</th><th>Method</th><th>Params</th><th>Step</th>"
            "<th>Tok/s</th><th>Total Train MB</th><th>MPS Peak Delta</th><th>Extra State B</th></tr></thead><tbody>"
            + "".join(sc_rows)
            + "</tbody></table>"
        )

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>EleutherAI Pythia SR-ULP Benchmark Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 28px; color: #1b1f23; background: #fafbfc; }}
  h1 {{ margin-bottom: 4px; }}
  h2 {{ margin-top: 30px; border-bottom: 2px solid #e1e4e8; padding-bottom: 6px; }}
  table {{ border-collapse: collapse; width: 100%; margin: 12px 0 24px; background: #fff; font-size: 13px; }}
  th, td {{ border: 1px solid #d0d7de; padding: 6px 8px; text-align: right; }}
  th {{ background: #f3f4f6; text-align: center; }}
  td:first-child, td:nth-child(2), td:nth-child(3), td:nth-child(4) {{ text-align: left; }}
  code {{ background: #f0f2f4; padding: 1px 4px; border-radius: 3px; }}
</style>
</head>
<body>
<h1>EleutherAI Pythia (GPTNeoXForCausalLM) &times; SR-ULP Benchmark</h1>
<p>Device: <code>{_esc(data.get("device"))}</code> | Backend: <code>{_esc(data.get("kernel_backend"))}</code> | Vocab: <code>{_esc(data.get("vocab_size"))}</code> | SeqLen: <code>{_esc(data.get("seq_len"))}</code> | Elapsed: <code>{_esc(data.get("elapsed_sec"))}s</code></p>
{"".join(sections)}
</body>
</html>
"""
    out_path.write_text(doc, encoding="utf-8")
    print(f"Generated HTML report at {out_path}")


if __name__ == "__main__":
    main()
