"""Comprehensive EleutherAI Pythia (GPTNeoXForCausalLM) LLM Benchmark across all SR-ULP variants.

Evaluates on Apple M5 MPS (with CUDA/CPU fallback):
  1. Suite 1 — Scratch Pre-training (Pythia-14M architecture, V=50,304) on WikiText-2:
     Compares BP+AdamW (FP32 / FP16) against all SR-ULP modes:
     - E2E Local Jacobian (FP32, FP16, FP8 static_tensor, FP8 row_e8m0)
     - Delayed Pipeline (FP16, FP8)
     - Block-Local & Streaming Block-Local (FP16, FP8)
     - NDFA Subspace, NDFA Shared, NDFA RF, NDFA Streaming Block-Local (FP16, FP8)
     - Stateless Sign-DFA (Ortho FP16/FP8, Raw FP16)
     - 4-Pillar Combined FP8 (row_e8m0 + SR-ULP act quant + dynamic_pot + bit1 gate + dedup)
     - Picard Depth-Parallel FP8
  2. Suite 2 — Pretrained Checkpoint Fine-Tuning (EleutherAI/pythia-14m & EleutherAI/pythia-70m):
     - Zero-shot quantization fidelity (FP32 vs FP16 vs FP8 static vs FP8 row_e8m0)
     - Continual pre-training / adaptation on WikiText-2
  3. Suite 3 — Pythia Model Scale Sweep (14M, 31M, 70M, 160M, 410M):
     - Training memory, live MPS peak memory, step latency, tokens/sec, and OOM boundary.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, GPTNeoXConfig, GPTNeoXForCausalLM

from gray_ap import (
    IntraStepMPSPeakHook,
    SRULPOptimizer,
    convert_to_fp8,
    resolve_kernel_backend,
)
from experiments.benchmark_beyond_mnist import SavedActivationCounter


PYTHIA_CONFIGS: dict[str, dict[str, Any]] = {
    "pythia-14m": {
        "hidden_size": 128,
        "num_hidden_layers": 6,
        "num_attention_heads": 4,
        "intermediate_size": 512,
    },
    "pythia-31m": {
        "hidden_size": 256,
        "num_hidden_layers": 6,
        "num_attention_heads": 8,
        "intermediate_size": 1024,
    },
    "pythia-70m": {
        "hidden_size": 512,
        "num_hidden_layers": 6,
        "num_attention_heads": 8,
        "intermediate_size": 2048,
    },
    "pythia-160m": {
        "hidden_size": 768,
        "num_hidden_layers": 12,
        "num_attention_heads": 12,
        "intermediate_size": 3072,
    },
    "pythia-410m": {
        "hidden_size": 1024,
        "num_hidden_layers": 24,
        "num_attention_heads": 16,
        "intermediate_size": 4096,
    },
}


def _sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def _release(device: torch.device) -> None:
    gc.collect()
    if device.type == "mps":
        torch.mps.synchronize()
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _mps_mem_mb(device: torch.device) -> float:
    if device.type == "mps":
        return float(torch.mps.current_allocated_memory()) / (1024.0 * 1024.0)
    if device.type == "cuda":
        return float(torch.cuda.memory_allocated(device)) / (1024.0 * 1024.0)
    return 0.0


def _load_wikitext2_tokens(
    data_dir: Path,
    seq_len: int = 64,
    n_train_seqs: int = 256,
    n_val_seqs: int = 64,
    n_test_seqs: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    cache_dir = data_dir / "pythia_llm"
    cache_dir.mkdir(parents=True, exist_ok=True)
    tok_cache = cache_dir / f"wt2_pythia_seq{seq_len}_tr{n_train_seqs}_va{n_val_seqs}_te{n_test_seqs}.pt"
    if tok_cache.exists():
        d = torch.load(tok_cache, weights_only=True)
        return d["x_tr"], d["y_tr"], d["x_va"], d["y_va"], d["x_te"], d["y_te"]

    urls = {
        "train.txt": "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/train.txt",
        "valid.txt": "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/valid.txt",
        "test.txt": "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/test.txt",
    }
    for fname, url in urls.items():
        fpath = cache_dir / fname
        if not fpath.exists() or fpath.stat().st_size < 10_000:
            try:
                urllib.request.urlretrieve(url, fpath)
            except Exception:
                if fname == "test.txt" and (cache_dir / "valid.txt").exists():
                    vtxt = (cache_dir / "valid.txt").read_text(encoding="utf-8")
                    fpath.write_text(vtxt[len(vtxt) // 2 :], encoding="utf-8")

    tokenizer = AutoTokenizer.from_pretrained("EleutherAI/pythia-14m")

    def _tokenize_split(fname: str, max_seqs: int) -> tuple[torch.Tensor, torch.Tensor]:
        text = (cache_dir / fname).read_text(encoding="utf-8")
        lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("=")]
        joined = "\n".join(lines[: max_seqs * 6])
        ids = tokenizer.encode(joined, add_special_tokens=False)
        need = max_seqs * (seq_len + 1)
        if len(ids) < need:
            joined = "\n".join(lines)
            ids = tokenizer.encode(joined, add_special_tokens=False)
        usable = min(max_seqs, len(ids) // (seq_len + 1))
        arr = torch.tensor(ids[: usable * (seq_len + 1)], dtype=torch.long).view(usable, seq_len + 1)
        return arr[:, :-1].contiguous(), arr[:, 1:].contiguous()

    x_tr, y_tr = _tokenize_split("train.txt", n_train_seqs)
    x_va, y_va = _tokenize_split("valid.txt", n_val_seqs)
    x_te, y_te = _tokenize_split("test.txt", n_test_seqs)
    torch.save({"x_tr": x_tr, "y_tr": y_tr, "x_va": x_va, "y_va": y_va, "x_te": x_te, "y_te": y_te}, tok_cache)
    return x_tr, y_tr, x_va, y_va, x_te, y_te


def _build_pythia_scratch(
    model_name: str,
    *,
    dtype: torch.dtype,
    device: torch.device,
    seed: int = 0,
) -> GPTNeoXForCausalLM:
    _set_seed(seed)
    spec = PYTHIA_CONFIGS[model_name]
    cfg = GPTNeoXConfig(
        vocab_size=50304,
        hidden_size=spec["hidden_size"],
        num_hidden_layers=spec["num_hidden_layers"],
        num_attention_heads=spec["num_attention_heads"],
        intermediate_size=spec["intermediate_size"],
        hidden_act="gelu",
        rotary_pct=0.25,
        max_position_embeddings=2048,
        tie_word_embeddings=False,
        use_parallel_residual=True,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        attn_implementation="eager",
    )
    model = GPTNeoXForCausalLM(cfg).to(dtype=dtype)
    return model.to(device=device)


def _load_pythia_pretrained(
    repo_id: str,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> GPTNeoXForCausalLM:
    model = GPTNeoXForCausalLM.from_pretrained(
        repo_id,
        dtype=dtype,
        attn_implementation="sdpa",
    )
    return model.to(device=device)


def _measure_llm_mem(
    model: nn.Module,
    *,
    kind: str,
    opt_bp: torch.optim.Optimizer | None,
    opt_ap: SRULPOptimizer | None,
    saved_act_bytes: int,
) -> dict[str, Any]:
    mb = 1024.0 * 1024.0
    total_params = sum(int(p.numel()) for p in model.parameters())
    param_bytes = sum(int(p.numel()) * int(p.element_size()) for p in model.parameters())
    buf_bytes = sum(int(b.numel()) * int(b.element_size()) for b in model.buffers())
    scale_bytes = opt_ap.scale_memory_bytes() if opt_ap is not None else 0
    weight_bytes = param_bytes + max(buf_bytes - scale_bytes, 0)

    if kind == "bp" and opt_bp is not None:
        opt_state_bytes = sum(
            int(v.numel()) * int(v.element_size())
            for st in opt_bp.state.values()
            for v in st.values()
            if isinstance(v, torch.Tensor)
        )
        grad_bytes = sum(
            int(p.grad.numel()) * int(p.grad.element_size())
            for p in model.parameters()
            if p.grad is not None
        )
        act_bytes = int(saved_act_bytes)
        extra_state_bytes = -1
    else:
        assert opt_ap is not None
        opt_state_bytes = opt_ap.extra_state_memory_bytes() + opt_ap.feedback_memory_bytes()
        grad_bytes = 0
        act_bytes = int(opt_ap.last_physical_cache_bytes)
        extra_state_bytes = int(opt_ap.extra_state_memory_bytes())

    total_bytes = weight_bytes + scale_bytes + opt_state_bytes + grad_bytes + act_bytes
    return {
        "total_params": total_params,
        "weight_mb": round(weight_bytes / mb, 4),
        "scale_meta_kb": round(scale_bytes / 1024.0, 2),
        "opt_state_mb": round(opt_state_bytes / mb, 4),
        "grad_mb": round(grad_bytes / mb, 4),
        "act_mb": round(act_bytes / mb, 4),
        "total_train_mb": round(total_bytes / mb, 4),
        "extra_state_bytes": extra_state_bytes,
    }


@torch.no_grad()
def _eval_lm(
    model: nn.Module,
    x_va: torch.Tensor,
    y_va: torch.Tensor,
    batch_size: int = 8,
) -> tuple[float, float, float]:
    was_train = model.training
    model.eval()
    vocab = 50304
    loss_sum = 0.0
    correct = 0
    count = 0
    for s in range(0, int(x_va.shape[0]), batch_size):
        xb = x_va[s : s + batch_size]
        yb = y_va[s : s + batch_size]
        logits = model(xb, use_cache=False).logits.float()
        loss_sum += float(
            F.cross_entropy(logits.reshape(-1, vocab), yb.reshape(-1), reduction="sum").item()
        )
        correct += int((logits.argmax(dim=-1) == yb).sum().item())
        count += int(yb.numel())
    if was_train:
        model.train()
    mean_loss = loss_sum / max(count, 1)
    ppl = math.exp(min(mean_loss, 20.0))
    acc = 100.0 * correct / max(count, 1)
    return mean_loss, ppl, acc


def _make_trial(
    build_fn,
    *,
    kind: str,
    prec: str,
    lr: float,
    fb_mode: str = "local_jacobian",
    par_mode: str = "none",
    opt_kwargs: dict[str, Any] | None = None,
    device: torch.device,
) -> tuple[nn.Module, torch.optim.Optimizer | None, SRULPOptimizer | None]:
    model_dt = torch.float32 if prec == "fp32" else torch.float16
    model = build_fn(model_dt)
    kb = "auto" if device.type in ("mps", "cuda") else "torch"
    if kind == "bp":
        eps = 1e-8 if prec == "fp32" else 1e-4
        opt_bp = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2, eps=eps)
        return model, opt_bp, None

    kw = dict(opt_kwargs or {})
    wsm = str(kw.get("weight_scale_mode", "static_tensor"))
    scale_mult = float(kw.pop("scale_mult", 4.0 if prec == "fp8" else 2.5))
    ln_bias_comp = bool(kw.pop("ln_bias_compensate", False))
    if prec == "fp8":
        convert_to_fp8(
            model,
            use_fused_forward=False,
            kernel_backend=kb,
            weight_scale_mode=wsm,
            scale_mult=scale_mult,
            ln_bias_compensate=ln_bias_comp,
        )
    act_cache = str(kw.pop("act_cache_mode", "float" if prec == "fp32" else ("fp16" if prec == "fp16" else "fp8")))
    opt_ap = SRULPOptimizer(
        model,
        float_dtype=prec,
        act_cache_mode=act_cache,
        feedback_mode=fb_mode,
        parallel_mode=par_mode,
        lr=lr,
        weight_decay=1e-4,
        kernel_backend=kb,
        ortho_max_dim=512,
        scale_mult=scale_mult,
        bias_w_max=(2.0 if prec == "fp8" else 1.0),
        seed=0,
        **kw,
    )
    return model, None, opt_ap


def _calibrate_lr(
    label: str,
    build_fn,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    *,
    kind: str,
    prec: str,
    candidates: list[float],
    fb_mode: str = "local_jacobian",
    par_mode: str = "none",
    opt_kwargs: dict[str, Any] | None = None,
    device: torch.device,
    batch_size: int = 8,
    n_steps: int = 18,
    x_va: torch.Tensor | None = None,
    y_va: torch.Tensor | None = None,
) -> float:
    vocab = 50304
    best_lr = candidates[0]
    best_loss = float("inf")
    for lr_cand in candidates:
        _release(device)
        model, opt_bp, opt_ap = _make_trial(
            build_fn,
            kind=kind,
            prec=prec,
            lr=lr_cand,
            fb_mode=fb_mode,
            par_mode=par_mode,
            opt_kwargs=opt_kwargs,
            device=device,
        )
        try:
            model.train()
            losses: list[float] = []
            for s_i in range(n_steps):
                s0 = (s_i * batch_size) % int(x_tr.shape[0])
                xb = x_tr[s0 : s0 + batch_size]
                yb = y_tr[s0 : s0 + batch_size]
                if kind == "bp":
                    assert opt_bp is not None
                    opt_bp.zero_grad(set_to_none=True)
                    lg = model(xb, use_cache=False).logits
                    lv = F.cross_entropy(lg.reshape(-1, vocab).float(), yb.reshape(-1))
                    lv.backward()
                    opt_bp.step()
                    loss_val = float(lv.item())
                else:
                    assert opt_ap is not None
                    lg = opt_ap.forward_step(xb, yb)
                    loss_val = float(F.cross_entropy(lg.reshape(-1, vocab).float(), yb.reshape(-1)).item())
                losses.append(loss_val)
            if x_va is not None and y_va is not None:
                score, _, _ = _eval_lm(model, x_va, y_va, batch_size=batch_size)
            else:
                score = float(np.mean(losses[-4:]))
            if math.isfinite(score) and score < best_loss:
                best_loss = score
                best_lr = lr_cand
        except Exception:
            pass
        finally:
            if opt_ap is not None:
                opt_ap.remove_hooks()
            del model, opt_bp, opt_ap
            _release(device)
    print(f"    [Calibrate {label:22s}] candidates={candidates} -> chosen lr={best_lr} (score={best_loss:.4f})")
    return best_lr


def _run_lm_experiment(
    name: str,
    build_fn,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_va: torch.Tensor,
    device: torch.device,
    *,
    kind: str,
    prec: str,
    lr: float,
    fb_mode: str = "local_jacobian",
    par_mode: str = "none",
    opt_kwargs: dict[str, Any] | None = None,
    epochs: int = 5,
    batch_size: int = 8,
    min_lr_ratio: float = 0.15,
    x_te: torch.Tensor | None = None,
    y_te: torch.Tensor | None = None,
) -> dict[str, Any]:
    vocab = 50304
    _release(device)
    baseline_alloc = (
        int(torch.mps.current_allocated_memory())
        if device.type == "mps"
        else (int(torch.cuda.memory_allocated(device)) if device.type == "cuda" else 0)
    )
    baseline_mps = baseline_alloc / (1024.0 * 1024.0)

    # Warmup & live intra-step memory measurement
    model, opt_bp, opt_ap = _make_trial(
        build_fn,
        kind=kind,
        prec=prec,
        lr=lr,
        fb_mode=fb_mode,
        par_mode=par_mode,
        opt_kwargs=opt_kwargs,
        device=device,
    )
    model.train()
    xb0 = x_tr[:batch_size]
    yb0 = y_tr[:batch_size]
    with IntraStepMPSPeakHook(model, device, baseline_alloc_bytes=baseline_alloc) as pk_probe:
        if kind == "bp":
            assert opt_bp is not None
            opt_bp.zero_grad(set_to_none=True)
            with SavedActivationCounter(model) as act_ctr:
                lg0 = model(xb0, use_cache=False).logits
                l0 = F.cross_entropy(lg0.reshape(-1, vocab).float(), yb0.reshape(-1))
                pk_probe.sample("after_fwd")
            saved_b = act_ctr.total_bytes
            l0.backward()
            pk_probe.sample("after_bwd")
            opt_bp.step()
            pk_probe.sample("after_opt")
            mem = _measure_llm_mem(model, kind="bp", opt_bp=opt_bp, opt_ap=None, saved_act_bytes=saved_b)
            del lg0, l0, act_ctr
        else:
            assert opt_ap is not None
            lg0 = opt_ap.forward_step(xb0, yb0)
            pk_probe.sample("after_ap")
            mem = _measure_llm_mem(model, kind="ap", opt_bp=None, opt_ap=opt_ap, saved_act_bytes=0)
            opt_ap.remove_hooks()
            del lg0
    _sync(device)
    peak_mps_delta = max(0.0, pk_probe.peak_alloc_delta_bytes / (1024.0 * 1024.0), _mps_mem_mb(device) - baseline_mps)
    del model, opt_bp, opt_ap
    _release(device)

    # Fresh clean training run
    baseline_mps = _mps_mem_mb(device)
    model, opt_bp, opt_ap = _make_trial(
        build_fn,
        kind=kind,
        prec=prec,
        lr=lr,
        fb_mode=fb_mode,
        par_mode=par_mode,
        opt_kwargs=opt_kwargs,
        device=device,
    )
    init_loss, init_ppl, init_acc = _eval_lm(model, x_va, y_va, batch_size=batch_size)

    n_tr = int(x_tr.shape[0])
    tok_per_ep = int(x_tr.numel())
    step_ms_list: list[float] = []
    train_loss_hist: list[float] = []
    val_loss_hist: list[float] = []
    val_ppl_hist: list[float] = []
    val_acc_hist: list[float] = []
    te_loss, te_ppl, te_acc = init_loss, init_ppl, init_acc

    try:
        for ep in range(epochs):
            cos_scale = min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * ep / epochs))
            if opt_ap is not None:
                opt_ap.param_groups[0]["lr"] = lr * cos_scale
            elif opt_bp is not None:
                opt_bp.param_groups[0]["lr"] = lr * cos_scale

            g_cpu = torch.Generator(device="cpu").manual_seed(100 + ep)
            perm = torch.randperm(n_tr, generator=g_cpu).to(device)
            model.train()
            ep_loss_sum = 0.0
            n_batches = 0

            _sync(device)
            t0 = time.perf_counter()
            for s in range(0, n_tr, batch_size):
                idx = perm[s : s + batch_size]
                xb = x_tr[idx]
                yb = y_tr[idx]
                if kind == "bp":
                    assert opt_bp is not None
                    opt_bp.zero_grad(set_to_none=True)
                    lg = model(xb, use_cache=False).logits
                    lv = F.cross_entropy(lg.reshape(-1, vocab).float(), yb.reshape(-1))
                    lv.backward()
                    opt_bp.step()
                    ep_loss_sum += float(lv.item())
                else:
                    assert opt_ap is not None
                    lg = opt_ap.forward_step(xb, yb)
                    with torch.no_grad():
                        ep_loss_sum += float(
                            F.cross_entropy(lg.detach().reshape(-1, vocab).float(), yb.reshape(-1)).item()
                        )
                n_batches += 1
                peak_mps_delta = max(peak_mps_delta, _mps_mem_mb(device) - baseline_mps)
            _sync(device)
            ep_sec = time.perf_counter() - t0
            step_ms_list.append((ep_sec * 1000.0) / max(n_batches, 1))
            train_loss_hist.append(round(ep_loss_sum / max(n_batches, 1), 4))

            v_loss, v_ppl, v_acc = _eval_lm(model, x_va, y_va, batch_size=batch_size)
            val_loss_hist.append(round(v_loss, 4))
            val_ppl_hist.append(round(v_ppl, 2))
            val_acc_hist.append(round(v_acc, 2))
        if x_te is not None and y_te is not None:
            te_loss, te_ppl, te_acc = _eval_lm(model, x_te, y_te, batch_size=batch_size)
    finally:
        if opt_ap is not None:
            opt_ap.remove_hooks()
        del model, opt_bp, opt_ap
        _release(device)

    ms_step = float(np.mean(step_ms_list))
    tok_sec = (batch_size * int(x_tr.shape[1])) / (ms_step / 1000.0)
    mem["mps_peak_delta_mb"] = round(peak_mps_delta, 2)
    out_d = {
        "name": name,
        "kind": kind,
        "prec": prec,
        "feedback_mode": fb_mode,
        "parallel_mode": par_mode,
        "lr": lr,
        "init_val_loss": round(init_loss, 4),
        "init_val_ppl": round(init_ppl, 2),
        "best_val_loss": min(val_loss_hist),
        "final_val_loss": val_loss_hist[-1],
        "best_val_ppl": min(val_ppl_hist),
        "final_val_ppl": val_ppl_hist[-1],
        "best_val_acc": max(val_acc_hist),
        "final_val_acc": val_acc_hist[-1],
        "train_loss_history": train_loss_hist,
        "val_loss_history": val_loss_hist,
        "val_ppl_history": val_ppl_hist,
        "val_acc_history": val_acc_hist,
        "ms_per_step": round(ms_step, 2),
        "tokens_per_sec": round(tok_sec, 1),
        "memory": mem,
    }
    if x_te is not None and y_te is not None:
        out_d["final_test_loss"] = round(te_loss, 4)
        out_d["final_test_ppl"] = round(te_ppl, 2)
        out_d["final_test_acc"] = round(te_acc, 2)
    return out_d


def run_suite1_scratch(
    device: torch.device,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_va: torch.Tensor,
    x_te: torch.Tensor | None = None,
    y_te: torch.Tensor | None = None,
) -> dict[str, Any]:
    print("\n=== Suite 1: Scratch Training — Pythia-14M (14.07M params, V=50,304) ===")
    build_fn = lambda dt: _build_pythia_scratch("pythia-14m", dtype=dt, device=device, seed=0)

    cal: dict[str, float] = {
        "bp_fp32": _calibrate_lr("bp_fp32", build_fn, x_tr, y_tr, kind="bp", prec="fp32", candidates=[6e-4, 1.5e-3, 3e-3], device=device),
        "bp_fp16": _calibrate_lr("bp_fp16", build_fn, x_tr, y_tr, kind="bp", prec="fp16", candidates=[6e-4, 1.5e-3, 3e-3], device=device),
        "sr_e2e_fp32": _calibrate_lr("sr_e2e_fp32", build_fn, x_tr, y_tr, kind="ap", prec="fp32", candidates=[0.08, 0.16, 0.32], fb_mode="local_jacobian", device=device),
        "sr_e2e_fp16": _calibrate_lr("sr_e2e_fp16", build_fn, x_tr, y_tr, kind="ap", prec="fp16", candidates=[0.08, 0.16, 0.32], fb_mode="local_jacobian", device=device),
        "sr_e2e_fp8": _calibrate_lr("sr_e2e_fp8", build_fn, x_tr, y_tr, kind="ap", prec="fp8", candidates=[0.08, 0.16, 0.32], fb_mode="local_jacobian", device=device),
        "sr_ndfa_fp16": _calibrate_lr("sr_ndfa_fp16", build_fn, x_tr, y_tr, kind="ap", prec="fp16", candidates=[0.08, 0.16, 0.32], fb_mode="ndfa", opt_kwargs={"ndfa_rank": 64, "ndfa_subspace_dim": 256}, device=device),
        "sr_ndfa_fp8": _calibrate_lr("sr_ndfa_fp8", build_fn, x_tr, y_tr, kind="ap", prec="fp8", candidates=[0.08, 0.16, 0.32], fb_mode="ndfa", opt_kwargs={"ndfa_rank": 64, "ndfa_subspace_dim": 256}, device=device),
        "sr_sdfa_fp16": _calibrate_lr("sr_sdfa_fp16", build_fn, x_tr, y_tr, kind="ap", prec="fp16", candidates=[0.08, 0.20, 0.40], fb_mode="stateless_sign_dfa", device=device),
        "sr_sdfa_fp8": _calibrate_lr("sr_sdfa_fp8", build_fn, x_tr, y_tr, kind="ap", prec="fp8", candidates=[0.08, 0.20, 0.40], fb_mode="stateless_sign_dfa", device=device),
    }
    s1_total_steps = 5 * max(int(x_tr.shape[0]) // 8, 1)

    specs: list[tuple[str, str, str, str, str, str, dict[str, Any]]] = [
        ("bp_adamw_fp32", "bp", "fp32", "bp", "none", "bp_fp32", {}),
        ("bp_adamw_fp16", "bp", "fp16", "bp", "none", "bp_fp16", {}),
        ("sr_ulp_e2e_fp32", "ap", "fp32", "local_jacobian", "none", "sr_e2e_fp32", {}),
        ("sr_ulp_e2e_fp16", "ap", "fp16", "local_jacobian", "none", "sr_e2e_fp16", {}),
        ("sr_ulp_e2e_fp8_static", "ap", "fp8", "local_jacobian", "none", "sr_e2e_fp8", {"weight_scale_mode": "static_tensor"}),
        ("sr_ulp_e2e_fp8_row_e8m0", "ap", "fp8", "local_jacobian", "none", "sr_e2e_fp8", {"weight_scale_mode": "row_e8m0", "rescale_interval": 25}),
        ("sr_ulp_delayed_fp16", "ap", "fp16", "local_jacobian", "delayed_pipeline", "sr_e2e_fp16", {"pipeline_chunks": 2}),
        ("sr_ulp_delayed_fp8", "ap", "fp8", "local_jacobian", "delayed_pipeline", "sr_e2e_fp8", {"pipeline_chunks": 2}),
        ("sr_ulp_block_local_fp16", "ap", "fp16", "local_jacobian", "block_local", "sr_e2e_fp16", {}),
        ("sr_ulp_block_local_fp8", "ap", "fp8", "local_jacobian", "block_local", "sr_e2e_fp8", {}),
        ("sr_ulp_streaming_fp16", "ap", "fp16", "local_jacobian", "streaming_block_local", "sr_e2e_fp16", {}),
        ("sr_ulp_streaming_fp8", "ap", "fp8", "local_jacobian", "streaming_block_local", "sr_e2e_fp8", {}),
        ("sr_ulp_ndfa_subspace_fp16", "ap", "fp16", "ndfa", "none", "sr_ndfa_fp16", {"ndfa_rank": 64, "ndfa_subspace_dim": 256}),
        ("sr_ulp_ndfa_subspace_fp8", "ap", "fp8", "ndfa", "none", "sr_ndfa_fp8", {"ndfa_rank": 64, "ndfa_subspace_dim": 256}),
        ("sr_ulp_ndfa_shared_fp8", "ap", "fp8", "ndfa_shared", "none", "sr_ndfa_fp8", {"ndfa_rank": 64, "ndfa_subspace_dim": 256}),
        ("sr_ulp_ndfa_rf_fp8", "ap", "fp8", "ndfa_rf", "none", "sr_ndfa_fp8", {"ndfa_rank": 64, "ndfa_subspace_dim": 256}),
        ("sr_ulp_ndfa_streaming_fp8", "ap", "fp8", "ndfa", "streaming_block_local", "sr_ndfa_fp8", {"ndfa_rank": 64, "ndfa_subspace_dim": 256}),
        ("sr_ulp_sdfa_ortho_fp16", "ap", "fp16", "stateless_sign_dfa", "none", "sr_sdfa_fp16", {"ortho_mode": True}),
        ("sr_ulp_sdfa_ortho_fp8", "ap", "fp8", "stateless_sign_dfa", "none", "sr_sdfa_fp8", {"ortho_mode": True}),
        ("sr_ulp_sdfa_raw_fp16", "ap", "fp16", "stateless_sign_dfa", "none", "sr_sdfa_fp16", {"ortho_mode": False}),
        (
            "sr_ulp_4pillar_fp8",
            "ap",
            "fp8",
            "local_jacobian",
            "none",
            "sr_e2e_fp8",
            {
                "weight_scale_mode": "row_e8m0",
                "act_quant_mode": "sr_ulp",
                "act_scale_mode": "dynamic_pot",
                "gate_pack_mode": "bit1",
                "dedup_act_cache": True,
                "rescale_interval": 25,
            },
        ),
        (
            "sr_ulp_step_eff_fp8_anneal",
            "ap",
            "fp8",
            "local_jacobian",
            "none",
            "sr_e2e_fp8",
            {
                "weight_scale_mode": "row_e8m0",
                "act_quant_mode": "sr_ulp",
                "act_scale_mode": "dynamic_pot",
                "gate_mode": "auto",
                "gate_pack_mode": "bit2",
                "dedup_act_cache": True,
                "rescale_interval": 25,
                "wmax_schedule": "cosine",
                "wmax_mult_init": 1.2,
                "wmax_mult_final": 2.8,
                "step_cap_init": 0.060,
                "step_cap_final": 0.005,
                "tau_init": 0.85,
                "tau_final": 1.0,
                "scale_mult": 2.8,
                "anneal_steps": s1_total_steps,
                "train_layernorm": True,
                "ns_steps": 3,
                "boundary_rms_div_init": 2.35,
                "boundary_rms_div_final": 4.40,
                "head_refine_steps": 2,
                "dfa_skip_alpha": 0.25,
            },
        ),
        ("sr_ulp_picard_fp8", "ap", "fp8", "local_jacobian", "none", "sr_e2e_fp8", {"depth_forward_mode": "picard", "picard_steps": 2}),
    ]

    runs: dict[str, Any] = {}
    for name, kind, prec, fb_mode, par_mode, cal_key, kw in specs:
        res = _run_lm_experiment(
            name,
            build_fn,
            x_tr,
            y_tr,
            x_va,
            y_va,
            device,
            kind=kind,
            prec=prec,
            lr=cal[cal_key],
            fb_mode=fb_mode,
            par_mode=par_mode,
            opt_kwargs=kw,
            epochs=5,
            batch_size=8,
            x_te=x_te,
            y_te=y_te,
        )
        runs[name] = res
        m = res["memory"]
        print(
            f"  [Scratch] {name:26s} | loss: {res['init_val_loss']:.2f}->{res['best_val_loss']:.2f} "
            f"| PPL: {res['init_val_ppl']:.0f}->{res['best_val_ppl']:.1f} "
            f"| {res['ms_per_step']:6.1f} ms/st | RAM: {m['total_train_mb']:6.2f} MB "
            f"(act={m['act_mb']:.2f}, opt={m['opt_state_mb']:.2f}, extra={m['extra_state_bytes']})"
        )
    return {"calibrated_lrs": cal, "runs": runs}


def run_suite2_pretrained(
    device: torch.device,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_va: torch.Tensor,
    x_te: torch.Tensor | None = None,
    y_te: torch.Tensor | None = None,
) -> dict[str, Any]:
    print("\n=== Suite 2: Pretrained Checkpoints (EleutherAI/pythia-14m & EleutherAI/pythia-70m) ===")
    out: dict[str, Any] = {}

    for repo_id, n_tr_use, epochs in [
        ("EleutherAI/pythia-14m", 256, 3),
        ("EleutherAI/pythia-70m", 128, 3),
    ]:
        print(f"\n  --- Pretrained {repo_id} ---")
        x_t = x_tr[:n_tr_use]
        y_t = y_tr[:n_tr_use]
        zeroshot: dict[str, Any] = {}
        for z_tag, dt, fp8_wsm, ln_comp in [
            ("fp32", torch.float32, None, False),
            ("fp16", torch.float16, None, False),
            ("fp8_static", torch.float16, "static_tensor", False),
            ("fp8_row_e8m0", torch.float16, "row_e8m0", False),
            ("fp8_row_e8m0_ln_comp", torch.float16, "row_e8m0", True),
        ]:
            _release(device)
            m = _load_pythia_pretrained(repo_id, dtype=dt, device=device)
            if fp8_wsm is not None:
                convert_to_fp8(
                    m,
                    weight_scale_mode=fp8_wsm,
                    scale_mult=2.5,
                    ln_bias_compensate=ln_comp,
                    inplace=True,
                )
            zl, zp, za = _eval_lm(m, x_va, y_va, batch_size=8)
            zeroshot[z_tag] = {"val_loss": round(zl, 4), "val_ppl": round(zp, 2), "val_acc": round(za, 2)}
            print(f"    [ZeroShot {z_tag:14s}] loss={zl:.4f} ppl={zp:.2f} acc={za:.2f}%")
            del m
            _release(device)

        build_fn = lambda dt, _rid=repo_id: _load_pythia_pretrained(_rid, dtype=dt, device=device)
        cal = {
            "bp_fp32": _calibrate_lr(f"{repo_id}_bp32", build_fn, x_t, y_t, kind="bp", prec="fp32", candidates=[1e-5, 3e-5, 1e-4], device=device, n_steps=16, x_va=x_va, y_va=y_va),
            "bp_fp16": _calibrate_lr(f"{repo_id}_bp16", build_fn, x_t, y_t, kind="bp", prec="fp16", candidates=[1e-5, 3e-5, 1e-4], device=device, n_steps=16, x_va=x_va, y_va=y_va),
            "sr_e2e_fp16": _calibrate_lr(f"{repo_id}_sr16", build_fn, x_t, y_t, kind="ap", prec="fp16", candidates=[0.0008, 0.0015, 0.003], fb_mode="local_jacobian", device=device, n_steps=16, x_va=x_va, y_va=y_va),
            "sr_e2e_fp8_e8m0": _calibrate_lr(f"{repo_id}_sr8", build_fn, x_t, y_t, kind="ap", prec="fp8", candidates=[0.0008, 0.0015, 0.003], fb_mode="local_jacobian", opt_kwargs={"weight_scale_mode": "row_e8m0", "act_scale_mode": "dynamic_pot", "rescale_interval": 25, "scale_mult": 2.5}, device=device, n_steps=16, x_va=x_va, y_va=y_va),
            "sr_stream_fp16": _calibrate_lr(f"{repo_id}_str16", build_fn, x_t, y_t, kind="ap", prec="fp16", candidates=[0.0003, 0.0008, 0.002], fb_mode="local_jacobian", par_mode="streaming_block_local", device=device, n_steps=16, x_va=x_va, y_va=y_va),
            "sr_stream_fp8_e8m0": _calibrate_lr(f"{repo_id}_str8", build_fn, x_t, y_t, kind="ap", prec="fp8", candidates=[0.0003, 0.0008, 0.002], fb_mode="local_jacobian", par_mode="streaming_block_local", opt_kwargs={"weight_scale_mode": "row_e8m0", "act_scale_mode": "dynamic_pot", "rescale_interval": 25, "scale_mult": 2.5}, device=device, n_steps=16, x_va=x_va, y_va=y_va),
            "sr_ndfa_fp8_e8m0": _calibrate_lr(f"{repo_id}_ndfa8", build_fn, x_t, y_t, kind="ap", prec="fp8", candidates=[0.0003, 0.0008, 0.002], fb_mode="ndfa", opt_kwargs={"weight_scale_mode": "row_e8m0", "act_scale_mode": "dynamic_pot", "ndfa_rank": 64, "ndfa_subspace_dim": 256, "rescale_interval": 25, "scale_mult": 2.5}, device=device, n_steps=16, x_va=x_va, y_va=y_va),
            "sr_sdfa_fp16": _calibrate_lr(f"{repo_id}_sdfa16", build_fn, x_t, y_t, kind="ap", prec="fp16", candidates=[0.0003, 0.0008, 0.002], fb_mode="stateless_sign_dfa", opt_kwargs={"ortho_mode": True}, device=device, n_steps=16, x_va=x_va, y_va=y_va),
        }

        ft_specs = [
            ("bp_adamw_fp32", "bp", "fp32", "bp", "none", "bp_fp32", {}),
            ("bp_adamw_fp16", "bp", "fp16", "bp", "none", "bp_fp16", {}),
            ("sr_ulp_e2e_fp16", "ap", "fp16", "local_jacobian", "none", "sr_e2e_fp16", {}),
            ("sr_ulp_e2e_fp8_row_e8m0", "ap", "fp8", "local_jacobian", "none", "sr_e2e_fp8_e8m0", {"weight_scale_mode": "row_e8m0", "act_scale_mode": "dynamic_pot", "rescale_interval": 25, "scale_mult": 2.5}),
            ("sr_ulp_4pillar_fp8", "ap", "fp8", "local_jacobian", "none", "sr_e2e_fp8_e8m0", {"weight_scale_mode": "row_e8m0", "act_quant_mode": "sr_ulp", "act_scale_mode": "dynamic_pot", "gate_pack_mode": "bit1", "dedup_act_cache": True, "rescale_interval": 25, "scale_mult": 2.5}),
            ("sr_ulp_streaming_fp16", "ap", "fp16", "local_jacobian", "streaming_block_local", "sr_stream_fp16", {}),
            ("sr_ulp_streaming_fp8_row_e8m0", "ap", "fp8", "local_jacobian", "streaming_block_local", "sr_stream_fp8_e8m0", {"weight_scale_mode": "row_e8m0", "act_scale_mode": "dynamic_pot", "rescale_interval": 25, "scale_mult": 2.5}),
            ("sr_ulp_ndfa_subspace_fp8_e8m0", "ap", "fp8", "ndfa", "none", "sr_ndfa_fp8_e8m0", {"weight_scale_mode": "row_e8m0", "act_scale_mode": "dynamic_pot", "ndfa_rank": 64, "ndfa_subspace_dim": 256, "rescale_interval": 25, "scale_mult": 2.5}),
            ("sr_ulp_sdfa_fp16", "ap", "fp16", "stateless_sign_dfa", "none", "sr_sdfa_fp16", {"ortho_mode": True}),
        ]

        ft_runs: dict[str, Any] = {}
        for name, kind, prec, fb_mode, par_mode, cal_key, kw in ft_specs:
            res = _run_lm_experiment(
                name,
                build_fn,
                x_t,
                y_t,
                x_va,
                y_va,
                device,
                kind=kind,
                prec=prec,
                lr=cal[cal_key],
                fb_mode=fb_mode,
                par_mode=par_mode,
                opt_kwargs=kw,
                epochs=epochs,
                batch_size=8,
                x_te=x_te,
                y_te=y_te,
            )
            ft_runs[name] = res
            m = res["memory"]
            print(
                f"    [FT {repo_id.split('/')[-1]}] {name:30s} | PPL: {res['init_val_ppl']:.2f}->{res['best_val_ppl']:.2f} "
                f"| {res['ms_per_step']:6.1f} ms/st | RAM: {m['total_train_mb']:6.2f} MB (extra={m['extra_state_bytes']})"
            )

        out[repo_id] = {"zeroshot_eval": zeroshot, "calibrated_lrs": cal, "finetune_runs": ft_runs}
    return out


def run_suite3_scaling(
    device: torch.device,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
) -> dict[str, Any]:
    print("\n=== Suite 3: Pythia Model Scale Sweep (14M -> 410M, B=4, T=64) ===")
    vocab = 50304
    batch_size = 4
    xb_s = x_tr[:batch_size]
    yb_s = y_tr[:batch_size]
    methods = [
        ("bp_adamw_fp32", "bp", "fp32", "bp", "none", 6e-4, {}),
        ("bp_adamw_fp16", "bp", "fp16", "bp", "none", 6e-4, {}),
        ("sr_ulp_e2e_fp16", "ap", "fp16", "local_jacobian", "none", 0.06, {}),
        ("sr_ulp_streaming_fp16", "ap", "fp16", "local_jacobian", "streaming_block_local", 0.06, {}),
        ("sr_ulp_ndfa_subspace_fp8", "ap", "fp8", "ndfa", "none", 0.06, {"ndfa_rank": 64, "ndfa_subspace_dim": 256}),
        ("sr_ulp_streaming_fp8", "ap", "fp8", "local_jacobian", "streaming_block_local", 0.06, {}),
    ]

    sweep: dict[str, Any] = {}
    for model_name in ("pythia-14m", "pythia-31m", "pythia-70m", "pythia-160m", "pythia-410m"):
        row: dict[str, Any] = {}
        print(f"\n  --- Scale: {model_name} ---")
        build_fn = lambda dt, _mn=model_name: _build_pythia_scratch(_mn, dtype=dt, device=device, seed=0)
        for m_name, kind, prec, fb_mode, par_mode, lr, kw in methods:
            _release(device)
            base_alloc = (
                int(torch.mps.current_allocated_memory())
                if device.type == "mps"
                else (int(torch.cuda.memory_allocated(device)) if device.type == "cuda" else 0)
            )
            base_mps = base_alloc / (1024.0 * 1024.0)
            model = None
            opt_bp = None
            opt_ap = None
            try:
                model, opt_bp, opt_ap = _make_trial(
                    build_fn,
                    kind=kind,
                    prec=prec,
                    lr=lr,
                    fb_mode=fb_mode,
                    par_mode=par_mode,
                    opt_kwargs=kw,
                    device=device,
                )
                model.train()
                # Memory probe step with IntraStepMPSPeakHook (prevents freed-tensor 0.0 MB artifact)
                with IntraStepMPSPeakHook(model, device, baseline_alloc_bytes=base_alloc) as pk_sc:
                    if kind == "bp":
                        assert opt_bp is not None
                        opt_bp.zero_grad(set_to_none=True)
                        with SavedActivationCounter(model) as act_ctr:
                            lg0 = model(xb_s, use_cache=False).logits
                            l0 = F.cross_entropy(lg0.reshape(-1, vocab).float(), yb_s.reshape(-1))
                            pk_sc.sample("after_fwd")
                        saved_b = act_ctr.total_bytes
                        l0.backward()
                        pk_sc.sample("after_bwd")
                        opt_bp.step()
                        pk_sc.sample("after_opt")
                        mem = _measure_llm_mem(model, kind="bp", opt_bp=opt_bp, opt_ap=None, saved_act_bytes=saved_b)
                        del lg0, l0, act_ctr
                    else:
                        assert opt_ap is not None
                        lg0 = opt_ap.forward_step(xb_s, yb_s)
                        pk_sc.sample("after_ap")
                        mem = _measure_llm_mem(model, kind="ap", opt_bp=None, opt_ap=opt_ap, saved_act_bytes=0)
                        del lg0

                for _ in range(2):
                    if kind == "bp":
                        assert opt_bp is not None
                        opt_bp.zero_grad(set_to_none=True)
                        F.cross_entropy(model(xb_s, use_cache=False).logits.reshape(-1, vocab).float(), yb_s.reshape(-1)).backward()
                        opt_bp.step()
                    else:
                        assert opt_ap is not None
                        opt_ap.forward_step(xb_s, yb_s)

                _sync(device)
                peak_delta = max(0.0, pk_sc.peak_alloc_delta_bytes / (1024.0 * 1024.0), _mps_mem_mb(device) - base_mps)
                t0 = time.perf_counter()
                n_timed = 8
                for _ in range(n_timed):
                    if kind == "bp":
                        assert opt_bp is not None
                        opt_bp.zero_grad(set_to_none=True)
                        F.cross_entropy(model(xb_s, use_cache=False).logits.reshape(-1, vocab).float(), yb_s.reshape(-1)).backward()
                        opt_bp.step()
                    else:
                        assert opt_ap is not None
                        opt_ap.forward_step(xb_s, yb_s)
                    peak_delta = max(peak_delta, _mps_mem_mb(device) - base_mps)
                _sync(device)
                ms_step = (time.perf_counter() - t0) * 1000.0 / n_timed
                tok_sec = (batch_size * int(xb_s.shape[1])) / (ms_step / 1000.0)
                mem["mps_peak_delta_mb"] = round(peak_delta, 2)
                row[m_name] = {
                    "status": "ok",
                    "ms_per_step": round(ms_step, 2),
                    "tokens_per_sec": round(tok_sec, 1),
                    "memory": mem,
                }
                print(
                    f"    [{model_name:11s}] {m_name:24s} | {ms_step:7.1f} ms/st | {tok_sec:7.1f} tok/s "
                    f"| RAM: {mem['total_train_mb']:7.1f} MB (MPS peak={peak_delta:7.1f} MB)"
                )
            except Exception as exc:
                row[m_name] = {"status": "oom_or_error", "error": str(exc)[:200]}
                print(f"    [{model_name:11s}] {m_name:24s} | ERROR/OOM: {str(exc)[:100]}")
            finally:
                if opt_ap is not None:
                    opt_ap.remove_hooks()
                del model, opt_bp, opt_ap
                _release(device)
        sweep[model_name] = row
    return sweep


def main() -> None:
    parser = argparse.ArgumentParser(description="Pythia GPTNeoXForCausalLM SR-ULP Benchmark")
    parser.add_argument(
        "--suite",
        choices=("all", "scratch", "finetune", "scaling"),
        default="all",
        help="Which benchmark suite(s) to run.",
    )
    args = parser.parse_args()

    device = torch.device(
        "mps"
        if torch.backends.mps.is_available()
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    out_path = root / "results" / "pythia_llm_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    kb = resolve_kernel_backend("auto", device)

    print(f"Running Pythia LLM SR-ULP Benchmark on device={device.type} (backend={kb})")
    x_tr, y_tr, x_va, y_va, x_te, y_te = _load_wikitext2_tokens(
        data_dir, seq_len=64, n_train_seqs=256, n_val_seqs=64, n_test_seqs=64
    )
    x_tr, y_tr, x_va, y_va, x_te, y_te = (
        x_tr.to(device),
        y_tr.to(device),
        x_va.to(device),
        y_va.to(device),
        x_te.to(device),
        y_te.to(device),
    )
    print(f"WikiText-2 tokens loaded: train={tuple(x_tr.shape)}, val={tuple(x_va.shape)}, test={tuple(x_te.shape)}")

    results: dict[str, Any] = {}
    if out_path.exists() and args.suite != "all":
        with open(out_path) as f:
            results = json.load(f)
    prev_elapsed = float(results.get("elapsed_sec", 0.0))
    results["device"] = device.type
    results["kernel_backend"] = kb
    results["seq_len"] = 64
    results["vocab_size"] = 50304

    t_start = time.perf_counter()
    if args.suite in ("all", "scratch"):
        results["suite1_scratch_pythia14m"] = run_suite1_scratch(device, x_tr, y_tr, x_va, y_va, x_te, y_te)
    if args.suite in ("all", "finetune"):
        results["suite2_pretrained_finetune"] = run_suite2_pretrained(device, x_tr, y_tr, x_va, y_va, x_te, y_te)
    if args.suite in ("all", "scaling"):
        results["suite3_model_scaling"] = run_suite3_scaling(device, x_tr, y_tr)

    run_elapsed = time.perf_counter() - t_start
    if args.suite != "all":
        base_elapsed = max(0.0, prev_elapsed - float(results.get(f"{args.suite}_elapsed_sec", 0.0)))
        results[f"{args.suite}_elapsed_sec"] = round(run_elapsed, 2)
        results["elapsed_sec"] = round(base_elapsed + run_elapsed, 2)
    else:
        results["elapsed_sec"] = round(run_elapsed, 2)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved Pythia LLM benchmark results to {out_path} in {results['elapsed_sec']:.1f}s")


if __name__ == "__main__":
    main()
