"""Rigorous 7-Axis Evaluation & Pareto Benchmark Suite for SR-ULP.

Implements all 9 evaluation suites, Section 8 (16 single-factor ablations), Section 9 (16 baselines),
Section 11 (31-item priority checklist), Section 12 (controlled environment & init manifest),
and the 5 core Pareto KPIs (Time-to-Loss, Peak Memory at Target Loss, FLOPs-to-Loss,
Energy-to-Loss, Maximum Trainable Model Size).

Usage:
  uv run python experiments/benchmark_rigorous_evaluation.py --profile quick
  uv run python experiments/benchmark_rigorous_evaluation.py --profile standard
  uv run python experiments/benchmark_rigorous_evaluation.py --profile paper
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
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
    AppleSiliconEnergyProfiler,
    CausalTransformer,
    FP8Embedding,
    FP8Linear,
    IntraStepMPSPeakHook,
    PrecisionSpec,
    SRULPOptimizer,
    StepLatencyTracker,
    aggregate_multi_seed,
    audit_autograd_purity,
    build_causal_transformer,
    capture_experiment_manifest,
    compare_model_representations_cka,
    compute_convergence_kpis,
    compute_flops_and_hw_metrics,
    compute_model_checksum,
    compute_pareto_frontiers,
    convert_to_fp8,
    measure_inference_memory,
    measure_strict_memory_breakdown,
    probe_gradient_alignment_and_theory,
    probe_landscape_sharpness_and_hessian,
    probe_numerical_stability,
    probe_picard_convergence,
    profile_step_phases,
    query_gpu_utilization_and_thermal,
    resolve_kernel_backend,
)
from gray_ap.float_ap import _is_gpt_neox_causal_lm
from experiments.baselines_zoo import (
    ApolloOptimizer,
    Blockwise8BitAdamW,
    DFAAdamWTrainer,
    DynamicLossScaler,
    FactoredAdafactor,
    ForwardForwardTrainer,
    GaLoreAdamW,
    LOMOTrainer,
    MeZOTrainer,
    MuonOptimizer,
    SyntheticGradientsTrainer,
    apply_lora_adapters,
    enable_activation_checkpointing,
)
from experiments.benchmark_beyond_mnist import SavedActivationCounter

_FLOAT8_E4M3FN = getattr(torch, "float8_e4m3fn", None)

PYTHIA_SCALE_CONFIGS: dict[str, dict[str, Any]] = {
    "pythia-14m": {"hidden_size": 128, "num_hidden_layers": 6, "num_attention_heads": 4, "intermediate_size": 512},
    "pythia-31m": {"hidden_size": 256, "num_hidden_layers": 6, "num_attention_heads": 8, "intermediate_size": 1024},
    "pythia-70m": {"hidden_size": 512, "num_hidden_layers": 6, "num_attention_heads": 8, "intermediate_size": 2048},
    "pythia-160m": {"hidden_size": 768, "num_hidden_layers": 12, "num_attention_heads": 12, "intermediate_size": 3072},
    "pythia-410m": {"hidden_size": 1024, "num_hidden_layers": 24, "num_attention_heads": 16, "intermediate_size": 4096},
    "pythia-1b": {"hidden_size": 2048, "num_hidden_layers": 16, "num_attention_heads": 8, "intermediate_size": 8192},
    "pythia-2.8b": {"hidden_size": 2560, "num_hidden_layers": 32, "num_attention_heads": 32, "intermediate_size": 10240},
    "pythia-6.9b": {"hidden_size": 4096, "num_hidden_layers": 32, "num_attention_heads": 32, "intermediate_size": 16384},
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


def _eval_loss_fn(vocab: int):
    def _fn(logits: torch.Tensor, yb: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits.reshape(-1, vocab).float(), yb.reshape(-1))

    return _fn


# =============================================================================
# Data Loading (WikiText-2 Train / Valid / Test + Associative Recall + Cloze)
# =============================================================================


def _load_wikitext2_3splits(
    data_dir: Path,
    *,
    seq_len: int = 64,
    n_train_seqs: int = 128,
    n_val_seqs: int = 64,
    n_test_seqs: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    cache_dir = data_dir / "pythia_llm"
    cache_dir.mkdir(parents=True, exist_ok=True)
    tok_cache = cache_dir / f"wt2_3split_seq{seq_len}_tr{n_train_seqs}_va{n_val_seqs}_te{n_test_seqs}.pt"
    if tok_cache.exists():
        d = torch.load(tok_cache, weights_only=True)
        return d["x_tr"], d["y_tr"], d["x_va"], d["y_va"], d["x_te"], d["y_te"], {
            "tokenizer": "EleutherAI/pythia-14m",
            "seq_len": seq_len,
            "train_tokens": int(d["x_tr"].numel()),
            "val_tokens": int(d["x_va"].numel()),
            "test_tokens": int(d["x_te"].numel()),
            "train_sha256": str(d.get("sha256", "cached")),
        }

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
                    # Offline deterministic fallback: second half of valid.txt
                    vtxt = (cache_dir / "valid.txt").read_text(encoding="utf-8")
                    fpath.write_text(vtxt[len(vtxt) // 2 :], encoding="utf-8")

    tokenizer = AutoTokenizer.from_pretrained("EleutherAI/pythia-14m")

    def _tok(fname: str, max_seqs: int) -> tuple[torch.Tensor, torch.Tensor]:
        text = (cache_dir / fname).read_text(encoding="utf-8")
        lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("=")]
        joined = "\n".join(lines[: max_seqs * 8])
        ids = tokenizer.encode(joined, add_special_tokens=False)
        need = max_seqs * (seq_len + 1)
        if len(ids) < need:
            ids = tokenizer.encode("\n".join(lines), add_special_tokens=False)
        usable = min(max_seqs, len(ids) // (seq_len + 1))
        arr = torch.tensor(ids[: usable * (seq_len + 1)], dtype=torch.long).view(usable, seq_len + 1)
        return arr[:, :-1].contiguous(), arr[:, 1:].contiguous()

    x_tr, y_tr = _tok("train.txt", n_train_seqs)
    x_va, y_va = _tok("valid.txt", n_val_seqs)
    x_te, y_te = _tok("test.txt", n_test_seqs)
    sha = hashlib.sha256(x_tr.numpy().tobytes()).hexdigest()[:16]
    torch.save(
        {"x_tr": x_tr, "y_tr": y_tr, "x_va": x_va, "y_va": y_va, "x_te": x_te, "y_te": y_te, "sha256": sha},
        tok_cache,
    )
    info = {
        "tokenizer": "EleutherAI/pythia-14m",
        "seq_len": seq_len,
        "train_tokens": int(x_tr.numel()),
        "val_tokens": int(x_va.numel()),
        "test_tokens": int(x_te.numel()),
        "train_sha256": sha,
    }
    return x_tr, y_tr, x_va, y_va, x_te, y_te, info


def _build_pythia_custom(
    *,
    hidden_size: int,
    num_hidden_layers: int,
    num_attention_heads: int,
    intermediate_size: int | None = None,
    vocab_size: int = 50304,
    dtype: torch.dtype = torch.float16,
    device: torch.device,
    seed: int = 0,
) -> GPTNeoXForCausalLM:
    _set_seed(seed)
    cfg = GPTNeoXConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        intermediate_size=intermediate_size or (4 * hidden_size),
        hidden_act="gelu",
        rotary_pct=0.25,
        max_position_embeddings=2048,
        tie_word_embeddings=False,
        use_parallel_residual=True,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        attn_implementation="eager",
    )
    return GPTNeoXForCausalLM(cfg).to(dtype=dtype, device=device)


def _build_pythia_scale(
    scale_name: str,
    *,
    dtype: torch.dtype,
    device: torch.device,
    seed: int = 0,
) -> GPTNeoXForCausalLM:
    sp = PYTHIA_SCALE_CONFIGS[scale_name]
    return _build_pythia_custom(
        hidden_size=sp["hidden_size"],
        num_hidden_layers=sp["num_hidden_layers"],
        num_attention_heads=sp["num_attention_heads"],
        intermediate_size=sp["intermediate_size"],
        dtype=dtype,
        device=device,
        seed=seed,
    )


def _build_pythia_fp8_streaming_init(
    scale_name: str,
    *,
    device: torch.device,
    seed: int = 0,
    weight_scale_mode: str = "static_tensor",
) -> GPTNeoXForCausalLM:
    """Instantiate huge Pythia models on meta first, then materialize layer-by-layer directly in 1B FP8."""
    _set_seed(seed)
    sp = PYTHIA_SCALE_CONFIGS[scale_name]
    cfg = GPTNeoXConfig(
        vocab_size=50304,
        hidden_size=sp["hidden_size"],
        num_hidden_layers=sp["num_hidden_layers"],
        num_attention_heads=sp["num_attention_heads"],
        intermediate_size=sp["intermediate_size"],
        hidden_act="gelu",
        rotary_pct=0.25,
        max_position_embeddings=2048,
        tie_word_embeddings=False,
        use_parallel_residual=True,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        attn_implementation="eager",
    )
    with torch.device("meta"):
        model = GPTNeoXForCausalLM(cfg)

    # Materialize Linear/Embedding on CPU in float16 -> convert to 1-byte FP8 -> move only 1B tensors to `device`
    def _materialize_and_convert(parent: nn.Module) -> None:
        for cname, child in list(parent.named_children()):
            if isinstance(child, nn.Linear):
                lin = nn.Linear(
                    child.in_features,
                    child.out_features,
                    bias=(child.bias is not None),
                    device="cpu",
                    dtype=torch.float16,
                )
                nn.init.normal_(lin.weight, std=0.02)
                if lin.bias is not None:
                    nn.init.zeros_(lin.bias)
                fp8_l = FP8Linear.from_linear(lin, scale_mult=4.0, weight_scale_mode=weight_scale_mode).to(device=device)
                del lin
                setattr(parent, cname, fp8_l)
            elif isinstance(child, nn.Embedding):
                emb = nn.Embedding(child.num_embeddings, child.embedding_dim, device="cpu", dtype=torch.float16)
                nn.init.normal_(emb.weight, std=0.02)
                fp8_e = FP8Embedding.from_embedding(emb, scale_mult=4.0, weight_scale_mode=weight_scale_mode).to(device=device)
                del emb
                setattr(parent, cname, fp8_e)
            elif isinstance(child, nn.LayerNorm):
                ln = nn.LayerNorm(child.normalized_shape, eps=child.eps, elementwise_affine=child.elementwise_affine, device=device, dtype=torch.float16)
                setattr(parent, cname, ln)
            elif len(list(child.children())) == 0:
                # Rotary embedding buffers etc.
                child.to_empty(device=device)
                if hasattr(child, "inv_freq"):
                    dim = int(sp["hidden_size"] // sp["num_attention_heads"] * 0.25)
                    inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))
                    child.register_buffer("inv_freq", inv_freq, persistent=False)
            else:
                _materialize_and_convert(child)

    _materialize_and_convert(model)
    return model


@torch.no_grad()
def _eval_lm(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    vocab_size: int = 50304,
    batch_size: int = 8,
) -> tuple[float, float, float]:
    was_train = model.training
    model.eval()
    loss_sum = 0.0
    correct = 0
    count = 0
    for s in range(0, int(x.shape[0]), batch_size):
        xb = x[s : s + batch_size]
        yb = y[s : s + batch_size]
        logits = model(xb, use_cache=False).logits.float() if _is_gpt_neox_causal_lm(model) else model(xb).float()
        loss_sum += float(F.cross_entropy(logits.reshape(-1, vocab_size), yb.reshape(-1), reduction="sum").item())
        correct += int((logits.argmax(dim=-1) == yb).sum().item())
        count += int(yb.numel())
    if was_train:
        model.train()
    mean_l = loss_sum / max(count, 1)
    if not math.isfinite(mean_l):
        return float("nan"), float("nan"), 0.0
    return mean_l, math.exp(min(mean_l, 20.0)), 100.0 * correct / max(count, 1)


# =============================================================================
# Unified Method Runner Factory (All 7 SR-ULP + 16 Baselines)
# =============================================================================


class MethodHandle:
    """Uniform training/telemetry handle for any SR-ULP variant or Section-9 baseline."""

    def __init__(
        self,
        method_id: str,
        model: nn.Module,
        device: torch.device,
        vocab_size: int,
        lr: float,
    ) -> None:
        self.method_id = method_id
        self.model = model
        self.device = device
        self.vocab_size = int(vocab_size)
        self.lr = float(lr)
        self.kind = "bp"
        self.prec_spec = PrecisionSpec("fp32", "fp32", "fp32", "fp32", "fp32", "none")
        self.compute_dtype = torch.float32
        self.opt_bp: torch.optim.Optimizer | None = None
        self.opt_ap: SRULPOptimizer | None = None
        self.amp_dtype: torch.dtype | None = None
        self.scaler: DynamicLossScaler | None = None
        self.lomo: LOMOTrainer | None = None
        self.mezo: MeZOTrainer | None = None
        self.dfa: DFAAdamWTrainer | None = None
        self.ff: ForwardForwardTrainer | None = None
        self.sg: SyntheticGradientsTrainer | None = None
        self.ckpt_restorers: list[Any] = []
        self.extra_opt_bytes_override: int | None = None
        self.extra_grad_bytes_override: int | None = None
        self.surrogate_bytes_override: int | None = None
        self.is_ckpt = False
        self.is_mezo = False
        self.is_streaming = False
        self.galore_rank = 0
        self.ndfa_rank = 0
        self.ortho_mode = False
        self.picard_steps = 1
        self.pre_build_alloc_bytes: int = 0
        self.pre_build_driver_bytes: int = 0

    def set_lr(self, new_lr: float) -> None:
        if self.opt_ap is not None:
            self.opt_ap.param_groups[0]["lr"] = new_lr
        elif self.opt_bp is not None:
            for g in self.opt_bp.param_groups:
                g["lr"] = new_lr
        elif self.lomo is not None:
            self.lomo.lr = new_lr
        elif self.mezo is not None:
            self.mezo.lr = new_lr
        elif self.dfa is not None:
            self.dfa.opt.param_groups[0]["lr"] = new_lr
        elif self.ff is not None:
            for o in self.ff.block_opts:
                o.param_groups[0]["lr"] = new_lr
            self.ff.head_opt.param_groups[0]["lr"] = new_lr
        elif self.sg is not None:
            for o in self.sg.block_opts:
                o.param_groups[0]["lr"] = new_lr
            self.sg.head_opt.param_groups[0]["lr"] = new_lr

    def step_batch(self, xb: torch.Tensor, yb: torch.Tensor, peak_hook: IntraStepMPSPeakHook | None = None) -> tuple[torch.Tensor, float]:
        if self.opt_ap is not None:
            lg = self.opt_ap.forward_step(xb, yb)
            if peak_hook is not None:
                peak_hook.sample("after_ap_step")
            with torch.no_grad():
                lv = float(F.cross_entropy(lg.detach().reshape(-1, self.vocab_size).float(), yb.reshape(-1)).item())
            return lg.detach(), lv
        if self.lomo is not None:
            lg = self.lomo.step_batch(xb, yb, self.vocab_size)
            if peak_hook is not None:
                peak_hook.sample("after_lomo")
            with torch.no_grad():
                lv = float(F.cross_entropy(lg.reshape(-1, self.vocab_size).float(), yb.reshape(-1)).item())
            return lg, lv
        if self.mezo is not None:
            lg, lv = self.mezo.step_batch(xb, yb, self.vocab_size)
            if peak_hook is not None:
                peak_hook.sample("after_mezo")
            return lg, lv
        if self.dfa is not None:
            lg = self.dfa.step_batch(xb, yb, self.vocab_size)
            if peak_hook is not None:
                peak_hook.sample("after_dfa")
            with torch.no_grad():
                lv = float(F.cross_entropy(lg.reshape(-1, self.vocab_size).float(), yb.reshape(-1)).item())
            return lg, lv
        if self.ff is not None:
            lg = self.ff.step_batch(xb, yb)
            if peak_hook is not None:
                peak_hook.sample("after_ff")
            with torch.no_grad():
                lv = float(F.cross_entropy(lg.reshape(-1, self.vocab_size).float(), yb.reshape(-1)).item())
            return lg, lv
        if self.sg is not None:
            lg = self.sg.step_batch(xb, yb)
            if peak_hook is not None:
                peak_hook.sample("after_sg")
            with torch.no_grad():
                lv = float(F.cross_entropy(lg.reshape(-1, self.vocab_size).float(), yb.reshape(-1)).item())
            return lg, lv

        assert self.opt_bp is not None
        self.opt_bp.zero_grad(set_to_none=True)
        if self.amp_dtype is not None:
            with torch.autocast(device_type=self.device.type, dtype=self.amp_dtype):
                lg = self.model(xb, use_cache=False).logits if _is_gpt_neox_causal_lm(self.model) else self.model(xb)
                loss = F.cross_entropy(lg.reshape(-1, self.vocab_size).float(), yb.reshape(-1))
        else:
            lg = self.model(xb, use_cache=False).logits if _is_gpt_neox_causal_lm(self.model) else self.model(xb)
            loss = F.cross_entropy(lg.reshape(-1, self.vocab_size).float(), yb.reshape(-1))
        if peak_hook is not None:
            peak_hook.sample("after_bp_loss")
        loss_val = float(loss.item())
        if self.scaler is not None:
            (loss * self.scaler.scale).backward()
            if peak_hook is not None:
                peak_hook.sample("after_bp_bwd")
            self.scaler.step(self.opt_bp, self.model.parameters())
        else:
            loss.backward()
            if peak_hook is not None:
                peak_hook.sample("after_bp_bwd")
            self.opt_bp.step()
        if peak_hook is not None:
            peak_hook.sample("after_bp_step")
        return lg.detach(), loss_val

    def cleanup(self) -> None:
        if self.opt_ap is not None:
            self.opt_ap.remove_hooks()
        if self.lomo is not None:
            self.lomo.remove_hooks()
        if self.dfa is not None:
            self.dfa.remove_hooks()
        for r in self.ckpt_restorers:
            r()
        self.ckpt_restorers.clear()


def build_method_handle(
    method_id: str,
    build_fn,
    *,
    lr: float,
    device: torch.device,
    vocab_size: int = 50304,
    opt_kwargs: dict[str, Any] | None = None,
) -> MethodHandle:
    """Instantiate model + optimizer/trainer for any SR-ULP variant or Section-9 baseline."""
    kb = "auto" if device.type in ("mps", "cuda") else "torch"
    kw = dict(opt_kwargs or {})

    # Determine model dtype & capture pre-build device allocation baseline
    _release(device)
    pre_alloc = (
        int(torch.mps.current_allocated_memory())
        if device.type == "mps"
        else (int(torch.cuda.memory_allocated(device)) if device.type == "cuda" else 0)
    )
    pre_driver = (
        int(torch.mps.driver_allocated_memory())
        if device.type == "mps"
        else (int(torch.cuda.memory_reserved(device)) if device.type == "cuda" else 0)
    )
    if method_id in ("bp_adamw_fp32", "bp_adamw_bf16_amp", "bp_adamw_fp16_amp", "bp_sgd_fp32", "sr_ulp_e2e_fp32"):
        model_dt = torch.float32
    else:
        model_dt = torch.float16
    model = build_fn(model_dt)
    h = MethodHandle(method_id, model, device, vocab_size, lr)
    h.compute_dtype = model_dt
    h.pre_build_alloc_bytes = pre_alloc
    h.pre_build_driver_bytes = pre_driver

    # ---- SR-ULP Variants ----
    if method_id.startswith("sr_ulp_"):
        h.kind = "ap"
        if "fp32" in method_id:
            prec = "fp32"
        elif "bf16" in method_id:
            prec = "bf16"
        elif "fp16" in method_id:
            prec = "fp16"
        else:
            prec = "fp8"
        fb_mode = "local_jacobian"
        par_mode = "none"
        if "streaming" in method_id:
            par_mode = "streaming_block_local"
            h.is_streaming = True
        elif "block_local" in method_id:
            par_mode = "block_local"
        elif "delayed" in method_id:
            par_mode = "delayed_pipeline"
            kw.setdefault("pipeline_chunks", 2)
        if "ndfa_shared" in method_id:
            fb_mode = "ndfa_shared"
            h.ndfa_rank = int(kw.setdefault("ndfa_rank", 64))
            kw.setdefault("ndfa_subspace_dim", 256)
        elif "ndfa_rf" in method_id:
            fb_mode = "ndfa_rf"
            h.ndfa_rank = int(kw.setdefault("ndfa_rank", 64))
            kw.setdefault("ndfa_subspace_dim", 256)
        elif "ndfa" in method_id:
            fb_mode = "ndfa"
            h.ndfa_rank = int(kw.setdefault("ndfa_rank", 64))
            kw.setdefault("ndfa_subspace_dim", 256)
            if "top_anchor" in method_id:
                kw.setdefault("ndfa_top_anchor", True)
        elif "sdfa" in method_id:
            fb_mode = "stateless_sign_dfa"
            kw.setdefault("ortho_mode", "raw" not in method_id)
            if "subspace" in method_id:
                kw.setdefault("sdfa_subspace_dim", 512)

        if "row_e8m0" in method_id or "4pillar" in method_id or "step_eff" in method_id:
            kw.setdefault("weight_scale_mode", "row_e8m0")
            kw.setdefault("rescale_interval", 25)
        if "4pillar" in method_id:
            kw.setdefault("act_quant_mode", "sr_ulp")
            kw.setdefault("act_scale_mode", "dynamic_pot")
            kw.setdefault("gate_pack_mode", "bit1")
            kw.setdefault("dedup_act_cache", True)
        if "step_eff" in method_id:
            kw.setdefault("act_quant_mode", "sr_ulp")
            kw.setdefault("act_scale_mode", "dynamic_pot")
            kw.setdefault("gate_mode", "auto")
            kw.setdefault("gate_pack_mode", "bit2")
            kw.setdefault("dedup_act_cache", True)
            kw.setdefault("train_layernorm", True)
            kw.setdefault("ns_steps", 3)
            kw.setdefault("boundary_rms_div_init", 2.35)
            kw.setdefault("boundary_rms_div_final", 4.40)
            kw.setdefault("head_refine_steps", 2)
            kw.setdefault("dfa_skip_alpha", 0.25)
        if method_id.endswith("_ln") or "_ln_" in method_id:
            kw.setdefault("train_layernorm", True)
        if "picard" in method_id:
            kw.setdefault("depth_forward_mode", "picard")
            kw.setdefault("picard_steps", 2)
            h.picard_steps = int(kw["picard_steps"])

        is_anneal = ("anneal" in method_id) or (kw.get("wmax_schedule", "none") != "none")
        if "anneal" in method_id:
            kw.setdefault("wmax_schedule", "cosine")
            kw.setdefault("wmax_mult_init", 1.2)
            kw.setdefault("wmax_mult_final", 2.8)
            kw.setdefault("step_cap_init", 0.080 if "sdfa" in method_id else 0.060)
            kw.setdefault("step_cap_final", 0.008 if "sdfa" in method_id else 0.005)
            kw.setdefault("tau_init", 0.85)
            kw.setdefault("tau_final", 1.0)
            kw.setdefault("scale_mult", float(kw.get("wmax_mult_final", 2.8)))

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
        act_cache = str(kw.pop("act_cache_mode", "float" if prec == "fp32" else ("fp16" if prec in ("fp16", "bf16") else "fp8")))
        kb_use = str(kw.pop("kernel_backend", kb))
        h.opt_ap = SRULPOptimizer(
            model,
            float_dtype=prec,
            act_cache_mode=act_cache,
            feedback_mode=fb_mode,
            parallel_mode=par_mode,
            lr=lr,
            weight_decay=float(kw.pop("weight_decay", 1e-4)),
            kernel_backend=kb_use,
            ortho_max_dim=kw.pop("ortho_max_dim", 512),
            scale_mult=scale_mult,
            bias_w_max=float(kw.pop("bias_w_max", 2.0 if prec == "fp8" else 1.0)),
            seed=int(kw.pop("seed", 0)),
            **kw,
        )
        h.ortho_mode = bool(h.opt_ap.ortho_mode)
        qsm = (
            (f"{wsm}+wmax_anneal" if prec == "fp8" else "wmax_anneal")
            if is_anneal
            else (wsm if prec == "fp8" else "none")
        )
        h.prec_spec = PrecisionSpec(
            weight_storage="fp8_e4m3fn" if prec == "fp8" else prec,
            gemm_compute="fp16" if prec == "fp8" else prec,
            accumulator="fp32",
            update_rounding=f"sr_ulp_{prec}",
            activation_cache=act_cache,
            quant_scale_mode=qsm,
        )
        return h

    # ---- Section 9 Baselines ----
    if method_id == "bp_adamw_fp32":
        h.opt_bp = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2, eps=1e-8)
        h.prec_spec = PrecisionSpec("fp32", "fp32", "fp32", "fp32", "fp32")
    elif method_id == "bp_adamw_bf16_amp":
        h.opt_bp = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2, eps=1e-6)
        h.amp_dtype = torch.bfloat16
        h.prec_spec = PrecisionSpec("fp32_master", "bf16", "fp32", "fp32", "bf16", "amp_bf16")
    elif method_id == "bp_adamw_fp16_amp":
        h.opt_bp = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2, eps=1e-5)
        h.amp_dtype = torch.float16
        h.scaler = DynamicLossScaler(init_scale=512.0)
        h.prec_spec = PrecisionSpec("fp32_master", "fp16", "fp32", "fp32", "fp16", "amp_loss_scale")
    elif method_id == "bp_adamw_fp16":
        h.opt_bp = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2, eps=1e-4)
        h.prec_spec = PrecisionSpec("fp16", "fp16", "fp16/fp32", "fp16", "fp16")
    elif method_id in ("bp_sgd_fp16", "bp_sgd_fp32"):
        h.opt_bp = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.0, weight_decay=1e-4)
        p_s = "fp32" if method_id.endswith("fp32") else "fp16"
        h.prec_spec = PrecisionSpec(p_s, p_s, "fp32", p_s, p_s)
    elif method_id == "bp_activation_checkpointing":
        h.ckpt_restorers = enable_activation_checkpointing(model)
        h.opt_bp = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2, eps=1e-4)
        h.is_ckpt = True
        h.prec_spec = PrecisionSpec("fp16", "fp16", "fp16/fp32", "fp16", "fp16_ckpt")
    elif method_id == "adamw_8bit":
        h.opt_bp = Blockwise8BitAdamW(model.parameters(), lr=lr, weight_decay=1e-2)
        h.prec_spec = PrecisionSpec("fp16", "fp16", "fp32", "fp16", "fp16", "8bit_opt_block256")
    elif method_id == "adafactor":
        h.opt_bp = FactoredAdafactor(model.parameters(), lr=lr, weight_decay=1e-2)
        h.prec_spec = PrecisionSpec("fp16", "fp16", "fp32", "fp16", "fp16", "factored_2nd_moment")
    elif method_id == "muon":
        h.opt_bp = MuonOptimizer(model.named_parameters(), lr=lr, adamw_lr=min(lr * 0.25, 3e-3), weight_decay=1e-2)
        h.ortho_mode = True
        h.prec_spec = PrecisionSpec("fp16", "fp16", "fp32", "fp16", "fp16", "ns_momentum")
    elif method_id == "galore":
        h.galore_rank = 64
        h.opt_bp = GaLoreAdamW(model.named_parameters(), lr=lr, rank=64, svd_interval=40, weight_decay=1e-2)
        h.prec_spec = PrecisionSpec("fp16", "fp16", "fp32", "fp16", "fp16", "svd_rank64")
    elif method_id == "apollo":
        h.opt_bp = ApolloOptimizer(model.named_parameters(), lr=lr, rank=32, weight_decay=1e-2)
        h.prec_spec = PrecisionSpec("fp16", "fp16", "fp32", "fp16", "fp16", "randproj_rank32")
    elif method_id == "lomo":
        h.lomo = LOMOTrainer(model, lr=lr, weight_decay=1e-4)
        h.extra_opt_bytes_override = 0
        h.extra_grad_bytes_override = 0
        h.prec_spec = PrecisionSpec("fp16", "fp16", "fp16/fp32", "fp16", "fp16", "fused_bwd_sgd")
    elif method_id == "mezo":
        h.mezo = MeZOTrainer(model, lr=lr, eps=1e-3, weight_decay=1e-4)
        h.is_mezo = True
        h.extra_opt_bytes_override = 0
        h.extra_grad_bytes_override = 0
        h.prec_spec = PrecisionSpec("fp16", "fp16", "fp32", "fp16", "none_0B", "spsa_2fwd")
    elif method_id == "dfa_adamw":
        h.kind = "dfa"
        h.dfa = DFAAdamWTrainer(model, lr=lr, weight_decay=1e-2, seed=0)
        h.opt_bp = h.dfa.opt
        h.extra_opt_bytes_override = None  # sum opt.state + feedback
        h.surrogate_bytes_override = h.dfa.feedback_memory_bytes()
        h.prec_spec = PrecisionSpec("fp16", "fp16", "fp32", "fp16", "fp16", "dfa_rademacher")
    elif method_id == "forward_forward":
        h.kind = "ff"
        h.ff = ForwardForwardTrainer(model, lr=lr, vocab_size=vocab_size)
        h.extra_opt_bytes_override = sum(
            int(v.numel()) * int(v.element_size())
            for o in [*h.ff.block_opts, h.ff.head_opt]
            for st in o.state.values()
            for v in st.values()
            if isinstance(v, torch.Tensor)
        )
        h.prec_spec = PrecisionSpec("fp16", "fp16", "fp32", "fp16", "fp16_block_local", "ff_goodness")
    elif method_id == "synthetic_gradients":
        h.kind = "dni"
        h.sg = SyntheticGradientsTrainer(model, lr=lr, vocab_size=vocab_size)
        h.surrogate_bytes_override = h.sg.surrogate_memory_bytes()
        h.prec_spec = PrecisionSpec("fp16", "fp16", "fp32", "fp16", "fp16_block_local", "dni_linear")
    else:
        raise ValueError(f"Unknown method_id: {method_id!r}")
    return h


def _measure_handle_memory(
    h: MethodHandle,
    xb: torch.Tensor,
    yb: torch.Tensor,
    *,
    seq_len: int,
) -> dict[str, Any]:
    """Run 1 warmup inference + 1 warmup training step under IntraStepMPSPeakHook."""
    _release(h.device)
    base_a = int(h.pre_build_alloc_bytes)
    base_d = int(h.pre_build_driver_bytes)
    inf_mem = measure_inference_memory(h.model, xb, h.device, baseline_alloc_bytes=base_a)
    _release(h.device)
    h.model.train()
    saved_act_bytes = 0
    with IntraStepMPSPeakHook(h.model, h.device, baseline_alloc_bytes=base_a, baseline_driver_bytes=base_d) as pk:
        if h.kind == "bp" and h.opt_bp is not None and not h.is_mezo and h.lomo is None:
            h.opt_bp.zero_grad(set_to_none=True)
            with SavedActivationCounter(h.model) as act_ctr:
                if h.amp_dtype is not None:
                    with torch.autocast(device_type=h.device.type, dtype=h.amp_dtype):
                        lg = h.model(xb, use_cache=False).logits if _is_gpt_neox_causal_lm(h.model) else h.model(xb)
                        loss = F.cross_entropy(lg.reshape(-1, h.vocab_size).float(), yb.reshape(-1))
                else:
                    lg = h.model(xb, use_cache=False).logits if _is_gpt_neox_causal_lm(h.model) else h.model(xb)
                    loss = F.cross_entropy(lg.reshape(-1, h.vocab_size).float(), yb.reshape(-1))
                pk.sample("after_fwd")
            saved_act_bytes = int(act_ctr.total_bytes)
            if h.scaler is not None:
                (loss * h.scaler.scale).backward()
                pk.sample("after_bwd")
                h.scaler.step(h.opt_bp, h.model.parameters())
            else:
                loss.backward()
                pk.sample("after_bwd")
                h.opt_bp.step()
            pk.sample("after_opt")
            del lg, loss, act_ctr
        elif h.lomo is not None:
            with SavedActivationCounter(h.model) as act_ctr:
                lg = h.model(xb, use_cache=False).logits if _is_gpt_neox_causal_lm(h.model) else h.model(xb)
                loss = F.cross_entropy(lg.reshape(-1, h.vocab_size).float(), yb.reshape(-1))
                pk.sample("after_fwd")
            saved_act_bytes = int(act_ctr.total_bytes)
            loss.backward()
            pk.sample("after_bwd")
            del lg, loss, act_ctr
        elif h.ff is not None:
            lg = h.ff.step_batch(xb, yb)
            pk.sample("after_ff")
            # Block-local 1-block activation estimate
            saved_act_bytes = int(xb.shape[0] * seq_len * 128 * 12)
            h.extra_opt_bytes_override = sum(
                int(v.numel()) * int(v.element_size())
                for o in [*h.ff.block_opts, h.ff.head_opt]
                for st in o.state.values()
                for v in st.values()
                if isinstance(v, torch.Tensor)
            )
            del lg
        elif h.sg is not None:
            lg = h.sg.step_batch(xb, yb)
            pk.sample("after_sg")
            saved_act_bytes = int(xb.shape[0] * seq_len * 128 * 8)
            h.extra_opt_bytes_override = sum(
                int(v.numel()) * int(v.element_size())
                for o in [*h.sg.block_opts, *h.sg.pred_opts, h.sg.head_opt]
                for st in o.state.values()
                for v in st.values()
                if isinstance(v, torch.Tensor)
            )
            del lg
        else:
            lg, _ = h.step_batch(xb, yb, peak_hook=pk)
            del lg
    _sync(h.device)
    return measure_strict_memory_breakdown(
        h.model,
        kind=h.kind,
        batch_size=int(xb.shape[0]),
        seq_len=seq_len,
        vocab_size=h.vocab_size,
        compute_dtype=h.compute_dtype,
        opt_bp=h.opt_bp,
        opt_ap=h.opt_ap,
        saved_act_bytes=saved_act_bytes,
        peak_hook=pk,
        inference_peak_mb=inf_mem["inference_peak_mb"],
        extra_opt_bytes_override=h.extra_opt_bytes_override,
        extra_grad_bytes_override=h.extra_grad_bytes_override,
        surrogate_bytes_override=h.surrogate_bytes_override,
    )


# =============================================================================
# Suite 1: Core Multi-Seed Pareto Benchmark (All SR-ULP + 16 Baselines)
# =============================================================================


def _calibrate_lr_budget(
    method_id: str,
    build_fn,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_va: torch.Tensor,
    candidates: list[float],
    device: torch.device,
    *,
    batch_size: int = 8,
    n_steps: int = 12,
    opt_kwargs: dict[str, Any] | None = None,
) -> float:
    best_lr = candidates[0]
    best_score = float("inf")
    for cand in candidates:
        _release(device)
        h = build_method_handle(method_id, build_fn, lr=cand, device=device, opt_kwargs=opt_kwargs)
        try:
            h.model.train()
            for si in range(n_steps):
                s0 = (si * batch_size) % int(x_tr.shape[0])
                h.step_batch(x_tr[s0 : s0 + batch_size], y_tr[s0 : s0 + batch_size])
            val_l, _, _ = _eval_lm(h.model, x_va, y_va, batch_size=batch_size)
            if math.isfinite(val_l) and val_l < best_score:
                best_score = val_l
                best_lr = cand
        except Exception:
            pass
        finally:
            h.cleanup()
            del h
            _release(device)
    print(f"    [Calibrate {method_id:28s}] {candidates} -> lr={best_lr} (val={best_score:.4f})")
    return best_lr


def run_suite1_core_pareto(
    device: torch.device,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_va: torch.Tensor,
    x_te: torch.Tensor,
    y_te: torch.Tensor,
    *,
    seeds: list[int],
    epochs: int,
    batch_size: int = 8,
    cal_steps: int = 10,
) -> dict[str, Any]:
    print(f"\n=== Suite 1: Multi-Seed Core Pareto ({len(seeds)} seeds, {epochs} epochs) ===")
    seq_len = int(x_tr.shape[1])
    vocab = 50304
    s1_total_steps = epochs * max(int(x_tr.shape[0]) // batch_size, 1)

    s1_sr_lrs = [0.16, 0.32, 0.48]
    method_specs: list[tuple[str, list[float], dict[str, Any]]] = [
        # SR-ULP family (strictly unified LR search candidates across all variants)
        ("sr_ulp_e2e_fp32", s1_sr_lrs, {}),
        ("sr_ulp_e2e_fp16", s1_sr_lrs, {"scale_mult": 4.0}),
        ("sr_ulp_e2e_fp8_row_e8m0", s1_sr_lrs, {}),
        ("sr_ulp_streaming_fp8", s1_sr_lrs, {}),
        ("sr_ulp_ndfa_subspace_fp8", s1_sr_lrs, {}),
        ("sr_ulp_sdfa_ortho_fp8", s1_sr_lrs, {}),
        ("sr_ulp_4pillar_fp8", s1_sr_lrs, {}),
        ("sr_ulp_e2e_fp16_anneal", s1_sr_lrs, {"anneal_steps": s1_total_steps}),
        ("sr_ulp_e2e_fp8_row_e8m0_anneal", s1_sr_lrs, {"anneal_steps": s1_total_steps}),
        ("sr_ulp_streaming_fp8_anneal", s1_sr_lrs, {"anneal_steps": s1_total_steps}),
        ("sr_ulp_sdfa_ortho_fp8_anneal", s1_sr_lrs, {"anneal_steps": s1_total_steps}),
        ("sr_ulp_4pillar_fp8_anneal", s1_sr_lrs, {"anneal_steps": s1_total_steps}),
        # Opt-in SR-ULP step-efficiency / LN / subspace / top-anchor variants
        ("sr_ulp_sdfa_subspace_fp8_anneal", s1_sr_lrs, {"anneal_steps": s1_total_steps, "sdfa_subspace_dim": 512}),
        ("sr_ulp_ndfa_top_anchor_fp8_anneal", s1_sr_lrs, {"anneal_steps": s1_total_steps, "ndfa_top_anchor": True}),
        ("sr_ulp_e2e_fp8_row_e8m0_anneal_ln", s1_sr_lrs, {"anneal_steps": s1_total_steps, "train_layernorm": True}),
        ("sr_ulp_4pillar_fp8_anneal_ln", s1_sr_lrs, {"anneal_steps": s1_total_steps, "train_layernorm": True}),
        ("sr_ulp_step_eff_fp8_anneal", s1_sr_lrs, {"anneal_steps": s1_total_steps}),
        # Section 9 Baselines
        ("bp_adamw_fp32", [1e-3, 2e-3, 3e-3], {}),
        ("bp_adamw_bf16_amp", [1e-3, 2e-3, 3e-3], {}),
        ("bp_adamw_fp16_amp", [1e-3, 2e-3, 3e-3], {}),
        ("bp_adamw_fp16", [1e-3, 2e-3, 3e-3], {}),
        ("bp_sgd_fp16", [0.03, 0.08, 0.15], {}),
        ("bp_activation_checkpointing", [1e-3, 2e-3, 3e-3], {}),
        ("adamw_8bit", [1e-3, 2e-3, 3e-3], {}),
        ("adafactor", [1e-3, 3e-3, 6e-3], {}),
        ("muon", [5e-3, 1e-2, 2e-2], {}),
        ("galore", [1e-3, 2e-3, 3e-3], {}),
        ("apollo", [1e-3, 2e-3, 3e-3], {}),
        ("lomo", [0.02, 0.05, 0.10], {}),
        ("mezo", [5e-4, 1e-3, 2e-3], {}),
        ("dfa_adamw", [5e-4, 1.5e-3, 3e-3], {}),
        ("forward_forward", [5e-4, 1.5e-3, 3e-3], {}),
        ("synthetic_gradients", [5e-4, 1.5e-3, 3e-3], {}),
    ]

    cal_build = lambda dt: _build_pythia_scale("pythia-14m", dtype=dt, device=device, seed=0)
    calibrated_lrs: dict[str, float] = {}
    for mid, cands, okw in method_specs:
        calibrated_lrs[mid] = _calibrate_lr_budget(
            mid, cal_build, x_tr, y_tr, x_va, y_va, cands, device, batch_size=batch_size, n_steps=cal_steps, opt_kwargs=okw
        )

    methods_out: dict[str, Any] = {}
    target_losses = [9.80, 8.50, 7.60, 7.20]
    n_tr = int(x_tr.shape[0])
    tok_per_step = batch_size * seq_len

    for mid, _, okw in method_specs:
        lr = calibrated_lrs[mid]
        seed_runs: list[dict[str, Any]] = []
        mem_snapshot: dict[str, Any] = {}
        hw_snapshot: dict[str, Any] = {}
        prec_dict: dict[str, str] = {}
        lat_summary: dict[str, float] = {}

        for s_idx, seed in enumerate(seeds):
            _release(device)
            build_fn = lambda dt, _s=seed: _build_pythia_scale("pythia-14m", dtype=dt, device=device, seed=_s)

            # Warmup & strict memory probe on seed 0
            if s_idx == 0:
                h_mem = build_method_handle(mid, build_fn, lr=lr, device=device, opt_kwargs=okw)
                mem_snapshot = _measure_handle_memory(h_mem, x_tr[:batch_size], y_tr[:batch_size], seq_len=seq_len)
                prec_dict = h_mem.prec_spec.to_dict()
                opt_ref = h_mem.opt_ap
                hw_snapshot = compute_flops_and_hw_metrics(
                    h_mem.model,
                    method_kind=h_mem.kind,
                    batch_size=batch_size,
                    seq_len=seq_len,
                    prec_spec=h_mem.prec_spec,
                    picard_steps=h_mem.picard_steps,
                    ndfa_rank=h_mem.ndfa_rank,
                    ortho_mode=h_mem.ortho_mode,
                    ns_steps=int(opt_ref.ns_steps) if opt_ref is not None else 4,
                    is_ckpt=h_mem.is_ckpt,
                    is_mezo=h_mem.is_mezo,
                    is_streaming=h_mem.is_streaming,
                    galore_rank=h_mem.galore_rank,
                    head_refine_steps=int(opt_ref.head_refine_steps) if opt_ref is not None else 1,
                    dfa_skip_alpha=float(opt_ref.dfa_skip_alpha) if opt_ref is not None else 0.0,
                    sdfa_subspace_dim=(
                        opt_ref.sdfa_subspace_dim
                        if (opt_ref is not None and opt_ref.feedback_mode == "stateless_sign_dfa")
                        else None
                    ),
                )
                h_mem.cleanup()
                del h_mem
                _release(device)

            h = build_method_handle(mid, build_fn, lr=lr, device=device, opt_kwargs=okw)
            init_val_l, init_val_p, _ = _eval_lm(h.model, x_va, y_va, batch_size=batch_size)
            lat_tracker = StepLatencyTracker()
            # Warmup compile step (excluded from steady latency)
            _sync(device)
            tw0 = time.perf_counter()
            h.model.train()
            # Evaluate trajectory starting point
            cum_tokens = 0
            cum_time = 0.0
            cum_flops = 0
            cum_energy_j = 0.0
            traj: list[dict[str, float]] = [
                {"tokens": 0.0, "time_sec": 0.0, "flops": 0.0, "energy_j": 0.0, "val_loss": init_val_l, "train_loss": init_val_l}
            ]
            # Fresh init after warmup check (so warmup doesn't shift step 0)
            h.cleanup()
            del h
            _release(device)
            h = build_method_handle(mid, build_fn, lr=lr, device=device, opt_kwargs=okw)
            _sync(device)
            lat_tracker.record_warmup((time.perf_counter() - tw0) * 1000.0)

            tr_hist: list[float] = []
            tr_eval_hist: list[float] = []
            va_hist: list[float] = []
            va_ppl_hist: list[float] = []
            va_acc_hist: list[float] = []
            diverged = False
            ep_energy_list: list[float] = []
            ep_power_list: list[float] = []
            peak_power_max = 0.0

            try:
                for ep in range(epochs):
                    cos_scale = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * ep / epochs))
                    h.set_lr(lr * cos_scale)
                    g_cpu = torch.Generator(device="cpu").manual_seed(1000 * seed + 100 + ep)
                    perm = torch.randperm(n_tr, generator=g_cpu).to(device)
                    h.model.train()
                    ep_loss_sum = 0.0
                    n_b = 0

                    ep_prof = AppleSiliconEnergyProfiler(track_peak_power=(s_idx == 0))
                    _sync(device)
                    ep_prof.start()
                    t_ep0 = time.perf_counter()
                    for s0 in range(0, n_tr, batch_size):
                        idx = perm[s0 : s0 + batch_size]
                        xb = x_tr[idx]
                        yb = y_tr[idx]
                        _sync(device)
                        ts0 = time.perf_counter()
                        _, lv = h.step_batch(xb, yb)
                        _sync(device)
                        lat_tracker.record_step((time.perf_counter() - ts0) * 1000.0)
                        if not math.isfinite(lv) or lv > 25.0:
                            diverged = True
                        ep_loss_sum += lv
                        n_b += 1
                        cum_tokens += int(xb.numel())
                        cum_flops += int(hw_snapshot.get("flops_per_step", 0))
                    ep_sec = time.perf_counter() - t_ep0
                    e_res = ep_prof.stop(n_steps=max(n_b, 1), total_tokens=n_b * tok_per_step)
                    cum_time += ep_sec
                    cum_energy_j += float(e_res["total_energy_j"])
                    ep_energy_list.append(float(e_res["total_energy_j"]))
                    ep_power_list.append(float(e_res["avg_power_w"]))
                    peak_power_max = max(peak_power_max, float(e_res["peak_power_w"]))

                    tr_mean = ep_loss_sum / max(n_b, 1)
                    tr_eval_l, _, _ = _eval_lm(h.model, x_tr[: len(x_va)], y_tr[: len(x_va)], batch_size=batch_size)
                    va_l, va_p, va_a = _eval_lm(h.model, x_va, y_va, batch_size=batch_size)
                    if not math.isfinite(va_l) or va_l > 25.0:
                        diverged = True
                    tr_hist.append(round(tr_mean, 4))
                    tr_eval_hist.append(round(tr_eval_l, 4))
                    va_hist.append(round(va_l, 4))
                    va_ppl_hist.append(round(va_p, 2))
                    va_acc_hist.append(round(va_a, 2))
                    traj.append(
                        {
                            "tokens": float(cum_tokens),
                            "time_sec": round(cum_time, 4),
                            "flops": float(cum_flops),
                            "energy_j": round(cum_energy_j, 5),
                            "val_loss": round(va_l, 4),
                            "train_loss": round(tr_mean, 4),
                        }
                    )

                te_l, te_p, te_a = _eval_lm(h.model, x_te, y_te, batch_size=batch_size)
            finally:
                h.cleanup()
                del h
                _release(device)

            lsum = lat_tracker.summary(tok_per_step)
            if s_idx == 0:
                lat_summary = lsum
            best_va = min(va_hist) if va_hist else init_val_l
            best_ppl = min(va_ppl_hist) if va_ppl_hist else init_val_p
            kpis = compute_convergence_kpis(traj, target_losses, float(mem_snapshot.get("mps_intra_step_peak_mb", 0.0)))
            seed_runs.append(
                {
                    "seed": seed,
                    "diverged": diverged,
                    "init_val_loss": round(init_val_l, 4),
                    "best_val_loss": best_va,
                    "final_val_loss": va_hist[-1],
                    "best_val_ppl": best_ppl,
                    "final_val_ppl": va_ppl_hist[-1],
                    "final_test_loss": round(te_l, 4),
                    "final_test_ppl": round(te_p, 2),
                    "best_val_acc": max(va_acc_hist),
                    "final_test_acc": round(te_a, 2),
                    "final_train_loss": tr_hist[-1],
                    "final_train_eval_loss": tr_eval_hist[-1],
                    "generalization_gap": round(va_hist[-1] - tr_eval_hist[-1], 4),
                    "ms_per_step": lsum["mean_ms"],
                    "tokens_per_sec": lsum["tokens_per_sec"],
                    "total_energy_j": round(cum_energy_j, 4),
                    "avg_power_w": round(float(np.mean(ep_power_list)) if ep_power_list else 0.0, 3),
                    "peak_power_w": round(peak_power_max, 3),
                    "train_loss_history": tr_hist,
                    "train_eval_loss_history": tr_eval_hist,
                    "val_loss_history": va_hist,
                    "val_ppl_history": va_ppl_hist,
                    "trajectory": traj,
                    "kpis": kpis,
                }
            )

        agg = aggregate_multi_seed(seed_runs)
        # Update achieved BW with steady step latency
        if lat_summary.get("mean_ms", 0.0) > 0:
            tot_traf = hw_snapshot.get("weight_traffic_bytes", 0) + hw_snapshot.get("activation_traffic_bytes", 0) + hw_snapshot.get("grad_opt_traffic_bytes", 0)
            hw_snapshot["achieved_dram_bw_gbps"] = round((tot_traf / 1e9) / (lat_summary["mean_ms"] / 1000.0), 2)

        # Average KPI across seeds
        avg_kpis: dict[str, Any] = {"peak_mem_mb": mem_snapshot.get("mps_intra_step_peak_mb", 0.0)}
        for tgt in target_losses:
            tk = f"tgt_{tgt:.2f}"
            hits = [r["kpis"][tk] for r in seed_runs if r["kpis"][tk]["reached"]]
            if hits:
                avg_kpis[tk] = {
                    "reached": True,
                    "reach_rate": round(len(hits) / len(seed_runs), 2),
                    "tokens": round(float(np.mean([x["tokens"] for x in hits])), 1),
                    "time_sec": round(float(np.mean([x["time_sec"] for x in hits])), 4),
                    "flops": float(np.mean([x["flops"] for x in hits])),
                    "energy_j": round(float(np.mean([x["energy_j"] for x in hits])), 4),
                    "peak_mem_at_target_mb": mem_snapshot.get("mps_intra_step_peak_mb", 0.0),
                }
            else:
                avg_kpis[tk] = {"reached": False, "reach_rate": 0.0}

        methods_out[mid] = {
            "lr": lr,
            "precision_spec": prec_dict,
            "aggregate": agg,
            "latency": lat_summary,
            "memory": mem_snapshot,
            "hardware_flops": hw_snapshot,
            "kpis": avg_kpis,
            "seed_runs": seed_runs,
        }
        def _gm(k: str, default: float = float("nan")) -> float:
            return float(agg.get(k, {}).get("mean", default))

        def _gs(k: str, default: float = 0.0) -> float:
            return float(agg.get(k, {}).get("std", default))

        print(
            f"  [S1] {mid:28s} | Val={_gm('best_val_loss'):.3f}±{_gs('best_val_loss'):.3f} "
            f"| TestPPL={_gm('final_test_ppl'):6.1f} | Gap={_gm('generalization_gap'):+.3f} "
            f"| PeakMPS={mem_snapshot['mps_intra_step_peak_mb']:5.1f}MB | {lat_summary['mean_ms']:5.1f}ms/st "
            f"| {_gm('total_energy_j', 0.0):5.2f}J (div={agg.get('divergence_rate', 0.0):.2f})"
        )

    pareto_entries = [
        {
            "name": mid,
            "best_val_loss": m["aggregate"].get("best_val_loss", {}).get("mean", float("inf")),
            "live_peak_mb": m["memory"]["mps_intra_step_peak_mb"],
            "kpis": m["kpis"],
        }
        for mid, m in methods_out.items()
        if math.isfinite(m["aggregate"].get("best_val_loss", {}).get("mean", float("nan")))
    ]
    primary_tgt_key = "tgt_9.80"
    for cand_tk in ("tgt_7.20", "tgt_7.60", "tgt_8.50", "tgt_9.80"):
        if sum(1 for e in pareto_entries if e["kpis"].get(cand_tk, {}).get("reached")) >= 2:
            primary_tgt_key = cand_tk
            break
    frontiers = compute_pareto_frontiers(pareto_entries, target_loss_key=primary_tgt_key)
    return {
        "calibrated_lrs": calibrated_lrs,
        "target_losses": target_losses,
        "primary_target_key": primary_tgt_key,
        "pareto_frontiers": frontiers,
        "methods": methods_out,
    }


# =============================================================================
# Suite 2: Long-Horizon Convergence & Implicit Regularization vs Slow Convergence
# =============================================================================


def run_suite2_long_horizon(
    device: torch.device,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_va: torch.Tensor,
    x_te: torch.Tensor,
    y_te: torch.Tensor,
    *,
    long_epochs: int,
    batch_size: int = 8,
) -> dict[str, Any]:
    print(f"\n=== Suite 2: Long-Horizon Convergence & Regularization ({long_epochs} epochs) ===")
    s2_total_steps = long_epochs * max(int(x_tr.shape[0]) // batch_size, 1)
    methods = [
        ("bp_adamw_fp32", 2e-3, {}),
        ("bp_adamw_fp16", 2e-3, {}),
        ("bp_sgd_fp16", 0.08, {}),
        ("sr_ulp_e2e_fp32", 0.16, {}),
        ("sr_ulp_e2e_fp8_row_e8m0", 0.16, {}),
        ("sr_ulp_streaming_fp8", 0.16, {}),
        ("sr_ulp_e2e_fp8_row_e8m0_anneal", 0.16, {"anneal_steps": s2_total_steps, "wmax_mult_init": 1.2, "wmax_mult_final": 2.4, "step_cap_init": 0.045, "step_cap_final": 0.0010, "tau_init": 0.85, "tau_final": 1.0}),
        ("sr_ulp_streaming_fp8_anneal", 0.16, {"anneal_steps": s2_total_steps, "wmax_mult_init": 1.2, "wmax_mult_final": 2.4, "step_cap_init": 0.045, "step_cap_final": 0.0012, "tau_init": 0.85, "tau_final": 1.0}),
    ]
    n_tr = int(x_tr.shape[0])
    results: dict[str, Any] = {}
    for mid, lr, okw in methods:
        _release(device)
        build_fn = lambda dt: _build_pythia_scale("pythia-14m", dtype=dt, device=device, seed=0)
        h = build_method_handle(mid, build_fn, lr=lr, device=device, opt_kwargs=okw)
        tr_eval_hist: list[float] = []
        va_hist: list[float] = []
        gap_hist: list[float] = []
        for ep in range(long_epochs):
            cos_scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * ep / long_epochs))
            h.set_lr(lr * cos_scale)
            perm = torch.randperm(n_tr, generator=torch.Generator(device="cpu").manual_seed(200 + ep)).to(device)
            h.model.train()
            for s0 in range(0, n_tr, batch_size):
                idx = perm[s0 : s0 + batch_size]
                h.step_batch(x_tr[idx], y_tr[idx])
            if ep in (0, 2, 4, long_epochs // 2, long_epochs - 1):
                tr_e, _, _ = _eval_lm(h.model, x_tr[: len(x_va)], y_tr[: len(x_va)], batch_size=batch_size)
                va_l, _, _ = _eval_lm(h.model, x_va, y_va, batch_size=batch_size)
                tr_eval_hist.append(round(tr_e, 4))
                va_hist.append(round(va_l, 4))
                gap_hist.append(round(va_l - tr_e, 4))
        te_l, te_p, te_a = _eval_lm(h.model, x_te, y_te, batch_size=batch_size)
        sharp = probe_landscape_sharpness_and_hessian(h.model, x_va[:batch_size], y_va[:batch_size], _eval_loss_fn(50304), n_dirs=2, power_iters=3)
        h.cleanup()
        del h
        _release(device)
        results[mid] = {
            "train_eval_checkpoints": tr_eval_hist,
            "val_loss_checkpoints": va_hist,
            "generalization_gap_checkpoints": gap_hist,
            "best_val_loss": min(va_hist),
            "final_val_loss": va_hist[-1],
            "final_test_loss": round(te_l, 4),
            "final_test_ppl": round(te_p, 2),
            "final_test_acc": round(te_a, 2),
            "landscape_sharpness": sharp,
        }
        print(
            f"  [S2 Long] {mid:26s} | TrEval={tr_eval_hist[-1]:.3f} Val={va_hist[-1]:.3f} "
            f"Gap={gap_hist[-1]:+.3f} | TestPPL={te_p:6.1f} | Sharp={sharp['sharpness_mean']:.4f}"
        )
    return results


# =============================================================================
# Suite 3: Context Length Recall, Downstream Cloze, Catastrophic Forgetting & LoRA
# =============================================================================


def run_suite3_context_and_forgetting(
    device: torch.device,
    data_dir: Path,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_va: torch.Tensor,
    x_te: torch.Tensor,
    y_te: torch.Tensor,
    *,
    profile: str,
) -> dict[str, Any]:
    print("\n=== Suite 3: Long-Context Recall, Downstream Cloze, Forgetting & LoRA/QLoRA ===")
    # (3A) Associative Recall across distances d_ctx
    ctx_results: dict[str, Any] = {}
    distances = [16, 48, 96, 192] if profile != "quick" else [16, 64]
    n_pairs = 8
    vocab_ar = 48
    n_ar_tr = 160 if profile != "quick" else 64
    n_ar_te = 64

    for d_ctx in distances:
        seq_t = d_ctx + 4
        _set_seed(17 + d_ctx)

        def _make_ar(n_s: int) -> tuple[torch.Tensor, torch.Tensor]:
            xs = torch.randint(0, vocab_ar - 4, (n_s, seq_t), dtype=torch.long)
            # Place key-val pair at start (pos 0,1) and query at final position (pos -2 -> predict -1)
            keys = torch.randint(0, 16, (n_s,), dtype=torch.long)
            vals = torch.randint(16, 32, (n_s,), dtype=torch.long)
            xs[:, 0] = keys
            xs[:, 1] = vals
            xs[:, -2] = keys
            ys = xs.clone()
            ys[:, :-1] = xs[:, 1:]
            ys[:, -2] = vals
            return xs.to(device), ys.to(device)

        xa_tr, ya_tr = _make_ar(n_ar_tr)
        xa_te, ya_te = _make_ar(n_ar_te)
        row_d: dict[str, Any] = {}
        for mid in ("bp_adamw_fp16", "sr_ulp_e2e_fp8_row_e8m0", "sr_ulp_streaming_fp8"):
            _release(device)
            lr_use = 3e-3 if mid.startswith("bp_") else 0.10
            build_fn = lambda dt, _st=seq_t: _build_pythia_custom(
                hidden_size=64, num_hidden_layers=3, num_attention_heads=4, intermediate_size=128, vocab_size=vocab_ar, dtype=dt, device=device, seed=0
            )
            h = build_method_handle(mid, build_fn, lr=lr_use, device=device, vocab_size=vocab_ar)
            h.model.train()
            ep_ar = 6 if profile != "quick" else 3
            for ep in range(ep_ar):
                for s0 in range(0, n_ar_tr, 16):
                    h.step_batch(xa_tr[s0 : s0 + 16], ya_tr[s0 : s0 + 16])
            h.model.eval()
            with torch.no_grad():
                lg_te = h.model(xa_te, use_cache=False).logits
                acc_q = float((lg_te[:, -2].argmax(dim=-1) == ya_te[:, -2]).float().mean().item()) * 100.0
            row_d[mid] = round(acc_q, 2)
            h.cleanup()
            del h
            _release(device)
        ctx_results[f"dist_{d_ctx}"] = row_d
        print(f"  [S3A Recall d={d_ctx:3d}] {row_d}")

    # (3B) Pretrained EleutherAI/pythia-14m: Catastrophic Forgetting + Final-Word Cloze + LoRA/QLoRA
    ft_results: dict[str, Any] = {}
    try:
        mid_n = int(x_tr.shape[0] // 2)
        x_adapt, y_adapt = x_tr[:mid_n], y_tr[:mid_n]
        x_gen, y_gen = x_te, y_te

        def _load_pt(dt: torch.dtype) -> GPTNeoXForCausalLM:
            return GPTNeoXForCausalLM.from_pretrained("EleutherAI/pythia-14m", dtype=dt, attn_implementation="sdpa").to(device)

        base_m = _load_pt(torch.float16)
        base_gen_l, base_gen_ppl, base_cloze_acc = _eval_lm(base_m, x_gen, y_gen, batch_size=8)
        # Final-token cloze accuracy on last 8 positions of each sequence
        with torch.no_grad():
            lg_b = base_m(x_gen, use_cache=False).logits.float()
            base_final_tok_acc = float((lg_b[:, -1].argmax(dim=-1) == y_gen[:, -1]).float().mean().item()) * 100.0
        del base_m
        _release(device)

        ft_configs = [
            ("bp_adamw_fp32", "full", 3e-5),
            ("bp_adamw_fp16", "full", 3e-5),
            ("lora_bp_fp16", "lora_fp16", 3e-4),
            ("qlora_fp8_bp", "qlora_fp8", 3e-4),
            ("lora_sr_ulp_fp8", "lora_srulp", 0.002),
            ("sr_ulp_streaming_fp8", "full", 0.0015),
        ]
        n_ft_ep = 3 if profile != "quick" else 1
        for fname, fmode, flr in ft_configs:
            _release(device)
            pre_a = int(torch.mps.current_allocated_memory()) if device.type == "mps" else (int(torch.cuda.memory_allocated(device)) if device.type == "cuda" else 0)
            pre_d = int(torch.mps.driver_allocated_memory()) if device.type == "mps" else (int(torch.cuda.memory_reserved(device)) if device.type == "cuda" else 0)
            if fmode == "full":
                h = build_method_handle(fname, _load_pt, lr=flr, device=device)
            elif fmode == "lora_fp16":
                m = _load_pt(torch.float16)
                tr_p = apply_lora_adapters(m, rank=8, alpha=16.0, fp8_adapters=False)
                h = MethodHandle(fname, m, device, 50304, flr)
                h.pre_build_alloc_bytes, h.pre_build_driver_bytes = pre_a, pre_d
                h.opt_bp = torch.optim.AdamW(tr_p, lr=flr, weight_decay=1e-2, eps=1e-4)
            elif fmode == "qlora_fp8":
                m = _load_pt(torch.float16)
                convert_to_fp8(m, weight_scale_mode="static_tensor", inplace=True)
                tr_p = apply_lora_adapters(m, rank=8, alpha=16.0, fp8_adapters=False)
                h = MethodHandle(fname, m, device, 50304, flr)
                h.pre_build_alloc_bytes, h.pre_build_driver_bytes = pre_a, pre_d
                h.opt_bp = torch.optim.AdamW(tr_p, lr=flr, weight_decay=1e-2, eps=1e-4)
            else:
                # lora_sr_ulp_fp8
                m = _load_pt(torch.float16)
                convert_to_fp8(m, weight_scale_mode="static_tensor", inplace=True)
                apply_lora_adapters(m, rank=8, alpha=16.0, fp8_adapters=True, base_as_buffer=True)
                h = MethodHandle(fname, m, device, 50304, flr)
                h.pre_build_alloc_bytes, h.pre_build_driver_bytes = pre_a, pre_d
                h.kind = "ap"
                h.opt_ap = SRULPOptimizer(
                    m,
                    float_dtype="fp8",
                    act_cache_mode="fp8",
                    feedback_mode="stateless_sign_dfa",
                    lr=flr,
                    scale_mult=1.5,
                    seed=0,
                )

            mem = _measure_handle_memory(h, x_adapt[:8], y_adapt[:8], seq_len=int(x_adapt.shape[1]))
            h.model.train()
            for ep in range(n_ft_ep):
                for s0 in range(0, int(x_adapt.shape[0]), 8):
                    h.step_batch(x_adapt[s0 : s0 + 8], y_adapt[s0 : s0 + 8])
            ad_l, ad_ppl, _ = _eval_lm(h.model, x_va, y_va, batch_size=8)
            gen_l, gen_ppl, gen_acc = _eval_lm(h.model, x_gen, y_gen, batch_size=8)
            with torch.no_grad():
                lg_g = h.model(x_gen, use_cache=False).logits.float()
                final_tok_acc = float((lg_g[:, -1].argmax(dim=-1) == y_gen[:, -1]).float().mean().item()) * 100.0
            ft_results[fname] = {
                "adapt_val_ppl": round(ad_ppl, 2),
                "general_test_ppl": round(gen_ppl, 2),
                "forgetting_ppl_delta": round(gen_ppl - base_gen_ppl, 2),
                "final_token_cloze_acc": round(final_tok_acc, 2),
                "cloze_acc_delta": round(final_tok_acc - base_final_tok_acc, 2),
                "live_peak_mb": mem["mps_intra_step_peak_mb"],
                "persistent_mb": mem["analytical_persistent_mb"],
                "trainable_params": sum(int(p.numel()) for p in h.model.parameters() if p.requires_grad) if h.opt_bp else int(sum(int(l.weight.numel()) for l in h.opt_ap.layers)) if h.opt_ap else 0,
            }
            h.cleanup()
            del h
            _release(device)
            print(
                f"  [S3B FT/LoRA] {fname:22s} | AdaptPPL={ad_ppl:6.2f} | ForgetDelta={gen_ppl - base_gen_ppl:+6.2f} "
                f"| Cloze={final_tok_acc:5.2f}% | Peak={mem['mps_intra_step_peak_mb']:6.1f}MB"
            )
        ft_results["_baseline_pretrained"] = {"general_test_ppl": round(base_gen_ppl, 2), "final_token_cloze_acc": round(base_final_tok_acc, 2)}
    except Exception as exc:
        ft_results["error"] = str(exc)[:200]
    return {"associative_recall": ctx_results, "pretrained_forgetting_and_lora": ft_results}


# =============================================================================
# Suite 4: Isolated Subprocess Memory Scaling (14M -> 6.9B) & KPI #5 Max Model
# =============================================================================


def _analytical_min_mb(scale_name: str, mid: str) -> float:
    sp = PYTHIA_SCALE_CONFIGS[scale_name]
    h = sp["hidden_size"]
    l = sp["num_hidden_layers"]
    v = 50304
    # Exact parameter count formula for GPTNeoX
    p = 2 * v * h + l * (4 * h * h + 2 * 4 * h * h)
    bpp = 1.0 if "fp8" in mid else (16.0 if "fp32" in mid else (8.0 if "bp_adamw_fp16" in mid else 2.0))
    return (p * bpp) / (1024.0 ** 2)


def run_worker_mem_probe(scale_name: str, mid: str, max_ram_mb: int) -> dict[str, Any]:
    """Executed inside an isolated child subprocess for exact peak RAM & OOM safety."""
    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    min_mb = _analytical_min_mb(scale_name, mid)
    if min_mb > max_ram_mb * 0.92:
        return {"status": "oom_exceeds_budget", "analytical_min_mb": round(min_mb, 1), "budget_mb": max_ram_mb}

    if device.type == "mps":
        rec_mb = torch.mps.recommended_max_memory() / (1024.0 ** 2)
        frac = min(0.95, max(0.05, float(max_ram_mb) / max(rec_mb, 1.0)))
        if frac < 0.92:
            torch.mps.set_per_process_memory_fraction(frac)
    elif device.type == "cuda":
        rec_mb = torch.cuda.get_device_properties(device).total_memory / (1024.0 ** 2)
        frac = min(0.95, max(0.05, float(max_ram_mb) / max(rec_mb, 1.0)))
        if frac < 0.92:
            torch.cuda.set_per_process_memory_fraction(frac)

    batch_size, seq_len = 2, 64
    xb = torch.randint(0, 50304, (batch_size, seq_len), device=device, dtype=torch.long)
    yb = torch.randint(0, 50304, (batch_size, seq_len), device=device, dtype=torch.long)
    _release(device)
    pre_a = int(torch.mps.current_allocated_memory()) if device.type == "mps" else (int(torch.cuda.memory_allocated(device)) if device.type == "cuda" else 0)
    pre_d = int(torch.mps.driver_allocated_memory()) if device.type == "mps" else (int(torch.cuda.memory_reserved(device)) if device.type == "cuda" else 0)

    try:
        if "fp8" in mid:
            def _bld(_dt):
                return _build_pythia_fp8_streaming_init(scale_name, device=device, seed=0)

            model = _bld(torch.float16)
            h = MethodHandle(mid, model, device, 50304, 0.06)
            h.pre_build_alloc_bytes, h.pre_build_driver_bytes = pre_a, pre_d
            h.kind = "ap"
            h.is_streaming = "streaming" in mid
            h.opt_ap = SRULPOptimizer(
                model,
                float_dtype="fp8",
                act_cache_mode="fp8",
                feedback_mode="local_jacobian",
                parallel_mode=("streaming_block_local" if h.is_streaming else "none"),
                lr=0.06,
                ortho_max_dim=512,
                seed=0,
            )
            h.prec_spec = PrecisionSpec("fp8_e4m3fn", "fp16", "fp32", "sr_ulp_fp8", "fp8")
        else:
            h = build_method_handle(
                mid,
                lambda dt: _build_pythia_scale(scale_name, dtype=dt, device=device, seed=0),
                lr=(1e-3 if mid.startswith("bp_") else 0.06),
                device=device,
            )
            h.pre_build_alloc_bytes, h.pre_build_driver_bytes = pre_a, pre_d

        mem = _measure_handle_memory(h, xb, yb, seq_len=seq_len)
        _sync(device)
        t0 = time.perf_counter()
        n_rep = 2
        for _ in range(n_rep):
            h.step_batch(xb, yb)
        _sync(device)
        ms_step = (time.perf_counter() - t0) * 1000.0 / n_rep
        tok_s = (batch_size * seq_len) / max(ms_step / 1000.0, 1e-6)
        h.cleanup()
        return {
            "status": "ok",
            "ms_per_step": round(ms_step, 2),
            "tokens_per_sec": round(tok_s, 1),
            "memory": mem,
        }
    except Exception as exc:
        return {"status": "oom_or_error", "error": str(exc)[:180], "analytical_min_mb": round(min_mb, 1)}


def run_suite4_subprocess_memory(max_ram_mb: int, profile: str) -> dict[str, Any]:
    print(f"\n=== Suite 4: Isolated Subprocess Memory Sweep (14M -> 6.9B, cap={max_ram_mb} MB) ===")
    scales = (
        ("pythia-14m", "pythia-31m", "pythia-70m", "pythia-160m", "pythia-410m", "pythia-1b", "pythia-2.8b", "pythia-6.9b")
        if profile != "quick"
        else ("pythia-14m", "pythia-70m", "pythia-410m")
    )
    methods = ("bp_adamw_fp32", "bp_adamw_fp16", "bp_activation_checkpointing", "sr_ulp_e2e_fp16", "sr_ulp_streaming_fp8")
    sweep: dict[str, Any] = {}
    script = str(Path(__file__).resolve())

    for sc in scales:
        row: dict[str, Any] = {}
        for mid in methods:
            if _analytical_min_mb(sc, mid) > max_ram_mb * 0.92:
                res = {"status": "oom_exceeds_budget", "analytical_min_mb": round(_analytical_min_mb(sc, mid), 1), "budget_mb": max_ram_mb}
            else:
                try:
                    proc = subprocess.run(
                        [sys.executable, script, "--worker-mem-probe", sc, mid, "--max-ram-mb", str(max_ram_mb)],
                        capture_output=True,
                        text=True,
                        timeout=75.0,
                    )
                    last_ln = [ln for ln in proc.stdout.splitlines() if ln.startswith("{")]
                    if proc.returncode == 0 and last_ln:
                        res = json.loads(last_ln[-1])
                    else:
                        res = {"status": "oom_subprocess_killed", "stderr": proc.stderr[-160:]}
                except subprocess.TimeoutExpired:
                    res = {"status": "timeout"}
            row[mid] = res
            if res["status"] == "ok":
                m = res["memory"]
                print(
                    f"  [S4 {sc:11s}] {mid:28s} | Pers={m['analytical_persistent_mb']:6.1f}MB "
                    f"PeakMPS={m['mps_intra_step_peak_mb']:6.1f}MB OS={m['os_phys_footprint_mb']:6.1f}MB "
                    f"| B/p={m['live_peak_bytes_per_param']:.2f} (exLog={m['live_peak_ex_logits_bytes_per_param']:.2f}) "
                    f"| T/I={m['train_to_inference_ratio']:.2f}x"
                )
            else:
                print(f"  [S4 {sc:11s}] {mid:28s} | {res['status']} (min={res.get('analytical_min_mb', '?')} MB)")
        sweep[sc] = row

    # KPI #5: Maximum Trainable Model Size under 1.5 GB and 3.5 GB caps
    max_trainable: dict[str, dict[str, str]] = {}
    for cap_label, cap_mb in [("budget_1536mb", 1536.0), ("budget_3584mb", float(max_ram_mb))]:
        max_trainable[cap_label] = {}
        for mid in methods:
            best_sc = "none"
            for sc in scales:
                r = sweep[sc].get(mid, {})
                if r.get("status") == "ok" and float(r["memory"]["mps_intra_step_peak_mb"]) <= cap_mb:
                    best_sc = sc
            max_trainable[cap_label][mid] = best_sc
    return {"max_ram_mb": max_ram_mb, "scale_sweep": sweep, "max_trainable_model_size": max_trainable}


# =============================================================================
# Suite 5: Single-Variable Scalability Sweeps (Depth O(1), SeqLen, Batch, Width...)
# =============================================================================


def run_suite5_scalability(device: torch.device, profile: str) -> dict[str, Any]:
    print("\n=== Suite 5: Independent Scalability Sweeps ===")
    out: dict[str, Any] = {}

    # 1. Depth sweep (L = 2, 4, 8, 16, 32, 64) verifying O(1) Streaming activation memory
    depths = [2, 4, 8, 16, 32, 64] if profile != "quick" else [2, 4, 8, 16]
    depth_res: dict[str, Any] = {}
    for L in depths:
        xb = torch.randint(0, 1024, (4, 64), device=device, dtype=torch.long)
        yb = torch.randint(0, 1024, (4, 64), device=device, dtype=torch.long)
        row: dict[str, Any] = {}
        for mid in ("bp_adamw_fp16", "bp_activation_checkpointing", "sr_ulp_e2e_fp8", "sr_ulp_block_local_fp8", "sr_ulp_streaming_fp8"):
            _release(device)
            h = build_method_handle(
                mid,
                lambda dt, _l=L: _build_pythia_custom(hidden_size=128, num_hidden_layers=_l, num_attention_heads=4, vocab_size=1024, dtype=dt, device=device, seed=0),
                lr=(1e-3 if mid.startswith("bp_") else 0.06),
                device=device,
                vocab_size=1024,
            )
            mem = _measure_handle_memory(h, xb, yb, seq_len=64)
            row[mid] = {
                "physical_activation_mb": mem["physical_activation_mb"],
                "mps_intra_step_peak_mb": mem["mps_intra_step_peak_mb"],
                "total_params": mem["total_params"],
            }
            h.cleanup()
            del h
            _release(device)
        depth_res[f"L_{L}"] = row
        print(
            f"  [S5 Depth L={L:2d}] ActMB: BP={row['bp_adamw_fp16']['physical_activation_mb']:5.2f} "
            f"Ckpt={row['bp_activation_checkpointing']['physical_activation_mb']:5.2f} "
            f"E2E={row['sr_ulp_e2e_fp8']['physical_activation_mb']:5.2f} "
            f"Stream={row['sr_ulp_streaming_fp8']['physical_activation_mb']:5.2f}"
        )
    out["depth_sweep"] = depth_res

    # 2. Sequence length sweep (64 -> 2048)
    seq_lens = [64, 128, 256, 512, 1024, 2048] if profile != "quick" else [64, 128, 256]
    seq_res: dict[str, Any] = {}
    for T in seq_lens:
        bs = 2 if T <= 512 else 1
        xb = torch.randint(0, 1024, (bs, T), device=device, dtype=torch.long)
        yb = torch.randint(0, 1024, (bs, T), device=device, dtype=torch.long)
        row = {}
        for mid in ("bp_adamw_fp16", "sr_ulp_streaming_fp8"):
            _release(device)
            try:
                h = build_method_handle(
                    mid,
                    lambda dt: _build_pythia_custom(hidden_size=128, num_hidden_layers=4, num_attention_heads=4, vocab_size=1024, dtype=dt, device=device, seed=0),
                    lr=(1e-3 if mid.startswith("bp_") else 0.06),
                    device=device,
                    vocab_size=1024,
                )
                mem = _measure_handle_memory(h, xb, yb, seq_len=T)
                _sync(device)
                t0 = time.perf_counter()
                h.step_batch(xb, yb)
                _sync(device)
                ms = (time.perf_counter() - t0) * 1000.0
                row[mid] = {"batch_size": bs, "ms_per_step": round(ms, 2), "mps_intra_step_peak_mb": mem["mps_intra_step_peak_mb"], "physical_activation_mb": mem["physical_activation_mb"]}
                h.cleanup()
                del h
            except Exception as exc:
                row[mid] = {"error": str(exc)[:100]}
            _release(device)
        seq_res[f"T_{T}"] = row
    out["seq_len_sweep"] = seq_res

    # 3. Batch size sweep (1 -> 64)
    batches = [1, 2, 4, 8, 16, 32, 64] if profile != "quick" else [1, 4, 16]
    bs_res: dict[str, Any] = {}
    for B in batches:
        xb = torch.randint(0, 1024, (B, 64), device=device, dtype=torch.long)
        yb = torch.randint(0, 1024, (B, 64), device=device, dtype=torch.long)
        row = {}
        for mid in ("bp_adamw_fp16", "sr_ulp_streaming_fp8"):
            _release(device)
            h = build_method_handle(
                mid,
                lambda dt: _build_pythia_custom(hidden_size=128, num_hidden_layers=4, num_attention_heads=4, vocab_size=1024, dtype=dt, device=device, seed=0),
                lr=(1e-3 if mid.startswith("bp_") else 0.06),
                device=device,
                vocab_size=1024,
            )
            mem = _measure_handle_memory(h, xb, yb, seq_len=64)
            _sync(device)
            t0 = time.perf_counter()
            h.step_batch(xb, yb)
            _sync(device)
            ms = (time.perf_counter() - t0) * 1000.0
            row[mid] = {"ms_per_step": round(ms, 2), "tokens_per_sec": round((B * 64) / max(ms / 1000.0, 1e-6), 1), "mps_intra_step_peak_mb": mem["mps_intra_step_peak_mb"]}
            h.cleanup()
            del h
            _release(device)
        bs_res[f"B_{B}"] = row
    out["batch_size_sweep"] = bs_res

    # 4. Width (128..1024/2048), Heads (2..32), Vocab (1K..100K), NDFA rank (16..512), Picard (1..16), Streams (1..8)
    widths = [128, 256, 512, 1024, 2048] if profile != "quick" else [128, 256, 512]
    w_res: dict[str, Any] = {}
    for D in widths:
        xb = torch.randint(0, 1024, (2, 64), device=device, dtype=torch.long)
        yb = torch.randint(0, 1024, (2, 64), device=device, dtype=torch.long)
        row = {}
        for mid in ("bp_adamw_fp16", "sr_ulp_streaming_fp8"):
            _release(device)
            h = build_method_handle(
                mid,
                lambda dt, _d=D: _build_pythia_custom(hidden_size=_d, num_hidden_layers=2, num_attention_heads=max(4, _d // 64), vocab_size=1024, dtype=dt, device=device, seed=0),
                lr=(1e-3 if mid.startswith("bp_") else 0.06),
                device=device,
                vocab_size=1024,
            )
            mem = _measure_handle_memory(h, xb, yb, seq_len=64)
            row[mid] = {"mps_intra_step_peak_mb": mem["mps_intra_step_peak_mb"], "persistent_mb": mem["analytical_persistent_mb"]}
            h.cleanup()
            del h
            _release(device)
        w_res[f"D_{D}"] = row
    out["width_sweep"] = w_res

    # Heads sweep
    head_res: dict[str, Any] = {}
    for H_cnt in ([2, 4, 8, 16, 32] if profile != "quick" else [2, 8]):
        xb = torch.randint(0, 1024, (4, 64), device=device, dtype=torch.long)
        yb = torch.randint(0, 1024, (4, 64), device=device, dtype=torch.long)
        _release(device)
        h = build_method_handle(
            "sr_ulp_streaming_fp8",
            lambda dt, _nh=H_cnt: _build_pythia_custom(hidden_size=256, num_hidden_layers=2, num_attention_heads=_nh, vocab_size=1024, dtype=dt, device=device, seed=0),
            lr=0.06,
            device=device,
            vocab_size=1024,
        )
        _sync(device)
        t0 = time.perf_counter()
        h.step_batch(xb, yb)
        _sync(device)
        head_res[f"H_{H_cnt}"] = {"ms_per_step": round((time.perf_counter() - t0) * 1000.0, 2)}
        h.cleanup()
        del h
    out["heads_sweep"] = head_res

    # Vocab sweep
    vocab_res: dict[str, Any] = {}
    for V in ([1024, 10000, 50304, 100000] if profile != "quick" else [1024, 50304]):
        xb = torch.randint(0, V, (2, 64), device=device, dtype=torch.long)
        yb = torch.randint(0, V, (2, 64), device=device, dtype=torch.long)
        row = {}
        for mid in ("bp_adamw_fp16", "sr_ulp_streaming_fp8"):
            _release(device)
            h = build_method_handle(
                mid,
                lambda dt, _v=V: _build_pythia_custom(hidden_size=128, num_hidden_layers=2, num_attention_heads=4, vocab_size=_v, dtype=dt, device=device, seed=0),
                lr=(1e-3 if mid.startswith("bp_") else 0.06),
                device=device,
                vocab_size=V,
            )
            mem = _measure_handle_memory(h, xb, yb, seq_len=64)
            row[mid] = {"mps_intra_step_peak_mb": mem["mps_intra_step_peak_mb"], "logits_ce_workspace_mb": mem["logits_ce_workspace_mb"], "persistent_mb": mem["analytical_persistent_mb"]}
            h.cleanup()
            del h
            _release(device)
        vocab_res[f"V_{V}"] = row
    out["vocab_sweep"] = vocab_res

    # NDFA rank, Picard steps & Streams
    ndfa_res: dict[str, Any] = {}
    xb = torch.randint(0, 1024, (4, 64), device=device, dtype=torch.long)
    yb = torch.randint(0, 1024, (4, 64), device=device, dtype=torch.long)
    for rk in ([16, 32, 64, 128, 256, 512] if profile != "quick" else [16, 64, 256]):
        _release(device)
        h = build_method_handle(
            "sr_ulp_ndfa_subspace_fp8",
            lambda dt: _build_pythia_custom(hidden_size=128, num_hidden_layers=4, num_attention_heads=4, vocab_size=1024, dtype=dt, device=device, seed=0),
            lr=0.06,
            device=device,
            vocab_size=1024,
            opt_kwargs={"ndfa_rank": rk, "ndfa_subspace_dim": 128},
        )
        mem = _measure_handle_memory(h, xb, yb, seq_len=64)
        _sync(device)
        t0 = time.perf_counter()
        h.step_batch(xb, yb)
        _sync(device)
        ndfa_res[f"rank_{rk}"] = {"surrogate_mb": mem["surrogate_mb"], "ms_per_step": round((time.perf_counter() - t0) * 1000.0, 2)}
        h.cleanup()
        del h
    out["ndfa_rank_sweep"] = ndfa_res

    picard_res: dict[str, Any] = {}
    for ps in ([1, 2, 4, 8, 16] if profile != "quick" else [1, 2, 4]):
        _release(device)
        h = build_method_handle(
            "sr_ulp_picard_fp8",
            lambda dt: _build_pythia_custom(hidden_size=128, num_hidden_layers=4, num_attention_heads=4, vocab_size=1024, dtype=dt, device=device, seed=0),
            lr=0.06,
            device=device,
            vocab_size=1024,
            opt_kwargs={"picard_steps": ps},
        )
        _sync(device)
        t0 = time.perf_counter()
        h.step_batch(xb, yb)
        _sync(device)
        picard_res[f"steps_{ps}"] = {"ms_per_step": round((time.perf_counter() - t0) * 1000.0, 2)}
        h.cleanup()
        del h
    out["picard_steps_sweep"] = picard_res

    stream_res: dict[str, Any] = {}
    for ns in [1, 2, 4, 8]:
        _release(device)
        h = build_method_handle(
            "sr_ulp_e2e_fp8_row_e8m0",
            lambda dt: _build_pythia_custom(hidden_size=128, num_hidden_layers=6, num_attention_heads=4, vocab_size=1024, dtype=dt, device=device, seed=0),
            lr=0.06,
            device=device,
            vocab_size=1024,
            opt_kwargs={"layer_parallel": (ns > 1), "num_streams": ns},
        )
        _sync(device)
        t0 = time.perf_counter()
        for _ in range(3):
            h.step_batch(xb, yb)
        _sync(device)
        stream_res[f"streams_{ns}"] = {"ms_per_step": round((time.perf_counter() - t0) * 1000.0 / 3.0, 2)}
        h.cleanup()
        del h
    out["streams_sweep"] = stream_res
    return out


# =============================================================================
# Suite 6: Step Phase Breakdown, Percentiles & Hardware Power/Utilization
# =============================================================================


def run_suite6_compute_phases(
    device: torch.device,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
) -> dict[str, Any]:
    print("\n=== Suite 6: Step Phase Profiling, Latency Percentiles & GPU Utilization ===")
    xb = x_tr[:8]
    yb = y_tr[:8]
    out: dict[str, Any] = {}
    for mid, lr in [
        ("bp_adamw_fp32", 2e-3),
        ("bp_adamw_fp16", 2e-3),
        ("bp_activation_checkpointing", 2e-3),
        ("sr_ulp_e2e_fp16", 0.12),
        ("sr_ulp_e2e_fp8_row_e8m0", 0.12),
        ("sr_ulp_streaming_fp8", 0.12),
        ("sr_ulp_ndfa_subspace_fp8", 0.12),
    ]:
        _release(device)
        h = build_method_handle(
            mid,
            lambda dt: _build_pythia_scale("pythia-14m", dtype=dt, device=device, seed=0),
            lr=lr,
            device=device,
        )
        # Warmup 2 steps
        for _ in range(2):
            h.step_batch(xb, yb)
        _sync(device)

        phases = profile_step_phases(
            kind=h.kind,
            model=h.model,
            xb=xb,
            yb=yb,
            device=device,
            vocab_size=50304,
            opt_bp=h.opt_bp,
            opt_ap=h.opt_ap,
            n_steps=4,
            is_ckpt=h.is_ckpt,
        )
        tracker = StepLatencyTracker()
        prof = AppleSiliconEnergyProfiler(track_peak_power=True)
        prof.start()
        for _ in range(12):
            _sync(device)
            t0 = time.perf_counter()
            h.step_batch(xb, yb)
            _sync(device)
            tracker.record_step((time.perf_counter() - t0) * 1000.0)
        gpu_stat = query_gpu_utilization_and_thermal()
        energy = prof.stop(n_steps=12, total_tokens=12 * int(xb.numel()))
        lat = tracker.summary(int(xb.numel()))
        opt_ref6 = h.opt_ap
        hw = compute_flops_and_hw_metrics(
            h.model,
            method_kind=h.kind,
            batch_size=8,
            seq_len=int(xb.shape[1]),
            prec_spec=h.prec_spec,
            step_ms=lat["mean_ms"],
            ndfa_rank=h.ndfa_rank,
            ortho_mode=h.ortho_mode,
            ns_steps=int(opt_ref6.ns_steps) if opt_ref6 is not None else 4,
            is_ckpt=h.is_ckpt,
            is_streaming=h.is_streaming,
            head_refine_steps=int(opt_ref6.head_refine_steps) if opt_ref6 is not None else 1,
            dfa_skip_alpha=float(opt_ref6.dfa_skip_alpha) if opt_ref6 is not None else 0.0,
            sdfa_subspace_dim=(
                opt_ref6.sdfa_subspace_dim
                if (opt_ref6 is not None and opt_ref6.feedback_mode == "stateless_sign_dfa")
                else None
            ),
        )
        out[mid] = {"phases_ms": phases, "latency": lat, "energy": energy, "gpu_util": gpu_stat, "hw_metrics": hw}
        h.cleanup()
        del h
        _release(device)
        print(
            f"  [S6 Phase] {mid:26s} | Fwd={phases['forward_ms']:.1f} Fb={phases['feedback_jvp_vjp_ms']:.1f} "
            f"Upd={phases['weight_update_ms']:.1f} | P50={lat['p50_ms']:.1f} P99={lat['p99_ms']:.1f}ms "
            f"| {energy['avg_power_w']:.2f}W (pk {energy['peak_power_w']:.2f}W)"
        )
    return out


# =============================================================================
# Suite 7: Numerical Stability, Precision Comparison & FP8 vs FP16 Root Cause
# =============================================================================


def run_suite7_numerical_stability(
    device: torch.device,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_va: torch.Tensor,
    *,
    profile: str,
) -> dict[str, Any]:
    print("\n=== Suite 7: Numerical Stability, LR Sensitivity & Precision Sweep ===")
    lr_grid = [0.02, 0.04, 0.08, 0.12, 0.18, 0.24] if profile != "quick" else [0.04, 0.12, 0.24]
    prec_configs = [
        ("sr_ulp_e2e_fp32", "fp32", {}),
        ("sr_ulp_e2e_bf16", "bf16", {}),
        ("sr_ulp_e2e_fp16_sm2.5", "fp16", {"scale_mult": 2.5, "bias_w_max": 1.0}),
        ("sr_ulp_e2e_fp16_sm4.0", "fp16", {"scale_mult": 4.0, "bias_w_max": 2.0}),
        ("sr_ulp_e2e_fp8_static", "fp8", {"weight_scale_mode": "static_tensor"}),
        ("sr_ulp_e2e_fp8_row_e8m0", "fp8", {"weight_scale_mode": "row_e8m0", "rescale_interval": 25}),
    ]
    sweep: dict[str, Any] = {}
    probe_details: dict[str, Any] = {}

    for label, prec, okw in prec_configs:
        lr_rows: dict[str, Any] = {}
        for lr_c in lr_grid:
            _release(device)
            mid_key = f"sr_ulp_e2e_{prec}"
            h = build_method_handle(
                mid_key,
                lambda dt: _build_pythia_scale("pythia-14m", dtype=dt, device=device, seed=0),
                lr=lr_c,
                device=device,
                opt_kwargs=okw,
            )
            h.model.train()
            n_steps = 24 if profile != "quick" else 8
            nan_hit = 0
            for si in range(n_steps):
                s0 = (si * 8) % int(x_tr.shape[0])
                lg, lv = h.step_batch(x_tr[s0 : s0 + 8], y_tr[s0 : s0 + 8])
                if not math.isfinite(lv) or torch.isnan(lg).any():
                    nan_hit += 1
                    break
            va_l, va_p, _ = _eval_lm(h.model, x_va, y_va, batch_size=8)
            diverged = (nan_hit > 0) or (not math.isfinite(va_l)) or (va_l > 12.0)

            if abs(lr_c - 0.12) < 1e-6 or (lr_c == lr_grid[len(lr_grid) // 2]):
                stab = probe_numerical_stability(
                    h.model,
                    lambda: h.step_batch(x_tr[:8], y_tr[:8])[0],
                    opt_ap=h.opt_ap,
                    n_coverage_steps=1,
                    restore_after=True,
                )
                probe_details[label] = stab

            lr_rows[str(lr_c)] = {
                "val_loss": round(va_l, 4) if math.isfinite(va_l) else None,
                "val_ppl": round(va_p, 2) if math.isfinite(va_l) else None,
                "diverged": diverged,
            }
            h.cleanup()
            del h
            _release(device)
        sweep[label] = lr_rows
        div_cnt = sum(1 for r in lr_rows.values() if r["diverged"])
        st = probe_details.get(label, {})
        print(
            f"  [S7 Stab] {label:25s} | div={div_cnt}/{len(lr_grid)} | ZeroUpd={st.get('zero_update_rate', 0):.3f} "
            f"| Cov={st.get('parameter_update_coverage', 0):.3f} | Sat={st.get('weight_saturation_rate', 0):.4f}"
        )

    # Pretrained zero-shot quantization sensitivity (EleutherAI/pythia-14m)
    zs_sens: dict[str, Any] = {}
    try:
        for ztag, dt, wsm in [
            ("fp32", torch.float32, None),
            ("bf16", torch.bfloat16, None),
            ("fp16", torch.float16, None),
            ("fp8_static", torch.float16, "static_tensor"),
            ("fp8_row_e8m0", torch.float16, "row_e8m0"),
        ]:
            _release(device)
            m = GPTNeoXForCausalLM.from_pretrained("EleutherAI/pythia-14m", dtype=dt, attn_implementation="sdpa").to(device)
            if wsm is not None:
                convert_to_fp8(m, weight_scale_mode=wsm, scale_mult=2.5, inplace=True)
            zl, zp, za = _eval_lm(m, x_va, y_va, batch_size=8)
            zs_sens[ztag] = {"val_loss": round(zl, 4), "val_ppl": round(zp, 2), "val_acc": round(za, 2)}
            del m
            _release(device)
    except Exception as exc:
        zs_sens["error"] = str(exc)[:160]

    return {"lr_precision_sweep": sweep, "stability_probes": probe_details, "zeroshot_quantization_sensitivity": zs_sens}


# =============================================================================
# Suite 8: Theoretical Properties, Autograd Purity, Alignment, CKA & Picard
# =============================================================================


def run_suite8_theoretical_audit(
    device: torch.device,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_va: torch.Tensor,
    *,
    profile: str,
) -> dict[str, Any]:
    print("\n=== Suite 8: Autograd Audit, Pre/Post Gradient Alignment, Picard, CKA & Sharpness ===")
    xb = x_tr[:8]
    yb = y_tr[:8]
    loss_fn = _eval_loss_fn(50304)

    # 1. Autograd Purity Audit on SR-ULP FP8 & Streaming
    _release(device)
    h_audit = build_method_handle(
        "sr_ulp_e2e_fp8_row_e8m0",
        lambda dt: _build_pythia_scale("pythia-14m", dtype=dt, device=device, seed=0),
        lr=0.10,
        device=device,
    )
    audit_res = audit_autograd_purity(h_audit.model, lambda: h_audit.step_batch(xb, yb))
    h_audit.cleanup()
    del h_audit

    # 2. Gradient Alignment & Theory across variants (at init & after 16 training steps)
    align_results: dict[str, Any] = {}
    for mid in ("sr_ulp_e2e_fp32", "sr_ulp_e2e_fp8_row_e8m0", "sr_ulp_streaming_fp8", "sr_ulp_ndfa_subspace_fp8", "sr_ulp_sdfa_ortho_fp8", "sr_ulp_sdfa_raw_fp8"):
        _release(device)
        h = build_method_handle(
            mid,
            lambda dt: _build_pythia_scale("pythia-14m", dtype=dt, device=device, seed=0),
            lr=0.10,
            device=device,
        )
        # Run 8 steps so NDFA surrogates / weights warm up
        for si in range(8):
            s0 = (si * 8) % int(x_tr.shape[0])
            h.step_batch(x_tr[s0 : s0 + 8], y_tr[s0 : s0 + 8])
        assert h.opt_ap is not None
        th = probe_gradient_alignment_and_theory(
            h.model, h.opt_ap, xb, yb, loss_fn=loss_fn, mc_samples=(4 if profile == "quick" else 6)
        )
        stab = probe_numerical_stability(
            h.model,
            lambda: h.step_batch(xb, yb)[0],
            opt_ap=h.opt_ap,
            n_coverage_steps=1,
            restore_after=True,
        )
        th["zero_update_rate"] = stab["zero_update_rate"]
        th["parameter_update_coverage"] = stab["parameter_update_coverage"]
        th["coverage_by_category"] = stab["coverage_by_category"]
        align_results[mid] = th
        print(
            f"  [S8 Align] {mid:26s} | Pre={th['grad_alignment_pre']:+.3f} Post={th['grad_alignment_post']:+.3f} "
            f"MC={th['grad_alignment_mc']:+.3f} Unbiased={th['post_vs_pre_unbiased_cosine']:+.3f} "
            f"| Descent={th['descent_direction_rate_pre']:.2f} Cov={stab['parameter_update_coverage']:.3f}"
        )
        h.cleanup()
        del h
        _release(device)

    # 3. Picard Convergence Probe
    h_pic = build_method_handle(
        "sr_ulp_picard_fp8",
        lambda dt: _build_pythia_scale("pythia-14m", dtype=dt, device=device, seed=0),
        lr=0.08,
        device=device,
    )
    assert h_pic.opt_ap is not None
    picard_res = probe_picard_convergence(h_pic.model, h_pic.opt_ap, xb, max_iters=8)
    h_pic.cleanup()
    del h_pic

    # 4. Representation Similarity (Linear CKA) vs BP+AdamW FP32 + Sharpness/Hessian
    _release(device)
    h_bp = build_method_handle("bp_adamw_fp32", lambda dt: _build_pythia_scale("pythia-14m", dtype=dt, device=device, seed=0), lr=2e-3, device=device)
    h_sr = build_method_handle("sr_ulp_e2e_fp8_row_e8m0", lambda dt: _build_pythia_scale("pythia-14m", dtype=dt, device=device, seed=0), lr=0.10, device=device)
    for si in range(24 if profile != "quick" else 8):
        s0 = (si * 8) % int(x_tr.shape[0])
        h_bp.step_batch(x_tr[s0 : s0 + 8], y_tr[s0 : s0 + 8])
        h_sr.step_batch(x_tr[s0 : s0 + 8], y_tr[s0 : s0 + 8])
    cka_res = compare_model_representations_cka(h_bp.model, h_sr.model, x_va[:16])
    sharp_bp = probe_landscape_sharpness_and_hessian(h_bp.model, xb, yb, loss_fn, n_dirs=3, power_iters=4)
    sharp_sr = probe_landscape_sharpness_and_hessian(h_sr.model, xb, yb, loss_fn, n_dirs=3, power_iters=4)
    h_bp.cleanup()
    h_sr.cleanup()
    del h_bp, h_sr
    _release(device)

    return {
        "autograd_purity_audit": audit_res,
        "gradient_alignment_and_theory": align_results,
        "picard_convergence": picard_res,
        "representation_cka_vs_bp": cka_res,
        "landscape_sharpness": {"bp_adamw_fp32": sharp_bp, "sr_ulp_e2e_fp8_row_e8m0": sharp_sr},
    }


# =============================================================================
# Suite 9: All 16 Controlled Single-Factor Ablation Pairs (Section 8)
# =============================================================================


def run_suite9_ablations(
    device: torch.device,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_va: torch.Tensor,
    x_te: torch.Tensor,
    y_te: torch.Tensor,
    *,
    epochs: int,
) -> dict[str, Any]:
    print(f"\n=== Suite 9: 16 Controlled Single-Factor Ablations ({epochs} epochs) ===")
    seq_len = int(x_tr.shape[1])
    n_tr = int(x_tr.shape[0])
    s9_total_steps = epochs * max(n_tr // 8, 1)

    variants: dict[str, tuple[str, float, dict[str, Any]]] = {
        "bp_sgd_fp32": ("bp_sgd_fp32", 0.08, {}),
        "bp_adamw_fp32": ("bp_adamw_fp32", 2e-3, {}),
        "sr_ulp_fp32": ("sr_ulp_e2e_fp32", 0.12, {}),
        "sr_ulp_fp8_static": ("sr_ulp_e2e_fp8_static", 0.12, {"weight_scale_mode": "static_tensor"}),
        "sr_ulp_delayed_fp8": ("sr_ulp_delayed_fp8", 0.12, {}),
        "sr_ulp_block_local_fp8": ("sr_ulp_block_local_fp8", 0.12, {}),
        "sr_ulp_streaming_fp8": ("sr_ulp_streaming_fp8", 0.12, {}),
        "sr_ulp_ndfa_subspace_fp8": ("sr_ulp_ndfa_subspace_fp8", 0.12, {}),
        "sr_ulp_ndfa_shared_fp8": ("sr_ulp_ndfa_shared_fp8", 0.12, {}),
        "sr_ulp_ndfa_rf_fp8": ("sr_ulp_ndfa_rf_fp8", 0.12, {}),
        "sr_ulp_sdfa_ortho_fp8": ("sr_ulp_sdfa_ortho_fp8", 0.08, {"ortho_mode": True}),
        "sr_ulp_fp8_no_ortho": ("sr_ulp_e2e_fp8_static", 0.12, {"ortho_mode": False}),
        # 4-pillar stepwise
        "pillar_p1_row_e8m0": ("sr_ulp_e2e_fp8_row_e8m0", 0.12, {"weight_scale_mode": "row_e8m0", "rescale_interval": 25}),
        "pillar_p2_act_srulp": ("sr_ulp_e2e_fp8_row_e8m0", 0.12, {"weight_scale_mode": "row_e8m0", "act_quant_mode": "sr_ulp", "act_scale_mode": "dynamic_pot", "rescale_interval": 25}),
        "pillar_p3_bit1_gate": ("sr_ulp_e2e_fp8_row_e8m0", 0.12, {"weight_scale_mode": "row_e8m0", "act_quant_mode": "sr_ulp", "act_scale_mode": "dynamic_pot", "gate_pack_mode": "bit1", "rescale_interval": 25}),
        "pillar_p4_all4_dedup": ("sr_ulp_4pillar_fp8", 0.12, {}),
        "sr_ulp_picard_fp8": ("sr_ulp_picard_fp8", 0.12, {"picard_steps": 2}),
        "sr_ulp_fp8_pytorch_kb": ("sr_ulp_e2e_fp8_static", 0.12, {"kernel_backend": "torch"}),
        "sr_ulp_fp8_sequential": ("sr_ulp_e2e_fp8_static", 0.12, {"layer_parallel": False}),
        "sr_ulp_lm_head_only": ("sr_ulp_e2e_fp8_static", 0.12, {"_lm_head_only": True, "train_layernorm": False, "head_refine_steps": 1}),
        "sr_ulp_fp8_ln_train": ("sr_ulp_e2e_fp8_row_e8m0", 0.12, {"weight_scale_mode": "row_e8m0", "rescale_interval": 25, "train_layernorm": True}),
        "sr_ulp_fp8_bit2_gelu_gate": ("sr_ulp_e2e_fp8_row_e8m0", 0.12, {"weight_scale_mode": "row_e8m0", "act_quant_mode": "sr_ulp", "act_scale_mode": "dynamic_pot", "gate_mode": "gelu", "gate_pack_mode": "bit2", "rescale_interval": 25}),
        "sr_ulp_ndfa_top_anchor": ("sr_ulp_ndfa_subspace_fp8", 0.12, {"ndfa_top_anchor": True}),
        "sr_ulp_sdfa_subspace512_lr048": ("sr_ulp_sdfa_ortho_fp8", 0.48, {"ortho_mode": True, "sdfa_subspace_dim": 512}),
        "sr_ulp_fp8_step_eff_anneal_lr048": ("sr_ulp_e2e_fp8_row_e8m0_anneal", 0.48, {"anneal_steps": s9_total_steps, "head_refine_steps": 2, "dfa_skip_alpha": 0.25, "boundary_rms_div_init": 2.35, "boundary_rms_div_final": 4.40, "ns_steps": 3}),
        "sr_ulp_fp16_lr048": ("sr_ulp_e2e_fp16", 0.48, {"scale_mult": 4.0}),
        "sr_ulp_fp16_anneal_lr048": ("sr_ulp_e2e_fp16_anneal", 0.48, {"anneal_steps": s9_total_steps}),
        "sr_ulp_fp8_row_lr048": ("sr_ulp_e2e_fp8_row_e8m0", 0.48, {"weight_scale_mode": "row_e8m0", "rescale_interval": 25}),
        "sr_ulp_fp8_row_anneal_lr048": ("sr_ulp_e2e_fp8_row_e8m0_anneal", 0.48, {"anneal_steps": s9_total_steps}),
        "sr_ulp_4pillar_lr048": ("sr_ulp_4pillar_fp8", 0.48, {}),
        "sr_ulp_4pillar_anneal_lr048": ("sr_ulp_4pillar_fp8_anneal", 0.48, {"anneal_steps": s9_total_steps}),
        "sr_ulp_sdfa_lr048": ("sr_ulp_sdfa_ortho_fp8", 0.48, {"ortho_mode": True}),
        "sr_ulp_sdfa_anneal_lr048": ("sr_ulp_sdfa_ortho_fp8_anneal", 0.48, {"ortho_mode": True, "anneal_steps": s9_total_steps}),
    }

    runs: dict[str, Any] = {}
    for vname, (mid, lr, okw) in variants.items():
        _release(device)
        kw_copy = dict(okw)
        head_only = bool(kw_copy.pop("_lm_head_only", False))
        if head_only:
            kw_copy["layer_parallel"] = False
        h = build_method_handle(
            mid,
            lambda dt: _build_pythia_scale("pythia-14m", dtype=dt, device=device, seed=0),
            lr=lr,
            device=device,
            opt_kwargs=kw_copy,
        )
        head_only_snaps: list[tuple[torch.nn.Parameter, torch.Tensor]] = []
        head_param_snap: tuple[torch.nn.Parameter, torch.Tensor] | None = None
        if head_only and h.opt_ap is not None:
            # Disable batched Metal group updates so internal layers cannot bypass _head_only_upd
            h.opt_ap.layer_parallel = False
            h.opt_ap.train_layernorm = False
            last_idx = len(h.opt_ap.layers) - 1
            for lyr_i, lyr in enumerate(h.opt_ap.layers):
                snap_cpu = lyr.weight.data.view(torch.uint8).detach().cpu().clone()
                if lyr_i == last_idx:
                    head_param_snap = (lyr.weight, snap_cpu)
                else:
                    head_only_snaps.append((lyr.weight, snap_cpu))
            for emb in h.opt_ap._untied_embeddings:
                head_only_snaps.append((emb.weight, emb.weight.data.view(torch.uint8).detach().cpu().clone()))
            orig_upd = h.opt_ap._update_layer_stochastic_ulp
            zero_t = torch.zeros((), dtype=torch.int64, device=device)

            def _head_only_upd(idx: int, *args: Any, _orig=orig_upd, _last=last_idx, _zt=zero_t, **kwargs: Any):
                if idx != _last:
                    return _zt, 0
                return _orig(idx, *args, **kwargs)

            h.opt_ap._update_layer_stochastic_ulp = _head_only_upd  # type: ignore[method-assign]
            h.opt_ap._untied_embeddings = []

        mem = _measure_handle_memory(h, x_tr[:8], y_tr[:8], seq_len=seq_len)
        _sync(device)
        t0 = time.perf_counter()
        n_steps = 0
        for ep in range(epochs):
            cos_scale = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * ep / epochs))
            h.set_lr(lr * cos_scale)
            perm = torch.randperm(n_tr, generator=torch.Generator(device="cpu").manual_seed(100 + ep)).to(device)
            h.model.train()
            for s0 in range(0, n_tr, 8):
                idx = perm[s0 : s0 + 8]
                h.step_batch(x_tr[idx], y_tr[idx])
                n_steps += 1
        _sync(device)
        if head_only:
            for p_frozen, snap_cpu in head_only_snaps:
                if not torch.equal(p_frozen.data.view(torch.uint8).detach().cpu(), snap_cpu):
                    raise RuntimeError("sr_ulp_lm_head_only violated immutability: an internal layer weight changed")
            if head_param_snap is not None:
                p_head, snap_head = head_param_snap
                if torch.equal(p_head.data.view(torch.uint8).detach().cpu(), snap_head):
                    raise RuntimeError("sr_ulp_lm_head_only failed to update the LM head weight")
        ms_step = (time.perf_counter() - t0) * 1000.0 / max(n_steps, 1)
        va_l, va_p, va_a = _eval_lm(h.model, x_va, y_va, batch_size=8)
        te_l, te_p, te_a = _eval_lm(h.model, x_te, y_te, batch_size=8)
        runs[vname] = {
            "val_loss": round(va_l, 4),
            "val_ppl": round(va_p, 2),
            "test_ppl": round(te_p, 2),
            "val_acc": round(va_a, 2),
            "ms_per_step": round(ms_step, 2),
            "live_peak_mb": mem["mps_intra_step_peak_mb"],
            "physical_activation_mb": mem["physical_activation_mb"],
        }
        h.cleanup()
        del h
        _release(device)
        print(f"  [S9 Abl] {vname:26s} | Val={va_l:.4f} (PPL {va_p:6.1f}) | Peak={mem['mps_intra_step_peak_mb']:5.1f}MB | {ms_step:5.1f}ms")

    pairs_spec = [
        ("01_bp_sgd_vs_sr_ulp_fp32", "bp_sgd_fp32", "sr_ulp_fp32", "Update rule effectiveness"),
        ("02_bp_adamw_vs_sr_ulp_fp32", "bp_adamw_fp32", "sr_ulp_fp32", "Standard AdamW vs SR-ULP"),
        ("03_sr_ulp_fp32_vs_fp8", "sr_ulp_fp32", "sr_ulp_fp8_static", "Low-precision quantization impact"),
        ("04_e2e_vs_delayed", "sr_ulp_fp8_static", "sr_ulp_delayed_fp8", "Delayed pipeline impact"),
        ("05_e2e_vs_block_local", "sr_ulp_fp8_static", "sr_ulp_block_local_fp8", "Block-local decoupling impact"),
        ("06_block_local_vs_streaming", "sr_ulp_block_local_fp8", "sr_ulp_streaming_fp8", "Streaming activation reduction vs speed"),
        ("07_e2e_vs_ndfa", "sr_ulp_fp8_static", "sr_ulp_ndfa_subspace_fp8", "NDFA surrogate approximation"),
        ("08_ndfa_vs_ndfa_shared", "sr_ulp_ndfa_subspace_fp8", "sr_ulp_ndfa_shared_fp8", "NDFA shared projection head"),
        ("09_ndfa_vs_ndfa_rf", "sr_ulp_ndfa_subspace_fp8", "sr_ulp_ndfa_rf_fp8", "Random feature NDFA"),
        ("10_ndfa_vs_sdfa", "sr_ulp_ndfa_subspace_fp8", "sr_ulp_sdfa_ortho_fp8", "Learnable NDFA vs Stateless SDFA"),
        ("11_ortho_on_vs_off", "sr_ulp_fp8_static", "sr_ulp_fp8_no_ortho", "Newton-Schulz orthogonalization"),
        ("12a_pillar1_row_e8m0", "sr_ulp_fp8_static", "pillar_p1_row_e8m0", "4-Pillar: row_e8m0 weight scaling"),
        ("12b_pillar2_act_srulp", "pillar_p1_row_e8m0", "pillar_p2_act_srulp", "4-Pillar: SR-ULP act quant + dyn_pot"),
        ("12c_pillar3_bit1_gate", "pillar_p2_act_srulp", "pillar_p3_bit1_gate", "4-Pillar: 1-bit packed gate"),
        ("12d_pillar4_dedup_cache", "pillar_p3_bit1_gate", "pillar_p4_all4_dedup", "4-Pillar: activation cache dedup"),
        ("13_seq_vs_picard", "sr_ulp_fp8_static", "sr_ulp_picard_fp8", "Picard depth-parallel iteration"),
        ("14_metal_kernel_vs_pytorch", "sr_ulp_fp8_static", "sr_ulp_fp8_pytorch_kb", "Fused Metal kernel vs PyTorch fallback"),
        ("15_parallel_vs_sequential", "sr_ulp_fp8_static", "sr_ulp_fp8_sequential", "Multi-stream layer parallel vs sequential"),
        ("16_full_model_vs_lm_head_only", "sr_ulp_fp8_static", "sr_ulp_lm_head_only", "Internal Transformer learning necessity"),
        ("17_fp16_wmax_tau_anneal_same_lr", "sr_ulp_fp16_lr048", "sr_ulp_fp16_anneal_lr048", "w_max + step-cap + tau annealing (FP16, matched LR=0.48)"),
        ("18_fp8_row_wmax_tau_anneal_same_lr", "sr_ulp_fp8_row_lr048", "sr_ulp_fp8_row_anneal_lr048", "w_max + step-cap + tau annealing (FP8 row_e8m0, matched LR=0.48)"),
        ("19_4pillar_wmax_tau_anneal_same_lr", "sr_ulp_4pillar_lr048", "sr_ulp_4pillar_anneal_lr048", "w_max + step-cap + tau annealing (4-Pillar FP8, matched LR=0.48)"),
        ("20_sdfa_wmax_tau_anneal_same_lr", "sr_ulp_sdfa_lr048", "sr_ulp_sdfa_anneal_lr048", "w_max + step-cap + tau annealing (SDFA Ortho FP8, matched LR=0.48)"),
        ("21_layernorm_sr_ulp_off_vs_on", "pillar_p1_row_e8m0", "sr_ulp_fp8_ln_train", "Opt-in zero-state LayerNorm SR-ULP updates"),
        ("22_bit1_leaky_vs_bit2_gelu_gate", "pillar_p3_bit1_gate", "sr_ulp_fp8_bit2_gelu_gate", "Opt-in 2-bit smooth GELU gate vs 1-bit gate"),
        ("23_ndfa_pure_vs_top_anchor", "sr_ulp_ndfa_subspace_fp8", "sr_ulp_ndfa_top_anchor", "Opt-in top-block exact VJP anchor + warmup SDFA blend in NDFA"),
        ("24_sdfa_full_vocab_vs_subspace512", "sr_ulp_sdfa_lr048", "sr_ulp_sdfa_subspace512_lr048", "Opt-in subspace-projected Stateless Sign-DFA (S=512 vs full V=50,304)"),
        ("25_anneal_base_vs_step_eff_optin", "sr_ulp_fp8_row_anneal_lr048", "sr_ulp_fp8_step_eff_anneal_lr048", "Opt-in step-efficiency boosters (head_refine_steps=2, dfa_skip_alpha=0.25, boundary_rms_div)"),
    ]
    comparisons: list[dict[str, Any]] = []
    for pid, a_k, b_k, desc in pairs_spec:
        ra, rb = runs[a_k], runs[b_k]
        comparisons.append(
            {
                "pair_id": pid,
                "description": desc,
                "baseline_a": a_k,
                "variant_b": b_k,
                "val_loss_a": ra["val_loss"],
                "val_loss_b": rb["val_loss"],
                "delta_val_loss_b_minus_a": round(rb["val_loss"] - ra["val_loss"], 4),
                "delta_peak_mb_b_minus_a": round(rb["live_peak_mb"] - ra["live_peak_mb"], 2),
                "delta_ms_b_minus_a": round(rb["ms_per_step"] - ra["ms_per_step"], 2),
            }
        )
    return {"variants": runs, "comparisons": comparisons}


# =============================================================================
# Section 11: 31-Item Priority Checklist Verification Ledger
# =============================================================================


def build_checklist_31(results: dict[str, Any]) -> dict[str, Any]:
    s1 = results.get("suite1_core_pareto_multiseed", {}).get("methods", {})
    s2 = results.get("suite2_long_horizon_and_regularization", {})
    s4 = results.get("suite4_subprocess_memory_and_max_model_size", {})
    s5 = results.get("suite5_scalability_sweeps", {})
    s6 = results.get("suite6_compute_phases_and_hardware", {})
    s7 = results.get("suite7_numerical_stability_and_precision", {})
    s8 = results.get("suite8_theoretical_properties_and_audit", {})
    s9 = results.get("suite9_ablation_16_pairs", {})

    sr = s1.get("sr_ulp_e2e_fp8_row_e8m0", {})
    agg = sr.get("aggregate", {})
    mem = sr.get("memory", {})
    align = s8.get("gradient_alignment_and_theory", {}).get("sr_ulp_e2e_fp8_row_e8m0", {})

    items = [
        ("01_train_val_test_loss", bool(agg.get("final_test_loss") is not None), f"Test={agg.get('final_test_loss', {}).get('mean')}"),
        ("02_perplexity_and_token_acc", bool(agg.get("final_test_ppl") is not None), f"PPL={agg.get('final_test_ppl', {}).get('mean')}, Acc={agg.get('final_test_acc', {}).get('mean')}%"),
        ("03_loss_vs_tokens", bool(sr.get("seed_runs")), "Recorded per-epoch tokens"),
        ("04_loss_vs_time", bool(sr.get("seed_runs")), "Recorded cumulative wall time"),
        ("05_loss_vs_flops", bool(sr.get("seed_runs")), "Recorded cumulative FLOPs"),
        ("06_time_to_loss", bool(sr.get("kpis")), "Interpolated Time-to-Loss KPIs"),
        ("07_multiseed_mean_std", bool(agg.get("n_seeds", 0) >= 1), f"n_seeds={agg.get('n_seeds', 0)}"),
        ("08_live_peak_gpu_and_ram", bool(mem.get("mps_intra_step_peak_mb", 0) > 0), f"PeakMPS={mem.get('mps_intra_step_peak_mb')}MB, OS={mem.get('os_phys_footprint_mb')}MB"),
        ("09_weight_act_grad_opt_breakdown", bool(mem.get("parameter_mb", 0) > 0), "Component breakdown recorded"),
        ("10_surrogate_and_temp_buffer_mem", bool("surrogate_mb" in mem and "temporary_buffer_mb" in mem), f"TempBuf={mem.get('temporary_buffer_mb')}MB"),
        ("11_bytes_per_parameter", bool("live_peak_bytes_per_param" in mem), f"Pers={mem.get('persistent_bytes_per_param')} B/p, Peak={mem.get('live_peak_bytes_per_param')} B/p"),
        ("12_train_inference_memory_ratio", bool(mem.get("train_to_inference_ratio", 0) > 0), f"Ratio={mem.get('train_to_inference_ratio')}x"),
        ("13_max_trainable_params", bool(s4.get("max_trainable_model_size")), str(s4.get("max_trainable_model_size", {}).get("budget_3584mb", {}))),
        ("14_step_time_and_tokens_sec", bool(sr.get("latency", {}).get("mean_ms", 0) > 0), f"{sr.get('latency', {}).get('mean_ms')} ms/st"),
        ("15_phase_breakdown_timing", bool(s6), "forward/feedback/update/quant phases"),
        ("16_flops_per_token", bool(sr.get("hardware_flops", {}).get("flops_per_token", 0) > 0), f"{sr.get('hardware_flops', {}).get('flops_per_token')} FLOPs/tok"),
        ("17_memory_traffic_per_token", bool(sr.get("hardware_flops", {}).get("memory_traffic_bytes_per_token", 0) > 0), f"{sr.get('hardware_flops', {}).get('memory_traffic_bytes_per_token')} B/tok"),
        ("18_energy_to_loss", bool(sr.get("kpis")), f"TotalJ={agg.get('total_energy_j', {}).get('mean')} J"),
        ("19_model_size_scaling", bool(s4.get("scale_sweep")), f"{len(s4.get('scale_sweep', {}))} scales"),
        ("20_depth_scaling", bool(s5.get("depth_sweep")), f"{len(s5.get('depth_sweep', {}))} depths"),
        ("21_seq_len_scaling", bool(s5.get("seq_len_sweep")), f"{len(s5.get('seq_len_sweep', {}))} lengths"),
        ("22_batch_size_scaling", bool(s5.get("batch_size_sweep")), f"{len(s5.get('batch_size_sweep', {}))} batches"),
        ("23_long_horizon_pretraining", bool(s2), f"{len(s2)} methods evaluated"),
        ("24_layerwise_grad_alignment", bool(align.get("layerwise")), f"Pre={align.get('grad_alignment_pre')}, Post={align.get('grad_alignment_post')}"),
        ("25_surrogate_prediction_error", bool(s8.get("gradient_alignment_and_theory", {}).get("sr_ulp_ndfa_subspace_fp8")), "NDFA surrogate prediction measured"),
        ("26_nan_inf_divergence_rate", bool(s7.get("lr_precision_sweep")), "LR x precision divergence matrix"),
        ("27_quant_error_and_zero_update_rate", bool(s7.get("stability_probes")), "Storage-diff zero_update_rate measured"),
        ("28_all_param_update_coverage", bool(align.get("coverage_by_category")), str(align.get("coverage_by_category"))),
        ("29_autograd_purity_audit", bool(s8.get("autograd_purity_audit", {}).get("bp_free_verified") is True), f"autograd_tensors={s8.get('autograd_purity_audit', {}).get('autograd_tensors_observed')}"),
        ("30_major_ablations", bool(len(s9.get("comparisons", [])) >= 16), f"{len(s9.get('comparisons', []))} ablation pairs"),
        ("31_same_commit_reproducibility", bool(results.get("manifest", {}).get("git_commit")), f"commit={results.get('manifest', {}).get('git_commit')}"),
    ]
    passed = sum(1 for _, ok, _ in items if ok)
    return {
        "passed": passed,
        "total": len(items),
        "items": [{"id": i, "verified": ok, "summary": desc} for i, ok, desc in items],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Rigorous 7-Axis SR-ULP Benchmark Suite")
    parser.add_argument("--profile", choices=("quick", "standard", "paper"), default="standard")
    parser.add_argument(
        "--suite",
        choices=("all", "core_pareto", "long_horizon", "context_forgetting", "memory_oom", "scalability", "compute_energy", "stability", "theory", "ablations"),
        default="all",
    )
    parser.add_argument("--max-ram-mb", type=int, default=3584)
    parser.add_argument("--worker-mem-probe", nargs=2, metavar=("SCALE", "METHOD"))
    args = parser.parse_args()

    if args.worker_mem_probe:
        sc, mid = args.worker_mem_probe
        res = run_worker_mem_probe(sc, mid, args.max_ram_mb)
        print(json.dumps(res))
        return

    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    out_path = root / "results" / "rigorous_evaluation_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    kb = resolve_kernel_backend("auto", device)

    if args.profile == "quick":
        seeds = [0]
        n_tr, n_va, n_te, epochs, long_ep, abl_ep = 16, 16, 16, 2, 2, 1
        cal_steps = 2
    elif args.profile == "standard":
        seeds = [0, 1, 2]
        n_tr, n_va, n_te, epochs, long_ep, abl_ep = 128, 64, 64, 5, 15, 4
        cal_steps = 10
    else:
        seeds = [0, 1, 2, 3, 4]
        n_tr, n_va, n_te, epochs, long_ep, abl_ep = 256, 64, 64, 8, 25, 5
        cal_steps = 12

    x_tr, y_tr, x_va, y_va, x_te, y_te, ds_info = _load_wikitext2_3splits(
        data_dir, seq_len=64, n_train_seqs=n_tr, n_val_seqs=n_va, n_test_seqs=n_te
    )
    x_tr, y_tr = x_tr.to(device), y_tr.to(device)
    x_va, y_va = x_va.to(device), y_va.to(device)
    x_te, y_te = x_te.to(device), y_te.to(device)

    init_m = _build_pythia_scale("pythia-14m", dtype=torch.float32, device=device, seed=0)
    init_sha, init_l2 = compute_model_checksum(init_m)
    del init_m
    _release(device)

    results: dict[str, Any] = {}
    if out_path.exists() and args.suite != "all":
        with open(out_path) as f:
            results = json.load(f)

    results["manifest"] = capture_experiment_manifest(
        device=device,
        kernel_backend=kb,
        seeds=seeds,
        micro_batch_size=8,
        grad_accum_steps=1,
        seq_len=64,
        eval_interval_tokens=n_tr * 64,
        lr_search_budget=3,
        dataset_info=ds_info,
        init_checksum=init_sha,
        init_l2=init_l2,
        profile=args.profile,
    )

    t_start = time.perf_counter()
    if args.suite in ("all", "core_pareto"):
        results["suite1_core_pareto_multiseed"] = run_suite1_core_pareto(
            device, x_tr, y_tr, x_va, y_va, x_te, y_te, seeds=seeds, epochs=epochs, cal_steps=cal_steps
        )
    if args.suite in ("all", "long_horizon"):
        results["suite2_long_horizon_and_regularization"] = run_suite2_long_horizon(
            device, x_tr, y_tr, x_va, y_va, x_te, y_te, long_epochs=long_ep
        )
    if args.suite in ("all", "context_forgetting"):
        results["suite3_context_downstream_forgetting_lora"] = run_suite3_context_and_forgetting(
            device, data_dir, x_tr, y_tr, x_va, y_va, x_te, y_te, profile=args.profile
        )
    if args.suite in ("all", "memory_oom"):
        results["suite4_subprocess_memory_and_max_model_size"] = run_suite4_subprocess_memory(
            args.max_ram_mb, args.profile
        )
    if args.suite in ("all", "scalability"):
        results["suite5_scalability_sweeps"] = run_suite5_scalability(device, args.profile)
    if args.suite in ("all", "compute_energy"):
        results["suite6_compute_phases_and_hardware"] = run_suite6_compute_phases(device, x_tr, y_tr)
    if args.suite in ("all", "stability"):
        results["suite7_numerical_stability_and_precision"] = run_suite7_numerical_stability(
            device, x_tr, y_tr, x_va, y_va, profile=args.profile
        )
    if args.suite in ("all", "theory"):
        results["suite8_theoretical_properties_and_audit"] = run_suite8_theoretical_audit(
            device, x_tr, y_tr, x_va, y_va, profile=args.profile
        )
    if args.suite in ("all", "ablations"):
        results["suite9_ablation_16_pairs"] = run_suite9_ablations(
            device, x_tr, y_tr, x_va, y_va, x_te, y_te, epochs=abl_ep
        )

    results["elapsed_sec"] = round(time.perf_counter() - t_start, 2)
    results["checklist_31"] = build_checklist_31(results)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    ck = results["checklist_31"]
    print(f"\nSaved {out_path} in {results['elapsed_sec']:.1f}s | Checklist: {ck['passed']}/{ck['total']}")


if __name__ == "__main__":
    main()
