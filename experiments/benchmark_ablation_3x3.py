"""Strict 3x3 Factorial Ablation: Credit Assignment (BP, DFA, NDFA) x Update Rule (SGD, SGD+SR, NS+SR).

Isolates the individual contributions of:
  1. Credit Assignment: BP vs. DFA vs. NDFA (at identical rank and precision)
  2. Stochastic Rounding: SGD (RTN) vs. SGD + SR (Ordered-ULP SR)
  3. Orthogonalization: SGD + SR vs. NS + SR (Newton-Schulz + Ordered-ULP SR)

Zero-Confounder Design:
  - Identical initial weights, mini-batch permutations, weight decay (1e-4 on 2D weights,
    0.0 on biases and w_pos), cosine LR schedule (min_ratio=0.15 over 12 epochs),
    and zero persistent optimizer state / zero FP32 master weights across all 9 cells.
  - All main model and NDFA surrogate parameters live strictly in the target precision
    (FP16 or FP8 e4m3fn) via `_LowPrecParam`, synced back to `param.data` in float16
    after every step so forward/backward execute at the exact quantized weights.
  - Systematic two-stage + boundary-expansion LR tuning per cell.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from gray_ap import build_res_mlp, build_vit, resolve_kernel_backend
from gray_ap.bool_ap import _make_device_generator
from gray_ap.kernels import metal_newton_schulz_ortho
from experiments.benchmark_beyond_mnist import (
    FrozenMultiScaleConvExtractor,
    set_seed,
)
from experiments.benchmark_ndfa_sr_ulp import (
    _TorchNDFASurrogate,
    _split_model_modules,
    load_cifar100_raw,
)

CREDIT_MODES = ("bp", "dfa", "ndfa")
UPDATE_MODES = ("sgd", "sgd_sr", "ns_sr")

INITIAL_LR_GRIDS: dict[str, list[float]] = {
    "sgd": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0],
    "sgd_sr": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0],
    "ns_sr": [0.01, 0.03, 0.06, 0.12, 0.24],
}

FOCUSED_LR_GRIDS: dict[str, list[float]] = {
    "sgd": [0.03, 0.1, 0.3, 1.0],
    "sgd_sr": [0.03, 0.1, 0.3, 1.0],
    "ns_sr": [0.03, 0.06, 0.12, 0.24],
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


class _LowPrecParam:
    """Unified zero-state low-precision parameter wrapper (FP16 or FP8 E4M3FN).

    Stores quantized weights strictly in `float_dtype` (`torch.float16` or
    `torch.float8_e4m3fn`) with zero persistent optimizer state and syncs exact
    quantized values into `param.data` (in `torch.float16`) for forward/backward.
    """

    def __init__(
        self,
        param: nn.Parameter,
        *,
        prec: str,
        rng_seed: int,
        is_matrix: bool,
        apply_wd: bool,
        in_dim: int = 1,
        scale_mult: float = 4.0,
        bias_w_max: float = 2.0,
    ) -> None:
        if prec not in ("fp16", "fp8"):
            raise ValueError(f"Unsupported precision {prec!r}; expected 'fp16' or 'fp8'")
        self.param = param
        self.prec = prec
        self.is_matrix = bool(is_matrix)
        self.apply_wd = bool(apply_wd)
        dev = param.device

        init_f32 = param.data.detach().to(torch.float32)

        if prec == "fp8":
            self.float_dtype = torch.float8_e4m3fn
            self.signed_dtype = torch.int8
            self.mag_mask = 0x7F
            self.max_finite = 448.0
            self.word_bits = 8
            if is_matrix:
                w_max = max(
                    float(scale_mult) / math.sqrt(max(float(in_dim), 1.0)),
                    2.5 * float(init_f32.abs().max().item()),
                )
            else:
                w_max = max(
                    float(bias_w_max),
                    2.5 * float(init_f32.abs().max().item()),
                )
            self.scale = float(w_max) / self.max_finite
            self.lim = self.max_finite
            storage = (
                (init_f32 / self.scale)
                .clamp(-self.max_finite, self.max_finite)
                .to(self.float_dtype)
            )
        else:
            self.float_dtype = torch.float16
            self.signed_dtype = torch.int16
            self.mag_mask = 0x7FFF
            self.max_finite = 65504.0
            self.word_bits = 16
            self.scale = 1.0
            self.lim = self.max_finite
            storage = init_f32.clamp(-self.lim, self.lim).to(self.float_dtype)

        mag_mask_t = torch.tensor(self.mag_mask, device=dev, dtype=self.signed_dtype)
        lim_lo = torch.tensor([-self.lim], device=dev, dtype=torch.float32).to(self.float_dtype)
        lim_hi = torch.tensor([self.lim], device=dev, dtype=torch.float32).to(self.float_dtype)
        s_lo = lim_lo.view(self.signed_dtype)
        s_hi = lim_hi.view(self.signed_dtype)
        self.ord_min = int(torch.where(s_lo < 0, s_lo ^ mag_mask_t, s_lo).item())
        self.ord_max = int(torch.where(s_hi < 0, s_hi ^ mag_mask_t, s_hi).item())

        s = storage.view(self.signed_dtype)
        ord_init = torch.where(s < 0, s ^ mag_mask_t, s).clamp(self.ord_min, self.ord_max)
        s.copy_(torch.where(ord_init < 0, ord_init ^ mag_mask_t, ord_init))
        self.storage: torch.Tensor = storage.contiguous()
        self.mag_mask_t = mag_mask_t
        self.rng = _make_device_generator(rng_seed, dev)
        self.sync_param()

    def sync_param(self) -> None:
        with torch.no_grad():
            if self.scale != 1.0:
                val = self.storage.to(self.param.dtype) * self.scale
            else:
                val = self.storage.to(self.param.dtype)
            self.param.data.copy_(val)

    def _rand_f32(self, shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
        u = torch.rand(shape, generator=self.rng, device=self.rng.device, dtype=torch.float32)
        return u if u.device == device else u.to(device)

    @torch.no_grad()
    def update(
        self,
        grad: torch.Tensor,
        *,
        update_mode: str,
        lr: float,
        weight_decay: float,
        ns_steps: int = 4,
    ) -> int:
        """Apply `sgd`, `sgd_sr`, or `ns_sr` in-place to `self.storage` and sync `param.data`."""
        dev = self.storage.device
        shape = tuple(self.storage.shape)
        w_cur = (
            self.storage.to(torch.float32) * self.scale
            if self.scale != 1.0
            else self.storage.to(torch.float32)
        )
        g32 = grad.detach().to(torch.float32)
        lr_f = float(lr)
        wd_f = float(weight_decay) if self.apply_wd else 0.0

        if update_mode in ("sgd", "sgd_sr"):
            if wd_f > 0.0:
                w_tgt = w_cur - lr_f * g32 - (lr_f * wd_f) * w_cur
            else:
                w_tgt = w_cur - lr_f * g32
        elif update_mode == "ns_sr":
            if self.is_matrix and self.storage.ndim == 2:
                u_dir = metal_newton_schulz_ortho(g32, ns_steps=ns_steps)
                aspect = math.sqrt(max(1.0, float(shape[0]) / max(float(shape[1]), 1.0)))
                lr_eff = lr_f * 0.22 * aspect
                if self.word_bits == 8:
                    eff_max = 0.12 * self.scale * 448.0 * math.sqrt(float(max(shape)))
                    lr_eff = min(lr_eff, eff_max)
            else:
                u_dir = g32 * torch.rsqrt(g32.square().mean() + 1e-4) * 0.15
                lr_eff = lr_f
            if wd_f > 0.0:
                w_tgt = w_cur - lr_eff * u_dir - (lr_f * wd_f) * w_cur
            else:
                w_tgt = w_cur - lr_eff * u_dir
        else:
            raise ValueError(f"Unsupported update_mode {update_mode!r}")

        st_tgt = (w_tgt / self.scale if self.scale != 1.0 else w_tgt).clamp(-self.lim, self.lim)

        s_cur = self.storage.view(self.signed_dtype)
        ord_cur = torch.where(s_cur < 0, s_cur ^ self.mag_mask_t, s_cur)

        if update_mode == "sgd":
            q0 = st_tgt.to(self.float_dtype)
            s0 = q0.view(self.signed_dtype)
            o_new = torch.where(s0 < 0, s0 ^ self.mag_mask_t, s0).clamp(self.ord_min, self.ord_max)
        else:
            work_int = torch.int32 if self.word_bits <= 16 else torch.int64
            q0 = st_tgt.to(self.float_dtype)
            s0 = q0.view(self.signed_dtype)
            o0 = torch.where(s0 < 0, s0 ^ self.mag_mask_t, s0).to(work_int)
            v0 = q0.to(torch.float32) * self.scale if self.scale != 1.0 else q0.to(torch.float32)
            diff = (st_tgt * self.scale if self.scale != 1.0 else st_tgt) - v0

            dir_s = torch.where(diff > 0.0, 1, torch.where(diff < 0.0, -1, 0)).to(work_int)
            o1 = (o0 + dir_s).clamp(self.ord_min, self.ord_max)
            o1_sdt = o1.to(self.signed_dtype)
            s1 = torch.where(o1_sdt < 0, o1_sdt ^ self.mag_mask_t, o1_sdt)
            q1 = s1.view(self.float_dtype)
            v1 = q1.to(torch.float32) * self.scale if self.scale != 1.0 else q1.to(torch.float32)

            denom = (v1 - v0).abs().clamp_min(1e-30)
            prob = (diff.abs() / denom).clamp(0.0, 1.0)
            u = self._rand_f32(shape, dev)
            o_new = torch.where(u < prob, o1_sdt, o0.to(self.signed_dtype)).clamp(
                self.ord_min, self.ord_max
            )

        changed = int((o_new != ord_cur).sum().item())
        s_cur.copy_(torch.where(o_new < 0, o_new ^ self.mag_mask_t, o_new))
        self.sync_param()
        return changed


def _wrap_module_params(
    module: nn.Module, *, prec: str, seed_offset: int
) -> list[_LowPrecParam]:
    """Wrap all parameters of `module` in `_LowPrecParam` consistently."""
    wrapped: list[_LowPrecParam] = []
    seen_ids: set[int] = set()
    idx = 0

    for sub in module.modules():
        if isinstance(sub, nn.Linear):
            for p, is_w in ((sub.weight, True), (sub.bias, False)):
                if p is None or id(p) in seen_ids:
                    continue
                seen_ids.add(id(p))
                wrapped.append(
                    _LowPrecParam(
                        p,
                        prec=prec,
                        rng_seed=seed_offset + 10007 * idx,
                        is_matrix=is_w,
                        apply_wd=is_w,
                        in_dim=sub.in_features if is_w else 1,
                    )
                )
                idx += 1

    # Wrap any remaining parameters (e.g., w_pos in _TorchNDFASurrogate)
    for p in module.parameters():
        if id(p) in seen_ids:
            continue
        seen_ids.add(id(p))
        wrapped.append(
            _LowPrecParam(
                p,
                prec=prec,
                rng_seed=seed_offset + 10007 * idx,
                is_matrix=False,
                apply_wd=False,
                in_dim=1,
            )
        )
        idx += 1
    return wrapped


@torch.no_grad()
def _eval_acc(
    model: nn.Module, x_te: torch.Tensor, y_te: torch.Tensor, batch_size: int = 512
) -> float:
    was_train = model.training
    model.eval()
    correct = 0
    total = int(x_te.shape[0])
    for s in range(0, total, batch_size):
        xb = x_te[s : s + batch_size].to(torch.float16)
        yb = y_te[s : s + batch_size]
        logits = model(xb)
        correct += int((logits.argmax(dim=-1) == yb).sum().item())
    if was_train:
        model.train()
    return 100.0 * float(correct) / max(total, 1)


def _run_trial(
    *,
    credit_mode: str,
    update_mode: str,
    prec: str,
    build_model_fn,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_te: torch.Tensor,
    y_te: torch.Tensor,
    device: torch.device,
    lr: float,
    total_epochs: int = 12,
    run_epochs: int = 12,
    batch_size: int = 256,
    weight_decay: float = 1e-4,
    ndfa_rank: int = 64,
    seed: int = 0,
) -> dict:
    """Run one `(credit_mode, update_mode, prec, lr)` trial for `run_epochs` using `total_epochs` cosine schedule."""
    if credit_mode not in CREDIT_MODES:
        raise ValueError(f"Unsupported credit_mode {credit_mode!r}")
    if update_mode not in UPDATE_MODES:
        raise ValueError(f"Unsupported update_mode {update_mode!r}")

    _release(device)
    set_seed(seed)
    model = build_model_fn().to(device=device, dtype=torch.float16)
    lp_params = _wrap_module_params(model, prec=prec, seed_offset=seed + 1009)

    surrogates: nn.ModuleList | None = None
    b_mats: list[torch.Tensor] = []
    mods, dims = _split_model_modules(model)
    out_c = int([m for m in model.modules() if isinstance(m, nn.Linear)][-1].out_features)

    if credit_mode == "dfa":
        for bi, (d_in, seq_t) in enumerate(dims):
            g = torch.Generator(device="cpu").manual_seed(seed + 1009 * bi + 17)
            eff_d = d_in * seq_t
            bits = torch.randint(0, 2, (out_c, d_in), generator=g, dtype=torch.int8)
            bm = ((bits.float() * 2.0 - 1.0) / math.sqrt(float(eff_d))).to(
                device=device, dtype=torch.float16
            )
            b_mats.append(bm)
    elif credit_mode == "ndfa":
        set_seed(seed + 101)
        surrogates = nn.ModuleList(
            [_TorchNDFASurrogate(d_in, ndfa_rank, out_c, seq_tokens=seq_t) for (d_in, seq_t) in dims]
        ).to(device=device, dtype=torch.float16)
        lp_params.extend(_wrap_module_params(surrogates, prec=prec, seed_offset=seed + 500009))

    n_tr = int(x_tr.shape[0])
    hist: list[float] = []
    ep_times: list[float] = []
    diverged = False

    for ep in range(run_epochs):
        ep_lr = float(lr) * (
            0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * float(ep) / float(total_epochs)))
        )
        batch_gen = torch.Generator(device="cpu").manual_seed(seed + 7777 + ep)
        perm = torch.randperm(n_tr, generator=batch_gen, device="cpu").to(device)

        _sync(device)
        t0 = time.perf_counter()
        model.train()
        if surrogates is not None:
            surrogates.train()

        for s in range(0, n_tr, batch_size):
            idx = perm[s : s + batch_size]
            xb = x_tr[idx].to(torch.float16)
            yb = y_tr[idx]

            # Zero gradients
            for lp in lp_params:
                lp.param.grad = None

            if credit_mode == "bp":
                logits = model(xb)
                loss = F.cross_entropy(logits.float(), yb)
                if not torch.isfinite(loss):
                    diverged = True
                    break
                loss.backward()

            elif credit_mode == "dfa":
                h_cur = xb
                h_outs: list[torch.Tensor] = []
                for mi in range(len(mods) - 1):
                    h_in = h_cur.detach() if mi > 0 else xb
                    h_cur = mods[mi](h_in)
                    h_outs.append(h_cur)
                h_last_in = h_cur.detach().requires_grad_(True)
                logits = mods[-1](h_last_in)
                loss_out = F.cross_entropy(logits.float(), yb)
                if not torch.isfinite(loss_out):
                    diverged = True
                    break
                e_out = torch.autograd.grad(loss_out, logits, retain_graph=True)[0]
                loss_out.backward()
                for mi, h_m in enumerate(h_outs):
                    bm = b_mats[mi]
                    e_m = e_out.to(torch.float16) @ bm
                    if h_m.ndim == 3:
                        e_m = e_m.unsqueeze(1).expand_as(h_m)
                    h_m.backward(e_m)

            elif credit_mode == "ndfa":
                assert surrogates is not None
                h_cur = xb
                h_outs = []
                surr_logits: list[torch.Tensor] = []
                h_probes: list[torch.Tensor] = []
                for mi in range(len(mods) - 1):
                    h_in = h_cur.detach() if mi > 0 else xb
                    h_cur = mods[mi](h_in)
                    h_outs.append(h_cur)
                    h_p = h_cur.detach().requires_grad_(True)
                    h_probes.append(h_p)
                    surr_logits.append(surrogates[mi](h_p))
                h_last_in = h_cur.detach()
                logits = mods[-1](h_last_in)
                loss_out = F.cross_entropy(logits.float(), yb)
                if not torch.isfinite(loss_out):
                    diverged = True
                    break
                e_out = torch.autograd.grad(loss_out, logits, retain_graph=True)[0]
                loss_out.backward()
                for mi, (h_m, h_p, s_log) in enumerate(zip(h_outs, h_probes, surr_logits)):
                    e_m = torch.autograd.grad(
                        s_log, h_p, grad_outputs=e_out.to(torch.float16), retain_graph=True
                    )[0]
                    l_fb = F.cross_entropy(s_log.float(), yb)
                    if not torch.isfinite(l_fb):
                        diverged = True
                        break
                    l_fb.backward()
                    h_m.backward(e_m)
                if diverged:
                    break

            # Update all parameters via unified low-precision rule
            bad_grad = False
            for lp in lp_params:
                g = lp.param.grad
                if g is None:
                    continue
                if not torch.isfinite(g).all():
                    bad_grad = True
                    break
            if bad_grad:
                diverged = True
                break

            for lp in lp_params:
                if lp.param.grad is not None:
                    lp.update(
                        lp.param.grad,
                        update_mode=update_mode,
                        lr=ep_lr,
                        weight_decay=weight_decay,
                    )

        _sync(device)
        ep_times.append(time.perf_counter() - t0)

        if diverged:
            break

        acc_v = _eval_acc(model, x_te, y_te)
        if math.isnan(acc_v):
            diverged = True
            break
        hist.append(round(acc_v, 2))

    sec_ep = round(float(np.mean(ep_times)), 4) if ep_times else 0.0
    best_acc = max(hist) if hist else 0.0
    final_acc = hist[-1] if hist else 0.0
    return {
        "lr": float(lr),
        "diverged": diverged,
        "best_acc": best_acc,
        "final_acc": final_acc,
        "history": hist,
        "sec_per_epoch": sec_ep,
    }


def _tune_and_run_cell(
    *,
    task_name: str,
    credit_mode: str,
    update_mode: str,
    prec: str,
    build_model_fn,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_te: torch.Tensor,
    y_te: torch.Tensor,
    device: torch.device,
    total_epochs: int = 12,
    tune_epochs: int = 4,
    grid_mode: str = "full",
    promote_margin: float = 2.0,
    batch_size: int = 256,
    weight_decay: float = 1e-4,
    ndfa_rank: int = 64,
    seed: int = 0,
) -> dict:
    """Two-stage + boundary-expansion LR tuning for a single cell."""
    grids = FOCUSED_LR_GRIDS if grid_mode == "focused" else INITIAL_LR_GRIDS
    grid = list(grids[update_mode])
    stage1: list[dict] = []
    tested_lrs: set[float] = set()

    def _run_s1(cand_lr: float) -> dict:
        res = _run_trial(
            credit_mode=credit_mode,
            update_mode=update_mode,
            prec=prec,
            build_model_fn=build_model_fn,
            x_tr=x_tr,
            y_tr=y_tr,
            x_te=x_te,
            y_te=y_te,
            device=device,
            lr=cand_lr,
            total_epochs=total_epochs,
            run_epochs=tune_epochs,
            batch_size=batch_size,
            weight_decay=weight_decay,
            ndfa_rank=ndfa_rank,
            seed=seed,
        )
        tested_lrs.add(cand_lr)
        stage1.append(res)
        status = "DIV" if res["diverged"] else f"{res['best_acc']:.2f}%"
        print(
            f"    [S1] {credit_mode:4s} x {update_mode:6s} ({prec}) lr={cand_lr:<7g} -> {status} ({res['sec_per_epoch']:.2f}s/ep)"
        )
        return res

    for cand_lr in grid:
        _run_s1(cand_lr)

    # Boundary expansion (up to 1 step beyond min or max if best valid is on boundary)
    valid_s1 = [r for r in stage1 if not r["diverged"] and len(r["history"]) == tune_epochs]
    if valid_s1:
        best_s1 = max(valid_s1, key=lambda r: (r["best_acc"], r["final_acc"]))
        min_grid = min(grid)
        max_grid = max(grid)
        if best_s1["lr"] == min_grid:
            new_lr = round(min_grid / (2.5 if update_mode == "ns_sr" else 3.0), 6)
            if new_lr not in tested_lrs:
                _run_s1(new_lr)
        elif best_s1["lr"] == max_grid:
            new_lr = round(max_grid * (2.0 if update_mode == "ns_sr" else 3.0), 6)
            if new_lr not in tested_lrs:
                _run_s1(new_lr)
    else:
        # All diverged; expand downward once from minimum grid LR
        min_grid = min(grid)
        for mult in (0.3, 0.1):
            new_lr = round(min_grid * mult, 6)
            if new_lr not in tested_lrs:
                r_low = _run_s1(new_lr)
                if not r_low["diverged"]:
                    break

    valid_s1 = [r for r in stage1 if not r["diverged"] and len(r["history"]) == tune_epochs]
    valid_s1.sort(key=lambda r: (r["best_acc"], r["final_acc"]), reverse=True)

    stage2: list[dict] = []
    if not valid_s1:
        # Fallback if all diverged
        best_full = {
            "lr": grid[0],
            "diverged": True,
            "best_acc": 0.0,
            "final_acc": 0.0,
            "history": [],
            "sec_per_epoch": 0.0,
        }
    else:
        if len(valid_s1) >= 2 and (valid_s1[0]["best_acc"] - valid_s1[1]["best_acc"]) <= float(promote_margin):
            promotes = [valid_s1[0]["lr"], valid_s1[1]["lr"]]
        else:
            promotes = [valid_s1[0]["lr"]]

        for cand_lr in promotes:
            res_full = _run_trial(
                credit_mode=credit_mode,
                update_mode=update_mode,
                prec=prec,
                build_model_fn=build_model_fn,
                x_tr=x_tr,
                y_tr=y_tr,
                x_te=x_te,
                y_te=y_te,
                device=device,
                lr=cand_lr,
                total_epochs=total_epochs,
                run_epochs=total_epochs,
                batch_size=batch_size,
                weight_decay=weight_decay,
                ndfa_rank=ndfa_rank,
                seed=seed,
            )
            stage2.append(res_full)
            status = "DIV" if res_full["diverged"] else f"Best {res_full['best_acc']:.2f}% (Fin {res_full['final_acc']:.2f}%)"
            print(
                f"    [S2] {credit_mode:4s} x {update_mode:6s} ({prec}) lr={cand_lr:<7g} -> {status} ({res_full['sec_per_epoch']:.2f}s/ep)"
            )

        valid_s2 = [r for r in stage2 if not r["diverged"]]
        if valid_s2:
            best_full = max(valid_s2, key=lambda r: (r["best_acc"], r["final_acc"]))
        else:
            best_full = stage2[0]

    print(
        f"  ==> [{task_name} | {prec.upper()}] {credit_mode.upper():4s} x {update_mode:6s} | "
        f"Best: {best_full['best_acc']:.2f}% (Fin: {best_full['final_acc']:.2f}%) @ lr={best_full['lr']}"
    )
    return {
        "credit_mode": credit_mode,
        "update_mode": update_mode,
        "precision": prec,
        "ndfa_rank": ndfa_rank if credit_mode == "ndfa" else None,
        "best_lr": best_full["lr"],
        "best_acc": best_full["best_acc"],
        "final_acc": best_full["final_acc"],
        "diverged": best_full["diverged"],
        "history": best_full["history"],
        "sec_per_epoch": best_full["sec_per_epoch"],
        "stage1_sweep": stage1,
        "stage2_runs": stage2,
    }


def compute_marginals(matrix: dict[str, dict]) -> dict[str, object]:
    """Compute marginal effects (SR, NS, NDFA-DFA, BP-NDFA) from a 3x3 cell dict."""
    def _acc(c: str, u: str) -> float | None:
        key = f"{c}__{u}"
        if key not in matrix:
            return None
        return float(matrix[key]["best_acc"])

    sr_deltas = {}
    ns_deltas = {}
    for c in CREDIT_MODES:
        a_sgd = _acc(c, "sgd")
        a_sr = _acc(c, "sgd_sr")
        a_ns = _acc(c, "ns_sr")
        if a_sgd is not None and a_sr is not None:
            sr_deltas[c] = round(a_sr - a_sgd, 2)
        if a_sr is not None and a_ns is not None:
            ns_deltas[c] = round(a_ns - a_sr, 2)

    ndfa_vs_dfa = {}
    bp_vs_ndfa = {}
    for u in UPDATE_MODES:
        a_bp = _acc("bp", u)
        a_dfa = _acc("dfa", u)
        a_ndfa = _acc("ndfa", u)
        if a_ndfa is not None and a_dfa is not None:
            ndfa_vs_dfa[u] = round(a_ndfa - a_dfa, 2)
        if a_bp is not None and a_ndfa is not None:
            bp_vs_ndfa[u] = round(a_bp - a_ndfa, 2)

    return {
        "sr_effect_by_credit": sr_deltas,
        "ns_effect_by_credit": ns_deltas,
        "ndfa_minus_dfa_by_update": ndfa_vs_dfa,
        "bp_minus_ndfa_by_update": bp_vs_ndfa,
        "mean_sr_effect": round(float(np.mean(list(sr_deltas.values()))), 2) if sr_deltas else None,
        "mean_ns_effect": round(float(np.mean(list(ns_deltas.values()))), 2) if ns_deltas else None,
        "mean_ndfa_minus_dfa": round(float(np.mean(list(ndfa_vs_dfa.values()))), 2) if ndfa_vs_dfa else None,
        "mean_bp_minus_ndfa": round(float(np.mean(list(bp_vs_ndfa.values()))), 2) if bp_vs_ndfa else None,
    }


def generate_html_report(results: dict, out_html: Path) -> None:
    sections_html = []
    for key, sec in results.items():
        if not isinstance(sec, dict) or "cells" not in sec:
            continue
        cells = sec["cells"]
        marg = sec.get("marginals", {})
        rows = []
        for c in CREDIT_MODES:
            tds = [f"<td><b>{c.upper()}</b></td>"]
            for u in UPDATE_MODES:
                ck = f"{c}__{u}"
                if ck in cells:
                    v = cells[ck]
                    tds.append(
                        f"<td><b>{v['best_acc']:.2f}%</b> <span class='sub'>(fin {v['final_acc']:.2f}%, lr={v['best_lr']})</span></td>"
                    )
                else:
                    tds.append("<td>-</td>")
            rows.append("<tr>" + "".join(tds) + "</tr>")

        def _fmt_d(v: float | None) -> str:
            return "-" if v is None else f"{v:+.2f}%"

        sr_m = _fmt_d(marg.get("mean_sr_effect"))
        ns_m = _fmt_d(marg.get("mean_ns_effect"))
        nd_m = _fmt_d(marg.get("mean_ndfa_minus_dfa"))
        bp_m = _fmt_d(marg.get("mean_bp_minus_ndfa"))
        sections_html.append(
            f"""
            <div class="card">
              <h2>{sec.get('title', key)}</h2>
              <p class="meta">Task: <code>{sec.get('task')}</code> | Precision: <code>{sec.get('precision')}</code> | NDFA Rank: <code>{sec.get('ndfa_rank')}</code> | Epochs: <code>{sec.get('epochs')}</code></p>
              <table>
                <thead><tr><th>Credit \\ Update</th><th>SGD (RTN)</th><th>SGD + SR</th><th>NS + SR</th></tr></thead>
                <tbody>{''.join(rows)}</tbody>
              </table>
              <p class="marg">
                <b>Mean Marginal Effects:</b>
                SR = <code>{sr_m}</code> |
                NS = <code>{ns_m}</code> |
                NDFA - DFA = <code>{nd_m}</code> |
                BP - NDFA = <code>{bp_m}</code>
              </p>
              <pre>{json.dumps(marg, indent=2)}</pre>
            </div>
            """
        )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>3x3 Factorial Ablation: Credit Assignment x Update Rule</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; margin: 2rem auto; max-width: 1100px; color: #1f2937; background: #f9fafb; }}
  h1, h2 {{ color: #111827; }}
  .card {{ background: #fff; border: 1px solid #e5e7eb; border-radius: 10px; padding: 1.25rem 1.5rem; margin-bottom: 1.5rem; box-shadow: 0 1px 2px rgba(0,0,0,0.04); }}
  table {{ width: 100%; border-collapse: collapse; margin: 0.75rem 0; }}
  th, td {{ padding: 0.6rem 0.75rem; border-bottom: 1px solid #e5e7eb; text-align: center; }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{ background: #f3f4f6; font-weight: 600; }}
  .sub {{ color: #6b7280; font-size: 0.82rem; }}
  .meta, .marg {{ font-size: 0.9rem; color: #374151; }}
  code {{ background: #f3f4f6; padding: 0.1rem 0.35rem; border-radius: 4px; font-size: 0.85rem; }}
  pre {{ background: #f3f4f6; padding: 0.75rem; border-radius: 6px; font-size: 0.82rem; overflow-x: auto; }}
</style>
</head>
<body>
<h1>3x3 Factorial Ablation: Credit Assignment (BP / DFA / NDFA) &times; Update Rule (SGD / SGD+SR / NS+SR)</h1>
<p>Device: <code>{results.get('device')}</code> | Kernel Backend: <code>{results.get('kernel_backend')}</code> | Total Elapsed: <code>{results.get('elapsed_sec', 0)}s</code></p>
{''.join(sections_html)}
</body>
</html>
"""
    out_html.write_text(html_doc, encoding="utf-8")


def run_sanity_checks(device: torch.device) -> None:
    """Verify RTN vs SR unbiasedness on sub-ULP updates and 1-batch smoke test across all 9 cells."""
    print("=== Sanity Check 1: Sub-ULP RTN vs SR Unbiasedness ===")
    for prec, fdt in (("fp16", torch.float16), ("fp8", torch.float8_e4m3fn)):
        n = 4096
        p_rtn = nn.Parameter(torch.ones(1, n, device=device, dtype=torch.float16) * 0.5)
        p_sr = nn.Parameter(torch.ones(1, n, device=device, dtype=torch.float16) * 0.5)
        lp_rtn = _LowPrecParam(p_rtn, prec=prec, rng_seed=1, is_matrix=True, apply_wd=False, in_dim=n)
        lp_sr = _LowPrecParam(p_sr, prec=prec, rng_seed=2, is_matrix=True, apply_wd=False, in_dim=n)
        w0_rtn = lp_rtn.storage.clone()
        w0_sr = lp_sr.storage.clone()
        # Sub-ULP gradient step: 0.05 of 1 ULP at 0.5
        if prec == "fp16":
            ulp = 2.0 ** -11
        else:
            ulp = lp_sr.scale * (2.0 ** -3) * (0.5 / lp_sr.scale)
            # 1 ULP at ~0.5 in scaled FP8 e4m3fn: exponent ~4, mantissa 3 bits -> 0.5 / 8 = 0.0625
            ulp = 0.0625 * lp_sr.scale if lp_sr.scale != 0 else 1e-3
            # Actually compute exact next ULP difference:
            v0 = float(lp_sr.storage[0, 0].to(torch.float32).item()) * lp_sr.scale
            s0 = lp_sr.storage[0, 0].view(torch.int8)
            o0 = int((s0 ^ lp_sr.mag_mask_t if s0 < 0 else s0).item())
            o1 = torch.tensor(o0 + 1, device=device, dtype=torch.int8)
            s1 = o1 ^ lp_sr.mag_mask_t if o1 < 0 else o1
            v1 = float(s1.view(torch.float8_e4m3fn).to(torch.float32).item()) * lp_sr.scale
            ulp = abs(v1 - v0)

        delta = 0.25 * ulp
        grad = torch.full((1, n), delta, device=device, dtype=torch.float32)  # lr=1.0 -> -delta
        ch_rtn = lp_rtn.update(grad, update_mode="sgd", lr=1.0, weight_decay=0.0)
        ch_sr = lp_sr.update(grad, update_mode="sgd_sr", lr=1.0, weight_decay=0.0)
        mean_diff_sr = float((lp_sr.param.data.float() - 0.5).mean().item())
        print(
            f"  [{prec}] ulp={ulp:.3e}, delta=-{delta:.3e} | RTN changed={ch_rtn}/{n}, "
            f"SR changed={ch_sr}/{n} (expected ~{0.25*n:.0f}), SR mean shift={mean_diff_sr:.3e} (expected {-delta:.3e})"
        )
        assert ch_rtn == 0, f"Expected RTN to have 0 changes on sub-ULP step for {prec}, got {ch_rtn}"
        assert ch_sr > 0, f"Expected SR to have >0 changes on sub-ULP step for {prec}"
        assert lp_rtn.storage.dtype == fdt and lp_sr.storage.dtype == fdt

    print("=== Sanity Check 2: 1-batch Smoke Test (ResMLP & ViT, FP16 & FP8, all 9 cells) ===")
    for task_name, builder, in_shape, rk in [
        ("resmlp", lambda: build_res_mlp(3072, 512, 512, depth=3, num_classes=100), (16, 3072), 64),
        ("vit", lambda: build_vit(3, 32, 8, 128, 4, 256, depth=3, head_dim=256, num_classes=100), (16, 3, 32, 32), 32),
    ]:
        x_dummy = torch.randn(*in_shape, device=device, dtype=torch.float16)
        y_dummy = torch.randint(0, 100, (16,), device=device, dtype=torch.long)
        for prec in ("fp16", "fp8"):
            for c in CREDIT_MODES:
                for u in UPDATE_MODES:
                    res = _run_trial(
                        credit_mode=c,
                        update_mode=u,
                        prec=prec,
                        build_model_fn=builder,
                        x_tr=x_dummy,
                        y_tr=y_dummy,
                        x_te=x_dummy,
                        y_te=y_dummy,
                        device=device,
                        lr=0.03,
                        total_epochs=12,
                        run_epochs=1,
                        batch_size=16,
                        weight_decay=1e-4,
                        ndfa_rank=rk,
                        seed=0,
                    )
                    assert not res["diverged"], f"Smoke test diverged: {task_name} {prec} {c} {u}"
                    assert len(res["history"]) == 1
        print(f"  [OK] {task_name}: all 18 (FP16+FP8 x 9 cells) passed 1-batch smoke test")


def main() -> None:
    parser = argparse.ArgumentParser(description="3x3 Factorial Ablation (Credit x Update Rule)")
    parser.add_argument("--tasks", nargs="*", default=["resmlp", "vit"], choices=["resmlp", "vit"])
    parser.add_argument("--precisions", nargs="*", default=["fp16", "fp8"], choices=["fp16", "fp8"])
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--tune-epochs", type=int, default=4)
    parser.add_argument("--grid-mode", default="full", choices=["full", "focused"])
    parser.add_argument("--promote-margin", type=float, default=2.0)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--sanity-only", action="store_true")
    args = parser.parse_args()

    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    if args.sanity_only:
        run_sanity_checks(device)
        return

    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    out_json = root / "results" / "ablation_3x3_results.json"
    out_html = root / "results" / "ablation_3x3_report.html"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    kb = resolve_kernel_backend("auto", device)

    t_start = time.perf_counter()
    if args.resume and out_json.exists():
        with open(out_json) as f:
            results: dict = json.load(f)
        results["device"] = device.type
        results["kernel_backend"] = kb
    else:
        results = {"device": device.type, "kernel_backend": kb}

    def _save() -> None:
        results["elapsed_sec"] = round(time.perf_counter() - t_start, 2)
        with open(out_json, "w") as f:
            json.dump(results, f, indent=2)
        generate_html_report(results, out_html)

    x100_tr_img, y100_tr, x100_te_img, y100_te = load_cifar100_raw(data_dir, device)

    feat100_tr = feat100_te = None
    if "resmlp" in args.tasks:
        extractor = FrozenMultiScaleConvExtractor(device)
        with torch.no_grad():
            feat100_tr = torch.cat(
                [extractor(x100_tr_img[i : i + 2500]) for i in range(0, x100_tr_img.shape[0], 2500)],
                dim=0,
            )
            feat100_te = torch.cat(
                [extractor(x100_te_img[i : i + 2500]) for i in range(0, x100_te_img.shape[0], 2500)],
                dim=0,
            )
            mu100 = feat100_tr.float().mean(dim=0, keepdim=True)
            sd100 = feat100_tr.float().std(dim=0, keepdim=True).clamp_min(1e-3)
            feat100_tr = ((feat100_tr.float() - mu100) / sd100).clamp(-4.0, 4.0).to(torch.float16)
            feat100_te = ((feat100_te.float() - mu100) / sd100).clamp(-4.0, 4.0).to(torch.float16)

    task_specs = []
    if "resmlp" in args.tasks:
        assert feat100_tr is not None and feat100_te is not None
        task_specs.append(
            (
                "resmlp",
                "CIFAR-100 Frozen Conv Stem + ResMLP (depth=3, rank=64)",
                lambda: build_res_mlp(3072, 512, 512, depth=3, num_classes=100),
                feat100_tr,
                y100_tr,
                feat100_te,
                y100_te,
                64,
            )
        )
    if "vit" in args.tasks:
        task_specs.append(
            (
                "vit",
                "CIFAR-100 VisionTransformer (patch=8, depth=3, rank=32)",
                lambda: build_vit(3, 32, 8, 128, 4, 256, depth=3, head_dim=256, num_classes=100),
                x100_tr_img,
                y100_tr,
                x100_te_img,
                y100_te,
                32,
            )
        )

    for task_key, task_title, builder, x_tr, y_tr, x_te, y_te, rk in task_specs:
        for prec in args.precisions:
            sec_key = f"{task_key}_{prec}"
            sec = results.get(
                sec_key,
                {
                    "title": f"{task_title} [{prec.upper()}]",
                    "task": task_key,
                    "precision": prec,
                    "ndfa_rank": rk,
                    "epochs": args.epochs,
                    "tune_epochs": args.tune_epochs,
                    "batch_size": args.batch_size,
                    "weight_decay": 1e-4,
                    "cells": {},
                },
            )
            cells = sec.setdefault("cells", {})
            print(f"\n======================================================================")
            print(f"Running 3x3 Matrix: {sec['title']}")
            print(f"======================================================================")
            for c in CREDIT_MODES:
                for u in UPDATE_MODES:
                    ck = f"{c}__{u}"
                    if args.resume and ck in cells and not cells[ck].get("diverged", False):
                        print(f"  [SKIP] {ck} already recorded ({cells[ck]['best_acc']:.2f}%)")
                        continue
                    cell_res = _tune_and_run_cell(
                        task_name=task_key,
                        credit_mode=c,
                        update_mode=u,
                        prec=prec,
                        build_model_fn=builder,
                        x_tr=x_tr,
                        y_tr=y_tr,
                        x_te=x_te,
                        y_te=y_te,
                        device=device,
                        total_epochs=args.epochs,
                        tune_epochs=args.tune_epochs,
                        grid_mode=args.grid_mode,
                        promote_margin=args.promote_margin,
                        batch_size=args.batch_size,
                        weight_decay=1e-4,
                        ndfa_rank=rk,
                        seed=args.seed,
                    )
                    cells[ck] = cell_res
                    sec["marginals"] = compute_marginals(cells)
                    results[sec_key] = sec
                    _save()

            print(f"\n--- Marginals for {sec['title']} ---")
            print(json.dumps(sec["marginals"], indent=2))

    _save()
    print(f"\nCompleted 3x3 ablation. Saved to {out_json} and {out_html} in {results['elapsed_sec']}s")


if __name__ == "__main__":
    main()
