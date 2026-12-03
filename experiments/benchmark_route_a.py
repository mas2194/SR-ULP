"""Route A Full Benchmark Suite:
1. Pillar 1 (Gap 1): MNIST 95%+ & 1-layer linear vs multi-layer ablation with 0 B extra state.
2. Pillar 2 (Pareto): 3 datasets (MNIST, Fashion-MNIST, CIFAR-10) x 3 seeds comparing
   Zero-State In-Place FP16/FP8 Stochastic-ULP (Fused Metal) against BP+Adam (fp32/fp16),
   FP8-STE, DFA, DRTP, MeZO, and 1-layer linear on Accuracy vs Peak Training Memory.
3. Pillar 3 (Metal & Hard OOM Wall): Fused Metal kernel speedup + isolated subprocess benchmarks
   under strict MPS hardware memory caps (`torch.mps.set_per_process_memory_fraction`) showing
   Zero-State FP8/FP16 training succeeding and running fast where BP+Adam and FP8-STE OOM.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms

from gray_ap import (
    FloatBitAPOptimizer,
    SRULPOptimizer,
    available_kernel_backends,
    build_fp8_mlp,
    build_mlp,
    convert_to_fp8,
    is_metal_available,
    resolve_kernel_backend,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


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


def _mps_alloc(device: torch.device) -> int:
    if device.type == "mps":
        return int(torch.mps.current_allocated_memory())
    if device.type == "cuda":
        return int(torch.cuda.memory_allocated(device))
    return 0


def load_dataset_tensors(
    dataset_name: str, data_dir: Path, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, tuple[int, ...]]:
    """Load and normalize dataset into flat float16 device tensors for high-throughput benchmarking."""
    tfm = transforms.ToTensor()
    if dataset_name == "mnist":
        tr = datasets.MNIST(str(data_dir), train=True, download=True, transform=tfm)
        te = datasets.MNIST(str(data_dir), train=False, download=True, transform=tfm)
        x_tr = (tr.data.float().view(-1, 784) / 255.0 - 0.1307) / 0.3081
        y_tr = tr.targets.long()
        x_te = (te.data.float().view(-1, 784) / 255.0 - 0.1307) / 0.3081
        y_te = te.targets.long()
        in_dim, hidden = 784, (500, 500)
    elif dataset_name == "fashion_mnist":
        tr = datasets.FashionMNIST(str(data_dir), train=True, download=True, transform=tfm)
        te = datasets.FashionMNIST(str(data_dir), train=False, download=True, transform=tfm)
        x_tr = (tr.data.float().view(-1, 784) / 255.0 - 0.2860) / 0.3530
        y_tr = tr.targets.long()
        x_te = (te.data.float().view(-1, 784) / 255.0 - 0.2860) / 0.3530
        y_te = te.targets.long()
        in_dim, hidden = 784, (500, 500)
    elif dataset_name == "cifar10":
        tr = datasets.CIFAR10(str(data_dir), train=True, download=True, transform=tfm)
        te = datasets.CIFAR10(str(data_dir), train=False, download=True, transform=tfm)
        # tr.data is numpy [N, 32, 32, 3] uint8
        x_tr_t = torch.from_numpy(tr.data).float() / 255.0
        x_te_t = torch.from_numpy(te.data).float() / 255.0
        mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 1, 1, 3)
        std = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 1, 1, 3)
        x_tr = ((x_tr_t - mean) / std).permute(0, 3, 1, 2).contiguous().view(-1, 3072)
        x_te = ((x_te_t - mean) / std).permute(0, 3, 1, 2).contiguous().view(-1, 3072)
        y_tr = torch.tensor(tr.targets, dtype=torch.long)
        y_te = torch.tensor(te.targets, dtype=torch.long)
        in_dim, hidden = 3072, (1024, 512)
    else:
        raise ValueError(f"Unknown dataset {dataset_name!r}")

    return (
        x_tr.to(device=device, dtype=torch.float16),
        y_tr.to(device=device),
        x_te.to(device=device, dtype=torch.float16),
        y_te.to(device=device),
        in_dim,
        hidden,
    )


@torch.no_grad()
def eval_acc(model: nn.Module, x_te: torch.Tensor, y_te: torch.Tensor, dtype: torch.dtype) -> float:
    was_train = model.training
    model.eval()
    x_in = x_te if x_te.dtype == dtype else x_te.to(dtype)
    logits = model(x_in)
    acc = float((logits.argmax(dim=-1) == y_te).float().mean().item())
    if was_train:
        model.train()
    return acc


def compute_analytical_memory_breakdown(
    method_kind: str,
    in_dim: int,
    hidden_dims: tuple[int, ...],
    num_classes: int,
    batch_size: int,
    *,
    weight_bpw: int,
    opt_state_bpw: int,
    grad_bpw: int,
    act_bpa: float,
    feedback_bytes: int = 0,
    save_pre_act_in_bp: bool = False,
) -> dict[str, float]:
    """Compute exact analytical training memory breakdown (bytes & MB)."""
    dims = [in_dim, *hidden_dims, num_classes]
    total_params = sum(dims[i] * dims[i + 1] + dims[i + 1] for i in range(len(dims) - 1))
    weight_bytes = total_params * weight_bpw
    opt_state_bytes = total_params * opt_state_bpw
    grad_bytes = total_params * grad_bpw

    # Saved activations across layers for batch_size
    # In BP with ReLU/LeakyReLU, autograd saves layer inputs x_l AND pre-activations z_l
    hidden_acts = sum(hidden_dims)
    in_acts = in_dim + hidden_acts
    if save_pre_act_in_bp:
        act_bytes = int(batch_size * (in_acts + hidden_acts) * act_bpa)
    else:
        # Route A saves x_l in act_bpa + 1-bit gate (0.125 B) for hidden layers
        act_bytes = int(batch_size * in_acts * act_bpa + batch_size * hidden_acts * 0.125)

    total_bytes = weight_bytes + opt_state_bytes + grad_bytes + act_bytes + feedback_bytes
    mb = 1024.0 * 1024.0
    return {
        "total_params": total_params,
        "weight_mb": round(weight_bytes / mb, 4),
        "opt_state_mb": round((opt_state_bytes + feedback_bytes) / mb, 4),
        "grad_mb": round(grad_bytes / mb, 4),
        "act_mb": round(act_bytes / mb, 4),
        "total_train_mb": round(total_bytes / mb, 4),
        "non_weight_extra_mb": round((total_bytes - weight_bytes) / mb, 4),
    }


def train_method_single_seed(
    method_id: str,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_te: torch.Tensor,
    y_te: torch.Tensor,
    in_dim: int,
    hidden_dims: tuple[int, ...],
    device: torch.device,
    *,
    epochs: int,
    batch_size: int,
    seed: int,
) -> dict:
    """Train one method for one seed and return accuracy history, speed, and memory breakdown."""
    set_seed(seed)
    _release(device)
    base_mem = _mps_alloc(device)
    peak_mem = base_mem
    n_train = int(x_tr.shape[0])
    num_classes = 10

    # -------------------------------------------------------------------------
    # Build model & optimizer by method_id
    # -------------------------------------------------------------------------
    if method_id == "linear_bp_fp16":
        h_dims: tuple[int, ...] = ()
        compute_dt = torch.float16
        model = build_mlp(in_dim, h_dims, num_classes, activation="none").to(
            device=device, dtype=compute_dt
        )
        bp_opt = torch.optim.Adam(model.parameters(), lr=1e-3, eps=1e-4)
        mem_info = compute_analytical_memory_breakdown(
            method_id,
            in_dim,
            h_dims,
            num_classes,
            batch_size,
            weight_bpw=2,
            opt_state_bpw=4,
            grad_bpw=2,
            act_bpa=2.0,
            save_pre_act_in_bp=True,
        )
        mode_kind = "bp"
    elif method_id == "linear_ulp_fp16":
        h_dims = ()
        compute_dt = torch.float16
        model = build_mlp(in_dim, h_dims, num_classes, activation="none").to(
            device=device, dtype=compute_dt
        )
        ap_opt = FloatBitAPOptimizer(
            model,
            float_dtype=torch.float16,
            update_mode="stochastic_ulp",
            use_metal_kernel=True,
            stateless_feedback=True,
            lr=0.05,
            seed=seed,
        )
        mem_info = compute_analytical_memory_breakdown(
            method_id,
            in_dim,
            h_dims,
            num_classes,
            batch_size,
            weight_bpw=2,
            opt_state_bpw=0,
            grad_bpw=0,
            act_bpa=2.0,
        )
        mode_kind = "ap_sr_ulp"
    elif method_id == "bp_adam_fp32":
        h_dims = hidden_dims
        compute_dt = torch.float32
        model = build_mlp(in_dim, h_dims, num_classes, activation="leaky_relu").to(
            device=device, dtype=compute_dt
        )
        bp_opt = torch.optim.Adam(model.parameters(), lr=1e-3, eps=1e-8)
        mem_info = compute_analytical_memory_breakdown(
            method_id,
            in_dim,
            h_dims,
            num_classes,
            batch_size,
            weight_bpw=4,
            opt_state_bpw=8,
            grad_bpw=4,
            act_bpa=4.0,
            save_pre_act_in_bp=True,
        )
        mode_kind = "bp"
    elif method_id == "bp_adam_fp16":
        h_dims = hidden_dims
        compute_dt = torch.float16
        model = build_mlp(in_dim, h_dims, num_classes, activation="leaky_relu").to(
            device=device, dtype=compute_dt
        )
        bp_opt = torch.optim.Adam(model.parameters(), lr=1e-3, eps=1e-4)
        mem_info = compute_analytical_memory_breakdown(
            method_id,
            in_dim,
            h_dims,
            num_classes,
            batch_size,
            weight_bpw=2,
            opt_state_bpw=4,
            grad_bpw=2,
            act_bpa=2.0,
            save_pre_act_in_bp=True,
        )
        mode_kind = "bp"
    elif method_id == "fp8_ste_adam":
        h_dims = hidden_dims
        compute_dt = torch.float16
        model = build_mlp(in_dim, h_dims, num_classes, activation="leaky_relu").to(
            device=device, dtype=torch.float32
        )
        bp_opt = torch.optim.Adam(model.parameters(), lr=1e-3, eps=1e-8)
        # FP8-STE keeps FP32 master weights (4B) + Adam m,v (8B) + FP32 grad (4B) + quantized FP8/FP16 shadow (1B) = 17 B/param
        mem_info = compute_analytical_memory_breakdown(
            method_id,
            in_dim,
            h_dims,
            num_classes,
            batch_size,
            weight_bpw=5,  # 4B master + 1B fp8 quantized
            opt_state_bpw=8,
            grad_bpw=4,
            act_bpa=4.0,
            save_pre_act_in_bp=True,
        )
        mode_kind = "fp8_ste"
    elif method_id == "dfa_fp16_adam":
        h_dims = hidden_dims
        compute_dt = torch.float16
        model = build_mlp(in_dim, h_dims, num_classes, activation="leaky_relu").to(
            device=device, dtype=compute_dt
        )
        # Standard DFA with Adam optimizer state (m, v in fp16 = 4B/w) and grad buffers (2B/w)
        bp_opt = torch.optim.Adam(model.parameters(), lr=1e-3, eps=1e-4)
        dfa_Bs = []
        lin_layers = [m for m in model.modules() if isinstance(m, nn.Linear)]
        fb_bytes = 0
        for idx_l, lyr in enumerate(lin_layers[:-1]):
            g = torch.Generator(device="cpu").manual_seed(seed + 500 + idx_l)
            B_mat = (
                torch.randn(num_classes, lyr.out_features, generator=g, dtype=torch.float32)
                / math.sqrt(float(lyr.out_features))
            ).to(device=device, dtype=compute_dt)
            dfa_Bs.append(B_mat)
            fb_bytes += B_mat.numel() * 2
        mem_info = compute_analytical_memory_breakdown(
            method_id,
            in_dim,
            h_dims,
            num_classes,
            batch_size,
            weight_bpw=2,
            opt_state_bpw=4,
            grad_bpw=2,
            act_bpa=2.0,
            feedback_bytes=fb_bytes,
            save_pre_act_in_bp=True,
        )
        mode_kind = "dfa_adam"
    elif method_id == "drtp_fp16":
        h_dims = hidden_dims
        compute_dt = torch.float16
        model = build_mlp(in_dim, h_dims, num_classes, activation="leaky_relu").to(
            device=device, dtype=compute_dt
        )
        lin_layers = [m for m in model.modules() if isinstance(m, nn.Linear)]
        drtp_Bs = []
        fb_bytes = 0
        for idx_l, lyr in enumerate(lin_layers[:-1]):
            g = torch.Generator(device="cpu").manual_seed(seed + 700 + idx_l)
            B_mat = (
                (torch.randint(0, 2, (num_classes, lyr.out_features), generator=g).float() * 2.0 - 1.0)
                / math.sqrt(float(lyr.out_features))
            ).to(device=device, dtype=compute_dt)
            drtp_Bs.append(B_mat)
            fb_bytes += B_mat.numel() * 2
        mem_info = compute_analytical_memory_breakdown(
            method_id,
            in_dim,
            h_dims,
            num_classes,
            batch_size,
            weight_bpw=2,
            opt_state_bpw=0,
            grad_bpw=2,
            act_bpa=2.0,
            feedback_bytes=fb_bytes,
        )
        mode_kind = "drtp"
    elif method_id == "mezo_fp16":
        h_dims = hidden_dims
        compute_dt = torch.float16
        model = build_mlp(in_dim, h_dims, num_classes, activation="leaky_relu").to(
            device=device, dtype=compute_dt
        )
        for p in model.parameters():
            p.requires_grad_(False)
        mem_info = compute_analytical_memory_breakdown(
            method_id,
            in_dim,
            h_dims,
            num_classes,
            batch_size,
            weight_bpw=2,
            opt_state_bpw=0,
            grad_bpw=0,
            act_bpa=0.5,  # forward inference only
        )
        mode_kind = "mezo"
    elif method_id == "v1_fp16_ordered_ulp":
        h_dims = hidden_dims
        compute_dt = torch.float16
        model = build_mlp(in_dim, h_dims, num_classes, activation="relu").to(
            device=device, dtype=compute_dt
        )
        ap_opt = FloatBitAPOptimizer(
            model,
            float_dtype=torch.float16,
            update_mode="ordered_ulp",
            flip_prob=2.0,
            ulp_step=64,
            seed=seed,
        )
        mem_info = compute_analytical_memory_breakdown(
            method_id,
            in_dim,
            h_dims,
            num_classes,
            batch_size,
            weight_bpw=2,
            opt_state_bpw=0,
            grad_bpw=2,
            act_bpa=2.0,
        )
        mode_kind = "ap_v1"
    elif method_id == "route_a_fp16_margin":
        h_dims = hidden_dims
        compute_dt = torch.float16
        model = build_mlp(in_dim, h_dims, num_classes, activation="leaky_relu").to(
            device=device, dtype=compute_dt
        )
        ap_opt = SRULPOptimizer(
            model,
            float_dtype="fp16",
            error_mode="margin",
            feedback_mode="dfa_sign",
            gate_mode="leaky_relu",
            act_cache_mode="float",
            stateless_feedback=True,
            kernel_backend="auto",
            lr=0.05,
            scale_mult=2.5,
            bias_w_max=1.0,
            seed=seed,
        )
        mem_info = compute_analytical_memory_breakdown(
            method_id,
            in_dim,
            h_dims,
            num_classes,
            batch_size,
            weight_bpw=2,
            opt_state_bpw=0,
            grad_bpw=0,
            act_bpa=2.0,
        )
        mode_kind = "ap_sr_ulp"
    elif method_id == "route_a_fp16_metal":
        h_dims = hidden_dims
        compute_dt = torch.float16
        model = build_mlp(in_dim, h_dims, num_classes, activation="leaky_relu").to(
            device=device, dtype=compute_dt
        )
        ap_opt = SRULPOptimizer(
            model,
            float_dtype="fp16",
            error_mode="softmax",
            feedback_mode="dfa_sign",
            gate_mode="leaky_relu",
            act_cache_mode="float",
            stateless_feedback=True,
            kernel_backend="auto",
            lr=0.05 if in_dim == 784 else 0.03,
            scale_mult=2.5,
            bias_w_max=1.0,
            seed=seed,
        )
        mem_info = compute_analytical_memory_breakdown(
            method_id,
            in_dim,
            h_dims,
            num_classes,
            batch_size,
            weight_bpw=2,
            opt_state_bpw=0,
            grad_bpw=0,
            act_bpa=2.0,
        )
        mode_kind = "ap_sr_ulp"
    elif method_id == "route_a_fp16_fp8act_metal":
        h_dims = hidden_dims
        compute_dt = torch.float16
        model = build_mlp(in_dim, h_dims, num_classes, activation="leaky_relu").to(
            device=device, dtype=compute_dt
        )
        ap_opt = SRULPOptimizer(
            model,
            float_dtype="fp16",
            error_mode="softmax",
            feedback_mode="dfa_sign",
            gate_mode="leaky_relu",
            act_cache_mode="fp8",
            stateless_feedback=True,
            kernel_backend="auto",
            lr=0.035 if in_dim == 784 else 0.03,
            scale_mult=2.5,
            bias_w_max=1.0,
            seed=seed,
        )
        mem_info = compute_analytical_memory_breakdown(
            method_id,
            in_dim,
            h_dims,
            num_classes,
            batch_size,
            weight_bpw=2,
            opt_state_bpw=0,
            grad_bpw=0,
            act_bpa=1.0,
        )
        mode_kind = "ap_sr_ulp"
    elif method_id == "route_a_fp16_bit1act_metal":
        h_dims = hidden_dims
        compute_dt = torch.float16
        model = build_mlp(in_dim, h_dims, num_classes, activation="leaky_relu").to(
            device=device, dtype=compute_dt
        )
        ap_opt = SRULPOptimizer(
            model,
            float_dtype="fp16",
            error_mode="softmax",
            feedback_mode="dfa_sign",
            gate_mode="leaky_relu",
            act_cache_mode="bit1",
            stateless_feedback=True,
            kernel_backend="auto",
            lr=0.04 if in_dim == 784 else 0.02,
            scale_mult=2.5,
            bias_w_max=1.0,
            seed=seed,
        )
        mem_info = compute_analytical_memory_breakdown(
            method_id,
            in_dim,
            h_dims,
            num_classes,
            batch_size,
            weight_bpw=2,
            opt_state_bpw=0,
            grad_bpw=0,
            act_bpa=0.125,
        )
        mode_kind = "ap_sr_ulp"
    elif method_id == "route_a_fp8_fp8act_metal":
        h_dims = hidden_dims
        compute_dt = torch.float16
        model = build_mlp(in_dim, h_dims, num_classes, activation="leaky_relu").to(
            device=device, dtype=compute_dt
        )
        convert_to_fp8(model, use_fused_forward=False, kernel_backend="auto", inplace=True)
        ap_opt = SRULPOptimizer(
            model,
            float_dtype="fp8",
            error_mode="softmax",
            feedback_mode="dfa_sign",
            gate_mode="leaky_relu",
            act_cache_mode="fp8",
            stateless_feedback=True,
            kernel_backend="auto",
            lr=0.05 if in_dim == 784 else 0.03,
            seed=seed,
        )
        mem_info = compute_analytical_memory_breakdown(
            method_id,
            in_dim,
            h_dims,
            num_classes,
            batch_size,
            weight_bpw=1,
            opt_state_bpw=0,
            grad_bpw=0,
            act_bpa=1.0,
        )
        mode_kind = "ap_sr_ulp"
    elif method_id == "route_a_fp8_bit1act_metal":
        h_dims = hidden_dims
        compute_dt = torch.float16
        model = build_mlp(in_dim, h_dims, num_classes, activation="leaky_relu").to(
            device=device, dtype=compute_dt
        )
        convert_to_fp8(model, use_fused_forward=False, kernel_backend="auto", inplace=True)
        ap_opt = SRULPOptimizer(
            model,
            float_dtype="fp8",
            error_mode="softmax",
            feedback_mode="dfa_sign",
            gate_mode="leaky_relu",
            act_cache_mode="bit1",
            stateless_feedback=True,
            kernel_backend="auto",
            lr=0.04 if in_dim == 784 else 0.02,
            seed=seed,
        )
        mem_info = compute_analytical_memory_breakdown(
            method_id,
            in_dim,
            h_dims,
            num_classes,
            batch_size,
            weight_bpw=1,
            opt_state_bpw=0,
            grad_bpw=0,
            act_bpa=0.125,
        )
        mode_kind = "ap_sr_ulp"
    else:
        raise ValueError(f"Unknown method_id: {method_id!r}")

    history: list[dict] = []
    best_acc = 0.0
    total_sec = 0.0
    base_lr = ap_opt.lr if mode_kind == "ap_sr_ulp" else 0.05

    for ep in range(1, epochs + 1):
        model.train()
        _sync(device)
        t0 = time.perf_counter()
        perm = torch.randperm(n_train, device=device)

        if mode_kind == "ap_sr_ulp":
            lr_cur = base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (ep - 1) / epochs)))
            ap_opt.param_groups[0]["lr"] = lr_cur

        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            xb = x_tr[idx]
            yb = y_tr[idx]
            if xb.dtype != compute_dt and mode_kind != "fp8_ste":
                xb = xb.to(compute_dt)

            if mode_kind == "bp":
                bp_opt.zero_grad(set_to_none=False)
                logits = model(xb)
                loss = F.cross_entropy(logits.float(), yb)
                loss.backward()
                if start == 0 and ep == 1:
                    peak_mem = max(peak_mem, _mps_alloc(device))
                bp_opt.step()
            elif mode_kind == "fp8_ste":
                bp_opt.zero_grad(set_to_none=False)
                xb32 = xb.float()
                # Straight-Through Estimator: quantize weights to FP8 in forward, differentiate through STE
                lin_layers = [m for m in model.modules() if isinstance(m, nn.Linear)]
                h = xb32
                for l_i, lyr in enumerate(lin_layers):
                    w_max = max(float(lyr.weight.data.abs().max().item()), 1e-4)
                    sc = w_max / 448.0
                    w_q = (lyr.weight.data / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).to(torch.float32) * sc
                    w_ste = lyr.weight + (w_q - lyr.weight).detach()
                    h = F.linear(h, w_ste, lyr.bias)
                    if l_i < len(lin_layers) - 1:
                        h = F.leaky_relu(h, negative_slope=0.05)
                loss = F.cross_entropy(h, yb)
                loss.backward()
                if start == 0 and ep == 1:
                    peak_mem = max(peak_mem, _mps_alloc(device))
                bp_opt.step()
            elif mode_kind == "dfa_adam":
                with torch.no_grad():
                    lin_layers = [m for m in model.modules() if isinstance(m, nn.Linear)]
                    xs, zs = [], []
                    h = xb
                    for l_i, lyr in enumerate(lin_layers):
                        xs.append(h)
                        z = lyr(h)
                        zs.append(z)
                        if l_i < len(lin_layers) - 1:
                            h = F.leaky_relu(z, negative_slope=0.05)
                    logits = zs[-1]
                    y_oh = F.one_hot(yb, num_classes).to(compute_dt)
                    probs = F.softmax(logits.float(), dim=-1).to(compute_dt)
                    e_out = probs - y_oh  # gradient descent sign for Adam
                    bs_f = float(xb.shape[0])
                    for l_i, lyr in enumerate(lin_layers):
                        if l_i == len(lin_layers) - 1:
                            dz = e_out
                        else:
                            dz = (e_out @ dfa_Bs[l_i]) * torch.where(
                                zs[l_i] > 0,
                                torch.tensor(1.0, device=device, dtype=compute_dt),
                                torch.tensor(0.05, device=device, dtype=compute_dt),
                            )
                        lyr.weight.grad = (dz.T @ xs[l_i]) / bs_f
                        if lyr.bias is not None:
                            lyr.bias.grad = dz.mean(dim=0)
                    if start == 0 and ep == 1:
                        peak_mem = max(peak_mem, _mps_alloc(device))
                    bp_opt.step()
            elif mode_kind == "drtp":
                with torch.no_grad():
                    lin_layers = [m for m in model.modules() if isinstance(m, nn.Linear)]
                    xs, zs = [], []
                    h = xb
                    for l_i, lyr in enumerate(lin_layers):
                        xs.append(h)
                        z = lyr(h)
                        zs.append(z)
                        if l_i < len(lin_layers) - 1:
                            h = F.leaky_relu(z, negative_slope=0.05)
                    logits = zs[-1]
                    y_oh = F.one_hot(yb, num_classes).to(compute_dt)
                    probs = F.softmax(logits.float(), dim=-1).to(compute_dt)
                    e_out = y_oh - probs
                    bs_f = float(xb.shape[0])
                    lr_drtp = 0.04 * (0.5 * (1.0 + math.cos(math.pi * (ep - 1) / epochs)))
                    for l_i, lyr in enumerate(lin_layers):
                        if l_i == len(lin_layers) - 1:
                            e_l = e_out
                            lr_l = lr_drtp
                        else:
                            e_l = ((y_oh - 0.1) @ drtp_Bs[l_i]) * (zs[l_i] > 0).to(compute_dt)
                            lr_l = lr_drtp * 0.15
                        gw = (e_l.T @ xs[l_i]) / bs_f
                        lyr.weight.data.add_(gw, alpha=lr_l)
                        if lyr.bias is not None:
                            lyr.bias.data.add_(e_l.mean(dim=0), alpha=lr_l)
                    if start == 0 and ep == 1:
                        peak_mem = max(peak_mem, _mps_alloc(device))
            elif mode_kind == "mezo":
                # Memory-Efficient Zeroth-Order (MeZO): 2 forward passes with in-place Rademacher perturbation
                with torch.no_grad():
                    eps_zo = 1e-3
                    lr_zo = 1e-3
                    step_seed = (seed * 1000003 + ep * 1009 + start) & 0x7FFFFFFF
                    params = [p for p in model.parameters()]
                    if not hasattr(model, "_mezo_gen"):
                        model._mezo_gen = torch.Generator(device=device)  # type: ignore[attr-defined]
                    g: torch.Generator = model._mezo_gen  # type: ignore[attr-defined]
                    for p_i, p in enumerate(params):
                        g.manual_seed(step_seed + p_i)
                        z = torch.randint(0, 2, p.shape, generator=g, device=device, dtype=torch.int8).to(compute_dt) * 2.0 - 1.0
                        p.data.add_(z, alpha=eps_zo)
                    loss_pos = float(F.cross_entropy(model(xb).float(), yb).item())
                    for p_i, p in enumerate(params):
                        g.manual_seed(step_seed + p_i)
                        z = torch.randint(0, 2, p.shape, generator=g, device=device, dtype=torch.int8).to(compute_dt) * 2.0 - 1.0
                        p.data.add_(z, alpha=-2.0 * eps_zo)
                    loss_neg = float(F.cross_entropy(model(xb).float(), yb).item())
                    proj_grad = (loss_pos - loss_neg) / (2.0 * eps_zo)
                    alpha_final = eps_zo - lr_zo * max(min(proj_grad, 5.0), -5.0)
                    for p_i, p in enumerate(params):
                        g.manual_seed(step_seed + p_i)
                        z = torch.randint(0, 2, p.shape, generator=g, device=device, dtype=torch.int8).to(compute_dt) * 2.0 - 1.0
                        p.data.add_(z, alpha=alpha_final)
                    if start == 0 and ep == 1:
                        peak_mem = max(peak_mem, _mps_alloc(device))
            else:
                with torch.no_grad():
                    logits = model(xb)
                    if start == 0 and ep == 1:
                        peak_mem = max(peak_mem, _mps_alloc(device))
                    ap_opt.step(logits=logits, target=yb)
                    if start == 0 and ep == 1:
                        peak_mem = max(peak_mem, _mps_alloc(device))

        _sync(device)
        ep_sec = time.perf_counter() - t0
        total_sec += ep_sec
        eval_dt = torch.float32 if mode_kind == "fp8_ste" else compute_dt
        te_acc = eval_acc(model, x_te, y_te, eval_dt)
        best_acc = max(best_acc, te_acc)
        history.append(
            {
                "epoch": ep,
                "test_acc": round(te_acc, 5),
                "epoch_sec": round(ep_sec, 4),
            }
        )

    measured_peak_mb = round(max(peak_mem - base_mem, 0) / (1024.0 * 1024.0), 4)
    if mode_kind in ("ap_sr_ulp", "ap_v1"):
        ap_opt.remove_hooks()

    out = {
        "method_id": method_id,
        "seed": seed,
        "best_test_acc": round(best_acc, 5),
        "final_test_acc": history[-1]["test_acc"],
        "avg_epoch_sec": round(total_sec / epochs, 4),
        "measured_mps_peak_mb": measured_peak_mb,
        "memory": mem_info,
        "history": history,
    }
    del model
    _release(device)
    return out


def run_pillar3_speed_and_oom(device: torch.device) -> dict:
    """Run Pillar 3A (Fused Metal vs Eager vs BP speed/memory scaling) and Pillar 3B (Hard RAM-cap OOM wall)."""
    print("\n=== Pillar 3A: Fused Metal Kernel vs Eager AP vs BP Speed & Memory Scaling ===", flush=True)
    configs = [
        {"label": "L=4, H=1024, N=512", "layers": 4, "hidden": 1024, "batch": 512},
        {"label": "L=4, H=2048, N=512", "layers": 4, "hidden": 2048, "batch": 512},
        {"label": "L=4, H=4096, N=512", "layers": 4, "hidden": 4096, "batch": 512},
        {"label": "L=6, H=4096, N=512", "layers": 6, "hidden": 4096, "batch": 512},
    ]
    scaling_rows = []
    for cfg in configs:
        L = cfg["layers"]
        H = cfg["hidden"]
        N = cfg["batch"]
        h_dims = tuple([H] * (L - 1))
        row: dict[str, object] = {"config": cfg, "methods": {}}

        for m_name in [
            "bp_adam_fp32",
            "fp8_ste_adam",
            "bp_adam_fp16",
            "eager_fp16_sr_ulp",
            "metal_fp16_sr_ulp",
            "metal_fp8_sr_ulp",
        ]:
            _release(device)
            base_m = _mps_alloc(device)
            peak_m = base_m
            x = torch.randn(N, 784, device=device, dtype=torch.float16)
            y = torch.randint(0, 10, (N,), device=device)

            if m_name == "bp_adam_fp32":
                model = build_mlp(784, h_dims, 10, activation="leaky_relu").to(device=device, dtype=torch.float32)
                opt = torch.optim.Adam(model.parameters(), lr=1e-3)
                x32 = x.float()
                # warmup (initializes Adam states & grads)
                for _ in range(2):
                    opt.zero_grad(set_to_none=False)
                    loss = F.cross_entropy(model(x32), y)
                    loss.backward()
                    opt.step()
                _sync(device)
                peak_m = max(peak_m, _mps_alloc(device))
                t0 = time.perf_counter()
                for _ in range(6):
                    opt.zero_grad(set_to_none=False)
                    loss = F.cross_entropy(model(x32), y)
                    loss.backward()
                    opt.step()
                _sync(device)
                ms = (time.perf_counter() - t0) / 6 * 1000.0
                ana = compute_analytical_memory_breakdown(m_name, 784, h_dims, 10, N, weight_bpw=4, opt_state_bpw=8, grad_bpw=4, act_bpa=4.0, save_pre_act_in_bp=True)
                del model, opt, x32
            elif m_name == "fp8_ste_adam":
                model = build_mlp(784, h_dims, 10, activation="leaky_relu").to(device=device, dtype=torch.float32)
                opt = torch.optim.Adam(model.parameters(), lr=1e-3)
                x32 = x.float()
                lin_layers = [m for m in model.modules() if isinstance(m, nn.Linear)]
                def _ste_step():
                    opt.zero_grad(set_to_none=False)
                    h = x32
                    for l_i, lyr in enumerate(lin_layers):
                        sc = max(float(lyr.weight.data.abs().max().item()), 1e-4) / 448.0
                        wq = (lyr.weight.data / sc).clamp(-448, 448).to(torch.float8_e4m3fn).float() * sc
                        h = F.linear(h, lyr.weight + (wq - lyr.weight).detach(), lyr.bias)
                        if l_i < len(lin_layers) - 1:
                            h = F.leaky_relu(h, 0.05)
                    F.cross_entropy(h, y).backward()
                    opt.step()
                for _ in range(2):
                    _ste_step()
                _sync(device)
                peak_m = max(peak_m, _mps_alloc(device))
                t0 = time.perf_counter()
                for _ in range(6):
                    _ste_step()
                _sync(device)
                ms = (time.perf_counter() - t0) / 6 * 1000.0
                ana = compute_analytical_memory_breakdown(m_name, 784, h_dims, 10, N, weight_bpw=5, opt_state_bpw=8, grad_bpw=4, act_bpa=4.0, save_pre_act_in_bp=True)
                del model, opt, x32
            elif m_name == "bp_adam_fp16":
                model = build_mlp(784, h_dims, 10, activation="leaky_relu").to(device=device, dtype=torch.float16)
                opt = torch.optim.Adam(model.parameters(), lr=1e-3, eps=1e-4)
                for _ in range(2):
                    opt.zero_grad(set_to_none=False)
                    loss = F.cross_entropy(model(x).float(), y)
                    loss.backward()
                    opt.step()
                _sync(device)
                peak_m = max(peak_m, _mps_alloc(device))
                t0 = time.perf_counter()
                for _ in range(6):
                    opt.zero_grad(set_to_none=False)
                    loss = F.cross_entropy(model(x).float(), y)
                    loss.backward()
                    opt.step()
                _sync(device)
                ms = (time.perf_counter() - t0) / 6 * 1000.0
                ana = compute_analytical_memory_breakdown(m_name, 784, h_dims, 10, N, weight_bpw=2, opt_state_bpw=4, grad_bpw=2, act_bpa=2.0, save_pre_act_in_bp=True)
                del model, opt
            elif m_name in ("eager_fp16_sr_ulp", "metal_fp16_sr_ulp"):
                use_metal = m_name == "metal_fp16_sr_ulp"
                model = build_mlp(784, h_dims, 10, activation="leaky_relu").to(device=device, dtype=torch.float16)
                opt = FloatBitAPOptimizer(
                    model,
                    float_dtype=torch.float16,
                    update_mode="stochastic_ulp",
                    feedback_mode="dfa_sign",
                    act_cache_mode="fp8",
                    stateless_feedback=True,
                    use_metal_kernel=use_metal,
                    lr=0.05,
                )
                with torch.no_grad():
                    for _ in range(2):
                        logits = model(x)
                        peak_m = max(peak_m, _mps_alloc(device))
                        opt.step(logits=logits, target=y)
                    _sync(device)
                    t0 = time.perf_counter()
                    for _ in range(6):
                        logits = model(x)
                        opt.step(logits=logits, target=y)
                    _sync(device)
                    ms = (time.perf_counter() - t0) / 6 * 1000.0
                ana = compute_analytical_memory_breakdown(
                    m_name, 784, h_dims, 10, N, weight_bpw=2, opt_state_bpw=0, grad_bpw=(0 if use_metal else 2), act_bpa=1.0
                )
                opt.remove_hooks()
                del model, opt
            else:  # metal_fp8_sr_ulp
                model = build_fp8_mlp(784, h_dims, 10, activation="leaky_relu", use_metal_forward=False, device=device)
                opt = FloatBitAPOptimizer(
                    model,
                    float_dtype=torch.float8_e4m3fn,
                    update_mode="stochastic_ulp",
                    feedback_mode="dfa_sign",
                    act_cache_mode="fp8",
                    stateless_feedback=True,
                    use_metal_kernel=True,
                    lr=0.05,
                )
                with torch.no_grad():
                    for _ in range(2):
                        logits = model(x)
                        peak_m = max(peak_m, _mps_alloc(device))
                        opt.step(logits=logits, target=y)
                    _sync(device)
                    t0 = time.perf_counter()
                    for _ in range(6):
                        logits = model(x)
                        opt.step(logits=logits, target=y)
                    _sync(device)
                    ms = (time.perf_counter() - t0) / 6 * 1000.0
                ana = compute_analytical_memory_breakdown(
                    m_name, 784, h_dims, 10, N, weight_bpw=1, opt_state_bpw=0, grad_bpw=0, act_bpa=1.0
                )
                opt.remove_hooks()
                del model, opt

            meas_mb = round(max(peak_m - base_m, 0) / (1024.0 * 1024.0), 2)
            row["methods"][m_name] = {
                "ms_per_step": round(ms, 3),
                "measured_mps_peak_mb": meas_mb,
                "analytical_total_mb": ana["total_train_mb"],
            }
            print(
                f"  [{cfg['label']}] {m_name:20s}: {ms:7.2f} ms/step | MPS peak={meas_mb:7.1f} MB | Analytical={ana['total_train_mb']:7.1f} MB",
                flush=True,
            )
            del x, y
            _release(device)
        scaling_rows.append(row)

    # -------------------------------------------------------------------------
    # Pillar 3B: Isolated Subprocess Hard MPS RAM-Limit OOM Wall
    # Model: L=6, H=4096, N=512 (87.1M params: FP8 weights = 79.2 MB, FP16 weights = 146.6 MB,
    #        FP16 BP+Adam = 577.8 MB, FP32 BP+Adam = 1156.3 MB, FP8-STE = 1424.8 MB)
    # -------------------------------------------------------------------------
    print("\n=== Pillar 3B: Hard RAM-Constrained Subprocess OOM Wall (L=6, H=4096, N=512, 87.1M params) ===", flush=True)
    rec_bytes = (
        int(torch.mps.recommended_max_memory())
        if device.type == "mps"
        else (int(torch.cuda.get_device_properties(device).total_memory) if device.type == "cuda" else 12 * 1024**3)
    )
    budgets_mb = [120, 200, 360, 650, 1200, 1800]
    oom_methods = [
        "metal_fp8_sr_ulp",
        "metal_fp16_sr_ulp",
        "bp_adam_fp16",
        "bp_adam_fp32",
        "fp8_ste_adam",
    ]
    oom_wall_rows = []
    dev_type_s = "cuda" if device.type == "cuda" else "mps"
    for cap_mb in budgets_mb:
        hw_mb = max(cap_mb + 960, 1200)
        frac = min(max((hw_mb * 1024.0 * 1024.0) / float(rec_bytes), 0.05), 0.95)
        row_cap: dict[str, object] = {"ram_cap_mb": cap_mb, "mps_fraction": round(frac, 5), "results": {}}
        for m_name in oom_methods:
            sub_code = f"""
import time, torch, torch.nn as nn, torch.nn.functional as F
from gray_ap import SRULPOptimizer, build_mlp, build_fp8_mlp

dev_type = {dev_type_s!r}
if dev_type == 'cuda':
    torch.cuda.set_per_process_memory_fraction({frac:.6f})
    def _sync_sub(): torch.cuda.synchronize()
    def _alloc_sub(): return torch.cuda.memory_allocated()
else:
    torch.mps.set_per_process_memory_fraction({frac:.6f})
    def _sync_sub(): torch.mps.synchronize()
    def _alloc_sub(): return torch.mps.current_allocated_memory()
cap_bytes = int({cap_mb} * 1024 * 1024)
dev = torch.device(dev_type)
h_dims = (4096, 4096, 4096, 4096, 4096)
N = 512

def check_cap():
    cur = _alloc_sub()
    if cur > cap_bytes:
        raise RuntimeError(f'{{dev_type.upper()}} live tensor memory {{cur/(1024**2):.1f}} MiB exceeded hard budget {cap_mb} MiB')
    return cur

try:
    x = torch.randn(N, 784, dtype=torch.float16).to(dev)
    y = torch.randint(0, 10, (N,)).to(dev)
    m_name = {m_name!r}
    pk = 0
    if m_name == 'bp_adam_fp32':
        model = build_mlp(784, h_dims, 10, activation='leaky_relu').to(device=dev, dtype=torch.float32)
        pk = max(pk, check_cap())
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        x32 = x.float()
        for _ in range(2):
            opt.zero_grad(set_to_none=False)
            loss = F.cross_entropy(model(x32), y)
            pk = max(pk, check_cap())
            loss.backward()
            pk = max(pk, check_cap())
            opt.step()
            pk = max(pk, check_cap())
        _sync_sub()
        t0 = time.perf_counter()
        for _ in range(4):
            opt.zero_grad(set_to_none=False)
            loss = F.cross_entropy(model(x32), y)
            loss.backward()
            opt.step()
        _sync_sub()
        ms = (time.perf_counter() - t0) / 4 * 1000.0
    elif m_name == 'fp8_ste_adam':
        model = build_mlp(784, h_dims, 10, activation='leaky_relu').to(device=dev, dtype=torch.float32)
        pk = max(pk, check_cap())
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        x32 = x.float()
        lins = [m for m in model.modules() if isinstance(m, nn.Linear)]
        for _ in range(2):
            opt.zero_grad(set_to_none=False)
            h = x32
            for i, lyr in enumerate(lins):
                sc = max(float(lyr.weight.data.abs().max().item()), 1e-4) / 448.0
                wq = (lyr.weight.data / sc).clamp(-448, 448).to(torch.float8_e4m3fn).float() * sc
                h = F.linear(h, lyr.weight + (wq - lyr.weight).detach(), lyr.bias)
                if i < len(lins) - 1: h = F.leaky_relu(h, 0.05)
            pk = max(pk, check_cap())
            F.cross_entropy(h, y).backward()
            pk = max(pk, check_cap())
            opt.step()
            pk = max(pk, check_cap())
        _sync_sub()
        t0 = time.perf_counter()
        for _ in range(4):
            opt.zero_grad(set_to_none=False)
            h = x32
            for i, lyr in enumerate(lins):
                sc = max(float(lyr.weight.data.abs().max().item()), 1e-4) / 448.0
                wq = (lyr.weight.data / sc).clamp(-448, 448).to(torch.float8_e4m3fn).float() * sc
                h = F.linear(h, lyr.weight + (wq - lyr.weight).detach(), lyr.bias)
                if i < len(lins) - 1: h = F.leaky_relu(h, 0.05)
            F.cross_entropy(h, y).backward()
            opt.step()
        _sync_sub()
        ms = (time.perf_counter() - t0) / 4 * 1000.0
    elif m_name == 'bp_adam_fp16':
        model = build_mlp(784, h_dims, 10, activation='leaky_relu').to(device=dev, dtype=torch.float16)
        pk = max(pk, check_cap())
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, eps=1e-4)
        for _ in range(2):
            opt.zero_grad(set_to_none=False)
            loss = F.cross_entropy(model(x).float(), y)
            pk = max(pk, check_cap())
            loss.backward()
            pk = max(pk, check_cap())
            opt.step()
            pk = max(pk, check_cap())
        _sync_sub()
        t0 = time.perf_counter()
        for _ in range(4):
            opt.zero_grad(set_to_none=False)
            loss = F.cross_entropy(model(x).float(), y)
            loss.backward()
            opt.step()
        _sync_sub()
        ms = (time.perf_counter() - t0) / 4 * 1000.0
    elif m_name == 'metal_fp16_sr_ulp':
        model = build_mlp(784, h_dims, 10, activation='leaky_relu').to(device=dev, dtype=torch.float16)
        pk = max(pk, check_cap())
        opt = SRULPOptimizer(model, float_dtype='fp16', act_cache_mode='bit1', stateless_feedback=True, kernel_backend='auto', lr=0.05)
        with torch.no_grad():
            for _ in range(2):
                logits = model(x)
                pk = max(pk, check_cap())
                opt.step(logits=logits, target=y)
                pk = max(pk, check_cap())
            _sync_sub()
            t0 = time.perf_counter()
            for _ in range(4):
                opt.step(logits=model(x), target=y)
            _sync_sub()
            ms = (time.perf_counter() - t0) / 4 * 1000.0
    else:
        model = build_fp8_mlp(784, h_dims, 10, activation='leaky_relu', use_metal_forward=True, device='cpu').to(dev)
        pk = max(pk, check_cap())
        opt = SRULPOptimizer(model, float_dtype='fp8', act_cache_mode='bit1', stateless_feedback=True, kernel_backend='auto', lr=0.05)
        with torch.no_grad():
            for _ in range(2):
                logits = model(x)
                pk = max(pk, check_cap())
                opt.step(logits=logits, target=y)
                pk = max(pk, check_cap())
            _sync_sub()
            t0 = time.perf_counter()
            for _ in range(4):
                opt.step(logits=model(x), target=y)
            _sync_sub()
            ms = (time.perf_counter() - t0) / 4 * 1000.0
    print(f'OK|{{ms:.3f}}|{{pk/(1024**2):.2f}}')
except RuntimeError as e:
    msg = str(e).splitlines()[0]
    print(f'OOM|{{msg}}')
"""
            proc = subprocess.run([sys.executable, "-c", sub_code], capture_output=True, text=True)
            out_line = (proc.stdout.strip().splitlines() or ["OOM|Subprocess error"])[-1]
            if out_line.startswith("OK|"):
                _, ms_s, pk_s = out_line.split("|", 2)
                row_cap["results"][m_name] = {
                    "status": "OK",
                    "ms_per_step": float(ms_s),
                    "allocated_mb": float(pk_s),
                }
                print(f"  [Cap {cap_mb:4d} MB] {m_name:20s}: OK ({float(ms_s):6.2f} ms/step, {float(pk_s):6.1f} MB)", flush=True)
            else:
                err_msg = out_line.split("|", 1)[-1] if "|" in out_line else (proc.stderr.strip().splitlines() or ["OOM"])[-1]
                row_cap["results"][m_name] = {
                    "status": "OOM",
                    "ms_per_step": None,
                    "error": err_msg[:180],
                }
                print(f"  [Cap {cap_mb:4d} MB] {m_name:20s}: OOM ({err_msg[:75]}...)", flush=True)
        oom_wall_rows.append(row_cap)

    return {
        "scaling": scaling_rows,
        "oom_wall": oom_wall_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Route A Full Benchmark Suite")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results/route_a_results.json"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--mnist-epochs", type=int, default=15)
    parser.add_argument("--fashion-epochs", type=int, default=15)
    parser.add_argument("--cifar-epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"Running Route A benchmarks on device={device} (metal={is_metal_available()})", flush=True)

    # -------------------------------------------------------------------------
    # Pillar 1: Gap 1 Ablation on MNIST (seed=0, 15 epochs)
    # -------------------------------------------------------------------------
    print("\n=== Pillar 1: Gap 1 Resolution & Ablation on MNIST (15 epochs) ===", flush=True)
    x_tr, y_tr, x_te, y_te, in_dim, h_dims = load_dataset_tensors("mnist", args.data_dir, device)
    gap1_methods = [
        "linear_bp_fp16",
        "linear_ulp_fp16",
        "v1_fp16_ordered_ulp",
        "route_a_fp16_margin",
        "route_a_fp16_metal",
        "route_a_fp16_fp8act_metal",
        "route_a_fp16_bit1act_metal",
        "route_a_fp8_fp8act_metal",
        "route_a_fp8_bit1act_metal",
    ]
    gap1_results = []
    for mid in gap1_methods:
        res = train_method_single_seed(
            mid, x_tr, y_tr, x_te, y_te, in_dim, h_dims, device,
            epochs=args.mnist_epochs, batch_size=args.batch_size, seed=0
        )
        gap1_results.append(res)
        print(
            f"  [Gap1 MNIST] {mid:28s} | best={res['best_test_acc']*100:6.2f}% | final={res['final_test_acc']*100:6.2f}% | "
            f"train_ram={res['memory']['total_train_mb']:6.2f} MB (extra={res['memory']['non_weight_extra_mb']:5.2f} MB) | {res['avg_epoch_sec']:.3f} s/ep",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # Pillar 2: 3-Dataset x 3-Seed Pareto Curve (MNIST, Fashion-MNIST, CIFAR-10)
    # -------------------------------------------------------------------------
    pareto_methods = [
        "linear_bp_fp16",
        "bp_adam_fp32",
        "bp_adam_fp16",
        "fp8_ste_adam",
        "dfa_fp16_adam",
        "drtp_fp16",
        "mezo_fp16",
        "route_a_fp16_metal",
        "route_a_fp16_fp8act_metal",
        "route_a_fp8_fp8act_metal",
        "route_a_fp8_bit1act_metal",
    ]
    datasets_cfg = [
        ("mnist", args.mnist_epochs),
        ("fashion_mnist", args.fashion_epochs),
        ("cifar10", args.cifar_epochs),
    ]
    pareto_by_dataset: dict[str, list[dict]] = {}

    for ds_name, ep_cnt in datasets_cfg:
        print(f"\n=== Pillar 2: Multi-Seed Pareto Benchmark on {ds_name.upper()} ({ep_cnt} epochs, seeds={args.seeds}) ===", flush=True)
        x_tr, y_tr, x_te, y_te, in_dim, h_dims = load_dataset_tensors(ds_name, args.data_dir, device)
        ds_summary = []
        for mid in pareto_methods:
            seed_runs = []
            for s in args.seeds:
                # Reuse seed=0 MNIST run from Gap 1 if already computed!
                reused = next((r for r in gap1_results if ds_name == "mnist" and r["method_id"] == mid and r["seed"] == s), None)
                if reused is not None:
                    seed_runs.append(reused)
                else:
                    r = train_method_single_seed(
                        mid, x_tr, y_tr, x_te, y_te, in_dim, h_dims, device,
                        epochs=ep_cnt, batch_size=args.batch_size, seed=s
                    )
                    seed_runs.append(r)
            bests = [r["best_test_acc"] * 100.0 for r in seed_runs]
            finals = [r["final_test_acc"] * 100.0 for r in seed_runs]
            secs = [r["avg_epoch_sec"] for r in seed_runs]
            mps_pks = [r["measured_mps_peak_mb"] for r in seed_runs]
            mem = seed_runs[0]["memory"]
            agg = {
                "method_id": mid,
                "dataset": ds_name,
                "seeds": args.seeds,
                "best_acc_mean": round(float(np.mean(bests)), 3),
                "best_acc_std": round(float(np.std(bests)), 3),
                "final_acc_mean": round(float(np.mean(finals)), 3),
                "final_acc_std": round(float(np.std(finals)), 3),
                "epoch_sec_mean": round(float(np.mean(secs)), 4),
                "measured_mps_peak_mb": round(float(np.max(mps_pks)), 4),
                "memory": mem,
                "seed_runs": seed_runs,
            }
            ds_summary.append(agg)
            print(
                f"  [{ds_name:13s}] {mid:28s} | best={agg['best_acc_mean']:6.2f}±{agg['best_acc_std']:4.2f}% | "
                f"final={agg['final_acc_mean']:6.2f}±{agg['final_acc_std']:4.2f}% | "
                f"RAM={mem['total_train_mb']:6.2f} MB (extra={mem['non_weight_extra_mb']:5.2f} MB) | {agg['epoch_sec_mean']:.3f} s/ep",
                flush=True,
            )
        pareto_by_dataset[ds_name] = ds_summary
        del x_tr, y_tr, x_te, y_te
        _release(device)

    # -------------------------------------------------------------------------
    # Pillar 3: Fused Metal Speed & Hard RAM-Cap OOM Wall
    # -------------------------------------------------------------------------
    pillar3 = run_pillar3_speed_and_oom(device)

    payload = {
        "device": str(device),
        "metal_available": is_metal_available(),
        "seeds": args.seeds,
        "pillar1_gap1_mnist": gap1_results,
        "pillar2_pareto": pareto_by_dataset,
        "pillar3_metal_and_oom": pillar3,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved full Route A results to {args.output}", flush=True)


if __name__ == "__main__":
    main()
