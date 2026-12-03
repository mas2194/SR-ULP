"""Tests for inverse-temperature w_max(t) annealing and coupled eff_lr step-cap cooling."""

from __future__ import annotations

import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
import torch
import torch.nn as nn

from gray_ap import SRULPOptimizer, audit_autograd_purity, convert_to_fp8


def _device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _tiny_mlp(device: torch.device, dtype: torch.dtype = torch.float16) -> nn.Sequential:
    torch.manual_seed(0)
    return nn.Sequential(
        nn.Linear(64, 128, dtype=dtype, device=device),
        nn.LeakyReLU(0.05),
        nn.Linear(128, 32, dtype=dtype, device=device),
    )


def test_wmax_annealing_validation_errors() -> None:
    dev = torch.device("cpu")
    m = _tiny_mlp(dev, dtype=torch.float32)

    with pytest.raises(ValueError, match="wmax_schedule"):
        SRULPOptimizer(m, float_dtype="fp32", wmax_schedule="invalid")
    with pytest.raises(ValueError, match="anneal_steps"):
        SRULPOptimizer(m, float_dtype="fp32", wmax_schedule="cosine", anneal_steps=0)
    with pytest.raises(ValueError, match="anneal_interval"):
        SRULPOptimizer(m, float_dtype="fp32", wmax_schedule="cosine", anneal_interval=0)
    with pytest.raises(ValueError, match="wmax_mult_init"):
        SRULPOptimizer(m, float_dtype="fp32", wmax_schedule="cosine", wmax_mult_init=0.0)
    with pytest.raises(ValueError, match="wmax_mult_final"):
        SRULPOptimizer(m, float_dtype="fp32", wmax_schedule="cosine", wmax_mult_final=-1.0)
    with pytest.raises(ValueError, match="step_cap_init"):
        SRULPOptimizer(m, float_dtype="fp32", step_cap_init=0.0)
    with pytest.raises(ValueError, match="step_cap_final"):
        SRULPOptimizer(m, float_dtype="fp32", step_cap_init=0.1, step_cap_final=0.0)
    with pytest.raises(ValueError, match="tau_init"):
        SRULPOptimizer(m, float_dtype="fp32", tau_init=0.0)
    with pytest.raises(ValueError, match="tau_final"):
        SRULPOptimizer(m, float_dtype="fp32", tau_init=0.85, tau_final=-0.5)


def test_compute_ord_bounds_cpu_matches_device() -> None:
    dev = _device()
    m = _tiny_mlp(dev, dtype=torch.float16)
    for dt in ("fp16", "fp8"):
        opt = SRULPOptimizer(
            m,
            float_dtype=dt,
            kernel_backend="torch",
            wmax_schedule="cosine",
            wmax_mult_init=1.2,
            wmax_mult_final=3.2,
        )
        tables = opt._get_device_tables(dev)
        mm = tables["mag_mask_t"]
        for lim in (0.15, 0.4, 2.5, 100.0):
            o_lo_cpu, o_hi_cpu = opt._compute_ord_bounds_cpu(lim)
            lim_c = min(float(lim), opt._max_finite)
            t_lo = torch.tensor([-lim_c], device=dev, dtype=torch.float32).to(opt.float_dtype).view(opt.signed_dtype)
            t_hi = torch.tensor([lim_c], device=dev, dtype=torch.float32).to(opt.float_dtype).view(opt.signed_dtype)
            o_lo_dev = int(torch.where(t_lo < 0, t_lo ^ mm, t_lo).item())
            o_hi_dev = int(torch.where(t_hi < 0, t_hi ^ mm, t_hi).item())
            assert (o_lo_cpu, o_hi_cpu) == (o_lo_dev, o_hi_dev)
        opt.remove_hooks()


@pytest.mark.parametrize(
    ("prec", "wsm", "backend"),
    [
        ("fp16", "static_tensor", "auto"),
        ("fp8", "static_tensor", "auto"),
        ("fp8", "row_e8m0", "auto"),
        ("fp16", "static_tensor", "torch"),
        ("fp8", "static_tensor", "torch"),
    ],
)
def test_wmax_anneal_progression_purity_and_zero_state(
    prec: str, wsm: str, backend: str
) -> None:
    dev = _device()
    m = _tiny_mlp(dev, dtype=torch.float16)
    if prec == "fp8":
        convert_to_fp8(m, weight_scale_mode=wsm, scale_mult=3.2, inplace=True)

    c0, c1 = 1.2, 3.2
    a0, a1 = 0.06, 0.006
    t0, t1 = 0.85, 1.0
    anneal_steps = 8
    opt = SRULPOptimizer(
        m,
        float_dtype=prec,
        act_cache_mode=("fp8" if prec == "fp8" else "fp16"),
        weight_scale_mode=wsm,
        rescale_interval=4,
        kernel_backend=backend,
        lr=0.22,
        wmax_schedule="cosine",
        wmax_mult_init=c0,
        wmax_mult_final=c1,
        anneal_steps=anneal_steps,
        anneal_interval=1,
        step_cap_init=a0,
        step_cap_final=a1,
        tau_init=t0,
        tau_final=t1,
        seed=0,
    )

    assert opt.extra_state_memory_bytes() == 0

    lyr0 = opt.layers[0]
    st0 = opt.state[lyr0.weight]
    init_amax = float(st0["init_amax"])
    expected_init = max(c0 / math.sqrt(lyr0.in_features), 1.5 * init_amax)
    expected_final = max(c1 / math.sqrt(lyr0.in_features), 1.5 * init_amax)
    assert math.isclose(float(st0["w_max"]), expected_init, rel_tol=1e-5)

    xb = torch.randn(16, 64, device=dev, dtype=torch.float16)
    yb = torch.randint(0, 32, (16,), device=dev)

    # First step satisfies BP-free autograd purity and starts at progress=0.0
    audit = audit_autograd_purity(m, lambda: opt.forward_step(xb, yb))
    assert audit["bp_free_verified"] is True
    assert audit["autograd_tensors_observed"] == 0
    assert math.isclose(float(st0["w_max"]), expected_init, rel_tol=1e-5)
    assert math.isclose(float(opt._current_step_cap() or 0.0), a0, rel_tol=1e-5)

    wmax_trace = [float(st0["w_max"])]
    cap_trace = [float(opt._current_step_cap() or 0.0)]
    for _ in range(anneal_steps):
        lg = opt.forward_step(xb, yb)
        assert torch.isfinite(lg).all()
        wmax_trace.append(float(st0["w_max"]))
        cap_trace.append(float(opt._current_step_cap() or 0.0))

    # Monotonic Tight -> Wide expansion and geometric cooling of step_cap
    assert all(wmax_trace[i] <= wmax_trace[i + 1] + 1e-6 for i in range(len(wmax_trace) - 1))
    assert all(cap_trace[i] >= cap_trace[i + 1] - 1e-6 for i in range(len(cap_trace) - 1))
    assert math.isclose(wmax_trace[-1], expected_final, rel_tol=1e-4)
    assert math.isclose(cap_trace[-1], a1, rel_tol=1e-4)
    assert math.isclose(float(opt.tau), t1, rel_tol=1e-4)

    # Manual progress override works cleanly and clamps existing weights if shrinking
    opt.set_anneal_progress(0.5)
    expected_mid = max((0.5 * (c0 + c1)) / math.sqrt(lyr0.in_features), 1.5 * init_amax)
    assert math.isclose(float(st0["w_max"]), expected_mid, rel_tol=1e-4)
    assert math.isclose(float(opt._current_step_cap() or 0.0), math.sqrt(a0 * a1), rel_tol=1e-4)
    assert math.isclose(float(opt.tau), 0.5 * (t0 + t1), rel_tol=1e-4)

    opt.remove_hooks()


@pytest.mark.parametrize("mode", ["sdfa", "4pillar"])
def test_wmax_anneal_sdfa_and_4pillar(mode: str) -> None:
    dev = _device()
    m = _tiny_mlp(dev, dtype=torch.float16)
    wsm = "row_e8m0" if mode == "4pillar" else "static_tensor"
    convert_to_fp8(m, weight_scale_mode=wsm, scale_mult=2.8, inplace=True)

    c0, c1 = 1.2, 2.8
    a0, a1 = (0.08, 0.008) if mode == "sdfa" else (0.06, 0.005)
    t0, t1 = 0.85, 1.0
    anneal_steps = 6
    extra_kw = (
        {"feedback_mode": "stateless_sign_dfa", "ortho_mode": True}
        if mode == "sdfa"
        else {
            "feedback_mode": "local_jacobian",
            "act_quant_mode": "sr_ulp",
            "act_scale_mode": "dynamic_pot",
            "gate_pack_mode": "bit1",
            "dedup_act_cache": True,
        }
    )
    opt = SRULPOptimizer(
        m,
        float_dtype="fp8",
        act_cache_mode="fp8",
        weight_scale_mode=wsm,
        rescale_interval=3,
        lr=0.48,
        wmax_schedule="cosine",
        wmax_mult_init=c0,
        wmax_mult_final=c1,
        anneal_steps=anneal_steps,
        anneal_interval=1,
        step_cap_init=a0,
        step_cap_final=a1,
        tau_init=t0,
        tau_final=t1,
        seed=0,
        **extra_kw,
    )

    assert opt.extra_state_memory_bytes() == 0
    xb = torch.randn(16, 64, device=dev, dtype=torch.float16)
    yb = torch.randint(0, 32, (16,), device=dev)

    audit = audit_autograd_purity(m, lambda: opt.forward_step(xb, yb))
    assert audit["bp_free_verified"] is True
    assert audit["autograd_tensors_observed"] == 0

    for _ in range(anneal_steps):
        lg = opt.forward_step(xb, yb)
        assert torch.isfinite(lg).all()

    lyr0 = opt.layers[0]
    st0 = opt.state[lyr0.weight]
    expected_final = max(c1 / math.sqrt(lyr0.in_features), 1.5 * float(st0["init_amax"]))
    assert math.isclose(float(st0["w_max"]), expected_final, rel_tol=1e-4)
    assert math.isclose(float(opt._current_step_cap() or 0.0), a1, rel_tol=1e-4)
    assert math.isclose(float(opt.tau), t1, rel_tol=1e-4)
    opt.remove_hooks()

