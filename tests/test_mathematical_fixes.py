"""Unit tests for Phase 1 + Phase 2 mathematical & kernel fixes."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gray_ap import FP8Linear, SRULPOptimizer, convert_to_fp8
from gray_ap.kernels import (
    apply_packed_gate,
    is_metal_available,
    metal_pack_activations_bit2,
    metal_unpack_activations_bit2,
)
from gray_ap.kernels.metal import _prepare_fp16_gemm_inputs


def _exact_gelu_deriv(x: torch.Tensor) -> torch.Tensor:
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    inv_sqrt2pi = 1.0 / math.sqrt(2.0 * math.pi)
    return 0.5 * (1.0 + torch.erf(x * inv_sqrt2)) + x * torch.exp(-0.5 * x * x) * inv_sqrt2pi


def _exact_silu_deriv(x: torch.Tensor) -> torch.Tensor:
    s = torch.sigmoid(x)
    return s * (1.0 + x * (1.0 - s))


def test_bit2_gelu_silu_rmse_and_sign_agreement() -> None:
    torch.manual_seed(0)
    x = torch.randn(4096, 16, dtype=torch.float16)
    e = torch.randn(4096, 16, dtype=torch.float32)

    for gmode, exact_fn, max_rmse, min_cos in [
        ("gelu", _exact_gelu_deriv, 0.125, 0.96),
        ("silu", _exact_silu_deriv, 0.125, 0.96),
    ]:
        packed = metal_pack_activations_bit2(x, gate_mode=gmode)
        assert packed.dtype == torch.uint32
        assert getattr(packed, "_ap_gate_bits", 0) == 2

        unpacked = metal_unpack_activations_bit2(packed, 16, gate_mode=gmode, dtype=torch.float32)
        exact = exact_fn(x.float())
        rmse = float((unpacked - exact).square().mean().sqrt().item())
        cos = float(F.cosine_similarity(unpacked.reshape(1, -1), exact.reshape(1, -1)).item())
        sign_agree = float(((unpacked >= 0) == (exact >= 0)).float().mean().item())
        assert rmse < max_rmse, f"{gmode} bit2 RMSE too high: {rmse}"
        assert cos > min_cos, f"{gmode} bit2 cosine too low: {cos}"
        assert sign_agree > 0.96, f"{gmode} bit2 sign agreement too low: {sign_agree}"

        gated = apply_packed_gate(e, packed, gate_mode=gmode, gate_bits=2)
        assert torch.allclose(gated, e * unpacked, atol=1e-5, rtol=1e-5)


def test_dynamic_pot_fp16_gemm_underflow_and_overflow() -> None:
    # Case 1: B=1024 small softmax-scale errors (e_l ~ 2e-5) + normal x_in (~1.0)
    torch.manual_seed(1)
    B, O, I = 1024, 64, 64
    e_l = torch.randn(B, O, dtype=torch.float32) * 2e-5
    x_in = torch.randn(B, I, dtype=torch.float32)
    e_h, x_h, inv_sc = _prepare_fp16_gemm_inputs(e_l, x_in, B, 1.0)
    assert torch.isfinite(e_h).all() and torch.isfinite(x_h).all()
    assert B * float(e_h.abs().max()) * float(x_h.abs().max()) <= 32768.0 + 1.0
    grad_scaled = torch.matmul(e_h.T, x_h).float() * inv_sc
    grad_ref = (e_l.T @ x_in) / float(B)
    rel_err = float((grad_scaled - grad_ref).norm() / grad_ref.norm().clamp_min(1e-12))
    assert rel_err < 5e-3, f"FP16 GEMM underflow rel_err too high: {rel_err}"

    # Case 2: Large raw FP8 activations (up to [-448, 448]) with small x_scale
    x_fp8_raw = (torch.randn(B, I, dtype=torch.float32) * 180.0).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    e_big = torch.randn(B, O, dtype=torch.float32) * 2.0
    e_h2, x_h2, inv_sc2 = _prepare_fp16_gemm_inputs(e_big, x_fp8_raw, B, 0.005)
    assert torch.isfinite(e_h2).all() and torch.isfinite(x_h2).all()
    assert B * float(e_h2.abs().max()) * float(x_h2.abs().max()) <= 32768.0 + 1.0
    grad_scaled2 = torch.matmul(e_h2.T, x_h2).float() * inv_sc2
    grad_ref2 = (e_big.T @ (x_fp8_raw.float() * 0.005)) / float(B)
    assert torch.isfinite(grad_scaled2).all()
    rel_err2 = float((grad_scaled2 - grad_ref2).norm() / grad_ref2.norm().clamp_min(1e-12))
    assert rel_err2 < 1e-2, f"FP16 GEMM overflow rel_err too high: {rel_err2}"


def _build_tiny_mlp(dtype: torch.dtype, device: torch.device, seed: int = 42) -> nn.Sequential:
    torch.manual_seed(seed)
    layers: list[nn.Module] = []
    dims = [(64, 128), (128, 64), (64, 32)]
    for i, (ind, outd) in enumerate(dims):
        lin = nn.Linear(ind, outd, bias=False).to(device=device, dtype=dtype)
        nn.init.normal_(lin.weight, mean=0.0, std=0.02)
        layers.append(lin)
        if i < len(dims) - 1:
            layers.append(nn.GELU())
    return nn.Sequential(*layers)


def test_universal_rowwise_step_cap_and_unified_lr_wd() -> None:
    dev = torch.device("mps" if is_metal_available() else "cpu")
    for ch_mode in ("none", "row_rms_ema", "sketch_apollo", "adamw"):
        m_py = _build_tiny_mlp(torch.float16, dev, seed=7)
        opt_py = SRULPOptimizer(
            m_py,
            float_dtype="fp8",
            act_cache_mode="fp8",
            gate_mode="gelu",
            gate_pack_mode="bit2",
            feedback_mode="local_jacobian",
            channel_adapt_mode=ch_mode,
            apollo_rank=8,
            lr=0.5,
            weight_decay=0.1,
            ortho_mode=False,
            step_cap_init=0.01,
            step_cap_final=0.01,
            kernel_backend="torch",
            seed=7,
        )
        m_mt = _build_tiny_mlp(torch.float16, dev, seed=7)
        opt_mt = SRULPOptimizer(
            m_mt,
            float_dtype="fp8",
            act_cache_mode="fp8",
            gate_mode="gelu",
            gate_pack_mode="bit2",
            feedback_mode="local_jacobian",
            channel_adapt_mode=ch_mode,
            apollo_rank=8,
            lr=0.5,
            weight_decay=0.1,
            ortho_mode=False,
            step_cap_init=0.01,
            step_cap_final=0.01,
            kernel_backend="metal" if is_metal_available() else "torch",
            seed=7,
        )
        torch.manual_seed(11)
        x = torch.randn(32, 64, device=dev, dtype=torch.float16)
        y = torch.randint(0, 32, (32,), device=dev)

        w0 = opt_py.state[opt_py.layers[0].weight]["storage"].float() * float(
            opt_py.state[opt_py.layers[0].weight]["scale"]
        )
        rs0 = opt_py.state[opt_py.layers[0].weight].get("row_shift")
        if rs0 is not None:
            w0 = w0 * torch.exp2(rs0.float()).unsqueeze(1)
        lo0, hi0 = opt_py._w_rms_bounds(int(opt_py.layers[0].in_features))
        w0_rms = w0.square().mean(dim=1).sqrt().clamp(lo0, hi0)

        out_py = m_py(x)
        opt_py.step(logits=out_py, target=y)
        out_mt = m_mt(x)
        opt_mt.step(logits=out_mt, target=y)

        # Verify Metal vs PyTorch closeness & bounded step_cap across all modes
        for l_py, l_mt in zip(opt_py.layers, opt_mt.layers):
            st_py = opt_py.state[l_py.weight]
            st_mt = opt_mt.state[l_mt.weight]
            w_py = st_py["storage"].float() * float(st_py["scale"])
            w_mt = st_mt["storage"].float() * float(st_mt["scale"])
            if st_py.get("row_shift") is not None:
                w_py = w_py * torch.exp2(st_py["row_shift"].float()).unsqueeze(1)
            if st_mt.get("row_shift") is not None:
                w_mt = w_mt * torch.exp2(st_mt["row_shift"].float()).unsqueeze(1)
            assert torch.isfinite(w_py).all() and torch.isfinite(w_mt).all()
            if is_metal_available():
                cos_w = float(F.cosine_similarity(w_py.reshape(1, -1), w_mt.reshape(1, -1)).item())
                assert cos_w > 0.92, f"{ch_mode} Metal-vs-Torch weight cosine too low: {cos_w}"

        # Row-wise step_cap check on layer 0 (allowing 1-ULP SR slack + lr*wd decay)
        st0_mt = opt_mt.state[opt_mt.layers[0].weight]
        w_mt0 = st0_mt["storage"].float() * float(st0_mt["scale"])
        if st0_mt.get("row_shift") is not None:
            w_mt0 = w_mt0 * torch.exp2(st0_mt["row_shift"].float()).unsqueeze(1)
        dw_row_rms = (w_mt0 - (1.0 - 0.5 * 0.1) * w0).square().mean(dim=1).sqrt()
        assert float(dw_row_rms.mean()) <= 0.025 * float(w0_rms.mean()) + 1e-3, (
            f"{ch_mode} row-wise step_cap failed: dw_rms={float(dw_row_rms.mean()):.5f}"
        )


def test_sketch_apollo_lm_head_stability_and_memory_budget() -> None:
    dev = torch.device("mps" if is_metal_available() else "cpu")
    torch.manual_seed(3)
    h1 = nn.Linear(1024, 2048, bias=False).to(device=dev, dtype=torch.float16)
    act = nn.GELU()
    lm_head = nn.Linear(2048, 12288, bias=False).to(device=dev, dtype=torch.float16)
    for lyr in (h1, lm_head):
        nn.init.normal_(lyr.weight, mean=0.0, std=0.02)
    model = nn.Sequential(h1, act, lm_head)
    convert_to_fp8(model)

    fp8_layers = [m for m in model.modules() if isinstance(m, FP8Linear)]
    assert len(fp8_layers) == 2

    opt = SRULPOptimizer(
        model,
        float_dtype="fp8",
        act_cache_mode="fp8",
        gate_mode="gelu",
        gate_pack_mode="bit2",
        feedback_mode="local_jacobian",
        channel_adapt_mode="sketch_apollo",
        apollo_rank=16,
        lr=4e-4,
        weight_decay=0.05,
        seed=3,
    )
    st_head = opt.state[fp8_layers[1].weight]
    assert st_head["ap_is_vocab"] is True
    assert st_head["ap_left"] is False
    assert "ap_m" not in st_head
    assert st_head["ap_t_row"].shape == (12288,)
    assert st_head["ap_t_row"].dtype == torch.int32
    assert st_head["ap_v"].shape == (16, 12288)
    assert st_head["ap_v"].dtype == torch.float32
    assert opt.state[fp8_layers[0].weight]["ap_is_vocab"] is False
    assert opt.state[fp8_layers[0].weight]["ap_m"].dtype == torch.float32

    n_params = sum(int(p.numel()) for p in model.parameters())
    bytes_per_param = opt.extra_state_memory_bytes() / float(n_params)
    assert bytes_per_param < 0.08, f"Expected Sketch-APOLLO extra state <0.08 B/p, got {bytes_per_param:.4f}"

    for mom_dt in ("bfloat16", "bfloat16_sr"):
        opt_bf = SRULPOptimizer(
            model,
            float_dtype="fp8",
            act_cache_mode="fp8",
            gate_mode="gelu",
            gate_pack_mode="bit2",
            feedback_mode="local_jacobian",
            channel_adapt_mode="sketch_apollo",
            apollo_rank=16,
            apollo_moment_dtype=mom_dt,
            lr=4e-4,
            weight_decay=0.05,
            seed=3,
        )
        assert opt_bf.state[fp8_layers[1].weight]["ap_v"].dtype == torch.bfloat16
        assert opt_bf.state[fp8_layers[0].weight]["ap_m"].dtype == torch.bfloat16
        opt_bf.remove_hooks()

    x = torch.randn(16, 1024, device=dev, dtype=torch.float16)
    y = torch.randint(0, 12288, (16,), device=dev)
    losses = []
    for _ in range(10):
        lg = model(x)
        losses.append(float(F.cross_entropy(lg.float(), y).item()))
        opt.step(logits=lg, target=y)
    w_head = st_head["storage"].float() * float(st_head["scale"])
    assert torch.isfinite(w_head).all()
    assert losses[-1] < losses[0], f"Expected decreasing loss with lm_head APOLLO, got {losses[0]:.4f} -> {losses[-1]:.4f}"


def test_probe_70m_alignment_single_gate_and_metrics_schema(monkeypatch: pytest.MonkeyPatch) -> None:
    import experiments.benchmark_fineweb_edu_1b as bm

    dev = torch.device("mps" if is_metal_available() else "cpu")
    orig_build = bm.build_pythia_fineweb_model
    monkeypatch.setattr(
        bm,
        "build_pythia_fineweb_model",
        lambda _sc, **kw: orig_build("pythia-70m", **kw),
    )

    torch.manual_seed(5)
    xb = torch.randint(0, 50304, (2, 32), device=dev)
    yb = torch.randint(0, 50304, (2, 32), device=dev)

    h_sdfa = bm.build_fineweb_method(
        "sr_ulp_sdfa_subspace_fp8_anneal", "pythia-70m", lr=0.05, device=dev, seed=0, total_steps=20
    )
    try:
        opt_s = h_sdfa.opt_ap
        assert opt_s is not None
        assert opt_s.gate_mode == "gelu"
        assert opt_s.gate_pack_mode == "bit2"
        h_sdfa.model.train()
        with torch.no_grad():
            orig_pm = opt_s.parallel_mode
            opt_s.parallel_mode = "none"
            lg = h_sdfa.model(xb, use_cache=False).logits.reshape(-1, 50304)
            opt_s.parallel_mode = orig_pm
            e_out, _ = opt_s._prepare_targets_and_e_out(lg, yb)
            e_sub = opt_s._project_sdfa_subspace(e_out, torch.float32)
            sdfa_lerrs = opt_s._subspace_dfa_hidden_errors(
                e_sub, list(range(len(opt_s.layers) - 1)), torch.float32
            )
            gated_idxs = [
                i for i in range(len(opt_s.layers) - 1)
                if opt_s._gate_from_cache(opt_s._cache, opt_s.layers[i], dev).numel() > 0
            ]
            assert len(gated_idxs) > 0
            g_idx = gated_idxs[0]
            raw_e = sdfa_lerrs[g_idx].float()
            double_e = opt_s._apply_gate(
                raw_e, opt_s._gate_from_cache(opt_s._cache, opt_s.layers[g_idx], dev), torch.float32
            )
            assert not torch.allclose(raw_e, double_e), "Expected single vs double gating to differ on GELU layer"
    finally:
        h_sdfa.cleanup()

    for mid, lr_u in [("sr_ulp_4pillar_fp8_anneal", 0.12), ("sr_ulp_sdfa_subspace_fp8_anneal", 0.05)]:
        res = bm.probe_1b_layerwise_alignment(dev, xb, yb, method_id=mid, lr=lr_u)
        for k in (
            "global_cos_pre",
            "global_cos_credit",
            "global_cos_opt_pre_round",
            "global_cos_post",
            "first_order_descent_dot",
            "realized_descent_dot",
            "relative_update_norm_pre",
            "relative_update_norm_post",
            "expected_rounding_noise_var",
            "one_step_loss_before",
            "one_step_loss_after",
            "one_step_loss_delta",
        ):
            assert k in res, f"Missing separated metric key {k} in probe output"
            assert math.isfinite(float(res[k])), f"Non-finite {k}={res[k]}"
        assert len(res["layerwise"]) > 0
        assert "cos_opt_pre" in res["layerwise"][0]
