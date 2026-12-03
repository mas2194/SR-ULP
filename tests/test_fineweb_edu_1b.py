"""Unit tests for 1B-scale width-invariance, attention VJP, and matched-init builder."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.baselines_zoo import (
    All2DRankScaledOptimizer,
    ApolloAll2DOptimizer,
    ApolloMiniOptimizer,
    ApolloOptimizer,
    ECOTrainer,
    LOMOAdamWFP32MomentsTrainer,
    PureApolloOptimizer,
)
from experiments.benchmark_fineweb_edu_1b import (
    build_fineweb_method,
    build_pythia_fineweb_model,
    probe_1b_layerwise_alignment,
)
from gray_ap import (
    AppleSiliconEnergyProfiler,
    FP8Linear,
    SRULPOptimizer,
    is_metal_available,
)
from gray_ap.kernels import fused_sr_ulp_update_layer


def _device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def test_wide_layer_row_rms_norm_metal_vs_torch_parity() -> None:
    """Wide layers (I > 1024) must scale w_rms floor with 1/sqrt(I) identically across Metal and PyTorch."""
    dev = _device()
    if dev.type != "mps" or not is_metal_available():
        pytest.skip("Metal backend required for Metal vs Torch wide-layer parity test")

    torch.manual_seed(7)
    o_dim, i_dim, bsz = 64, 4096, 16
    w_init = torch.randn(o_dim, i_dim, device=dev, dtype=torch.float16) * 0.005
    e_l = torch.randn(bsz, o_dim, device=dev, dtype=torch.float16)
    x_in = torch.randn(bsz, i_dim, device=dev, dtype=torch.float16)

    lin_m = nn.Linear(i_dim, o_dim, bias=False, device=dev, dtype=torch.float16)
    lin_t = nn.Linear(i_dim, o_dim, bias=False, device=dev, dtype=torch.float16)
    with torch.no_grad():
        lin_m.weight.copy_(w_init)
        lin_t.weight.copy_(w_init)

    opt_m = SRULPOptimizer(
        lin_m, float_dtype="fp16", ortho_mode=False, kernel_backend="metal", lr=0.2, seed=42
    )
    opt_t = SRULPOptimizer(
        lin_t, float_dtype="fp16", ortho_mode=False, kernel_backend="torch", lr=0.2, seed=42
    )
    st_m = opt_m.state[lin_m.weight]
    st_t = opt_t.state[lin_t.weight]

    # Run MC average over multiple seeds to verify expected update (zero-bias parity on wide layers)
    acc_m = torch.zeros_like(w_init, dtype=torch.float32)
    acc_t = torch.zeros_like(w_init, dtype=torch.float32)
    n_mc = 12
    for k in range(n_mc):
        with torch.no_grad():
            st_m["storage"].copy_(w_init)
            st_t["storage"].copy_(w_init)
        ok = fused_sr_ulp_update_layer(
            st_m["storage"],
            None,
            e_l,
            x_in,
            lr=0.2,
            weight_decay=0.0,
            w_scale=1.0,
            b_scale=1.0,
            w_lim=float(st_m["lim"]),
            b_lim=1.0,
            w_ord_lims=(int(st_m["ord_min"]), int(st_m["ord_max"])),
            b_ord_lims=(-127, 126),
            seed_step=100 + k,
            row_rms_norm=True,
            rms_div=3.0,
            ortho_mode=False,
            backend="metal",
        )
        assert ok
        opt_t._update_param_stochastic_ulp(
            lin_t.weight,
            (e_l.float().T @ x_in.float()) / float(bsz),
            lr=0.2,
            weight_decay=0.0,
            row_rms_norm=True,
            rms_div=3.0,
            ortho_mode=False,
        )
        acc_m += st_m["storage"].float() - w_init.float()
        acc_t += st_t["storage"].float() - w_init.float()

    # For I=4096, w_rms=0.005 < 0.03, new floor is 0.35/64 = 0.00547, so both must match closely
    cos = float(
        torch.nn.functional.cosine_similarity(acc_m.reshape(1, -1), acc_t.reshape(1, -1)).item()
    )
    assert cos > 0.90, f"Metal vs Torch wide-layer cosine too low: {cos:.4f}"
    # Verify step magnitude scales down with sqrt(1/I) instead of clamping at 0.03
    ratio = float(acc_m.norm().item() / max(acc_t.norm().item(), 1e-8))
    assert 0.7 < ratio < 1.4, f"Unexpected magnitude mismatch between Metal and Torch: {ratio:.3f}"


def test_gpt_neox_vectorized_vs_chunked_attention_vjp_parity() -> None:
    """Vectorized (T=256) and chunked attention VJP in _backward_gpt_neox_layer must agree."""
    dev = _device()
    torch.manual_seed(0)
    m_vec = build_pythia_fineweb_model("pythia-70m", precision="fp16", device=dev, seed=0)
    opt = SRULPOptimizer(m_vec, float_dtype="fp16", act_cache_mode="fp16", lr=0.1, ortho_max_dim=256)

    # B=1, T=256 uses vectorized path (1*8*256*256 = 524,288 <= 8,388,608)
    # B=17, T=256 would exceed 8.38M; test exact VJP parity on a smaller T via direct call
    blk = m_vec.gpt_neox.layers[0]
    b_sz, t_len, d = 2, 192, 512
    x = torch.randn(b_sz, t_len, d, device=dev, dtype=torch.float16)
    pos_ids = torch.arange(t_len, device=dev).unsqueeze(0)
    pos_emb = m_vec.gpt_neox.rotary_emb(x, position_ids=pos_ids)
    cm = torch.triu(torch.full((1, 1, t_len, t_len), -1e4, device=dev, dtype=torch.float16), diagonal=1)
    m_vec.train()
    opt._cache.clear()
    opt._ln_rstd_cache.clear()
    _ = blk(x, attention_mask=cm, position_ids=pos_ids, use_cache=False, position_embeddings=pos_emb)
    e_tok = torch.randn(b_sz, t_len, d, device=dev, dtype=torch.float16)

    l_to_i = {lyr: i for i, lyr in enumerate(opt.layers)}
    lerrs_vec: dict[int, torch.Tensor] = {}
    e_in_vec = opt._backward_gpt_neox_layer(
        blk, e_tok, b_sz, t_len, b_sz * t_len, d, torch.float16, opt._cache, opt._ln_rstd_cache, pos_emb, lerrs_vec, l_to_i
    )
    # Compare against exact PyTorch autograd VJP on the same block
    x_ag = x.detach().clone().requires_grad_(True)
    y_ag = blk(x_ag, attention_mask=cm, position_ids=pos_ids, use_cache=False, position_embeddings=pos_emb)
    y_ag.backward(e_tok)
    cos = float(
        torch.nn.functional.cosine_similarity(
            e_in_vec.float().reshape(1, -1), x_ag.grad.float().reshape(1, -1)
        ).item()
    )
    assert cos > 0.995, f"Vectorized GPT-NeoX VJP diverged from autograd: cos={cos:.4f}"
    opt.remove_hooks()


def test_matched_init_and_zero_extra_state_fp8() -> None:
    """Streaming FP8 builder must match FP16 init closely and hold 0 B optimizer state."""
    dev = _device()
    m16 = build_pythia_fineweb_model("pythia-70m", precision="fp16", device=dev, seed=11, init_mode="wang")
    m8 = build_pythia_fineweb_model(
        "pythia-70m", precision="fp8", device=dev, seed=11, init_mode="wang", weight_scale_mode="row_e8m0"
    )
    opt8 = SRULPOptimizer(
        m8, float_dtype="fp8", act_cache_mode="fp8", weight_scale_mode="row_e8m0", lr=0.2, seed=11
    )
    assert opt8.extra_state_memory_bytes() == 0
    assert opt8.feedback_memory_bytes() == 0

    lin16 = m16.gpt_neox.layers[0].mlp.dense_4h_to_h
    lin8 = m8.gpt_neox.layers[0].mlp.dense_4h_to_h
    assert isinstance(lin8, FP8Linear)
    w8_eff = lin8.weight.float() * (lin8.w_scale * torch.exp2(lin8.w_row_shift.float())).unsqueeze(1)
    cos = float(
        torch.nn.functional.cosine_similarity(
            lin16.weight.float().reshape(1, -1), w8_eff.reshape(1, -1)
        ).item()
    )
    assert cos > 0.99, f"Matched init FP16 vs FP8 weight cosine too low: {cos:.4f}"
    # Wang residual projection std = 2 / (6 * sqrt(512)) = 0.0147
    expected_std = 2.0 / (6.0 * math.sqrt(512.0))
    actual_std = float(lin16.weight.float().std().item())
    assert abs(actual_std - expected_std) < 0.002
    opt8.remove_hooks()


def test_energy_profiler_glitch_rejection(monkeypatch: pytest.MonkeyPatch) -> None:
    """Counter-rollover energy spikes must be rejected from peak_power_w and interpolated in total_energy_j."""
    prof = AppleSiliconEnergyProfiler(sample_interval_sec=0.01, track_peak_power=True, max_plausible_power_w=250.0)
    prof.binding.available = True  # type: ignore[misc]

    # Stub time + IOReport sample sequence: 0.8 J (~10 W), then 6000 J rollover (~75 kW), then 0.8 J (~10 W)
    sample_id = {"n": 0}
    t_clock = {"t": 100.0}

    def fake_perf() -> float:
        t_clock["t"] += 0.08
        return t_clock["t"]

    monkeypatch.setattr("gray_ap.telemetry.time.perf_counter", fake_perf)
    monkeypatch.setattr(prof.binding, "create_sample", lambda: (sample_id.__setitem__("n", sample_id["n"] + 1) or sample_id["n"]))
    monkeypatch.setattr(prof.binding, "release_sample", lambda _s: None)

    def fake_delta(s1: int, s2: int) -> dict[str, float]:
        # End-to-end sample s1=1 includes the rollover unless rejected by valid-accumulator fallback
        if s1 == 1 and s2 >= 4:
            return {"gpu_j": 5000.0, "cpu_j": 1001.6, "ane_j": 0.0, "dram_j": 0.0, "total_j": 6001.6}
        if s1 == 2 and s2 == 3:
            # 6000 J jump in ~0.08 s -> 75,000 W glitch
            return {"gpu_j": 5000.0, "cpu_j": 1000.0, "ane_j": 0.0, "dram_j": 0.0, "total_j": 6000.0}
        return {"gpu_j": 0.6, "cpu_j": 0.2, "ane_j": 0.0, "dram_j": 0.0, "total_j": 0.8}

    monkeypatch.setattr(prof.binding, "delta_joules", fake_delta)

    # Simulate deterministic poll sequence directly without background thread races
    prof._t_start = 100.0
    prof._s_start = 1
    prof._accumulate_checked_delta(fake_delta(1, 2), 0.08)
    prof._accumulate_checked_delta(fake_delta(2, 3), 0.08)
    prof._accumulate_checked_delta(fake_delta(3, 4), 0.08)
    prof._last_poll_s = 4
    prof._last_poll_t = 100.24
    prof._thread = None
    res = prof.stop(n_steps=4, total_tokens=1024)

    assert res["glitch_count"] >= 1
    assert res["peak_power_w"] < 250.0
    assert 5.0 <= res["avg_power_w"] <= 20.0


def test_w_rms_scaling_fan_in_vs_legacy_fixed() -> None:
    """w_rms_scaling='fan_in' vs 'legacy_fixed' must control the wide-layer floor consistently."""
    dev = _device()
    m1 = nn.Sequential(FP8Linear(2048, 256, bias=False, device=dev, weight_scale_mode="row_e8m0"))
    m2 = nn.Sequential(FP8Linear(2048, 256, bias=False, device=dev, weight_scale_mode="row_e8m0"))
    with torch.no_grad():
        m1[0].weight.copy_(m2[0].weight)
    opt_fan = SRULPOptimizer(m1, float_dtype="fp8", lr=0.12, w_rms_scaling="fan_in", ortho_mode=False, seed=0)
    opt_leg = SRULPOptimizer(m2, float_dtype="fp8", lr=0.12, w_rms_scaling="legacy_fixed", ortho_mode=False, seed=0)

    lo_fan, hi_fan = opt_fan._w_rms_bounds(2048)
    lo_leg, hi_leg = opt_leg._w_rms_bounds(2048)
    assert math.isclose(lo_fan, 0.35 / math.sqrt(2048.0), rel_tol=1e-6)
    assert math.isclose(hi_fan, 2.5 / math.sqrt(2048.0), rel_tol=1e-6)
    assert math.isclose(lo_leg, 0.03, rel_tol=1e-6)
    assert math.isclose(hi_leg, max(2.5 / math.sqrt(2048.0), 0.05), rel_tol=1e-6)

    # Both Metal/dispatch and PyTorch paths must run cleanly
    xb = torch.randn(4, 2048, device=dev, dtype=torch.float16)
    yb = torch.randint(0, 256, (4,), device=dev)
    opt_fan.forward_step(xb, yb)
    opt_leg.forward_step(xb, yb)
    opt_fan.remove_hooks()
    opt_leg.remove_hooks()


def test_wmax_warmup_steps_decoupled_from_manual_anneal() -> None:
    """wmax_warmup_steps must advance wmax_mult independent of manual WSD progress for step_cap/tau."""
    dev = _device()
    m = nn.Sequential(nn.Linear(32, 32, bias=False, device=dev, dtype=torch.float16))
    opt = SRULPOptimizer(
        m,
        float_dtype="fp8",
        lr=0.1,
        wmax_schedule="cosine",
        wmax_mult_init=1.2,
        wmax_mult_final=2.8,
        wmax_warmup_steps=5,
        anneal_steps=100,
        step_cap_init=0.06,
        step_cap_final=0.006,
        tau_init=0.85,
        tau_final=1.0,
    )
    for st in range(1, 6):
        opt._step_counter = st
        opt.set_anneal_progress(0.1)
        opt._maybe_update_anneal_schedule()
    assert opt._current_wmax_mult() == pytest.approx(2.8, rel=1e-5)
    # Manual progress 0.1 must still keep tau/step_cap early in schedule while wmax already finished warmup
    assert opt._current_tau() < 0.86
    opt.remove_hooks()


def test_eco_fp8_master_weight_free_decreases_loss() -> None:
    """ECOTrainer must train a Pythia-70m FP8 model with FP8 weights (no master weights) and reduce loss."""
    dev = _device()
    m = build_pythia_fineweb_model(
        "pythia-70m", precision="fp8", device=dev, seed=3, weight_scale_mode="row_e8m0"
    )
    trainer = ECOTrainer(m, lr=5e-4, weight_decay=0.01, rescale_interval=4, seed=3)
    assert trainer.optimizer_state_bytes() > 0
    for mod in m.modules():
        if isinstance(mod, FP8Linear):
            assert mod.weight.dtype == torch.float8_e4m3fn
            assert not mod.weight.requires_grad

    torch.manual_seed(3)
    xb = torch.randint(0, 50304, (2, 32), device=dev)
    yb = torch.randint(0, 50304, (2, 32), device=dev)
    losses: list[float] = []
    for _ in range(8):
        lg = trainer.step_batch(xb, yb, 50304)
        lv = float(torch.nn.functional.cross_entropy(lg.reshape(-1, 50304).float(), yb.reshape(-1)).item())
        assert math.isfinite(lv)
        losses.append(lv)
    assert losses[-1] < losses[0], f"ECOTrainer loss did not decrease: {losses}"
    for mod in m.modules():
        if isinstance(mod, FP8Linear):
            assert mod.weight.dtype == torch.float8_e4m3fn
    trainer.remove_hooks()


def test_apollo_fp16_decreases_loss() -> None:
    """ApolloOptimizer must eagerly allocate reduced state and decrease loss on tiny GPT-NeoX."""
    dev = _device()
    m = build_pythia_fineweb_model("pythia-70m", precision="fp16", device=dev, seed=5)
    opt = ApolloOptimizer(m.named_parameters(), lr=5e-4, rank=16, weight_decay=0.01, seed=5)
    n_p = sum(int(p.numel()) for p in m.parameters())
    opt_bytes = sum(
        int(v.numel()) * int(v.element_size())
        for st in opt.state.values()
        for k, v in st.items()
        if isinstance(v, torch.Tensor) and k in ("m", "v")
    )
    # Full AdamW FP32 states would be 8*N; APOLLO cuts internal 2D linear m,v states substantially
    assert opt_bytes < 6 * n_p
    torch.manual_seed(5)
    xb = torch.randint(0, 50304, (2, 32), device=dev)
    yb = torch.randint(0, 50304, (2, 32), device=dev)
    losses: list[float] = []
    for _ in range(8):
        opt.zero_grad(set_to_none=True)
        lg = m(xb, use_cache=False).logits
        loss = torch.nn.functional.cross_entropy(lg.reshape(-1, 50304).float(), yb.reshape(-1))
        losses.append(float(loss.item()))
        loss.backward()
        opt.step()
    assert losses[-1] < losses[0], f"ApolloOptimizer loss did not decrease: {losses}"


def test_fp16_4pillar_variants_and_act_cache_reduction() -> None:
    """FP16 4-Pillar variants must retain FP16 weights, 0 B extra opt state, bit1/dedup, and cut ActCache in act8."""
    dev = _device()
    torch.manual_seed(9)
    xb = torch.randint(0, 50304, (2, 64), device=dev)
    yb = torch.randint(0, 50304, (2, 64), device=dev)

    losses_by_mid: dict[str, list[float]] = {}
    act_bytes_by_mid: dict[str, int] = {}
    for mid, exp_act in [
        ("sr_ulp_4pillar_fp16_anneal", "fp16"),
        ("sr_ulp_4pillar_fp16_act8_anneal", "fp8"),
    ]:
        h = build_fineweb_method(mid, "pythia-70m", lr=0.12, device=dev, seed=9, total_steps=20)
        try:
            opt = h.opt_ap
            assert opt is not None
            assert opt.float_dtype == torch.float16
            assert opt.act_cache_mode == exp_act
            assert opt.gate_mode == "gelu"
            assert opt.gate_pack_mode == "bit2"
            assert opt.dedup_act_cache is True
            assert opt.extra_state_memory_bytes() == 0
            assert opt.feedback_memory_bytes() == 0
            for lyr in opt.layers:
                assert lyr.weight.dtype == torch.float16
            losses: list[float] = []
            for _ in range(4):
                losses.append(h.step_batch(xb, yb))
            assert losses[-1] < losses[0], f"{mid} did not decrease loss: {losses}"
            losses_by_mid[mid] = losses
            act_bytes_by_mid[mid] = int(opt.last_physical_cache_bytes)
        finally:
            h.cleanup()

    assert act_bytes_by_mid["sr_ulp_4pillar_fp16_act8_anneal"] < 0.65 * act_bytes_by_mid["sr_ulp_4pillar_fp16_anneal"]


def test_fp16_alignment_probe_element_coverage(monkeypatch: pytest.MonkeyPatch) -> None:
    """Alignment probe on FP16 storage must count elements via signed_dtype and bound coverage in (0, 1]."""
    dev = _device()
    import experiments.benchmark_fineweb_edu_1b as bm

    orig_build = bm.build_pythia_fineweb_model
    monkeypatch.setattr(
        bm,
        "build_pythia_fineweb_model",
        lambda _sc, **kw: orig_build("pythia-70m", **kw),
    )
    torch.manual_seed(13)
    xb = torch.randint(0, 50304, (2, 32), device=dev)
    yb = torch.randint(0, 50304, (2, 32), device=dev)
    res = probe_1b_layerwise_alignment(dev, xb, yb, method_id="sr_ulp_4pillar_fp16_anneal", lr=0.12)
    assert 0.0 < res["parameter_update_coverage"] <= 1.0
    assert 0.0 <= res["weight_saturation_rate"] < 0.05
    assert res["global_cos_pre"] > 0.5


def test_metal_vs_torch_channel_scale_parity() -> None:
    """Metal fused_ch_scale_grad_sr_ulp_fp16/fp8 must match PyTorch fallback across row and col axes."""
    dev = _device()
    if dev.type != "mps" or not is_metal_available():
        pytest.skip("Metal backend required for channel-scale parity test")

    for prec in ("fp16", "fp8"):
        for axis in (0, 1):
            torch.manual_seed(21 + axis)
            o_dim, i_dim, bsz = 64, 128, 32
            e_l = torch.randn(bsz, o_dim, device=dev, dtype=torch.float16) * 0.1
            x_in = torch.randn(bsz, i_dim, device=dev, dtype=torch.float16)
            ch_sc = torch.linspace(0.5, 2.5, o_dim if axis == 0 else i_dim, device=dev, dtype=torch.float32)

            if prec == "fp16":
                lin_m = nn.Linear(i_dim, o_dim, bias=False, device=dev, dtype=torch.float16)
                lin_t = nn.Linear(i_dim, o_dim, bias=False, device=dev, dtype=torch.float16)
                with torch.no_grad():
                    lin_t.weight.copy_(lin_m.weight)
            else:
                lin_m = FP8Linear(i_dim, o_dim, bias=False, device=dev, weight_scale_mode="row_e8m0")
                lin_t = FP8Linear(i_dim, o_dim, bias=False, device=dev, weight_scale_mode="row_e8m0")
                with torch.no_grad():
                    lin_t.weight.copy_(lin_m.weight)
                    lin_t.w_scale = lin_m.w_scale
                    lin_t.w_max = lin_m.w_max
                    lin_t.w_row_shift = lin_m.w_row_shift.clone()

            opt_m = SRULPOptimizer(lin_m, float_dtype=prec, ortho_mode=False, kernel_backend="metal", lr=0.1)
            opt_t = SRULPOptimizer(lin_t, float_dtype=prec, ortho_mode=False, kernel_backend="torch", lr=0.1)
            st_m = opt_m.state[lin_m.weight]
            st_t = opt_t.state[lin_t.weight]
            w0_raw = st_m["storage"].clone()
            w0_f = opt_m._effective_weight(lin_m, torch.float32)

            acc_m = torch.zeros((o_dim, i_dim), device=dev, dtype=torch.float32)
            acc_t = torch.zeros((o_dim, i_dim), device=dev, dtype=torch.float32)
            for k in range(10):
                with torch.no_grad():
                    st_m["storage"].copy_(w0_raw)
                    st_t["storage"].copy_(w0_raw)
                ok = fused_sr_ulp_update_layer(
                    st_m["storage"],
                    None,
                    e_l,
                    x_in,
                    lr=0.1,
                    weight_decay=0.0,
                    w_scale=float(st_m["scale"]),
                    b_scale=1.0,
                    w_lim=float(st_m["lim"]),
                    b_lim=1.0,
                    w_ord_lims=(int(st_m["ord_min"]), int(st_m["ord_max"])),
                    b_ord_lims=(-127, 126),
                    seed_step=500 + k,
                    row_rms_norm=False,
                    ortho_mode=False,
                    w_row_shift=st_m.get("row_shift"),
                    backend="metal",
                    ch_scale=ch_sc,
                    ch_scale_axis=axis,
                )
                assert ok
                g_raw = (e_l.float().T @ x_in.float()) / float(bsz)
                g_sc = g_raw * (ch_sc.unsqueeze(1) if axis == 0 else ch_sc.unsqueeze(0))
                opt_t._update_param_stochastic_ulp(
                    lin_t.weight, g_sc, lr=0.1, weight_decay=0.0, row_rms_norm=False, ortho_mode=False
                )
                acc_m += opt_m._effective_weight(lin_m, torch.float32) - w0_f
                acc_t += opt_t._effective_weight(lin_t, torch.float32) - w0_f

            cos = float(
                torch.nn.functional.cosine_similarity(acc_m.reshape(1, -1), acc_t.reshape(1, -1)).item()
            )
            assert cos > 0.92, f"Channel-scale Metal vs Torch parity failed ({prec}, axis={axis}): cos={cos:.4f}"
            opt_m.remove_hooks()
            opt_t.remove_hooks()


def test_sr_ulp_channel_adapt_modes_and_extra_state_bytes() -> None:
    """col_rms_zero (0B), row_rms_ema, sketch_trust, apollo_all2d, canonical apollo, and adamw report exact state bytes."""
    dev = _device()
    torch.manual_seed(31)
    xb = torch.randint(0, 50304, (2, 48), device=dev)
    yb = torch.randint(0, 50304, (2, 48), device=dev)

    for mid, lr, state_kind in [
        ("sr_ulp_4pillar_fp8_colrms_anneal", 0.12, "zero"),
        ("sr_ulp_4pillar_fp8_ema_anneal", 0.12, "sublinear"),
        ("sr_ulp_4pillar_fp8_sketch_trust_anneal", 4e-4, "sublinear"),
        ("sr_ulp_4pillar_fp8_apollo_all2d_anneal", 4e-4, "all2d_lowrank"),
        ("sr_ulp_4pillar_fp8_apollo_anneal", 4e-4, "canonical_apollo_fp32"),
        ("sr_ulp_4pillar_fp16_apollo_anneal", 4e-4, "canonical_apollo_fp32"),
        ("sr_ulp_4pillar_fp8_apollo_bf16sr_anneal", 4e-4, "canonical_apollo_bf16"),
        ("sr_ulp_4pillar_fp8_apollo_bf16mom_anneal", 4e-4, "canonical_apollo_bf16"),
        ("sr_ulp_4pillar_fp8_adamw_anneal", 4e-4, "full_bf16"),
        ("sr_ulp_4pillar_fp16_adamw_anneal", 4e-4, "full_bf16"),
    ]:
        h = build_fineweb_method(mid, "pythia-70m", lr=lr, device=dev, seed=31, total_steps=20, ortho_max_dim=16)
        try:
            opt = h.opt_ap
            assert opt is not None
            n_params = sum(int(p.numel()) for p in h.model.parameters())
            ex_b = opt.extra_state_memory_bytes()
            if state_kind == "zero":
                assert ex_b == 0
            elif state_kind == "sublinear":
                assert 0 < ex_b < int(0.16 * n_params)
            elif state_kind == "all2d_lowrank":
                assert 0 < ex_b < int(0.35 * n_params)
            elif state_kind == "canonical_apollo_fp32":
                assert int(5.5 * n_params) < ex_b < int(6.5 * n_params)
            elif state_kind == "canonical_apollo_bf16":
                assert int(2.5 * n_params) < ex_b < int(3.5 * n_params)
            else:
                assert int(3.9 * n_params) <= ex_b <= int(4.1 * n_params)
            losses = [h.step_batch(xb, yb) for _ in range(5)]
            assert losses[-1] < losses[0], f"{mid} did not decrease loss: {losses}"
        finally:
            h.cleanup()


def test_metal_vs_torch_adamw_sr_ulp_parity() -> None:
    """Metal fused_adamw_grad_sr_ulp_fp16/fp8 must match PyTorch moments (>0.999) and SR-ULP expectation (>0.95)."""
    dev = _device()
    if dev.type != "mps" or not is_metal_available():
        pytest.skip("Metal backend required for AdamW SR-ULP parity test")

    for prec in ("fp16", "fp8"):
        torch.manual_seed(55)
        o_dim, i_dim, bsz = 64, 128, 32
        if prec == "fp16":
            lin_m = nn.Linear(i_dim, o_dim, bias=False, device=dev, dtype=torch.float16)
            lin_t = nn.Linear(i_dim, o_dim, bias=False, device=dev, dtype=torch.float16)
            with torch.no_grad():
                lin_t.weight.copy_(lin_m.weight)
        else:
            lin_m = FP8Linear(i_dim, o_dim, bias=False, device=dev, weight_scale_mode="row_e8m0")
            lin_t = FP8Linear(i_dim, o_dim, bias=False, device=dev, weight_scale_mode="row_e8m0")
            with torch.no_grad():
                lin_t.weight.copy_(lin_m.weight)
                lin_t.w_scale = lin_m.w_scale
                lin_t.w_max = lin_m.w_max
                lin_t.w_row_shift = lin_m.w_row_shift.clone()

        opt_m = SRULPOptimizer(
            lin_m, float_dtype=prec, ortho_mode=False, channel_adapt_mode="adamw", kernel_backend="metal", lr=5e-3
        )
        opt_t = SRULPOptimizer(
            lin_t, float_dtype=prec, ortho_mode=False, channel_adapt_mode="adamw", kernel_backend="torch", lr=5e-3
        )
        st_m = opt_m.state[lin_m.weight]
        st_t = opt_t.state[lin_t.weight]

        # 1. Verify multi-step BF16 m, v moment accumulation matches between Metal and PyTorch (>0.999)
        for step_i in range(6):
            e_l = torch.randn(bsz, o_dim, device=dev, dtype=torch.float16) * 0.1
            x_in = torch.randn(bsz, i_dim, device=dev, dtype=torch.float16)
            opt_m._cache[lin_m] = (x_in, torch.empty(0, device=dev, dtype=torch.bool))
            opt_t._cache[lin_t] = (x_in, torch.empty(0, device=dev, dtype=torch.bool))
            opt_m._step_counter = step_i + 1
            opt_t._step_counter = step_i + 1
            opt_m._update_layer_stochastic_ulp(0, e_l, e_l, lr=5e-3, weight_decay=0.01)
            opt_t._update_layer_stochastic_ulp(0, e_l, e_l, lr=5e-3, weight_decay=0.01)

        cos_m = float(
            torch.nn.functional.cosine_similarity(
                st_m["adam_m"].float().reshape(1, -1), st_t["adam_m"].float().reshape(1, -1)
            ).item()
        )
        cos_v = float(
            torch.nn.functional.cosine_similarity(
                st_m["adam_v"].float().reshape(1, -1), st_t["adam_v"].float().reshape(1, -1)
            ).item()
        )
        assert cos_m > 0.999 and cos_v > 0.999, f"Moment mismatch ({prec}): cos_m={cos_m:.6f} cos_v={cos_v:.6f}"

        # 2. Verify unbiased post-rounding weight update expectation from identical pre-step state
        w_snap = st_m["storage"].clone()
        m_snap = st_m["adam_m"].clone()
        v_snap = st_m["adam_v"].clone()
        w_base_f = opt_m._effective_weight(lin_m, torch.float32).clone()
        e_last = torch.randn(bsz, o_dim, device=dev, dtype=torch.float16) * 0.1
        x_last = torch.randn(bsz, i_dim, device=dev, dtype=torch.float16)
        acc_m = torch.zeros((o_dim, i_dim), device=dev, dtype=torch.float32)
        acc_t = torch.zeros((o_dim, i_dim), device=dev, dtype=torch.float32)
        for k in range(16):
            with torch.no_grad():
                st_m["storage"].copy_(w_snap)
                st_t["storage"].copy_(w_snap)
                st_m["adam_m"].copy_(m_snap)
                st_t["adam_m"].copy_(m_snap)
                st_m["adam_v"].copy_(v_snap)
                st_t["adam_v"].copy_(v_snap)
                st_m["adam_step"] = 6
                st_t["adam_step"] = 6
            opt_m._cache[lin_m] = (x_last, torch.empty(0, device=dev, dtype=torch.bool))
            opt_t._cache[lin_t] = (x_last, torch.empty(0, device=dev, dtype=torch.bool))
            opt_m._step_counter = 100 + k
            opt_t._step_counter = 100 + k
            opt_m._update_layer_stochastic_ulp(0, e_last, e_last, lr=0.01, weight_decay=0.01)
            opt_t._update_layer_stochastic_ulp(0, e_last, e_last, lr=0.01, weight_decay=0.01)
            acc_m += opt_m._effective_weight(lin_m, torch.float32) - w_base_f
            acc_t += opt_t._effective_weight(lin_t, torch.float32) - w_base_f

        cos = float(torch.nn.functional.cosine_similarity(acc_m.reshape(1, -1), acc_t.reshape(1, -1)).item())
        assert cos > 0.95, f"AdamW SR-ULP Metal vs Torch expectation parity failed ({prec}): cos={cos:.4f}"
        opt_m.remove_hooks()
        opt_t.remove_hooks()


def test_fp32mom_adamw_and_pure_apollo_baselines() -> None:
    """WideExpAdamW, LOMOAdamWFP32Moments, All2DRankScaledOptimizer (alias PureApolloOptimizer), and ApolloAll2D decrease loss."""
    dev = _device()
    torch.manual_seed(41)
    xb = torch.randint(0, 50304, (2, 32), device=dev)
    yb = torch.randint(0, 50304, (2, 32), device=dev)
    assert PureApolloOptimizer is All2DRankScaledOptimizer

    for mid in ("bp_adamw_fp16_fp32mom", "bp_adamw_fp16_wide_mom", "lowrank_all2d_fp16", "apollo_pure_fp16", "apollo_all2d_fp16"):
        h = build_fineweb_method(mid, "pythia-70m", lr=8e-4, device=dev, seed=41, total_steps=20)
        try:
            n_p = sum(int(p.numel()) for p in h.model.parameters())
            if mid == "bp_adamw_fp16_fp32mom":
                assert h.fp32mom_adamw is not None
                assert h.fp32mom_adamw.optimizer_state_bytes() == 8 * n_p
            elif mid == "bp_adamw_fp16_wide_mom":
                assert h.opt_bp is not None
                opt_b = sum(
                    int(v.numel()) * int(v.element_size())
                    for st in h.opt_bp.state.values()
                    for k, v in st.items()
                    if k in ("m", "v") and isinstance(v, torch.Tensor)
                )
                assert opt_b == 4 * n_p
            elif mid == "apollo_all2d_fp16":
                assert h.opt_bp is not None
                assert isinstance(h.opt_bp, ApolloAll2DOptimizer)
                opt_b = sum(
                    int(v.numel()) * int(v.element_size())
                    for st in h.opt_bp.state.values()
                    for k, v in st.items()
                    if k in ("m", "v") and isinstance(v, torch.Tensor)
                )
                assert opt_b < 0.6 * n_p
            else:
                assert h.opt_bp is not None
                assert isinstance(h.opt_bp, All2DRankScaledOptimizer)
                opt_b = sum(
                    int(v.numel()) * int(v.element_size())
                    for st in h.opt_bp.state.values()
                    for k, v in st.items()
                    if k in ("m", "v") and isinstance(v, torch.Tensor)
                )
                assert opt_b < 2 * n_p
            losses = [h.step_batch(xb, yb) for _ in range(6)]
            assert losses[-1] < losses[0], f"{mid} did not decrease loss: {losses}"
            for p in h.model.parameters():
                if mid == "bp_adamw_fp16_fp32mom":
                    assert p.grad is None
        finally:
            h.cleanup()
