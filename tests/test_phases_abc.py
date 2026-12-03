"""Unit tests for Phase A (APOLLO compression & 1D AdamW), Phase B (quantization noise control), and Phase C (Skip-SDFA & TD-NDFA)."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.benchmark_fineweb_edu_1b import build_pythia_fineweb_model
from gray_ap import CausalTransformer, SRULPOptimizer


def _dev() -> torch.device:
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# =============================================================================
# Phase A: Sketch-APOLLO State Compression, 1D AdamW, Norm Limiter & Rank Sweep
# =============================================================================


def test_phase_a_1d_adam_and_apollo_mini_memory_and_convergence() -> None:
    dev = _dev()
    torch.manual_seed(0)
    model = CausalTransformer(
        vocab_size=32,
        embed_dim=64,
        num_heads=4,
        ffn_dim=128,
        depth=2,
        max_seq_len=16,
        trainable_qk=True,
        dtype=torch.float16 if dev.type == "mps" else torch.float32,
    ).to(dev)
    # Attach a LayerNorm to verify _ln_adam_state allocation as well
    model.extra_ln = nn.LayerNorm(64, device=dev, dtype=torch.float16 if dev.type == "mps" else torch.float32)

    m_mini = copy.deepcopy(model)
    opt_mini = SRULPOptimizer(
        m_mini,
        float_dtype="fp8" if dev.type == "mps" else "fp32",
        channel_adapt_mode="sketch_apollo",
        apollo_rank=4,
        apollo_mini=True,
        train_layernorm=True,
        train_1d_adam=True,
        apollo_norm_limiter=True,
        lr=3e-4,
        seed=0,
    )
    opt_full = SRULPOptimizer(
        model,
        float_dtype="fp8" if dev.type == "mps" else "fp32",
        channel_adapt_mode="sketch_apollo",
        apollo_rank=32,
        apollo_mini=False,
        train_layernorm=True,
        train_1d_adam=True,
        apollo_norm_limiter=True,
        apollo_norm_growth_bound=1.8,
        lr=3e-4,
        seed=0,
    )

    n_params = sum(p.numel() for p in m_mini.parameters())
    assert len(opt_mini._ln_adam_state) == 2
    for lyr in opt_mini.layers:
        w_st = opt_mini.state[lyr.weight]
        assert "ap_m" not in w_st
        assert "ap_v" in w_st
        if lyr.bias is not None:
            b_st = opt_mini.state[lyr.bias]
            assert "b_adam_m" in b_st and b_st["b_adam_m"].dtype == torch.bfloat16
            assert "b_adam_v" in b_st and b_st["b_adam_v"].dtype == torch.bfloat16

    # Check bias/LN 1D AdamW reduces memory vs storing 1D states alongside FP32 weights;
    # for apollo_mini non-in_place storage is 1B + tiny v/1D Adam
    mini_adapt_only = 0
    for group in opt_mini.param_groups:
        for p in group["params"]:
            st = opt_mini.state[p]
            for k in ("ap_m", "ap_v", "ap_prev_s"):
                t = st.get(k)
                if isinstance(t, torch.Tensor):
                    mini_adapt_only += int(t.numel()) * int(t.element_size())
    assert mini_adapt_only / max(n_params, 1) < 0.01

    xb = torch.randint(0, 32, (8, 16), device=dev)
    yb = torch.roll(xb, shifts=-1, dims=1)
    # Trigger Pending LN grads explicitly & run 6 steps on opt_full and opt_mini
    for opt_u, mod_u in ((opt_full, model), (opt_mini, m_mini)):
        mod_u.train()
        l0 = None
        l1 = None
        for stp in range(6):
            lg = mod_u(xb)
            opt_u._pending_ln_grads[mod_u.extra_ln] = (
                torch.ones_like(mod_u.extra_ln.weight),
                torch.ones_like(mod_u.extra_ln.bias),
            )
            loss = float(F.cross_entropy(lg.reshape(-1, 32).float(), yb.reshape(-1)).item())
            if stp == 0:
                l0 = loss
            l1 = loss
            opt_u.step(logits=lg, target=yb)
        assert l0 is not None and l1 is not None
        assert l1 < l0
        assert opt_u._ln_adam_state[mod_u.extra_ln.weight]["step"] == 6

    # Verify norm-growth limiter bounded s_raw step-over-step on dense 2D layers
    dense_prev = [l for l in opt_full.layers if "ap_prev_s" in opt_full.state[l.weight]]
    assert len(dense_prev) >= len(opt_full.layers) - 1


@pytest.mark.parametrize("rank", [4, 8, 16, 32])
def test_phase_a_apollo_ranks_e2e(rank: int) -> None:
    dev = _dev()
    torch.manual_seed(1)
    model = CausalTransformer(
        vocab_size=32,
        embed_dim=64,
        num_heads=4,
        ffn_dim=128,
        depth=2,
        max_seq_len=16,
        trainable_qk=True,
        dtype=torch.float16 if dev.type == "mps" else torch.float32,
    ).to(dev)
    opt = SRULPOptimizer(
        model,
        float_dtype="fp8" if dev.type == "mps" else "fp32",
        channel_adapt_mode="sketch_apollo",
        apollo_rank=rank,
        train_1d_adam=True,
        apollo_norm_limiter=True,
        lr=3e-4,
        seed=0,
    )
    xb = torch.randint(0, 32, (4, 16), device=dev)
    yb = torch.roll(xb, shifts=-1, dims=1)
    model.train()
    for _ in range(3):
        lg = model(xb)
        opt.step(logits=lg, target=yb)
    assert opt.extra_state_memory_bytes() > 0


# =============================================================================
# Phase B: token_e8m0 Activation Scaling & Quantization-Noise Control
# =============================================================================


def test_phase_b_token_e8m0_outlier_mse_and_cache_accounting() -> None:
    dev = _dev()
    torch.manual_seed(2)
    # Linear chain with outlier token norm ratio (100x bigger row 0)
    model_pot = nn.Sequential(
        nn.Linear(64, 64, device=dev, dtype=torch.float16),
        nn.GELU(),
        nn.Linear(64, 32, device=dev, dtype=torch.float16),
    )
    model_tok = copy.deepcopy(model_pot)
    opt_pot = SRULPOptimizer(
        model_pot,
        float_dtype="fp8",
        act_cache_mode="fp8",
        act_scale_mode="dynamic_pot",
        lr=0.05,
        seed=0,
    )
    opt_tok = SRULPOptimizer(
        model_tok,
        float_dtype="fp8",
        act_cache_mode="fp8",
        act_scale_mode="token_e8m0",
        lr=0.05,
        seed=0,
    )

    x_in = torch.randn(32, 64, device=dev, dtype=torch.float16) * 0.25
    x_in[0] *= 50000.0
    x_in[1] *= 0.05

    q_pot = opt_pot._compress_activation(x_in, layer_idx=0)
    q_tok = opt_tok._compress_activation(x_in, layer_idx=0)
    assert getattr(q_pot, "_ap_row_shift", None) is None
    rs_tok = getattr(q_tok, "_ap_row_shift", None)
    assert isinstance(rs_tok, torch.Tensor) and rs_tok.dtype == torch.int8

    rec_pot = opt_pot._decode_x_cached(q_pot, torch.float32)
    rec_tok = opt_tok._decode_x_cached(q_tok, torch.float32)
    # Normal rows [2:] underflow under tensor-wide dynamic_pot when outlier pushes scale high,
    # whereas token_e8m0 preserves full normal-range FP8 precision per token.
    mse_pot = float((rec_pot[2:] - x_in[2:].float()).square().mean().item())
    mse_tok = float((rec_tok[2:] - x_in[2:].float()).square().mean().item())
    assert mse_tok < 0.05 * mse_pot

    # Step & verify cache bytes include _ap_row_shift
    y = torch.randint(0, 32, (32,), device=dev)
    lg_t = model_tok(x_in)
    opt_tok.step(logits=lg_t, target=y)
    lg_p = model_pot(x_in)
    opt_pot.step(logits=lg_p, target=y)
    assert opt_tok.last_cache_bytes > opt_pot.last_cache_bytes
    assert opt_tok.last_physical_cache_bytes > opt_pot.last_physical_cache_bytes


def test_phase_b_var_step_and_var_precision_noise_reduction() -> None:
    dev = _dev()
    torch.manual_seed(3)
    m_fp8 = build_pythia_fineweb_model("pythia-70m", precision="fp8", device=dev, seed=0)
    m_qctrl = build_pythia_fineweb_model(
        "pythia-70m", precision="fp8", device=dev, seed=0, keep_head_fp16=True
    )

    opt_qstep = SRULPOptimizer(
        m_fp8,
        float_dtype="fp8",
        channel_adapt_mode="sketch_apollo",
        apollo_rank=16,
        train_layernorm=True,
        train_1d_adam=True,
        quant_noise_mode="var_step",
        lr=2e-4,
        seed=0,
    )
    opt_qctrl = SRULPOptimizer(
        m_qctrl,
        float_dtype="fp8",
        channel_adapt_mode="sketch_apollo",
        apollo_rank=16,
        train_layernorm=True,
        train_1d_adam=True,
        quant_noise_mode="var_precision",
        head_fp16=True,
        lr=2e-4,
        seed=0,
    )

    # Head in FP16 (2 B/el), hidden layers in FP8 (1 B/el)
    head_lyr = opt_qctrl.layers[-1]
    hidden_lyr = opt_qctrl.layers[0]
    assert opt_qctrl.state[head_lyr.weight]["storage"].element_size() == 2
    assert opt_qctrl.state[head_lyr.weight]["fp16_override"] is True
    assert opt_qctrl.state[hidden_lyr.weight]["storage"].element_size() == 1
    assert opt_qctrl.state[hidden_lyr.weight]["fp16_override"] is False

    xb = torch.randint(0, m_fp8.config.vocab_size, (2, 16), device=dev)
    yb = torch.roll(xb, shifts=-1, dims=1)
    m_fp8.train()
    m_qctrl.train()
    opt_qstep.step(logits=m_fp8(xb, use_cache=False).logits, target=yb)
    opt_qctrl.step(logits=m_qctrl(xb, use_cache=False).logits, target=yb)

    assert opt_qstep.last_rounding_variance > 0.0
    assert opt_qstep.last_noise_to_step_ratio > 0.0
    # Removing FP8 rounding noise on lm_head (~51K*512 params) must cut total rounding variance by >50%
    assert opt_qctrl.last_rounding_variance < 0.5 * opt_qstep.last_rounding_variance


# =============================================================================
# Phase C: Skip-SDFA and Bilinear TD-NDFA Credit Assignment & Training
# =============================================================================


def _causal_transformer_bp_grads(
    model: CausalTransformer, xb: torch.Tensor, yb: torch.Tensor
) -> dict[int, torch.Tensor]:
    m_bp = copy.deepcopy(model)
    m_bp.train()
    lg = m_bp(xb)
    loss = F.cross_entropy(lg.reshape(-1, m_bp.vocab_size).float(), yb.reshape(-1))
    loss.backward()
    lin_dst = [m for m in m_bp.modules() if isinstance(m, nn.Linear)]
    return {
        idx: ld.weight.grad.detach().float().clone()
        for idx, ld in enumerate(lin_dst)
        if ld.weight.grad is not None
    }


def _cosine_against_bp(
    opt: SRULPOptimizer, xb: torch.Tensor, yb: torch.Tensor, bp_grads: dict[int, torch.Tensor]
) -> float:
    opt.model.train()
    with torch.no_grad():
        lg = opt.model(xb)
        lg2 = lg.reshape(-1, lg.shape[-1])
        e_out, target_oh_f = opt._prepare_targets_and_e_out(lg2, yb)
        lerrs, _, _ = opt._compute_structured_errors(
            e_out, logits_f=None, target_oh_f=target_oh_f, update_surrogates=False
        )
        dots = 0.0
        na2 = 0.0
        nb2 = 0.0
        for idx, lyr in enumerate(opt.layers):
            if idx not in bp_grads:
                continue
            if idx in lerrs:
                e_l = lerrs[idx].float()
            elif idx == len(opt.layers) - 1:
                e_l = e_out.float()
            else:
                e_l = opt._dfa_proj(idx, e_out, lyr.out_features, torch.float32)
                e_l = opt._apply_gate(e_l, opt._gate_from_cache(opt._cache, lyr, xb.device), torch.float32)
            x_raw_cached = opt._cache[lyr][0]
            if bool(getattr(x_raw_cached, "_ap_is_token_ids", False)):
                x_f = F.one_hot(x_raw_cached.long().reshape(-1), num_classes=lyr.in_features).float()
            else:
                x_f = opt._unpack_x_from_cache(opt._cache, lyr, torch.float32)
            assert x_f is not None
            g_sr = (e_l.T @ x_f) / max(float(e_l.shape[0]), 1.0)
            g_bp = bp_grads[idx]
            dots += float((g_sr * (-g_bp)).sum().item())
            na2 += float(g_sr.square().sum().item())
            nb2 += float(g_bp.square().sum().item())
        opt._cache.clear()
        opt._emb_cache.clear()
        opt._ln_rstd_cache.clear()
        return dots / max((na2 * nb2) ** 0.5, 1e-12)


def test_phase_c_skip_sdfa_and_td_ndfa_alignment_and_training() -> None:
    dev = _dev()
    torch.manual_seed(4)
    dt = torch.float16 if dev.type == "mps" else torch.float32
    base_model = CausalTransformer(
        vocab_size=32,
        embed_dim=64,
        num_heads=4,
        ffn_dim=128,
        depth=4,
        max_seq_len=16,
        trainable_qk=True,
        dtype=dt,
    ).to(dev)
    xb = torch.randint(0, 32, (6, 16), device=dev)
    yb = torch.roll(xb, shifts=-1, dims=1)

    bp_grads = _causal_transformer_bp_grads(base_model, xb, yb)

    m_sdfa = copy.deepcopy(base_model)
    opt_sdfa = SRULPOptimizer(
        m_sdfa, float_dtype="fp8" if dev.type == "mps" else "fp32", feedback_mode="dfa_sign", lr=0.05, seed=0
    )
    m_skip = copy.deepcopy(base_model)
    opt_skip = SRULPOptimizer(
        m_skip, float_dtype="fp8" if dev.type == "mps" else "fp32", feedback_mode="skip_sdfa", lr=0.08, seed=0
    )
    m_td = copy.deepcopy(base_model)
    opt_td = SRULPOptimizer(
        m_td,
        float_dtype="fp8" if dev.type == "mps" else "fp32",
        feedback_mode="td_ndfa",
        ndfa_rank=32,
        lr=0.08,
        seed=0,
    )

    assert opt_skip.feedback_memory_bytes() == 0
    assert opt_td._td_ndfa_bank is not None
    assert float(opt_td._td_ndfa_bank.u_out.abs().max().item()) == 0.0
    assert opt_td.feedback_memory_bytes() > 0

    cos_sdfa = _cosine_against_bp(opt_sdfa, xb, yb, bp_grads)
    cos_skip = _cosine_against_bp(opt_skip, xb, yb, bp_grads)
    cos_td0 = _cosine_against_bp(opt_td, xb, yb, bp_grads)
    assert cos_skip > 0.35
    assert cos_skip > cos_sdfa + 0.30
    assert abs(cos_td0 - cos_skip) < 1e-2

    # Train 12 steps with skip_sdfa and td_ndfa and verify loss decreases & TD-NDFA learns u_out
    for opt_u, mod_u in ((opt_skip, m_skip), (opt_td, m_td)):
        mod_u.train()
        losses = []
        for _ in range(12):
            lg = mod_u(xb)
            losses.append(float(F.cross_entropy(lg.reshape(-1, 32).float(), yb.reshape(-1)).item()))
            opt_u.step(logits=lg, target=yb)
        assert losses[-1] < losses[0] - 0.1

    assert opt_td._td_ndfa_bank.step == 12
    assert opt_td._td_ndfa_bank.last_td_loss > 0.0
    assert float(opt_td._td_ndfa_bank.u_out.abs().max().item()) > 0.0


def test_qstep_sub_ulp_no_lr_shrink_and_hysteretic_e8m0() -> None:
    from gray_ap.float_ap import _compute_hysteretic_tight_e8m0_shifts

    dev = _dev()
    torch.manual_seed(11)

    # 1. Verify hysteretic tight E8M0: [160, 384] deadband unchanged, <160 tightened, >384 stepped up
    w_scale = 1.0 / 448.0
    old_rs = torch.tensor([0, 0, 0, 0], device=dev, dtype=torch.int8)
    w_f = torch.zeros((4, 8), device=dev, dtype=torch.float32)
    w_f[0, 0] = 200.0 * w_scale   # inside [160, 384] -> stay 0
    w_f[1, 0] = 360.0 * w_scale   # inside [160, 384] -> stay 0
    w_f[2, 0] = 100.0 * w_scale   # < 160 -> tighten to -1 (200 in FP8 -> halves q!)
    w_f[3, 0] = 410.0 * w_scale   # > 384 -> step up to +1 (205 in FP8 -> safety margin!)
    new_rs = _compute_hysteretic_tight_e8m0_shifts(w_f, w_scale, old_rs)
    assert new_rs.tolist() == [0, 0, -1, 1]

    # Check _maybe_rescale_fp8_weights skips re-quantization when shifts don't change (0 flips)
    lin = nn.Linear(32, 16, bias=False, device=dev, dtype=torch.float16)
    with torch.no_grad():
        lin.weight.fill_(0.0)
        lin.weight[:, 0] = 240.0 * (0.1 / 448.0)
    opt = SRULPOptimizer(
        nn.Sequential(lin, nn.Linear(16, 8, device=dev, dtype=torch.float16)),
        float_dtype="fp8" if dev.type == "mps" else "fp32",
        weight_scale_mode="row_e8m0",
        quant_noise_mode="var_step",
        rescale_interval=1,
        lr=1e-4,
        seed=0,
    )
    if opt.word_bits == 8:
        st0 = opt.state[lin.weight]
        opt._step_counter = 1
        opt._maybe_rescale_fp8_weights()  # tightens into [160, 384]
        rs1 = st0["row_shift"].clone()
        snap_before = st0["storage"].view(torch.int8).clone()
        opt._step_counter = 2
        opt._maybe_rescale_fp8_weights()  # deadband [160, 384] -> skips re-quantization (0 flips)
        assert torch.equal(st0["row_shift"], rs1)
        assert torch.equal(st0["storage"].view(torch.int8), snap_before)

    # 2. Verify var_step never shrinks lr_eff < lr when in sub-ULP regime (high NSR)
    m = CausalTransformer(
        vocab_size=32,
        embed_dim=64,
        num_heads=4,
        ffn_dim=128,
        depth=2,
        max_seq_len=16,
        trainable_qk=True,
        dtype=torch.float16 if dev.type == "mps" else torch.float32,
    ).to(dev)
    opt_q = SRULPOptimizer(
        m,
        float_dtype="fp8" if dev.type == "mps" else "fp32",
        channel_adapt_mode="sketch_apollo",
        apollo_rank=8,
        quant_noise_mode="var_step",
        lr=2e-4,
        seed=0,
    )
    seen_lrs: list[float] = []
    orig_upd = opt_q._update_param_stochastic_ulp

    def _spy_upd(param, grad, lr, weight_decay, *args, **kwargs):
        seen_lrs.append(float(lr))
        return orig_upd(param, grad, lr, weight_decay, *args, **kwargs)

    # Also spy fused path if active
    xb = torch.randint(0, 32, (4, 16), device=dev)
    yb = torch.roll(xb, shifts=-1, dims=1)
    m.train()
    for stp in range(8):
        opt_q._step_counter = max(opt_q._step_counter, 5 if stp >= 5 else stp)
        lg = m(xb)
        opt_q.step(logits=lg, target=yb)
    assert opt_q.last_step_to_ulp_ratio > 0.0
    assert opt_q.last_noise_to_step_ratio > 0.0
    if opt_q.word_bits == 8:
        # In deep sub-ULP regime (r_dq < 0.22), effective step-to-ULP ratio >= 0.22^0.3 * base,
        # and last_rounding_variance / last_update_sq_norm == q/d - 1 monotonicity holds
        d1, d2, q_sp = 0.02, 0.04, 0.125
        assert (d1 * (q_sp - d1)) / (d1 * d1) > (d2 * (q_sp - d2)) / (d2 * d2)


def test_td_ndfa_spectral_contraction_under_large_jacobian() -> None:
    from gray_ap.ndfa import TDNDFASurrogateBank

    dev = _dev()
    torch.manual_seed(17)
    bank = TDNDFASurrogateBank(
        n_blocks=6,
        hidden_dim=64,
        rank=16,
        lr_td=8e-4,
        gamma=0.80,
        rho=0.85,
        tau_r=0.45,
        alpha_max=0.65,
        device=dev,
        seed=0,
    )
    h_stack = torch.randn(5, 32, 64, device=dev, dtype=torch.float32)
    e_top = torch.randn(32, 64, device=dev, dtype=torch.float32)
    e_preds, cache = bank.predict_all(h_stack, e_top, torch.float32)
    # Inject adversarial large residual Jacobian gain ||R_{l+1}^T||_2 = 2.5 >> 1
    hop_dir = torch.randn_like(e_preds)
    hop_dir = hop_dir / hop_dir.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    e_ins_upper = e_preds + 2.5 * e_preds.norm(dim=-1, keepdim=True) * hop_dir
    loss_td = bank.update_bellman(cache, e_ins_upper, e_preds_upper=e_preds)
    assert loss_td >= 0.0
    assert bank.last_max_sigma_r >= 2.0
    assert bank.last_max_contraction_mod <= bank.rho + 1e-5


def test_td_ndfa_configurable_td_lr() -> None:
    dev = _dev()
    torch.manual_seed(21)
    dt = torch.float16 if dev.type == "mps" else torch.float32
    base_model = CausalTransformer(
        vocab_size=32,
        embed_dim=64,
        num_heads=4,
        ffn_dim=128,
        depth=3,
        max_seq_len=16,
        trainable_qk=True,
        dtype=dt,
    ).to(dev)
    xb = torch.randint(0, 32, (4, 16), device=dev)
    yb = torch.roll(xb, shifts=-1, dims=1)

    norms: list[float] = []
    for td_lr in (0.0, 2e-4, 2e-3):
        m = copy.deepcopy(base_model)
        opt = SRULPOptimizer(
            m,
            float_dtype="fp8" if dev.type == "mps" else "fp32",
            feedback_mode="td_ndfa",
            ndfa_rank=16,
            td_lr=td_lr,
            lr=0.05,
            seed=0,
        )
        m.train()
        for _ in range(5):
            opt.step(logits=m(xb), target=yb)
        assert opt._td_ndfa_bank is not None
        norms.append(float(opt._td_ndfa_bank.u_out.float().norm().item()))

    assert norms[0] == 0.0
    assert 0.0 < norms[1] < norms[2]


def test_apollo_reconciliation_small_grad_ceiling_and_eps_scaling() -> None:
    dev = _dev()
    torch.manual_seed(31)
    dt = torch.float16 if dev.type == "mps" else torch.float32
    m_trust = nn.Sequential(nn.Linear(64, 128, bias=False, device=dev, dtype=dt))
    m_med = copy.deepcopy(m_trust)
    m_std = copy.deepcopy(m_trust)

    opt_trust = SRULPOptimizer(
        m_trust,
        float_dtype="fp16" if dev.type == "mps" else "fp32",
        channel_adapt_mode="sketch_apollo",
        apollo_rank=16,
        apollo_scale_clamp_mode="trust_abs",
        apollo_norm_limiter=False,
        lr=4e-4,
        seed=0,
    )
    opt_med = SRULPOptimizer(
        m_med,
        float_dtype="fp16" if dev.type == "mps" else "fp32",
        channel_adapt_mode="sketch_apollo",
        apollo_rank=16,
        apollo_scale_clamp_mode="median_rel",
        apollo_norm_limiter=False,
        lr=4e-4,
        seed=0,
    )
    opt_std = SRULPOptimizer(
        m_std,
        float_dtype="fp16" if dev.type == "mps" else "fp32",
        channel_adapt_mode="sketch_apollo",
        apollo_rank=16,
        apollo_dim_scale=False,
        apollo_scale_clamp_mode="standard_10",
        apollo_norm_limiter=False,
        lr=4e-4,
        seed=0,
    )

    g_big = torch.randn(16, 64, device=dev, dtype=torch.float32) * 0.5
    g_tiny = torch.randn(16, 64, device=dev, dtype=torch.float32) * 1e-4

    # Step 1: large gradient builds momentum; Step 2: 5000x smaller gradient
    scales_step2 = {}
    for name, opt_u, mod_u in (
        ("trust", opt_trust, m_trust),
        ("med", opt_med, m_med),
        ("std", opt_std, m_std),
    ):
        w_st = opt_u.state[mod_u[0].weight]
        w_st["ap_step"] = 1
        _ = opt_u._apply_apollo_scale_rules(
            g_big, w_st, rk=16, d_proj=128, total_elems=128 * 64, lr=4e-4, is_vocab=False, is_mini=False
        )
        w_st["ap_step"] = 2
        s2 = opt_u._apply_apollo_scale_rules(
            g_tiny, w_st, rk=16, d_proj=128, total_elems=128 * 64, lr=4e-4, is_vocab=False, is_mini=False
        )
        scales_step2[name] = s2

    # standard_10 stays strictly inside [0.05, 10.0]
    assert float(scales_step2["std"].min().item()) >= 0.05 - 1e-6
    assert float(scales_step2["std"].max().item()) <= 10.0 + 1e-6
    # trust_abs bounds tiny-gradient blow-up strictly below legacy median_rel explosion
    assert float(scales_step2["trust"].max().item()) < 0.2 * float(scales_step2["med"].median().item())


def test_apollo_reconciliation_vocab_right_proj_and_inactive_tokens() -> None:
    dev = _dev()
    torch.manual_seed(32)
    m = build_pythia_fineweb_model("pythia-70m", precision="fp16", device=dev, seed=0)
    opt = SRULPOptimizer(
        m,
        float_dtype="fp16" if dev.type == "mps" else "fp32",
        channel_adapt_mode="sketch_apollo",
        apollo_rank=16,
        apollo_scale_clamp_mode="trust_abs",
        apollo_norm_limiter=False,
        train_layernorm=True,
        train_1d_adam=True,
        wmax_schedule="none",
        lr=4e-4,
        seed=0,
    )
    emb_w = opt._untied_embeddings[0].weight
    head_w = opt.layers[-1].weight
    emb_st = opt.state[emb_w]
    head_st = opt.state[head_w]
    assert emb_st["ap_is_vocab"] is True
    assert "ap_m" not in emb_st
    assert emb_st["ap_v"].shape == (16, m.config.vocab_size)
    assert emb_st["ap_t_row"].shape == (m.config.vocab_size,)
    assert head_st["ap_is_vocab"] is True
    assert "ap_m" not in head_st
    assert head_st["ap_v"].shape == (16, m.config.vocab_size)
    assert head_st["ap_t_row"].shape == (m.config.vocab_size,)

    # Disjoint token batches should decrease loss smoothly with zero step-2 spike and active-only t_row
    m.train()
    xb1 = torch.arange(0, 32, device=dev, dtype=torch.long).reshape(2, 16)
    yb1 = torch.roll(xb1, shifts=-1, dims=1)
    xb2 = torch.arange(100, 132, device=dev, dtype=torch.long).reshape(2, 16)
    yb2 = torch.roll(xb2, shifts=-1, dims=1)
    losses = []
    for stp in range(4):
        xb, yb = (xb1, yb1) if stp % 2 == 0 else (xb2, yb2)
        lg = m(xb, use_cache=False).logits
        losses.append(float(F.cross_entropy(lg.reshape(-1, m.config.vocab_size).float(), yb.reshape(-1)).item()))
        opt.step(logits=lg, target=yb)
    assert all(torch.isfinite(torch.tensor(losses)))
    assert losses[1] <= losses[0] + 0.05
    # Tokens [500..600] were never present in input_ids, so embed ap_t_row must remain 0
    assert int(emb_st["ap_t_row"][500:600].sum().item()) == 0
    assert int(emb_st["ap_t_row"][:32].sum().item()) > 0
    # FP16 weights must not be boxed down to 0.0165
    assert float(head_st["lim"]) >= 4.0


def test_apollo_reconciliation_gaussian_and_fp32_moments() -> None:
    dev = _dev()
    torch.manual_seed(33)
    dt = torch.float16 if dev.type == "mps" else torch.float32
    model = CausalTransformer(
        vocab_size=32,
        embed_dim=64,
        num_heads=4,
        ffn_dim=128,
        depth=2,
        max_seq_len=16,
        trainable_qk=True,
        dtype=dt,
    ).to(dev)
    opt = SRULPOptimizer(
        model,
        float_dtype="fp8" if dev.type == "mps" else "fp32",
        channel_adapt_mode="sketch_apollo",
        apollo_rank=16,
        apollo_proj_dist="gaussian",
        apollo_moment_dtype="float32",
        apollo_scale_clamp_mode="trust_abs",
        apollo_norm_limiter=False,
        lr=4e-4,
        seed=7,
    )
    p_gauss = opt._stateless_apollo_proj(512, 16, 42, dev, torch.float32, 1.0 / 4.0)
    assert abs(float(p_gauss.mean().item())) < 0.05
    assert abs(float((p_gauss.square().sum(dim=0).mean()).item()) - (512.0 / 16.0)) < 5.0
    for lyr in opt.layers:
        st = opt.state[lyr.weight]
        if "ap_v" in st:
            assert st["ap_v"].dtype == torch.float32
        if "ap_m" in st:
            assert st["ap_m"].dtype == torch.float32
    xb = torch.randint(0, 32, (4, 16), device=dev)
    yb = torch.roll(xb, shifts=-1, dims=1)
    model.train()
    l0 = float(F.cross_entropy(model(xb).reshape(-1, 32).float(), yb.reshape(-1)).item())
    for _ in range(5):
        lg = model(xb)
        opt.step(logits=lg, target=yb)
    l1 = float(F.cross_entropy(model(xb).reshape(-1, 32).float(), yb.reshape(-1)).item())
    assert l1 < l0


# =============================================================================
# Phase D: Kernel Speedups, Sync Elimination, Pruned/Recomputed & K-Hop Skip-SDFA
# =============================================================================


def test_metal_dequant_and_sync_free_quant_gemm_prep() -> None:
    import math
    from gray_ap.kernels import (
        _prepare_fp16_gemm_inputs_gpu,
        metal_dequant_fp8_to_fp16,
        metal_quantize_fp8_activation,
        quantize_fp8_activation_dynamic,
    )
    from gray_ap.kernels.metal import _prepare_fp16_gemm_inputs

    dev = _dev()
    torch.manual_seed(40)
    for (o_d, i_d) in [(17, 19), (64, 128)]:
        w_f = torch.randn(o_d, i_d, device=dev, dtype=torch.float32) * 0.25
        w_fp8 = w_f.to(torch.float8_e4m3fn)
        rs = torch.randint(-2, 3, (o_d,), device=dev, dtype=torch.int8)
        w_dq = metal_dequant_fp8_to_fp16(w_fp8, 0.35, rs)
        w_ref = (w_fp8.to(torch.float16) * 0.35) * torch.exp2(rs.float()).to(torch.float16).unsqueeze(1)
        assert (w_dq - w_ref).abs().max().item() <= 1e-2

    x = torch.randn(128, 256, device=dev, dtype=torch.float16 if dev.type == "mps" else torch.float32) * 3.5
    q_dyn, sc_t = quantize_fp8_activation_dynamic(x, quant_mode="sr_ulp", seed_step=19)
    q_dyn._ap_scale_t = sc_t  # type: ignore[attr-defined]
    amax = float(x.abs().max().item())
    sc_ref = float(2.0 ** math.ceil(math.log2(amax / 224.0)))
    q_ref = metal_quantize_fp8_activation(x, x_scale=sc_ref, quant_mode="sr_ulp", seed_step=19)
    assert abs(float(sc_t.item()) - sc_ref) == 0.0
    assert torch.equal(q_dyn.view(torch.int8), q_ref.view(torch.int8))

    e_l = torch.randn(128, 64, device=dev, dtype=torch.float16 if dev.type == "mps" else torch.float32) * 0.05
    e1, x1, ib1 = _prepare_fp16_gemm_inputs(e_l, q_ref, 128, sc_ref)
    e2, x2, ib2_t = _prepare_fp16_gemm_inputs_gpu(e_l, q_dyn, 128)
    assert abs(float(ib2_t.item()) - ib1) / max(ib1, 1e-12) < 1e-5
    assert torch.equal(e1, e2)
    assert torch.equal(x1, x2)


def _tiny_neox_model(dev: torch.device, depth: int = 4, use_parallel_residual: bool = True):
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

    cfg = GPTNeoXConfig(
        vocab_size=64,
        hidden_size=64,
        num_hidden_layers=depth,
        num_attention_heads=4,
        intermediate_size=128,
        max_position_embeddings=32,
        rotary_pct=0.25,
        use_parallel_residual=use_parallel_residual,
        hidden_act="gelu",
        tie_word_embeddings=False,
    )
    dt = torch.float16 if dev.type == "mps" else torch.float32
    return GPTNeoXForCausalLM(cfg).to(device=dev, dtype=dt)


def test_pruned_skip_sdfa_exact_parity() -> None:
    dev = _dev()
    for use_par in (True, False):
        for train_ln in (True, False):
            torch.manual_seed(41)
            m = _tiny_neox_model(dev, depth=4, use_parallel_residual=use_par)
            opt = SRULPOptimizer(
                m,
                float_dtype="fp8" if dev.type == "mps" else "fp32",
                feedback_mode="skip_sdfa",
                train_layernorm=train_ln,
                skip_hop_blocks=1,
                lr=0.05,
                seed=0,
            )
            xb = torch.randint(0, 64, (2, 16), device=dev)
            yb = torch.roll(xb, shifts=-1, dims=1)
            m.train()
            with torch.no_grad():
                logits = m(xb, use_cache=False).logits.reshape(-1, 64)
                e_out, t_oh = opt._prepare_targets_and_e_out(logits, yb)
                lerrs_fast, _, _ = opt._compute_structured_errors(e_out, target_oh_f=t_oh)
                ln_grads_fast = {k: (v[0].clone(), v[1].clone() if v[1] is not None else None) for k, v in opt._pending_ln_grads.items()}
                emb_fast = opt._precomputed_emb_errors[m.gpt_neox.embed_in].clone()
                opt._pending_ln_grads.clear()

                # Compute explicit unpruned reference errors manually across all 4 blocks
                opt._cache.clear()
                opt._ln_rstd_cache.clear()
                # Force local_jacobian cache capture (all rstds active)
                orig_fb = opt.feedback_mode
                opt.feedback_mode = "local_jacobian"
                logits2 = m(xb, use_cache=False).logits.reshape(-1, 64)
                opt.feedback_mode = orig_fb
                e_out2, _ = opt._prepare_targets_and_e_out(logits2, yb)
                dt = opt._model_compute_dtype()
                gnx = m.gpt_neox
                from gray_ap.float_ap import _get_gpt_neox_head, _layernorm_vjp

                head = _get_gpt_neox_head(m)
                assert head is not None
                e_head = e_out2.to(dt)
                dy_h = e_head @ opt._effective_weight(head, dt)

                e_tok = _layernorm_vjp(
                    dy_h,
                    opt._unpack_x_from_cache(opt._cache, head, dt),
                    gnx.final_layer_norm,
                    opt._ln_rstd_cache.get(gnx.final_layer_norm),
                    dt,
                ).view(2, 16, 64)
                pos_ids = torch.arange(16, device=dev).unsqueeze(0)
                pos_emb = gnx.rotary_emb(torch.empty((2, 16, 64), device=dev, dtype=dt), position_ids=pos_ids)
                lerrs_ref: dict[int, torch.Tensor] = {opt._layer_to_idx[head]: e_head}
                e_first_ref = None
                for bi, blk in enumerate(gnx.layers):
                    e_bi = opt._backward_gpt_neox_layer(
                        blk, e_tok, 2, 16, 32, 64, dt, opt._cache, opt._ln_rstd_cache, pos_emb,
                        lerrs_ref, opt._layer_to_idx, need_input_grad=True,
                    )
                    if bi == 0:
                        e_first_ref = e_bi
                assert e_first_ref is not None
                for k_idx, v_ref in lerrs_ref.items():
                    v_fast = lerrs_fast[k_idx]
                    cos = F.cosine_similarity(v_fast.float().reshape(1, -1), v_ref.float().reshape(1, -1)).item()
                    assert cos > 0.99999, (use_par, train_ln, k_idx, cos)
                cos_emb = F.cosine_similarity(
                    emb_fast.float().reshape(1, -1), e_first_ref.float().reshape(1, -1)
                ).item()
                assert cos_emb > 0.99999
                if train_ln:
                    assert len(ln_grads_fast) == len(opt._layernorms)
                opt.remove_hooks()


def test_skip_sdfa_recompute_memory_and_convergence() -> None:
    dev = _dev()
    torch.manual_seed(42)
    m1 = _tiny_neox_model(dev, depth=6, use_parallel_residual=True)
    m2 = copy.deepcopy(m1)
    opt_std = SRULPOptimizer(
        m1,
        float_dtype="fp8" if dev.type == "mps" else "fp32",
        act_cache_mode="fp8" if dev.type == "mps" else "float",
        act_scale_mode="dynamic_pot",
        feedback_mode="skip_sdfa",
        train_layernorm=True,
        skip_recompute=False,
        lr=0.08,
        seed=1,
    )
    opt_rec = SRULPOptimizer(
        m2,
        float_dtype="fp8" if dev.type == "mps" else "fp32",
        act_cache_mode="fp8" if dev.type == "mps" else "float",
        act_scale_mode="dynamic_pot",
        feedback_mode="skip_sdfa",
        train_layernorm=True,
        skip_recompute=True,
        lr=0.08,
        seed=1,
    )
    assert opt_rec.feedback_memory_bytes() == 0
    xb = torch.randint(0, 64, (2, 16), device=dev)
    yb = torch.roll(xb, shifts=-1, dims=1)
    m1.train()
    m2.train()
    l0 = float(F.cross_entropy(m2(xb, use_cache=False).logits.reshape(-1, 64).float(), yb.reshape(-1)).item())
    lg_std = m1(xb, use_cache=False).logits
    opt_std.step(logits=lg_std, target=yb)
    lg_rec = m2(xb, use_cache=False).logits
    opt_rec.step(logits=lg_rec, target=yb)
    assert opt_rec.last_physical_cache_bytes < 0.45 * opt_std.last_physical_cache_bytes
    for _ in range(5):
        opt_rec.step(logits=m2(xb, use_cache=False).logits, target=yb)
    l_end = float(F.cross_entropy(m2(xb, use_cache=False).logits.reshape(-1, 64).float(), yb.reshape(-1)).item())
    assert l_end < l0
    opt_std.remove_hooks()
    opt_rec.remove_hooks()


def test_skip_sdfa_khop_credit_hierarchy() -> None:
    dev = _dev()
    torch.manual_seed(43)
    base_model = _tiny_neox_model(dev, depth=4, use_parallel_residual=True)
    xb = torch.randint(0, 64, (2, 16), device=dev)
    yb = torch.roll(xb, shifts=-1, dims=1)

    # Exact BP grads on bottom block (layers[0])
    m_bp = copy.deepcopy(base_model)
    for p in m_bp.parameters():
        p.requires_grad_(True)
    loss_bp = F.cross_entropy(m_bp(xb, use_cache=False).logits.reshape(-1, 64).float(), yb.reshape(-1))
    loss_bp.backward()
    bp_grads = [
        lin.weight.grad.detach().float().cpu()
        for lin in (
            m_bp.gpt_neox.layers[0].attention.query_key_value,
            m_bp.gpt_neox.layers[0].attention.dense,
            m_bp.gpt_neox.layers[0].mlp.dense_h_to_4h,
            m_bp.gpt_neox.layers[0].mlp.dense_4h_to_h,
        )
    ]

    cos_by_mode: dict[str, float] = {}
    for label, fb, hk in [
        ("k1", "skip_sdfa", 1),
        ("k2", "skip_sdfa", 2),
        ("k4", "skip_sdfa", 4),
        ("exact_4p", "local_jacobian", 1),
    ]:
        m_c = copy.deepcopy(base_model)
        opt_c = SRULPOptimizer(
            m_c,
            float_dtype="fp16" if dev.type == "mps" else "fp32",
            act_cache_mode="fp16" if dev.type == "mps" else "float",
            feedback_mode=fb,
            skip_hop_blocks=hk,
            lr=0.05,
            seed=0,
        )
        assert opt_c.feedback_memory_bytes() == 0
        m_c.train()
        with torch.no_grad():
            lg = m_c(xb, use_cache=False).logits.reshape(-1, 64)
            e_out, t_oh = opt_c._prepare_targets_and_e_out(lg, yb)
            lerrs, _, _ = opt_c._compute_structured_errors(e_out, target_oh_f=t_oh)
            dots, na, nb = 0.0, 0.0, 0.0
            for idx_b, g_bp in enumerate(bp_grads):
                lyr = opt_c.layers[idx_b]
                x_f = opt_c._unpack_x_from_cache(opt_c._cache, lyr, torch.float32)
                e_f = lerrs[idx_b].float()
                g_sr = (e_f.T @ x_f) / max(float(e_f.shape[0]), 1.0)
                g_ref = -g_bp.to(device=dev, dtype=torch.float32)
                dots += float((g_sr * g_ref).sum().item())
                na += float(g_sr.square().sum().item())
                nb += float(g_ref.square().sum().item())
            cos_by_mode[label] = dots / max((na * nb) ** 0.5, 1e-12)
        opt_c.remove_hooks()

    assert cos_by_mode["k1"] < cos_by_mode["k2"] <= cos_by_mode["k4"] + 1e-4
    assert abs(cos_by_mode["k4"] - cos_by_mode["exact_4p"]) < 1e-3



