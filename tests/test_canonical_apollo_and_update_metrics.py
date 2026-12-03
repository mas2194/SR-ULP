"""Tests verifying bit-faithful canonical APOLLO equivalence and same-state update metrics."""

from __future__ import annotations

import copy
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.baselines_zoo import (
    All2DRankScaledOptimizer,
    ApolloAll2DOptimizer,
    ApolloMiniOptimizer,
    ApolloOptimizer,
    PureApolloOptimizer,
)
import experiments.benchmark_fineweb_edu_1b as bm
from gray_ap import (
    FP8Embedding,
    FP8Linear,
    SRULPOptimizer,
    ShadowApolloStateTracker,
    is_metal_available,
    probe_apollo_update_alignment,
    track_apollo_update_trajectory,
)
from gray_ap.apollo_core import (
    apollo_epoch_seed,
    apollo_gaussian_proj,
    apollo_lowrank_scale_from_projected,
    round_f32_to_bf16_sr,
)


def _device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class _MiniLM(nn.Module):
    """Minimal untied GPT-style LM covering embed_in, rectangular attn/mlp (O>=I and O<I), LN, bias, lm_head."""

    def __init__(self, vocab: int = 256, dim: int = 64, device: torch.device | str = "cpu") -> None:
        super().__init__()
        self.gpt_neox_style = True
        self.embed_in = nn.Embedding(vocab, dim, device=device)
        self.attn_qkv = nn.Linear(dim, 3 * dim, bias=True, device=device)
        self.attn_out = nn.Linear(dim, dim, bias=True, device=device)
        self.mlp_fc1 = nn.Linear(dim, 4 * dim, bias=True, device=device)
        self.mlp_fc2 = nn.Linear(4 * dim, dim, bias=True, device=device)
        self.ln_f = nn.LayerNorm(dim, device=device)
        self.lm_head = nn.Linear(dim, vocab, bias=False, device=device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embed_in(x)
        qkv = self.attn_qkv(h)
        q, k, v = torch.chunk(qkv, 3, dim=-1)
        h = h + self.attn_out(F.gelu(q) * 0.25 + k * 0.25 + v * 0.5)
        h = h + self.mlp_fc2(F.gelu(self.mlp_fc1(h)))
        h = self.ln_f(h)
        return self.lm_head(h)


def _literal_official_apollo_step(
    param: nn.Parameter,
    grad: torch.Tensor,
    state: dict[str, torch.Tensor | int],
    *,
    is_lowrank: bool,
    proj_matrix: torch.Tensor | None,
    right_proj: bool,
    lr: float,
    weight_decay: float,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-6,
    scale: float = 1.0,
    scale_type: str = "channel",
    nl_gamma: float = 1.01,
    apply_wd: bool = True,
) -> None:
    """Literal line-by-line transcription of ``zhuhanqing/APOLLO/apollo_torch/apollo.py``."""
    b1, b2 = betas
    state["step"] = int(state["step"]) + 1
    t = int(state["step"])

    exp_avg = state["exp_avg"]
    exp_avg_sq = state["exp_avg_sq"]
    assert isinstance(exp_avg, torch.Tensor) and isinstance(exp_avg_sq, torch.Tensor)

    g = grad.detach().float()
    if is_lowrank:
        assert proj_matrix is not None
        r_t = (g @ proj_matrix) if right_proj else (proj_matrix.T @ g)
        exp_avg.mul_(b1).add_(r_t, alpha=1.0 - b1)
        exp_avg_sq.mul_(b2).addcmul_(r_t, r_t, value=1.0 - b2)
        denom = exp_avg_sq.sqrt().add_(eps)
        norm_grad = exp_avg / denom
        norm_dim = 1 if right_proj else 0
        if scale_type == "channel":
            gsf = torch.norm(norm_grad, dim=norm_dim) / (torch.norm(r_t, dim=norm_dim) + 1e-8)
            scaled_grad = (g * gsf.unsqueeze(1)) if right_proj else (g * gsf.unsqueeze(0))
        else:
            gsf = torch.norm(norm_grad) / (torch.norm(r_t) + 1e-8)
            scaled_grad = g * gsf
        # Fira Norm-Growth Limiter on Frobenius norm
        sg_norm = torch.norm(scaled_grad)
        if "nl_prev" not in state:
            state["nl_prev"] = sg_norm.clone()
        else:
            prev_n = state["nl_prev"]
            assert isinstance(prev_n, torch.Tensor)
            limiter = max(float((sg_norm / (prev_n + 1e-8)).item()), nl_gamma) / nl_gamma
            scaled_grad = scaled_grad / limiter
            state["nl_prev"] = sg_norm / limiter
        if scale != 1.0:
            scaled_grad = scaled_grad * math.sqrt(scale)
    else:
        exp_avg.mul_(b1).add_(g, alpha=1.0 - b1)
        exp_avg_sq.mul_(b2).addcmul_(g, g, value=1.0 - b2)
        denom = exp_avg_sq.sqrt().add_(eps)
        scaled_grad = exp_avg / denom

    step_size = lr * math.sqrt(1.0 - b2 ** t) / (1.0 - b1 ** t)
    pf = param.data.float()
    delta = (-step_size) * scaled_grad
    if apply_wd and weight_decay > 0.0:
        delta = delta - (lr * weight_decay) * pf
    param.data.copy_((pf + delta).to(param.dtype))


def test_apollo_optimizer_matches_official_apollo_torch_reference() -> None:
    """ApolloOptimizer and ApolloMiniOptimizer must match zhuhanqing/APOLLO step-for-step over 10 steps."""
    torch.manual_seed(7)
    m_ref = _MiniLM(vocab=256, dim=64, device="cpu")
    m_imp = copy.deepcopy(m_ref)

    lr = 2e-3
    wd = 0.05
    rank = 8
    gap = 3
    opt_imp = ApolloOptimizer(
        m_imp.named_parameters(),
        lr=lr,
        rank=rank,
        weight_decay=wd,
        seed=42,
        update_proj_gap=gap,
    )

    ref_states: dict[nn.Parameter, dict[str, torch.Tensor | int]] = {}
    ref_meta: dict[nn.Parameter, tuple[bool, int, bool]] = {}
    lin_idx = 0
    for name, p in m_ref.named_parameters():
        is_lr = name.startswith(("attn_", "mlp_")) and p.ndim == 2
        if p.ndim == 2 and not name.startswith("embed_in"):
            ap_seed = (42 + 1009 * lin_idx + 7) & 0x7FFFFFFF
            lin_idx += 1
        elif p.ndim == 2:
            ap_seed = (42 + 99991) & 0x7FFFFFFF
        else:
            ap_seed = 0
        if is_lr:
            right_proj = p.shape[0] >= p.shape[1]
            lr_shape = (p.shape[0], rank) if right_proj else (rank, p.shape[1])
            ref_states[p] = {
                "step": 0,
                "exp_avg": torch.zeros(lr_shape, dtype=torch.float32),
                "exp_avg_sq": torch.zeros(lr_shape, dtype=torch.float32),
            }
            ref_meta[p] = (True, ap_seed, right_proj)
        else:
            ref_states[p] = {
                "step": 0,
                "exp_avg": torch.zeros_like(p, dtype=torch.float32),
                "exp_avg_sq": torch.zeros_like(p, dtype=torch.float32),
            }
            ref_meta[p] = (False, ap_seed, False)

    for step_idx in range(10):
        xb = torch.randint(0, 32, (2, 16))
        yb = torch.randint(0, 256, (2, 16))

        # Inject a 10x spike on step 5 to trigger Fira Norm-Growth Limiter
        loss_scale = 10.0 if step_idx == 5 else 1.0

        m_ref.zero_grad(set_to_none=True)
        (F.cross_entropy(m_ref(xb).reshape(-1, 256), yb.reshape(-1)) * loss_scale).backward()

        m_imp.zero_grad(set_to_none=True)
        (F.cross_entropy(m_imp(xb).reshape(-1, 256), yb.reshape(-1)) * loss_scale).backward()

        w_before = [p.detach().clone() for _, p in m_imp.named_parameters()]

        for _name, p in m_ref.named_parameters():
            assert p.grad is not None
            is_lr, ap_seed, right_proj = ref_meta[p]
            proj = None
            if is_lr:
                s_ep = apollo_epoch_seed(ap_seed, step_idx, gap)
                p_rows = p.shape[1] if right_proj else p.shape[0]
                proj = apollo_gaussian_proj(p_rows, rank, s_ep, p.device, torch.float32, rank)
            _literal_official_apollo_step(
                p,
                p.grad,
                ref_states[p],
                is_lowrank=is_lr,
                proj_matrix=proj,
                right_proj=right_proj,
                lr=lr,
                weight_decay=wd,
                apply_wd=(p.ndim >= 2),
            )
        opt_imp.step()

        for (nm, p_ref), (_, p_imp), wb in zip(
            m_ref.named_parameters(), m_imp.named_parameters(), w_before, strict=True
        ):
            u_ref = p_ref.detach() - wb
            u_imp = p_imp.detach() - wb
            cos = float(F.cosine_similarity(u_ref.reshape(1, -1), u_imp.reshape(1, -1)).item())
            rel_err = float((u_imp - u_ref).norm().item() / max(u_ref.norm().item(), 1e-12))
            assert cos > 0.99999, f"Step {step_idx} {nm} cos={cos}"
            assert rel_err < 2e-4, f"Step {step_idx} {nm} rel_err={rel_err}"
            max_w_diff = float((p_imp.detach() - p_ref.detach()).abs().max().item())
            assert max_w_diff < 2e-6, f"Step {step_idx} {nm} max_w_diff={max_w_diff}"

    # Also verify ApolloMiniOptimizer matches scale=128.0, rank=1, scale_type="tensor"
    m_mini_ref = _MiniLM(vocab=256, dim=64, device="cpu")
    m_mini_imp = copy.deepcopy(m_mini_ref)
    opt_mini = ApolloMiniOptimizer(m_mini_imp.named_parameters(), lr=lr, weight_decay=wd, seed=11)
    assert opt_mini.param_groups[0]["rank"] == 1
    assert opt_mini.param_groups[0]["scale"] == 128.0
    assert opt_mini.param_groups[0]["scale_type"] == "tensor"
    xb = torch.randint(0, 32, (2, 16))
    yb = torch.randint(0, 256, (2, 16))
    loss_before = float(F.cross_entropy(m_mini_imp(xb).reshape(-1, 256), yb.reshape(-1)).item())
    for _ in range(5):
        opt_mini.zero_grad(set_to_none=True)
        F.cross_entropy(m_mini_imp(xb).reshape(-1, 256), yb.reshape(-1)).backward()
        opt_mini.step()
    loss_after = float(F.cross_entropy(m_mini_imp(xb).reshape(-1, 256), yb.reshape(-1)).item())
    assert loss_after < loss_before
    assert PureApolloOptimizer is All2DRankScaledOptimizer


def test_sr_ulp_canonical_apollo_same_state_update_conversion() -> None:
    """SR-ULP canonical APOLLO must convert G_BP -> U faithfully (including inactive embed_in rows)."""
    dev = _device()
    torch.manual_seed(17)
    m_canon = _MiniLM(vocab=256, dim=64, device=dev).to(torch.float16)
    m_trust = copy.deepcopy(m_canon)

    # Batch uses only tokens [0..23] so >90% of embed_in rows are inactive on every step
    batches = [
        (
            torch.randint(0, 24, (2, 16), device=dev),
            torch.randint(0, 256, (2, 16), device=dev),
        )
        for _ in range(6)
    ]

    opt_canon = SRULPOptimizer(
        m_canon,
        float_dtype="fp16",
        channel_adapt_mode="apollo",
        apollo_rank=8,
        apollo_moment_dtype="float32",
        ortho_mode=False,
        train_layernorm=True,
        train_1d_adam=True,
        lr=8e-4,
        weight_decay=0.05,
        seed=3,
    )
    # Use legacy alias "sketch_apollo" to verify backward compatibility -> "sketch_trust"
    opt_trust = SRULPOptimizer(
        m_trust,
        float_dtype="fp16",
        channel_adapt_mode="sketch_apollo",
        apollo_rank=8,
        apollo_moment_dtype="float32",
        ortho_mode=False,
        train_layernorm=True,
        train_1d_adam=True,
        lr=8e-4,
        weight_decay=0.05,
        seed=3,
    )
    assert opt_trust.channel_adapt_mode == "sketch_trust"

    loss_fn = lambda lg, tgt: F.cross_entropy(lg.reshape(-1, 256).float(), tgt.reshape(-1))
    tracker = ShadowApolloStateTracker(m_trust, rank=8, seed=3)

    for xb, yb in batches[:-1]:
        opt_canon.forward_step(xb, yb)
        tracker.step_from_model_batch(m_trust, opt_trust, xb, yb, loss_fn, lr=8e-4, weight_decay=0.05)
        opt_trust.forward_step(xb, yb)

    xb_p, yb_p = batches[-1]
    # Snapshot weights + moments before probe to assert 100% non-destructive probing
    w_snap = {n: opt_canon._effective_param_f32(p).clone() for n, p in m_canon.named_parameters()}
    m_snap = opt_canon.state[m_canon.attn_qkv.weight]["ap_m"].clone()
    nl_snap = opt_canon.state[m_canon.attn_qkv.weight]["ap_nl_prev"].clone()
    emb_m_snap = opt_canon.state[m_canon.embed_in.weight]["adam_m"].clone()
    step_snap = int(opt_canon._step_counter)

    res_canon = probe_apollo_update_alignment(
        m_canon, opt_canon, xb_p, yb_p, loss_fn=loss_fn, mc_samples=2
    )
    res_trust = probe_apollo_update_alignment(
        m_trust, opt_trust, xb_p, yb_p, loss_fn=loss_fn, apollo_tracker=tracker, apollo_rank=8, mc_samples=2
    )

    assert int(opt_canon._step_counter) == step_snap
    assert torch.equal(opt_canon.state[m_canon.attn_qkv.weight]["ap_m"], m_snap)
    assert torch.equal(opt_canon.state[m_canon.attn_qkv.weight]["ap_nl_prev"], nl_snap)
    assert torch.equal(opt_canon.state[m_canon.embed_in.weight]["adam_m"], emb_m_snap)
    for n, p in m_canon.named_parameters():
        assert torch.allclose(opt_canon._effective_param_f32(p), w_snap[n], atol=0.0, rtol=0.0)

    # Pure conversion accuracy with oracle BP gradients must be near-exact across ALL categories
    assert res_canon["cos_update_oracle_grad"] > 0.999, res_canon
    assert res_canon["relative_error_update_oracle_grad"] < 0.01, res_canon
    for cat in ("embed_in", "attn", "mlp", "lm_head", "layernorm", "bias"):
        c_stats = res_canon["by_category"][cat]
        assert c_stats["cos_update_oracle_grad"] > 0.995, (cat, c_stats)
        assert c_stats["relative_error_update_oracle_grad"] < 0.03, (cat, c_stats)

    # Pre/post same-state metrics vs canonical APOLLO on the real forward-only SR-ULP pass
    # Note: _MiniLM uses stateless DFA (cos_credit ~0.80), so cos_update_pre is bounded by credit alignment
    # while update_norm_ratio_pre is ~1.0 and cos_update_oracle_grad is >0.999.
    assert res_canon["cos_update_pre"] > 0.75, res_canon
    assert res_canon["cos_update_pre"] >= res_canon["cos_credit"], res_canon
    assert 0.94 < res_canon["update_norm_ratio_pre"] < 1.06, res_canon
    assert res_canon["cos_update_post"] > 0.70, res_canon
    assert res_canon["cos_update_mc"] >= res_canon["cos_update_post"] - 0.02

    # Custom sketch_trust heuristic must show materially larger update-conversion error than canonical APOLLO
    assert res_trust["relative_error_update_oracle_grad"] > 0.25, res_trust
    assert res_canon["relative_error_update_oracle_grad"] < 0.05 * res_trust["relative_error_update_oracle_grad"]
    assert res_canon["cos_update_pre"] > res_trust["cos_update_pre"]

    opt_canon.remove_hooks()
    opt_trust.remove_hooks()


def test_metal_vs_torch_canonical_apollo_and_dense_embedding_parity() -> None:
    """Metal Path-0 APOLLO+FiraNL and metal_fused_adamw_dense_rows must match PyTorch across active+inactive rows."""
    dev = _device()
    if dev.type != "mps" or not is_metal_available():
        pytest.skip("Metal backend required for canonical APOLLO + dense embedding parity test")

    for prec in ("fp16", "fp8"):
        torch.manual_seed(61)
        m_m = bm.build_pythia_fineweb_model("pythia-70m", precision=prec, device=dev, seed=61)
        m_t = bm.build_pythia_fineweb_model("pythia-70m", precision=prec, device=dev, seed=61)

        opt_m = SRULPOptimizer(
            m_m,
            float_dtype=prec,
            channel_adapt_mode="apollo",
            apollo_rank=16,
            apollo_moment_dtype="bfloat16",
            ortho_mode=False,
            train_layernorm=True,
            train_1d_adam=True,
            kernel_backend="metal",
            lr=4e-4,
            weight_decay=0.05,
            seed=61,
        )
        opt_t = SRULPOptimizer(
            m_t,
            float_dtype=prec,
            channel_adapt_mode="apollo",
            apollo_rank=16,
            apollo_moment_dtype="bfloat16",
            ortho_mode=False,
            train_layernorm=True,
            train_1d_adam=True,
            kernel_backend="torch",
            lr=4e-4,
            weight_decay=0.05,
            seed=61,
        )

        # Step 1 from identical weights and identical inputs must match closely even for FP8
        xb0 = torch.randint(0, 64, (2, 16), device=dev)
        yb0 = torch.randint(0, 50304, (2, 16), device=dev)
        opt_m.forward_step(xb0, yb0)
        opt_t.forward_step(xb0, yb0)

        lin_m = m_m.gpt_neox.layers[0].mlp.dense_h_to_4h
        lin_t = m_t.gpt_neox.layers[0].mlp.dense_h_to_4h
        st_m = opt_m.state[lin_m.weight]
        st_t = opt_t.state[lin_t.weight]
        cos_ap_m = float(
            F.cosine_similarity(st_m["ap_m"].float().reshape(1, -1), st_t["ap_m"].float().reshape(1, -1)).item()
        )
        cos_ap_v = float(
            F.cosine_similarity(st_m["ap_v"].float().reshape(1, -1), st_t["ap_v"].float().reshape(1, -1)).item()
        )
        nl_rel = abs(float(st_m["ap_nl_prev"].item() - st_t["ap_nl_prev"].item())) / max(
            abs(float(st_t["ap_nl_prev"].item())), 1e-6
        )
        assert cos_ap_m > 0.995, f"{prec} ap_m parity cos={cos_ap_m}"
        assert cos_ap_v > 0.995, f"{prec} ap_v parity cos={cos_ap_v}"
        assert nl_rel < 0.05, f"{prec} ap_nl_prev parity rel={nl_rel}"

        # Multi-step identical-activation + identical-error kernel parity (eliminating FP8 SR trajectory noise)
        lin_idx_mlp = opt_m._layer_to_idx[lin_m]
        o_mlp, i_mlp = int(lin_m.out_features), int(lin_m.in_features)
        for k in range(5):
            e_fix = torch.randn(32, o_mlp, device=dev, dtype=torch.float16) * (0.2 if k != 3 else 1.8)
            x_fix = torch.randn(32, i_mlp, device=dev, dtype=torch.float16)
            opt_m._cache[lin_m] = (x_fix, torch.empty(0, device=dev, dtype=torch.bool))
            opt_t._cache[lin_t] = (x_fix, torch.empty(0, device=dev, dtype=torch.bool))
            opt_m._step_counter = k + 2
            opt_t._step_counter = k + 2
            opt_m._update_layer_stochastic_ulp(
                lin_idx_mlp, e_fix, e_fix, lr=4e-4, weight_decay=0.05, precomputed_e_l=e_fix
            )
            opt_t._update_layer_stochastic_ulp(
                lin_idx_mlp, e_fix, e_fix, lr=4e-4, weight_decay=0.05, precomputed_e_l=e_fix
            )

        cos_ap_m_multi = float(
            F.cosine_similarity(st_m["ap_m"].float().reshape(1, -1), st_t["ap_m"].float().reshape(1, -1)).item()
        )
        cos_ap_v_multi = float(
            F.cosine_similarity(st_m["ap_v"].float().reshape(1, -1), st_t["ap_v"].float().reshape(1, -1)).item()
        )
        nl_rel_multi = abs(float(st_m["ap_nl_prev"].item() - st_t["ap_nl_prev"].item())) / max(
            abs(float(st_t["ap_nl_prev"].item())), 1e-6
        )
        assert cos_ap_m_multi > 0.995, f"{prec} multi-step ap_m parity cos={cos_ap_m_multi}"
        assert cos_ap_v_multi > 0.995, f"{prec} multi-step ap_v parity cos={cos_ap_v_multi}"
        assert nl_rel_multi < 0.05, f"{prec} multi-step ap_nl_prev parity rel={nl_rel_multi}"

        # Compare dense embed_in moments (both active rows [:64] and inactive rows [64:256])
        em_m = opt_m.state[m_m.gpt_neox.embed_in.weight]
        em_t = opt_t.state[m_t.gpt_neox.embed_in.weight]
        cos_em_m = float(
            F.cosine_similarity(em_m["adam_m"][:256].float().reshape(1, -1), em_t["adam_m"][:256].float().reshape(1, -1)).item()
        )
        cos_em_v = float(
            F.cosine_similarity(em_m["adam_v"][:256].float().reshape(1, -1), em_t["adam_v"][:256].float().reshape(1, -1)).item()
        )
        assert cos_em_m > 0.995, f"{prec} dense embed_in adam_m parity cos={cos_em_m}"
        assert cos_em_v > 0.995, f"{prec} dense embed_in adam_v parity cos={cos_em_v}"

        opt_m.remove_hooks()
        opt_t.remove_hooks()


def test_in_training_update_trajectory_and_1b_probe_schema(monkeypatch: pytest.MonkeyPatch) -> None:
    """In-training trajectory tracking and probe_1b_layerwise_alignment must emit cos_update & rel_err metrics."""
    dev = _device()
    torch.manual_seed(23)
    loss_fn = lambda lg, tgt: F.cross_entropy(lg.reshape(-1, 256).float(), tgt.reshape(-1))

    for mode, lr in [("apollo", 8e-4), ("none", 0.08)]:
        m = _MiniLM(vocab=256, dim=64, device=dev).to(torch.float16)
        opt = SRULPOptimizer(
            m,
            float_dtype="fp16",
            channel_adapt_mode=mode,
            apollo_rank=8,
            ortho_mode=(mode == "none"),
            train_layernorm=(mode == "apollo"),
            train_1d_adam=(mode == "apollo"),
            lr=lr,
            seed=23,
        )
        batches = [
            (torch.randint(0, 64, (2, 16), device=dev), torch.randint(0, 256, (2, 16), device=dev))
            for _ in range(5)
        ]
        recs = track_apollo_update_trajectory(
            m, opt, batches, loss_fn=loss_fn, probe_steps=[1, 3, 5], apollo_rank=8, mc_samples=1
        )
        assert [r["step"] for r in recs] == [1, 3, 5]
        for r in recs:
            assert math.isfinite(r["cos_update_pre"])
            assert math.isfinite(r["relative_error_update_pre"])
            assert math.isfinite(r["cos_update_oracle_grad"])
            assert "by_category" in r and "embed_in" in r["by_category"]
        opt.remove_hooks()

    # Check probe_1b_layerwise_alignment schema using pythia-70m monkeypatch
    orig_build = bm.build_pythia_fineweb_model
    monkeypatch.setattr(
        bm,
        "build_pythia_fineweb_model",
        lambda _sc, **kw: orig_build("pythia-70m", **kw),
    )
    train_toks = torch.randint(0, 50304, (4096,), dtype=torch.long)
    xb = torch.randint(0, 50304, (2, 32), device=dev)
    yb = torch.randint(0, 50304, (2, 32), device=dev)
    al = bm.probe_1b_layerwise_alignment(
        dev,
        xb,
        yb,
        method_id="sr_ulp_4pillar_fp16_apollo_anneal",
        lr=4e-4,
        warmup_steps=3,
        train_toks=train_toks,
    )
    for k in (
        "global_cos_credit",
        "global_cos_opt_pre_round",
        "global_cos_post",
        "cos_update_pre",
        "relative_error_update_pre",
        "cos_update_post",
        "relative_error_update_post",
        "cos_update_oracle_grad",
        "relative_error_update_oracle_grad",
        "update_metrics_by_category",
    ):
        assert k in al, f"Missing {k} in probe_1b_layerwise_alignment output"
    assert al["cos_update_pre"] > 0.88
    assert al["cos_update_oracle_grad"] > 0.99
    assert al["relative_error_update_oracle_grad"] < 0.05


def test_zero_update_fp16_snapshot_no_phantom_delta(monkeypatch: pytest.MonkeyPatch) -> None:
    """Zero-update step on W=1.0009765625 (exact FP16, 1.0 in BF16) must measure 0 delta."""
    torch.manual_seed(0)
    dev = torch.device("cpu")
    m = _MiniLM(vocab=32, dim=16, device=dev).to(dtype=torch.float16)
    with torch.no_grad():
        for p in m.parameters():
            p.fill_(1.0009765625)

    opt = SRULPOptimizer(
        m,
        float_dtype="fp16",
        channel_adapt_mode="apollo",
        apollo_rank=8,
        train_layernorm=True,
        train_1d_adam=True,
        lr=1e-4,
        weight_decay=0.0,
        seed=0,
    )
    opt.param_groups[0]["lr"] = 0.0
    monkeypatch.setattr(opt, "forward_step", lambda *_a, **_kw: 0.0)
    xb = torch.randint(0, 32, (2, 8), device=dev)
    yb = torch.randint(0, 32, (2, 8), device=dev)
    loss_fn = lambda lg, tgt: F.cross_entropy(lg.reshape(-1, 32).float(), tgt.reshape(-1))
    bp_grads_bf16 = {
        name: torch.ones_like(p, dtype=torch.bfloat16) * 0.01
        for name, p in m.named_parameters()
    }

    class _NonZeroRefTracker:
        def __init__(self, mod: nn.Module) -> None:
            self.states = {n: True for n, _ in mod.named_parameters()}

        def evaluate_or_step(self, _name, _g, w_cur, **_kw):
            return torch.full_like(w_cur, 1e-2, dtype=torch.float32)

    res = probe_apollo_update_alignment(
        m,
        opt,
        xb,
        yb,
        loss_fn=loss_fn,
        apollo_tracker=_NonZeroRefTracker(m),  # type: ignore[arg-type]
        mc_samples=2,
        bp_grads_cpu=bp_grads_bf16,
        pre_step_loss=1.0,
    )
    assert res["update_norm_ratio_post"] == 0.0
    assert res["update_norm_ratio_mc"] == 0.0
    assert res["cos_update_post"] == 0.0
    assert res["relative_error_update_post"] == 1.0
    for cat_m in res["by_category"].values():
        assert cat_m["cos_update_post"] == 0.0
        assert cat_m["relative_error_update_post"] == 1.0
    opt.remove_hooks()


def test_bf16_rne_stagnation_eliminated_by_fp32_and_bf16_sr() -> None:
    """Default float32 and stochastic bfloat16_sr must eliminate BF16 RNE decay freeze and upward ratchet."""
    dev = _device()
    torch.manual_seed(0)
    m_def = _MiniLM(vocab=32, dim=16, device=dev).to(torch.float16)
    opt_def = SRULPOptimizer(m_def, float_dtype="fp16", channel_adapt_mode="apollo", apollo_rank=8)
    assert opt_def.apollo_moment_dtype == "float32"
    assert opt_def.state[m_def.attn_qkv.weight]["ap_m"].dtype == torch.float32
    assert opt_def.state[m_def.embed_in.weight]["adam_m"].dtype == torch.float32
    assert opt_def.state[m_def.lm_head.weight]["adam_m"].dtype == torch.float32
    opt_def.remove_hooks()

    # Check round_f32_to_bf16_sr exact zero preservation & unbiased expectation for +/- signs
    vals = torch.tensor([0.0, -0.0, 1.2345e-4, -1.2345e-4, 0.9991, -0.9991], device=dev, dtype=torch.float32)
    z_sr = round_f32_to_bf16_sr(torch.zeros(16, device=dev), 42)
    assert float(z_sr.abs().max().item()) == 0.0
    acc = torch.zeros_like(vals)
    for k in range(512):
        acc += round_f32_to_bf16_sr(vals, k * 7919 + 1).float()
    assert float(((acc / 512.0) - vals).abs().max().item()) < 5e-4

    # Non-stationary gradient decay (1e-2 -> 1e-3 over 800 steps): BF16 RNE ratchets up while BF16-SR tracks FP32
    m32 = torch.zeros((256, 16), device=dev, dtype=torch.float32)
    v32 = torch.zeros((256, 16), device=dev, dtype=torch.float32)
    mbf = torch.zeros((256, 16), device=dev, dtype=torch.bfloat16)
    vbf = torch.zeros((256, 16), device=dev, dtype=torch.bfloat16)
    msr = torch.zeros((256, 16), device=dev, dtype=torch.bfloat16)
    vsr = torch.zeros((256, 16), device=dev, dtype=torch.bfloat16)
    for t in range(1, 801):
        sigma = 1e-2 if t <= 80 else 1e-3
        g = torch.randn((256, 16), device=dev, dtype=torch.float32) * sigma
        s32, _ = apollo_lowrank_scale_from_projected(g, m32, v32, step_one_idx=t)
        sbf, _ = apollo_lowrank_scale_from_projected(g, mbf, vbf, step_one_idx=t)
        ssr, _ = apollo_lowrank_scale_from_projected(
            g, msr, vsr, step_one_idx=t, moment_sr=True, sr_seed=(t * 1315423911 + 7) & 0x7FFFFFFF
        )
    v_ratio_rne = float((vbf.float().mean() / v32.mean()).item())
    v_ratio_sr = float((vsr.float().mean() / v32.mean()).item())
    scale_err_rne = float(((sbf - s32).norm() / s32.norm()).item())
    scale_err_sr = float(((ssr - s32).norm() / s32.norm()).item())
    assert v_ratio_rne > 1.5, f"Expected BF16 RNE upward ratchet >1.5x, got {v_ratio_rne}"
    assert scale_err_rne > 0.20, f"Expected BF16 RNE scale error >0.20, got {scale_err_rne}"
    assert abs(v_ratio_sr - 1.0) < 0.05, f"BF16-SR v_ratio drifted: {v_ratio_sr}"
    assert scale_err_sr < 0.03, f"BF16-SR scale error too high: {scale_err_sr}"


def test_metal_vs_torch_fp32_and_bf16sr_adamw_and_dense_embedding_parity() -> None:
    """Metal fused FP32-moment and BF16-SR AdamW (lm_head + dense embed_in) must match PyTorch."""
    dev = _device()
    if dev.type != "mps" or not is_metal_available():
        pytest.skip("Metal backend required for FP32/BF16-SR Metal AdamW parity test")

    for prec in ("fp16", "fp8"):
        for mom_dt in ("float32", "bfloat16_sr"):
            torch.manual_seed(73)
            m_m = bm.build_pythia_fineweb_model("pythia-70m", precision=prec, device=dev, seed=73)
            m_t = bm.build_pythia_fineweb_model("pythia-70m", precision=prec, device=dev, seed=73)
            opt_m = SRULPOptimizer(
                m_m,
                float_dtype=prec,
                channel_adapt_mode="apollo",
                apollo_rank=16,
                apollo_moment_dtype=mom_dt,
                ortho_mode=False,
                train_layernorm=True,
                train_1d_adam=True,
                kernel_backend="metal",
                lr=4e-4,
                weight_decay=0.05,
                seed=73,
            )
            opt_t = SRULPOptimizer(
                m_t,
                float_dtype=prec,
                channel_adapt_mode="apollo",
                apollo_rank=16,
                apollo_moment_dtype=mom_dt,
                ortho_mode=False,
                train_layernorm=True,
                train_1d_adam=True,
                kernel_backend="torch",
                lr=4e-4,
                weight_decay=0.05,
                seed=73,
            )
            xb = torch.randint(0, 64, (2, 16), device=dev)
            yb = torch.randint(0, 50304, (2, 16), device=dev)
            # Step 1 from identical weights/inputs matches closely even for FP8
            opt_m.forward_step(xb, yb)
            opt_t.forward_step(xb, yb)

            for p_m, p_t, lbl in (
                (m_m.lm_head.weight, m_t.lm_head.weight, "lm_head"),
                (m_m.gpt_neox.embed_in.weight, m_t.gpt_neox.embed_in.weight, "embed_in"),
            ):
                sm = opt_m.state[p_m]
                st = opt_t.state[p_t]
                exp_dt = torch.float32 if mom_dt == "float32" else torch.bfloat16
                assert sm["adam_m"].dtype == exp_dt
                assert sm["adam_v"].dtype == exp_dt
                sl = slice(None, 256) if lbl == "embed_in" else slice(None)
                cm = float(F.cosine_similarity(sm["adam_m"][sl].float().reshape(1, -1), st["adam_m"][sl].float().reshape(1, -1)).item())
                cv = float(F.cosine_similarity(sm["adam_v"][sl].float().reshape(1, -1), st["adam_v"][sl].float().reshape(1, -1)).item())
                assert cm > 0.995, f"{prec}/{mom_dt}/{lbl} adam_m cos={cm}"
                assert cv > 0.995, f"{prec}/{mom_dt}/{lbl} adam_v cos={cv}"

            # Multi-step identical-gradient kernel parity on lm_head (active) & embed_in (active + inactive rows)
            head_idx = opt_m._layer_to_idx[m_m.lm_head]
            o_h, i_h = int(m_m.lm_head.out_features), int(m_m.lm_head.in_features)
            for k in range(3):
                e_fix = torch.randn(16, o_h, device=dev, dtype=torch.float16) * 0.1
                x_fix = torch.randn(16, i_h, device=dev, dtype=torch.float16)
                opt_m._cache[m_m.lm_head] = (x_fix, torch.empty(0, device=dev, dtype=torch.bool))
                opt_t._cache[m_t.lm_head] = (x_fix, torch.empty(0, device=dev, dtype=torch.bool))
                opt_m._step_counter = k + 2
                opt_t._step_counter = k + 2
                opt_m._update_layer_stochastic_ulp(head_idx, e_fix, e_fix, lr=4e-4, weight_decay=0.05, precomputed_e_l=e_fix)
                opt_t._update_layer_stochastic_ulp(head_idx, e_fix, e_fix, lr=4e-4, weight_decay=0.05, precomputed_e_l=e_fix)
            sm_h, st_h = opt_m.state[m_m.lm_head.weight], opt_t.state[m_t.lm_head.weight]
            assert float(F.cosine_similarity(sm_h["adam_m"].float().reshape(1, -1), st_h["adam_m"].float().reshape(1, -1)).item()) > 0.995
            assert float(F.cosine_similarity(sm_h["adam_v"].float().reshape(1, -1), st_h["adam_v"].float().reshape(1, -1)).item()) > 0.995
            opt_m.remove_hooks()
            opt_t.remove_hooks()


def test_row_e8m0_rescale_preserves_full_fp8_ord_bounds() -> None:
    """After rescale_interval=25 under row_e8m0 + wmax_schedule=cosine, lim=448 and ord_max=126 must hold."""
    dev = _device()
    torch.manual_seed(11)
    h = bm.build_fineweb_method(
        "sr_ulp_4pillar_fp8_apollo_anneal", "pythia-70m", lr=4e-4, device=dev, seed=11, total_steps=64
    )
    opt = h.opt_ap
    assert opt is not None
    xb = torch.randint(0, 50304, (2, 32), device=dev)
    yb = torch.randint(0, 50304, (2, 32), device=dev)
    for st_i in range(1, 28):
        opt.set_anneal_progress(min(1.0, float(st_i) / 64.0))
        h.step_batch(xb, yb)
    for lyr in opt.layers:
        st = opt.state[lyr.weight]
        if int(st.get("word_bits", 16)) == 8 and st.get("row_shift") is not None:
            assert float(st["lim"]) == 448.0
            assert int(st["ord_min"]) == -127
            assert int(st["ord_max"]) == 126
    loss_fn = lambda lg, tgt: F.cross_entropy(lg.reshape(-1, 50304).float(), tgt.reshape(-1))
    res = probe_apollo_update_alignment(h.model, opt, xb, yb, loss_fn=loss_fn, mc_samples=0)
    assert res["pre_round_clip_rate"] == 0.0
    assert res["cos_expected_vs_pre"] > 0.9999
    assert res["relative_error_expected_vs_pre"] < 1e-3
    h.cleanup()


def test_fp8_sr_ulp_expected_update_unbiased_and_mc_1_over_sqrt_k() -> None:
    """FP8 SR-ULP analytical expectation must match pre-rounding delta, and MC must decay ~1/sqrt(K)."""
    dev = _device()
    torch.manual_seed(19)
    h = bm.build_fineweb_method(
        "sr_ulp_4pillar_fp8_apollo_anneal", "pythia-70m", lr=4e-4, device=dev, seed=19, total_steps=64
    )
    opt = h.opt_ap
    assert opt is not None
    xb = torch.randint(0, 50304, (2, 32), device=dev)
    yb = torch.randint(0, 50304, (2, 32), device=dev)
    for _ in range(5):
        h.step_batch(xb, yb)
    loss_fn = lambda lg, tgt: F.cross_entropy(lg.reshape(-1, 50304).float(), tgt.reshape(-1))

    seed_before = int(opt.seed)
    r1 = probe_apollo_update_alignment(h.model, opt, xb, yb, loss_fn=loss_fn, mc_samples=1)
    r8 = probe_apollo_update_alignment(h.model, opt, xb, yb, loss_fn=loss_fn, mc_samples=8)
    r32 = probe_apollo_update_alignment(h.model, opt, xb, yb, loss_fn=loss_fn, mc_samples=32)
    assert int(opt.seed) == seed_before

    # Exact closed-form unbiasedness
    assert r1["cos_expected_vs_pre"] > 0.9999, r1
    assert r1["relative_error_expected_vs_pre"] < 1e-3, r1
    assert 0.999 < r1["norm_ratio_expected_vs_pre"] < 1.001, r1

    # MC error decays monotonically ~1/sqrt(K) and matches pre-rounding update direction
    assert r32["relative_error_mc_vs_pre"] < r8["relative_error_mc_vs_pre"] < r1["relative_error_update_post"]
    assert r32["cos_mc_vs_pre"] > 0.80, r32
    assert r32["cos_mc_vs_pre"] > r8["cos_mc_vs_pre"], (r8, r32)
    assert r32["cos_update_mc"] > r8["cos_update_mc"], (r8, r32)
    h.cleanup()


def test_apollo_lowrank_projection_no_fp16_chained_matmul_overflow() -> None:
    """Chained low-rank APOLLO projection (E^T (X @ P)) must execute in FP32 so correlated rows cannot overflow FP16."""
    dev = _device()
    torch.manual_seed(73)
    lin = FP8Linear(2048, 8192, bias=False, device=dev, weight_scale_mode="row_e8m0")
    model = nn.Sequential(lin)
    opt = SRULPOptimizer(
        model,
        float_dtype="fp8",
        act_cache_mode="fp8",
        channel_adapt_mode="apollo",
        apollo_rank=32,
        apollo_moment_dtype="float32",
        lr=4e-4,
        weight_decay=0.05,
        seed=73,
    )
    try:
        # Correlated large-rank activations + peaked error rows replicating layers.14.mlp.dense_h_to_4h (8192x2048)
        xb = torch.randn(512, 2048, device=dev, dtype=torch.float16) * 0.6
        xb[:, :256] += 1.5
        yb = torch.randn(512, 8192, device=dev, dtype=torch.float16) * 0.05
        for step_i in range(4):
            model.train()
            opt._cache[lin] = (xb, torch.empty(0, device=dev, dtype=torch.bool))
            opt._step_counter = step_i + 1
            e_l = torch.randn(512, 8192, device=dev, dtype=torch.float16) * 0.002
            e_l[:, :4] += 0.015
            opt._update_layer_stochastic_ulp(0, e_l, e_l, lr=4e-4, weight_decay=0.05)

        st = opt.state[lin.weight]
        assert torch.isfinite(st["ap_m"]).all(), "ap_m overflowed to non-finite"
        assert torch.isfinite(st["ap_v"]).all(), "ap_v overflowed to non-finite"
        assert torch.isfinite(st["ap_nl_prev"]).all(), "ap_nl_prev became non-finite"
        w_eff = opt._effective_weight(lin, torch.float32)
        assert torch.isfinite(w_eff).all()
        assert float(w_eff.abs().max().item()) < 2.0
    finally:
        opt.remove_hooks()
