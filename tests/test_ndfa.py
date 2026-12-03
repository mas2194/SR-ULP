"""Unit tests for Low-Precision Zero-State NDFA + SR-ULP integration."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from gray_ap import (
    SRULPOptimizer,
    build_causal_transformer,
    build_mlp,
    build_mlp_mixer,
    build_res_mlp,
    build_rnn,
    build_vit,
    convert_to_fp8,
)
from gray_ap.ndfa import NDFASurrogateBank, _ndfa_act_and_grad, _rms_norm_with_inv


def _make_bank(mode: str = "ndfa", act: str = "silu", rank: int = 16, out_dim: int = 10) -> NDFASurrogateBank:
    return NDFASurrogateBank(
        mode=mode,
        rank=rank,
        out_dim=out_dim,
        float_dtype=torch.float32,
        signed_dtype=torch.int32,
        mag_mask=0x7FFFFFFF,
        max_finite=3.40282347e38,
        word_bits=32,
        act=act,
        leaky_slope=0.05,
        lr_mult=1.5,
        ortho_mode=False,
        ns_steps=4,
        scale_mult=2.5,
        bias_w_max=1.0,
        kernel_backend="torch",
        seed=42,
    )


@pytest.mark.parametrize("mode", ["ndfa", "ndfa_shared", "ndfa_rf"])
@pytest.mark.parametrize("act", ["silu", "leaky_relu", "sigmoid"])
def test_ndfa_jvp_2d_matches_autograd_vjp(mode: str, act: str) -> None:
    torch.manual_seed(0)
    b, d_in, c = 8, 24, 7
    bank = _make_bank(mode=mode, act=act, rank=12, out_dim=c)
    h = torch.randn(b, d_in, dtype=torch.float32, requires_grad=True)
    e_global = torch.randn(b, c, dtype=torch.float32)
    target_oh = F.one_hot(torch.randint(0, c, (b,)), num_classes=c).float()

    jvp_out = bank.project_and_update(
        0,
        h.detach(),
        e_global,
        target_oh,
        residual_fn=lambda lf, tf: tf - F.softmax(lf, dim=-1),
        error_mode="softmax",
        lr=0.05,
        weight_decay=0.0,
        step_counter=1,
        dt=torch.float32,
        update_surrogate=False,
    )

    slot = bank._slots[(0, d_in, 1)]
    m1_eff = bank._m1_effective(slot, d_in, h.device, torch.float32)
    b1_eff = slot["b1"].effective(torch.float32)  # type: ignore[attr-defined]
    m2_eff = slot["m2"].effective(torch.float32)  # type: ignore[attr-defined]
    b2_eff = slot["b2"].effective(torch.float32)  # type: ignore[attr-defined]

    def _ref_forward(x_in: torch.Tensor) -> torch.Tensor:
        ht, _ = _rms_norm_with_inv(x_in)
        u = F.linear(ht, m1_eff, b1_eff)
        s, _ = _ndfa_act_and_grad(u, act, 0.05)
        st, _ = _rms_norm_with_inv(s)
        return F.linear(st, m2_eff, b2_eff)

    y_ref = _ref_forward(h)
    vjp_ref = torch.autograd.grad(y_ref, h, grad_outputs=e_global)[0]
    assert torch.allclose(jvp_out, vjp_ref, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("mode", ["ndfa", "ndfa_shared", "ndfa_rf"])
@pytest.mark.parametrize("act", ["silu", "leaky_relu", "sigmoid"])
def test_ndfa_jvp_3d_matches_autograd_vjp(mode: str, act: str) -> None:
    torch.manual_seed(1)
    b, t, d_in, c = 6, 9, 16, 10
    bank = _make_bank(mode=mode, act=act, rank=10, out_dim=c)
    h = torch.randn(b, t, d_in, dtype=torch.float32, requires_grad=True)
    e_global = torch.randn(b, c, dtype=torch.float32)
    target_oh = F.one_hot(torch.randint(0, c, (b,)), num_classes=c).float()

    jvp_out = bank.project_and_update(
        1,
        h.detach(),
        e_global,
        target_oh,
        residual_fn=lambda lf, tf: tf - F.softmax(lf, dim=-1),
        error_mode="softmax",
        lr=0.05,
        weight_decay=0.0,
        step_counter=1,
        dt=torch.float32,
        update_surrogate=False,
    )

    slot = bank._slots[(1, d_in, t)]
    m1_eff = bank._m1_effective(slot, d_in, h.device, torch.float32)
    b1_eff = slot["b1"].effective(torch.float32)  # type: ignore[attr-defined]
    w_pos_eff = slot["w_pos"].effective(torch.float32)  # type: ignore[attr-defined]
    m2_eff = slot["m2"].effective(torch.float32)  # type: ignore[attr-defined]
    b2_eff = slot["b2"].effective(torch.float32)  # type: ignore[attr-defined]

    def _ref_forward_3d(x_in: torch.Tensor) -> torch.Tensor:
        ht, _ = _rms_norm_with_inv(x_in)
        u = F.linear(ht, m1_eff, b1_eff)
        s, _ = _ndfa_act_and_grad(u, act, 0.05)
        zp = torch.einsum("btr,rt->br", s, w_pos_eff)
        zt, _ = _rms_norm_with_inv(zp)
        return F.linear(zt, m2_eff, b2_eff)

    y_ref = _ref_forward_3d(h)
    vjp_ref = torch.autograd.grad(y_ref, h, grad_outputs=e_global)[0]
    assert torch.allclose(jvp_out, vjp_ref, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("mode", ["ndfa", "ndfa_shared", "ndfa_rf"])
def test_ndfa_zero_state_and_memory_accounting(mode: str) -> None:
    torch.manual_seed(0)
    model = build_res_mlp(in_dim=64, hidden_dim=48, bottleneck_dim=48, depth=2, num_classes=12)
    convert_to_fp8(model, use_fused_forward=False, kernel_backend="torch")
    opt = SRULPOptimizer(
        model,
        float_dtype="fp8",
        act_cache_mode="fp8",
        feedback_mode=mode,
        ndfa_rank=16,
        kernel_backend="torch",
        seed=0,
    )
    opt_lj = SRULPOptimizer(
        build_res_mlp(in_dim=64, hidden_dim=48, bottleneck_dim=48, depth=2, num_classes=12).to(
            dtype=torch.float16
        ),
        float_dtype="fp16",
        act_cache_mode="fp8",
        feedback_mode="local_jacobian",
        kernel_backend="torch",
        seed=0,
    )
    assert opt.extra_state_memory_bytes() == 0

    x = torch.randn(16, 64, dtype=torch.float16)
    y = torch.randint(0, 12, (16,))
    logits = model(x)
    opt.step(logits=logits, target=y)

    logits_lj = opt_lj.model(x)
    opt_lj.step(logits=logits_lj, target=y)

    assert opt.extra_state_memory_bytes() == 0
    assert opt.feedback_param_count() > 0
    assert opt.feedback_memory_bytes() == opt.feedback_param_count() * 1
    assert opt.last_cache_bytes == opt_lj.last_cache_bytes

    if mode == "ndfa_rf":
        # Only b1 (16*3), M2 (12*16*3), b2 (12*3) -> much smaller than ndfa with M1 (16*48*3)
        assert opt.feedback_param_count() == 3 * (16 + 12 * 16 + 12)
    elif mode == "ndfa_shared":
        assert opt.feedback_param_count() == 3 * (16 * 48 + 16) + (12 * 16 + 12)

    opt.remove_hooks()
    opt_lj.remove_hooks()


def test_ndfa_param_reduction_hierarchy() -> None:
    torch.manual_seed(0)
    counts = {}
    for mode in ("ndfa", "ndfa_shared", "ndfa_rf"):
        m = build_res_mlp(in_dim=128, hidden_dim=64, bottleneck_dim=64, depth=3, num_classes=100)
        convert_to_fp8(m, use_fused_forward=False, kernel_backend="torch")
        opt = SRULPOptimizer(
            m,
            float_dtype="fp8",
            act_cache_mode="fp8",
            feedback_mode=mode,
            ndfa_rank=16,
            kernel_backend="torch",
        )
        x = torch.randn(8, 128, dtype=torch.float16)
        y = torch.randint(0, 100, (8,))
        opt.step(logits=m(x), target=y)
        counts[mode] = opt.feedback_param_count()
        opt.remove_hooks()

    assert counts["ndfa_shared"] < counts["ndfa"]
    assert counts["ndfa_rf"] < counts["ndfa"]


@pytest.mark.parametrize(
    "builder,x_shape,is_seq,is_mse",
    [
        (lambda: build_mlp(48, (32, 32), 6), (24, 48), False, False),
        (lambda: build_res_mlp(48, 32, 32, 2, 6), (24, 48), False, False),
        (lambda: build_vit(3, 16, 4, 32, 2, 64, 2, 48, 6), (16, 3, 16, 16), False, False),
        (lambda: build_mlp_mixer(3, 16, 4, 32, 1, 16, 64, 6), (16, 3, 16, 16), False, False),
        (lambda: build_causal_transformer(12, 32, 2, 64, 2, 10), (12, 10), True, False),
        (lambda: build_rnn(12, 32, 32, 6), (16, 10, 12), False, False),
        (lambda: build_mlp(32, (24, 16), 32), (24, 32), False, True),
    ],
)
def test_ndfa_training_convergence_all_models(
    builder, x_shape: tuple[int, ...], is_seq: bool, is_mse: bool
) -> None:
    torch.manual_seed(7)
    devices = [torch.device("cpu")]
    if torch.backends.mps.is_available():
        devices.append(torch.device("mps"))

    for dev in devices:
        model = builder().to(device=dev, dtype=torch.float16)
        convert_to_fp8(model, use_fused_forward=False, kernel_backend="auto")
        err_mode = "mse" if is_mse else "softmax"
        opt = SRULPOptimizer(
            model,
            float_dtype="fp8",
            act_cache_mode="fp8",
            feedback_mode="ndfa",
            ndfa_rank=16,
            lr=0.10,
            error_mode=err_mode,
            seed=7,
        )

        if is_seq:
            x = torch.randint(0, 12, x_shape, device=dev)
            y = (x + 1) % 12
        elif is_mse:
            x = torch.randn(x_shape, device=dev, dtype=torch.float16)
            y = x.clone()
        else:
            x = torch.randn(x_shape, device=dev, dtype=torch.float16)
            if len(x_shape) == 4:
                score = x.float().mean(dim=(2, 3))[:, 0]
            elif len(x_shape) == 3:
                score = x.float().mean(dim=1)[:, 0]
            else:
                score = x.float()[:, 0]
            y = torch.clamp(((score + 2.0) * 1.5).long(), 0, 5)

        def _loss_val() -> float:
            with torch.no_grad():
                out = model(x).float()
                if is_mse:
                    return float(F.mse_loss(out, y.float()).item())
                if is_seq:
                    return float(F.cross_entropy(out.reshape(-1, 12), y.reshape(-1)).item())
                return float(F.cross_entropy(out, y).item())

        model.eval()
        loss_init = _loss_val()
        model.train()
        for _ in range(60):
            logits = model(x)
            opt.step(logits=logits, target=y)

        model.eval()
        loss_final = _loss_val()
        opt.remove_hooks()
        assert math.isfinite(loss_final)
        assert loss_final < loss_init * 0.85


def test_ndfa_layer_granularity_and_block_local() -> None:
    torch.manual_seed(3)
    x = torch.randn(16, 48, dtype=torch.float16)
    y = torch.clamp(((x.float()[:, 0] + 2.0) * 1.5).long(), 0, 5)

    m_layer = build_res_mlp(48, 32, 32, 2, 6).to(dtype=torch.float16)
    opt_layer = SRULPOptimizer(
        m_layer,
        float_dtype="fp16",
        feedback_mode="ndfa",
        ndfa_granularity="layer",
        ndfa_rank=16,
        lr=0.10,
        kernel_backend="torch",
    )
    init_l = float(F.cross_entropy(m_layer(x).float(), y).item())
    for _ in range(15):
        opt_layer.step(logits=m_layer(x), target=y)
    final_l = float(F.cross_entropy(m_layer(x).float(), y).item())
    opt_layer.remove_hooks()
    assert math.isfinite(final_l)
    assert final_l < init_l * 0.85

    m_bl = build_res_mlp(48, 32, 32, 2, 6).to(dtype=torch.float16)
    opt_bl = SRULPOptimizer(
        m_bl,
        float_dtype="fp16",
        feedback_mode="ndfa_shared",
        parallel_mode="block_local",
        ndfa_rank=16,
        lr=0.10,
        kernel_backend="torch",
    )
    init_bl = float(F.cross_entropy(m_bl(x).float(), y).item())
    for _ in range(15):
        opt_bl.forward_step(x, y)
    final_bl = float(F.cross_entropy(m_bl(x).float(), y).item())
    opt_bl.remove_hooks()
    assert math.isfinite(final_bl)
    assert final_bl < init_bl * 0.85
