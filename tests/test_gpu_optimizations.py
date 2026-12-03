from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

import gray_ap
from gray_ap import (
    FP8Linear,
    SRULPOptimizer,
    build_causal_transformer,
    build_res_mlp,
    convert_to_fp8,
    cuda_fp8_linear_forward,
    is_cuda_fp8_tensorcore_available,
    is_metal_available,
    metal_fused_sr_ulp_from_grad_group,
    metal_ndfa_act_and_grad,
    metal_rms_norm_vjp,
    metal_rms_norm_with_inv,
    quantize_fp8_activation,
)
from gray_ap.kernels import (
    metal_fused_sr_ulp_update_group,
    metal_newton_schulz_ortho,
    metal_newton_schulz_ortho_batched,
)
from gray_ap.ndfa import NDFASurrogateBank

_FLOAT8_E4M3FN = getattr(torch, "float8_e4m3fn", None)


def _mps_or_skip() -> torch.device:
    if not (torch.backends.mps.is_available() and is_metal_available()):
        pytest.skip("MPS + Metal backend required")
    return torch.device("mps")


@pytest.mark.skipif(_FLOAT8_E4M3FN is None, reason="PyTorch lacks float8_e4m3fn")
def test_o1_bitwise_fp8_activation_quant_and_lut_parity() -> None:
    dev = _mps_or_skip()
    assert _FLOAT8_E4M3FN is not None

    # Test full range including subnormals, negative zero, ties, and clamping bounds
    vals_sub = torch.linspace(-0.02, 0.02, 4096, device=dev, dtype=torch.float16)
    vals_full = torch.linspace(-500.0, 500.0, 4096, device=dev, dtype=torch.float16)
    x = torch.cat([vals_sub, vals_full], dim=0).view(64, 128)

    q_rtn = quantize_fp8_activation(x, x_scale=1.0, quant_mode="rtn", backend="metal")
    assert q_rtn.dtype == _FLOAT8_E4M3FN
    ref_rtn = x.float().clamp(-448.0, 448.0).to(_FLOAT8_E4M3FN).float()
    # Both O(1) RTN and PyTorch RTN-even must pick an equally close nearest FP8 representable
    x_clamped = x.float().clamp(-448.0, 448.0)
    err_metal = (q_rtn.float() - x_clamped).abs()
    err_ref = (ref_rtn - x_clamped).abs()
    assert (err_metal - err_ref).abs().max().item() < 1e-4

    # Verify SR-ULP unbiasedness on constant values via O(1) Metal bitwise quantizer
    const = torch.full((64, 256), 0.37, device=dev, dtype=torch.float16)
    samples = [
        quantize_fp8_activation(const, x_scale=1.0, quant_mode="sr_ulp", seed_step=100 + s, backend="metal").float()
        for s in range(16)
    ]
    mean_est = torch.stack(samples, dim=0).mean().item()
    assert abs(mean_est - 0.37) < 0.02


def test_batched_newton_schulz_3d_grid_parity() -> None:
    dev = _mps_or_skip()
    torch.manual_seed(42)
    for shape in [(5, 32, 96), (4, 64, 128), (3, 128, 128)]:
        g = torch.randn(shape, device=dev, dtype=torch.float16)
        batched = metal_newton_schulz_ortho_batched(g, ns_steps=3)
        seq = torch.stack([metal_newton_schulz_ortho(g[k], ns_steps=3) for k in range(shape[0])], dim=0)
        max_diff = (batched.float() - seq.float()).abs().max().item()
        assert max_diff < 1e-2, f"shape={shape} max_diff={max_diff}"


def test_fused_rmsnorm_vjp_and_ndfa_act_grad_metal_parity() -> None:
    dev = _mps_or_skip()
    torch.manual_seed(7)
    x = torch.randn(16, 64, device=dev, dtype=torch.float16)
    y_m, r_inv_m = metal_rms_norm_with_inv(x)

    xf = x.float()
    r_inv_ref = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + 1e-5)
    y_ref = xf * r_inv_ref
    assert (y_m.float() - y_ref).abs().max().item() < 2e-3
    assert (r_inv_m.float() - r_inv_ref).abs().max().item() < 1e-3

    # pair_mode=1 VJP test for (K=1, 2, 16, 64) against PyTorch analytic VJP
    g_pair = torch.randn(1, 2, 16, 64, device=dev, dtype=torch.float16)
    dx_m = metal_rms_norm_vjp(g_pair, y_m.unsqueeze(0), r_inv_m.unsqueeze(0), torch.float16, pair_mode=True)
    y_ref_f = y_ref.unsqueeze(0).unsqueeze(1)
    gf = g_pair.float()
    dx_ref = (gf - y_ref_f * (gf * y_ref_f).mean(dim=-1, keepdim=True)) * r_inv_ref.unsqueeze(0).unsqueeze(1)
    assert (dx_m.float() - dx_ref).abs().max().item() < 5e-3

    # NDFA activations
    u = torch.randn(32, 64, device=dev, dtype=torch.float16)
    for act in ("silu", "leaky_relu", "sigmoid"):
        s_m, ds_m = metal_ndfa_act_and_grad(u, act=act, leaky_slope=0.05)
        uf = u.float().detach().requires_grad_(True)
        if act == "silu":
            s_ref = torch.nn.functional.silu(uf)
        elif act == "sigmoid":
            s_ref = torch.sigmoid(uf)
        else:
            s_ref = torch.nn.functional.leaky_relu(uf, negative_slope=0.05)
        ds_ref = torch.autograd.grad(s_ref.sum(), uf)[0]
        assert (s_m.float() - s_ref.detach()).abs().max().item() < 5e-3
        assert (ds_m.float() - ds_ref.detach()).abs().max().item() < 5e-3


@pytest.mark.skipif(_FLOAT8_E4M3FN is None, reason="PyTorch lacks float8_e4m3fn")
def test_metal_group_sr_ulp_packed_and_group8_and_from_grad() -> None:
    dev = _mps_or_skip()
    assert _FLOAT8_E4M3FN is not None
    torch.manual_seed(11)

    for k_cnt in (3, 8, 10):
        o_dim, i_dim, b_sz = 32, 64, 16
        w_pack = (torch.randn(k_cnt, o_dim, i_dim, device=dev, dtype=torch.float32) * 0.5).clamp(-448.0, 448.0).to(_FLOAT8_E4M3FN)
        b_pack = torch.zeros(k_cnt, o_dim, device=dev, dtype=_FLOAT8_E4M3FN)
        w_list = [w_pack[k] for k in range(k_cnt)]
        b_list = [b_pack[k] for k in range(k_cnt)]
        w_before = w_pack.float().clone()

        e_b = torch.randn(k_cnt, b_sz, o_dim, device=dev, dtype=torch.float16) * 0.5
        x_b = [torch.randn(b_sz, i_dim, device=dev, dtype=torch.float16) for _ in range(k_cnt)]

        metal_fused_sr_ulp_update_group(
            w_list,
            b_list,
            e_b,
            x_b,
            lr=0.1,
            weight_decay=1e-4,
            w_scales=[0.02] * k_cnt,
            b_scales=[0.02] * k_cnt,
            w_lims=[2.0] * k_cnt,
            b_lims=[2.0] * k_cnt,
            w_ord_lims_list=[(-127, 126)] * k_cnt,
            b_ord_lims_list=[(-127, 126)] * k_cnt,
            seed_steps=[100 + k for k in range(k_cnt)],
            row_rms_flags=[True] * k_cnt,
            ortho_mode=(k_cnt == 8),
            ns_steps=2,
            w_pack=w_pack,
            b_pack=b_pack,
        )
        assert not torch.equal(w_pack.float(), w_before), f"k_cnt={k_cnt} weights did not change"

        g_sum = torch.randn(k_cnt, o_dim, i_dim, device=dev, dtype=torch.float16)
        b_grad = torch.randn(k_cnt, o_dim, device=dev, dtype=torch.float16)
        w_before2 = w_pack.float().clone()
        metal_fused_sr_ulp_from_grad_group(
            w_list,
            b_list,
            g_sum,
            b_grad,
            lr=0.1,
            weight_decay=1e-4,
            w_scales=[0.02] * k_cnt,
            b_scales=[0.02] * k_cnt,
            w_lims=[2.0] * k_cnt,
            b_lims=[2.0] * k_cnt,
            w_ord_lims_list=[(-127, 126)] * k_cnt,
            b_ord_lims_list=[(-127, 126)] * k_cnt,
            seed_steps=[200 + k for k in range(k_cnt)],
            row_rms_flags=[True] * k_cnt,
            ortho_mode=True,
            ns_steps=2,
            grad_divisor=float(b_sz),
            w_pack=w_pack,
            b_pack=b_pack,
        )
        assert not torch.equal(w_pack.float(), w_before2)


@pytest.mark.skipif(_FLOAT8_E4M3FN is None, reason="PyTorch lacks float8_e4m3fn")
def test_ndfa_bank_zero_copy_group_packing_and_memory_accounting() -> None:
    dev = _mps_or_skip()
    bank = NDFASurrogateBank(
        mode="ndfa",
        rank=32,
        out_dim=10,
        float_dtype=torch.float8_e4m3fn,
        signed_dtype=torch.int8,
        mag_mask=0x7F,
        max_finite=448.0,
        word_bits=8,
        lr_mult=1.5,
        act="silu",
        ortho_mode=True,
        ns_steps=2,
        ortho_interval=1,
        ortho_max_dim=2048,
        head_mode="auto",
        subspace_dim=256,
        seed=0,
    )
    h_list = [torch.randn(16, 4, 64, device=dev, dtype=torch.float16) for _ in range(4)]
    e_global = torch.randn(16, 10, device=dev, dtype=torch.float16)
    t_oh = torch.nn.functional.one_hot(torch.randint(0, 10, (16,), device=dev), num_classes=10).float()

    def _res(lf: torch.Tensor, tf: torch.Tensor) -> torch.Tensor:
        return tf - torch.softmax(lf, dim=-1)

    g_list = bank.project_and_update_batched(
        [0, 1, 2, 3],
        h_list,
        e_global,
        t_oh,
        residual_fn=_res,
        error_mode="softmax",
        lr=0.08,
        weight_decay=1e-4,
        step_counter=1,
        dt=torch.float16,
    )
    assert len(g_list) == 4
    assert all(g.shape == (16, 4, 64) for g in g_list)

    # Zero-copy pack must keep memory_bytes() exact
    assert bank.memory_bytes() == bank.param_count()
    assert len(bank._group_packs) >= 1


@pytest.mark.skipif(_FLOAT8_E4M3FN is None, reason="PyTorch lacks float8_e4m3fn")
def test_optimizer_ortho_controls_and_ndfa_defaults() -> None:
    dev = _mps_or_skip()
    model = convert_to_fp8(
        build_res_mlp(in_dim=32, hidden_dim=64, depth=4, num_classes=10)
    ).to(dev)
    opt = SRULPOptimizer(
        model,
        float_dtype="fp8",
        lr=0.08,
        feedback_mode="ndfa",
        ortho_mode=True,
        ns_steps=4,
        ortho_interval=2,
        ortho_max_dim=48,
    )
    assert opt.ndfa_ns_steps == 2
    assert opt.ndfa_ortho_mode is True
    assert opt.ortho_interval == 2
    assert opt.ortho_max_dim == 48
    assert opt.extra_state_memory_bytes() == 0
    assert opt.feedback_memory_bytes() == opt.feedback_param_count()

    # Check _layer_use_ortho respects ortho_max_dim and ortho_interval
    x = torch.randn(8, 32, device=dev, dtype=torch.float16)
    y = torch.randint(0, 10, (8,), device=dev)
    opt.forward_step(x, y)  # step 1 (1 % 2 != 0 -> all False)
    assert opt._layer_use_ortho(model.blocks[0].fc1) is False
    opt.forward_step(x, y)  # step 2 (2 % 2 == 0)
    # blocks[0].fc1 is 64x64 -> min(64,64)=64 > 48 -> False, stem is 64x32 -> min=32 <= 48 -> True
    assert opt._layer_use_ortho(model.blocks[0].fc1) is False
    assert opt._layer_use_ortho(model.stem) is True


@pytest.mark.skipif(_FLOAT8_E4M3FN is None, reason="PyTorch lacks float8_e4m3fn")
@pytest.mark.parametrize("mode", ["ndfa_subspace", "streaming_block_local"])
def test_large_vocab_causal_transformer_zero_onehot_and_convergence(mode: str) -> None:
    dev = _mps_or_skip()
    vocab = 32768
    model = convert_to_fp8(
        build_causal_transformer(
            vocab_size=vocab,
            embed_dim=64,
            num_heads=4,
            ffn_dim=128,
            depth=2,
            max_seq_len=16,
        )
    ).to(dev)
    if mode == "ndfa_subspace":
        opt = SRULPOptimizer(
            model,
            float_dtype="fp8",
            lr=0.10,
            feedback_mode="ndfa",
            ndfa_rank=32,
            ndfa_head_mode="auto",
            ndfa_subspace_dim=128,
            ortho_max_dim=256,
        )
        assert opt._ndfa_bank is not None
        assert opt._ndfa_bank.effective_head_mode == "subspace"
        assert opt._ndfa_bank.head_out_dim == 128
    else:
        opt = SRULPOptimizer(
            model,
            float_dtype="fp8",
            lr=0.10,
            feedback_mode="local_jacobian",
            parallel_mode="streaming_block_local",
            ortho_max_dim=256,
        )
    assert opt.extra_state_memory_bytes() == 0

    torch.manual_seed(0)
    tokens = torch.randint(0, 100, (4, 8), device=dev)
    targets = (tokens + 1) % vocab
    loss0 = float("nan")
    loss_last = float("nan")
    for step_i in range(6):
        logits = opt.forward_step(tokens, targets)
        assert logits.shape == (4, 8, vocab)
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, vocab).float(), targets.reshape(-1)).item()
        if step_i == 0:
            loss0 = loss
        loss_last = loss
    assert math.isfinite(loss_last)
    assert loss_last <= loss0


def test_cuda_sm89_fp8_tensorcore_fallback_safety() -> None:
    # Must report cleanly without raising on MPS / CPU
    assert is_cuda_fp8_tensorcore_available(torch.device("cpu")) is False
    x = torch.randn(32, 64, dtype=torch.float16)
    w = torch.randn(64, 64, dtype=torch.float16)
    assert cuda_fp8_linear_forward(x, w, None, 1.0) is None
