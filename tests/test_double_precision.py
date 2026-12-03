"""Unit tests for double-precision (float64) fixed-point and IEEE-754 Gray-AP."""

from __future__ import annotations

import copy
import math

import pytest
import torch

from gray_ap import (
    GrayAPOptimizer,
    build_mlp,
    decode_hard_gray,
    decode_hard_gray_int,
    decode_hard_ieee_float64_gray,
    decode_soft_gray,
    encode_continuous_gray,
    encode_ieee_float64_gray,
    float64_to_ordered_int64,
    ordered_int64_to_float64,
)


@pytest.mark.parametrize("n_bits", [53, 64])
def test_high_bit_fixed_point_roundtrip_and_near_zero_precision(n_bits: int) -> None:
    torch.manual_seed(0)
    w_max = 1.75
    scale = w_max / (2.0 ** (n_bits - 1))

    rand_w = (torch.rand(64, dtype=torch.float64) * 1.98 - 1.0) * w_max
    probs = encode_continuous_gray(rand_w, scale=scale, n_bits=n_bits)
    assert probs.dtype == torch.float64
    assert probs.shape == (64, n_bits)
    assert torch.all((probs >= 0.0) & (probs <= 1.0))

    decoded = decode_hard_gray(probs, scale=scale)
    assert torch.allclose(decoded, rand_w, atol=2e-15 * w_max, rtol=0.0)

    # Special near-zero and boundary values: verify zero cancellation & zero int64 overflow
    special = torch.tensor(
        [
            -w_max,
            -(2.0 ** -50) * w_max,
            -(2.0 ** -(n_bits - 1)) * w_max,
            0.0,
            (2.0 ** -(n_bits - 1)) * w_max,
            (2.0 ** -50) * w_max,
            0.5 * w_max,
        ],
        dtype=torch.float64,
    )
    sp_probs = encode_continuous_gray(special, scale=scale, n_bits=n_bits)
    sp_hard = decode_hard_gray(sp_probs, scale=scale)
    assert torch.allclose(sp_hard, special, atol=1e-18 * w_max, rtol=0.0)

    sp_int = decode_hard_gray_int(sp_probs)
    assert sp_int.dtype == torch.int64
    assert int(sp_int[0].item()) == -(1 << 62) - (1 << 62) if n_bits == 64 else -(1 << (n_bits - 1))
    assert int(sp_int[3].item()) == 0
    assert int(sp_int[4].item()) == 1
    assert int(sp_int[2].item()) == -1

    # Soft matches hard on binary corners
    g_corners = (sp_probs > 0.5).to(torch.float64)
    sp_soft = decode_soft_gray(g_corners, scale=scale)
    assert torch.allclose(sp_soft, sp_hard, atol=1e-15 * w_max, rtol=0.0)


@pytest.mark.parametrize("n_bits", [16, 32, 53, 64])
def test_reflect_triangle_wave_multistep_tracking_and_saturation(n_bits: int) -> None:
    model = build_mlp(in_dim=4, hidden_dims=(), num_classes=2).to(torch.float64)
    with torch.no_grad():
        model[-1].weight.zero_()
        model[-1].bias.zero_()

    opt = GrayAPOptimizer(
        model,
        lr=1.0,
        n_bits=n_bits,
        encoding="gray",
        decode_mode="hard",
        update_mode="reflect",
        max_w_step_frac=None,
    )
    w_param = opt.layers[0].weight
    w_max = float(opt.state[w_param]["w_max"])

    # Mix large zero-crossing steps with tiny 1e-12 perturbations
    deltas = [0.23, -0.41, 1e-12, 0.35, -0.17, -1e-12, 0.08, -0.15]
    expected = torch.zeros_like(w_param)
    for d in deltas:
        grad = torch.full_like(w_param, d)
        opt._update_param_bits(w_param, grad, lr=1.0, decode_mode="hard")
        expected = expected + d

    tol = 1e-14 if n_bits >= 53 else 4.0 * (w_max / (2.0 ** (n_bits - 1)))
    assert torch.allclose(w_param.data, expected, atol=tol, rtol=0.0)

    # Saturation check: push strongly past +w_max and -w_max without wrap-around
    opt._update_param_bits(w_param, torch.full_like(w_param, 10.0 * w_max), lr=1.0, decode_mode="hard")
    assert torch.all(w_param.data > 0.99 * w_max)
    assert torch.all(w_param.data <= w_max)

    opt._update_param_bits(w_param, torch.full_like(w_param, -20.0 * w_max), lr=1.0, decode_mode="hard")
    assert torch.allclose(w_param.data, torch.full_like(w_param, -w_max), atol=1e-15, rtol=0.0)
    opt.remove_hooks()


def test_ieee_float64_gray_codec_bit_exact_and_hamming_one() -> None:
    # 1. Exact bit-for-bit round-trip across normal, subnormal, tiny, huge, and signed zero
    vals = torch.tensor(
        [
            -1e300,
            -1e100,
            -0.1234567890123456,
            -1e-15,
            -1e-100,
            -2.2250738585072014e-308,  # min normal (negative)
            -5e-324,  # min negative subnormal
            -0.0,
            0.0,
            5e-324,  # min positive subnormal
            2.2250738585072014e-308,  # min normal
            1e-100,
            1e-15,
            0.1234567890123456,
            1e100,
            1e300,
        ],
        dtype=torch.float64,
    )
    ordered = float64_to_ordered_int64(vals)
    assert torch.all(ordered[1:] > ordered[:-1])
    assert torch.equal(ordered_int64_to_float64(ordered).view(torch.int64), vals.view(torch.int64))

    probs = encode_ieee_float64_gray(vals)
    assert probs.shape == (len(vals), 64)
    assert probs.dtype == torch.float64
    assert torch.all((probs >= 0.0) & (probs <= 1.0))

    decoded = decode_hard_ieee_float64_gray(probs)
    assert torch.equal(decoded.view(torch.int64), vals.view(torch.int64))

    # 2. Hamming distance == 1 across 1-ULP adjacent pairs
    pairs = [
        (-0.0, 0.0),
        (math.nextafter(1.0, 0.0), 1.0),
        (1.0, math.nextafter(1.0, 2.0)),
        (math.nextafter(2.2250738585072014e-308, 0.0), 2.2250738585072014e-308),  # max subnormal <-> min normal
    ]
    for a, b in pairs:
        pa = (encode_ieee_float64_gray(torch.tensor([a], dtype=torch.float64)) > 0.5).to(torch.int64)
        pb = (encode_ieee_float64_gray(torch.tensor([b], dtype=torch.float64)) > 0.5).to(torch.int64)
        assert int((pa != pb).sum().item()) == 1


def test_ieee_float64_sub_ulp_accumulation_and_zero_crossing() -> None:
    model = build_mlp(in_dim=2, hidden_dims=(), num_classes=2).to(torch.float64)
    with torch.no_grad():
        model[-1].weight.fill_(1.0)
        model[-1].bias.fill_(-1e-3)

    opt = GrayAPOptimizer(
        model,
        lr=1.0,
        encoding="ieee_float64",
        decode_mode="hard",
        max_w_step_frac=None,
    )
    w_param = opt.layers[0].weight
    b_param = opt.layers[0].bias

    # Sub-ULP accumulation: +0.3 * ulp(1.0) repeated 4 times crosses 0.5 and flips 1.0 -> nextafter(1.0, 2.0)
    ulp_1 = math.nextafter(1.0, 2.0) - 1.0
    sub_grad = torch.full_like(w_param, 0.3 * ulp_1)
    for _ in range(4):
        opt._update_param_bits(w_param, sub_grad, lr=1.0, decode_mode="hard")
    assert torch.all(w_param.data == math.nextafter(1.0, 2.0))

    # Zero-crossing in 1 step: -1e-3 + 2e-3 == +1e-3 bit-exact
    opt._update_param_bits(b_param, torch.full_like(b_param, 2e-3), lr=1.0, decode_mode="hard")
    assert torch.allclose(b_param.data, torch.full_like(b_param, 1e-3), atol=0.0, rtol=0.0)
    opt.remove_hooks()


@pytest.mark.parametrize(
    ("encoding", "update_mode"),
    [("gray", "reflect"), ("ieee_float64", "auto")],
)
def test_double_precision_zero_bp_and_layer_order_invariance(
    encoding: str, update_mode: str
) -> None:
    torch.manual_seed(99)
    model_fwd = build_mlp(in_dim=12, hidden_dims=(16, 16), num_classes=4).to(torch.float64)
    model_rev = copy.deepcopy(model_fwd)

    opt_fwd = GrayAPOptimizer(
        model_fwd,
        lr=0.1,
        n_bits=64,
        encoding=encoding,
        decode_mode="hard",
        update_mode=update_mode,
        routing="group",
        seed=5,
    )
    opt_rev = GrayAPOptimizer(
        model_rev,
        lr=0.1,
        n_bits=64,
        encoding=encoding,
        decode_mode="hard",
        update_mode=update_mode,
        routing="group",
        seed=5,
    )

    x = torch.rand(10, 12, dtype=torch.float64)
    y = torch.randint(0, 4, (10,))
    out_fwd = model_fwd(x)
    out_rev = model_rev(x)
    assert out_fwd.dtype == torch.float64
    assert torch.equal(out_fwd, out_rev)

    opt_fwd.step(logits=out_fwd, target=y, reverse_layer_order=False)
    opt_rev.step(logits=out_rev, target=y, reverse_layer_order=True)

    for pf, pr in zip(model_fwd.parameters(), model_rev.parameters(), strict=True):
        assert pf.dtype == torch.float64
        assert not pf.requires_grad
        assert pf.grad is None
        assert torch.equal(pf.data, pr.data)
        assert torch.equal(opt_fwd.state[pf]["gray_bits"], opt_rev.state[pr]["gray_bits"])

    opt_fwd.remove_hooks()
    opt_rev.remove_hooks()
