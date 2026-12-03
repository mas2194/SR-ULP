"""Unit tests for Gray-coded offset-binary codec and GrayAPOptimizer."""

from __future__ import annotations

import copy

import pytest
import torch

from gray_ap import (
    GrayAPOptimizer,
    bit_rates,
    build_mlp,
    decode_hard_binary_int,
    decode_hard_gray,
    decode_hard_gray_int,
    decode_soft_gray,
    encode_continuous_binary,
    encode_continuous_gray,
    gray_prefix_parity,
)


@pytest.mark.parametrize("n_bits", [2, 4, 6, 8])
def test_codec_roundtrip_and_gray_adjacency(n_bits: int) -> None:
    scale = 0.05
    offset = 1 << (n_bits - 1)
    u = torch.arange(0, 1 << n_bits, dtype=torch.int64)
    q_expected = u - offset
    w = q_expected.to(torch.float32) * scale

    probs = encode_continuous_gray(w, scale=scale, n_bits=n_bits)
    assert probs.shape == (1 << n_bits, n_bits)
    assert torch.all((probs >= 0.0) & (probs <= 1.0))

    q_decoded = decode_hard_gray_int(probs)
    assert torch.equal(q_decoded, q_expected)

    # Every adjacent integer differs in exactly 1 bit in reflected Gray code (including across 0)
    g_hard = (probs > 0.5).to(torch.int64)
    hamming = (g_hard[1:] != g_hard[:-1]).sum(dim=-1)
    assert torch.all(hamming == 1)


def test_soft_matches_hard_on_binary_corners() -> None:
    n_bits = 6
    scale = 0.125
    u = torch.arange(0, 1 << n_bits, dtype=torch.int64)
    w = (u - (1 << (n_bits - 1))).to(torch.float32) * scale
    g_hard = (encode_continuous_gray(w, scale=scale, n_bits=n_bits) > 0.5).to(torch.float32)

    hard_w = decode_hard_gray(g_hard, scale=scale)
    soft_w = decode_soft_gray(g_hard, scale=scale)
    assert torch.allclose(soft_w, hard_w, atol=1e-6)


@pytest.mark.parametrize("n_bits", [4, 6])
def test_gray_continuous_triangle_wave_counter_traversal(n_bits: int) -> None:
    scale = 0.1
    offset = 1 << (n_bits - 1)
    max_q = offset - 1
    min_q = -offset

    bits = encode_continuous_gray(torch.tensor([min_q * scale]), scale=scale, n_bits=n_bits)
    rates = bit_rates(n_bits, dtype=torch.float32)

    visited_up = [int(decode_hard_gray_int(bits).item())]
    for _ in range((1 << n_bits) * 4 + 20):
        sign = gray_prefix_parity(bits)
        bits = (bits + 0.25 * rates * sign).clamp(0.0, 1.0)
        q = int(decode_hard_gray_int(bits).item())
        if q != visited_up[-1]:
            visited_up.append(q)

    assert visited_up == list(range(min_q, max_q + 1))

    visited_down = [int(decode_hard_gray_int(bits).item())]
    for _ in range((1 << n_bits) * 4 + 20):
        sign = gray_prefix_parity(bits)
        bits = (bits - 0.25 * rates * sign).clamp(0.0, 1.0)
        q = int(decode_hard_gray_int(bits).item())
        if q != visited_down[-1]:
            visited_down.append(q)

    assert visited_down == list(range(max_q, min_q - 1, -1))


def test_plain_binary_fails_at_hamming_cliffs() -> None:
    n_bits = 4
    scale = 0.1
    min_q = -(1 << (n_bits - 1))
    bits = encode_continuous_binary(torch.tensor([min_q * scale]), scale=scale, n_bits=n_bits)
    rates = bit_rates(n_bits, dtype=torch.float32)

    visited = [int(decode_hard_binary_int(bits).item())]
    for _ in range(100):
        bits = (bits + 0.25 * rates).clamp(0.0, 1.0)
        q = int(decode_hard_binary_int(bits).item())
        if q != visited[-1]:
            visited.append(q)

    assert visited != list(range(min_q, (1 << (n_bits - 1))))


def test_zero_bp_and_layer_parallel_order_invariance() -> None:
    torch.manual_seed(123)
    model_fwd = build_mlp(in_dim=16, hidden_dims=(20, 20), num_classes=4)
    model_rev = copy.deepcopy(model_fwd)

    opt_fwd = GrayAPOptimizer(model_fwd, lr=0.05, n_bits=8, routing="group", seed=7)
    opt_rev = GrayAPOptimizer(model_rev, lr=0.05, n_bits=8, routing="group", seed=7)

    for p in model_fwd.parameters():
        assert not p.requires_grad
        assert p.grad is None

    x = torch.rand(12, 16)
    y = torch.randint(0, 4, (12,))

    out_fwd = model_fwd(x)
    out_rev = model_rev(x)
    assert torch.equal(out_fwd, out_rev)

    opt_fwd.step(logits=out_fwd, target=y, reverse_layer_order=False)
    opt_rev.step(logits=out_rev, target=y, reverse_layer_order=True)

    for p_f, p_r in zip(model_fwd.parameters(), model_rev.parameters(), strict=True):
        assert p_f.grad is None
        assert torch.equal(p_f.data, p_r.data)
        assert torch.equal(opt_fwd.state[p_f]["gray_bits"], opt_rev.state[p_r]["gray_bits"])

    opt_fwd.remove_hooks()
    opt_rev.remove_hooks()


def test_integer_weight_bounds_and_sync() -> None:
    torch.manual_seed(42)
    n_bits = 6
    model = build_mlp(in_dim=12, hidden_dims=(16,), num_classes=4)
    opt = GrayAPOptimizer(model, lr=0.1, n_bits=n_bits, decode_mode="hard")

    x = torch.rand(8, 12)
    y = torch.randint(0, 4, (8,))
    for _ in range(5):
        logits = model(x)
        opt.step(logits=logits, target=y)

    int_weights = opt.get_integer_weights()
    assert len(int_weights) == 4  # 2 linear layers * (weight, bias)

    low = -(1 << (n_bits - 1))
    high = (1 << (n_bits - 1)) - 1
    for layer_name, layer in zip(opt._layer_names, opt.layers, strict=True):
        for suffix, p in (("weight", layer.weight), ("bias", layer.bias)):
            assert p is not None
            q = int_weights[f"{layer_name}.{suffix}"]
            assert q.dtype == torch.int64
            assert int(q.min().item()) >= low
            assert int(q.max().item()) <= high
            expected = q.to(p.dtype) * opt.state[p]["scale"]
            assert torch.allclose(p.data, expected, atol=1e-7)

    opt.remove_hooks()


def test_fast_optimizer_parity_and_decode_match_reference() -> None:
    torch.manual_seed(0)
    model = build_mlp(in_dim=8, hidden_dims=(10,), num_classes=3)
    opt = GrayAPOptimizer(model, lr=0.1, n_bits=8, decode_mode="hard")
    for p in model.parameters():
        bits = opt.state[p]["gray_bits"]
        bits.uniform_(0.0, 1.0)
        assert torch.equal(opt._gray_prefix_parity_fast(bits), gray_prefix_parity(bits))
        assert torch.allclose(
            opt._decode_param(p, "hard"),
            decode_hard_gray(bits, opt.state[p]["scale"]),
            atol=1e-7,
        )
    opt.remove_hooks()


@pytest.mark.parametrize(
    ("n_bits", "expected_cap"),
    [(2, 0.02), (4, 0.08), (6, 0.32), (8, 0.9)],
)
def test_max_w_step_frac_scales_cap_across_bit_widths(
    n_bits: int, expected_cap: float
) -> None:
    torch.manual_seed(0)
    model = build_mlp(in_dim=8, hidden_dims=(10,), num_classes=3)
    opt = GrayAPOptimizer(
        model, lr=0.1, n_bits=n_bits, max_int_step=0.9, max_w_step_frac=0.01
    )
    cap = opt._effective_max_int_step()
    assert cap == pytest.approx(expected_cap)

    # Confirm a huge gradient cannot move any integer weight by more than 1 step in one update
    w_param = opt.layers[0].weight
    q_before = decode_hard_gray_int(opt.state[w_param]["gray_bits"]).clone()
    huge_grad = torch.full_like(w_param, 1e4)
    opt._update_param_bits(w_param, huge_grad, lr=0.1, decode_mode="hard")
    q_after = decode_hard_gray_int(opt.state[w_param]["gray_bits"])
    assert int((q_after - q_before).abs().max().item()) <= 1
    opt.remove_hooks()


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
@pytest.mark.parametrize("n_bits", [8, 16, 32])
def test_mps_direct_initialization_and_step(n_bits: int) -> None:
    torch.manual_seed(0)
    dev = torch.device("mps")
    model = build_mlp(in_dim=16, hidden_dims=(20, 20), num_classes=4).to(dev)
    opt = GrayAPOptimizer(model, lr=0.1, n_bits=n_bits, encoding="gray", routing="group")

    x = torch.rand(8, 16, device=dev)
    y = torch.randint(0, 4, (8,), device=dev)
    for _ in range(3):
        logits = model(x)
        opt.step(logits=logits, target=y)

    for p in model.parameters():
        assert p.device.type == "mps"
        assert opt.state[p]["gray_bits"].device.type == "mps"
        assert torch.all(torch.isfinite(p.data))

    opt.remove_hooks()
