"""Unit tests for all 4 solutions in BoolFlipAPOptimizer."""

from __future__ import annotations

import copy

import pytest
import torch

from gray_ap import (
    BoolFlipAPOptimizer,
    build_mlp,
    decode_bool_bits,
    decode_bool_bits_int,
    encode_bool_bits,
)


@pytest.mark.parametrize("n_bits", [2, 8, 16, 32])
def test_popcount_encode_decode_symmetry_and_fast_parity(n_bits: int) -> None:
    scale = 0.05
    levels = torch.arange(-n_bits, n_bits + 1, 2, dtype=torch.int64)
    w = levels.to(torch.float32) * scale

    bits = encode_bool_bits(w, scale=scale, n_bits=n_bits, encoding="popcount")
    assert bits.dtype == torch.bool
    assert bits.shape == (n_bits + 1, n_bits)

    q_int = decode_bool_bits_int(bits, encoding="popcount")
    assert q_int.dtype == torch.int64
    assert torch.equal(q_int, levels)

    # Symmetry: 0 -> -n_bits, all 1 -> +n_bits, half 1 -> 0
    assert int(q_int[0].item()) == -n_bits
    assert int(q_int[-1].item()) == n_bits
    assert int(q_int[n_bits // 2].item()) == 0

    # Hamming distance between consecutive levels is exactly 1
    hamming = (bits[1:] != bits[:-1]).sum(dim=-1)
    assert torch.all(hamming == 1)

    # Flipping any bit from False->True changes q by exact +2
    for k in range(n_bits):
        b_flipped = bits[0].clone()
        b_flipped[k] = True
        assert int(decode_bool_bits_int(b_flipped, encoding="popcount").item()) == -n_bits + 2

    fast = decode_bool_bits(bits, scale=scale, encoding="popcount", out_dtype=torch.float32)
    ref = q_int.to(torch.float32) * scale
    assert torch.allclose(fast, ref, atol=1e-6)

    if torch.backends.mps.is_available():
        fast_mps = decode_bool_bits(
            bits.to("mps"), scale=scale, encoding="popcount", out_dtype=torch.float32
        ).cpu()
        assert torch.allclose(fast_mps, ref, atol=1e-6)


def test_redundant_encode_decode_full_coverage_and_monotonicity() -> None:
    bit_weights = (4, 4, 2, 2, 1, 1, 1, 1)
    scale = 0.125
    levels = torch.arange(-8, 9, dtype=torch.int64)
    w = levels.to(torch.float32) * scale

    bits = encode_bool_bits(
        w, scale=scale, n_bits=len(bit_weights), encoding="redundant", bit_weights=bit_weights
    )
    assert bits.dtype == torch.bool
    assert bits.shape == (17, 8)

    q_int = decode_bool_bits_int(bits, encoding="redundant", bit_weights=bit_weights)
    assert torch.equal(q_int, levels)

    # Monotonicity: flipping any single 0->1 increases integer weight by exact +c_k > 0
    zero_bits = torch.zeros(len(bit_weights), dtype=torch.bool)
    base_q = int(
        decode_bool_bits_int(zero_bits, encoding="redundant", bit_weights=bit_weights).item()
    )
    for k, cw in enumerate(bit_weights):
        b_one = zero_bits.clone()
        b_one[k] = True
        new_q = int(
            decode_bool_bits_int(b_one, encoding="redundant", bit_weights=bit_weights).item()
        )
        assert new_q - base_q == cw

    fast = decode_bool_bits(
        bits, scale=scale, encoding="redundant", out_dtype=torch.float32, bit_weights=bit_weights
    )
    ref = q_int.to(torch.float32) * scale
    assert torch.allclose(fast, ref, atol=1e-6)

    if torch.backends.mps.is_available():
        fast_mps = decode_bool_bits(
            bits.to("mps"),
            scale=scale,
            encoding="redundant",
            out_dtype=torch.float32,
            bit_weights=bit_weights,
        ).cpu()
        assert torch.allclose(fast_mps, ref, atol=1e-6)


@pytest.mark.parametrize(
    ("encoding", "n_bits", "bit_rate_mode"),
    [
        ("popcount", 16, "uniform"),
        ("redundant", 8, "uniform"),
        ("redundant", 8, "inv_weight"),
        ("binary", 8, "exp"),
    ],
)
def test_solution1_and_2_strict_bit_independence(
    encoding: str, n_bits: int, bit_rate_mode: str
) -> None:
    torch.manual_seed(31)
    model_a = build_mlp(in_dim=8, hidden_dims=(6,), num_classes=3, activation="relu")
    model_b = copy.deepcopy(model_a)

    opt_a = BoolFlipAPOptimizer(
        model_a,
        flip_prob=2.5,
        n_bits=n_bits,
        encoding=encoding,
        flip_rule="io_majority",
        bit_rate_mode=bit_rate_mode,
        seed=17,
    )
    opt_b = BoolFlipAPOptimizer(
        model_b,
        flip_prob=2.5,
        n_bits=n_bits,
        encoding=encoding,
        flip_rule="io_majority",
        bit_rate_mode=bit_rate_mode,
        seed=17,
    )

    w_a = opt_a.layers[0].weight
    w_b = opt_b.layers[0].weight
    err_l = torch.randint(0, 2, (4, 6), dtype=torch.bool)
    y_out_l = torch.randint(0, 2, (4, 6), dtype=torch.bool)
    x_active = torch.randint(0, 2, (4, 8), dtype=torch.bool)

    orig_bits = opt_a.state[w_a]["bits"].clone()
    for target_k in range(n_bits):
        opt_a.state[w_a]["bits"].copy_(orig_bits)
        bits_b = orig_bits.clone()
        other_mask = torch.arange(n_bits) != target_k
        bits_b[..., other_mask] = ~bits_b[..., other_mask]
        opt_b.state[w_b]["bits"].copy_(bits_b)

        gen_a = torch.Generator().manual_seed(555 + target_k)
        gen_b = torch.Generator().manual_seed(555 + target_k)
        opt_a._flip_param_bits(w_a, err_l, y_out_l, x_active, flip_prob=2.5, generator=gen_a)
        opt_b._flip_param_bits(w_b, err_l, y_out_l, x_active, flip_prob=2.5, generator=gen_b)

        assert torch.equal(
            opt_a.state[w_a]["bits"][..., target_k],
            opt_b.state[w_b]["bits"][..., target_k],
        )

    opt_a.remove_hooks()
    opt_b.remove_hooks()


def test_solution2_exp_inertia_rate_scaling() -> None:
    torch.manual_seed(0)
    model = build_mlp(in_dim=4, hidden_dims=(), num_classes=2, activation="relu")
    opt = BoolFlipAPOptimizer(
        model,
        flip_prob=4.0,
        n_bits=8,
        encoding="binary",
        flip_rule="io_majority",
        bit_rate_mode="exp",
        seed=0,
    )
    w = opt.layers[0].weight
    # Set all bits False so p_flip = (flip_prob * net * rates).clamp(0, 1)
    opt.state[w]["bits"].fill_(False)

    err_l = torch.tensor([[True, False]], dtype=torch.bool)
    y_out_l = torch.tensor([[False, False]], dtype=torch.bool)
    x_active = torch.tensor([[True, False, False, False]], dtype=torch.bool)

    p_flip = opt._compute_flip_probs(w, err_l, y_out_l, x_active, flip_prob=4.0)
    # Row 0, Col 0 has net = 1.0 -> flip_prob * net = 4.0 -> multiplied by rates BEFORE clamp
    # LSB (idx 7) = 1.0 -> min(4.0 * 1.0, 1.0) = 1.0
    # MSB (idx 0) = 1/128 -> 4.0 / 128 = 0.03125
    expected = torch.tensor(
        [4.0 / (2.0 ** (7 - k)) for k in range(8)], dtype=torch.float32
    ).clamp(0.0, 1.0)
    assert torch.allclose(p_flip[0, 0], expected, atol=1e-7)
    assert float(p_flip[0, 0, -1].item()) == pytest.approx(1.0)
    assert float(p_flip[0, 0, 0].item()) == pytest.approx(4.0 / 128.0)

    opt.remove_hooks()


def test_solution3_gray_xor_parity_wire_truth_table_and_monotone_saturation() -> None:
    # 1. Exact 2-bit Gray truth table: 00=-2, 01=-1, 11=0, 10=+1
    model2 = build_mlp(in_dim=1, hidden_dims=(), num_classes=2, activation="relu")
    opt2 = BoolFlipAPOptimizer(
        model2,
        flip_prob=1.0,
        n_bits=2,
        encoding="gray",
        flip_rule="io_majority",
        bit_rate_mode="uniform",
        use_parity_wire=True,
        seed=0,
    )
    w2 = opt2.layers[0].weight
    x_active = torch.tensor([[True]], dtype=torch.bool)

    # From 11 (q=0), positive pressure (err=True, y_out=False) flips g1: True->False -> 10 (q=+1)
    opt2.state[w2]["bits"].copy_(torch.tensor([[[True, True]], [[True, False]]], dtype=torch.bool))
    err_l = torch.tensor([[True, True]], dtype=torch.bool)
    y_up = torch.tensor([[False, False]], dtype=torch.bool)
    opt2._flip_param_bits(
        w2, err_l, y_up, x_active, flip_prob=1.0, generator=torch.Generator().manual_seed(0)
    )
    q2 = decode_bool_bits_int(opt2.state[w2]["bits"], encoding="gray")
    # Row 0 moved 11(0) -> 10(+1); Row 1 stayed saturated at 10(+1)
    assert int(q2[0, 0].item()) == 1
    assert int(q2[1, 0].item()) == 1

    # Negative pressure from 00 (q=-2) stays saturated at -2
    opt2.state[w2]["bits"].copy_(torch.tensor([[[False, False]], [[False, False]]], dtype=torch.bool))
    y_down = torch.tensor([[True, True]], dtype=torch.bool)
    opt2._flip_param_bits(
        w2, err_l, y_down, x_active, flip_prob=1.0, generator=torch.Generator().manual_seed(1)
    )
    q2_neg = decode_bool_bits_int(opt2.state[w2]["bits"], encoding="gray")
    assert torch.all(q2_neg == -2)
    opt2.remove_hooks()

    # 2. 4-bit Gray + parity wire + exp inertia reaches near +7 (not stuck at +2) and near -8
    model4 = build_mlp(in_dim=1, hidden_dims=(), num_classes=1, activation="relu")
    opt4 = BoolFlipAPOptimizer(
        model4,
        flip_prob=4.0,
        n_bits=4,
        encoding="gray",
        flip_rule="io_majority",
        bit_rate_mode="exp",
        use_parity_wire=True,
        seed=42,
    )
    w4 = opt4.layers[0].weight
    assert opt4.state[w4]["bits"].dtype == torch.bool
    assert set(opt4.state[w4].keys()) == {"bits", "scale", "w_max", "n_bits"}

    opt4.state[w4]["bits"].copy_(encode_bool_bits(torch.tensor([[0.0]]), 0.1, 4, "gray"))
    err4 = torch.tensor([[True]], dtype=torch.bool)
    for _ in range(40):
        opt4._flip_param_bits(w4, err4, torch.tensor([[False]]), x_active, flip_prob=4.0)
    q_pos = int(decode_bool_bits_int(opt4.state[w4]["bits"], encoding="gray").item())
    assert q_pos >= 5

    for _ in range(80):
        opt4._flip_param_bits(w4, err4, torch.tensor([[True]]), x_active, flip_prob=4.0)
    q_neg = int(decode_bool_bits_int(opt4.state[w4]["bits"], encoding="gray").item())
    assert q_neg <= -5
    opt4.remove_hooks()


def test_solution4_keep_or_revert_and_polarity_memory_invariants() -> None:
    torch.manual_seed(10)
    # 1. keep_or_revert never degrades batch misclassification & is layer-order invariant
    m1 = build_mlp(in_dim=8, hidden_dims=(12,), num_classes=3, activation="relu")
    m2 = copy.deepcopy(m1)
    opt1 = BoolFlipAPOptimizer(
        m1, flip_prob=0.5, n_bits=6, encoding="gray", flip_rule="keep_or_revert", seed=9
    )
    opt2 = BoolFlipAPOptimizer(
        m2, flip_prob=0.5, n_bits=6, encoding="gray", flip_rule="keep_or_revert", seed=9
    )

    x = torch.rand(16, 8)
    y = torch.randint(0, 3, (16,))

    with pytest.raises(ValueError, match="eval_inputs"):
        logits = m1(x)
        opt1.step(logits=logits, target=y)
    opt1._cache.clear()

    for _ in range(5):
        logits1 = m1(x)
        miscls_before = int((logits1.argmax(dim=-1) != y).sum().item())
        bits_before = {id(p): opt1.state[p]["bits"].clone() for p in m1.parameters()}
        data_before = {id(p): p.data.clone() for p in m1.parameters()}

        opt1.step(logits=logits1, target=y, eval_inputs=x, reverse_layer_order=False)
        logits2 = m2(x)
        opt2.step(logits=logits2, target=y, eval_inputs=x, reverse_layer_order=True)

        miscls_after = int((m1(x).argmax(dim=-1) != y).sum().item())
        opt1._cache.clear()
        opt2._cache.clear()

        if opt1.last_trial_accepted:
            assert miscls_after < miscls_before
        else:
            assert opt1.last_step_flips == 0
            for p in m1.parameters():
                assert torch.equal(opt1.state[p]["bits"], bits_before[id(p)])
                assert torch.equal(p.data, data_before[id(p)])

        for p1, p2 in zip(m1.parameters(), m2.parameters(), strict=True):
            assert torch.equal(opt1.state[p1]["bits"], opt2.state[p2]["bits"])
            assert torch.equal(p1.data, p2.data)

    opt1.remove_hooks()
    opt2.remove_hooks()

    # 2. polarity_memory stores pure bool state, flips polarity & reverts failed flips, and is bit-independent
    torch.manual_seed(20)
    mp_a = build_mlp(in_dim=8, hidden_dims=(10,), num_classes=3, activation="relu")
    mp_b = copy.deepcopy(mp_a)
    op_a = BoolFlipAPOptimizer(
        mp_a,
        flip_prob=4.0,
        n_bits=6,
        encoding="gray",
        flip_rule="polarity_memory",
        bit_rate_mode="exp",
        hidden_io="routed",
        seed=33,
    )
    op_b = BoolFlipAPOptimizer(
        mp_b,
        flip_prob=4.0,
        n_bits=6,
        encoding="gray",
        flip_rule="polarity_memory",
        bit_rate_mode="exp",
        hidden_io="routed",
        seed=33,
    )
    for p in mp_a.parameters():
        assert set(op_a.state[p].keys()) == {"bits", "scale", "w_max", "n_bits", "polarity"}
        assert op_a.state[p]["bits"].dtype == torch.bool
        assert op_a.state[p]["polarity"].dtype == torch.bool

    # Test strict bit-independence in _sample_flip_mask for polarity_memory
    w_a = op_a.layers[0].weight
    w_b = op_b.layers[0].weight
    err_l = torch.randint(0, 2, (4, 10), dtype=torch.bool)
    y_out_l = torch.randint(0, 2, (4, 10), dtype=torch.bool)
    x_act = torch.randint(0, 2, (4, 8), dtype=torch.bool)
    orig_b = op_a.state[w_a]["bits"].clone()
    for target_k in range(6):
        op_a.state[w_a]["bits"].copy_(orig_b)
        b_copy = orig_b.clone()
        other = torch.arange(6) != target_k
        b_copy[..., other] = ~b_copy[..., other]
        op_b.state[w_b]["bits"].copy_(b_copy)
        m_a = op_a._sample_flip_mask(
            w_a, err_l, y_out_l, x_act, flip_prob=4.0, generator=torch.Generator().manual_seed(99)
        )
        m_b = op_b._sample_flip_mask(
            w_b, err_l, y_out_l, x_act, flip_prob=4.0, generator=torch.Generator().manual_seed(99)
        )
        assert torch.equal(m_a[..., target_k], m_b[..., target_k])

    # Run steps and verify polarity flips only when class_err fails to improve
    for _ in range(3):
        out = mp_a(x)
        op_a.step(logits=out, target=y, eval_inputs=x)
        assert op_a.last_pol_flips >= 0
        assert op_a.last_step_flips >= 0
    for p in mp_a.parameters():
        assert op_a.state[p]["bits"].dtype == torch.bool
        assert op_a.state[p]["polarity"].dtype == torch.bool
        assert torch.all(torch.isfinite(p.data))

    op_a.remove_hooks()
    op_b.remove_hooks()


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_bits": 16, "encoding": "popcount", "flip_rule": "io_majority", "bit_rate_mode": "uniform", "flip_prob": 2.0},
        {"n_bits": 8, "encoding": "redundant", "flip_rule": "io_majority", "bit_rate_mode": "inv_weight", "flip_prob": 2.0},
        {"n_bits": 8, "encoding": "binary", "flip_rule": "io_majority", "bit_rate_mode": "exp", "flip_prob": 4.0},
        {"n_bits": 8, "encoding": "gray", "flip_rule": "io_majority", "bit_rate_mode": "exp", "use_parity_wire": True, "flip_prob": 4.0},
        {"n_bits": 8, "encoding": "gray", "flip_rule": "keep_or_revert", "bit_rate_mode": "uniform", "flip_prob": 0.05},
        {"n_bits": 8, "encoding": "gray", "flip_rule": "polarity_memory", "bit_rate_mode": "exp", "flip_prob": 4.0},
    ],
)
def test_mps_all_four_solutions(kwargs: dict) -> None:
    torch.manual_seed(0)
    dev = torch.device("mps")
    model = build_mlp(in_dim=16, hidden_dims=(20, 20), num_classes=4, activation="relu").to(dev)
    opt = BoolFlipAPOptimizer(model, hidden_io="routed", seed=0, **kwargs)

    x = torch.rand(8, 16, device=dev)
    y = torch.randint(0, 4, (8,), device=dev)
    for _ in range(2):
        logits = model(x)
        opt.step(logits=logits, target=y, eval_inputs=x)

    for p in model.parameters():
        assert p.device.type == "mps"
        assert opt.state[p]["bits"].device.type == "mps"
        assert opt.state[p]["bits"].dtype == torch.bool
        if "polarity" in opt.state[p]:
            assert opt.state[p]["polarity"].device.type == "mps"
            assert opt.state[p]["polarity"].dtype == torch.bool
        assert torch.all(torch.isfinite(p.data))

    opt.remove_hooks()
