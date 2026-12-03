"""Unit tests for strictly bit-independent pure-boolean-flip AP optimizer."""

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


@pytest.mark.parametrize("encoding", ["gray", "binary"])
@pytest.mark.parametrize("n_bits", [2, 4, 6, 8])
def test_bool_encode_decode_roundtrip_and_dtype(encoding: str, n_bits: int) -> None:
    scale = 0.05
    offset = 1 << (n_bits - 1)
    u = torch.arange(0, 1 << n_bits, dtype=torch.int64)
    q_expected = u - offset
    w = q_expected.to(torch.float32) * scale

    bits = encode_bool_bits(w, scale=scale, n_bits=n_bits, encoding=encoding)
    assert bits.dtype == torch.bool
    assert bits.shape == (1 << n_bits, n_bits)

    q_decoded = decode_bool_bits_int(bits, encoding=encoding)
    assert q_decoded.dtype == torch.int64
    assert torch.equal(q_decoded, q_expected)

    w_decoded = decode_bool_bits(bits, scale=scale, encoding=encoding, out_dtype=torch.float32)
    assert w_decoded.dtype == torch.float32
    assert torch.allclose(w_decoded, w, atol=1e-6)

    if encoding == "gray":
        hamming = (bits[1:] != bits[:-1]).sum(dim=-1)
        assert torch.all(hamming == 1)


def test_pure_bool_state_and_no_shadow_floats() -> None:
    torch.manual_seed(0)
    model = build_mlp(in_dim=12, hidden_dims=(16,), num_classes=4, activation="relu")
    opt = BoolFlipAPOptimizer(model, flip_prob=1.0, n_bits=6, encoding="gray", seed=7)

    for p in model.parameters():
        st = opt.state[p]
        assert set(st.keys()) == {"bits", "scale", "w_max", "n_bits"}
        assert st["bits"].dtype == torch.bool
        assert not any(
            isinstance(v, torch.Tensor) and k != "bits" for k, v in st.items()
        )

    x = torch.rand(8, 12)
    y = torch.randint(0, 4, (8,))
    for _ in range(3):
        logits = model(x)
        opt.step(logits=logits, target=y)

    for p in model.parameters():
        st = opt.state[p]
        assert set(st.keys()) == {"bits", "scale", "w_max", "n_bits"}
        assert st["bits"].dtype == torch.bool

    opt.remove_hooks()


@pytest.mark.parametrize("encoding", ["gray", "binary"])
@pytest.mark.parametrize("flip_rule", ["io_majority", "io_stochastic", "blind_toggle"])
def test_strict_bit_independence(encoding: str, flip_rule: str) -> None:
    n_bits = 6
    torch.manual_seed(11)
    model_a = build_mlp(in_dim=8, hidden_dims=(6,), num_classes=3, activation="relu")
    model_b = copy.deepcopy(model_a)

    opt_a = BoolFlipAPOptimizer(
        model_a, flip_prob=1.5, n_bits=n_bits, encoding=encoding, flip_rule=flip_rule, seed=19
    )
    opt_b = BoolFlipAPOptimizer(
        model_b, flip_prob=1.5, n_bits=n_bits, encoding=encoding, flip_rule=flip_rule, seed=19
    )

    w_a = opt_a.layers[0].weight
    w_b = opt_b.layers[0].weight

    err_l = torch.tensor(
        [
            [True, False, True, False, True, False],
            [False, True, True, False, False, True],
            [True, True, False, True, False, False],
            [False, False, True, True, True, True],
        ],
        dtype=torch.bool,
    )
    y_out_l = torch.tensor(
        [
            [False, True, False, True, False, True],
            [True, False, True, False, True, False],
            [False, False, True, True, False, True],
            [True, True, False, False, True, False],
        ],
        dtype=torch.bool,
    )
    x_active = torch.tensor(
        [
            [True, False, True, True, False, True, False, True],
            [False, True, True, False, True, False, True, True],
            [True, True, False, True, True, False, True, False],
            [True, False, False, True, False, True, True, True],
        ],
        dtype=torch.bool,
    )

    orig_bits = opt_a.state[w_a]["bits"].clone()
    for target_k in range(n_bits):
        opt_a.state[w_a]["bits"].copy_(orig_bits)
        bits_b = orig_bits.clone()
        # Invert every bit other than target_k in model_b
        other_mask = torch.arange(n_bits) != target_k
        bits_b[..., other_mask] = ~bits_b[..., other_mask]
        opt_b.state[w_b]["bits"].copy_(bits_b)

        gen_a = torch.Generator().manual_seed(999 + target_k)
        gen_b = torch.Generator().manual_seed(999 + target_k)
        opt_a._flip_param_bits(w_a, err_l, y_out_l, x_active, flip_prob=1.5, generator=gen_a)
        opt_b._flip_param_bits(w_b, err_l, y_out_l, x_active, flip_prob=1.5, generator=gen_b)

        assert torch.equal(
            opt_a.state[w_a]["bits"][..., target_k],
            opt_b.state[w_b]["bits"][..., target_k],
        )

    opt_a.remove_hooks()
    opt_b.remove_hooks()


def test_single_sample_io_majority_equals_io_stochastic_and_exact_truth_table() -> None:
    torch.manual_seed(23)
    model_maj = build_mlp(in_dim=4, hidden_dims=(), num_classes=4, activation="relu")
    model_sto = copy.deepcopy(model_maj)
    model_blind = copy.deepcopy(model_maj)

    opt_maj = BoolFlipAPOptimizer(
        model_maj, flip_prob=1.0, n_bits=4, encoding="gray", flip_rule="io_majority", seed=5
    )
    opt_sto = BoolFlipAPOptimizer(
        model_sto, flip_prob=1.0, n_bits=4, encoding="gray", flip_rule="io_stochastic", seed=5
    )
    opt_blind = BoolFlipAPOptimizer(
        model_blind, flip_prob=1.0, n_bits=4, encoding="gray", flip_rule="blind_toggle", seed=5
    )

    w_maj = opt_maj.layers[0].weight
    w_sto = opt_sto.layers[0].weight
    w_blind = opt_blind.layers[0].weight

    # Construct explicit bits: row 0..3 x col 0..3 x 4 bits (alternating False, True, False, True)
    init_bits = torch.zeros(4, 4, 4, dtype=torch.bool)
    init_bits[..., 1::2] = True
    for opt, w in ((opt_maj, w_maj), (opt_sto, w_sto), (opt_blind, w_blind)):
        opt.state[w]["bits"].copy_(init_bits)

    # Single sample:
    # row 0: err=False, y_out=False
    # row 1: err=False, y_out=True
    # row 2: err=True,  y_out=False (wants 0 -> 1)
    # row 3: err=True,  y_out=True  (wants 1 -> 0)
    # col 0,2: x_active=True; col 1,3: x_active=False
    err_l = torch.tensor([[False, False, True, True]], dtype=torch.bool)
    y_out_l = torch.tensor([[False, True, False, True]], dtype=torch.bool)
    x_active = torch.tensor([[True, False, True, False]], dtype=torch.bool)

    opt_maj._flip_param_bits(
        w_maj, err_l, y_out_l, x_active, flip_prob=1.0, generator=torch.Generator().manual_seed(1)
    )
    opt_sto._flip_param_bits(
        w_sto, err_l, y_out_l, x_active, flip_prob=1.0, generator=torch.Generator().manual_seed(1)
    )
    opt_blind._flip_param_bits(
        w_blind, err_l, y_out_l, x_active, flip_prob=1.0, generator=torch.Generator().manual_seed(1)
    )

    b_maj = opt_maj.state[w_maj]["bits"]
    b_sto = opt_sto.state[w_sto]["bits"]
    b_blind = opt_blind.state[w_blind]["bits"]

    # At batch_size=1, io_majority and io_stochastic are bitwise identical
    assert torch.equal(b_maj, b_sto)

    # err=False (rows 0, 1): ZERO flips
    assert torch.equal(b_maj[:2], init_bits[:2])
    assert torch.equal(b_blind[:2], init_bits[:2])

    # x_active=False (cols 1, 3): ZERO weight flips
    assert torch.equal(b_maj[:, [1, 3]], init_bits[:, [1, 3]])
    assert torch.equal(b_blind[:, [1, 3]], init_bits[:, [1, 3]])

    # Row 2, active cols (0, 2): err=True, y_out=False -> ONLY g==False flips to True
    assert torch.all(b_maj[2, [0, 2], :] == torch.tensor([True, True, True, True]))

    # Row 3, active cols (0, 2): err=True, y_out=True -> ONLY g==True flips to False
    assert torch.all(b_maj[3, [0, 2], :] == torch.tensor([False, False, False, False]))

    # blind_toggle flips BOTH 0->1 and 1->0 on rows 2 & 3, active cols (0, 2)
    assert torch.equal(b_blind[2:, [0, 2], :], ~init_bits[2:, [0, 2], :])

    opt_maj.remove_hooks()
    opt_sto.remove_hooks()
    opt_blind.remove_hooks()


@pytest.mark.parametrize("hidden_io", ["local", "routed"])
@pytest.mark.parametrize("flip_rule", ["io_majority", "io_stochastic", "blind_toggle"])
def test_zero_bp_and_layer_order_invariance(hidden_io: str, flip_rule: str) -> None:
    torch.manual_seed(123)
    model_fwd = build_mlp(in_dim=16, hidden_dims=(20, 20), num_classes=4, activation="relu")
    model_rev = copy.deepcopy(model_fwd)

    opt_fwd = BoolFlipAPOptimizer(
        model_fwd,
        flip_prob=1.0,
        n_bits=6,
        encoding="gray",
        flip_rule=flip_rule,
        hidden_io=hidden_io,
        seed=7,
    )
    opt_rev = BoolFlipAPOptimizer(
        model_rev,
        flip_prob=1.0,
        n_bits=6,
        encoding="gray",
        flip_rule=flip_rule,
        hidden_io=hidden_io,
        seed=7,
    )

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
        assert torch.equal(opt_fwd.state[p_f]["bits"], opt_rev.state[p_r]["bits"])

    opt_fwd.remove_hooks()
    opt_rev.remove_hooks()


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
@pytest.mark.parametrize("n_bits", [4, 8])
def test_mps_bool_ap_compatibility(n_bits: int) -> None:
    torch.manual_seed(0)
    dev = torch.device("mps")
    model = build_mlp(in_dim=16, hidden_dims=(20, 20), num_classes=4, activation="relu").to(dev)
    opt = BoolFlipAPOptimizer(
        model, flip_prob=1.0, n_bits=n_bits, encoding="gray", flip_rule="io_majority", seed=0
    )

    x = torch.rand(8, 16, device=dev)
    y = torch.randint(0, 4, (8,), device=dev)
    for _ in range(3):
        logits = model(x)
        opt.step(logits=logits, target=y)

    for p in model.parameters():
        assert p.device.type == "mps"
        assert opt.state[p]["bits"].device.type == "mps"
        assert opt.state[p]["bits"].dtype == torch.bool
        assert torch.all(torch.isfinite(p.data))

    assert opt.last_step_total_bits > 0
    assert 0 <= opt.last_step_flips <= opt.last_step_total_bits
    assert 0.0 <= opt.last_flip_rate <= 1.0

    opt.remove_hooks()


@pytest.mark.parametrize("encoding", ["gray", "binary"])
@pytest.mark.parametrize("n_bits", [1, 2, 4, 6, 8, 16, 24])
def test_fast_decode_bool_bits_matches_int64_reference(encoding: str, n_bits: int) -> None:
    torch.manual_seed(77 + n_bits)
    scale = 0.03125
    bits = torch.randint(0, 2, (13, 17, n_bits), dtype=torch.bool)
    ref = decode_bool_bits_int(bits, encoding=encoding).to(torch.float32) * scale
    fast = decode_bool_bits(bits, scale=scale, encoding=encoding, out_dtype=torch.float32)
    assert fast.dtype == torch.float32
    assert torch.allclose(fast, ref, atol=1e-7)

    if torch.backends.mps.is_available():
        fast_mps = decode_bool_bits(
            bits.to("mps"), scale=scale, encoding=encoding, out_dtype=torch.float32
        ).cpu()
        assert torch.allclose(fast_mps, ref, atol=1e-7)
