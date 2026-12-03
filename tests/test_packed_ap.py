"""Unit tests for bit-packed (uint8 / uint16 / uint32) pure-boolean AP optimizers."""

from __future__ import annotations

import copy

import pytest
import torch

from gray_ap import (
    BoolFlipAPOptimizer,
    PackedBoolAPOptimizer,
    build_mlp,
    decode_bool_bits,
    decode_bool_bits_int,
    decode_packed_bits,
    decode_packed_bits_int,
    encode_bool_bits,
    encode_packed_bits,
    pack_bool_bits,
    resolve_pack_dtype,
    unpack_bool_bits,
)

from gray_ap.packed_ap import (
    DEFAULT_REDUNDANT_WEIGHTS_16,
    DEFAULT_REDUNDANT_WEIGHTS_32,
)
from gray_ap.bool_ap import DEFAULT_REDUNDANT_WEIGHTS

DTYPE_CONFIGS = [
    (torch.uint8, 8),
    (torch.uint8, 4),
    (torch.uint16, 16),
    (torch.uint16, 8),
    (torch.uint32, 32),
    (torch.uint32, 16),
    (torch.uint32, 8),
]


@pytest.mark.parametrize(("pack_dtype", "n_bits"), DTYPE_CONFIGS)
@pytest.mark.parametrize("encoding", ["popcount", "redundant", "binary", "gray"])
def test_codec_parity_with_bool_bits_cpu_and_mps(
    pack_dtype: torch.dtype, n_bits: int, encoding: str
) -> None:
    if encoding == "redundant":
        if n_bits == 4:
            bit_weights = (2, 2, 1, 1)
        elif n_bits == 8:
            bit_weights = DEFAULT_REDUNDANT_WEIGHTS
        elif n_bits == 16:
            bit_weights = DEFAULT_REDUNDANT_WEIGHTS_16
        elif n_bits == 32:
            bit_weights = DEFAULT_REDUNDANT_WEIGHTS_32
        else:
            bit_weights = None
    else:
        bit_weights = None

    scale = 0.05
    torch.manual_seed(123)
    w = torch.randn(17, 19, dtype=torch.float32) * 0.4

    bits_ref = encode_bool_bits(w, scale=scale, n_bits=n_bits, encoding=encoding, bit_weights=bit_weights)
    packed = encode_packed_bits(
        w,
        scale=scale,
        n_bits=n_bits,
        encoding=encoding,
        pack_dtype=pack_dtype,
        bit_weights=(2, 2, 1, 1) if (encoding == "redundant" and n_bits == 4) else None,
    )
    assert packed.dtype == pack_dtype
    assert packed.shape == w.shape

    bits_roundtrip = unpack_bool_bits(packed, n_bits=n_bits)
    assert bits_roundtrip.dtype == torch.bool
    assert torch.equal(bits_roundtrip, bits_ref)
    assert torch.equal(pack_bool_bits(bits_ref, pack_dtype=pack_dtype), packed)

    # Unused upper bits must be strictly zero
    word_bits = {torch.uint8: 8, torch.uint16: 16, torch.uint32: 32}[pack_dtype]
    if n_bits < word_bits:
        assert torch.all((packed.to(torch.int64) >> n_bits) == 0)

    q_ref = decode_bool_bits_int(bits_ref, encoding=encoding, bit_weights=bit_weights)
    q_packed = decode_packed_bits_int(
        packed, n_bits=n_bits, encoding=encoding, bit_weights=bit_weights
    )
    assert q_packed.dtype == torch.int64
    assert torch.equal(q_packed, q_ref)

    f_ref = decode_bool_bits(
        bits_ref, scale=scale, encoding=encoding, out_dtype=torch.float32, bit_weights=bit_weights
    )
    f_packed = decode_packed_bits(
        packed,
        scale=scale,
        n_bits=n_bits,
        encoding=encoding,
        out_dtype=torch.float32,
        bit_weights=bit_weights,
    )
    assert f_packed.dtype == torch.float32
    assert torch.allclose(f_packed, f_ref, rtol=1e-6, atol=1e-6)

    if torch.backends.mps.is_available():
        packed_mps = packed.to("mps")
        bits_mps = unpack_bool_bits(packed_mps, n_bits=n_bits).cpu()
        assert torch.equal(bits_mps, bits_ref)

        q_mps = decode_packed_bits_int(
            packed_mps, n_bits=n_bits, encoding=encoding, bit_weights=bit_weights
        ).cpu()
        assert torch.equal(q_mps, q_ref)

        f_mps = decode_packed_bits(
            packed_mps,
            scale=scale,
            n_bits=n_bits,
            encoding=encoding,
            out_dtype=torch.float32,
            bit_weights=bit_weights,
        ).cpu()
        assert torch.allclose(f_mps, f_ref, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("pack_dtype", [torch.uint8, torch.uint16, torch.uint32])
def test_boundary_unsigned_bit_patterns_cpu_and_mps(pack_dtype: torch.dtype) -> None:
    word_bits = {torch.uint8: 8, torch.uint16: 16, torch.uint32: 32}[pack_dtype]
    max_u = (1 << word_bits) - 1
    half_u = 1 << (word_bits - 1)
    vals_u = [0, 1, 2, 3, half_u - 1, half_u, half_u + 1, max_u - 1, max_u, 0xA5A5A5A5 & max_u]
    if pack_dtype == torch.uint32:
        packed_cpu = torch.tensor(
            [v - (1 << 32) if (v >> 31) else v for v in vals_u], dtype=torch.int32
        ).view(torch.uint32)
    else:
        packed_cpu = torch.tensor(vals_u, dtype=pack_dtype)

    bits_cpu = unpack_bool_bits(packed_cpu, n_bits=word_bits)
    assert torch.equal(pack_bool_bits(bits_cpu, pack_dtype=pack_dtype), packed_cpu)

    devices = [torch.device("cpu")]
    if torch.backends.mps.is_available():
        devices.append(torch.device("mps"))

    red_weights = {
        8: DEFAULT_REDUNDANT_WEIGHTS,
        16: DEFAULT_REDUNDANT_WEIGHTS_16,
        32: DEFAULT_REDUNDANT_WEIGHTS_32,
    }[word_bits]

    for dev in devices:
        p = packed_cpu.to(dev)
        b = bits_cpu.to(dev)
        for enc in ("popcount", "redundant", "binary", "gray"):
            bw = red_weights if enc == "redundant" else None
            q_ref = decode_bool_bits_int(b, encoding=enc, bit_weights=bw)
            q_got = decode_packed_bits_int(p, n_bits=word_bits, encoding=enc)
            assert torch.equal(q_got.cpu(), q_ref.cpu()), f"mismatch {pack_dtype} {enc} {dev}"

            f_ref = decode_bool_bits(b, scale=0.01, encoding=enc, out_dtype=torch.float32, bit_weights=bw)
            f_got = decode_packed_bits(
                p, scale=0.01, n_bits=word_bits, encoding=enc, out_dtype=torch.float32
            )
            assert torch.allclose(f_got.cpu(), f_ref.cpu(), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(
    ("pack_dtype", "expected_bpw"),
    [(torch.uint8, 1), (torch.uint16, 2), (torch.uint32, 4)],
)
def test_state_dtype_shape_and_8x_memory_reduction(
    pack_dtype: torch.dtype, expected_bpw: int
) -> None:
    n_bits = expected_bpw * 8
    m_packed = build_mlp(in_dim=32, hidden_dims=(24, 16), num_classes=4, activation="relu")
    m_bool = copy.deepcopy(m_packed)

    opt_p = PackedBoolAPOptimizer(m_packed, pack_dtype=pack_dtype, n_bits=n_bits, encoding="popcount")
    opt_b = BoolFlipAPOptimizer(m_bool, n_bits=n_bits, encoding="popcount")

    total_params = sum(p.numel() for p in m_packed.parameters())
    assert opt_p.state_memory_bytes() == total_params * expected_bpw

    bool_bytes = sum(opt_b.state[p]["bits"].numel() * opt_b.state[p]["bits"].element_size() for p in m_bool.parameters())
    assert opt_p.state_memory_bytes() * 8 == bool_bytes

    for p in m_packed.parameters():
        st = opt_p.state[p]
        assert st["packed"].dtype == pack_dtype
        assert st["packed"].shape == p.shape
        assert not p.requires_grad
        assert p.grad is None

    opt_p.remove_hooks()
    opt_b.remove_hooks()


@pytest.mark.parametrize("pack_dtype", [torch.uint8, torch.uint16, torch.uint32])
@pytest.mark.parametrize("flip_sampling", ["sparse_1bit", "exact_dyadic"])
@pytest.mark.parametrize("flip_rule", ["io_majority", "io_stochastic"])
def test_directional_truth_table_and_parity_wire(
    pack_dtype: torch.dtype, flip_sampling: str, flip_rule: str
) -> None:
    n_bits = {torch.uint8: 8, torch.uint16: 16, torch.uint32: 32}[pack_dtype]
    devices = [torch.device("cpu")]
    if torch.backends.mps.is_available():
        devices.append(torch.device("mps"))

    for dev in devices:
        for encoding, use_wire, br_mode in [
            ("popcount", False, "uniform"),
            ("redundant", False, "inv_weight"),
            ("gray", True, "uniform"),
        ]:
            model = build_mlp(in_dim=4, hidden_dims=(), num_classes=2, activation="relu").to(dev)
            opt = PackedBoolAPOptimizer(
                model,
                pack_dtype=pack_dtype,
                n_bits=n_bits,
                encoding=encoding,
                flip_rule=flip_rule,
                flip_sampling=flip_sampling,
                bit_rate_mode=br_mode,
                use_parity_wire=use_wire,
                flip_prob=1.0,
                seed=7,
            )
            w = opt.layers[0].weight
            # Initialize weights strictly inside non-saturated interior range around 0
            q_init_vals = torch.zeros_like(w)
            opt.state[w]["packed"].copy_(
                encode_packed_bits(
                    q_init_vals,
                    scale=opt.state[w]["scale"],
                    n_bits=n_bits,
                    encoding=encoding,
                    pack_dtype=pack_dtype,
                )
            )
            q_before = decode_packed_bits_int(
                opt.state[w]["packed"], n_bits=n_bits, encoding=encoding
            )
            p_before = opt.state[w]["packed"].clone()

            # Row 0 wants UP (err=True, y_out=False); Row 1 wants DOWN (err=True, y_out=True)
            # Active inputs only cols 0 and 1; cols 2 and 3 inactive
            err_l = torch.tensor([[True, True]], device=dev)
            y_out_l = torch.tensor([[False, True]], device=dev)
            x_active = torch.tensor([[True, True, False, False]], device=dev)

            flips_t, total_bits = opt._flip_param_bits(
                w, err_l, y_out_l, x_active, flip_prob=0.8 if flip_sampling == "exact_dyadic" else 0.1
            )
            assert total_bits == w.numel() * n_bits
            p_after = opt.state[w]["packed"]
            q_after = decode_packed_bits_int(p_after, n_bits=n_bits, encoding=encoding)

            # Actual Hamming distance must match reported flip count exactly
            diff_u = p_before.view(opt.signed_dtype) ^ p_after.view(opt.signed_dtype)
            hamming_ref = int(unpack_bool_bits(diff_u.view(pack_dtype), n_bits).sum().item())
            assert int(flips_t.item()) == hamming_ref

            # Inactive inputs (cols 2, 3) never flip
            assert torch.equal(p_after[:, 2:], p_before[:, 2:])

            if encoding in ("popcount", "redundant"):
                assert torch.all(q_after[0, :2] >= q_before[0, :2])
                assert torch.all(q_after[1, :2] <= q_before[1, :2])
            elif flip_sampling == "sparse_1bit":
                # Single-bit Gray flip with 1-bit parity wire moves integer weight strictly in requested direction
                assert torch.all(q_after[0, :2] >= q_before[0, :2])
                assert torch.all(q_after[1, :2] <= q_before[1, :2])

            opt.remove_hooks()


@pytest.mark.parametrize(("pack_dtype", "n_bits"), [(torch.uint8, 5), (torch.uint16, 10), (torch.uint32, 20)])
@pytest.mark.parametrize("flip_sampling", ["sparse_1bit", "exact_dyadic"])
def test_unused_upper_bits_stay_zero_for_subword_widths(
    pack_dtype: torch.dtype, n_bits: int, flip_sampling: str
) -> None:
    model = build_mlp(in_dim=8, hidden_dims=(8,), num_classes=3, activation="relu")
    opt = PackedBoolAPOptimizer(
        model,
        pack_dtype=pack_dtype,
        n_bits=n_bits,
        encoding="popcount",
        flip_sampling=flip_sampling,
        flip_prob=0.25 if flip_sampling == "sparse_1bit" else 1.0,
        seed=5,
    )
    x = torch.rand(16, 8)
    y = torch.randint(0, 3, (16,))
    for _ in range(5):
        logits = model(x)
        opt.step(logits=logits, target=y)
    for p in model.parameters():
        packed = opt.state[p]["packed"]
        assert torch.all((packed.to(torch.int64) >> n_bits) == 0)
    opt.remove_hooks()


def test_dyadic_and_sparse_sampling_statistics_match_target_probs() -> None:
    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    n = 60_000

    # 1. Exact dyadic uniform on uint16 (all 16 bits should match p_base)
    model_u = build_mlp(in_dim=n, hidden_dims=(), num_classes=1).to(device)
    opt_u = PackedBoolAPOptimizer(
        model_u,
        pack_dtype=torch.uint16,
        n_bits=16,
        encoding="popcount",
        flip_sampling="exact_dyadic",
        dyadic_bits=10,
        seed=11,
    )
    p_base = torch.full((n,), 0.37, device=device, dtype=torch.float32)
    m_u = opt_u._sample_candidate_mask(p_base, (n,), device, opt_u._param_rngs[opt_u.layers[0].weight])
    bits_u = unpack_bool_bits(m_u.view(torch.uint16), 16).to(torch.float32).mean(dim=0)
    assert torch.allclose(bits_u.cpu(), torch.full((16,), 0.37), atol=0.015)
    opt_u.remove_hooks()

    # 2. Exact dyadic exp (with saturation p_base=1.5 > 1.0 on LSB) on uint32 (check top 8 LSB rates)
    model_e = build_mlp(in_dim=n, hidden_dims=(), num_classes=1).to(device)
    opt_e = PackedBoolAPOptimizer(
        model_e,
        pack_dtype=torch.uint32,
        n_bits=32,
        encoding="binary",
        bit_rate_mode="exp",
        flip_sampling="exact_dyadic",
        dyadic_bits=10,
        seed=22,
    )
    p_exp = torch.full((n,), 1.5, device=device, dtype=torch.float32)
    m_e = opt_e._sample_candidate_mask(p_exp, (n,), device, opt_e._param_rngs[opt_e.layers[0].weight])
    # In unpack_bool_bits, index 31 - j corresponds to bit shift j (rate = 2^-j)
    mean_bits = unpack_bool_bits(m_e.view(torch.uint32), 32).to(torch.float32).mean(dim=0).cpu()
    for j in range(10):
        expected = min(1.5 * (2.0 ** (-j)), 1.0)
        got = float(mean_bits[31 - j].item())
        assert abs(got - expected) < 0.012, f"shift {j}: got {got}, expected {expected}"
    opt_e.remove_hooks()

    # 3. Exact dyadic inv_weight on uint8 (weights 4,4,2,2,1,1,1,1 -> rates 0.25,0.25,0.5,0.5,1,1,1,1)
    model_i = build_mlp(in_dim=n, hidden_dims=(), num_classes=1).to(device)
    opt_i = PackedBoolAPOptimizer(
        model_i,
        pack_dtype=torch.uint8,
        n_bits=8,
        encoding="redundant",
        bit_rate_mode="inv_weight",
        flip_sampling="exact_dyadic",
        dyadic_bits=10,
        seed=33,
    )
    p_inv = torch.full((n,), 0.4, device=device, dtype=torch.float32)
    m_i = opt_i._sample_candidate_mask(p_inv, (n,), device, opt_i._param_rngs[opt_i.layers[0].weight])
    mean_i = unpack_bool_bits(m_i.view(torch.uint8), 8).to(torch.float32).mean(dim=0).cpu()
    expected_i = torch.tensor([0.1, 0.1, 0.2, 0.2, 0.4, 0.4, 0.4, 0.4])
    assert torch.allclose(mean_i, expected_i, atol=0.012)
    opt_i.remove_hooks()

    # 4. sparse_1bit exp preserves relative rate ratios in sparse regime
    model_s = build_mlp(in_dim=n, hidden_dims=(), num_classes=1).to(device)
    opt_s = PackedBoolAPOptimizer(
        model_s,
        pack_dtype=torch.uint32,
        n_bits=32,
        encoding="binary",
        bit_rate_mode="exp",
        flip_sampling="sparse_1bit",
        seed=44,
    )
    p_sp = torch.full((n,), 0.2, device=device, dtype=torch.float32)
    m_s = opt_s._sample_candidate_mask(p_sp, (n,), device, opt_s._param_rngs[opt_s.layers[0].weight])
    mean_s = unpack_bool_bits(m_s.view(torch.uint32), 32).to(torch.float32).mean(dim=0).cpu()
    for j in range(5):
        expected = 0.2 * (2.0 ** (-j))
        got = float(mean_s[31 - j].item())
        assert abs(got - expected) < 0.008
    opt_s.remove_hooks()


@pytest.mark.parametrize("pack_dtype", [torch.uint8, torch.uint16, torch.uint32])
@pytest.mark.parametrize("flip_sampling", ["sparse_1bit", "exact_dyadic"])
def test_layer_order_invariance_and_zero_bp(
    pack_dtype: torch.dtype, flip_sampling: str
) -> None:
    torch.manual_seed(99)
    n_bits = {torch.uint8: 8, torch.uint16: 16, torch.uint32: 32}[pack_dtype]
    m1 = build_mlp(in_dim=12, hidden_dims=(16, 12), num_classes=4, activation="relu")
    m2 = copy.deepcopy(m1)

    opt1 = PackedBoolAPOptimizer(
        m1,
        pack_dtype=pack_dtype,
        n_bits=n_bits,
        encoding="popcount",
        flip_sampling=flip_sampling,
        flip_prob=0.25,
        seed=12,
    )
    opt2 = PackedBoolAPOptimizer(
        m2,
        pack_dtype=pack_dtype,
        n_bits=n_bits,
        encoding="popcount",
        flip_sampling=flip_sampling,
        flip_prob=0.25,
        seed=12,
    )

    x = torch.rand(10, 12)
    y = torch.randint(0, 4, (10,))
    for _ in range(4):
        out1 = m1(x)
        opt1.step(logits=out1, target=y, reverse_layer_order=False)
        out2 = m2(x)
        opt2.step(logits=out2, target=y, reverse_layer_order=True)

        assert opt1.last_step_flips == opt2.last_step_flips
        for p1, p2 in zip(m1.parameters(), m2.parameters(), strict=True):
            assert torch.equal(opt1.state[p1]["packed"], opt2.state[p2]["packed"])
            assert torch.equal(p1.data, p2.data)
            assert not p1.requires_grad
            assert p1.grad is None

    opt1.remove_hooks()
    opt2.remove_hooks()


@pytest.mark.parametrize("pack_dtype", [torch.uint8, torch.uint16, torch.uint32])
def test_toy_classification_convergence_cpu_and_mps(pack_dtype: torch.dtype) -> None:
    n_bits = {torch.uint8: 8, torch.uint16: 16, torch.uint32: 32}[pack_dtype]
    devices = [torch.device("cpu")]
    if torch.backends.mps.is_available():
        devices.append(torch.device("mps"))

    for dev in devices:
        torch.manual_seed(0)
        x = torch.cat(
            [
                torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 16),
                torch.tensor([[0.0, 1.0, 0.0, 0.0]] * 16),
                torch.tensor([[0.0, 0.0, 1.0, 0.0]] * 16),
                torch.tensor([[0.0, 0.0, 0.0, 1.0]] * 16),
            ],
            dim=0,
        ).to(dev)
        y = torch.repeat_interleave(torch.arange(4), 16).to(dev)

        model = build_mlp(in_dim=4, hidden_dims=(16,), num_classes=4, activation="relu").to(dev)
        opt = PackedBoolAPOptimizer(
            model,
            pack_dtype=pack_dtype,
            n_bits=n_bits,
            encoding="popcount",
            flip_sampling="sparse_1bit",
            flip_prob=0.5,
            seed=42,
        )
        for _ in range(40):
            logits = model(x)
            opt.step(logits=logits, target=y)

        with torch.no_grad():
            acc = float((model(x).argmax(dim=-1) == y).to(torch.float32).mean().item())
        assert acc >= 0.90, f"Toy convergence failed for {pack_dtype} on {dev}: acc={acc}"
        opt.remove_hooks()


def test_resolve_pack_dtype_defaults_and_validation() -> None:
    assert resolve_pack_dtype(None, None) == (torch.uint8, 8)
    assert resolve_pack_dtype("uint16", None) == (torch.uint16, 16)
    assert resolve_pack_dtype("torch.uint32", 24) == (torch.uint32, 24)
    assert resolve_pack_dtype(None, 12) == (torch.uint16, 12)
    assert resolve_pack_dtype(None, 20) == (torch.uint32, 20)

    with pytest.raises(ValueError, match="n_bits"):
        resolve_pack_dtype(torch.uint8, 9)
    with pytest.raises(ValueError, match="pack_dtype"):
        resolve_pack_dtype(torch.int32, 8)


@pytest.mark.parametrize(("pack_dtype", "n_bits"), [(torch.uint8, 8), (torch.uint16, 16), (torch.uint32, 32)])
@pytest.mark.parametrize("out_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("encoding", ["popcount", "redundant", "binary", "gray"])
def test_decode_packed_bits_fp16_bf16_parity_cpu_and_mps(
    pack_dtype: torch.dtype, n_bits: int, out_dtype: torch.dtype, encoding: str
) -> None:
    torch.manual_seed(7)
    scale = 0.01 if n_bits <= 16 else 1e-9
    w = torch.randn(13, 17, dtype=torch.float32) * 0.2
    packed = encode_packed_bits(w, scale=scale, n_bits=n_bits, encoding=encoding, pack_dtype=pack_dtype)
    q_int = decode_packed_bits_int(packed, n_bits=n_bits, encoding=encoding)
    ref = (q_int.to(torch.float32) * scale).to(out_dtype)

    devices = [torch.device("cpu")]
    if torch.backends.mps.is_available():
        devices.append(torch.device("mps"))

    for dev in devices:
        got = decode_packed_bits(
            packed.to(dev), scale=scale, n_bits=n_bits, encoding=encoding, out_dtype=out_dtype
        ).cpu()
        assert got.dtype == out_dtype
        assert torch.all(torch.isfinite(got))
        assert torch.allclose(got.float(), ref.float(), rtol=2e-2, atol=1e-3)


@pytest.mark.parametrize("pack_dtype", [torch.uint8, torch.uint16, torch.uint32])
@pytest.mark.parametrize("compute_dtype", [torch.float16, torch.bfloat16])
def test_packed_optimizer_fp16_bf16_compute_cpu_and_mps(
    pack_dtype: torch.dtype, compute_dtype: torch.dtype
) -> None:
    n_bits = {torch.uint8: 8, torch.uint16: 16, torch.uint32: 32}[pack_dtype]
    devices = [torch.device("cpu")]
    if torch.backends.mps.is_available():
        devices.append(torch.device("mps"))

    for dev in devices:
        torch.manual_seed(0)
        x = torch.cat(
            [
                torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 16),
                torch.tensor([[0.0, 1.0, 0.0, 0.0]] * 16),
                torch.tensor([[0.0, 0.0, 1.0, 0.0]] * 16),
                torch.tensor([[0.0, 0.0, 0.0, 1.0]] * 16),
            ],
            dim=0,
        ).to(device=dev, dtype=compute_dtype)
        y = torch.repeat_interleave(torch.arange(4), 16).to(dev)

        m1 = build_mlp(4, (16,), 4, activation="relu").to(device=dev, dtype=compute_dtype)
        m2 = copy.deepcopy(m1)
        fp = {8: 0.5, 16: 0.25, 32: 0.12}[n_bits]
        opt1 = PackedBoolAPOptimizer(
            m1, pack_dtype=pack_dtype, n_bits=n_bits, encoding="popcount", flip_prob=fp, seed=42
        )
        opt2 = PackedBoolAPOptimizer(
            m2, pack_dtype=pack_dtype, n_bits=n_bits, encoding="popcount", flip_prob=fp, seed=42
        )
        for _ in range(40):
            opt1.step(logits=m1(x), target=y, reverse_layer_order=False)
            opt2.step(logits=m2(x), target=y, reverse_layer_order=True)

        for p1, p2 in zip(m1.parameters(), m2.parameters(), strict=True):
            assert p1.dtype == compute_dtype
            assert torch.all(torch.isfinite(p1))
            assert torch.equal(opt1.state[p1]["packed"], opt2.state[p2]["packed"])
            assert opt1.state[p1]["packed"].dtype == pack_dtype

        with torch.no_grad():
            acc = float((m1(x).argmax(dim=-1) == y).to(torch.float32).mean().item())
        assert acc >= 0.90, f"fp16/bf16 packed convergence failed for {pack_dtype}/{compute_dtype} on {dev}: {acc}"
        opt1.remove_hooks()
        opt2.remove_hooks()

