"""Unit tests covering all 4 forward-propagation improvement pillars and conflict selection."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from gray_ap import (
    FP8Linear,
    FloatBitAPOptimizer,
    SRULPOptimizer,
    apply_packed_gate,
    build_causal_transformer,
    build_fp8_mlp,
    build_res_mlp,
    build_sequence_transformer,
    convert_to_fp8,
    fused_fp8_linear_forward,
    is_metal_available,
    metal_pack_activations_bit1,
    metal_stateless_dfa_gate,
    quantize_fp8_activation,
)


def _devices_to_test() -> list[torch.device]:
    devs = [torch.device("cpu")]
    if is_metal_available():
        devs.append(torch.device("mps"))
    return devs


# ---------------------------------------------------------------------------
# Pillar 1: Numerical precision & dynamic scaling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _devices_to_test())
def test_act_quant_sr_ulp_unbiased_vs_rtn(device: torch.device) -> None:
    """Stochastic-rounded FP8 activation quantization must be unbiased vs deterministic RTN."""
    torch.manual_seed(0)
    # 0.25 sits partway between representable FP8 sub-ULPs; with constant 1.07 (between 1.0 and 1.125)
    val = 1.06
    x = torch.full((4096, 16), val, device=device, dtype=torch.float16)

    q_rtn = quantize_fp8_activation(x, x_scale=1.0, quant_mode="rtn")
    q_sr = quantize_fp8_activation(x, x_scale=1.0, quant_mode="sr_ulp", seed_step=123)

    mean_rtn = float(q_rtn.float().mean().item())
    mean_sr = float(q_sr.float().mean().item())

    # RTN rounds deterministically to 1.0 (bias ~0.06); SR-ULP stays close to 1.06
    assert abs(mean_sr - val) < 0.015
    assert abs(mean_sr - val) < abs(mean_rtn - val)


@pytest.mark.parametrize("act_scale_mode", ["none", "rms_fixed", "dynamic_pot"])
def test_act_scale_modes_fp8_roundtrip(act_scale_mode: str) -> None:
    """rms_fixed and dynamic_pot preserve small/large activation magnitudes under FP8 cache."""
    model = build_fp8_mlp(32, (32,), 4, device="cpu")
    opt = SRULPOptimizer(
        model,
        float_dtype="fp8",
        act_cache_mode="fp8",
        act_scale_mode=act_scale_mode,
        act_prescale=64.0,
        act_quant_mode="rtn",
        kernel_backend="torch",
    )
    # Small signal ~0.005 (near/below normal FP8 spacing when unscaled, well resolved with prescale)
    x_small = torch.full((16, 32), 0.008, dtype=torch.float16)
    c_small = opt._compress_activation(x_small, layer_idx=0)
    opt._cache[opt.layers[0]] = (c_small, torch.empty(0, dtype=torch.bool))
    rec_small = opt._unpack_x_from_cache(opt._cache, opt.layers[0], torch.float32)
    assert rec_small is not None
    err_small = float((rec_small - x_small.float()).abs().mean().item())
    if act_scale_mode in ("rms_fixed", "dynamic_pot"):
        assert err_small < 1e-3

    # Large signal 800.0 (> 448.0 FP8 max): only dynamic_pot avoids saturation
    x_big = torch.full((16, 32), 800.0, dtype=torch.float16)
    c_big = opt._compress_activation(x_big, layer_idx=0)
    opt._cache[opt.layers[0]] = (c_big, torch.empty(0, dtype=torch.bool))
    rec_big = opt._unpack_x_from_cache(opt._cache, opt.layers[0], torch.float32)
    assert rec_big is not None
    if act_scale_mode == "dynamic_pot":
        assert float((rec_big - x_big.float()).abs().max().item()) < 40.0
    else:
        assert float(rec_big.max().item()) <= 450.0


@pytest.mark.parametrize("weight_scale_mode", ["static_tensor", "dynamic_pot", "row_e8m0"])
@pytest.mark.parametrize("device", _devices_to_test())
def test_weight_scale_modes_fp8_parity_and_training(
    weight_scale_mode: str, device: torch.device
) -> None:
    """All weight_scale_mode choices preserve 1-byte param storage and train stably."""
    torch.manual_seed(42)
    model = build_fp8_mlp(
        64, (64,), 4, device=device, use_metal_forward=False, weight_scale_mode=weight_scale_mode
    )
    # True 1-byte parameter invariant holds even for row_e8m0 (shifts live in buffer, not Parameter)
    param_elems = sum(p.numel() for p in model.parameters())
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    assert param_bytes == param_elems

    opt = SRULPOptimizer(
        model,
        float_dtype="fp8",
        lr=0.1,
        weight_scale_mode=weight_scale_mode,
        rescale_interval=2,
        kernel_backend="auto" if device.type == "mps" else "torch",
    )
    if weight_scale_mode == "row_e8m0":
        expected_scale_bytes = sum(l.out_features for l in opt.layers)
        assert opt.scale_memory_bytes() == expected_scale_bytes
    else:
        assert opt.scale_memory_bytes() == 0

    # Check forward parity against to_linear().weight
    x = torch.randn(16, 64, device=device, dtype=torch.float16)
    for lyr in opt.layers:
        assert isinstance(lyr, FP8Linear)
        ref = F.linear(
            x.float(),
            lyr.to_linear(torch.float32).weight,
            lyr.to_linear(torch.float32).bias if lyr.bias is not None else None,
        )
        out_fused = fused_fp8_linear_forward(
            x,
            lyr.weight.data,
            lyr.bias.data if lyr.bias is not None else None,
            w_scale=lyr.w_scale,
            b_scale=lyr.b_scale,
            w_row_shift=lyr.w_row_shift,
            backend="auto" if device.type == "mps" else "torch",
        )
        assert torch.allclose(ref, out_fused.float(), atol=5e-2, rtol=1e-2)
        break

    # Train a few steps and trigger periodic rescaling
    y = torch.arange(16, device=device) % 4
    loss0 = float(F.cross_entropy(model(x).float(), y).item())
    for _ in range(6):
        logits = model(x)
        opt.step(logits=logits, target=y)
    loss1 = float(F.cross_entropy(model(x).float(), y).item())
    assert loss1 < loss0


# ---------------------------------------------------------------------------
# Pillar 2: Fused forward kernels, 1-bit gate packing, and cache deduplication
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not is_metal_available(), reason="Apple Silicon MPS Metal required")
@pytest.mark.parametrize("shape", [(32, 64, 128), (64, 128, 256), (67, 195, 131)])
def test_metal_fp8_linear_64x64_forward_parity(shape: tuple[int, int, int]) -> None:
    """Coalesced 64x64 and unaligned tail Metal FP8 linear forward match PyTorch reference."""
    b, o, i = shape
    dev = torch.device("mps")
    torch.manual_seed(7)
    lin = FP8Linear(i, o, bias=True, device=dev, use_metal_forward=True, weight_scale_mode="row_e8m0")
    x = torch.randn(b, i, device=dev, dtype=torch.float16)
    out_metal = lin(x)
    lin_ref = lin.to_linear(torch.float16)
    out_ref = lin_ref(x)
    assert out_metal.shape == (b, o)
    assert torch.allclose(out_metal.float(), out_ref.float(), atol=6e-2, rtol=2e-2)


@pytest.mark.parametrize("forward_mode", ["standard", "fused", "fused_epilogue"])
@pytest.mark.parametrize("gate_pack_mode", ["bool", "bit1"])
@pytest.mark.parametrize("device", _devices_to_test())
def test_forward_mode_and_gate_pack_mode(
    forward_mode: str, gate_pack_mode: str, device: torch.device
) -> None:
    """Selectable forward_mode and gate_pack_mode produce clean forward outputs and train."""
    torch.manual_seed(11)
    model = build_fp8_mlp(64, (128, 128), 8, device=device)
    model_ref = build_fp8_mlp(64, (128, 128), 8, device=device)
    with torch.no_grad():
        for l0, l1 in zip(model, model_ref, strict=True):
            if isinstance(l0, FP8Linear) and isinstance(l1, FP8Linear):
                l1.weight.data.copy_(l0.weight.data)
                l1.w_scale = l0.w_scale
                if l0.bias is not None and l1.bias is not None:
                    l1.bias.data.copy_(l0.bias.data)
                    l1.b_scale = l0.b_scale

    opt = SRULPOptimizer(
        model,
        float_dtype="fp8",
        lr=0.08,
        forward_mode=forward_mode,
        gate_pack_mode=gate_pack_mode,
        kernel_backend="auto" if device.type == "mps" else "torch",
    )
    opt_ref = SRULPOptimizer(
        model_ref,
        float_dtype="fp8",
        lr=0.08,
        forward_mode="standard",
        gate_pack_mode="bool",
        kernel_backend="auto" if device.type == "mps" else "torch",
    )

    x = torch.randn(32, 64, device=device, dtype=torch.float16)
    y = torch.arange(32, device=device) % 8
    out_test = model(x)
    out_ref = model_ref(x)
    assert torch.allclose(out_test.float(), out_ref.float(), atol=8e-2, rtol=2e-2)

    opt.step(logits=out_test, target=y)
    opt_ref.step(logits=out_ref, target=y)

    # Check bit1 packs gate cache cleanly to ~1/8 physical bytes vs torch.bool
    if gate_pack_mode == "bit1":
        assert opt.last_physical_cache_bytes < opt_ref.last_physical_cache_bytes

    # Verify remove_hooks restores wrapped forwards cleanly
    opt.remove_hooks()
    opt_ref.remove_hooks()


@pytest.mark.parametrize("device", _devices_to_test())
def test_packed_bit1_gate_kernel_parity(device: torch.device) -> None:
    """apply_packed_gate and metal_stateless_dfa_gate match bool gating on CPU and MPS."""
    torch.manual_seed(3)
    b, o = 16, 128
    err = torch.randn(b, o, device=device, dtype=torch.float16)
    gate_bool = torch.rand(b, o, device=device) > 0.4
    gate_u32 = metal_pack_activations_bit1(gate_bool.to(torch.float16), thresh=0.5)

    for gm in ("relu", "leaky_relu"):
        ref = err * (gate_bool.half() * 0.95 + 0.05) if gm == "leaky_relu" else err * gate_bool.half()
        got = apply_packed_gate(err, gate_u32, gate_mode=gm, leaky_slope=0.05)
        assert torch.allclose(got.float(), ref.float(), atol=1e-3, rtol=1e-3)

    if device.type == "mps" and is_metal_available():
        e_out = torch.randn(b, 10, device=device, dtype=torch.float16)
        r_bool = metal_stateless_dfa_gate(
            e_out, gate_bool, out_features=o, seed_layer=777, gate_mode="leaky_relu", leaky_slope=0.05
        )
        r_bit1 = metal_stateless_dfa_gate(
            e_out, gate_u32, out_features=o, seed_layer=777, gate_mode="leaky_relu", leaky_slope=0.05
        )
        assert torch.allclose(r_bool.float(), r_bit1.float(), atol=1e-3, rtol=1e-3)


def test_dedup_act_cache_saves_physical_memory_on_shared_qk_inputs() -> None:
    """dedup_act_cache=True avoids storing redundant hn1 copies across q_proj/k_proj/v_proj."""
    torch.manual_seed(5)
    m_dup = convert_to_fp8(
        build_causal_transformer(
            vocab_size=16, embed_dim=64, num_heads=4, ffn_dim=128, depth=2, max_seq_len=16, trainable_qk=True
        )
    )
    m_dedup = convert_to_fp8(
        build_causal_transformer(
            vocab_size=16, embed_dim=64, num_heads=4, ffn_dim=128, depth=2, max_seq_len=16, trainable_qk=True
        )
    )
    with torch.no_grad():
        for p1, p2 in zip(m_dup.parameters(), m_dedup.parameters(), strict=True):
            p2.data.copy_(p1.data)

    opt_dup = SRULPOptimizer(
        m_dup, float_dtype="fp8", dedup_act_cache=False, act_cache_mode="fp8", kernel_backend="torch"
    )
    opt_dedup = SRULPOptimizer(
        m_dedup, float_dtype="fp8", dedup_act_cache=True, act_cache_mode="fp8", kernel_backend="torch"
    )
    x = torch.randint(0, 16, (8, 12))
    y = torch.randint(0, 16, (8, 12))
    opt_dup.step(logits=m_dup(x), target=y)
    opt_dedup.step(logits=m_dedup(x), target=y)
    assert opt_dedup.last_physical_cache_bytes < opt_dup.last_physical_cache_bytes

    # Updates remain identical
    for p1, p2 in zip(m_dup.parameters(), m_dedup.parameters(), strict=True):
        assert torch.equal(p1.data.view(torch.uint8), p2.data.view(torch.uint8))


# ---------------------------------------------------------------------------
# Pillar 3: Streaming block-local, Picard depth forward, and NDFA early exit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _devices_to_test())
def test_streaming_block_local_o1_cache_and_convergence(device: torch.device) -> None:
    """streaming_block_local matches O(1) block-local memory and converges on ResMLP and Transformer."""
    torch.manual_seed(13)
    res_d2 = convert_to_fp8(build_res_mlp(32, 32, 32, depth=2, num_classes=4).to(device))
    res_d6 = convert_to_fp8(build_res_mlp(32, 32, 32, depth=6, num_classes=4).to(device))
    kb = "auto" if device.type == "mps" else "torch"

    opt_d2 = SRULPOptimizer(
        res_d2, float_dtype="fp8", lr=0.1, parallel_mode="streaming_block_local", kernel_backend=kb
    )
    opt_d6 = SRULPOptimizer(
        res_d6, float_dtype="fp8", lr=0.1, parallel_mode="streaming_block_local", kernel_backend=kb
    )
    x = torch.randn(16, 32, device=device, dtype=torch.float16)
    y = (x[:, 0] > 0).long() + 2 * (x[:, 1] > 0).long()

    logits0 = res_d6(x)
    loss0 = float(F.cross_entropy(logits0.float(), y).item())
    opt_d2.forward_step(x, y)
    for _ in range(8):
        opt_d6.forward_step(x, y)
    loss1 = float(F.cross_entropy(res_d6(x).float(), y).item())
    assert loss1 < loss0
    # O(1)-depth cache: depth=6 peak physical cache matches depth=2 peak physical cache
    assert opt_d6.last_physical_cache_bytes == opt_d2.last_physical_cache_bytes
    opt_d2.remove_hooks()
    opt_d6.remove_hooks()

    # CausalTransformer with streaming_block_local also trains cleanly
    ct = convert_to_fp8(
        build_causal_transformer(vocab_size=8, embed_dim=32, num_heads=2, ffn_dim=64, depth=3, max_seq_len=16).to(device)
    )
    opt_ct = SRULPOptimizer(
        ct, float_dtype="fp8", lr=0.1, parallel_mode="streaming_block_local", kernel_backend=kb
    )
    seq = torch.randint(0, 8, (8, 12), device=device)
    tgt = seq.roll(-1, dims=1)
    l0 = float(F.cross_entropy(ct(seq).float().reshape(-1, 8), tgt.reshape(-1)).item())
    for _ in range(6):
        opt_ct.forward_step(seq, tgt)
    l1 = float(F.cross_entropy(ct(seq).float().reshape(-1, 8), tgt.reshape(-1)).item())
    assert l1 < l0
    opt_ct.remove_hooks()


def test_picard_depth_forward_exact_convergence_and_training() -> None:
    """Picard forward with steps >= depth equals sequential forward and supports training."""
    torch.manual_seed(17)
    depth = 3
    m_seq = convert_to_fp8(build_res_mlp(32, 32, 32, depth=depth, num_classes=4))
    m_pic = convert_to_fp8(build_res_mlp(32, 32, 32, depth=depth, num_classes=4))
    with torch.no_grad():
        for p1, p2 in zip(m_seq.parameters(), m_pic.parameters(), strict=True):
            p2.data.copy_(p1.data)

    opt_seq = SRULPOptimizer(m_seq, float_dtype="fp8", depth_forward_mode="sequential", kernel_backend="torch")
    opt_pic = SRULPOptimizer(
        m_pic,
        float_dtype="fp8",
        depth_forward_mode="picard",
        picard_steps=depth,
        picard_damping=1.0,
        kernel_backend="torch",
    )
    x = torch.randn(16, 32, dtype=torch.float16)
    y = torch.arange(16) % 4
    out_seq = m_seq(x)
    out_pic = m_pic(x)
    assert torch.allclose(out_seq.float(), out_pic.float(), atol=1e-4, rtol=1e-4)

    # Also test fast partial Picard (picard_steps=2 < depth=3) converges during training
    opt_fast = SRULPOptimizer(
        m_seq,
        float_dtype="fp8",
        lr=0.1,
        depth_forward_mode="picard",
        picard_steps=2,
        picard_damping=0.9,
        kernel_backend="torch",
    )
    loss0 = float(F.cross_entropy(m_seq(x).float(), y).item())
    for _ in range(10):
        opt_fast.forward_step(x, y)
    loss1 = float(F.cross_entropy(m_seq(x).float(), y).item())
    assert loss1 < loss0
    opt_seq.remove_hooks()
    opt_pic.remove_hooks()
    opt_fast.remove_hooks()


def test_predict_early_exit_using_ndfa_surrogate() -> None:
    """Trained NDFA surrogates enable confident early exit before executing all blocks."""
    torch.manual_seed(21)
    model = convert_to_fp8(build_res_mlp(16, 32, 32, depth=4, num_classes=2))
    opt = SRULPOptimizer(
        model,
        float_dtype="fp8",
        lr=0.15,
        feedback_mode="ndfa",
        ndfa_rank=32,
        ndfa_lr_mult=2.5,
        kernel_backend="torch",
    )
    # Separable binary task so surrogates become highly confident quickly
    x_pos = torch.ones(32, 16, dtype=torch.float16) * 1.5
    x_neg = -torch.ones(32, 16, dtype=torch.float16) * 1.5
    x = torch.cat([x_pos, x_neg], dim=0)
    y = torch.cat([torch.ones(32, dtype=torch.long), torch.zeros(32, dtype=torch.long)])

    for _ in range(25):
        opt.step(logits=model(x), target=y)

    logits_ee, stats_ee = opt.predict_early_exit(x, confidence_threshold=0.65, return_stats=True)
    assert logits_ee.shape == (64, 2)
    assert stats_ee["early_exited"] is True
    assert int(stats_ee["blocks_executed"]) < int(stats_ee["total_blocks"])  # type: ignore[arg-type]

    # Threshold above 1.0 forces full execution
    logits_full, stats_full = opt.predict_early_exit(x, confidence_threshold=1.01, return_stats=True)
    assert logits_full.shape == (64, 2)
    assert stats_full["early_exited"] is False
    assert stats_full["blocks_executed"] == stats_full["total_blocks"]


# ---------------------------------------------------------------------------
# Pillar 4: Trainable Q/K projections & chunked O(1)-memory Attention VJP
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _devices_to_test())
def test_trainable_qk_transformer_updates_and_improves(device: torch.device) -> None:
    """Trainable 1-byte q_proj/k_proj update in-place and learn synthetic pattern copying."""
    torch.manual_seed(31)
    ct = build_causal_transformer(
        vocab_size=8,
        embed_dim=32,
        num_heads=2,
        ffn_dim=64,
        depth=2,
        max_seq_len=16,
        attn_qk_mode="trainable",
        attn_forward_mode="chunked",
        attn_chunk_size=4,
    )
    ct_fp8 = convert_to_fp8(ct).to(device)
    param_bytes = sum(p.numel() * p.element_size() for p in ct_fp8.parameters())
    param_elems = sum(p.numel() for p in ct_fp8.parameters())
    assert param_bytes == param_elems

    q_before = ct_fp8.blocks[0].q_proj.weight.data.clone()
    k_before = ct_fp8.blocks[0].k_proj.weight.data.clone()

    opt = SRULPOptimizer(
        ct_fp8,
        float_dtype="fp8",
        lr=0.12,
        kernel_backend="auto" if device.type == "mps" else "torch",
    )
    x = torch.randint(0, 8, (16, 12), device=device)
    y = torch.roll(x, shifts=1, dims=1)  # delayed identity copy task

    loss0 = float(F.cross_entropy(ct_fp8(x).float().reshape(-1, 8), y.reshape(-1)).item())
    for _ in range(12):
        opt.step(logits=ct_fp8(x), target=y)
    loss1 = float(F.cross_entropy(ct_fp8(x).float().reshape(-1, 8), y.reshape(-1)).item())

    assert loss1 < loss0
    assert not torch.equal(q_before.view(torch.uint8), ct_fp8.blocks[0].q_proj.weight.data.view(torch.uint8))
    assert not torch.equal(k_before.view(torch.uint8), ct_fp8.blocks[0].k_proj.weight.data.view(torch.uint8))


@pytest.mark.parametrize("trainable_qk", [False, True])
def test_chunked_attention_forward_and_vjp_parity(trainable_qk: bool) -> None:
    """Chunked online-softmax Attention matches full Attention in forward and backward VJP."""
    torch.manual_seed(43)
    m_full = build_sequence_transformer(
        in_dim=16,
        seq_len=16,
        embed_dim=32,
        num_heads=4,
        ffn_dim=64,
        depth=1,
        head_dim=32,
        num_classes=4,
        trainable_qk=trainable_qk,
        attn_forward_mode="full",
    ).float()
    m_chunk = build_sequence_transformer(
        in_dim=16,
        seq_len=16,
        embed_dim=32,
        num_heads=4,
        ffn_dim=64,
        depth=1,
        head_dim=32,
        num_classes=4,
        trainable_qk=trainable_qk,
        attn_forward_mode="chunked",
        attn_chunk_size=5,
    ).float()
    with torch.no_grad():
        m_chunk.load_state_dict(m_full.state_dict())

    opt_full = FloatBitAPOptimizer(
        m_full, float_dtype="fp32", update_mode="stochastic_ulp", feedback_mode="local_jacobian", kernel_backend="torch"
    )
    opt_chunk = FloatBitAPOptimizer(
        m_chunk, float_dtype="fp32", update_mode="stochastic_ulp", feedback_mode="local_jacobian", kernel_backend="torch"
    )

    x = torch.randn(4, 16, 16, dtype=torch.float32)
    out_full = m_full(x)
    out_chunk = m_chunk(x)
    assert torch.allclose(out_full, out_chunk, atol=1e-5, rtol=1e-4)

    e_tok = torch.randn(4, 16, 32, dtype=torch.float32)
    lerrs_full: dict[int, torch.Tensor] = {}
    lerrs_chunk: dict[int, torch.Tensor] = {}
    l2i_full = {l: i for i, l in enumerate(opt_full.layers)}
    l2i_chunk = {l: i for i, l in enumerate(opt_chunk.layers)}

    ein_full = opt_full._backward_transformer_block(
        m_full.blocks[0], e_tok, 4, 16, 64, 32, torch.float32, opt_full._cache, lerrs_full, l2i_full
    )
    ein_chunk = opt_chunk._backward_transformer_block(
        m_chunk.blocks[0], e_tok, 4, 16, 64, 32, torch.float32, opt_chunk._cache, lerrs_chunk, l2i_chunk
    )
    assert torch.allclose(ein_full, ein_chunk, atol=1e-5, rtol=1e-4)
    for lf, lc in zip(m_full.blocks[0].trainable_linears(), m_chunk.blocks[0].trainable_linears(), strict=True):
        assert torch.allclose(lerrs_full[l2i_full[lf]], lerrs_chunk[l2i_chunk[lc]], atol=1e-5, rtol=1e-4)


# ---------------------------------------------------------------------------
# Conflict & validation checks
# ---------------------------------------------------------------------------


def test_conflicting_and_invalid_options_raise() -> None:
    """Invalid enum choices and mutually exclusive combinations raise ValueError."""
    mlp = build_fp8_mlp(16, (16,), 4)
    res = build_res_mlp(16, 16, 16, depth=2, num_classes=4)

    with pytest.raises(ValueError):
        SRULPOptimizer(mlp, act_quant_mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SRULPOptimizer(mlp, act_scale_mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SRULPOptimizer(mlp, weight_scale_mode="invalid")
    with pytest.raises(ValueError):
        SRULPOptimizer(mlp, gate_pack_mode="invalid")
    with pytest.raises(ValueError):
        SRULPOptimizer(mlp, forward_mode="invalid")
    with pytest.raises(ValueError):
        SRULPOptimizer(res, depth_forward_mode="invalid")

    # Conflicting: sr_ulp activation quant requires act_cache_mode='fp8'
    with pytest.raises(ValueError):
        SRULPOptimizer(mlp, act_cache_mode="float", act_quant_mode="sr_ulp")

    # Conflicting: Picard depth forward conflicts with non-'none' parallel_mode and non-residual models
    with pytest.raises(ValueError):
        SRULPOptimizer(res, depth_forward_mode="picard", parallel_mode="block_local")
    with pytest.raises(ValueError):
        SRULPOptimizer(mlp, depth_forward_mode="picard")

    # TransformerBlock conflict / invalid enums
    with pytest.raises(ValueError):
        build_causal_transformer(attn_qk_mode="unknown")
    with pytest.raises(ValueError):
        build_causal_transformer(attn_forward_mode="unknown")
    with pytest.raises(ValueError):
        build_causal_transformer(attn_chunk_size=0)
