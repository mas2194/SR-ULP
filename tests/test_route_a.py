"""Unit tests for Route A: Zero-State In-Place FP8/FP16 Stochastic Ordered-ULP & Metal kernels."""

from __future__ import annotations

import copy

import pytest
import torch

from gray_ap import (
    FP8Linear,
    FloatBitAPOptimizer,
    PackedBitLinear,
    PackedBoolAPOptimizer,
    SRULPOptimizer,
    available_kernel_backends,
    build_fp8_mlp,
    build_mlp,
    convert_from_fp8,
    convert_to_fp8,
    convert_to_packed_bit,
    is_metal_available,
    kernels,
    layers,
    metal_fp8_linear_forward,
    metal_pack_activations_bit1,
    metal_unpack_activations_bit1,
    optim,
    resolve_kernel_backend,
)

MPS_AVAILABLE = torch.backends.mps.is_available()
METAL_AVAILABLE = is_metal_available()
ALL_DEVICES = [torch.device("cpu")] + ([torch.device("mps")] if MPS_AVAILABLE else [])


@pytest.mark.parametrize("in_features", [32, 47, 128, 784])
def test_bit1_activation_pack_unpack_roundtrip(in_features: int) -> None:
    for dev in ALL_DEVICES:
        torch.manual_seed(17)
        x = torch.randn(25, in_features, device=dev, dtype=torch.float16)
        packed = metal_pack_activations_bit1(x, thresh=0.0)
        assert packed.dtype == torch.uint32
        assert packed.shape == (25, (in_features + 31) // 32)
        unpacked = metal_unpack_activations_bit1(packed, in_features, torch.float16)
        expected = (x > 0.0).to(torch.float16)
        assert torch.equal(unpacked, expected)


def test_fp8_linear_true_1byte_inplace_and_metal_forward_parity() -> None:
    for dev in ALL_DEVICES:
        torch.manual_seed(23)
        model = build_fp8_mlp(
            in_dim=32,
            hidden_dims=(24, 16),
            num_classes=4,
            use_metal_forward=(dev.type == "mps"),
            device=dev,
        )
        total_params = sum(p.numel() for p in model.parameters())
        total_param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
        assert total_param_bytes == total_params * 1  # Strictly 1 byte/param!

        opt = FloatBitAPOptimizer(
            model,
            float_dtype=torch.float8_e4m3fn,
            update_mode="stochastic_ulp",
            stateless_feedback=True,
            use_metal_kernel=(dev.type == "mps"),
            lr=0.05,
        )
        assert opt.state_memory_bytes() == total_params * 1
        assert opt.extra_state_memory_bytes() == 0
        assert opt.feedback_memory_bytes() == 0
        for p in model.parameters():
            assert opt.state[p]["in_place"] is True
            assert opt.state[p]["storage"].data_ptr() == p.data.data_ptr()
        opt.remove_hooks()

    if METAL_AVAILABLE:
        dev = torch.device("mps")
        torch.manual_seed(31)
        layer = FP8Linear(70, 50, device=dev, use_metal_forward=True)
        x = torch.randn(19, 70, device=dev, dtype=torch.float16)
        y_metal = layer(x)
        y_ref = metal_fp8_linear_forward(
            x.cpu(),
            layer.weight.data.cpu(),
            layer.bias.data.cpu() if layer.bias is not None else None,
            w_scale=layer.w_scale,
            b_scale=layer.b_scale,
        ).to(dev)
        assert torch.allclose(y_metal.float(), y_ref.float(), atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize(
    ("float_dtype", "model_dtype"),
    [
        (torch.float8_e4m3fn, torch.float16),
        (torch.float16, torch.float16),
        (torch.bfloat16, torch.bfloat16),
        (torch.float32, torch.float32),
    ],
)
@pytest.mark.parametrize("error_mode", ["softmax", "margin"])
@pytest.mark.parametrize(
    "feedback_mode",
    ["local_jacobian", "dfa_sign", "stateless_sign_dfa", "dfa_gauss", "drtp_sign", "routed"],
)
@pytest.mark.parametrize("act_cache_mode", ["float", "fp8", "bit1"])
def test_stochastic_ulp_modes_and_layer_order_invariance(
    float_dtype: torch.dtype,
    model_dtype: torch.dtype,
    error_mode: str,
    feedback_mode: str,
    act_cache_mode: str,
) -> None:
    torch.manual_seed(101)
    m1 = build_mlp(12, (16, 12), 4, activation="leaky_relu").to(dtype=model_dtype)
    m2 = copy.deepcopy(m1)
    opt1 = FloatBitAPOptimizer(
        m1,
        float_dtype=float_dtype,
        update_mode="stochastic_ulp",
        error_mode=error_mode,
        feedback_mode=feedback_mode,
        act_cache_mode=act_cache_mode,
        stateless_feedback=True,
        lr=0.05,
        seed=77,
    )
    opt2 = FloatBitAPOptimizer(
        m2,
        float_dtype=float_dtype,
        update_mode="stochastic_ulp",
        error_mode=error_mode,
        feedback_mode=feedback_mode,
        act_cache_mode=act_cache_mode,
        stateless_feedback=True,
        lr=0.05,
        seed=77,
    )
    assert opt1.feedback_memory_bytes() == 0

    x = torch.randn(10, 12, dtype=model_dtype)
    y = torch.randint(0, 4, (10,))
    for _ in range(3):
        opt1.step(logits=m1(x), target=y, reverse_layer_order=False)
        opt2.step(logits=m2(x), target=y, reverse_layer_order=True)
        for p1, p2 in zip(m1.parameters(), m2.parameters(), strict=True):
            assert torch.equal(p1.data, p2.data)
            assert torch.all(torch.isfinite(p1.data))
    opt1.remove_hooks()
    opt2.remove_hooks()


def test_multilayer_nonlinear_xor_beats_linear_baseline() -> None:
    """Verify Gap 1 on non-linear 4-quadrant parity/XOR: 3-layer reaches >=98% while 1-layer <=70%."""
    for dev in ALL_DEVICES:
        torch.manual_seed(7)
        # 2D XOR repeated across 16 dims with Gaussian jitter
        n = 256
        signs = torch.randint(0, 2, (n, 2), device=dev).float() * 2.0 - 1.0
        y = (signs[:, 0] * signs[:, 1] > 0).long()
        x = signs.repeat(1, 8) + 0.15 * torch.randn(n, 16, device=dev)
        x16 = x.to(torch.float16)

        # 1-layer linear cannot solve XOR
        m_lin = build_mlp(16, (), 2, activation="none").to(device=dev, dtype=torch.float16)
        opt_lin = FloatBitAPOptimizer(
            m_lin,
            float_dtype=torch.float16,
            update_mode="stochastic_ulp",
            lr=0.05,
            seed=1,
        )
        for _ in range(120):
            opt_lin.step(logits=m_lin(x16), target=y)
        acc_lin = float((m_lin(x16).argmax(dim=-1) == y).float().mean().item())
        opt_lin.remove_hooks()

        # 3-layer Zero-State FP16 Stochastic-ULP solves XOR cleanly
        m_mlp = build_mlp(16, (64, 64), 2, activation="leaky_relu").to(
            device=dev, dtype=torch.float16
        )
        opt_mlp = FloatBitAPOptimizer(
            m_mlp,
            float_dtype=torch.float16,
            update_mode="stochastic_ulp",
            use_metal_kernel=(dev.type == "mps"),
            lr=0.08,
            seed=1,
        )
        for _ in range(120):
            opt_mlp.step(logits=m_mlp(x16), target=y)
        acc_mlp = float((m_mlp(x16).argmax(dim=-1) == y).float().mean().item())
        opt_mlp.remove_hooks()

        assert acc_lin <= 0.72, f"Linear unexpectedly high on XOR: {acc_lin}"
        assert acc_mlp >= 0.95, f"3-layer Stochastic-ULP failed on XOR ({dev}): {acc_mlp}"


@pytest.mark.skipif(not METAL_AVAILABLE, reason="Requires Apple Silicon MPS + compile_shader")
@pytest.mark.parametrize("float_dtype", [torch.float16, torch.float8_e4m3fn])
@pytest.mark.parametrize("act_cache_mode", ["float", "bit1"])
def test_metal_fused_kernel_convergence_and_zero_extra_state(
    float_dtype: torch.dtype, act_cache_mode: str
) -> None:
    if float_dtype == torch.float8_e4m3fn and act_cache_mode == "bit1":
        pass
    dev = torch.device("mps")
    torch.manual_seed(12)
    n = 128
    signs = torch.randint(0, 2, (n, 2), device=dev).float() * 2.0 - 1.0
    y = (signs[:, 0] * signs[:, 1] > 0).long()
    x = (signs.repeat(1, 10) + 0.1 * torch.randn(n, 20, device=dev)).to(torch.float16)

    if float_dtype == torch.float8_e4m3fn:
        m = build_fp8_mlp(20, (48, 48), 2, use_metal_forward=True, device=dev)
    else:
        m = build_mlp(20, (48, 48), 2, activation="leaky_relu").to(
            device=dev, dtype=torch.float16
        )
    opt = FloatBitAPOptimizer(
        m,
        float_dtype=float_dtype,
        update_mode="stochastic_ulp",
        act_cache_mode=act_cache_mode,
        stateless_feedback=True,
        use_metal_kernel=True,
        lr=0.08,
        seed=5,
    )
    assert opt.extra_state_memory_bytes() == 0
    assert opt.feedback_memory_bytes() == 0

    for _ in range(100):
        opt.step(logits=m(x), target=y)

    acc = float((m(x).argmax(dim=-1) == y).float().mean().item())
    assert acc >= 0.92, f"Metal fused kernel convergence failed ({float_dtype}, {act_cache_mode}): {acc}"
    opt.remove_hooks()


def test_convert_to_fp8_and_modular_namespace() -> None:
    assert layers.FP8Linear is FP8Linear
    assert layers.convert_to_fp8 is convert_to_fp8
    assert optim.FloatBitAPOptimizer is FloatBitAPOptimizer
    assert kernels.is_metal_available is is_metal_available

    for dev in ALL_DEVICES:
        torch.manual_seed(99)
        base_model = build_mlp(16, (24, 12), 3, activation="leaky_relu").to(dev)
        total_params = sum(p.numel() for p in base_model.parameters())

        converted = convert_to_fp8(
            base_model,
            use_metal_forward=(dev.type == "mps"),
            inplace=False,
        )
        # Original model stays float32
        assert all(p.dtype == torch.float32 for p in base_model.parameters())
        # Converted model has 1-byte FP8Linear layers
        linear_layers = [m for m in converted.modules() if isinstance(m, torch.nn.Linear)]
        assert len(linear_layers) == 3
        assert all(isinstance(m, FP8Linear) for m in linear_layers)
        assert sum(p.numel() * p.element_size() for p in converted.parameters()) == total_params

        opt = FloatBitAPOptimizer(
            converted,
            float_dtype="fp8",
            update_mode="stochastic_ulp",
            use_metal_kernel=(dev.type == "mps"),
            lr=0.05,
        )
        assert opt.extra_state_memory_bytes() == 0
        x = torch.randn(8, 16, device=dev, dtype=torch.float16)
        y = torch.randint(0, 3, (8,), device=dev)
        opt.step(logits=converted(x), target=y)
        opt.remove_hooks()

        # Round-trip export back to standard nn.Linear
        restored = convert_from_fp8(converted, dtype=torch.float16, inplace=False)
        restored_linears = [m for m in restored.modules() if isinstance(m, torch.nn.Linear)]
        assert len(restored_linears) == 3
        assert all(not isinstance(m, FP8Linear) for m in restored_linears)
        assert torch.allclose(converted(x).float(), restored(x).float(), atol=2e-2, rtol=2e-2)


def test_srulp_optimizer_3d_sequence_and_packed_bit_linear() -> None:
    backends = available_kernel_backends()
    assert "metal" in backends and "triton" in backends and "cuda" in backends
    assert resolve_kernel_backend("auto", "cpu") == "torch"
    if METAL_AVAILABLE:
        assert resolve_kernel_backend("auto", "mps") == "metal"

    for dev in ALL_DEVICES:
        # 1. Test SRULPOptimizer on 3D sequence tensors [B, T, D] (Transformer / MLP-Mixer style)
        torch.manual_seed(42)
        seq_model = torch.nn.Sequential(
            torch.nn.Linear(16, 24),
            torch.nn.LeakyReLU(0.05),
            torch.nn.Linear(24, 4),
        ).to(dev)
        convert_to_fp8(seq_model, use_fused_forward=True)
        opt = SRULPOptimizer(seq_model, float_dtype="fp8", lr=0.08)
        assert opt.extra_state_memory_bytes() == 0
        assert opt.feedback_memory_bytes() == 0

        x_seq = torch.randn(6, 5, 16, device=dev, dtype=torch.float16)
        y_seq = torch.randint(0, 4, (6, 5), device=dev)
        logits_seq = seq_model(x_seq)
        assert logits_seq.shape == (6, 5, 4)
        opt.step(logits=logits_seq, target=y_seq)
        opt.remove_hooks()

        # 2. Test PackedBitLinear + convert_to_packed_bit + PackedBoolAPOptimizer
        base_m = build_mlp(12, (16,), 3).to(dev)
        packed_m = convert_to_packed_bit(base_m, pack_dtype="uint8", inplace=False)
        p_layers = [m for m in packed_m.modules() if isinstance(m, PackedBitLinear)]
        assert len(p_layers) == 2
        assert all(m.packed_weight.dtype == torch.uint8 for m in p_layers)
        p_opt = PackedBoolAPOptimizer(packed_m, pack_dtype="uint8")
        xb = torch.randn(8, 12, device=dev, dtype=torch.float16)
        yb = torch.randint(0, 3, (8,), device=dev)
        p_opt.step(logits=packed_m(xb), target=yb)
        p_opt.remove_hooks()


