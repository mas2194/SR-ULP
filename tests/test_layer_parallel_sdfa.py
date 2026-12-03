"""Tests for true layer-parallel SR-ULP+SDFA execution (batched Metal + MPS/CPU streams)."""

from __future__ import annotations

import copy
import pytest
import torch

from gray_ap import (
    SRULPOptimizer,
    build_causal_transformer,
    build_mlp,
    build_mlp_mixer,
    build_res_mlp,
    build_vit,
    convert_to_fp8,
    is_metal_available,
)
from gray_ap.kernels import (
    metal_newton_schulz_ortho,
    metal_newton_schulz_ortho_batched,
    metal_stateless_dfa_gate,
    metal_stateless_dfa_gate_batched,
    parallel_dispatch_layer_updates,
)


@pytest.mark.skipif(
    not (torch.backends.mps.is_available() and is_metal_available()),
    reason="Requires Apple Silicon MPS Metal backend",
)
def test_metal_stateless_dfa_gate_batched_exact() -> None:
    """Batched 3D-grid Metal Stateless Sign-DFA + gate matches per-layer kernel bit-for-bit."""
    dev = torch.device("mps")
    torch.manual_seed(42)
    B, C, H, K = 64, 100, 256, 5
    e_out = torch.randn(B, C, device=dev, dtype=torch.float16)
    gates = torch.randint(0, 2, (K, B, H), device=dev, dtype=torch.bool)
    seeds = [1009 * i + 17 for i in range(K)]

    for gate_mode in ("leaky_relu", "relu", "none"):
        ref = torch.stack(
            [
                metal_stateless_dfa_gate(
                    e_out,
                    gates[i] if gate_mode != "none" else None,
                    H,
                    seeds[i],
                    gate_mode=gate_mode,
                    leaky_slope=0.05,
                )
                for i in range(K)
            ],
            dim=0,
        )
        bat = metal_stateless_dfa_gate_batched(
            e_out,
            gates if gate_mode != "none" else None,
            H,
            torch.tensor(seeds, device=dev, dtype=torch.int32),
            gate_mode=gate_mode,
            leaky_slope=0.05,
        )
        assert torch.equal(ref, bat), f"Mismatch in gate_mode={gate_mode}"


@pytest.mark.skipif(
    not (torch.backends.mps.is_available() and is_metal_available()),
    reason="Requires Apple Silicon MPS Metal backend",
)
@pytest.mark.parametrize("shape", [(4, 128, 128), (3, 256, 128), (3, 128, 256)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_metal_newton_schulz_ortho_batched_matches_single(
    shape: tuple[int, int, int], dtype: torch.dtype
) -> None:
    """Batched Newton-Schulz matches per-layer Newton-Schulz across square & rectangular shapes."""
    dev = torch.device("mps")
    torch.manual_seed(7)
    g = torch.randn(shape, device=dev, dtype=dtype)
    ref = torch.stack([metal_newton_schulz_ortho(g[i], ns_steps=3) for i in range(shape[0])], dim=0)
    bat = metal_newton_schulz_ortho_batched(g, ns_steps=3)
    tol = 2e-2 if dtype == torch.float16 else 1e-4
    assert torch.allclose(ref, bat, atol=tol, rtol=tol)


@pytest.mark.skipif(
    not (torch.backends.mps.is_available() and is_metal_available()),
    reason="Requires Apple Silicon MPS Metal backend",
)
@pytest.mark.parametrize("prec", ["fp16", "fp8"])
@pytest.mark.parametrize("ortho_mode", [False, True])
def test_layer_parallel_sdfa_equivalence_resmlp_mps(prec: str, ortho_mode: bool) -> None:
    """Layer-parallel SR-ULP+SDFA produces equivalent weights to sequential across FP16/FP8 & ortho."""
    dev = torch.device("mps")
    torch.manual_seed(0)
    m_seq = build_res_mlp(128, 128, 128, depth=2, num_classes=10).to(dev, torch.float16)
    m_par = copy.deepcopy(m_seq)
    if prec == "fp8":
        convert_to_fp8(m_seq, use_fused_forward=False, kernel_backend="auto")
        convert_to_fp8(m_par, use_fused_forward=False, kernel_backend="auto")

    opt_seq = SRULPOptimizer(
        m_seq,
        float_dtype=prec,
        act_cache_mode="fp8",
        feedback_mode="stateless_sign_dfa",
        ortho_mode=ortho_mode,
        layer_parallel=False,
        lr=0.05,
        seed=0,
    )
    opt_par = SRULPOptimizer(
        m_par,
        float_dtype=prec,
        act_cache_mode="fp8",
        feedback_mode="stateless_sign_dfa",
        ortho_mode=ortho_mode,
        layer_parallel=True,
        lr=0.05,
        seed=0,
    )

    x = torch.randn(32, 128, device=dev, dtype=torch.float16)
    y = torch.randint(0, 10, (32,), device=dev)

    opt_seq.forward_step(x, y)
    opt_par.forward_step(x, y)
    torch.mps.synchronize()

    for p_s, p_p in zip(m_seq.parameters(), m_par.parameters()):
        mean_diff = (p_s.float() - p_p.float()).abs().mean().item()
        assert mean_diff < 1e-3, f"Unexpected weight drift: {mean_diff}"

    opt_seq.remove_hooks()
    opt_par.remove_hooks()


@pytest.mark.skipif(
    not (torch.backends.mps.is_available() and is_metal_available()),
    reason="Requires Apple Silicon MPS Metal backend",
)
def test_layer_parallel_sdfa_architectures_mps() -> None:
    """Layer-parallel SR-ULP+SDFA runs cleanly on MLP, ViT, MLPMixer, and CausalTransformer."""
    dev = torch.device("mps")
    torch.manual_seed(0)

    cases = [
        (
            build_mlp(64, (64, 64, 64), 10).to(dev, torch.float16),
            torch.randn(32, 64, device=dev, dtype=torch.float16),
            torch.randint(0, 10, (32,), device=dev),
        ),
        (
            build_vit(3, 16, 4, 64, 4, 128, depth=2, head_dim=64, num_classes=10).to(
                dev, torch.float16
            ),
            torch.randn(16, 3, 16, 16, device=dev, dtype=torch.float16),
            torch.randint(0, 10, (16,), device=dev),
        ),
        (
            build_mlp_mixer(3, 16, 4, 64, 2, 32, 128, 10).to(dev, torch.float16),
            torch.randn(16, 3, 16, 16, device=dev, dtype=torch.float16),
            torch.randint(0, 10, (16,), device=dev),
        ),
        (
            build_causal_transformer(16, 64, 4, 128, 2, 16).to(dev, torch.float16),
            torch.randint(0, 16, (16, 16), device=dev),
            torch.randint(0, 16, (16, 16), device=dev),
        ),
    ]

    for model, x, y in cases:
        opt = SRULPOptimizer(
            model,
            float_dtype="fp16",
            act_cache_mode="fp8",
            feedback_mode="stateless_sign_dfa",
            ortho_mode=True,
            layer_parallel=True,
            lr=0.05,
            seed=0,
        )
        logits = opt.forward_step(x, y)
        torch.mps.synchronize()
        assert torch.isfinite(logits.float()).all()
        assert opt.last_step_total_bits > 0
        opt.remove_hooks()


def test_parallel_dispatch_cpu_threads() -> None:
    """parallel_dispatch_layer_updates executes across CPU threads and aggregates counts."""
    dev = torch.device("cpu")
    seen: list[int] = []

    def fn(idx: int) -> tuple[torch.Tensor, int]:
        seen.append(idx)
        return torch.tensor(idx, dtype=torch.int64, device=dev), idx + 1

    flips_t, units = parallel_dispatch_layer_updates(
        [0, 1, 2, 3], fn, device=dev, layer_parallel=True, num_streams=4
    )
    assert sorted(seen) == [0, 1, 2, 3]
    assert int(flips_t.item()) == 6
    assert units == 10
