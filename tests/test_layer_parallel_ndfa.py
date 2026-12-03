"""Tests for true layer-parallel SR-ULP+NDFA execution (batched surrogate + MPS/CPU streams)."""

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


@pytest.mark.skipif(
    not (torch.backends.mps.is_available() and is_metal_available()),
    reason="Requires Apple Silicon MPS Metal backend",
)
@pytest.mark.parametrize("fb_mode", ["ndfa", "ndfa_shared", "ndfa_rf"])
@pytest.mark.parametrize("prec", ["fp16", "fp8"])
def test_layer_parallel_ndfa_equivalence_resmlp_mps(fb_mode: str, prec: str) -> None:
    """Layer-parallel NDFA matches sequential NDFA across all 3 NDFA modes and FP16/FP8."""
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
        feedback_mode=fb_mode,
        ndfa_rank=32,
        ortho_mode=True,
        layer_parallel=False,
        lr=0.05,
        seed=0,
    )
    opt_par = SRULPOptimizer(
        m_par,
        float_dtype=prec,
        act_cache_mode="fp8",
        feedback_mode=fb_mode,
        ndfa_rank=32,
        ortho_mode=True,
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
        assert mean_diff < 2e-3, f"Unexpected weight drift for {fb_mode}/{prec}: {mean_diff}"

    opt_seq.remove_hooks()
    opt_par.remove_hooks()


@pytest.mark.skipif(
    not (torch.backends.mps.is_available() and is_metal_available()),
    reason="Requires Apple Silicon MPS Metal backend",
)
@pytest.mark.parametrize("granularity", ["module", "layer"])
def test_layer_parallel_ndfa_architectures_mps(granularity: str) -> None:
    """Layer-parallel NDFA runs cleanly across MLP, ViT, MLPMixer, and CausalTransformer."""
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
            feedback_mode="ndfa",
            ndfa_rank=16,
            ndfa_granularity=granularity,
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


def test_layer_parallel_ndfa_heterogeneous_mlp_cpu() -> None:
    """Layer-parallel NDFA handles heterogeneous hidden widths on CPU threads cleanly."""
    dev = torch.device("cpu")
    torch.manual_seed(0)
    m_seq = build_mlp(32, (48, 24, 24), 6).to(dev, torch.float32)
    m_par = copy.deepcopy(m_seq)

    opt_seq = SRULPOptimizer(
        m_seq,
        float_dtype="fp32",
        act_cache_mode="float",
        feedback_mode="ndfa",
        ndfa_rank=8,
        ortho_mode=True,
        layer_parallel=False,
        lr=0.05,
        seed=0,
    )
    opt_par = SRULPOptimizer(
        m_par,
        float_dtype="fp32",
        act_cache_mode="float",
        feedback_mode="ndfa",
        ndfa_rank=8,
        ortho_mode=True,
        layer_parallel=True,
        lr=0.05,
        seed=0,
    )

    x = torch.randn(16, 32, device=dev, dtype=torch.float32)
    y = torch.randint(0, 6, (16,), device=dev)
    opt_seq.forward_step(x, y)
    opt_par.forward_step(x, y)

    for p_s, p_p in zip(m_seq.parameters(), m_par.parameters()):
        mean_diff = (p_s.float() - p_p.float()).abs().mean().item()
        assert mean_diff < 1e-4, f"CPU heterogeneous NDFA drift: {mean_diff}"

    opt_seq.remove_hooks()
    opt_par.remove_hooks()
