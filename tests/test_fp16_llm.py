from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from gray_ap import (
    FP8Linear,
    SRULPOptimizer,
    build_causal_transformer,
    build_res_mlp,
    convert_to_fp8,
    convert_to_fp16,
    is_metal_available,
)


def _device() -> torch.device:
    if torch.backends.mps.is_available() and is_metal_available():
        return torch.device("mps")
    return torch.device("cpu")


def test_convert_to_fp16_and_causal_transformer_dtype() -> None:
    m_fp32 = build_causal_transformer(vocab_size=64, embed_dim=32, num_heads=2, ffn_dim=64, depth=2, max_seq_len=16)
    m_fp16 = convert_to_fp16(m_fp32, inplace=False)
    for p in m_fp16.parameters():
        assert p.dtype == torch.float16
    for b in m_fp16.buffers():
        if b.is_floating_point():
            assert b.dtype == torch.float16
            assert torch.isfinite(b).all().item()

    # Roundtrip FP8 -> FP16
    m_fp8 = convert_to_fp8(m_fp16, inplace=False)
    assert isinstance(m_fp8.head, FP8Linear)
    m_restored = convert_to_fp16(m_fp8, inplace=False)
    assert not isinstance(m_restored.head, FP8Linear)
    assert isinstance(m_restored.head, nn.Linear)
    assert m_restored.head.weight.dtype == torch.float16

    # build_causal_transformer(..., dtype="fp16")
    m_built = build_causal_transformer(
        vocab_size=64,
        embed_dim=32,
        num_heads=2,
        ffn_dim=64,
        depth=1,
        max_seq_len=16,
        dtype="fp16",
    )
    assert m_built.head.weight.dtype == torch.float16
    opt = SRULPOptimizer(m_built, float_dtype="fp16", act_cache_mode="fp16", feedback_mode="ndfa")
    assert opt.extra_state_memory_bytes() == 0
    opt.remove_hooks()


@pytest.mark.parametrize(
    "float_dt,cache_mode,use_fp8_model",
    [
        ("fp16", "fp16", False),
        ("fp16", "fp8", False),
        ("fp8", "fp16", True),
    ],
)
def test_act_cache_mode_fp16_and_fp8_combinations(
    float_dt: str, cache_mode: str, use_fp8_model: bool
) -> None:
    if use_fp8_model and getattr(torch, "float8_e4m3fn", None) is None:
        pytest.skip("PyTorch lacks float8_e4m3fn")
    dev = _device()
    model = build_res_mlp(in_dim=32, hidden_dim=64, depth=2, num_classes=8).to(dev, dtype=torch.float16)
    if use_fp8_model:
        convert_to_fp8(model, inplace=True)
    opt = SRULPOptimizer(
        model,
        float_dtype=float_dt,
        act_cache_mode=cache_mode,
        feedback_mode="ndfa",
        ndfa_rank=16,
        lr=0.06,
        seed=0,
    )
    assert opt.extra_state_memory_bytes() == 0
    x = torch.randn(16, 32, device=dev, dtype=torch.float16)
    y = torch.randint(0, 8, (16,), device=dev)
    for _ in range(3):
        logits = opt.forward_step(x, y)
    assert torch.isfinite(logits).all().item()
    opt.remove_hooks()


@pytest.mark.parametrize("mode", ["ndfa", "streaming_block_local"])
def test_large_vocab_fp16_causal_transformer_sparse_and_convergence(mode: str) -> None:
    dev = _device()
    vocab = 32768
    model = build_causal_transformer(
        vocab_size=vocab,
        embed_dim=64,
        num_heads=4,
        ffn_dim=128,
        depth=2,
        max_seq_len=16,
        dtype="fp16",
    ).to(dev)
    if mode == "ndfa":
        opt = SRULPOptimizer(
            model,
            float_dtype="fp16",
            act_cache_mode="fp16",
            feedback_mode="ndfa",
            ndfa_rank=32,
            ndfa_head_mode="auto",
            ndfa_subspace_dim=128,
            ortho_max_dim=256,
            lr=0.10,
            seed=0,
        )
    else:
        opt = SRULPOptimizer(
            model,
            float_dtype="fp16",
            act_cache_mode="fp16",
            feedback_mode="local_jacobian",
            parallel_mode="streaming_block_local",
            ortho_max_dim=256,
            lr=0.10,
            seed=0,
        )

    assert opt.extra_state_memory_bytes() == 0
    emb_before = model.token_embed.weight.data.clone()
    head_before = model.head.weight.data.clone()

    torch.manual_seed(0)
    tokens = torch.randint(0, 128, (4, 8), device=dev)
    targets = (tokens + 1) % vocab
    loss0 = float("nan")
    loss_last = float("nan")
    for s_i in range(6):
        logits = opt.forward_step(tokens, targets)
        assert logits.dtype == torch.float16
        assert logits.shape == (4, 8, vocab)
        loss = F.cross_entropy(logits.reshape(-1, vocab).float(), targets.reshape(-1)).item()
        if s_i == 0:
            loss0 = loss
        loss_last = loss

    # Sparse token_embed cache must stay << 1 MB (vs 2+ MB for 32k one-hot)
    assert opt.last_cache_bytes < 1_000_000
    assert math.isfinite(loss_last)
    assert loss_last < loss0
    assert not torch.equal(model.token_embed.weight.data, emb_before)
    assert not torch.equal(model.head.weight.data, head_before)
    opt.remove_hooks()


class _MiniLlamaBlock(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        xn = (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + 1e-5)).to(x.dtype)
        return x + 0.5 * self.down_proj(F.silu(self.gate_proj(xn)) * self.up_proj(xn))


class _MiniLlamaLM(nn.Module):
    def __init__(self, vocab_size: int, dim: int, hidden_dim: int, tied: bool) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, dim)
        self.blocks = nn.ModuleList([_MiniLlamaBlock(dim, hidden_dim) for _ in range(2)])
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        if tied:
            self.lm_head.weight = self.tok_emb.weight

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        h = self.tok_emb(idx)
        for blk in self.blocks:
            h = blk(h)
        hf = h.float()
        hn = (hf * torch.rsqrt(hf.square().mean(dim=-1, keepdim=True) + 1e-5)).to(h.dtype)
        return self.lm_head(hn)


@pytest.mark.parametrize("tied", [False, True])
def test_custom_pytorch_llm_with_nn_embedding_fp16(tied: bool) -> None:
    dev = _device()
    vocab = 8192
    model = convert_to_fp16(_MiniLlamaLM(vocab_size=vocab, dim=64, hidden_dim=128, tied=tied)).to(dev)
    opt = SRULPOptimizer(
        model,
        float_dtype="fp16",
        act_cache_mode="fp16",
        feedback_mode="ndfa",
        ndfa_rank=32,
        ndfa_head_mode="auto",
        ndfa_subspace_dim=128,
        ortho_max_dim=256,
        lr=0.12,
        seed=0,
    )
    assert opt.extra_state_memory_bytes() == 0
    if tied:
        assert len(opt._untied_embeddings) == 0
    else:
        assert len(opt._untied_embeddings) == 1

    emb_before = model.tok_emb.weight.data.clone()
    torch.manual_seed(3)
    tokens = torch.randint(0, 128, (4, 8), device=dev)
    targets = (tokens + 1) % vocab
    loss0 = float("nan")
    loss_last = float("nan")
    for s_i in range(6):
        logits = opt.forward_step(tokens, targets)
        assert logits.dtype == torch.float16
        assert logits.shape == (4, 8, vocab)
        loss = F.cross_entropy(logits.reshape(-1, vocab).float(), targets.reshape(-1)).item()
        if s_i == 0:
            loss0 = loss
        loss_last = loss

    assert math.isfinite(loss_last)
    assert loss_last < loss0
    assert not torch.equal(model.tok_emb.weight.data, emb_before)
    opt.remove_hooks()
