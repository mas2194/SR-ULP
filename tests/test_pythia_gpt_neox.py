from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

transformers = pytest.importorskip("transformers")
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

from gray_ap import (
    FP8Embedding,
    FP8Linear,
    SRULPOptimizer,
    convert_from_fp8,
    convert_to_fp16,
    convert_to_fp8,
    is_metal_available,
)


def _device() -> torch.device:
    if torch.backends.mps.is_available() and is_metal_available():
        return torch.device("mps")
    return torch.device("cpu")


def _make_mini_pythia(
    *,
    vocab_size: int = 50304,
    hidden_size: int = 64,
    num_hidden_layers: int = 2,
    num_attention_heads: int = 4,
    intermediate_size: int = 128,
    hidden_act: str = "gelu",
    rotary_pct: float = 0.25,
    dtype: torch.dtype = torch.float16,
    device: torch.device | None = None,
) -> GPTNeoXForCausalLM:
    torch.manual_seed(42)
    cfg = GPTNeoXConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        intermediate_size=intermediate_size,
        hidden_act=hidden_act,
        rotary_pct=rotary_pct,
        max_position_embeddings=128,
        tie_word_embeddings=False,
        use_parallel_residual=True,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        attn_implementation="eager",
    )
    model = GPTNeoXForCausalLM(cfg)
    model = model.to(dtype=dtype)
    if device is not None:
        model = model.to(device=device)
    return model


@pytest.mark.parametrize("wsm", ["static_tensor", "dynamic_pot", "row_e8m0"])
def test_fp8_embedding_and_convert_roundtrip(wsm: str) -> None:
    if getattr(torch, "float8_e4m3fn", None) is None:
        pytest.skip("PyTorch lacks float8_e4m3fn")
    dev = _device()
    model = _make_mini_pythia(vocab_size=512, hidden_size=32, num_hidden_layers=1, device=dev)
    x = torch.randint(0, 512, (2, 8), device=dev)
    with torch.no_grad():
        ref_emb = model.gpt_neox.embed_in(x).float()

    convert_to_fp8(model, weight_scale_mode=wsm, inplace=True)
    assert isinstance(model.gpt_neox.embed_in, FP8Embedding)
    assert model.gpt_neox.embed_in.weight.dtype == torch.float8_e4m3fn
    assert isinstance(model.lm_head, FP8Linear)
    assert model.lm_head.weight.dtype == torch.float8_e4m3fn

    with torch.no_grad():
        fp8_emb_out = model.gpt_neox.embed_in(x).float()
        rel_err = (fp8_emb_out - ref_emb).norm() / ref_emb.norm().clamp_min(1e-6)
    assert float(rel_err.item()) < 0.12

    opt = SRULPOptimizer(
        model,
        float_dtype="fp8",
        act_cache_mode="fp8",
        weight_scale_mode=wsm,
        feedback_mode="local_jacobian",
        lr=0.08,
        seed=0,
    )
    assert opt.extra_state_memory_bytes() == 0
    assert opt.state[model.gpt_neox.embed_in.weight]["in_place"] is True
    opt.remove_hooks()

    convert_from_fp8(model, dtype=torch.float16, inplace=True)
    assert isinstance(model.gpt_neox.embed_in, nn.Embedding)
    assert not isinstance(model.gpt_neox.embed_in, FP8Embedding)
    assert model.gpt_neox.embed_in.weight.dtype == torch.float16
    assert isinstance(model.lm_head, nn.Linear)
    assert not isinstance(model.lm_head, FP8Linear)

    convert_to_fp8(model, inplace=True)
    convert_to_fp16(model, inplace=True)
    assert isinstance(model.gpt_neox.embed_in, nn.Embedding)
    assert model.gpt_neox.embed_in.weight.dtype == torch.float16


def test_tied_embedding_not_detached_by_convert_to_fp8() -> None:
    if getattr(torch, "float8_e4m3fn", None) is None:
        pytest.skip("PyTorch lacks float8_e4m3fn")

    class _TiedLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(64, 16)
            self.head = nn.Linear(16, 64, bias=False)
            self.head.weight = self.emb.weight

        def forward(self, idx: torch.Tensor) -> torch.Tensor:
            return self.head(self.emb(idx))

    m = _TiedLM().to(torch.float16)
    convert_to_fp8(m, inplace=True)
    assert isinstance(m.head, FP8Linear)
    assert isinstance(m.emb, nn.Embedding)
    assert not isinstance(m.emb, FP8Embedding)


@pytest.mark.parametrize("hidden_act", ["relu", "gelu"])
def test_gpt_neox_layer_jacobian_alignment_vs_autograd(hidden_act: str) -> None:
    dev = _device()
    model = _make_mini_pythia(
        vocab_size=256,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=128,
        hidden_act=hidden_act,
        rotary_pct=0.25,
        dtype=torch.float32,
        device=dev,
    )
    x = torch.randint(0, 256, (3, 12), device=dev)
    y = (x + 1) % 256

    # Autograd reference gradients on block 0 & block 1
    model.train()
    logits_ref = model(x, use_cache=False).logits
    loss_ref = F.cross_entropy(logits_ref.reshape(-1, 256), y.reshape(-1))
    loss_ref.backward()
    auto_grads = {
        name: p.grad.detach().clone()
        for name, p in model.named_parameters()
        if p.grad is not None
    }
    model.zero_grad(set_to_none=True)

    # SR-ULP _compute_structured_errors (captures exact local_jacobian layer_errors)
    opt = SRULPOptimizer(
        model,
        float_dtype="fp32",
        act_cache_mode="float",
        feedback_mode="local_jacobian",
        gate_mode=("relu" if hidden_act == "relu" else "leaky_relu"),
        lr=0.05,
        seed=0,
    )
    assert opt.extra_state_memory_bytes() == 0
    logits_ap = model(x, use_cache=False).logits
    opt._last_input_seq_shape = (int(x.shape[0]), int(x.shape[1]))
    e_out, t_oh = opt._prepare_targets_and_e_out(
        logits_ap.reshape(-1, 256), y
    )
    layer_errors, _, _ = opt._compute_structured_errors(e_out, target_oh_f=t_oh)

    min_cos = 0.995 if hidden_act == "relu" else 0.75
    for idx, lyr in enumerate(opt.layers):
        name = opt._layer_names[idx]
        if f"{name}.weight" not in auto_grads:
            continue
        x_cached = opt._unpack_x_from_cache(opt._cache, lyr, torch.float32)
        assert x_cached is not None
        e_l = layer_errors[idx]
        ap_grad_w = -(e_l.float().T @ x_cached.float()) / float(e_l.shape[0])
        ref_g = auto_grads[f"{name}.weight"].float()
        cos = F.cosine_similarity(ap_grad_w.flatten(), ref_g.flatten(), dim=0).item()
        assert cos > min_cos, f"{hidden_act} {name}: cos={cos:.4f} <= {min_cos}"

    # Check untied embed_in stem gradient alignment
    e_stem = opt._precomputed_emb_errors[model.gpt_neox.embed_in]
    tok_ids = x.reshape(-1)
    g_emb_ap = torch.zeros_like(model.gpt_neox.embed_in.weight, dtype=torch.float32)
    g_emb_ap.index_add_(0, tok_ids, -e_stem.float())
    g_emb_ap.div_(float(tok_ids.numel()))
    cos_emb = F.cosine_similarity(
        g_emb_ap.flatten(), auto_grads["gpt_neox.embed_in.weight"].float().flatten(), dim=0
    ).item()
    assert cos_emb > min_cos, f"{hidden_act} embed_in: cos={cos_emb:.4f} <= {min_cos}"
    opt.remove_hooks()


@pytest.mark.parametrize(
    "prec,fb_mode,par_mode,extra_kw",
    [
        ("fp32", "local_jacobian", "none", {}),
        ("fp16", "local_jacobian", "none", {}),
        ("fp8", "local_jacobian", "none", {}),
        ("fp16", "local_jacobian", "delayed_pipeline", {"pipeline_chunks": 2}),
        ("fp8", "local_jacobian", "delayed_pipeline", {"pipeline_chunks": 2}),
        ("fp16", "local_jacobian", "block_local", {}),
        ("fp8", "local_jacobian", "block_local", {}),
        ("fp16", "local_jacobian", "streaming_block_local", {}),
        ("fp8", "local_jacobian", "streaming_block_local", {}),
        ("fp16", "ndfa", "none", {"ndfa_rank": 32, "ndfa_subspace_dim": 128}),
        ("fp8", "ndfa", "none", {"ndfa_rank": 32, "ndfa_subspace_dim": 128}),
        ("fp8", "ndfa_shared", "none", {"ndfa_rank": 32, "ndfa_subspace_dim": 128}),
        ("fp8", "ndfa_rf", "none", {"ndfa_rank": 32, "ndfa_subspace_dim": 128}),
        ("fp8", "ndfa", "streaming_block_local", {"ndfa_rank": 32, "ndfa_subspace_dim": 128}),
        ("fp8", "ndfa", "none", {"ndfa_rank": 32, "ndfa_granularity": "layer", "ndfa_subspace_dim": 128}),
        ("fp16", "stateless_sign_dfa", "none", {"ortho_mode": True}),
        ("fp8", "stateless_sign_dfa", "none", {"ortho_mode": True}),
        ("fp16", "stateless_sign_dfa", "none", {"ortho_mode": False}),
        ("fp8", "local_jacobian", "none", {"depth_forward_mode": "picard", "picard_steps": 2}),
        (
            "fp8",
            "local_jacobian",
            "none",
            {
                "weight_scale_mode": "row_e8m0",
                "act_quant_mode": "sr_ulp",
                "act_scale_mode": "dynamic_pot",
                "gate_pack_mode": "bit1",
                "dedup_act_cache": True,
                "rescale_interval": 3,
            },
        ),
    ],
)
def test_pythia_gpt_neox_all_sr_ulp_variants_converge(
    prec: str, fb_mode: str, par_mode: str, extra_kw: dict
) -> None:
    if prec == "fp8" and getattr(torch, "float8_e4m3fn", None) is None:
        pytest.skip("PyTorch lacks float8_e4m3fn")
    dev = _device()
    vocab = 50304
    base_dt = torch.float32 if prec == "fp32" else torch.float16
    model = _make_mini_pythia(
        vocab_size=vocab,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=128,
        dtype=base_dt,
        device=dev,
    )
    wsm = extra_kw.get("weight_scale_mode", "static_tensor")
    if prec == "fp8":
        convert_to_fp8(model, weight_scale_mode=wsm, inplace=True)

    opt = SRULPOptimizer(
        model,
        float_dtype=prec,
        act_cache_mode=("float" if prec == "fp32" else ("fp16" if prec == "fp16" else "fp8")),
        feedback_mode=fb_mode,
        parallel_mode=par_mode,
        ortho_max_dim=256,
        lr=0.10,
        seed=0,
        **extra_kw,
    )
    assert opt.extra_state_memory_bytes() == 0

    emb_before = model.gpt_neox.embed_in.weight.data.clone()
    head_before = model.lm_head.weight.data.clone()

    torch.manual_seed(7)
    tokens = torch.randint(0, 64, (4, 8), device=dev)
    targets = (tokens + 1) % vocab
    loss0 = float("nan")
    loss_last = float("nan")
    for s_i in range(6):
        logits = opt.forward_step(tokens, targets)
        assert logits.shape == (4, 8, vocab)
        loss = F.cross_entropy(logits.reshape(-1, vocab).float(), targets.reshape(-1)).item()
        if s_i == 0:
            loss0 = loss
        loss_last = loss

    assert math.isfinite(loss_last)
    assert loss_last < loss0, f"({prec}, {fb_mode}, {par_mode}): {loss0:.4f} -> {loss_last:.4f}"
    assert not torch.equal(model.gpt_neox.embed_in.weight.data, emb_before)
    assert not torch.equal(model.lm_head.weight.data, head_before)
    opt.remove_hooks()


def test_pythia_streaming_block_local_reduces_activation_cache() -> None:
    dev = _device()
    vocab = 50304
    tokens = torch.randint(0, 64, (4, 16), device=dev)
    targets = (tokens + 1) % vocab

    m_e2e = _make_mini_pythia(vocab_size=vocab, hidden_size=64, num_hidden_layers=4, device=dev)
    convert_to_fp8(m_e2e, inplace=True)
    opt_e2e = SRULPOptimizer(m_e2e, float_dtype="fp8", act_cache_mode="fp8", parallel_mode="none", lr=0.08)
    opt_e2e.forward_step(tokens, targets)
    e2e_phys = opt_e2e.last_physical_cache_bytes
    opt_e2e.remove_hooks()

    m_blk = _make_mini_pythia(vocab_size=vocab, hidden_size=64, num_hidden_layers=4, device=dev)
    convert_to_fp8(m_blk, inplace=True)
    opt_blk = SRULPOptimizer(
        m_blk,
        float_dtype="fp8",
        act_cache_mode="fp8",
        parallel_mode="streaming_block_local",
        lr=0.08,
    )
    opt_blk.forward_step(tokens, targets)
    blk_phys = opt_blk.last_physical_cache_bytes
    opt_blk.remove_hooks()

    assert blk_phys < e2e_phys * 0.65


def test_pythia_sdpa_large_qk_outliers_fp16_and_fp8_no_nan() -> None:
    if getattr(torch, "float8_e4m3fn", None) is None:
        pytest.skip("PyTorch lacks float8_e4m3fn")
    dev = _device()
    vocab = 1024
    torch.manual_seed(11)
    tokens = torch.randint(0, vocab, (4, 16), device=dev)
    targets = (tokens + 1) % vocab

    def _build_outlier_sdpa() -> GPTNeoXForCausalLM:
        torch.manual_seed(42)
        cfg = GPTNeoXConfig(
            vocab_size=vocab,
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=128,
            hidden_act="gelu",
            rotary_pct=0.25,
            max_position_embeddings=128,
            tie_word_embeddings=False,
            use_parallel_residual=True,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            attn_implementation="sdpa",
        )
        m = GPTNeoXForCausalLM(cfg).to(dtype=torch.float16, device=dev)
        with torch.no_grad():
            for blk in m.gpt_neox.layers:
                blk.attention.query_key_value.weight.data.mul_(25.0)
                blk.attention.query_key_value.bias.data.add_(15.0)
        return m

    for par_mode in ("none", "streaming_block_local"):
        for prec in ("fp16", "fp8"):
            m = _build_outlier_sdpa()
            extra_kw: dict[str, object] = {}
            if prec == "fp8":
                convert_to_fp8(m, weight_scale_mode="row_e8m0", inplace=True)
                extra_kw = {
                    "weight_scale_mode": "row_e8m0",
                    "act_scale_mode": "dynamic_pot",
                }
            opt = SRULPOptimizer(
                m,
                float_dtype=prec,
                act_cache_mode=prec,
                feedback_mode="local_jacobian",
                parallel_mode=par_mode,
                layer_parallel=True,
                lr=0.01,
                seed=0,
                **extra_kw,
            )
            assert opt.extra_state_memory_bytes() == 0
            losses: list[float] = []
            for _ in range(5):
                logits = opt.forward_step(tokens, targets)
                assert torch.isfinite(logits.float()).all()
                loss = F.cross_entropy(logits.reshape(-1, vocab).float(), targets.reshape(-1)).item()
                losses.append(loss)
            assert math.isfinite(losses[-1]) and losses[-1] < losses[0], f"{par_mode}/{prec}: {losses}"
            for p in m.parameters():
                assert torch.isfinite(p.float()).all()
            opt.remove_hooks()

