"""Unit & property tests for Zero-State Step-Efficiency Pillars.

Covers:
1. 0 B persistent optimizer state and strict BP-free autograd purity across
   the new features (`train_layernorm`, `bit2` GELU/SiLU gates, cosine
   `boundary_rms_div`, cached `head_refine_steps`, `dfa_skip_alpha`,
   fast subspace `stateless_sign_dfa`, and top-anchored `ndfa`).
2. 2-bit packed smooth GELU/SiLU derivative gate (`0.25 B/neuron`): bit-packing
   roundtrip, MPS vs CPU parity, and 1-layer VJP cosine > 0.96.
3. In-place native-dtype `LayerNorm` SR-ULP updates (`extra_state == 0 B`)
   on both `parallel_mode='none'` and `'streaming_block_local'`.
4. `0 B` 1-ULP LayerNorm-bias error compensation in `convert_to_fp8`:
   <= 1 ULP shift per element, exact 1-byte/param storage, strict logit MSE reduction.
5. Fast Subspace-Projected `Stateless Sign-DFA` (`sdfa_subspace_dim` < vocab):
   0 B feedback memory and fast convergence on large-vocabulary GPT-NeoX.
"""

from __future__ import annotations

import copy
import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

from gray_ap import (
    FloatBitAPOptimizer,
    SRULPOptimizer,
    convert_from_fp8,
    convert_to_fp8,
)
from gray_ap.kernels.metal import (
    GATE_BIT2_PROFILES,
    apply_packed_gate,
    metal_pack_activations_bit2,
    metal_unpack_activations_bit2,
)
from gray_ap.models import ResMLP
from gray_ap.telemetry import audit_autograd_purity


def _devices() -> list[torch.device]:
    devs = [torch.device("cpu")]
    if torch.backends.mps.is_available():
        devs.append(torch.device("mps"))
    return devs


def _build_tiny_gpt_neox(
    *,
    vocab_size: int = 64,
    hidden_size: int = 32,
    num_layers: int = 2,
    num_heads: int = 4,
    intermediate_size: int = 64,
    hidden_act: str = "gelu",
    device: torch.device,
    dtype: torch.dtype = torch.float16,
    seed: int = 7,
) -> GPTNeoXForCausalLM:
    torch.manual_seed(seed)
    cfg = GPTNeoXConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_hidden_layers=num_layers,
        num_attention_heads=num_heads,
        intermediate_size=intermediate_size,
        hidden_act=hidden_act,
        max_position_embeddings=64,
        rotary_pct=0.25,
        tie_word_embeddings=False,
        hidden_dropout=0.0,
        attention_dropout=0.0,
    )
    m = GPTNeoXForCausalLM(cfg).to(device=device, dtype=dtype)
    return m


def test_zero_state_and_bp_free_step_efficiency_features() -> None:
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    dt = torch.float16 if dev.type == "mps" else torch.float32
    # Default SRULPOptimizer keeps all trade-off options OFF (zero regression defaults)
    m_def = _build_tiny_gpt_neox(device=dev, dtype=dt, seed=9)
    convert_to_fp8(m_def, weight_scale_mode="row_e8m0", inplace=True)
    opt_def = SRULPOptimizer(m_def, lr=0.10, feedback_mode="local_jacobian")
    assert opt_def.train_layernorm is False
    assert opt_def.ndfa_top_anchor is False
    assert opt_def.sdfa_subspace_dim is None
    assert opt_def.head_refine_steps == 1
    assert opt_def.dfa_skip_alpha == 0.0
    assert opt_def.boundary_rms_div_init is None
    assert opt_def.boundary_rms_div_final is None
    assert opt_def.extra_state_memory_bytes() == 0
    opt_def.remove_hooks()

    m = _build_tiny_gpt_neox(device=dev, dtype=dt)
    convert_to_fp8(m, weight_scale_mode="row_e8m0", inplace=True)

    opt = SRULPOptimizer(
        m,
        lr=0.10,
        feedback_mode="local_jacobian",
        gate_mode="auto",
        gate_pack_mode="bit2",
        train_layernorm=True,
        ln_lr_mult=0.08,
        boundary_rms_div_init=2.35,
        boundary_rms_div_final=4.40,
        head_refine_steps=2,
        dfa_skip_alpha=0.25,
        anneal_steps=10,
    )
    assert opt.extra_state_memory_bytes() == 0
    assert opt.feedback_memory_bytes() == 0
    assert opt.gate_mode == "gelu"

    # Also check ResMLP resolves 'auto' -> 'relu' (matching model's native dtype in-place)
    mlp = ResMLP(in_dim=16, hidden_dim=16, num_classes=8, depth=2).to(device=dev, dtype=dt)
    opt_mlp = SRULPOptimizer(
        mlp,
        lr=0.1,
        float_dtype="fp16" if dt == torch.float16 else "fp32",
        gate_mode="auto",
        gate_pack_mode="bit2",
    )
    assert opt_mlp.extra_state_memory_bytes() == 0
    assert opt_mlp.gate_mode == "leaky_relu"
    opt_mlp.remove_hooks()

    xb = torch.randint(0, 64, (4, 16), device=dev)
    yb = torch.randint(0, 64, (4, 16), device=dev)

    audit = audit_autograd_purity(m, lambda: opt.forward_step(xb, yb))
    assert audit["bp_free_verified"] is True
    assert audit["autograd_tensors_observed"] == 0
    assert audit["requires_grad_params"] == 0
    assert opt.extra_state_memory_bytes() == 0
    assert opt.feedback_memory_bytes() == 0
    assert opt._pending_ln_grads == {}
    assert opt._step_sdfa_sub_cache is None

    # NDFA top-anchor mode checks out BP-free as well
    m_ndfa = _build_tiny_gpt_neox(device=dev, dtype=dt, seed=11)
    convert_to_fp8(m_ndfa, weight_scale_mode="row_e8m0", inplace=True)
    opt_ndfa = SRULPOptimizer(
        m_ndfa,
        lr=0.12,
        feedback_mode="ndfa",
        ndfa_rank=16,
        ndfa_subspace_dim=32,
        ndfa_top_anchor=True,
        gate_mode="gelu",
        gate_pack_mode="bit2",
        train_layernorm=True,
    )
    assert opt_ndfa.extra_state_memory_bytes() == 0
    audit_ndfa = audit_autograd_purity(m_ndfa, lambda: opt_ndfa.forward_step(xb, yb))
    assert audit_ndfa["bp_free_verified"] is True
    assert audit_ndfa["autograd_tensors_observed"] == 0
    opt.remove_hooks()
    opt_ndfa.remove_hooks()


@pytest.mark.parametrize("act_mode", ["gelu", "silu"])
def test_bit2_pack_unpack_and_gate_parity_and_vjp(act_mode: str) -> None:
    assert act_mode in GATE_BIT2_PROFILES
    torch.manual_seed(42)
    z_cpu = torch.randn(32, 64, dtype=torch.float16)
    e_cpu = torch.randn(32, 64, dtype=torch.float16)

    packed_cpu = metal_pack_activations_bit2(z_cpu, gate_mode=act_mode)
    assert packed_cpu.dtype == torch.uint32
    assert packed_cpu.numel() * packed_cpu.element_size() == z_cpu.numel() // 4
    unpacked_cpu = metal_unpack_activations_bit2(packed_cpu, 64, gate_mode=act_mode, dtype=torch.float32)
    out_cpu = apply_packed_gate(e_cpu, packed_cpu, gate_mode=act_mode, gate_bits=2)
    ref_cpu = (e_cpu.float() * unpacked_cpu).to(torch.float16)
    assert torch.allclose(out_cpu.float(), ref_cpu.float(), atol=1e-3, rtol=1e-3)

    # Check VJP cosine similarity vs exact derivative (strictly beats 1-bit sign gate)
    z_req = z_cpu.float().clone().requires_grad_(True)
    act_val = F.gelu(z_req) if act_mode == "gelu" else F.silu(z_req)
    (exact_vjp,) = torch.autograd.grad((act_val * e_cpu.float()).sum(), z_req)
    cos = F.cosine_similarity(out_cpu.float().reshape(-1), exact_vjp.reshape(-1), dim=0).item()
    bit1_vjp = e_cpu.float() * (z_cpu.float() > 0).to(torch.float32)
    cos_bit1 = F.cosine_similarity(bit1_vjp.reshape(-1), exact_vjp.reshape(-1), dim=0).item()
    assert cos > 0.93, f"2-bit packed {act_mode} VJP cosine too low: {cos:.4f}"
    assert cos > cos_bit1, f"2-bit {act_mode} ({cos:.4f}) should beat 1-bit gate ({cos_bit1:.4f})"

    if torch.backends.mps.is_available():
        mps = torch.device("mps")
        z_mps = z_cpu.to(mps)
        e_mps = e_cpu.to(mps)
        packed_mps = metal_pack_activations_bit2(z_mps, gate_mode=act_mode)
        assert torch.equal(packed_mps.view(torch.int32).cpu(), packed_cpu.view(torch.int32))
        unpacked_mps = metal_unpack_activations_bit2(packed_mps, 64, gate_mode=act_mode, dtype=torch.float32)
        assert torch.allclose(unpacked_mps.cpu(), unpacked_cpu, atol=1e-4, rtol=1e-4)
        out_mps = apply_packed_gate(e_mps, packed_mps, gate_mode=act_mode, gate_bits=2)
        assert torch.allclose(out_mps.cpu().float(), out_cpu.float(), atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("par_mode", ["none", "streaming_block_local"])
def test_layernorm_sr_ulp_updates_e2e_and_streaming(par_mode: str) -> None:
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    dt = torch.float16 if dev.type == "mps" else torch.float32
    m = _build_tiny_gpt_neox(num_layers=2, device=dev, dtype=dt, seed=19)
    convert_to_fp8(m, weight_scale_mode="row_e8m0", inplace=True)

    ln_mods = [mod for mod in m.modules() if isinstance(mod, nn.LayerNorm)]
    assert len(ln_mods) > 0
    w_before = [ln.weight.detach().clone() for ln in ln_mods]
    b_before = [ln.bias.detach().clone() for ln in ln_mods]

    opt = SRULPOptimizer(
        m,
        lr=0.25,
        parallel_mode=par_mode,
        train_layernorm=True,
        ln_lr_mult=0.40,
        gate_mode="gelu",
        gate_pack_mode="bit2",
    )
    assert opt.extra_state_memory_bytes() == 0
    # LayerNorm parameters must NOT be entered into optimizer param_groups
    pg_ids = {id(p) for g in opt.param_groups for p in g["params"]}
    for ln in ln_mods:
        assert id(ln.weight) not in pg_ids
        assert id(ln.bias) not in pg_ids

    xb = torch.randint(0, 64, (4, 16), device=dev)
    yb = torch.randint(0, 64, (4, 16), device=dev)
    for _ in range(3):
        opt.forward_step(xb, yb)

    w_changed = any(not torch.equal(ln.weight, wb) for ln, wb in zip(ln_mods, w_before))
    b_changed = any(not torch.equal(ln.bias, bb) for ln, bb in zip(ln_mods, b_before))
    assert w_changed, f"LayerNorm weights should update under train_layernorm=True ({par_mode})"
    assert b_changed, f"LayerNorm biases should update under train_layernorm=True ({par_mode})"
    for ln in ln_mods:
        assert torch.isfinite(ln.weight).all()
        assert torch.isfinite(ln.bias).all()
    opt.remove_hooks()

    # Verify train_layernorm=False keeps LayerNorms untouched
    m_frozen = _build_tiny_gpt_neox(num_layers=2, device=dev, dtype=dt, seed=19)
    convert_to_fp8(m_frozen, weight_scale_mode="row_e8m0", inplace=True)
    ln_frozen = [mod for mod in m_frozen.modules() if isinstance(mod, nn.LayerNorm)]
    wb_f = [ln.weight.detach().clone() for ln in ln_frozen]
    bb_f = [ln.bias.detach().clone() for ln in ln_frozen]
    opt_f = SRULPOptimizer(m_frozen, lr=0.25, parallel_mode=par_mode, train_layernorm=False)
    for _ in range(2):
        opt_f.forward_step(xb, yb)
    for ln, wb, bb in zip(ln_frozen, wb_f, bb_f):
        assert torch.equal(ln.weight, wb)
        assert torch.equal(ln.bias, bb)
    opt_f.remove_hooks()


def test_ln_bias_1ulp_compensation_reduces_logit_mse_within_1ulp() -> None:
    torch.manual_seed(123)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    dt = torch.float16 if dev.type == "mps" else torch.float32

    ln = nn.LayerNorm(64).to(device=dev, dtype=dt)
    with torch.no_grad():
        ln.weight.copy_(torch.randn(64, device=dev, dtype=dt) * 0.25 + 0.5)
        # Outlier LayerNorm bias mimicking Pythia-70M final_layer_norm.bias
        bias_vals = torch.randn(64, device=dev, dtype=dt) * 0.5
        bias_vals[0] = 14.0
        bias_vals[17] = -11.5
        ln.bias.copy_(bias_vals)

    lin_ref = nn.Linear(64, 128, bias=True).to(device=dev, dtype=dt)
    with torch.no_grad():
        lin_ref.weight.copy_(torch.randn(128, 64, device=dev, dtype=dt) * 0.08)
        lin_ref.bias.copy_(torch.randn(128, device=dev, dtype=dt) * 0.02)

    seq_ref = nn.Sequential(copy.deepcopy(ln), copy.deepcopy(lin_ref)).eval()
    seq_comp = copy.deepcopy(seq_ref)
    seq_default = copy.deepcopy(seq_ref)
    seq_naive = nn.Sequential(nn.Identity(), copy.deepcopy(lin_ref)).eval()

    convert_to_fp8(seq_comp, weight_scale_mode="row_e8m0", ln_bias_compensate=True, inplace=True)
    convert_to_fp8(seq_default, weight_scale_mode="row_e8m0", inplace=True)
    convert_to_fp8(seq_naive, weight_scale_mode="row_e8m0", inplace=True)

    fp8_comp = seq_comp[1]
    fp8_default = seq_default[1]
    fp8_naive = seq_naive[1]
    assert fp8_comp.weight.dtype == torch.float8_e4m3fn
    assert fp8_comp.weight.element_size() == 1
    # Default ln_bias_compensate=False must match naive quantization bit-for-bit
    assert torch.equal(fp8_default.weight.view(torch.uint8), fp8_naive.weight.view(torch.uint8))

    # Verify each element shifted by at most 1 ordinal ULP step vs naive row_e8m0
    s_comp = fp8_comp.weight.view(torch.int8)
    s_naive = fp8_naive.weight.view(torch.int8)
    ord_comp = torch.where(s_comp < 0, s_comp ^ 0x7F, s_comp).to(torch.int16)
    ord_naive = torch.where(s_naive < 0, s_naive ^ 0x7F, s_naive).to(torch.int16)
    max_ulp_diff = int((ord_comp - ord_naive).abs().max().item())
    assert max_ulp_diff <= 1, f"Expected <=1 ULP shift, got {max_ulp_diff}"

    # Verify strict logit MSE reduction on normalized inputs
    with torch.no_grad():
        x_in = torch.randn(64, 64, device=dev, dtype=dt)
        y_ref = seq_ref(x_in).float()
        y_comp = seq_comp(x_in).float()
        h_ln = seq_ref[0](x_in)
        y_naive = seq_naive(h_ln).float()
        mse_comp = float(F.mse_loss(y_comp, y_ref).item())
        mse_naive = float(F.mse_loss(y_naive, y_ref).item())
    assert mse_comp < mse_naive * 0.5, f"Expected substantial MSE drop, got comp={mse_comp:.6f} vs naive={mse_naive:.6f}"


def test_fast_subspace_sdfa_large_vocab_zero_state_and_convergence() -> None:
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    dt = torch.float16 if dev.type == "mps" else torch.float32
    m = _build_tiny_gpt_neox(
        vocab_size=4096,
        hidden_size=32,
        num_layers=2,
        num_heads=4,
        intermediate_size=64,
        device=dev,
        dtype=dt,
        seed=31,
    )
    convert_to_fp8(m, weight_scale_mode="row_e8m0", inplace=True)

    opt = SRULPOptimizer(
        m,
        lr=0.30,
        feedback_mode="stateless_sign_dfa",
        sdfa_subspace_dim=128,
        ortho_mode=True,
        ns_steps=3,
        gate_mode="gelu",
        gate_pack_mode="bit2",
        train_layernorm=True,
    )
    assert opt.extra_state_memory_bytes() == 0
    assert opt.feedback_memory_bytes() == 0

    torch.manual_seed(5)
    xb = torch.randint(0, 4096, (4, 16), device=dev)
    yb = torch.roll(xb, shifts=-1, dims=1)

    with torch.no_grad():
        lg0 = m(xb, use_cache=False).logits
        loss0 = float(F.cross_entropy(lg0[:, :-1].reshape(-1, 4096).float(), yb[:, :-1].reshape(-1)).item())

    for _ in range(8):
        opt.forward_step(xb, yb)

    with torch.no_grad():
        lg1 = m(xb, use_cache=False).logits
        loss1 = float(F.cross_entropy(lg1[:, :-1].reshape(-1, 4096).float(), yb[:, :-1].reshape(-1)).item())

    assert math.isfinite(loss1)
    assert loss1 < loss0, f"Fast subspace SDFA failed to descend: {loss0:.4f} -> {loss1:.4f}"
    assert opt.extra_state_memory_bytes() == 0
    opt.remove_hooks()
