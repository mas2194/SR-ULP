"""Unit tests for Beyond-MNIST capabilities:
- 3D token/channel mixing in Patch `MLPMixer` (`build_mlp_mixer` + `convert_to_fp8` + `SRULPOptimizer`)
- Continuous multi-output regression & autoencoder reconstruction (`error_mode='mse'`)
- High-class-count (`C=47`, `C=100`) Stateless Sign-DFA (`feedback_memory_bytes() == 0`)
"""

from __future__ import annotations

import copy
import pytest
import torch
import torch.nn.functional as F

from gray_ap import (
    CausalTransformer,
    FP8Linear,
    LeakyRNN,
    MLPMixer,
    MinGRU,
    SRULPOptimizer,
    SequenceTransformer,
    build_causal_transformer,
    build_fp8_mlp,
    build_min_gru,
    build_mlp,
    build_mlp_mixer,
    build_rnn,
    build_sequence_transformer,
    convert_from_fp8,
    convert_to_fp8,
    is_metal_available,
)


def test_mlp_mixer_fp8_conversion_and_sr_ulp_training() -> None:
    torch.manual_seed(0)
    mixer = build_mlp_mixer(
        in_channels=3,
        image_size=16,
        patch_size=4,
        embed_dim=32,
        depth=2,
        token_mlp_dim=24,
        channel_mlp_dim=64,
        num_classes=10,
    )
    convert_to_fp8(mixer, use_fused_forward=False)
    assert isinstance(mixer.patch_embed, FP8Linear)
    assert isinstance(mixer.head, FP8Linear)
    assert isinstance(mixer.blocks[0].token_fc1, FP8Linear)
    assert isinstance(mixer.blocks[0].channel_fc1, FP8Linear)

    opt = SRULPOptimizer(mixer, float_dtype="fp8", act_cache_mode="fp8", lr=0.10, seed=0)
    assert opt.extra_state_memory_bytes() == 0
    assert opt.feedback_memory_bytes() == 0

    x = torch.randn(16, 3, 16, 16, dtype=torch.float16)
    y = torch.randint(0, 10, (16,))
    mixer.train()
    for _ in range(8):
        logits = mixer(x)
        assert logits.shape == (16, 10)
        opt.step(logits=logits, target=y)

    opt.remove_hooks()
    restored = convert_from_fp8(mixer, dtype=torch.float16, inplace=False)
    assert isinstance(restored, MLPMixer)
    assert not isinstance(restored.patch_embed, FP8Linear)


def test_sr_ulp_mse_regression_convergence() -> None:
    torch.manual_seed(42)
    x = torch.randn(64, 24, dtype=torch.float16)
    true_w = torch.randn(24, 4, dtype=torch.float16) * 0.5
    y_cont = torch.tanh(x @ true_w)

    model = build_fp8_mlp(in_dim=24, hidden_dims=(32,), num_classes=4)
    opt = SRULPOptimizer(model, float_dtype="fp8", error_mode="mse", lr=0.08, seed=42)
    assert opt.extra_state_memory_bytes() == 0

    with torch.no_grad():
        init_mse = F.mse_loss(model(x).float(), y_cont.float()).item()

    model.train()
    for _ in range(25):
        pred = model(x)
        opt.step(logits=pred, target=y_cont)

    with torch.no_grad():
        final_mse = F.mse_loss(model(x).float(), y_cont.float()).item()

    opt.remove_hooks()
    assert final_mse < init_mse * 0.55


def test_stateless_dfa_high_class_count_scaling() -> None:
    torch.manual_seed(7)
    model = build_mlp(in_dim=32, hidden_dims=(48, 32), num_classes=100).to(torch.float16)
    convert_to_fp8(model)
    opt = SRULPOptimizer(model, float_dtype="fp8", lr=0.10, seed=7)
    assert opt.extra_state_memory_bytes() == 0
    assert opt.feedback_memory_bytes() == 0

    x = torch.randn(32, 32, dtype=torch.float16)
    y = torch.randint(0, 100, (32,))
    model.train()
    for _ in range(5):
        logits = model(x)
        assert logits.shape == (32, 100)
        opt.step(logits=logits, target=y)
    opt.remove_hooks()


def test_causal_and_sequence_transformer_fp8_training() -> None:
    torch.manual_seed(11)
    # 1. CausalTransformer next-token prediction
    ct = build_causal_transformer(
        vocab_size=16, embed_dim=32, num_heads=4, ffn_dim=64, depth=1, max_seq_len=24
    ).to(torch.float16)
    convert_to_fp8(ct, use_fused_forward=False)
    assert isinstance(ct.token_embed, FP8Linear)
    assert isinstance(ct.head, FP8Linear)
    opt_ct = SRULPOptimizer(ct, float_dtype="fp8", act_cache_mode="fp8", lr=0.06, seed=11)
    assert opt_ct.extra_state_memory_bytes() == 0
    assert opt_ct.feedback_memory_bytes() == 0

    tokens_in = torch.randint(0, 16, (12, 16))
    tokens_tgt = (tokens_in + 1) % 16
    ct.train()
    for _ in range(6):
        logits = ct(tokens_in)
        assert logits.shape == (12, 16, 16)
        opt_ct.step(logits=logits, target=tokens_tgt)
    opt_ct.remove_hooks()

    # 2. SequenceTransformer sequence classification
    st = build_sequence_transformer(
        in_dim=12, seq_len=10, embed_dim=32, num_heads=4, ffn_dim=64, depth=1, num_classes=6
    ).to(torch.float16)
    convert_to_fp8(st, use_fused_forward=False)
    opt_st = SRULPOptimizer(st, float_dtype="fp8", act_cache_mode="fp8", lr=0.05, seed=11)
    x_seq = torch.randn(16, 10, 12, dtype=torch.float16)
    y_cls = torch.randint(0, 6, (16,))
    st.train()
    for _ in range(5):
        logits_st = st(x_seq)
        assert logits_st.shape == (16, 6)
        opt_st.step(logits=logits_st, target=y_cls)
    opt_st.remove_hooks()


def test_rnn_and_min_gru_o1_trace_and_concat_modes() -> None:
    torch.manual_seed(19)
    # 1. Verify O(1) constant activation cache memory across T=8 vs T=32 in LeakyRNN
    rnn = build_rnn(in_dim=16, hidden_dim=32, readout_dim=32, num_classes=5).to(torch.float16)
    convert_to_fp8(rnn, use_fused_forward=False)
    assert isinstance(rnn.cell, FP8Linear)
    opt_rnn = SRULPOptimizer(
        rnn, float_dtype="fp8", act_cache_mode="fp8", recurrent_mode="trace", lr=0.05, seed=19
    )
    assert opt_rnn.extra_state_memory_bytes() == 0

    x_short = torch.randn(10, 8, 16, dtype=torch.float16)
    x_long = torch.randn(10, 32, 16, dtype=torch.float16)
    y = torch.randint(0, 5, (10,))

    rnn.train()
    opt_rnn.step(logits=rnn(x_short), target=y)
    cache_t8 = opt_rnn.last_cache_bytes
    opt_rnn.step(logits=rnn(x_long), target=y)
    cache_t32 = opt_rnn.last_cache_bytes
    # O(1) temporal eligibility trace: cache bytes at T=32 must equal cache bytes at T=8!
    assert cache_t8 == cache_t32 > 0
    opt_rnn.remove_hooks()

    # 2. Sequence-to-sequence LeakyRNN with recurrent_mode="concat"
    rnn_seq = build_rnn(
        in_dim=12, hidden_dim=24, readout_dim=24, num_classes=12, return_sequences=True
    ).to(torch.float16)
    convert_to_fp8(rnn_seq, use_fused_forward=False)
    opt_seq = SRULPOptimizer(
        rnn_seq, float_dtype="fp8", act_cache_mode="fp8", recurrent_mode="concat", lr=0.05, seed=19
    )
    tok_in = torch.randint(0, 12, (8, 10))
    tok_tg = (tok_in + 1) % 12
    rnn_seq.train()
    for _ in range(4):
        out_seq = rnn_seq(tok_in)
        assert out_seq.shape == (8, 10, 12)
        opt_seq.step(logits=out_seq, target=tok_tg)
    opt_seq.remove_hooks()

    # 3. MinGRU sequence classification + O(1) trace invariance across T=8 vs T=32
    gru = build_min_gru(in_dim=14, hidden_dim=32, readout_dim=32, num_classes=4).to(torch.float16)
    convert_to_fp8(gru, use_fused_forward=False)
    opt_gru = SRULPOptimizer(
        gru, float_dtype="fp8", act_cache_mode="fp8", recurrent_mode="trace", lr=0.05, seed=19
    )
    assert opt_gru.extra_state_memory_bytes() == 0
    assert opt_gru.feedback_memory_bytes() == 0
    xg_short = torch.randn(12, 8, 14, dtype=torch.float16)
    xg_long = torch.randn(12, 32, 14, dtype=torch.float16)
    yg = torch.randint(0, 4, (12,))
    gru.train()
    opt_gru.step(logits=gru(xg_short), target=yg)
    gru_cache_t8 = opt_gru.last_cache_bytes
    opt_gru.step(logits=gru(xg_long), target=yg)
    gru_cache_t32 = opt_gru.last_cache_bytes
    assert gru_cache_t8 == gru_cache_t32 > 0
    for _ in range(3):
        opt_gru.step(logits=gru(xg_long), target=yg)
    opt_gru.remove_hooks()


@pytest.mark.parametrize("arch", ["causal_tf", "seq_tf", "mlp_mixer", "leaky_rnn", "min_gru"])
@pytest.mark.parametrize("float_dtype", ["fp16", "fp8"])
def test_structured_sr_ulp_reverse_layer_order_invariance(arch: str, float_dtype: str) -> None:
    torch.manual_seed(123)
    if arch == "causal_tf":
        m1 = build_causal_transformer(
            vocab_size=12, embed_dim=32, num_heads=4, ffn_dim=64, depth=2, max_seq_len=16
        ).to(torch.float16)
        x = torch.randint(0, 12, (8, 10))
        y = (x + 1) % 12
    elif arch == "seq_tf":
        m1 = build_sequence_transformer(
            in_dim=10, seq_len=8, embed_dim=32, num_heads=4, ffn_dim=64, depth=1, head_dim=32, num_classes=5
        ).to(torch.float16)
        x = torch.randn(8, 8, 10, dtype=torch.float16)
        y = torch.randint(0, 5, (8,))
    elif arch == "mlp_mixer":
        m1 = build_mlp_mixer(
            in_channels=3, image_size=12, patch_size=4, embed_dim=24, depth=1, token_mlp_dim=16, channel_mlp_dim=48, num_classes=5
        ).to(torch.float16)
        x = torch.randn(6, 3, 12, 12, dtype=torch.float16)
        y = torch.randint(0, 5, (6,))
    elif arch == "leaky_rnn":
        m1 = build_rnn(in_dim=10, hidden_dim=24, readout_dim=24, num_classes=5).to(torch.float16)
        x = torch.randn(8, 12, 10, dtype=torch.float16)
        y = torch.randint(0, 5, (8,))
    else:
        m1 = build_min_gru(in_dim=10, hidden_dim=24, readout_dim=24, num_classes=5).to(torch.float16)
        x = torch.randn(8, 12, 10, dtype=torch.float16)
        y = torch.randint(0, 5, (8,))

    if float_dtype == "fp8":
        convert_to_fp8(m1, use_fused_forward=False)
    m2 = copy.deepcopy(m1)

    opt1 = SRULPOptimizer(m1, float_dtype=float_dtype, act_cache_mode="fp8", lr=0.06, seed=42)
    opt2 = SRULPOptimizer(m2, float_dtype=float_dtype, act_cache_mode="fp8", lr=0.06, seed=42)
    assert opt1.extra_state_memory_bytes() == 0
    assert opt1.feedback_memory_bytes() == 0

    m1.train()
    m2.train()
    for _ in range(3):
        opt1.step(logits=m1(x), target=y, reverse_layer_order=False)
        opt2.step(logits=m2(x), target=y, reverse_layer_order=True)
        for p1, p2 in zip(m1.parameters(), m2.parameters(), strict=True):
            assert torch.equal(p1.data, p2.data)
            assert torch.all(torch.isfinite(p1.data.float()))
    opt1.remove_hooks()
    opt2.remove_hooks()


@pytest.mark.skipif(not is_metal_available(), reason="Requires Apple Silicon MPS + Metal")
@pytest.mark.parametrize("float_dtype", [torch.float16, torch.float8_e4m3fn, torch.float32])
def test_metal_row_rms_sr_ulp_finiteness_and_convergence(float_dtype: torch.dtype) -> None:
    dev = torch.device("mps")
    torch.manual_seed(77)
    x = torch.randn(64, 16, device=dev, dtype=torch.float32 if float_dtype == torch.float32 else torch.float16)
    w_true = torch.randn(16, 4, device=dev, dtype=torch.float32) * 0.5
    y_tgt = torch.tanh(x.float() @ w_true).to(x.dtype)

    model = build_mlp(in_dim=16, hidden_dims=(32,), num_classes=4).to(device=dev, dtype=x.dtype)
    if float_dtype == torch.float8_e4m3fn:
        convert_to_fp8(model, use_fused_forward=True, kernel_backend="metal")
    opt = SRULPOptimizer(
        model,
        float_dtype=float_dtype,
        act_cache_mode="fp8" if float_dtype != torch.float32 else "float",
        error_mode="mse",
        kernel_backend="metal",
        lr=0.06,
        seed=77,
    )
    assert opt.extra_state_memory_bytes() == 0
    assert opt.feedback_memory_bytes() == 0

    with torch.no_grad():
        init_mse = F.mse_loss(model(x).float(), y_tgt.float()).item()

    model.train()
    for _ in range(30):
        opt.step(logits=model(x), target=y_tgt)

    with torch.no_grad():
        pred = model(x).float()
        assert torch.all(torch.isfinite(pred))
        final_mse = F.mse_loss(pred, y_tgt.float()).item()

    for p in model.parameters():
        assert torch.all(torch.isfinite(p.data.float()))
    assert final_mse < init_mse * 0.65
    opt.remove_hooks()


@pytest.mark.skipif(not is_metal_available(), reason="Requires Apple Silicon MPS + Metal")
@pytest.mark.parametrize("shape", [(24, 32), (48, 64), (96, 128), (64, 32)])
def test_metal_simd_newton_schulz_and_ortho_sr_ulp_kernels(shape: tuple[int, int]) -> None:
    from gray_ap.kernels import fused_sr_ulp_update_layer, metal_newton_schulz_ortho

    dev = torch.device("mps")
    torch.manual_seed(123)
    m, n = shape
    g = torch.randn(m, n, device=dev, dtype=torch.float16)

    # PyTorch 3-step Newton-Schulz reference
    a_c, b_c, c_c = 3.4445, -4.7750, 2.0315
    tr = m > n
    x = g.T.float() if tr else g.float()
    x = x / (x.norm() + 1e-7)
    for _ in range(3):
        aa = x @ x.T
        bb = b_c * aa + c_c * (aa @ aa)
        x = a_c * x + bb @ x
    ref = (x.T if tr else x).contiguous()
    out = metal_newton_schulz_ortho(g, ns_steps=3)
    cos = F.cosine_similarity(ref.flatten(), out.float().flatten(), dim=0).item()
    assert cos >= 0.999, f"Metal NS cos mismatch for {shape}: {cos}"

    # Verify fused_ortho_sr_ulp across FP16, FP8, and FP32
    for dt_name, w_dt, act_dt in [
        ("fp16", torch.float16, torch.float16),
        ("fp8", torch.float8_e4m3fn, torch.float16),
        ("fp32", torch.float32, torch.float32),
    ]:
        w = (torch.randn(m, n, device=dev, dtype=torch.float32) * 0.05).to(w_dt).contiguous()
        b = torch.zeros(m, device=dev, dtype=w_dt)
        x_in = torch.randn(16, n, device=dev, dtype=act_dt)
        e_l = torch.randn(16, m, device=dev, dtype=act_dt)
        w_before = w.float().clone()
        ok = fused_sr_ulp_update_layer(
            w,
            b,
            e_l,
            x_in,
            lr=0.05,
            weight_decay=0.0,
            w_scale=1.0,
            b_scale=1.0,
            w_lim=4.0,
            b_lim=4.0,
            w_ord_lims=(-127, 126) if w_dt == torch.float8_e4m3fn else (-30000, 30000),
            b_ord_lims=(-127, 126) if w_dt == torch.float8_e4m3fn else (-30000, 30000),
            seed_step=42,
            ortho_mode=True,
            ns_steps=3,
            ortho_step_scale=1.0,
            backend="metal",
        )
        assert ok is True, f"Metal ortho dispatch failed for {dt_name} {shape}"
        assert torch.all(torch.isfinite(w.float()))
        assert torch.all(torch.isfinite(b.float()))
        assert (w.float() - w_before).abs().max().item() > 0.0


def test_large_layer_no_dfa_fallback_and_explicit_stateless_dfa_option() -> None:
    """Verify layers > 4M params keep local_jacobian by default while bit1 & dfa_sign/stateless_sign_dfa are explicit options."""
    dev = torch.device("mps") if is_metal_available() else torch.device("cpu")
    torch.manual_seed(99)

    # Layer 0 has 2048 * 2560 = 5,242,880 params (> 4_194_304)
    model = torch.nn.Sequential(
        torch.nn.Linear(2048, 2560),
        torch.nn.LeakyReLU(0.05),
        torch.nn.Linear(2560, 8),
    ).to(device=dev, dtype=torch.float16)
    x = torch.randn(4, 2048, device=dev, dtype=torch.float16)
    y = torch.randint(0, 8, (4,), device=dev)

    opt_jac = SRULPOptimizer(model, float_dtype="fp16", act_cache_mode="fp8", lr=0.02, seed=1)
    assert opt_jac.feedback_mode == "local_jacobian"
    assert opt_jac.ortho_mode is True
    model.train()
    logits = model(x)
    e_out = (F.one_hot(y, num_classes=8).float() - F.softmax(logits.float(), dim=-1))
    layer_errors, row_rms, _ = opt_jac._compute_structured_errors(e_out)
    assert set(layer_errors.keys()) == {0, 1}
    assert row_rms == {0, 1}
    opt_jac.step(logits=logits, target=y)
    for p in model.parameters():
        assert torch.all(torch.isfinite(p.data))
    opt_jac.remove_hooks()

    # Explicit Stateless Sign-DFA options work on both MLP and CausalTransformer
    for fb_opt in ("dfa_sign", "stateless_sign_dfa"):
        opt_dfa = SRULPOptimizer(
            model,
            float_dtype="fp16",
            act_cache_mode="fp8",
            feedback_mode=fb_opt,
            lr=0.02,
            seed=1,
        )
        assert opt_dfa.feedback_mode == "dfa_sign"
        assert opt_dfa.stateless_feedback is True
        assert opt_dfa.ortho_mode is False
        assert opt_dfa.feedback_memory_bytes() == 0
        assert opt_dfa.extra_state_memory_bytes() == 0
        logits = model(x)
        err_dict, _, _ = opt_dfa._compute_structured_errors(e_out)
        assert err_dict == {}
        opt_dfa.step(logits=logits, target=y)
        for p in model.parameters():
            assert torch.all(torch.isfinite(p.data))
        opt_dfa.remove_hooks()

    ct = build_causal_transformer(
        vocab_size=12, embed_dim=32, num_heads=2, ffn_dim=64, depth=1, max_seq_len=16
    ).to(device=dev, dtype=torch.float16)
    opt_ct_dfa = SRULPOptimizer(
        ct, float_dtype="fp16", act_cache_mode="fp8", feedback_mode="stateless_sign_dfa", lr=0.04, seed=2
    )
    toks = torch.randint(0, 12, (2, 8), device=dev)
    tgt = torch.randint(0, 12, (2, 8), device=dev)
    ct.train()
    ct_logits = ct(toks)
    ct_e = torch.randn(16, 12, device=dev)
    assert opt_ct_dfa._compute_structured_errors(ct_e)[0] == {}
    opt_ct_dfa.step(logits=ct_logits, target=tgt)
    assert opt_ct_dfa.feedback_memory_bytes() == 0
    opt_ct_dfa.remove_hooks()

    # act_cache_mode='bit1' automatically uses Stateless Sign-DFA even with default feedback_mode='local_jacobian'
    opt_bit1 = SRULPOptimizer(model, float_dtype="fp16", act_cache_mode="bit1", lr=0.02, seed=3)
    assert opt_bit1.feedback_mode == "local_jacobian"
    assert opt_bit1.feedback_memory_bytes() == 0
    logits_b1 = model(x)
    assert opt_bit1._compute_structured_errors(e_out)[0] == {}
    opt_bit1.step(logits=logits_b1, target=y)
    for p in model.parameters():
        assert torch.all(torch.isfinite(p.data))
    opt_bit1.remove_hooks()


def test_delayed_pipeline_causality_and_convergence() -> None:
    """Verify 1-tick-per-stage delayed_pipeline causality, multi-arch execution, and XOR convergence."""
    dev = torch.device("mps") if is_metal_available() else torch.device("cpu")
    torch.manual_seed(2025)

    # 1. Strict stage-by-stage tick causality on a 3-layer MLP (S=3 stages, pipeline_chunks=1)
    mlp3 = build_mlp(12, (24, 24), 4, activation="leaky_relu").to(device=dev, dtype=torch.float16)
    opt_pipe1 = SRULPOptimizer(
        mlp3,
        float_dtype="fp16",
        act_cache_mode="fp8",
        parallel_mode="delayed_pipeline",
        pipeline_chunks=1,
        lr=0.08,
        seed=1,
    )
    lins = [m for m in mlp3.modules() if isinstance(m, torch.nn.Linear)]
    assert len(lins) == 3

    x0 = torch.randn(16, 12, device=dev, dtype=torch.float16)
    y0 = torch.randint(0, 4, (16,), device=dev)

    w0_init = [l.weight.data.clone() for l in lins]
    opt_pipe1.forward_step(x0, y0)  # Tick 0: ONLY stage 2 updates
    assert torch.equal(lins[0].weight.data, w0_init[0])
    assert torch.equal(lins[1].weight.data, w0_init[1])
    assert not torch.equal(lins[2].weight.data, w0_init[2])

    w1_prev = [l.weight.data.clone() for l in lins]
    opt_pipe1.forward_step(x0, y0)  # Tick 1: stages 1 and 2 update; stage 0 still locked
    assert torch.equal(lins[0].weight.data, w1_prev[0])
    assert not torch.equal(lins[1].weight.data, w1_prev[1])
    assert not torch.equal(lins[2].weight.data, w1_prev[2])

    w2_prev = [l.weight.data.clone() for l in lins]
    opt_pipe1.forward_step(x0, y0)  # Tick 2: all stages 0, 1, 2 update
    assert not torch.equal(lins[0].weight.data, w2_prev[0])
    assert not torch.equal(lins[1].weight.data, w2_prev[1])
    assert not torch.equal(lins[2].weight.data, w2_prev[2])
    opt_pipe1.remove_hooks()

    # 2. Multi-architecture smoke check with pipeline_chunks=4 across FP16 & FP8
    ct = build_causal_transformer(
        vocab_size=12, embed_dim=32, num_heads=2, ffn_dim=64, depth=2, max_seq_len=12
    ).to(device=dev, dtype=torch.float16)
    st = build_sequence_transformer(
        in_dim=8, seq_len=6, embed_dim=24, num_heads=2, ffn_dim=48, depth=1, num_classes=4
    ).to(device=dev, dtype=torch.float16)
    mx = build_mlp_mixer(
        in_channels=3, image_size=8, patch_size=4, embed_dim=24, depth=1, token_mlp_dim=16, channel_mlp_dim=48, num_classes=4
    ).to(device=dev, dtype=torch.float16)
    rnn = build_rnn(in_dim=8, hidden_dim=32, readout_dim=32, num_classes=4, alpha=0.5).to(
        device=dev, dtype=torch.float16
    )

    arch_cases = [
        (ct, torch.randint(0, 12, (8, 12), device=dev), torch.randint(0, 12, (8, 12), device=dev), "fp16"),
        (st, torch.randn(8, 6, 8, device=dev, dtype=torch.float16), torch.randint(0, 4, (8,), device=dev), "fp16"),
        (mx, torch.randn(8, 3, 8, 8, device=dev, dtype=torch.float16), torch.randint(0, 4, (8,), device=dev), "fp8"),
        (rnn, torch.randn(8, 10, 8, device=dev, dtype=torch.float16), torch.randint(0, 4, (8,), device=dev), "fp16"),
    ]
    for mod, xin, ytr, fdt in arch_cases:
        if fdt == "fp8":
            convert_to_fp8(mod, use_fused_forward=False)
        opt_p = SRULPOptimizer(
            mod,
            float_dtype=fdt,
            act_cache_mode="fp8",
            parallel_mode="delayed_pipeline",
            pipeline_chunks=4,
            lr=0.05,
            seed=7,
        )
        assert opt_p.extra_state_memory_bytes() == 0
        assert opt_p.feedback_memory_bytes() == 0
        mod.train()
        for _ in range(2):
            out = opt_p.forward_step(xin, ytr)
            assert out.shape[0] == xin.shape[0]
            assert opt_p.last_cache_bytes > 0
        for p in mod.parameters():
            assert torch.all(torch.isfinite(p.data.float()))
        opt_p.remove_hooks()

    # 3. Convergence on nonlinear XOR with pipeline_chunks=4
    n_xor = 256
    signs = torch.randint(0, 2, (n_xor, 2), device=dev).float() * 2.0 - 1.0
    y_xor = (signs[:, 0] * signs[:, 1] > 0).long()
    x_xor = (signs.repeat(1, 8) + 0.15 * torch.randn(n_xor, 16, device=dev)).to(torch.float16)
    m_xor = build_mlp(16, (64, 64), 2, activation="leaky_relu").to(device=dev, dtype=torch.float16)
    opt_xor = SRULPOptimizer(
        m_xor,
        float_dtype="fp16",
        act_cache_mode="fp8",
        parallel_mode="delayed_pipeline",
        pipeline_chunks=4,
        lr=0.08,
        seed=1,
    )
    m_xor.train()
    for _ in range(120):
        opt_xor.forward_step(x_xor, y_xor)
    acc_xor = float((m_xor(x_xor).argmax(dim=-1) == y_xor).float().mean().item())
    opt_xor.remove_hooks()
    assert acc_xor >= 0.95, f"delayed_pipeline failed XOR ({dev}): {acc_xor}"


def test_block_local_zero_cross_block_leakage_and_convergence() -> None:
    """Verify block_local has zero cross-block gradient leakage, smaller peak cache, and XOR >= 95%."""
    dev = torch.device("mps") if is_metal_available() else torch.device("cpu")
    torch.manual_seed(303)

    # 1. Exact upper-block randomization invariance (Block 0 must remain bit-for-bit identical)
    mlp_a = build_mlp(16, (32, 24), 4, activation="leaky_relu").to(device=dev, dtype=torch.float16)
    mlp_b = copy.deepcopy(mlp_a)
    lins_b = [m for m in mlp_b.modules() if isinstance(m, torch.nn.Linear)]
    with torch.no_grad():
        lins_b[2].weight.data.normal_(0.0, 2.0)

    ct_a = build_causal_transformer(
        vocab_size=12, embed_dim=32, num_heads=2, ffn_dim=64, depth=2, max_seq_len=10
    ).to(device=dev, dtype=torch.float16)
    ct_b = copy.deepcopy(ct_a)
    with torch.no_grad():
        for p in list(ct_b.blocks[1].parameters()) + list(ct_b.head.parameters()):
            p.data.normal_(0.0, 1.5)

    mx_a = build_mlp_mixer(
        in_channels=3, image_size=8, patch_size=4, embed_dim=24, depth=1, token_mlp_dim=16, channel_mlp_dim=48, num_classes=4
    ).to(device=dev, dtype=torch.float16)
    mx_b = copy.deepcopy(mx_a)
    with torch.no_grad():
        for p in list(mx_b.head_fc1.parameters()) + list(mx_b.head.parameters()):
            p.data.normal_(0.0, 1.5)

    rnn_a = build_rnn(in_dim=8, hidden_dim=32, readout_dim=32, num_classes=4, alpha=0.5).to(
        device=dev, dtype=torch.float16
    )
    rnn_b = copy.deepcopy(rnn_a)
    with torch.no_grad():
        for p in list(rnn_b.readout_fc.parameters()) + list(rnn_b.head.parameters()):
            p.data.normal_(0.0, 1.5)

    cases = [
        (
            mlp_a,
            mlp_b,
            torch.randn(16, 16, device=dev, dtype=torch.float16),
            torch.randint(0, 4, (16,), device=dev),
            lambda m: [l for l in m.modules() if isinstance(l, torch.nn.Linear)][:2],
        ),
        (
            ct_a,
            ct_b,
            torch.randint(0, 12, (4, 10), device=dev),
            torch.randint(0, 12, (4, 10), device=dev),
            lambda m: [m.token_embed, m.blocks[0].v_proj, m.blocks[0].out_proj, m.blocks[0].ffn_fc1, m.blocks[0].ffn_fc2],
        ),
        (
            mx_a,
            mx_b,
            torch.randn(8, 3, 8, 8, device=dev, dtype=torch.float16),
            torch.randint(0, 4, (8,), device=dev),
            lambda m: [m.patch_embed, m.blocks[0].token_fc1, m.blocks[0].channel_fc2],
        ),
        (
            rnn_a,
            rnn_b,
            torch.randn(8, 10, 8, device=dev, dtype=torch.float16),
            torch.randint(0, 4, (8,), device=dev),
            lambda m: [m.cell],
        ),
    ]
    for m_a, m_b, x_in, y_in, blk0_fn in cases:
        opt_a = SRULPOptimizer(
            m_a, float_dtype="fp16", act_cache_mode="fp8", parallel_mode="block_local", block_local_size=2, lr=0.06, seed=11
        )
        opt_b = SRULPOptimizer(
            m_b, float_dtype="fp16", act_cache_mode="fp8", parallel_mode="block_local", block_local_size=2, lr=0.06, seed=11
        )
        assert opt_a.extra_state_memory_bytes() == 0
        assert opt_a.feedback_memory_bytes() == 0
        m_a.train()
        m_b.train()
        opt_a.forward_step(x_in, y_in)
        opt_b.forward_step(x_in, y_in)
        for la, lb in zip(blk0_fn(m_a), blk0_fn(m_b), strict=True):
            assert torch.equal(la.weight.data, lb.weight.data)
        opt_a.remove_hooks()
        opt_b.remove_hooks()

    # 2. Verify forward_step clears block caches incrementally (peak cache < full model step)
    m_deep = build_mlp(32, (64, 64, 64), 4, activation="leaky_relu").to(device=dev, dtype=torch.float16)
    xd = torch.randn(32, 32, device=dev, dtype=torch.float16)
    yd = torch.randint(0, 4, (32,), device=dev)
    opt_bl = SRULPOptimizer(
        m_deep, float_dtype="fp16", act_cache_mode="fp8", parallel_mode="block_local", block_local_size=2, lr=0.05, seed=5
    )
    m_deep.train()
    opt_bl.forward_step(xd, yd)
    cache_seq = opt_bl.last_cache_bytes
    opt_bl.step(logits=m_deep(xd), target=yd)
    cache_full = opt_bl.last_cache_bytes
    assert 0 < cache_seq < cache_full, f"Expected single-block cache {cache_seq} < full {cache_full}"
    opt_bl.remove_hooks()

    # 3. Convergence on nonlinear XOR
    n_xor = 256
    signs = torch.randint(0, 2, (n_xor, 2), device=dev).float() * 2.0 - 1.0
    y_xor = (signs[:, 0] * signs[:, 1] > 0).long()
    x_xor = (signs.repeat(1, 8) + 0.15 * torch.randn(n_xor, 16, device=dev)).to(torch.float16)
    m_xor = build_mlp(16, (64, 64), 2, activation="leaky_relu").to(device=dev, dtype=torch.float16)
    opt_xor = SRULPOptimizer(
        m_xor,
        float_dtype="fp16",
        act_cache_mode="fp8",
        parallel_mode="block_local",
        block_local_size=2,
        lr=0.08,
        seed=1,
    )
    m_xor.train()
    for _ in range(120):
        opt_xor.forward_step(x_xor, y_xor)
    acc_xor = float((m_xor(x_xor).argmax(dim=-1) == y_xor).float().mean().item())
    opt_xor.remove_hooks()
    assert acc_xor >= 0.95, f"block_local failed XOR ({dev}): {acc_xor}"





