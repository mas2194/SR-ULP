"""Tests for 7-axis SR-ULP telemetry, 16 baselines, report generation, and quick benchmark."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
import torch
import torch.nn.functional as F

transformers = pytest.importorskip("transformers")
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

from experiments.baselines_zoo import (
    ApolloOptimizer,
    Blockwise8BitAdamW,
    DFAAdamWTrainer,
    DynamicLossScaler,
    FactoredAdafactor,
    ForwardForwardTrainer,
    GaLoreAdamW,
    LOMOTrainer,
    MeZOTrainer,
    MuonOptimizer,
    SyntheticGradientsTrainer,
    apply_lora_adapters,
    enable_activation_checkpointing,
)
from experiments.benchmark_rigorous_evaluation import (
    _build_pythia_custom,
    build_method_handle,
)
from gray_ap import (
    AppleSiliconEnergyProfiler,
    IntraStepMPSPeakHook,
    PrecisionSpec,
    SRULPOptimizer,
    StepLatencyTracker,
    audit_autograd_purity,
    capture_experiment_manifest,
    compare_model_representations_cka,
    compute_convergence_kpis,
    compute_flops_and_hw_metrics,
    compute_linear_cka,
    compute_model_checksum,
    compute_pareto_frontiers,
    convert_to_fp8,
    measure_inference_memory,
    measure_strict_memory_breakdown,
    probe_gradient_alignment_and_theory,
    probe_landscape_sharpness_and_hessian,
    probe_numerical_stability,
    probe_picard_convergence,
    profile_step_phases,
    query_macos_task_vm_info,
)


def _device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _mini_pythia(device: torch.device, dtype: torch.dtype = torch.float16, vocab: int = 64, layers: int = 2) -> GPTNeoXForCausalLM:
    torch.manual_seed(0)
    cfg = GPTNeoXConfig(
        vocab_size=vocab,
        hidden_size=32,
        num_hidden_layers=layers,
        num_attention_heads=2,
        intermediate_size=64,
        hidden_act="gelu",
        rotary_pct=0.25,
        max_position_embeddings=64,
        tie_word_embeddings=False,
        use_parallel_residual=True,
        attn_implementation="eager",
    )
    return GPTNeoXForCausalLM(cfg).to(device=device, dtype=dtype)


def test_manifest_and_checksum() -> None:
    dev = _device()
    m1 = _mini_pythia(dev)
    m2 = _mini_pythia(dev)
    s1, n1 = compute_model_checksum(m1)
    s2, n2 = compute_model_checksum(m2)
    assert s1 == s2 and abs(n1 - n2) < 1e-6
    man = capture_experiment_manifest(
        device=dev,
        kernel_backend="auto",
        seeds=[0, 1, 2],
        micro_batch_size=4,
        grad_accum_steps=1,
        seq_len=16,
        eval_interval_tokens=512,
        lr_search_budget=3,
        init_checksum=s1,
        init_l2=n1,
    )
    assert man["effective_batch_size"] == 4
    assert man["effective_tokens_per_step"] == 64
    assert man["seeds"] == [0, 1, 2]


def test_memory_and_vm_info() -> None:
    dev = _device()
    vm = query_macos_task_vm_info()
    assert vm["phys_footprint_bytes"] > 0

    m = _mini_pythia(dev, dtype=torch.float16, vocab=64)
    convert_to_fp8(m, inplace=True)
    opt = SRULPOptimizer(m, float_dtype="fp8", act_cache_mode="fp8", parallel_mode="streaming_block_local", lr=0.05)
    xb = torch.randint(0, 64, (2, 16), device=dev)
    yb = torch.randint(0, 64, (2, 16), device=dev)
    inf = measure_inference_memory(m, xb, dev)
    with IntraStepMPSPeakHook(m, dev) as pk:
        opt.forward_step(xb, yb)
        pk.sample("end")
    mem = measure_strict_memory_breakdown(
        m,
        kind="ap",
        batch_size=2,
        seq_len=16,
        vocab_size=64,
        compute_dtype=torch.float16,
        opt_ap=opt,
        peak_hook=pk,
        inference_peak_mb=inf["inference_peak_mb"],
    )
    opt.remove_hooks()
    assert mem["persistent_bytes_per_param"] < 1.25
    assert mem["analytical_persistent_mb"] > 0
    if dev.type == "mps":
        assert mem["mps_intra_step_peak_mb"] > 0


def test_energy_profiler_and_latency_phases() -> None:
    dev = _device()
    if dev.type == "mps":
        a = torch.randn(1024, 1024, device=dev, dtype=torch.float16)
        with AppleSiliconEnergyProfiler(sample_interval_sec=0.03, track_peak_power=True) as prof:
            for _ in range(15):
                _ = a @ a
            torch.mps.synchronize()
            res = prof.stop(n_steps=15, total_tokens=15 * 1024)
        assert res["telemetry_available"] is True
        assert res["gpu_energy_j"] > 0.0
        assert res["avg_power_w"] > 0.0

    m = _mini_pythia(dev)
    convert_to_fp8(m, inplace=True)
    opt = SRULPOptimizer(m, float_dtype="fp8", act_cache_mode="fp8", lr=0.05)
    xb = torch.randint(0, 64, (2, 16), device=dev)
    yb = torch.randint(0, 64, (2, 16), device=dev)
    phases = profile_step_phases(kind="ap", model=m, xb=xb, yb=yb, device=dev, vocab_size=64, opt_ap=opt, n_steps=2)
    assert phases["forward_ms"] >= 0.0
    assert phases["estimated_kernel_launches"] > 0
    opt.remove_hooks()

    hw_st = compute_flops_and_hw_metrics(
        m, method_kind="ap", batch_size=2, seq_len=16, prec_spec=PrecisionSpec("fp8", "fp16", "fp32", "sr_ulp", "fp8"), is_streaming=True, step_ms=5.0
    )
    assert hw_st["flops_per_token"] > 0 and hw_st["memory_traffic_bytes_per_token"] > 0


def test_stability_audit_alignment_picard_cka_sharpness() -> None:
    dev = _device()
    m = _mini_pythia(dev)
    convert_to_fp8(m, inplace=True)
    opt = SRULPOptimizer(m, float_dtype="fp8", act_cache_mode="fp8", lr=0.08, seed=0)
    xb = torch.randint(0, 64, (4, 16), device=dev)
    yb = torch.randint(0, 64, (4, 16), device=dev)

    audit = audit_autograd_purity(m, lambda: opt.forward_step(xb, yb))
    assert audit["bp_free_verified"] is True
    assert audit["autograd_tensors_observed"] == 0

    stab = probe_numerical_stability(m, lambda: opt.forward_step(xb, yb), opt_ap=opt, restore_after=True)
    assert stab["nan_count"] == 0 and stab["inf_count"] == 0
    assert stab["parameter_update_coverage"] > 0.0
    assert 0.0 <= stab["zero_update_rate"] < 1.0

    loss_fn = lambda lg, y: F.cross_entropy(lg.reshape(-1, 64).float(), y.reshape(-1))
    th = probe_gradient_alignment_and_theory(m, opt, xb, yb, loss_fn=loss_fn, mc_samples=4)
    assert -1.0 <= th["grad_alignment_pre"] <= 1.0
    assert th["post_vs_pre_unbiased_cosine"] > 0.0
    assert len(th["layerwise"]) == len(opt.layers)

    pic = probe_picard_convergence(m, opt, xb, max_iters=4)
    assert pic["supported"] is True and len(pic["residuals"]) >= 1

    m_bp = _mini_pythia(dev)
    cka = compare_model_representations_cka(m, m_bp, xb)
    assert 0.0 <= cka["mean_cka"] <= 1.0
    assert compute_linear_cka(torch.randn(16, 8), torch.randn(16, 8)) >= 0.0

    sharp = probe_landscape_sharpness_and_hessian(m, xb, yb, loss_fn, n_dirs=2, power_iters=2)
    assert sharp["hessian_spectral_norm"] >= 0.0
    opt.remove_hooks()


def test_all_16_baselines_and_lora_invariants() -> None:
    dev = _device()
    xb = torch.randint(0, 64, (4, 16), device=dev)
    yb = torch.randint(0, 64, (4, 16), device=dev)
    build_fn = lambda dt: _mini_pythia(dev, dtype=dt, vocab=64, layers=2)

    all_ids = [
        "bp_adamw_fp32",
        "bp_adamw_bf16_amp",
        "bp_adamw_fp16_amp",
        "bp_adamw_fp16",
        "bp_sgd_fp16",
        "bp_activation_checkpointing",
        "adamw_8bit",
        "adafactor",
        "muon",
        "galore",
        "apollo",
        "lomo",
        "mezo",
        "dfa_adamw",
        "forward_forward",
        "synthetic_gradients",
    ]
    for mid in all_ids:
        h = build_method_handle(mid, build_fn, lr=(1e-3 if mid not in ("bp_sgd_fp16", "lomo") else 0.03), device=dev, vocab_size=64)
        lg, lv = h.step_batch(xb, yb)
        assert torch.isfinite(lg).all(), f"{mid} produced non-finite logits"
        assert lv > 0.0
        if mid == "lomo":
            assert all(p.grad is None for p in h.model.parameters())
        if mid == "adamw_8bit":
            opt_b = sum(int(v.numel()) * int(v.element_size()) for st in h.opt_bp.state.values() for v in st.values() if isinstance(v, torch.Tensor))
            p_b = sum(int(p.numel()) for p in h.model.parameters())
            assert opt_b < p_b * 2.5
        h.cleanup()

    # LoRA / QLoRA-FP8 base weight immutability check
    m_ql = _mini_pythia(dev, dtype=torch.float16, vocab=64)
    convert_to_fp8(m_ql, inplace=True)
    tr_p = apply_lora_adapters(m_ql, rank=4, alpha=8.0, fp8_adapters=False)
    base_before = m_ql.gpt_neox.layers[0].attention.query_key_value.base.weight.detach().clone()
    opt_ql = torch.optim.AdamW(tr_p, lr=1e-3, eps=1e-4)
    opt_ql.zero_grad(set_to_none=True)
    lg_q = m_ql(xb, use_cache=False).logits
    F.cross_entropy(lg_q.reshape(-1, 64).float(), yb.reshape(-1)).backward()
    opt_ql.step()
    base_after = m_ql.gpt_neox.layers[0].attention.query_key_value.base.weight.detach()
    assert torch.equal(base_before.view(torch.uint8), base_after.view(torch.uint8))


def test_kpis_and_pareto_helper() -> None:
    traj = [
        {"tokens": 0.0, "time_sec": 0.0, "flops": 0.0, "energy_j": 0.0, "val_loss": 10.0},
        {"tokens": 1000.0, "time_sec": 1.0, "flops": 1e9, "energy_j": 5.0, "val_loss": 7.0},
    ]
    k = compute_convergence_kpis(traj, [7.5], peak_mem_mb=20.0)
    assert k["tgt_7.50"]["reached"] is True
    assert 0.5 < k["tgt_7.50"]["time_sec"] < 1.0
    pf = compute_pareto_frontiers(
        [
            {"name": "a", "best_val_loss": 7.0, "live_peak_mb": 20.0, "kpis": k},
            {"name": "b", "best_val_loss": 7.5, "live_peak_mb": 40.0, "kpis": k},
        ],
        target_loss_key="tgt_7.50",
    )
    assert pf["pareto_2d_loss_vs_mem"] == ["a"]


def test_quick_benchmark_and_12_svgs_end_to_end() -> None:
    root = Path(__file__).resolve().parent.parent
    subprocess.run(
        [sys.executable, "experiments/benchmark_rigorous_evaluation.py", "--profile", "quick"],
        cwd=str(root),
        check=True,
        timeout=300.0,
    )
    subprocess.run(
        [sys.executable, "experiments/generate_rigorous_report.py"],
        cwd=str(root),
        check=True,
        timeout=30.0,
    )
    res_json = root / "results" / "rigorous_evaluation_results.json"
    assert res_json.exists()
    data = json.loads(res_json.read_text(encoding="utf-8"))
    assert data["checklist_31"]["passed"] == 31
    fig_dir = root / "results" / "figures"
    svgs = list(fig_dir.glob("*.svg"))
    assert len(svgs) == 12
    for sf in svgs:
        assert "<svg" in sf.read_text(encoding="utf-8")
    assert (root / "results" / "rigorous_evaluation_report.html").exists()
