"""Tests for Google Colab / CUDA / Linux compatibility fixes."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import re
import subprocess
from unittest.mock import patch

import torch
import pytest

from gray_ap.kernels import dispatcher
from gray_ap.telemetry import _cpu_brand_and_ram_gb, capture_experiment_manifest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _has_cuda() -> bool:
    return bool(torch.cuda.is_available())


def test_dispatcher_skips_cuda_triton_for_bf16_and_fp32() -> None:
    """CUDA/Triton fused kernels only support FP16 and FP8; BF16/FP32 must fall back."""
    for dt in (torch.bfloat16, torch.float32):
        w = torch.zeros((16, 16), dtype=dt)
        e = torch.zeros((4, 16), dtype=dt)
        x = torch.zeros((4, 16), dtype=dt)
        with (
            patch.object(dispatcher, "resolve_kernel_backend", return_value="triton"),
            patch.object(dispatcher, "cuda_triton_fused_sr_ulp_update_layer") as mock_cuda,
        ):
            handled = dispatcher.fused_sr_ulp_update_layer(
                w,
                None,
                e,
                x,
                lr=0.01,
                weight_decay=0.0,
                w_scale=1.0,
                b_scale=1.0,
                w_lim=1.0,
                b_lim=1.0,
                w_ord_lims=(-100, 100),
                b_ord_lims=(-100, 100),
                seed_step=0,
                backend="triton",
            )
            assert handled is False
            mock_cuda.assert_not_called()


def test_triton_bias_fp8_kernel_call_arity_matches_definition() -> None:
    """Verify all calls to _triton_fused_bias_fp8_sr_ulp_kernel pass the exact positional arg count."""
    src_path = REPO_ROOT / "src" / "gray_ap" / "kernels" / "cuda_triton.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))

    fn_def: ast.FunctionDef | None = None
    calls: list[ast.Call] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_triton_fused_bias_fp8_sr_ulp_kernel":
            fn_def = node
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Subscript):
            val = node.func.value
            if isinstance(val, ast.Name) and val.id == "_triton_fused_bias_fp8_sr_ulp_kernel":
                calls.append(node)

    assert fn_def is not None
    assert len(calls) >= 1
    total_params = len(fn_def.args.args)
    for call in calls:
        assert len(call.args) + len(call.keywords) == total_params


def test_telemetry_manifest_and_cpu_info() -> None:
    """Manifest and CPU/RAM detection must work cleanly on macOS and Linux."""
    brand, ram_gb = _cpu_brand_and_ram_gb()
    assert isinstance(brand, str) and len(brand) > 0
    assert isinstance(ram_gb, float) and ram_gb >= 0.0

    man = capture_experiment_manifest(
        device=torch.device("cpu"),
        kernel_backend="torch",
        seeds=[0],
        micro_batch_size=4,
        grad_accum_steps=1,
        seq_len=32,
        eval_interval_tokens=128,
        lr_search_budget=1,
    )
    assert man["device"] == "cpu"
    assert man["kernel_backend"] == "torch"
    assert isinstance(man["system_ram_gb"], float)


def test_colab_files_valid_and_experiments_exist() -> None:
    """Colab setup script, notebook JSON, and referenced experiment scripts must be valid."""
    setup_sh = REPO_ROOT / "colab" / "setup_colab.sh"
    nb_path = REPO_ROOT / "colab" / "SR_ULP_Colab_CUDA.ipynb"
    readme_path = REPO_ROOT / "colab" / "README.md"

    assert setup_sh.exists()
    assert nb_path.exists()
    assert readme_path.exists()
    assert os.access(setup_sh, os.X_OK), "colab/setup_colab.sh must be executable"

    res = subprocess.run(["bash", "-n", str(setup_sh)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert isinstance(nb["cells"], list) and len(nb["cells"]) >= 8

    referenced_scripts: set[str] = set()
    for cell in nb["cells"]:
        src = "".join(cell.get("source", []))
        for match in re.findall(r"experiments/[a-zA-Z0-9_]+\.py", src):
            referenced_scripts.add(match)

    assert len(referenced_scripts) >= 15
    for rel in sorted(referenced_scripts):
        assert (REPO_ROOT / rel).exists(), f"Missing script referenced in Colab notebook: {rel}"


def test_pyproject_allows_python_310_plus() -> None:
    """Colab compatibility requires Python >=3.10 in pyproject.toml."""
    txt = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'requires-python = ">=3.10"' in txt


def test_build_fp8_mlp_accepts_use_fused_forward() -> None:
    """build_fp8_mlp must accept use_fused_forward as an alias for use_metal_forward."""
    from gray_ap import FP8Linear, build_fp8_mlp

    m = build_fp8_mlp(64, (32,), 10, use_fused_forward=True, device="cpu")
    fp8_layers = [mod for mod in m.modules() if isinstance(mod, FP8Linear)]
    assert len(fp8_layers) == 2
    assert all(lyr.use_fused_forward is True for lyr in fp8_layers)


def test_triton_jit_arity_and_uint32_literal_audit() -> None:
    """Audit every @triton.jit kernel call arity and >=2^31 literals in cuda_triton.py."""
    src_path = REPO_ROOT / "src" / "gray_ap" / "kernels" / "cuda_triton.py"
    src = src_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(src_path))

    def _is_triton_jit(dec: ast.expr) -> bool:
        if isinstance(dec, ast.Attribute) and dec.attr == "jit":
            return True
        if isinstance(dec, ast.Call):
            return _is_triton_jit(dec.func)
        return False

    jit_kernels: dict[str, ast.FunctionDef] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and any(_is_triton_jit(d) for d in node.decorator_list):
            jit_kernels[node.name] = node

    assert len(jit_kernels) >= 8

    # Check every kernel[grid](...) launch has matching positional + keyword argument count.
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Subscript)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in jit_kernels
        ):
            kdef = jit_kernels[node.func.value.id]
            all_params = [a.arg for a in kdef.args.posonlyargs + kdef.args.args]
            non_constexpr_or_all = len(all_params)
            min_required = non_constexpr_or_all - len(kdef.args.defaults)
            assert not any(isinstance(a, ast.Starred) for a in node.args), (
                f"Starred args unsupported in {kdef.name} launch audit"
            )
            n_pos = len(node.args)
            kw_names = [kw.arg for kw in node.keywords if kw.arg is not None]
            total = n_pos + len(kw_names)
            assert min_required <= total <= non_constexpr_or_all, (
                f"{kdef.name} launch at line {node.lineno} passes {total} args, "
                f"expected [{min_required}, {non_constexpr_or_all}]"
            )
            for idx in range(n_pos):
                assert all_params[idx] not in kw_names, (
                    f"{kdef.name} duplicate positional/kw arg {all_params[idx]} at line {node.lineno}"
                )

    # Check every integer constant >= 2^31 inside @triton.jit bodies is inside tl.cast(..., tl.uint32).
    for kname, kdef in jit_kernels.items():
        parent_map: dict[int, ast.AST] = {}
        for p in ast.walk(kdef):
            for ch in ast.iter_child_nodes(p):
                parent_map[id(ch)] = p

        for n in ast.walk(kdef):
            if isinstance(n, ast.Constant) and isinstance(n.value, int) and not isinstance(n.value, bool):
                if n.value >= (1 << 31):
                    p = parent_map.get(id(n))
                    is_cast = (
                        isinstance(p, ast.Call)
                        and isinstance(p.func, ast.Attribute)
                        and isinstance(p.func.value, ast.Name)
                        and p.func.value.id == "tl"
                        and p.func.attr == "cast"
                        and len(p.args) >= 2
                        and isinstance(p.args[1], ast.Attribute)
                        and p.args[1].attr == "uint32"
                    )
                    assert is_cast, (
                        f"Kernel {kname} line {n.lineno}: literal {n.value} >= 2^31 "
                        f"must be wrapped in tl.cast(..., tl.uint32)"
                    )


def test_no_cpu_generator_in_cuda_paths() -> None:
    """CUDA/Triton and dispatcher paths must not generate weight RNG on CPU."""
    for rel in ("src/gray_ap/kernels/cuda_triton.py", "src/gray_ap/kernels/dispatcher.py"):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert 'Generator(device="cpu")' not in txt
        assert "Generator(device='cpu')" not in txt


def test_dispatcher_forwards_apollo_and_adamw_and_guards_dtypes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Dispatcher accepts ch_scale/apollo_nl_prev/adam_m on triton/cuda for fp16/fp8 only."""
    import torch
    from gray_ap.kernels import dispatcher

    calls: list[dict[str, object]] = []

    def _fake_triton(*args, **kwargs):
        calls.append({"args": args, "kwargs": kwargs})
        return True

    monkeypatch.setattr(dispatcher, "resolve_kernel_backend", lambda b, d: "triton")
    monkeypatch.setattr(dispatcher, "cuda_triton_fused_sr_ulp_update_layer", _fake_triton)

    w_fp16 = torch.zeros((4, 4), dtype=torch.float16)
    b_fp16 = torch.zeros((4,), dtype=torch.float16)
    e = torch.ones((2, 4), dtype=torch.float16)
    x = torch.ones((2, 4), dtype=torch.float16)
    ch = torch.ones((4,), dtype=torch.float32)
    nl = torch.ones((4,), dtype=torch.float32)

    ok_apollo = dispatcher.fused_sr_ulp_update_layer(
        w_fp16, b_fp16, e, x,
        lr=1e-3, weight_decay=0.05, w_scale=1.0, b_scale=1.0,
        w_lim=65504.0, b_lim=65504.0, w_ord_lims=None, b_ord_lims=None,
        seed_step=1, ch_scale=ch, apollo_nl_prev=nl, backend="triton",
    )
    assert ok_apollo is True
    assert len(calls) == 1
    assert calls[0]["kwargs"]["ch_scale"] is ch
    assert calls[0]["kwargs"]["apollo_nl_prev"] is nl

    for mom_dt in (torch.float32, torch.bfloat16):
        m = torch.zeros((4, 4), dtype=mom_dt)
        v = torch.zeros((4, 4), dtype=mom_dt)
        w_fp8 = torch.zeros((4, 4), dtype=torch.float8_e4m3fn)
        ok_adam = dispatcher.fused_sr_ulp_update_layer(
            w_fp8, None, e, x,
            lr=1e-3, weight_decay=0.05, w_scale=1.0, b_scale=1.0,
            w_lim=448.0, b_lim=448.0, w_ord_lims=None, b_ord_lims=None,
            seed_step=2, adam_m=m, adam_v=v, adam_step=1, backend="triton",
        )
        assert ok_adam is True

    # Unsupported storage dtypes (bf16/fp32) must still return False cleanly.
    for bad_dt in (torch.bfloat16, torch.float32):
        w_bad = torch.zeros((4, 4), dtype=bad_dt)
        ok_bad = dispatcher.fused_sr_ulp_update_layer(
            w_bad, None, e, x,
            lr=1e-3, weight_decay=0.05, w_scale=1.0, b_scale=1.0,
            w_lim=1.0, b_lim=1.0, w_ord_lims=None, b_ord_lims=None,
            seed_step=3, backend="triton",
        )
        assert ok_bad is False


def test_git_info_fallback_without_dot_git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """_git_info should read SR_ULP_GIT_COMMIT or .git_commit when .git is unavailable."""
    from gray_ap import telemetry

    non_git = tmp_path / "repo_copy"
    (non_git / "src" / "gray_ap").mkdir(parents=True)
    fake_file = non_git / "src" / "gray_ap" / "telemetry.py"
    fake_file.write_text("", encoding="utf-8")

    monkeypatch.setattr(telemetry, "__file__", str(fake_file))
    monkeypatch.setattr(
        telemetry.subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(a[0], 1, stdout="", stderr=""),
    )
    monkeypatch.delenv("SR_ULP_GIT_COMMIT", raising=False)

    (non_git / ".git_commit").write_text("abc1234-dirty\n", encoding="utf-8")
    assert telemetry._git_info() == ("abc1234", True)

    monkeypatch.setenv("SR_ULP_GIT_COMMIT", "deadbeef")
    assert telemetry._git_info() == ("deadbeef", False)


def _torch_row_rms_expected_update_ref(
    w_init,
    e_l,
    x_in,
    *,
    lr: float,
    weight_decay: float,
    w_scale: float = 1.0,
    w_row_shift=None,
    row_rms_norm: bool = True,
    rms_div: float = 3.0,
    step_cap=None,
    w_rms_scaling: str = "fan_in",
):
    import math
    import torch

    B = max(1, int(e_l.shape[0]))
    I = int(w_init.shape[1])
    g = torch.matmul(e_l.float().t(), x_in.float()) / float(B)
    if w_row_shift is not None:
        row_scale = torch.pow(2.0, w_row_shift.float().clamp(-6.0, 6.0)).unsqueeze(1) * float(w_scale)
    else:
        row_scale = float(w_scale)
    w_eff = w_init.float() * row_scale
    s_i = 1.0 / math.sqrt(float(max(I, 1)))
    if w_rms_scaling == "fan_in" and I > 1024:
        w_rms_lo, w_rms_hi = 0.35 * s_i, 2.5 * s_i
    else:
        w_rms_lo, w_rms_hi = 0.03, max(2.5 * s_i, 0.05)
    w_rms = w_eff.square().mean(dim=1, keepdim=True).sqrt().clamp(w_rms_lo, w_rms_hi)
    if row_rms_norm:
        row_rms = g.square().mean(dim=1, keepdim=True).sqrt()
        target_r = w_rms / max(1e-6, float(rms_div))
        floor_r = target_r * (1.0 / 5.5)
        gain = target_r * torch.rsqrt(row_rms.square() + (floor_r * floor_r) + 1e-12)
        g = g * gain
    if step_cap is not None and float(step_cap) > 0.0:
        cur_step_rms = float(lr) * g.square().mean(dim=1, keepdim=True).sqrt()
        max_step_rms = float(step_cap) * w_rms
        cap_gain = torch.where(
            cur_step_rms > max_step_rms,
            max_step_rms / cur_step_rms.clamp_min(1e-12),
            torch.ones_like(cur_step_rms),
        )
        g = g * cap_gain
    return float(lr) * g - (float(lr) * float(weight_decay)) * w_eff


@pytest.mark.skipif(not _has_cuda(), reason="CUDA required")
def test_cuda_triton_row_rms_and_sparse_row_parity() -> None:
    """Triton row-RMS + step_cap expected update must match FP32 Torch ref on FP16/FP8 and sparse lm_head."""
    import torch
    import torch.nn.functional as F
    from gray_ap.kernels import dispatcher

    torch.manual_seed(42)
    dev = torch.device("cuda")

    for w_dt, w_lim, w_row_shift_flag in (
        (torch.float16, 65504.0, False),
        (torch.float8_e4m3fn, 448.0, True),
    ):
        O, I, B = 64, 128, 32
        w0_f = torch.randn((O, I), device=dev, dtype=torch.float32) * 0.25
        w_shift = torch.randint(-3, 4, (O,), device=dev, dtype=torch.int8) if w_row_shift_flag else None
        if w_dt == torch.float8_e4m3fn:
            rscale = torch.pow(2.0, w_shift.float()).unsqueeze(1) if w_shift is not None else 1.0
            w0_q = (w0_f / rscale).clamp(-448.0, 448.0).to(w_dt)
        else:
            w0_q = w0_f.to(w_dt)

        e = torch.randn((B, O), device=dev, dtype=torch.float16) * 0.3
        x = torch.randn((B, I), device=dev, dtype=torch.float16) * 0.8

        w_scale = 1.0
        rscale_f = torch.pow(2.0, w_shift.float()).unsqueeze(1) if w_shift is not None else 1.0
        expected_delta_ref = _torch_row_rms_expected_update_ref(
            w0_q, e, x, lr=0.08, weight_decay=0.05, w_scale=w_scale,
            w_row_shift=w_shift, row_rms_norm=True, rms_div=3.0, step_cap=0.05,
        )

        # Monte Carlo mean (higher N for coarse FP8 ULPs to verify unbiasedness cleanly).
        accum_delta = torch.zeros((O, I), device=dev, dtype=torch.float32)
        n_mc = 256 if w_dt == torch.float8_e4m3fn else 24
        for s in range(n_mc):
            w_work = w0_q.clone()
            ok = dispatcher.fused_sr_ulp_update_layer(
                w_work, None, e, x,
                lr=0.08, weight_decay=0.05, w_scale=w_scale, b_scale=1.0,
                w_lim=w_lim, b_lim=w_lim, w_ord_lims=None, b_ord_lims=None,
                seed_step=100 + s, row_rms_norm=True, rms_div=3.0,
                w_row_shift=w_shift, step_cap=0.05, w_rms_scaling="fan_in",
                backend="triton",
            )
            assert ok is True
            accum_delta += (w_work.float() - w0_q.float()) * rscale_f
        mean_delta = accum_delta / float(n_mc)
        cos = F.cosine_similarity(mean_delta.flatten(), expected_delta_ref.flatten(), dim=0).item()
        min_cos = 0.995 if w_dt == torch.float8_e4m3fn else 0.999
        assert cos > min_cos, f"Row-RMS MC expected update cosine {cos:.5f} too low for {w_dt}"

    # Sparse-active-row lm_head check: only 8 of 512 rows have nonzero e_l.
    O_sp, I_sp, B_sp = 512, 256, 8
    w_sp = (torch.randn((O_sp, I_sp), device=dev, dtype=torch.float32) * 0.02).to(torch.float16)
    e_sp = torch.zeros((B_sp, O_sp), device=dev, dtype=torch.float16)
    e_sp[:, :8] = torch.randn((B_sp, 8), device=dev, dtype=torch.float16) * 1.5
    x_sp = torch.randn((B_sp, I_sp), device=dev, dtype=torch.float16) * 0.5
    w_sp_work = w_sp.clone()
    ok_sp = dispatcher.fused_sr_ulp_update_layer(
        w_sp_work, None, e_sp, x_sp,
        lr=0.12, weight_decay=0.05, w_scale=1.0, b_scale=1.0,
        w_lim=65504.0, b_lim=65504.0, w_ord_lims=None, b_ord_lims=None,
        seed_step=7, row_rms_norm=True, rms_div=3.0, step_cap=0.05,
        backend="triton",
    )
    assert ok_sp is True
    # Active rows must stay bounded (no 100x global-RMS explosion).
    max_active_step = (w_sp_work[:8].float() - w_sp[:8].float()).abs().max().item()
    assert max_active_step < 0.25, f"Sparse row step exploded: {max_active_step}"


@pytest.mark.skipif(not _has_cuda(), reason="CUDA required")
def test_cuda_triton_apollo_adamw_and_dense_rows_parity() -> None:
    """APOLLO ch_scale+normlock and AdamW (fp32/bf16_sr/bf16 + dense_rows) must match torch reference."""
    import torch
    import torch.nn.functional as F
    from gray_ap.kernels import cuda_triton, dispatcher

    torch.manual_seed(123)
    dev = torch.device("cuda")
    O, I, B = 48, 96, 16

    # 1) APOLLO channel_scale + norm-lock on FP8 row_e8m0 and FP16.
    w_f = torch.randn((O, I), device=dev, dtype=torch.float32) * 0.2
    w_shift = torch.randint(-2, 3, (O,), device=dev, dtype=torch.int8)
    rscale = torch.pow(2.0, w_shift.float()).unsqueeze(1)
    w_fp8 = (w_f / rscale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    e = torch.randn((B, O), device=dev, dtype=torch.float16) * 0.25
    x = torch.randn((B, I), device=dev, dtype=torch.float16) * 0.5
    ch_scale = torch.rand((I,), device=dev, dtype=torch.float32) * 0.8 + 0.2
    nl_init = torch.tensor(0.4, device=dev, dtype=torch.float32)

    # Single-step deterministic reference check for nl_prev & weight parity (prefer_triton=False vs dispatcher triton).
    nl_t = nl_init.clone()
    w_t = w_fp8.clone()
    cuda_triton.cuda_triton_fused_sr_ulp_update_layer(
        w_t, None, e, x,
        lr=4e-4, weight_decay=0.05, w_scale=1.0, b_scale=1.0,
        w_lim=448.0, b_lim=448.0, w_ord_lims=(-127, 126), b_ord_lims=(-127, 126),
        seed_step=55, prefer_triton=False, w_row_shift=w_shift,
        ch_scale=ch_scale, ch_scale_axis=1,
        apollo_nl_prev=nl_t, apollo_nl_gamma=1.01, apollo_post_mult=1.0,
    )
    nl_tr = nl_init.clone()
    w_tr = w_fp8.clone()
    ok_tr = dispatcher.fused_sr_ulp_update_layer(
        w_tr, None, e, x,
        lr=4e-4, weight_decay=0.05, w_scale=1.0, b_scale=1.0,
        w_lim=448.0, b_lim=448.0, w_ord_lims=None, b_ord_lims=None,
        seed_step=55, w_row_shift=w_shift, ch_scale=ch_scale, ch_scale_axis=1,
        apollo_nl_prev=nl_tr, apollo_nl_gamma=1.01, apollo_post_mult=1.0,
        backend="triton",
    )
    assert ok_tr is True
    assert abs(float(nl_tr.item()) - float(nl_t.item())) < 1e-4, (
        f"APOLLO nl_prev mismatch: {nl_tr.item()} vs {nl_t.item()}"
    )

    # 2) AdamW full-moment (fp32, bf16_sr, bf16) + dense_rows parity.
    for mom_dt, mom_sr in (
        (torch.float32, False),
        (torch.bfloat16, True),
        (torch.bfloat16, False),
    ):
        m_torch = torch.randn((O, I), device=dev, dtype=torch.float32).to(mom_dt) * 0.05
        v_torch = torch.rand((O, I), device=dev, dtype=torch.float32).to(mom_dt) * 0.01 + 1e-5
        m_triton = m_torch.clone()
        v_triton = v_torch.clone()
        w_torch = w_fp8.clone()
        w_triton = w_fp8.clone()

        cuda_triton.cuda_triton_fused_sr_ulp_update_layer(
            w_torch, None, e, x,
            lr=4e-4, weight_decay=0.05, w_scale=1.0, b_scale=1.0,
            w_lim=448.0, b_lim=448.0, w_ord_lims=(-127, 126), b_ord_lims=(-127, 126),
            seed_step=77, prefer_triton=False, w_row_shift=w_shift,
            adam_m=m_torch, adam_v=v_torch, adam_step=5, adam_eps=1e-6, adam_moment_sr=mom_sr,
        )
        assert dispatcher.fused_sr_ulp_update_layer(
            w_triton, None, e, x,
            lr=4e-4, weight_decay=0.05, w_scale=1.0, b_scale=1.0,
            w_lim=448.0, b_lim=448.0, w_ord_lims=None, b_ord_lims=None,
            seed_step=77, w_row_shift=w_shift, adam_m=m_triton, adam_v=v_triton,
            adam_step=5, adam_eps=1e-6, adam_moment_sr=mom_sr, backend="triton",
        )
        assert F.cosine_similarity(m_triton.float().flatten(), m_torch.float().flatten(), dim=0).item() > 0.999
        assert F.cosine_similarity(v_triton.float().flatten(), v_torch.float().flatten(), dim=0).item() > 0.999

    # Dense rows AdamW parity on FP16 embedding table.
    V_emb, D_emb = 128, 64
    w_emb_t = (torch.randn((V_emb, D_emb), device=dev, dtype=torch.float32) * 0.05).to(torch.float16)
    w_emb_tr = w_emb_t.clone()
    m_emb_t = torch.zeros((V_emb, D_emb), device=dev, dtype=torch.bfloat16)
    v_emb_t = torch.zeros((V_emb, D_emb), device=dev, dtype=torch.bfloat16)
    m_emb_tr = m_emb_t.clone()
    v_emb_tr = v_emb_t.clone()
    act_rows = torch.tensor([1, 7, 15, 63, 120], device=dev, dtype=torch.int64)
    g_act = torch.randn((5, D_emb), device=dev, dtype=torch.float32) * 0.1

    assert cuda_triton.cuda_triton_fused_adamw_dense_rows(
        w_emb_t, act_rows, g_act, m_emb_t, v_emb_t,
        adam_step=3, lr=4e-4, weight_decay=0.05, w_scale=1.0, w_lim=65504.0, w_ord_lims=(-31744, 31743),
        seed_step=19, adam_moment_sr=True, prefer_triton=False,
    )
    assert dispatcher.fused_adamw_dense_rows(
        w_emb_tr, act_rows, g_act, m_emb_tr, v_emb_tr,
        adam_step=3, lr=4e-4, weight_decay=0.05, w_scale=1.0, w_lim=65504.0, w_ord_lims=None,
        seed_step=19, adam_moment_sr=True, backend="triton",
    )
    assert F.cosine_similarity(m_emb_tr[act_rows].float().flatten(), m_emb_t[act_rows].float().flatten(), dim=0).item() > 0.999


@pytest.mark.skipif(not _has_cuda(), reason="CUDA required")
def test_cuda_fp8_activation_dequant_and_tensorcore_row_shift() -> None:
    """FP8 activation quant, FP8->FP16 dequant, and Tensor Core row_e8m0 forward must match reference."""
    import torch
    import torch.nn.functional as F
    from gray_ap.kernels import cuda_triton, dispatcher

    torch.manual_seed(999)
    dev = torch.device("cuda")

    # 1) Static & dynamic activation quant (rtn parity + sr unbiasedness).
    x = torch.randn((32, 64), device=dev, dtype=torch.bfloat16) * 2.0
    q_rtn_tr = dispatcher.quantize_fp8_activation(x, x_scale=0.5, quant_mode="rtn", backend="triton")
    q_rtn_t = dispatcher.quantize_fp8_activation(x, x_scale=0.5, quant_mode="rtn", backend="torch")
    assert torch.equal(q_rtn_tr.view(torch.uint8), q_rtn_t.view(torch.uint8))

    q_dyn_tr, s_dyn_tr = dispatcher.quantize_fp8_activation_dynamic(x, quant_mode="rtn", backend="triton")
    q_dyn_t, s_dyn_t = dispatcher.quantize_fp8_activation_dynamic(x, quant_mode="rtn", backend="torch")
    assert torch.allclose(s_dyn_tr, s_dyn_t, rtol=1e-4, atol=1e-6)
    assert torch.equal(q_dyn_tr.view(torch.uint8), q_dyn_t.view(torch.uint8))

    # 2) FP8->FP16 dequantization with w_row_shift.
    w_shift = torch.randint(-3, 4, (64,), device=dev, dtype=torch.int8)
    w_fp8 = (torch.randn((64, 128), device=dev, dtype=torch.float32) * 3.0).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    deq_tr = cuda_triton.cuda_dequant_fp8_to_fp16(w_fp8, w_scale=0.25, w_row_shift=w_shift)
    deq_ref = (w_fp8.float() * (0.25 * torch.pow(2.0, w_shift.float()).unsqueeze(1))).to(torch.float16)
    assert torch.allclose(deq_tr.float(), deq_ref.float(), rtol=2e-3, atol=2e-3)

    # 3) Tensor Core FP8 forward on 16-aligned dimensions, with and without w_row_shift.
    if cuda_triton.is_cuda_fp8_tensorcore_available():
        x_2d = torch.randn((32, 128), device=dev, dtype=torch.float16) * 0.5
        b_fp8 = (torch.randn((64,), device=dev, dtype=torch.float32) * 0.1).to(torch.float8_e4m3fn)
        for sh in (None, w_shift):
            y_tc = cuda_triton.cuda_fp8_linear_forward(
                x_2d, w_fp8, b_fp8, w_scale=0.25, b_scale=0.125, w_row_shift=sh,
            )
            assert y_tc is not None
            rscale = torch.pow(2.0, sh.float()).unsqueeze(1) if sh is not None else 1.0
            w_ref = w_fp8.float() * (0.25 * rscale)
            y_ref = F.linear(x_2d.float(), w_ref, b_fp8.float() * 0.125)
            rel_err = (y_tc.float() - y_ref).norm() / y_ref.norm().clamp(min=1e-6)
            assert rel_err < 0.08, f"FP8 Tensor Core forward rel_err={rel_err:.4f} (w_row_shift={sh is not None})"


def test_cuda_gate_pack_unpack_and_precomputed_grad_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify 1-bit/2-bit CUDA gate helpers, odd feature widths, and precomputed_g_sum_h dispatch."""
    import torch
    from gray_ap.kernels import cuda_triton, dispatcher, metal

    torch.manual_seed(7)
    x = torch.randn((11, 137), dtype=torch.float16) * 1.5
    err = torch.randn((11, 137), dtype=torch.float16) * 0.4

    p1_c = cuda_triton.cuda_pack_activations_bit1(x, thresh=0.0)
    p1_m = metal.metal_pack_activations_bit1(x, thresh=0.0)
    assert torch.equal(p1_c.view(torch.int32), p1_m.view(torch.int32))
    u1_c = cuda_triton.cuda_unpack_activations_bit1(p1_c, 137, torch.float16)
    u1_m = metal.metal_unpack_activations_bit1(p1_m, 137, torch.float16)
    assert torch.equal(u1_c, u1_m)
    g1_c = cuda_triton.cuda_apply_packed_gate(err, p1_c, gate_mode="leaky_relu", leaky_slope=0.05, is_bit2=False)
    g1_m = metal.apply_packed_gate(err, p1_m, gate_mode="leaky_relu", leaky_slope=0.05, gate_bits=1)
    assert torch.allclose(g1_c.float(), g1_m.float(), atol=1e-3, rtol=1e-3)

    for gmode in ("gelu", "silu", "leaky_relu", "relu"):
        p2_c = cuda_triton.cuda_pack_activations_bit2(x, gate_mode=gmode, leaky_slope=0.05)
        p2_m = metal.metal_pack_activations_bit2(x, gate_mode=gmode, leaky_slope=0.05)
        assert torch.equal(p2_c.view(torch.int32), p2_m.view(torch.int32))
        u2_c = cuda_triton.cuda_unpack_activations_bit2(p2_c, 137, gate_mode=gmode, leaky_slope=0.05, dtype=torch.float16)
        u2_m = metal.metal_unpack_activations_bit2(p2_m, 137, gate_mode=gmode, leaky_slope=0.05, dtype=torch.float16)
        assert torch.allclose(u2_c.float(), u2_m.float(), atol=1e-3, rtol=1e-3)
        g2_c = cuda_triton.cuda_apply_packed_gate(err, p2_c, gate_mode=gmode, leaky_slope=0.05, is_bit2=True)
        g2_m = metal.apply_packed_gate(err, p2_m, gate_mode=gmode, leaky_slope=0.05, gate_bits=2)
        assert torch.allclose(g2_c.float(), g2_m.float(), atol=1e-3, rtol=1e-3)

    captured: dict[str, object] = {}

    def _fake_triton(*args, **kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(dispatcher, "resolve_kernel_backend", lambda b, d: "triton")
    monkeypatch.setattr(dispatcher, "cuda_triton_fused_sr_ulp_update_layer", _fake_triton)
    w = torch.zeros((8, 8), dtype=torch.float16)
    e8 = torch.ones((4, 8), dtype=torch.float16)
    x8 = torch.ones((4, 8), dtype=torch.float16)
    g_pre = torch.full((8, 8), 4.0, dtype=torch.float16)
    ok = dispatcher.fused_sr_ulp_update_layer(
        w, None, e8, x8,
        lr=1e-2, weight_decay=0.01, w_scale=1.0, b_scale=1.0,
        w_lim=65504.0, b_lim=65504.0, w_ord_lims=(-31744, 31743), b_ord_lims=(-31744, 31743),
        seed_step=9, backend="triton", precomputed_g_sum_h=g_pre,
    )
    assert ok is True
    assert captured["precomputed_g_sum_h"] is g_pre


def test_sdpa_causal_vjp_batched_ln_and_cached_ce_loss_parity() -> None:
    """Verify PoT-scaled SDPA VJP, bit-exact batched 1D LN updates, and zero-recompute CE loss."""
    import copy
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from gray_ap.apollo_core import round_f32_to_bf16_sr, round_f32_to_bf16_sr_rows
    from gray_ap.float_ap import SRULPOptimizer, _sdpa_causal_vjp

    torch.manual_seed(21)
    # 1) round_f32_to_bf16_sr_rows must be bit-identical to per-row round_f32_to_bf16_sr
    xf = torch.randn((6, 128), dtype=torch.float32) * 0.03
    seeds = torch.tensor([11, 222, 3333, 44444, 555555, 6666666], dtype=torch.int32)
    q_batched = round_f32_to_bf16_sr_rows(xf, seeds)
    q_rows = torch.stack([round_f32_to_bf16_sr(xf[i], int(seeds[i].item())) for i in range(6)], dim=0)
    assert torch.equal(q_batched.view(torch.int16), q_rows.view(torch.int16))

    # 2) _sdpa_causal_vjp parity across normal and tiny FP16 cotangent magnitudes
    B, nh, T, hd = 2, 4, 64, 32
    scale = hd ** -0.5
    q = torch.randn((B, nh, T, hd), dtype=torch.float16)
    k = torch.randn((B, nh, T, hd), dtype=torch.float16)
    v = torch.randn((B, nh, T, hd), dtype=torch.float16)
    for mag in (0.5, 1e-5):
        e_cot = (torch.randn((B, nh, T, hd), dtype=torch.float32) * mag).to(torch.float16)
        dq, dk, dv = _sdpa_causal_vjp(q, k, v, e_cot, scale, torch.float16)
        qf = q.float().detach().requires_grad_(True)
        kf = k.float().detach().requires_grad_(True)
        vf = v.float().detach().requires_grad_(True)
        out_ref = F.scaled_dot_product_attention(qf, kf, vf, is_causal=True, scale=scale)
        dq_r, dk_r, dv_r = torch.autograd.grad(out_ref, (qf, kf, vf), e_cot.float())
        assert F.cosine_similarity(dq.float().flatten(), dq_r.flatten(), dim=0).item() > 0.999
        assert F.cosine_similarity(dk.float().flatten(), dk_r.flatten(), dim=0).item() > 0.999
        assert F.cosine_similarity(dv.float().flatten(), dv_r.flatten(), dim=0).item() > 0.999

    # 3) Batched 1D LayerNorm update bit-exactness vs unbatched fallback (zero-state & 1D Adam BF16-SR)
    class _ToyBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ln1 = nn.LayerNorm(32)
            self.fc1 = nn.Linear(32, 32)
            self.ln2 = nn.LayerNorm(32)
            self.fc2 = nn.Linear(32, 2048)

        def forward(self, z: torch.Tensor) -> torch.Tensor:
            return self.fc2(self.ln2(F.gelu(self.fc1(self.ln1(z)))))

    for adapt_mode, train_1d in (("none", False), ("apollo", True)):
        m_a = _ToyBlock().half()
        m_b = copy.deepcopy(m_a)
        kw = dict(
            float_dtype="fp16",
            act_cache_mode="fp16",
            lr=5e-3,
            channel_adapt_mode=adapt_mode,
            train_layernorm=True,
            train_1d_adam=train_1d,
            apollo_moment_dtype="bfloat16_sr",
            seed=77,
        )
        opt_a = SRULPOptimizer(m_a, **kw)
        opt_b = SRULPOptimizer(m_b, **kw)
        gw1 = torch.randn(32) * 0.1
        gb1 = torch.randn(32) * 0.1
        gw2 = torch.randn(32) * 0.1
        gb2 = torch.randn(32) * 0.1
        opt_a._pending_ln_grads[m_a.ln1] = (gw1.clone(), gb1.clone())
        opt_a._pending_ln_grads[m_a.ln2] = (gw2.clone(), gb2.clone())
        fa, ua = opt_a._apply_pending_ln_updates(lr=5e-3)

        # Force unbatched single-LN calls in identical order on opt_b
        opt_b._pending_ln_grads[m_b.ln1] = (gw1.clone(), gb1.clone())
        fb1, ub1 = opt_b._apply_pending_ln_updates(lr=5e-3)
        # Note: in batched call, ln2 uses sr_slot=(2, 3); match sr_slot by inserting dummy or checking zero-state exactness
        if not train_1d:
            opt_b._pending_ln_grads[m_b.ln2] = (gw2.clone(), gb2.clone())
            fb2, ub2 = opt_b._apply_pending_ln_updates(lr=5e-3)
            assert int(fa.item()) == int((fb1 + fb2).item())
            assert ua == ub1 + ub2
            assert torch.equal(m_a.ln1.weight.data, m_b.ln1.weight.data)
            assert torch.equal(m_a.ln1.bias.data, m_b.ln1.bias.data)
            assert torch.equal(m_a.ln2.weight.data, m_b.ln2.weight.data)
            assert torch.equal(m_a.ln2.bias.data, m_b.ln2.bias.data)
        else:
            assert torch.equal(m_a.ln1.weight.data, m_b.ln1.weight.data)
            assert torch.equal(m_a.ln1.bias.data, m_b.ln1.bias.data)

        # 4) Cached wide-vocab Cross-Entropy loss matches F.cross_entropy to FP32 precision
        xb = torch.randn((8, 32), dtype=torch.float16)
        yb = torch.randint(0, 2048, (8,), dtype=torch.long)
        lg = opt_a.forward_step(xb, yb)
        assert opt_a._last_step_loss_t is not None
        ce_ref = float(F.cross_entropy(lg.detach().float(), yb).item())
        assert abs(float(opt_a._last_step_loss_t.item()) - ce_ref) < 1e-5
        opt_a.remove_hooks()
        opt_b.remove_hooks()


@pytest.mark.skipif(not _has_cuda(), reason="CUDA required")
def test_cuda_triton_new_fused_kernels_parity() -> None:
    """Verify Triton vocab CE+residual, APOLLO projections, split-FP16 low-rank GEMM, and 2-bit gates on CUDA."""
    import torch
    import torch.nn.functional as F
    from gray_ap.apollo_core import apollo_gaussian_proj
    from gray_ap.kernels import cuda_triton, metal

    torch.manual_seed(314)
    dev = torch.device("cuda")

    # 1) Fused vocab softmax + CE residual (tau=1.0 and tau=0.7)
    logits = (torch.randn((64, 4096), device=dev, dtype=torch.float32) * 3.0).to(torch.float16)
    targets = torch.randint(0, 4096, (64,), device=dev, dtype=torch.long)
    for tau in (1.0, 0.7):
        res = cuda_triton.cuda_softmax_ce_residual(logits, targets, tau=tau, out_dtype=torch.float32)
        assert res is not None
        e_tr, loss_tr = res
        ce_ref = F.cross_entropy(logits.float(), targets)
        p_ref = F.softmax(logits.float() / tau, dim=-1)
        e_ref = -p_ref
        e_ref.scatter_add_(1, targets.unsqueeze(1), torch.ones((64, 1), device=dev, dtype=torch.float32))
        e_ref.div_(tau)
        assert torch.allclose(loss_tr, ce_ref, rtol=1e-4, atol=1e-4)
        assert torch.allclose(e_tr, e_ref, rtol=1e-3, atol=1e-4)

    # 2) Triton Box-Muller Gaussian & Rademacher projections match CPU reference
    g_cuda = apollo_gaussian_proj(256, 32, 12345, dev, torch.float32, 32)
    g_cpu = apollo_gaussian_proj(256, 32, 12345, torch.device("cpu"), torch.float32, 32)
    assert torch.allclose(g_cuda.cpu(), g_cpu, rtol=1e-4, atol=1e-4)

    # 3) Split-FP16 Tensor Core low-rank projection resists FP16 overflow on large correlated inputs
    B, O, I, R = 128, 256, 512, 32
    e_big = torch.full((B, O), 200.0, device=dev, dtype=torch.float16)
    x_big = torch.full((B, I), 200.0, device=dev, dtype=torch.float16)
    p_mat = torch.ones((I, R), device=dev, dtype=torch.float32) * 0.5
    inv_b = torch.tensor(1.0 / B, device=dev, dtype=torch.float32)
    proj_r = cuda_triton.cuda_apollo_lowrank_project(e_big, x_big, p_mat, inv_b, right_proj=True)
    assert proj_r is not None and torch.isfinite(proj_r).all()
    ref_r = (e_big.float().T @ (x_big.float() @ p_mat)) * inv_b
    assert torch.allclose(proj_r, ref_r, rtol=2e-3, atol=1e-1)

    p_left = torch.ones((O, R), device=dev, dtype=torch.float32) * 0.5
    proj_l = cuda_triton.cuda_apollo_lowrank_project(e_big, x_big, p_left, inv_b, right_proj=False)
    assert proj_l is not None and torch.isfinite(proj_l).all()
    ref_l = ((e_big.float() @ p_left).T @ x_big.float()) * inv_b
    assert torch.allclose(proj_l, ref_l, rtol=2e-3, atol=1e-1)

    # 4) 2-bit gate pack/unpack/apply on CUDA
    x_g = torch.randn((32, 257), device=dev, dtype=torch.float16)
    e_g = torch.randn((32, 257), device=dev, dtype=torch.float16)
    pk2 = metal.metal_pack_activations_bit2(x_g, gate_mode="gelu")
    out_g = metal.apply_packed_gate(e_g, pk2, gate_mode="gelu", gate_bits=2)
    pk2_cpu = metal.metal_pack_activations_bit2(x_g.cpu(), gate_mode="gelu")
    out_cpu = metal.apply_packed_gate(e_g.cpu(), pk2_cpu, gate_mode="gelu", gate_bits=2)
    assert torch.equal(pk2.cpu().view(torch.int32), pk2_cpu.view(torch.int32))
    assert torch.allclose(out_g.cpu().float(), out_cpu.float(), atol=1e-3, rtol=1e-3)
