"""Unit tests for FloatBitAPOptimizer (float8 / float16 / bfloat16 / float32)."""

from __future__ import annotations

import copy

import pytest
import torch

from gray_ap import (
    FloatBitAPOptimizer,
    build_mlp,
    float_to_ordered_int,
    ordered_int_to_float,
    resolve_float_dtype,
)

MPS_AVAILABLE = torch.backends.mps.is_available()
ALL_DEVICES = [torch.device("cpu")] + ([torch.device("mps")] if MPS_AVAILABLE else [])


@pytest.mark.parametrize(
    "float_dtype",
    [torch.float8_e4m3fn, torch.float8_e5m2, torch.float16, torch.bfloat16, torch.float32],
)
def test_ordered_float_bijection_monotonicity_and_involution(float_dtype: torch.dtype) -> None:
    if float_dtype == torch.float8_e5m2:
        devices = [torch.device("cpu")]
    else:
        devices = ALL_DEVICES

    raw_vals = [-100.0, -4.5, -1.0, -0.25, -0.0625, -0.0, 0.0, 0.0625, 0.25, 1.0, 4.5, 100.0]
    for dev in devices:
        t = torch.tensor(raw_vals, device=dev, dtype=torch.float32).to(float_dtype)
        ords = float_to_ordered_int(t)
        # Strictly increasing across [-100.0, ..., -0.0, +0.0, ..., +100.0]
        assert torch.all(ords[1:] > ords[:-1]), f"non-monotonic for {float_dtype} on {dev}: {ords}"

        back = ordered_int_to_float(ords, float_dtype)
        assert back.dtype == float_dtype
        assert torch.equal(back.to(torch.float32), t.to(torch.float32))
        assert torch.equal(float_to_ordered_int(back), ords)


def test_resolve_float_dtype_and_validation() -> None:
    assert resolve_float_dtype("fp8") == torch.float8_e4m3fn
    assert resolve_float_dtype("fp8_e5m2") == torch.float8_e5m2
    assert resolve_float_dtype("FP16") == torch.float16
    assert resolve_float_dtype("bf16") == torch.bfloat16
    assert resolve_float_dtype("float32") == torch.float32

    with pytest.raises(ValueError, match="float_dtype"):
        resolve_float_dtype("uint8")

    if MPS_AVAILABLE:
        m_mps = build_mlp(8, (8,), 3).to("mps")
        with pytest.raises(RuntimeError, match="float8_e5m2"):
            FloatBitAPOptimizer(m_mps, float_dtype=torch.float8_e5m2)


@pytest.mark.parametrize(
    ("model_dtype", "float_dtype", "expected_state_bpw", "expected_extra_bpw"),
    [
        (torch.float16, torch.float16, 2, 0),
        (torch.bfloat16, torch.bfloat16, 2, 0),
        (torch.float32, torch.float32, 4, 0),
        (torch.float32, torch.float8_e4m3fn, 1, 1),
        (torch.float16, torch.float8_e4m3fn, 1, 1),
        (torch.float32, torch.float8_e5m2, 1, 1),
    ],
)
def test_inplace_zero_extra_memory_and_storage_sizes(
    model_dtype: torch.dtype,
    float_dtype: torch.dtype,
    expected_state_bpw: int,
    expected_extra_bpw: int,
) -> None:
    m = build_mlp(16, (12,), 4, activation="relu").to(dtype=model_dtype)
    opt = FloatBitAPOptimizer(m, float_dtype=float_dtype, update_mode="ordered_ulp")
    total_params = sum(p.numel() for p in m.parameters())

    assert opt.state_memory_bytes() == total_params * expected_state_bpw
    assert opt.extra_state_memory_bytes() == total_params * expected_extra_bpw

    for p in m.parameters():
        st = opt.state[p]
        assert st["storage"].dtype == float_dtype
        assert not p.requires_grad
        assert p.grad is None
        if expected_extra_bpw == 0:
            assert st["in_place"] is True
            assert st["storage"].data_ptr() == p.data.data_ptr()
        else:
            assert st["in_place"] is False
    opt.remove_hooks()


@pytest.mark.parametrize(
    ("float_dtype", "model_dtype"),
    [
        (torch.float8_e4m3fn, torch.float16),
        (torch.float8_e4m3fn, torch.float32),
        (torch.float16, torch.float16),
        (torch.bfloat16, torch.bfloat16),
        (torch.float32, torch.float32),
    ],
)
@pytest.mark.parametrize("update_mode", ["ordered_ulp", "bitflip"])
@pytest.mark.parametrize("flip_rule", ["io_majority", "io_stochastic"])
def test_directional_truth_table_and_finiteness_cpu_and_mps(
    float_dtype: torch.dtype,
    model_dtype: torch.dtype,
    update_mode: str,
    flip_rule: str,
) -> None:
    for dev in ALL_DEVICES:
        m = build_mlp(4, (), 2, activation="relu").to(device=dev, dtype=model_dtype)
        opt = FloatBitAPOptimizer(
            m,
            float_dtype=float_dtype,
            update_mode=update_mode,
            flip_rule=flip_rule,
            flip_prob=1.0 if update_mode == "ordered_ulp" else 0.25,
            seed=11,
        )
        w = opt.layers[0].weight
        with torch.no_grad():
            w.data.fill_(0.05 if dev.type == "cpu" else 0.05)
            # Re-init zeroed weights cleanly into storage
            opt._init_float_states()
            w_before = w.data.to(torch.float32).clone()

            err_l = torch.tensor([[True, True]], device=dev)
            y_out_l = torch.tensor([[False, True]], device=dev)
            x_active = torch.tensor([[True, True, False, False]], device=dev)

            changed, total = opt._update_param(
                w, err_l, y_out_l, x_active, flip_prob=0.9 if update_mode == "ordered_ulp" else 0.15, ulp_step=opt.ulp_step
            )
            w_after = w.data.to(torch.float32)

        assert int(changed.item()) >= 0
        assert total > 0
        assert torch.all(torch.isfinite(w_after))
        assert torch.all(w_after.abs() <= opt.state[w]["w_max"] + 1e-4)
        # Inactive columns unchanged
        assert torch.equal(w_after[:, 2:], w_before[:, 2:])
        # Row 0 goes up, Row 1 goes down
        assert torch.all(w_after[0, :2] >= w_before[0, :2])
        assert torch.all(w_after[1, :2] <= w_before[1, :2])
        opt.remove_hooks()


@pytest.mark.parametrize(
    ("float_dtype", "model_dtype"),
    [
        (torch.float8_e4m3fn, torch.float16),
        (torch.float16, torch.float16),
        (torch.bfloat16, torch.bfloat16),
        (torch.float32, torch.float32),
    ],
)
@pytest.mark.parametrize("update_mode", ["ordered_ulp", "bitflip"])
def test_aggressive_clamping_stays_finite_cpu_and_mps(
    float_dtype: torch.dtype, model_dtype: torch.dtype, update_mode: str
) -> None:
    for dev in ALL_DEVICES:
        m = build_mlp(8, (12,), 3, activation="relu").to(device=dev, dtype=model_dtype)
        opt = FloatBitAPOptimizer(
            m,
            float_dtype=float_dtype,
            update_mode=update_mode,
            flip_prob=10.0,
            bit_rate_mode="exp" if update_mode == "bitflip" else "uniform",
            ulp_step=4096 if float_dtype == torch.float16 else None,
            seed=7,
        )
        x = torch.rand(16, 8, device=dev, dtype=model_dtype)
        y = torch.randint(0, 3, (16,), device=dev)
        for _ in range(10):
            opt.step(logits=m(x), target=y)
        for p in m.parameters():
            assert torch.all(torch.isfinite(p))
            assert torch.all(torch.isfinite(opt.state[p]["storage"].to(torch.float32)))
        opt.remove_hooks()


@pytest.mark.parametrize(
    ("float_dtype", "model_dtype"),
    [
        (torch.float8_e4m3fn, torch.float32),
        (torch.float16, torch.float16),
        (torch.bfloat16, torch.bfloat16),
        (torch.float32, torch.float32),
    ],
)
@pytest.mark.parametrize("update_mode", ["ordered_ulp", "bitflip"])
def test_layer_order_invariance_and_zero_bp(
    float_dtype: torch.dtype, model_dtype: torch.dtype, update_mode: str
) -> None:
    torch.manual_seed(55)
    m1 = build_mlp(10, (12, 10), 4, activation="relu").to(dtype=model_dtype)
    m2 = copy.deepcopy(m1)
    opt1 = FloatBitAPOptimizer(m1, float_dtype=float_dtype, update_mode=update_mode, seed=19)
    opt2 = FloatBitAPOptimizer(m2, float_dtype=float_dtype, update_mode=update_mode, seed=19)

    x = torch.rand(12, 10, dtype=model_dtype)
    y = torch.randint(0, 4, (12,))
    for _ in range(4):
        opt1.step(logits=m1(x), target=y, reverse_layer_order=False)
        opt2.step(logits=m2(x), target=y, reverse_layer_order=True)
        assert opt1.last_step_flips == opt2.last_step_flips
        for p1, p2 in zip(m1.parameters(), m2.parameters(), strict=True):
            assert torch.equal(p1.data, p2.data)
            assert torch.equal(
                opt1.state[p1]["storage"].to(torch.float32),
                opt2.state[p2]["storage"].to(torch.float32),
            )
            assert not p1.requires_grad
            assert p1.grad is None
    opt1.remove_hooks()
    opt2.remove_hooks()


@pytest.mark.parametrize(
    ("float_dtype", "model_dtype"),
    [
        (torch.float8_e4m3fn, torch.float16),
        (torch.float16, torch.float16),
        (torch.bfloat16, torch.bfloat16),
        (torch.float32, torch.float32),
    ],
)
def test_toy_classification_convergence_cpu_and_mps(
    float_dtype: torch.dtype, model_dtype: torch.dtype
) -> None:
    for dev in ALL_DEVICES:
        torch.manual_seed(0)
        x = torch.cat(
            [
                torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 16),
                torch.tensor([[0.0, 1.0, 0.0, 0.0]] * 16),
                torch.tensor([[0.0, 0.0, 1.0, 0.0]] * 16),
                torch.tensor([[0.0, 0.0, 0.0, 1.0]] * 16),
            ],
            dim=0,
        ).to(device=dev, dtype=model_dtype)
        y = torch.repeat_interleave(torch.arange(4), 16).to(dev)

        m = build_mlp(4, (16,), 4, activation="relu").to(device=dev, dtype=model_dtype)
        opt = FloatBitAPOptimizer(
            m,
            float_dtype=float_dtype,
            update_mode="ordered_ulp",
            flip_prob=2.0,
            seed=42,
        )
        for _ in range(90):
            opt.step(logits=m(x), target=y)

        with torch.no_grad():
            acc = float((m(x).argmax(dim=-1) == y).to(torch.float32).mean().item())
        assert acc >= 0.90, f"Convergence failed for {float_dtype} on {dev}: acc={acc}"
        opt.remove_hooks()
