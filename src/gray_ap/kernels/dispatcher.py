"""Unified multi-backend kernel dispatcher (Metal / Triton / CUDA C++ / PyTorch fallback).

Automatically selects the fastest zero-gradient-allocation kernel backend for the target
``torch.device`` (``'mps'`` -> Apple Silicon Metal, ``'cuda'`` -> Triton or CUDA C++,
``'cpu'`` -> vectorized PyTorch) and supports multi-stream layer-parallel execution.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
import torch
from torch import Tensor

from .cuda_triton import (
    _gpu_stateless_fp8_sr_chunked,
    cuda_dequant_fp8_to_fp16,
    cuda_fp8_linear_forward,
    cuda_quantize_fp8_activation,
    cuda_quantize_fp8_activation_dynamic,
    cuda_triton_fused_adamw_dense_rows,
    cuda_triton_fused_sr_ulp_update_layer,
    is_cuda_available,
    is_cuda_fp8_tensorcore_available,
    is_triton_available,
)
from .metal import (
    GATE_BIT2_PROFILES,
    apply_packed_gate,
    is_metal_available,
    metal_dequant_fp8_to_fp16,
    metal_fp8_linear_forward,
    metal_fused_adamw_dense_rows,
    metal_fused_linear_epilogue_forward,
    metal_fused_sr_ulp_update_group,
    metal_fused_sr_ulp_update_layer,
    metal_newton_schulz_ortho_batched,
    metal_pack_activations_bit1,
    metal_pack_activations_bit2,
    metal_quantize_fp8_activation,
    metal_quantize_fp8_activation_dynamic,
    metal_stateless_dfa_gate,
    metal_stateless_dfa_gate_batched,
    metal_unpack_activations_bit1,
    metal_unpack_activations_bit2,
)

VALID_KERNEL_BACKENDS = ("auto", "metal", "triton", "cuda", "torch")
_CUDA_STREAM_POOL: dict[tuple[int, int], list[torch.cuda.Stream]] = {}
_CPU_EXECUTOR_POOL: dict[int, ThreadPoolExecutor] = {}


def available_kernel_backends() -> dict[str, bool]:
    """Return availability status of all kernel backends on the current machine."""
    return {
        "metal": is_metal_available(),
        "triton": is_triton_available(),
        "cuda": is_cuda_available(),
        "torch": True,
    }


def resolve_kernel_backend(
    backend: str = "auto",
    device: torch.device | str | None = None,
) -> str:
    """Resolve ``'auto'`` or an explicit backend name to ``'metal' | 'triton' | 'cuda' | 'torch'``."""
    b = backend.strip().lower()
    if b not in VALID_KERNEL_BACKENDS:
        raise ValueError(f"kernel_backend must be one of {VALID_KERNEL_BACKENDS}, got {backend!r}")

    dev_type = (
        torch.device(device).type
        if device is not None
        else (
            "cuda"
            if is_cuda_available()
            else ("mps" if is_metal_available() else "cpu")
        )
    )

    if b == "auto":
        if dev_type == "mps" and is_metal_available():
            return "metal"
        if dev_type == "cuda":
            return "triton" if is_triton_available() else "cuda"
        return "torch"

    if b == "metal":
        if dev_type != "mps" or not is_metal_available():
            return "torch"
        return "metal"
    if b == "triton":
        if dev_type != "cuda" or not is_triton_available():
            return "cuda" if (dev_type == "cuda" and is_cuda_available()) else "torch"
        return "triton"
    if b == "cuda":
        if dev_type != "cuda" or not is_cuda_available():
            return "torch"
        return "cuda"
    return "torch"


def fused_fp8_linear_forward(
    x: Tensor,
    w_fp8: Tensor,
    b_fp8: Tensor | None,
    w_scale: float,
    b_scale: float = 1.0,
    *,
    w_row_shift: Tensor | None = None,
    backend: str = "auto",
) -> Tensor:
    """Compute ``Y = X @ (W_fp8 * w_scale * 2^w_row_shift)^T + b_fp8 * b_scale`` for N-D ``X``."""
    orig_shape = x.shape
    in_features = int(orig_shape[-1])
    x_2d = x.reshape(-1, in_features)
    resolved = resolve_kernel_backend(backend, x.device)

    if resolved == "metal":
        out_2d = metal_fp8_linear_forward(
            x_2d, w_fp8, b_fp8, w_scale=w_scale, b_scale=b_scale, w_row_shift=w_row_shift
        )
        return out_2d.reshape(*orig_shape[:-1], int(w_fp8.shape[0]))

    # On CUDA SM89+ (Ada/Hopper+), try hardware FP8 Tensor Core scaled_mm first
    if resolved in ("triton", "cuda") and is_cuda_fp8_tensorcore_available(x.device):
        out_tc = cuda_fp8_linear_forward(
            x_2d, w_fp8, b_fp8, w_scale=w_scale, b_scale=b_scale, w_row_shift=w_row_shift
        )
        if out_tc is not None:
            if out_tc.dtype != x.dtype and x.dtype in (torch.float16, torch.bfloat16, torch.float32):
                out_tc = out_tc.to(x.dtype)
            return out_tc.reshape(*orig_shape[:-1], int(w_fp8.shape[0]))

    # PyTorch / pre-SM89 fallback: cast per-layer transiently (in-place mul_)
    compute_dt = (
        x.dtype
        if x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        else torch.float16
    )
    w_tmp = w_fp8.to(compute_dt)
    if w_scale != 1.0:
        w_tmp.mul_(w_scale)
    if w_row_shift is not None:
        w_tmp.mul_(torch.exp2(w_row_shift.to(torch.float32)).to(compute_dt).unsqueeze(1))
    b_tmp = (b_fp8.to(compute_dt) * b_scale) if b_fp8 is not None else None
    out_2d = torch.nn.functional.linear(x_2d.to(compute_dt), w_tmp, b_tmp)
    if out_2d.dtype != x.dtype and x.dtype in (torch.float16, torch.bfloat16, torch.float32):
        out_2d = out_2d.to(x.dtype)
    return out_2d.reshape(*orig_shape[:-1], int(w_fp8.shape[0]))


def quantize_fp8_activation(
    x: Tensor,
    *,
    x_scale: float = 1.0,
    quant_mode: str = "rtn",
    seed_step: int = 0,
    backend: str = "auto",
) -> Tensor:
    """Quantize an activation tensor to ``float8_e4m3fn`` with ``x_scale`` via RTN or SR-ULP."""
    resolved = resolve_kernel_backend(backend, x.device)
    if resolved == "metal":
        return metal_quantize_fp8_activation(
            x, x_scale=x_scale, quant_mode=quant_mode, seed_step=seed_step
        )
    if resolved in ("triton", "cuda"):
        return cuda_quantize_fp8_activation(
            x, x_scale=x_scale, quant_mode=quant_mode, seed_step=seed_step
        )
    fp8_dt = getattr(torch, "float8_e4m3fn", None)
    if fp8_dt is None:
        return x
    inv_sc = 1.0 / max(float(x_scale), 1e-12)
    scaled = (x.float() * inv_sc).clamp(-448.0, 448.0)
    if quant_mode == "rtn":
        return scaled.to(fp8_dt)
    if quant_mode != "sr_ulp":
        raise ValueError(f"Unsupported act_quant_mode {quant_mode!r}")
    return _gpu_stateless_fp8_sr_chunked(scaled, -127, 126, int(seed_step))


def quantize_fp8_activation_dynamic(
    x: Tensor,
    *,
    quant_mode: str = "rtn",
    seed_step: int = 0,
    backend: str = "auto",
) -> tuple[Tensor, Tensor]:
    """Quantize activation tensor ``x`` to ``float8_e4m3fn`` with dynamic PoT scaling cleanly on GPU."""
    resolved = resolve_kernel_backend(backend, x.device)
    if resolved == "metal":
        return metal_quantize_fp8_activation_dynamic(
            x, quant_mode=quant_mode, seed_step=seed_step
        )
    if resolved in ("triton", "cuda"):
        return cuda_quantize_fp8_activation_dynamic(
            x, quant_mode=quant_mode, seed_step=seed_step
        )
    fp8_dt = getattr(torch, "float8_e4m3fn", None)
    if fp8_dt is None:
        return x, torch.ones((), device=x.device, dtype=torch.float32)
    amax_f = (
        x.detach().float().abs().amax()
        if x.numel() > 0
        else torch.zeros((), device=x.device, dtype=torch.float32)
    )
    ok = torch.isfinite(amax_f) & (amax_f > 1e-8)
    exp_t = torch.ceil(torch.log2((amax_f / 224.0).clamp_min(1e-12)))
    scale_t = torch.where(ok, torch.exp2(exp_t), torch.ones_like(amax_f))
    scaled = (x.float() / scale_t).clamp(-448.0, 448.0)
    if quant_mode == "rtn":
        return scaled.to(fp8_dt), scale_t
    if quant_mode != "sr_ulp":
        raise ValueError(f"Unsupported act_quant_mode {quant_mode!r}")
    return _gpu_stateless_fp8_sr_chunked(scaled, -127, 126, int(seed_step)), scale_t


def fused_sr_ulp_update_layer(
    w_storage: Tensor,
    b_storage: Tensor | None,
    e_l: Tensor,
    x_in: Tensor,
    *,
    lr: float,
    weight_decay: float,
    w_scale: float,
    b_scale: float,
    w_lim: float,
    b_lim: float,
    w_ord_lims: tuple[int, int],
    b_ord_lims: tuple[int, int],
    seed_step: int,
    x_is_bit1_packed: bool = False,
    row_rms_norm: bool = False,
    rms_div: float = 3.0,
    ortho_mode: bool = False,
    ns_steps: int = 3,
    ortho_step_scale: float = 1.0,
    b_grad_override: Tensor | None = None,
    w_row_shift: Tensor | None = None,
    x_scale: float = 1.0,
    backend: str = "auto",
    step_cap: float | None = None,
    w_max: float | None = None,
    w_rms_scaling: str = "fan_in",
    ch_scale: Tensor | None = None,
    ch_scale_axis: int = 0,
    adam_m: Tensor | None = None,
    adam_v: Tensor | None = None,
    adam_step: int = 0,
    adam_eps: float = 1e-5,
    x_scale_t: Tensor | None = None,
    preprepared_fp16: tuple[Tensor, Tensor, Tensor] | None = None,
    apollo_nl_prev: Tensor | None = None,
    apollo_nl_gamma: float = 1.01,
    apollo_post_mult: float = 1.0,
    adam_moment_sr: bool = False,
    precomputed_g_sum_h: Tensor | None = None,
) -> bool:
    """Dispatch fused 0-B-gradient SR-ULP layer update to Metal, Triton, or CUDA C++.

    Returns ``True`` if executed by a fused hardware kernel, or ``False`` if caller should
    fall back to the vectorized PyTorch path.
    """
    resolved = resolve_kernel_backend(backend, w_storage.device)
    if (ch_scale is not None or adam_m is not None or apollo_nl_prev is not None) and resolved not in (
        "metal",
        "triton",
        "cuda",
    ):
        return False
    if adam_m is not None and (w_storage.element_size() == 4 or adam_m.dtype not in (torch.bfloat16, torch.float32)):
        return False
    if resolved == "metal":
        metal_fused_sr_ulp_update_layer(
            w_storage,
            b_storage,
            e_l,
            x_in,
            lr=lr,
            weight_decay=weight_decay,
            w_scale=w_scale,
            b_scale=b_scale,
            w_lim=w_lim,
            b_lim=b_lim,
            w_ord_lims=w_ord_lims,
            b_ord_lims=b_ord_lims,
            seed_step=seed_step,
            x_is_bit1_packed=x_is_bit1_packed,
            row_rms_norm=row_rms_norm,
            rms_div=rms_div,
            ortho_mode=ortho_mode,
            ns_steps=ns_steps,
            ortho_step_scale=ortho_step_scale,
            b_grad_override=b_grad_override,
            w_row_shift=w_row_shift,
            x_scale=x_scale,
            step_cap=step_cap,
            w_max=w_max,
            w_rms_scaling=w_rms_scaling,
            ch_scale=ch_scale,
            ch_scale_axis=ch_scale_axis,
            adam_m=adam_m,
            adam_v=adam_v,
            adam_step=adam_step,
            adam_eps=adam_eps,
            x_scale_t=x_scale_t,
            preprepared_fp16=preprepared_fp16,
            apollo_nl_prev=apollo_nl_prev,
            apollo_nl_gamma=apollo_nl_gamma,
            apollo_post_mult=apollo_post_mult,
            adam_moment_sr=adam_moment_sr,
            precomputed_g_sum_h=precomputed_g_sum_h,
        )
        return True
    if resolved in ("triton", "cuda"):
        fp8_dt = getattr(torch, "float8_e4m3fn", None)
        supported_dts = (torch.float16, fp8_dt) if fp8_dt is not None else (torch.float16,)
        if w_storage.dtype not in supported_dts:
            return False
        cuda_triton_fused_sr_ulp_update_layer(
            w_storage,
            b_storage,
            e_l,
            x_in,
            lr=lr,
            weight_decay=weight_decay,
            w_scale=w_scale,
            b_scale=b_scale,
            w_lim=w_lim,
            b_lim=b_lim,
            w_ord_lims=w_ord_lims,
            b_ord_lims=b_ord_lims,
            seed_step=seed_step,
            x_is_bit1_packed=x_is_bit1_packed,
            row_rms_norm=row_rms_norm,
            rms_div=rms_div,
            ortho_mode=ortho_mode,
            ns_steps=ns_steps,
            ortho_step_scale=ortho_step_scale,
            b_grad_override=b_grad_override,
            prefer_triton=(resolved == "triton"),
            w_row_shift=w_row_shift,
            x_scale=float(x_scale),
            step_cap=step_cap,
            w_max=w_max,
            w_rms_scaling=w_rms_scaling,
            ch_scale=ch_scale,
            ch_scale_axis=ch_scale_axis,
            adam_m=adam_m,
            adam_v=adam_v,
            adam_step=adam_step,
            adam_eps=adam_eps,
            x_scale_t=x_scale_t,
            preprepared_fp16=preprepared_fp16,
            apollo_nl_prev=apollo_nl_prev,
            apollo_nl_gamma=apollo_nl_gamma,
            apollo_post_mult=apollo_post_mult,
            adam_moment_sr=adam_moment_sr,
            precomputed_g_sum_h=precomputed_g_sum_h,
        )
        return True
    return False


def fused_adamw_dense_rows(
    w_storage: Tensor,
    active_rows: Tensor,
    g_active_rows: Tensor,
    adam_m: Tensor,
    adam_v: Tensor,
    *,
    adam_step: int,
    lr: float,
    weight_decay: float,
    w_scale: float,
    w_lim: float,
    w_ord_lims: tuple[int, int],
    seed_step: int,
    adam_eps: float = 1e-6,
    w_row_shift: Tensor | None = None,
    step_cap: float | None = None,
    w_rms_scaling: str = "fan_in",
    adam_moment_sr: bool = False,
    backend: str = "auto",
) -> bool:
    """Dispatch chunked dense BF16/BF16-SR/FP32-moment AdamW + SR-ULP across Metal or CUDA/Triton."""
    resolved = resolve_kernel_backend(backend, w_storage.device)
    if resolved == "metal":
        return metal_fused_adamw_dense_rows(
            w_storage,
            active_rows,
            g_active_rows,
            adam_m,
            adam_v,
            adam_step=adam_step,
            lr=lr,
            weight_decay=weight_decay,
            w_scale=w_scale,
            w_lim=w_lim,
            w_ord_lims=w_ord_lims,
            seed_step=seed_step,
            adam_eps=adam_eps,
            w_row_shift=w_row_shift,
            step_cap=step_cap,
            w_rms_scaling=w_rms_scaling,
            adam_moment_sr=adam_moment_sr,
        )
    if resolved in ("triton", "cuda"):
        return cuda_triton_fused_adamw_dense_rows(
            w_storage,
            active_rows,
            g_active_rows,
            adam_m,
            adam_v,
            adam_step=adam_step,
            lr=lr,
            weight_decay=weight_decay,
            w_scale=w_scale,
            w_lim=w_lim,
            w_ord_lims=w_ord_lims,
            seed_step=seed_step,
            adam_eps=adam_eps,
            w_row_shift=w_row_shift,
            step_cap=step_cap,
            w_rms_scaling=w_rms_scaling,
            adam_moment_sr=adam_moment_sr,
            prefer_triton=(resolved == "triton"),
        )
    return False


def _get_cpu_executor(n_workers: int) -> ThreadPoolExecutor:
    ex = _CPU_EXECUTOR_POOL.get(n_workers)
    if ex is None:
        ex = ThreadPoolExecutor(max_workers=n_workers, thread_name_prefix="sr_ulp_layer")
        _CPU_EXECUTOR_POOL[n_workers] = ex
    return ex


def parallel_dispatch_tasks(
    tasks: Sequence[Callable[[], tuple[Tensor, int]]],
    *,
    device: torch.device,
    layer_parallel: bool = True,
    num_streams: int = 4,
) -> tuple[Tensor, int]:
    """Execute independent layer/group update tasks concurrently across MPS/CUDA streams or CPU threads."""
    n_tasks = len(tasks)
    if n_tasks == 0:
        return torch.zeros((), dtype=torch.int64, device=device), 0

    if not layer_parallel or n_tasks <= 1 or num_streams <= 1:
        total_flips_t: Tensor | None = None
        total_units = 0
        for fn in tasks:
            f_t, u_cnt = fn()
            if total_flips_t is None:
                total_flips_t = f_t
            elif f_t is not total_flips_t:
                total_flips_t = total_flips_t + f_t
            total_units += u_cnt
        return (
            total_flips_t
            if total_flips_t is not None
            else torch.zeros((), dtype=torch.int64, device=device),
            total_units,
        )

    n_use = min(int(num_streams), n_tasks)

    # Note: torch.mps.compile_shader custom kernels always enqueue onto PyTorch's
    # default MPS stream (stream 0), whereas torch.mps.stream() redirects ATen ops
    # (e.g. torch.bmm) onto secondary streams without cross-queue ordering for custom
    # shaders. Keep MPS tasks on current_stream() to prevent read-before-write races
    # while still using shape-grouped 3D Metal dispatch for layer parallelism.
    # Run CUDA and MPS layer updates sequentially on current_stream() so shared transient
    # 32 MB chunk workspaces reuse one allocator pool without cross-stream UAF or peak bloat.
    if device.type == "cuda" and is_cuda_available():
        total_flips_t = None
        total_units = 0
        for fn in tasks:
            f_t, u_cnt = fn()
            if total_flips_t is None:
                total_flips_t = f_t
            elif f_t is not total_flips_t:
                total_flips_t = total_flips_t + f_t
            total_units += u_cnt
        return (
            total_flips_t
            if total_flips_t is not None
            else torch.zeros((), dtype=torch.int64, device=device),
            total_units,
        )

    if device.type == "cpu":
        ex = _get_cpu_executor(n_use)
        futures = [ex.submit(fn) for fn in tasks]
        total_flips_t = None
        total_units = 0
        for fut in futures:
            f_t, u_cnt = fut.result()
            if total_flips_t is None:
                total_flips_t = f_t
            elif f_t is not total_flips_t:
                total_flips_t = total_flips_t + f_t
            total_units += u_cnt
        return (
            total_flips_t
            if total_flips_t is not None
            else torch.zeros((), dtype=torch.int64, device=device),
            total_units,
        )

    total_flips_t = None
    total_units = 0
    for fn in tasks:
        f_t, u_cnt = fn()
        if total_flips_t is None:
            total_flips_t = f_t
        elif f_t is not total_flips_t:
            total_flips_t = total_flips_t + f_t
        total_units += u_cnt
    return (
        total_flips_t
        if total_flips_t is not None
        else torch.zeros((), dtype=torch.int64, device=device),
        total_units,
    )


def parallel_dispatch_layer_updates(
    layer_indices: Sequence[int],
    update_fn: Callable[[int], tuple[Tensor, int]],
    *,
    device: torch.device,
    layer_parallel: bool = True,
    num_streams: int = 4,
) -> tuple[Tensor, int]:
    """Execute independent layer updates across parallel MPS/CUDA streams or CPU threads."""
    tasks = [lambda idx=idx: update_fn(idx) for idx in layer_indices]
    return parallel_dispatch_tasks(
        tasks,
        device=device,
        layer_parallel=layer_parallel,
        num_streams=num_streams,
    )
