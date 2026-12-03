# SR-ULP Workspace Guidelines

## Multi-Backend Device & Kernel Parity (MPS / CUDA / Triton)
- Never gate `kernel_backend="auto"`, memory tracking, cache clearing, or device selection solely on `device.type == "mps"`. Always handle `device.type in ("mps", "cuda")` symmetrically (e.g., `torch.cuda.synchronize()`, `torch.cuda.empty_cache()`, `torch.cuda.memory_allocated()`, `torch.cuda.get_device_properties()`, `torch.cuda.set_per_process_memory_fraction()`).
- In `src/gray_ap/kernels/dispatcher.py`, CUDA/Triton fused SR-ULP kernels only support `torch.float16` and `torch.float8_e4m3fn`; return `False` for `bfloat16`/`float32` so callers fall back to the vectorized PyTorch path.

## Triton 3.8+ Kernel Rules (`src/gray_ap/kernels/cuda_triton.py`)
- Never mix `int32` tensors with integer literals `>= 2^31` (e.g., PCG32 `2891336453`). Cast inputs to `tl.uint32` and wrap constants with `tl.cast(..., tl.uint32)` so Triton 3.8+ does not raise `Scalar ... is out of range for type int32` and right-shifts remain unsigned.
- When editing `@triton.jit` kernel signatures, verify every call site's positional argument count (including CUDA C++ fallback paths) via `tests/test_cuda_colab_compat.py`.

## Colab Packaging & Verification
- Colab setup (`colab/setup_colab.sh`) must install `gray-ap` with `--no-build-isolation --no-deps -e .` to preserve Colab's preinstalled CUDA PyTorch and Triton.
- When updating `colab/SR_ULP_Colab_CUDA.ipynb` or `colab/setup_colab.sh`, verify locally with `uv run pytest tests/test_cuda_colab_compat.py -q`.
