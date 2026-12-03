#!/usr/bin/env bash
# Google Colab CUDA environment setup for SR-ULP (gray-ap)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

echo "============================================================"
echo " SR-ULP Google Colab CUDA Setup"
echo "============================================================"

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader || nvidia-smi
else
  echo "[WARNING] nvidia-smi not found. Make sure Colab Runtime -> Change runtime type -> GPU is selected."
fi

python3 - <<'PY'
import sys, torch
print(f"Python  : {sys.version.split()[0]}")
print(f"PyTorch : {torch.__version__} (CUDA build: {torch.version.cuda})")
print(f"CUDA OK : {torch.cuda.is_available()}")
if torch.cuda.is_available():
    idx = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(idx)
    cap = torch.cuda.get_device_capability(idx)
    print(f"GPU[0]  : {props.name} | SM {cap[0]}.{cap[1]} | VRAM {props.total_memory / (1024**3):.2f} GiB")
try:
    import triton
    print(f"Triton  : {triton.__version__}")
except Exception as exc:
    print(f"Triton  : unavailable ({exc})")
PY

echo ""
echo "[1/3] Installing experiment & LLM dependencies (preserving Colab CUDA PyTorch)..."
python3 -m pip install -q --upgrade \
  "numpy>=1.26" \
  "pytest>=8.0" \
  "huggingface-hub>=0.23" \
  "pyarrow>=15.0" \
  "safetensors>=0.4" \
  "tokenizers>=0.19" \
  "transformers>=4.40" \
  "ninja"

echo "[2/3] Installing gray-ap in editable mode (--no-deps to keep Colab CUDA torch/triton)..."
python3 -m pip install -q --no-build-isolation --no-deps -e "${REPO_ROOT}"

echo "[3/3] Verifying gray-ap CUDA / Triton / SR-ULP execution..."
python3 - <<'PY'
import torch
import gray_ap
from gray_ap import (
    SRULPOptimizer,
    available_kernel_backends,
    build_fp8_mlp,
    build_mlp,
    is_cuda_fp8_tensorcore_available,
    resolve_kernel_backend,
)
from gray_ap.telemetry import capture_experiment_manifest

backends = available_kernel_backends()
print("available_kernel_backends:", backends)
if not torch.cuda.is_available():
    print("CUDA unavailable; skipping GPU smoke check.")
    raise SystemExit(0)

dev = torch.device("cuda")
resolved = resolve_kernel_backend("auto", dev)
print("resolved backend (cuda):", resolved)
print("SM89+ FP8 TensorCore    :", is_cuda_fp8_tensorcore_available(dev))

torch.manual_seed(0)
x = torch.randn(32, 64, device=dev, dtype=torch.float16)
y = torch.randint(0, 10, (32,), device=dev)

# 1. FP16 SR-ULP + Stateless Sign-DFA
m16 = build_mlp(64, (64, 64), 10, activation="leaky_relu").to(device=dev, dtype=torch.float16)
opt16 = SRULPOptimizer(m16, float_dtype="fp16", act_cache_mode="bit1", stateless_feedback=True, kernel_backend="auto", lr=0.05)
with torch.no_grad():
    opt16.step(logits=m16(x), target=y)
opt16.remove_hooks()

# 2. FP8 SR-ULP + FP8-Act
m8 = build_fp8_mlp(64, (64, 64), 10, activation="leaky_relu", use_fused_forward=True, device="cpu").to(dev)
opt8 = SRULPOptimizer(m8, float_dtype="fp8", act_cache_mode="fp8", stateless_feedback=True, kernel_backend="auto", lr=0.05)
with torch.no_grad():
    opt8.step(logits=m8(x), target=y)
opt8.remove_hooks()

torch.cuda.synchronize()
man = capture_experiment_manifest(
    device=dev,
    kernel_backend=resolved,
    seeds=[0],
    micro_batch_size=32,
    grad_accum_steps=1,
    seq_len=1,
    eval_interval_tokens=32,
    lr_search_budget=1,
)
print("Manifest CPU/RAM/GPU:", man.get("cpu_brand"), man.get("system_ram_gb"), "GB |", man.get("cuda_device_name"), man.get("cuda_vram_gb"), "GB")
print("CUDA smoke verification PASSED!")
PY
