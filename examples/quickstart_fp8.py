"""Minimal 3-line Quickstart: Convert any PyTorch model to 1-byte FP8 and train with SRULPOptimizer."""

from __future__ import annotations

import torch
import torch.nn as nn

from gray_ap import (
    SRULPOptimizer,
    available_kernel_backends,
    convert_from_fp8,
    convert_to_fp8,
    resolve_kernel_backend,
)


def main() -> None:
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    backend = resolve_kernel_backend("auto", device)

    # 1. Start from any standard PyTorch model (nn.Linear)
    model = nn.Sequential(
        nn.Flatten(),
        nn.Linear(784, 256),
        nn.LeakyReLU(0.05),
        nn.Linear(256, 10),
    ).to(device)

    # 2. Convert all nn.Linear layers in-place to 1-byte/param FP8Linear
    convert_to_fp8(model, use_fused_forward=True, kernel_backend="auto")

    # 3. Attach Zero-State In-Place SRULPOptimizer (0 B extra state, 0 B gradient matrix, 0 B feedback matrix)
    opt = SRULPOptimizer(model, float_dtype="fp8", lr=0.10, kernel_backend="auto")

    print(f"Available backends: {available_kernel_backends()}")
    print(f"Active device: {device} | Fused kernel backend: {backend}")
    print(f"Weight storage: {opt.state_memory_bytes():,} B (1.0 B/param)")
    print(f"Extra optimizer state: {opt.extra_state_memory_bytes()} B")
    print(f"Feedback table memory: {opt.feedback_memory_bytes()} B")

    # Synthetic demonstration batch
    torch.manual_seed(0)
    x = torch.randn(128, 1, 28, 28, device=device, dtype=torch.float16)
    y = torch.randint(0, 10, (128,), device=device)

    model.train()
    for step in range(1, 21):
        logits = model(x)
        opt.step(logits=logits, target=y)  # No loss.backward() or autograd graph!
        if step in (1, 5, 10, 20):
            acc = (logits.argmax(dim=-1) == y).float().mean().item() * 100.0
            print(f"Step {step:2d} | Batch Accuracy: {acc:5.1f}% | Act Cache: {opt.last_cache_bytes:,} B")

    # Optional: Export trained 1-byte FP8 model back to standard nn.Linear (FP16) for deployment
    opt.remove_hooks()
    exported_fp16 = convert_from_fp8(model, dtype=torch.float16, inplace=False)
    print(f"Exported to standard nn.Linear: {exported_fp16[1]}")


if __name__ == "__main__":
    main()
