# SR-ULP: Ordered-ULP Stochastic Rounding for Zero-State and Subspace-Adaptive Low-Precision Training

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue.svg)](./pyproject.toml)
[![Backends: Metal | Triton | CUDA | C99](https://img.shields.io/badge/Backends-Apple%20Metal%20%7C%20Triton%203.8%2B%20%7C%20CUDA%20FP8%20%7C%20C99-success.svg)](./src/gray_ap/kernels)
[![Tests: 631 Passed](https://img.shields.io/badge/Unit%20Tests-631%20collected-brightgreen.svg)](./tests)

**English (Default)** | [日本語 (Japanese)](./README.ja.md)

---

## Key Results at a Glance

- **Foundational Theory (Representation Trilemma & Ordered-Integer Bijection)**: We prove a **Representation Trilemma** showing that no multi-bit scalar encoding ($B \ge 2$) under purely bit-independent updates can simultaneously satisfy (1) bit-independent monotonicity, (2) Hamming-1 cliff-free transitions, and (3) $2^B$ exponential capacity. To overcome this discrete coding barrier without resorting to FP32 master weights, we introduce **In-Place Ordered-ULP Stochastic Rounding (SR-ULP)** via a branchless, self-inverse bitwise bijection $\Phi$ between IEEE-754 / FP8 (`float8_e4m3fn`, `float16`, `bfloat16`, `float32`) representations and monotonically ordered signed integers—guaranteeing exact unbiased expected updates $\mathbb{E}[\Delta W] = \Delta W_{\mathrm{tgt}}$ (`0 B` master weights; empirically verified at $\cos(\mathbb{E}[\Delta W_{\mathrm{post}}], \Delta W_{\mathrm{pre}}) = 1.000000$ across all 65 layers of a 1.01B LLM).
- **1.01B LLM Pretraining on FineWeb-Edu (`Pythia-1B`) — Advancing the Quality–Memory–Throughput Pareto Frontier**:
  - **Zero-State Mode (`SR-ULP FP8`)**: Operates with **0 B optimizer state**, **0 B weight gradient buffers**, and **965–969 MB steady-state RAM (1.0005 Bytes/param, 8.0× lower than `BP + AdamW FP16`)**, while **exceeding `BP + AdamW FP16` throughput** on NVIDIA L4 SM89 FP8 Tensor Cores + Triton (**3,155–4,399 tok/s** vs. **3,025–3,169 tok/s**).
  - **Subspace-Adaptive Mode (`4-Pillar SR-ULP + APOLLO / Sketch-APOLLO`)**: Fuses 1-byte/param `FP8Linear` / `FP8Embedding` weights with low-rank subspace moments. Over 300-step (307.2K-token) pretraining runs, `SR-ULP + APOLLO (FP8)` reaches **977.4 Test PPL on NVIDIA L4** and **981.7 Test PPL on Apple M5** in **2,641 MB** (**1,819 MB = 1.87 B/param** with `BF16-SR` moments)—outperforming both `BP + AdamW FP16` (**1,422.4 PPL** at **7,727 MB**, **up to 4.26× less memory**) and canonical `BP + APOLLO FP16` (**994.9 PPL** at **5,551 MB**, **up to 3.06× less memory**). Furthermore, all-2D rank-32 `Sketch-APOLLO (FP8)` uses just **995 MB (1.026 B/param; only 24.2 MB optimizer state on 1.01B params)** while achieving **1,270.9 Test PPL**, outperforming both `BP + AdamW FP16` and masterless `ECO FP8` (`4,843 MB`).
- **Breaking On-Device Out-Of-Memory (OOM) Walls (87.15M MLP & Pythia 14M → 410M)**:
  - Under strict subprocess hardware RAM caps on an 87.15M-parameter MLP where all BP and FP8-STE baselines crash with OOM below 360–1,200 MB, `Metal FP8 SR-ULP` trains cleanly in **79.2 MB** (under a **120 MB** hard cap).
  - Under 1.5 GB and 3.5 GB RAM caps across the EleutherAI Pythia family, `BP + AdamW` (even with activation checkpointing) tops out at `Pythia-70M`, whereas `SR-ULP` trains **`Pythia-410M` (5.8× larger model, 389.7 MB total training RAM)**.
- **Multi-Backend Fused Kernels (Apple Silicon Metal / NVIDIA Triton 3.8+ & CUDA C++ / C99 Edge)**: `kernel_backend="auto"` dispatches symmetrically across macOS (M1–M5 MPS/Metal) and Linux/Colab (T4/L4/A100/H100 CUDA/Triton), validated by **631 unit tests**.

<p align="center">
  <img src="./results/figures_1b/01_1b_loss_vs_tokens.svg" width="49%" alt="1B FineWeb-Edu Validation Loss vs Tokens" />
  <img src="./results/figures_1b/03_1b_memory_breakdown.svg" width="49%" alt="1B Memory Breakdown Across Methods" />
</p>

---

## Abstract

Training neural networks and large language models (LLMs) on memory-constrained edge devices and single-GPU workstations is bottlenecked not by inference weights, but by training-time auxiliary states: FP32 master weights, $(O, I)$ weight gradient buffers, first/second-order optimizer moments ($8P$–$12P$ bytes), and full-precision intermediate activations. Conversely, purely discrete bit-flipping rules without latent weights fail on multi-layer architectures.

In this work, we first formalize the **Representation Trilemma** of bit-independent boolean optimization: no multi-bit scalar code ($B \ge 2$) can simultaneously satisfy (1) bit-independent monotonicity, (2) Hamming-1 cliff-free transitions, and (3) $2^B$ exponential capacity. To overcome both this discrete coding limit and the continuous memory wall, we propose **Ordered-ULP Stochastic Rounding (SR-ULP)**. Exploiting a branchless, self-inverse bitwise bijection $\Phi$ between IEEE-754 / FP8 (`float8_e4m3fn`, `float16`, `bfloat16`, `float32`) representations and monotonically ordered signed integers (`int8`/`int16`/`int32`), SR-ULP performs exact unbiased stochastic rounding directly between adjacent floating-point ULPs ($o_0$ and $o_0 \pm 1$) **in-place** without FP32 master weights ($\mathbb{E}[\mathrm{decode}(o_{\mathrm{new}})] = W_{\mathrm{tgt}}$).

We pair SR-ULP with a modular hierarchy of **credit assignment** and **subspace adaptation** mechanisms implemented across **Apple Silicon Metal**, **NVIDIA OpenAI Triton 3.8+ / CUDA C++ (with SM89+ FP8 Tensor Cores)**, and **C99**:
1. **Zero-State Local & Parallel Credit Assignment**: Stateless Sign-DFA (synthesizing Rademacher feedback matrices in GPU registers via PCG32 with `0 B` storage), 1-bit ReLU/LeakyReLU & 2-bit GELU/SiLU derivative gates, nonlinear surrogate feedback (NDFA / TD-NDFA), and $K$-hop layer-parallel Skip-SDFA.
2. **4-Pillar Transformer Training & Subspace Adaptive Moments (`SR-ULP + APOLLO` / `Sketch-APOLLO`)**: Combining zero-persistent-state causal SDPA VJP, dynamic power-of-two (`row_e8m0` / `token_e8m0`) FP8 scaling, width-aware trust-region annealing, and stateless Box-Muller low-rank moment projection (`BF16-SR` or `FP32` rank-$r$ moments) on 1-byte `FP8Linear` and `FP8Embedding` weights.

Across 631 unit tests and extensive benchmarks—spanning MNIST/Fashion-MNIST/CIFAR-10/100, ResMLP, ViT, MLP-Mixer, EleutherAI Pythia (14M–410M), and **1.01B-parameter LLM pretraining on FineWeb-Edu** (evaluated on both Apple M5 16GB MPS and NVIDIA L4 24GB CUDA)—Zero-State `SR-ULP (FP8)` cuts persistent training state to **1.0005 B/param (`965 MB` at 1B, 8.0× lower than `BP + AdamW FP16`)** while exceeding `BP + AdamW FP16` throughput on L4 (**3,155–4,399 tok/s**). Furthermore, `4-Pillar SR-ULP + APOLLO (FP8)` achieves **977.4 Test PPL** on 1B FineWeb-Edu at **1.87–2.73 B/param**, outperforming both `BP + AdamW FP16` (**1,422.4 PPL**, `7.73 GB`) and `BP + APOLLO FP16` (**994.9 PPL**, `5.55 GB`).

---

## Quickstart (3-Line In-Place 1-Byte FP8 Training)

Convert any standard PyTorch model in-place into true 1-byte/param layers (`FP8Linear` / `FP8Embedding`) via `convert_to_fp8(model)` and train without `loss.backward()` or autograd graphs using `SRULPOptimizer` (see [examples/quickstart_fp8.py](./examples/quickstart_fp8.py) for a complete runnable script):

```python
import torch, torch.nn as nn
from gray_ap import SRULPOptimizer, convert_to_fp8, convert_from_fp8

device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
model = nn.Sequential(nn.Flatten(), nn.Linear(784, 512), nn.LeakyReLU(0.05), nn.Linear(512, 10)).to(device)

# 1. Convert all nn.Linear layers in-place to 1-byte/param FP8Linear (auto-selects Metal / Triton / FP8 Tensor Core)
convert_to_fp8(model, use_fused_forward=True, kernel_backend="auto")

# 2. Attach Zero-State In-Place SRULPOptimizer (0 B optimizer state, 0 B gradient matrix, 0 B feedback matrix)
opt = SRULPOptimizer(model, float_dtype="fp8", lr=0.10, kernel_backend="auto")

# 3. Forward pass + in-place SR-ULP update (no autograd graph or loss.backward() required)
logits = model(torch.randn(128, 1, 28, 28, device=device, dtype=torch.float16))
opt.step(logits=logits, target=torch.randint(0, 10, (128,), device=device))

# Optional: Export trained 1-byte FP8 model back to standard nn.Linear (FP16) for deployment
exported_model = convert_from_fp8(model, dtype=torch.float16, inplace=False)
```

- **Local Setup (macOS Apple Silicon / Linux CUDA)**:
  ```bash
  uv sync
  uv run pytest -q
  uv run python examples/quickstart_fp8.py
  ```
- **Google Colab (T4 / L4 / A100 / H100 CUDA)**: Open [colab/SR_ULP_Colab_CUDA.ipynb](./colab/SR_ULP_Colab_CUDA.ipynb) or run `bash colab/setup_colab.sh` (see [colab/README.md](./colab/README.md) for GPU-specific recommendations).

---

## 1. Motivation: The Training Memory Wall

When training a neural network of $P$ parameters with standard backpropagation (`BP + AdamW`) or quantized Straight-Through Estimators (`FP8-STE`), auxiliary training states dominate memory consumption even when inference weights occupy only $1P$–$2P$ bytes:

1. **FP32 Master Weights & Optimizer Moments**: FP32 master weights ($4P$ bytes) plus AdamW first and second moments $m, v$ ($8P$ bytes in FP32, $4P$ bytes in FP16).
2. **Weight Gradient Buffers**: Per-layer gradient matrices $\nabla_W \mathcal{L} \in \mathbb{R}^{O \times I}$ ($4P$ bytes in FP32, $2P$ bytes in FP16).
3. **Forward Activation Caches**: Intermediate inputs $X_l$ and pre-activations $Z_l$ retained across all $L$ layers until sequential backward locking resolves.

Consequently, `FP8-STE + AdamW` requires **$17P$ bytes**, `BP + AdamW (FP32)` requires **$16P$ bytes**, and `BP + AdamW (FP16)` still requires **$8P$ bytes** of persistent state—demanding 8–16+ GB of VRAM to train a 1B-parameter model whose FP8 weights occupy under 1 GB.

Eliminating master weights via naive discrete bit-flipping (e.g., Akiho Propagation [4]) or naive low-precision updates encounters three fundamental obstacles: (i) polarity inversions or Hamming carry cliffs in multi-bit encodings, (ii) small-gradient quantization swamping on coarse grids, and (iii) credit-assignment decay and severe cross-module curvature heterogeneity across deep Transformer blocks. SR-ULP resolves these systematically across five levels: **coding theory, unbiased ULP rounding, credit assignment, subspace adaptation, and register-fused GPU kernels**.

---

## 2. Theoretical Foundations of SR-ULP

### 2.1 The Representation Trilemma of Bit-Independent Updates

Consider first a purely latent-free discrete setting where each scalar weight is stored exclusively as $B$ boolean bits $\mathbf{g} = (g_0, \dots, g_{B-1}) \in \{0, 1\}^B$, and each bit $g_k$ flips probabilistically from local error signals **without inspecting any other bit $\mathbf{g}_{-k}$**. For an integer decoding map $D: \{0, 1\}^B \to \mathbb{Z}$, let $\Delta_k(\mathbf{g}_{-k}) = D(g_k=1, \mathbf{g}_{-k}) - D(g_k=0, \mathbf{g}_{-k})$ denote the weight transition induced by flipping bit $k$:

- **Condition 1 (Bit-Independent Monotonicity)**: For every bit $k$, flipping $0 \to 1$ has a fixed polarity regardless of other bits ($\forall \mathbf{g}_{-k},\; \Delta_k(\mathbf{g}_{-k}) > 0$).
- **Condition 2 (Unit-Step Smoothness / No Hamming Cliffs)**: Any single-bit flip changes the decoded value by exactly one quantization step ($\forall k, \mathbf{g}_{-k},\; |\Delta_k(\mathbf{g}_{-k})| = 1$).
- **Condition 3 (Exponential Capacity)**: $B$ bits represent $|D(\{0, 1\}^B)| = 2^B$ distinct scalar levels.

> **Proposition 1 (Representation Trilemma)**: For any decoding function $D: \{0, 1\}^B \to \mathbb{Z}$ with $B \ge 2$, Conditions 1, 2, and 3 cannot hold simultaneously.
>
> **Proof**: When Conditions 1 and 2 both hold, $\Delta_k(\mathbf{g}_{-k}) = +1$ for all $k \in \{0, \dots, B-1\}$ and all $\mathbf{g}_{-k}$. By induction on Hamming weight, $D(\mathbf{g})$ is uniquely determined as the linear popcount sum
>
> $$
> D(\mathbf{g}) = D(\mathbf{0}) + \sum_{k=0}^{B-1} g_k
> $$
>
> whose image has cardinality $B + 1$. For every $B \ge 2$, $B + 1 < 2^B$, contradicting Condition 3. $\square$

Notably, **Reflected Gray Code** satisfies Conditions 2 and 3 (adjacent integers differ by Hamming distance 1), yet violates Condition 1 because the transition polarity of bit $k$ depends on the cumulative prefix XOR parity $P_k = \bigoplus_{j < k} g_j$ as $\mathrm{sign}(\Delta_k) = (-1)^{P_k}$. Applying a parity-blind bit-independent rule to Gray-coded weights reverses update directions in exactly half of all states, causing training collapse (`35.54%` final MNIST accuracy; Section 4.4). Achieving $2^8$–$2^{16}$ dynamic range alongside monotone unit-step transitions therefore requires **word-level order-preserving 1-ULP stochastic transitions**.

---

### 2.2 Branchless Ordered-Integer Bijection $\Phi$ for IEEE-754 and FP8

IEEE-754 floating-point formats (`float16`, `bfloat16`, `float32`) and `float8_e4m3fn` (bit width $W \in \{8, 16, 32\}$) use sign-magnitude bit layouts (`1 sign bit + biased exponent + mantissa`). Let $s = \mathrm{bitcast}_{\mathbb{Z}_W}(w) \in [-2^{W-1}, 2^{W-1}-1]$ reinterpret the raw bits of $w$ as a two's-complement signed integer, and let $M = 2^{W-1} - 1$ (`0x7F` for 8-bit, `0x7FFF` for 16-bit, `0x7FFFFFFF` for 32-bit). We define $\Phi: \mathbb{Z}_W \to \mathbb{Z}_W$ ([src/gray_ap/float_ap.py](./src/gray_ap/float_ap.py)) by:

$$
\Phi(s) = \begin{cases}
s \oplus M & (s < 0) \\
s & (s \ge 0)
\end{cases}
\;= s \oplus \bigl((s \gg (W - 1)) \mathbin{\&} M\bigr)
$$

$\Phi$ satisfies four key properties:
1. **Branchless Self-Inverse Bijection (Involution)**: Evaluable in two bitwise operations using arithmetic right shift, with $\Phi^{-1}(o) = \Phi(o)$.
2. **Strict Order Isomorphism**: For all finite floating-point numbers $w_1, w_2 \in [-w_{\max}, +w_{\max}]$ (normalizing $-0.0 \mapsto +0.0$),
   $$
   w_1 < w_2 \iff \Phi(\mathrm{bitcast}(w_1)) < \Phi(\mathrm{bitcast}(w_2))
   $$
3. **Exact 1-ULP Adjacency Across Exponent Binades**: Integer addition/subtraction $o \mapsto o \pm 1$ in ordered space corresponds exactly to $\mathrm{nextafter}(w, \pm\infty)$ in floating-point space, seamlessly crossing mantissa-to-exponent carry boundaries and subnormal-to-normal transitions.
4. **Hardware-Level `NaN` / `Inf` Elimination**: Integer clamping onto the finite ordered interval $[o_{\min}, o_{\max}]$ corresponding to $[-w_{\max}, +w_{\max}]$ structurally prevents any overflow into `NaN` or `±Inf`.

---

### 2.3 Unbiased Ordered-ULP Stochastic Rounding (SR-ULP) and Variance Control

Given a low-precision weight tensor $W_l$ (stored natively as FP16 or `float8_e4m3fn` with per-row/per-tensor scale $\alpha_l$) and a desired continuous update $\Delta W_l$ (in its zero-state form, $-\eta G_l - \eta \lambda W_l$), define the clamped target:

$$
W_{\mathrm{tgt}} = \mathrm{clamp}\bigl(W_l + \Delta W_l,\; -w_{\max, l},\; +w_{\max, l}\bigr)
$$

(evaluated in code space $Q_{\mathrm{tgt}} = W_{\mathrm{tgt}} / \alpha_l$ for scaled FP8). The bracketing representable floating-point neighbors $(v_0, v_1)$ are obtained directly in ordered-integer space via $o_0 = \Phi(\mathrm{bitcast}(\mathrm{cast}(W_{\mathrm{tgt}})))$, $v_0 = \mathrm{decode}(o_0)$, and $\mathrm{dir} = \mathrm{sign}(W_{\mathrm{tgt}} - v_0) \in \{-1, 0, +1\}$:

$$
o_1 = \mathrm{clamp}(o_0 + \mathrm{dir},\; o_{\min},\; o_{\max}), \qquad v_1 = \mathrm{decode}(o_1)
$$

(in `float8_e4m3fn` GPU kernels, an 8-step binary search over a 256-entry shared-memory LUT directly locates the bracketing pair $(o_0, o_0+1)$ satisfying $v_0 \le Q_{\mathrm{tgt}} \le v_1$). Drawing $u \sim \mathcal{U}[0, 1)$ in registers via coordinate-seeded PCG32 hashing, SR-ULP transitions according to:

$$
p = \mathrm{clamp}\left(\frac{|W_{\mathrm{tgt}} - v_0|}{|v_1 - v_0|},\; 0,\; 1\right), \qquad
o_{\mathrm{new}} = \begin{cases}
o_1 & (u < p) \\
o_0 & (u \ge p)
\end{cases}
$$

and writes $\mathrm{bitcast}^{-1}(\Phi^{-1}(o_{\mathrm{new}}))$ **in-place** back to $W_l$.

> **Proposition 2 (Exact Unbiasedness & Bounded Rounding Variance)**: For any bracketing ULP pair $(v_0, v_1)$ with local spacing $\Delta_{\mathrm{ULP}} = |v_1 - v_0|$ and any target $W_{\mathrm{tgt}} \in [\min(v_0, v_1), \max(v_0, v_1)]$, the updated weight $\tilde{W} = \mathrm{decode}(o_{\mathrm{new}})$ satisfies:
>
> $$
> \mathbb{E}[\tilde{W} \mid W_{\mathrm{tgt}}] = (1 - p)v_0 + p v_1 = W_{\mathrm{tgt}}, \qquad
> \mathrm{Var}[\tilde{W} \mid W_{\mathrm{tgt}}] = p(1 - p)\Delta_{\mathrm{ULP}}^2 \le \frac{1}{4}\Delta_{\mathrm{ULP}}^2
> $$

**Key Stabilization Mechanisms**:
- **Eliminating Quantization Swamping**: Even when $|\Delta W_l| \ll \Delta_{\mathrm{ULP}}$ (where Round-to-Nearest yields zero movement), SR-ULP fires 1-ULP updates with probability $p = |\Delta W_l| / \Delta_{\mathrm{ULP}} > 0$, integrating arbitrarily small gradients without bias over time without FP32 master weights.
- **Width-Aware $w_{\mathrm{rms}}$ Scaling (`row_e8m0`) & Inverse-Temperature Trust-Region Cooling**: As layer fan-in $d_{\mathrm{in}}$ grows, initial weight RMS shrinks as $\sigma_W \propto 1/\sqrt{d_{\mathrm{in}}}$ (e.g., $\sigma_W \approx 0.022$ at $d=2048$ in `Pythia-1B`). SR-ULP aligns the FP8 dynamic range to each row's RMS via exact power-of-two exponent scales (`row_e8m0`, 8-bit exponent metadata with zero mantissa rounding loss), enforces row-wise trust-region caps (`step_cap`), and anneals $w_{\max}$ and Softmax error temperature $\tau$ over training.
- **1-ULP LayerNorm Bias Compensation**: When converting pretrained checkpoints to 1-byte FP8, mean output drift induced by weight quantization error $\Delta W = W_{\mathrm{orig}} - W_{\mathrm{fp8}}$ is absorbed into adjacent LayerNorm/bias parameters via 1-ULP compensation (`0 B` extra memory), cutting zero-shot FP8 PPL degradation on `Pythia-70M` from `265.1` to `142.2`.

---

### 2.4 Credit Assignment Hierarchy

SR-ULP decouples **in-place weight rounding** from **credit assignment**, supporting a modular spectrum of feedback mechanisms ([src/gray_ap/float_ap.py](./src/gray_ap/float_ap.py), [src/gray_ap/ndfa.py](./src/gray_ap/ndfa.py)):

1. **Stateless Sign-DFA (SDFA) + 1-Bit / 2-Bit Activation Derivative Gates (`0 B` Feedback Storage)**:
   - Instead of storing dense random feedback matrices $B_l \in \mathbb{R}^{C \times H_l}$, Stateless Sign-DFA synthesizes Rademacher entries $\{-1/\sqrt{H_l}, +1/\sqrt{H_l}\}$ **on-the-fly inside GPU registers** from the MSB of a PCG32 hash of `(layer_seed, c, h)` (**0 Bytes** of feedback memory). For large-vocabulary LLMs ($V = 50,304$), **Subspace SDFA** routes logits residuals through a compact stateless subspace $\mathcal{O}(V \to r_{\mathrm{sub}})$.
   - Pre-activation tensors $Z_l$ are discarded during the forward pass, retaining only **1-bit sign masks** $\mathbf{1}[Z_l > 0]$ for ReLU/LeakyReLU (**16× smaller** than FP16) or **2-bit packed piecewise derivative gates** for GELU/SiLU (**8× smaller** than FP16).
2. **Nonlinear Surrogate Feedback (NDFA / TD-NDFA) & Layer-Parallel $K$-Hop Skip-SDFA**:
   - Approximates nonlinear residual and attention Jacobians via lightweight SR-ULP-trained surrogate banks or temporal-difference targets (`TD-NDFA`).
   - **$K$-Hop Skip-SDFA (with `skip_recompute=True`)**: Combines $K$-block local skip projections with intra-block activation recomputation—shrinking physical activation cache on a 1.01B model from **258.1 MB to 50.0 MB (5.2× reduction)** while enabling true **Layer-Parallel** kernel dispatch.
3. **4-Pillar End-to-End Transformer Credit Assignment**:
   Achieves **$\cos_{\mathrm{credit}} = 0.9895\text{–}0.9898$** alignment with exact BP across all 65 layers of a 1.01B Transformer while avoiding autograd graph storage:
   - **Pillar 1 (Residual Stream Transport & Dynamic Quantization)**: Exact residual error propagation paired with `fp8` or dynamic `token_e8m0` activation compression.
   - **Pillar 2 (Zero-Persistent-State Fused Causal SDPA VJP)**: Reconstructs $(dQ, dK, dV)$ block-locally via Flash/SDPA VJP with power-of-two cotangent pre-scaling (`_sdpa_causal_vjp`), avoiding $O(T^2)$ attention matrix storage and FP16 underflow.
   - **Pillar 3 (Newton-Schulz Orthogonalization & Subspace Conditioning)**: Prevents singular-value collapse across deep projections.
   - **Pillar 4 (Channel-Adaptive Subspace Moment Scaling)**: Described in Section 2.5.

---

### 2.5 Fusing 1-Byte SR-ULP with Subspace Adaptive Moments (`SR-ULP + APOLLO` / `Sketch-APOLLO`)

Our factorial ablations (Section 4.3 and 1B experiments in Section 4.1) reveal a central insight: **on deep Transformers, the convergence gap between pure Zero-State SR-ULP and `BP + AdamW` stems not from FP8 quantization noise, but from severe cross-module curvature heterogeneity (SGD vs. adaptive second-moment scaling across QKV, MLP, Embedding, and LM Head)**.

To bridge this gap without full $8P$-byte AdamW states or FP32 master weights, we integrate the canonical **APOLLO** algorithm (Zhu et al. [11]) in [src/gray_ap/apollo_core.py](./src/gray_ap/apollo_core.py) directly with **in-place 1-byte FP8 SR-ULP**:

1. **Zero-Storage Deterministic Box-Muller Gaussian Projection**: From an epoch seed $s_e$ refreshed every 200 steps, a Gaussian projection $P_t \in \mathbb{R}^{I \times r}$ ($\mathcal{N}(0, 1/r)$ for $O \ge I$) is synthesized statelessly on GPU (`0 B` persistent projection storage) to project $G_l \in \mathbb{R}^{O \times I}$ onto $R_t = G_l P_t \in \mathbb{R}^{O \times r}$ ($r \ll \min(O, I)$).
2. **Low-Rank Adam Moments (`FP32` or Unbiased `BF16-SR`)**: Exponential moving averages $(M_t, V_t)$ are maintained exclusively in the compact $(O, r)$ subspace to compute channel-wise adaptive scales
   $$
   s_{t, i} = \frac{\bigl\| \hat{M}_{t, i, :} / (\sqrt{\hat{V}_{t, i, :}} + \epsilon) \bigr\|_2}{\| R_{t, i, :} \|_2 + 10^{-8}}
   $$
   paired with a sync-free Fira norm-growth limiter ($\|\tilde{G}_t\|_F / \|\tilde{G}_{t-1}\|_F \le \gamma = 1.01$). In **`BF16-SR` moment mode** (`round_f32_to_bf16_sr`), the low-rank moments themselves are stored in `bfloat16` via stateless unbiased stochastic rounding, halving moment memory again.
3. **In-Place FP8 SR-ULP Writeback**: The adaptively scaled step $\Delta W_l = -\eta_t \cdot \mathrm{diag}(\mathbf{s}_t) G_l - \eta \lambda W_l$ is rounded directly onto 1-byte `FP8Linear` weights via SR-ULP with zero FP32 master weights.
4. **Ultra-Compact `Sketch-APOLLO` (`1.026 B/param`)**: Applies rank-$r=32$ trust-region-clamped low-rank moments across *all* 2D matrices (including vocabulary embeddings and LM heads), compressing total optimizer state for a **1.01B-parameter LLM to just 24.2 MB (995.0 MB total steady-state RAM)**.

---

## 3. Multi-Backend Fused Kernel Architecture

[src/gray_ap/kernels/dispatcher.py](./src/gray_ap/kernels/dispatcher.py) symmetrically dispatches across hardware backends:

| Backend | Module | Hardware & Fused Kernel Capabilities |
|---|---|---|
| **Apple Silicon Metal** (`metal`) | [src/gray_ap/kernels/metal.py](./src/gray_ap/kernels/metal.py) | 64×64 register-tiled outer product $\frac{1}{B}E_l^\top X_l$ + PCG32 + Ordered-ULP in-place FP16/FP8 writeback (**`0 B` weight gradient buffer**), 256-entry shared-LUT direct FP8 GEMM, fused Stateless Sign-DFA + 1b/2b gating, `libIOReport` hardware energy/power profiler (`J` / `W`) |
| **NVIDIA Triton 3.8+ / CUDA C++** (`triton`, `cuda`) | [src/gray_ap/kernels/cuda_triton.py](./src/gray_ap/kernels/cuda_triton.py) | Unsigned `uint32` PCG32 Triton JIT fused SR-ULP kernels, CUDA C++ 64×64 inline extension, **SM89+ (Ada L4 / Hopper H100) hardware FP8 Tensor Core GEMM (`torch._scaled_mm`)**, fused APOLLO low-rank projection & Softmax-CE residual kernels |
| **Edge C99** (`cpu_c`) | [src/gray_ap/kernels/cpu_c/](./src/gray_ap/kernels/cpu_c) | Dependency-free single-header C99 implementation of ordered-integer SR-ULP and bit-packed operations for microcontrollers and embedded CPUs |

### Strict Memory Breakdown at 1.01B Scale (`Pythia-1B`, $P = 1,011,781,632$, $B=4, T=256$)

| Method | Weights (MB) | Opt State (MB) | Grad $\nabla W$ (MB) | Persistent Bytes/Param | Measured Steady RAM (MB) | Characteristics |
|---|---:|---:|---:|---:|---:|---|
| `BP + AdamW (FP32)` | 3,859.6 | 7,719.3 | 3,859.6 | **16.00 B** | **OOM (>15.4 GB)** | Exceeds 16 GB unified memory |
| `BP + AdamW (FP16 + FP32 mom)` | 1,929.8 | 7,719.3 | 0.0 (freed) | **10.00 B** | 9,684.1 MB | Severe memory pressure / paging |
| `BP + AdamW (FP16)` | 1,929.8 | 3,859.6 | 1,929.8 | **8.00 B** | 7,747.3 MB | Standard half-precision baseline |
| `BP + APOLLO (FP16)` [11] | 1,929.8 | 1,671.3 | 1,929.8 | **5.73 B** | 5,589.0 MB | Retains $2P$ FP16 weights + $2P$ BP grads |
| `ECO (FP8, Masterless)` | 965.0 | 3,860.2 | 0.0 | **5.00 B** | 4,843.1 MB | Retains full-matrix optimizer moments |
| **`SR-ULP 4-Pillar + APOLLO (FP8)`** | **965.0** | **1,671.3** | **0.0** | **2.73 B** | **2,668.2 MB** | **Best PPL (beats `BP+APOLLO` & `BP+AdamW`)** |
| **`SR-ULP 4-Pillar + APOLLO (FP8, BF16-SR)`** | **965.0** | **835.6** | **0.0** | **1.87 B** | **1,818.6 MB** | **BF16-SR moments; `4.26×` lower RAM vs BP16** |
| **`SR-ULP 4-Pillar + Sketch-APOLLO (FP8)`** | **965.0** | **24.2** | **0.0** | **1.03 B** | **995.0 MB** | **All-2D rank-32; beats `BP+AdamW` & `ECO`** |
| **`SR-ULP 4-Pillar Zero-State (FP8)`** | **965.0** | **0.0** | **0.0** | **1.0005 B** | **968.9 MB** | **`0 B` extra state, `8.0×` lower RAM, fastest** |
| **`SR-ULP Streaming Block-Local (FP8)`** | **965.0** | **0.0** | **0.0** | **1.0005 B** | **968.9 MB** | **Only 17.0 MB physical activations (1.12 GB peak)** |

---

## 4. Comprehensive Empirical Results

### 4.1 1.01B-Parameter LLM Pretraining (`Pythia-1B` on FineWeb-Edu)

We evaluate `Pythia-1B` ($L=16, d=2048, d_{\mathrm{ff}}=8192, V=50,304$, **$1,011,781,632$ parameters**) on FineWeb-Edu sequences ($B=4, T=256$, 300 steps = $307,200$ tokens, WSD schedule) across both **NVIDIA L4 (24 GB VRAM, Ada SM89 FP8 Tensor Core + Triton)** and **Apple M5 (16 GB Unified RAM, Metal Compute Shaders + hardware energy telemetry)** ([results/colab_cuda/long_300step_comparison.json](./results/colab_cuda/long_300step_comparison.json), [results/fineweb_edu_1b_results.json](./results/fineweb_edu_1b_results.json)).

#### (A) NVIDIA L4 CUDA (24 GB, SM89 FP8 Tensor Core) — 300-Step Comparison

| Method | Weight Dtype | Steady VRAM (MB) | Peak VRAM (MB) | Throughput (tok/s) | Final Val Loss | Final Test Loss | **Final Test PPL** ↓ |
|---|:---:|---:|---:|---:|---:|---:|---:|
| `BP + AdamW (FP16)` | FP16 | 7,727.4 | 9,665.4 | 3,123.5 | 7.3278 | 7.2601 | 1,422.42 |
| `BP + APOLLO (FP16, matched LR)` | FP16 | 5,551.0 | 6,271.5 | 1,682.7 | 6.9960 | 6.9027 | 994.93 |
| **`SR-ULP 4-Pillar Zero-State (FP16)`** | FP16 | **1,929.8 (1/4.0)** | **3,506.4** | **3,274.6 (1.05×)** | 7.5039 | 7.4371 | 1,697.81 |
| **`SR-ULP 4-Pillar Zero-State (FP8)`** | **FP8 (1B)** | **965.4 (1/8.0)** | **2,602.9** | **3,154.6 (1.01×)** | 7.5062 | 7.4425 | 1,706.96 |
| **`SR-ULP 4-Pillar + APOLLO (FP16)`** | FP16 | **3,605.1 (1/2.1)** | 5,197.1 | **1,786.3** | **6.9715** | **6.8803** | **972.93** |
| **`SR-ULP 4-Pillar + APOLLO (FP8)`** | **FP8 (1B)** | **2,640.7 (1/2.9)** | **4,278.7** | **1,750.4** | **6.9784** | **6.8849** | **977.43** |

> **Key Takeaways (NVIDIA L4)**:
> - `SR-ULP 4-Pillar + APOLLO (FP8)` updates 1-byte FP8 weights directly in-place yet converges **within 0.0046 nats of its FP16 counterpart (`977.43` vs. `972.93` Test PPL)**—surpassing both `BP + AdamW (FP16)` (`1,422.42`) and canonical `BP + APOLLO (FP16)` (`994.93`) while cutting steady VRAM by **2.93× (`7,727 → 2,641 MB`)** and peak VRAM by **2.26× (`9,665 → 4,279 MB`)**.
> - Pure Zero-State `SR-ULP 4-Pillar (FP8)` runs in **965.4 MB steady VRAM (8.0× reduction)** and outpaces `BP + AdamW (FP16)` via SM89 FP8 Tensor Cores and Triton fused kernels (reaching **4,398.9 tok/s** vs. `BP + AdamW` **3,024.8 tok/s** = **1.45× speedup** in steady-state Suite 3 benchmarks).

#### (B) Apple M5 MPS (16 GB Unified Memory) — 300-Step Comparison with Hardware Energy Telemetry

| Method | Steady RAM (MB) | Throughput (tok/s) | Avg Power / Total Energy | Final Test Loss | **Final Test PPL** ↓ |
|---|---:|---:|---:|---:|---:|
| `BP + AdamW (FP32)` | **OOM (>15.4 GB)** | — | — | — | OOM |
| `BP + AdamW (FP16)` | 7,747.3 | 743.6 | 6.38 W / 2,642 J | 7.2612 | 1,423.92 |
| `ECO (FP8)` | 4,843.1 | 233.1 | 5.31 W / 6,975 J | 7.2724 | 1,440.02 |
| `BP + APOLLO (FP16)` | 5,556.9 | 333.8 | 5.21 W / 3,728 J | 6.9642 | 1,058.02 |
| **`SR-ULP 4-Pillar Zero-State (FP16)`** | **1,936.8 (1/4.0)** | **934.9 (1.26×)** | **7.53 W / 2,473 J** | 7.3937 | 1,625.76 |
| **`SR-ULP 4-Pillar Zero-State (FP8)`** | **968.9 (1/8.0)** | 544.8 | 7.31 W / 4,097 J | 7.4294 | 1,684.80 |
| **`SR-ULP Skip-SDFA K=2 + Sketch-APOLLO (FP8)`** | **995.0 (1/7.8)** | **712.1** | 6.99 W / 3,013 J | **7.1414** | **1,263.24** |
| **`SR-ULP 4-Pillar + Sketch-APOLLO (FP8)`** | **995.0 (1/7.8)** | 459.0 | 7.55 W / 5,056 J | **7.1475** | **1,270.86** |
| **`SR-ULP 4-Pillar + APOLLO (FP8, BF16-SR mom)`** | **1,818.6 (1/4.3)** | 598.3 | 6.20 W / 3,186 J | **6.8893** | **981.68** |
| **`SR-ULP 4-Pillar + APOLLO (FP8)`** | **2,668.2 (1/2.9)** | 627.7 | 6.87 W / 3,361 J | **6.8904** | **982.76** |
| **`SR-ULP 4-Pillar + APOLLO (FP16)`** | 3,636.1 (1/2.1) | 679.1 | 6.28 W / 2,843 J | **6.8872** | **979.64** |

#### (C) 1.01B Same-State 6-Metric Update Alignment & Model Scaling Law (`70M → 1.01B`)

<p align="center">
  <img src="./results/figures_1b/06_1b_layerwise_alignment.svg" width="49%" alt="1B Layerwise Gradient Alignment" />
  <img src="./results/figures_1b/05_model_size_scaling_law.svg" width="49%" alt="Model Size Scaling Law 70M to 1B" />
</p>

Probing exact same-state cosine alignment against ground-truth BP gradients and reference optimizer steps across all 65 parameter tensors of `Pythia-1B`:
- **Credit Assignment Fidelity**: `4-Pillar` achieves **$\cos_{\mathrm{credit}} = 0.9898$** in FP16 and **$\cos_{\mathrm{credit}} = 0.9895$** in FP8.
- **Unbiased Stochastic Rounding Verification**: For `SR-ULP + APOLLO (FP8)`, pre-rounding update alignment against canonical FP32-master APOLLO is **$\cos_{\mathrm{update, pre}} = 0.9852$**, and analytical expected post-rounding alignment is **$\cos(\mathbb{E}[\Delta W_{\mathrm{post}}], \Delta W_{\mathrm{pre}}) = 1.000000$** to machine precision. Although individual FP8 steps fire sparse ULP jumps on `20.4%` of parameters per step (single-draw $\cos_{\mathrm{post}} = 0.332$), unbiased multi-step integration converges to virtually identical Test PPL (`982.8` vs. `979.6`).
- **Neural Scaling Law $L(N) = L_\infty + A N^{-\alpha}$ (`70M → 160M → 410M → 1.01B`)**: Fitted asymptotic loss $L_\infty$ reaches **$2.482$** for `SR-ULP + APOLLO (FP8)` and **$2.833$** for `SR-ULP + Sketch-APOLLO (FP8)` vs. **$2.823$** for `BP + AdamW (FP16)`, confirming clean power-law scaling with model capacity.

---

### 4.2 EleutherAI Pythia (14M–410M): Scratch Training, Pretrained Fine-Tuning, and Max Trainable Scale

Evaluated on GPT-NeoX architectures ($V = 50,304$ with `FP8Embedding` + `FP8Linear`) on WikiText-2 ([results/pythia_llm_results.json](./results/pythia_llm_results.json), [results/rigorous_evaluation_results.json](./results/rigorous_evaluation_results.json)):

1. **Scratch `Pythia-14M` Language Modeling**: Zero-state `SR-ULP Step-Eff + Anneal (FP8)` achieves **634.52 Test PPL**, `SR-ULP Picard (FP8)` achieves **647.15**, and `0 B`-feedback `SR-ULP Orthogonal-SDFA (FP8)` reaches **606.84**—all outperforming `BP + AdamW (FP16)` (**856.44**) and `BP + AdamW (FP32)` (**1,035.68**) by mitigating small-corpus overfitting.
2. **Pretrained HuggingFace Checkpoint Fine-Tuning (`EleutherAI/pythia-14m` & `pythia-70m`)**:
   - On `Pythia-70M`, `SR-ULP E2E (FP16)` reaches **68.51 Test PPL** (substantially better than `BP + AdamW FP16` at **94.94** and close to `BP + AdamW FP32` at **65.15**), while 1-byte `SR-ULP 4-Pillar (FP8)` (**95.36**), `Streaming Block-Local (FP16)` (**95.18**), and `Stateless SDFA (FP16)` (**96.10**) match `BP + AdamW (FP16)`.
3. **Maximum Trainable Model Size Under Hard RAM Caps (`14M → 31M → 70M → 160M → 410M`)**:
   - On `Pythia-410M` ($4.05 \times 10^8$ parameters), `SR-ULP Streaming (FP8)` trains in **389.7 MB total memory** (`386.7 MB` weights + `3.0 MB` activations + `0 B` optimizer/grad state), while `SR-ULP E2E (FP16)` runs **1.42× faster** than `BP + AdamW (FP16)` (`1,639.6` vs. `1,151.7 tok/s`; **3.10× faster** than FP32).
   - Under hard subprocess memory caps of **1,536 MB** and **3,584 MB**, all `BP + AdamW` variants (FP32, FP16, and Activation Checkpointing) top out at **`Pythia-70M`**, whereas `SR-ULP` trains **`Pythia-410M` (5.8× larger model)**.

---

### 4.3 Multi-Axis Baseline Zoo, Factorial Ablations (5×4 & 3×3), and Depth Scaling

Key findings from [results/rigorous_evaluation_results.json](./results/rigorous_evaluation_results.json), [results/paper_gaps_results.json](./results/paper_gaps_results.json), [results/ablation_3x3_results.json](./results/ablation_3x3_results.json), and [results/layer_parallel_sdfa_results.json](./results/layer_parallel_sdfa_results.json):

<p align="center">
  <img src="./results/figures/08_pareto_quality_vs_memory.svg" width="49%" alt="Quality vs Memory Pareto Frontier" />
  <img src="./results/figures/12_memory_breakdown_stacked.svg" width="49%" alt="Stacked Memory Breakdown" />
</p>

1. **12–33 Method Baseline Zoo & 5-Seed Statistical Significance (`Pythia-14M` FineWeb-Edu, Suites B & C)**:
   - Benchmarked against `BP + AdamW` (`160.6 MB` peak), `8-bit AdamW` (`133.8 MB`), `GaLore` [10] (`208.0 MB`), `APOLLO` [11] (`208.8 MB`), `APOLLO-Mini` (`206.2 MB`), `Adafactor`, `Muon`, `LOMO` [12], `MeZO` [3], `Forward-Forward` [9], `Synthetic Gradients`, `DFA` (`780.0 MB`), and JVP `Forward Gradient` (`109.1 MB`, Val PPL `54,161`). `SR-ULP (FP8)` cuts peak memory to **`13.8 MB` (11.6× lower than `BP + AdamW`)**, and `SR-ULP + APOLLO (FP8)` reaches the target loss across **5/5 seeds (`0.0%` divergence rate)** in **`41.1 MB` (5.1× lower than `BP + APOLLO`)**.
   - **Maximum Batch Size Under a 512 MB Cap (Suite C)**: `BP + APOLLO` tops out at `B=24` and `BP + AdamW` at `B=32`, whereas `SR-ULP` (`FP16`, `FP8`, and `FP8 + APOLLO`) all accommodate the maximum tested **`B=64` (2.0–2.7× larger batch)**.
2. **Orthogonal Factorial Ablations (3×3 ViT/ResMLP & 5×4 Transformer Credit × Update Matrix)**:
   - On CIFAR-10 ViT (FP8), the 3×3 factorial (`{BP, NDFA, DFA} × {SGD, SGD+SR-ULP, Newton-Schulz+SR-ULP}`) isolates **+2.39 pt** mean gain from SR-ULP alone (**+6.69 pt** on DFA: `15.33% → 22.02%`), **+6.85 pt** from Newton-Schulz orthogonalization, and **+8.33 pt** from NDFA over DFA—allowing `NDFA + NS + SR-ULP (FP8)` (`35.83%`) to surpass `BP + SGD (FP8)` (`35.20%`).
   - On the 5×4 Transformer matrix (`{BP, DFA, NDFA, SDFA, 4-Pillar} × {SGD, AdamW, APOLLO, SR-ULP}`), `4-Pillar + AdamW` (`8.288` Val Loss) matches/exceeds exact `BP + AdamW` (`8.410`), confirming that `4-Pillar` resolves Transformer credit assignment.
3. **Depth Scaling & True Layer-Parallel Execution (`L ∈ {4, 8, 12, 16}` & Suite D up to `L=64`)**:
   - Freed from backward locking, `Layer-Parallel SDFA` achieves **1.56× speedup** over sequential SDFA and **2.23× speedup** over `BP + AdamW (FP16)` at depth $L=16$ (`1.93 ms` vs. `4.29 ms`), while cutting `torch.profiler` total operator launches by **61.7%** (`4,865 → 1,862` ops).

---

### 4.4 Vision Classification, PEFT Adapters, 87.15M OOM Wall, and Trilemma Verification

#### (A) 3-Dataset × 3-Seed Pareto Comparison (Route A: 3-Layer MLPs)

Mean ± SD across 3 seeds on MNIST / Fashion-MNIST (`784→500→500→10`, $0.65\mathrm{M}$) and CIFAR-10 (`3072→1024→512→10`, $3.68\mathrm{M}$) ([results/route_a_results.json](./results/route_a_results.json)):

| Method | MNIST Best (%) | Fashion-MNIST Best (%) | CIFAR-10 Best (%) | CIFAR-10 Final (%) | CIFAR-10 Train RAM | CIFAR-10 Speed (s/ep) |
|---|---:|---:|---:|---:|---:|---:|
| `1-Layer Linear (BP + Adam FP16)` | 92.59 ± 0.01 | 84.42 ± 0.04 | 38.47 ± 0.53 | 36.54 ± 0.41 | 0.98 MB | 0.122s |
| `BP + Adam (FP32)` | 98.31 ± 0.01 | 89.45 ± 0.31 | **54.02 ± 0.23** | 52.77 ± 0.39 | 59.10 MB | 1.476s |
| `FP8-STE + Adam (FP32 master)` | 98.18 ± 0.10 | **89.51 ± 0.10** | 53.83 ± 0.22 | 52.37 ± 1.10 | 62.61 MB | 2.403s |
| `BP + Adam (FP16)` | **98.38 ± 0.10** | 89.31 ± 0.25 | 53.71 ± 0.73 | 52.44 ± 1.08 | 29.55 MB | 0.749s |
| `DFA + Adam (FP16)` [1] | 97.07 ± 0.11 | 86.53 ± 0.36 | 41.76 ± 0.74 | 39.14 ± 0.26 | 29.58 MB | 0.971s |
| `DRTP (FP16)` [2] / `MeZO (FP16)` [3] | 46.38 / 60.86 | 40.74 / 59.51 | 13.83 / 17.83 | 10.00 / 17.53 | 15.20 / 7.32 MB | 0.346s / 1.146s |
| **`SR-ULP: FP16 In-Place (Metal)`** | 96.65 ± 0.03 | 85.91 ± 0.21 | **53.69 ± 0.14** | **53.58 ± 0.07** | **8.16 MB (1/3.6)** | **0.371s (2.02×)** |
| **`SR-ULP: FP16 + FP8-Act (Metal)`** | 96.64 ± 0.02 | **86.05 ± 0.12** | 53.64 ± 0.06 | 53.52 ± 0.08 | **7.60 MB (1/3.9)** | **0.401s (1.87×)** |
| **`SR-ULP: FP8 + FP8-Act (Metal)`** | **96.55 ± 0.08** | 85.88 ± 0.22 | **53.33 ± 0.15** | **53.28 ± 0.21** | **4.09 MB (1/7.2)** | **0.614s (1.22×)** |

#### (B) Class-Count Scaling (`C = 10, 47, 100`), Frozen-Backbone PEFT, and Continual Drift Recovery

From [results/beyond_mnist_results.json](./results/beyond_mnist_results.json):
- **Class-Count Scaling (`C = 10 → 47 → 100`)**: At $C=100$ classes (CIFAR-100 features), where `DFA + Adam (FP16)` drops to `23.29%` and `MeZO` to `0.91%`, `SR-ULP (FP16)` reaches **`41.90%`** and `SR-ULP (FP8)` reaches **`41.36%`**, outperforming both `BP + AdamW (FP16)` (`40.27%`) and `BP + AdamW (FP32)` (`39.97%`).
- **Frozen-Backbone PEFT Adapter Training (CIFAR-10)**: `SR-ULP (FP16)` (**`64.40%`**) and `SR-ULP (FP8)` (**`64.30%`**) match `BP + SGD (FP16)` (`64.29%`) and beat `DFA + Adam` (`53.63%`) by **+10.7 pt**, while continual distribution-drift adaptation runs in **6.5× less training memory (`0.71 MB` vs. `4.66 MB`)**.

#### (C) Breaking the Hardware OOM Wall on an 87.15M-Parameter MLP

Subprocess hard memory-cap boundary tests (`L=6, H=4096, N=512`, $P=87.15\mathrm{M}$):

| Hard RAM Cap | **Metal FP8 SR-ULP**<br>(79.2 MB used) | **Metal FP16 SR-ULP**<br>(146.6 MB used) | `BP + Adam FP16`<br>(577.8 MB used) | `BP + Adam FP32`<br>(1,156.3 MB used) | `FP8-STE + Adam`<br>(1,424.8 MB used) |
|---:|:---:|:---:|:---:|:---:|:---:|
| **120 MB** | **OK (67.7 ms)** | OOM | OOM | OOM | OOM |
| **200 MB / 360 MB** | **OK (67.6 ms)** | **OK (37.6 ms)** | OOM | OOM | OOM |
| **650 MB** | **OK (68.0 ms)** | **OK (37.9 ms)** | OK (41.9 ms) | OOM | OOM |
| **1,200 MB** | **OK (67.2 ms)** | **OK (37.3 ms)** | OK (41.9 ms) | OK (111.2 ms) | OOM |

#### (D) Empirical Verification of the Representation Trilemma vs. SR-ULP (MNIST 3-Layer MLP)

| Encoding & Update Rule | Bit-Indep. | Cliff-Free | Distinct Levels | MNIST Best | MNIST Final | Behavior Summary |
|---|:---:|:---:|---:|---:|---:|---|
| Control: Pure Gray (parity-blind) | Yes | Yes | $2^B$ | 61.29% | 35.54% | Prefix parity flips polarity in 50% of states |
| Relaxation 1: Unary Popcount (`uint32`, 32b) | Yes | Yes | $B+1$ (33) | 86.45% | 86.45% | Stable, but capped by $B+1$ linear resolution |
| Relaxation 2: Binary + $2^{-j}$ Inertia (8b) | Yes | No | $2^B$ (256) | 75.98% | 62.18% | Carry cliffs & MSB freezing at higher bit-widths |
| Relaxation 3: Gray + 1-bit XOR + Inertia (8b) | 1b wire | Yes | $2^B$ (256) | 77.05% | 77.05% | Eliminates reversal, but MSB freezes under inertia |
| Relaxation 4: Keep-or-Revert Perturbation (8b) | Yes | Yes | $2^B$ (256) | 29.37% | 22.56% | High multi-layer perturbation variance stalls learning |
| **Proposed: SR-ULP (`FP8Linear` + 1b Gate)** | Word-level | **1-ULP** | **256 (log)** | **96.60%** | **96.43%** | **1 B/param, 0 B extra state, surpasses linear bound** |

---

## 5. Practical Guide: Mode Selection & Limitations

1. **Ultra-Constrained Edge Training, MLPs, and Frozen-Backbone PEFT / Adapters (`1.00 B/param`, `0 B` Extra State)**:
   - Use `SRULPOptimizer(..., float_dtype="fp8")` (Stateless Sign-DFA for MLPs/adapters; `parallel_mode="streaming_block_local"` or `skip_sdfa` for sequence models). Trains within virtually the same memory footprint as FP8 inference.
2. **Deep Transformers & 1B+ LLM Pretraining / Full Fine-Tuning (`1.03–1.87 B/param`)**:
   - For minimum memory (`~1.03 B/param`), use **`Sketch-APOLLO (FP8)`** (`channel_adapt_mode="sketch_apollo"`).
   - For maximum convergence quality beating `BP + AdamW` and `BP + APOLLO` (`~1.87 B/param`), use **`4-Pillar SR-ULP + APOLLO (FP8, BF16-SR moment)`**.
3. **Architectural Scope & Current Limitations (Suite E Findings)**:
   - Applying purely random fixed projections (DFA/SDFA) directly to unadapted spatial convolutional backbones (e.g., scratch `ResNet-18` on CIFAR-100 in Suite E) suffers from poor spatial gradient alignment. Conversely, modern **Linear/Embedding-centric architectures—Transformers (GPT-NeoX / Pythia / Llama SwiGLU+RoPE), ViTs, MLP-Mixers, ResMLPs, and PEFT adapters on frozen backbones**—directly benefit from our fused Metal, Triton, and FP8 Tensor Core kernels.

---

## 6. Repository Structure & Reproducibility

### Directory Layout

- [src/gray_ap/](./src/gray_ap) — Core installable PyTorch library
  - [float_ap.py](./src/gray_ap/float_ap.py): `SRULPOptimizer` / `FloatBitAPOptimizer`, `FP8Linear`, `FP8Embedding`, ordered-integer bijection, and 4-Pillar / Skip-SDFA / TD-NDFA engines
  - [apollo_core.py](./src/gray_ap/apollo_core.py): Canonical APOLLO low-rank projection, sync-free Fira norm limiter, and stateless `BF16-SR` stochastic rounding
  - [kernels/](./src/gray_ap/kernels): Unified multi-backend fused kernel dispatcher ([metal.py](./src/gray_ap/kernels/metal.py), [cuda_triton.py](./src/gray_ap/kernels/cuda_triton.py), [dispatcher.py](./src/gray_ap/kernels/dispatcher.py), [cpu_c/](./src/gray_ap/kernels/cpu_c))
  - [layers.py](./src/gray_ap/layers.py) / [models.py](./src/gray_ap/models.py): `convert_to_fp8`, `CausalTransformer`, `VisionTransformer`, `MLPMixer`, `ResMLP`, `MinGRU`, `LeakyRNN`
  - [ndfa.py](./src/gray_ap/ndfa.py): Nonlinear surrogate feedback (`NDFA` / `TD-NDFA`) and stateless Subspace Rademacher projections
  - [packed_ap.py](./src/gray_ap/packed_ap.py) / [bool_ap.py](./src/gray_ap/bool_ap.py) / [codec.py](./src/gray_ap/codec.py): Bit-packed, boolean, and Gray-coded optimizers for Representation Trilemma experiments
  - [telemetry.py](./src/gray_ap/telemetry.py): Strict memory breakdown, 6-metric same-state alignment probes, CKA, Hessian sharpness, and Apple Silicon `libIOReport` energy telemetry
- [experiments/](./experiments) — All benchmark runners, HTML dashboard generators, and SVG figure scripts
- [results/](./results) — Recorded JSON metrics, interactive HTML reports, and vector SVG plots ([figures_1b/](./results/figures_1b), [figures/](./results/figures), [colab_cuda/](./results/colab_cuda))
- [colab/](./colab) — Google Colab NVIDIA CUDA setup script and unified notebook
- [tests/](./tests) — Complete 631-test verification suite

### Reproducing Key Benchmarks

```bash
# 1. Sync environment and run all 631 unit tests
uv sync
uv run pytest -q

# 2. 1B LLM FineWeb-Edu pretraining suite & report (auto-detects MPS / CUDA)
uv run python experiments/benchmark_fineweb_edu_1b.py --profile standard
uv run python experiments/generate_fineweb_edu_1b_report.py

# 3. 33-method rigorous 7-axis evaluation suite & 12-figure report
uv run python experiments/benchmark_rigorous_evaluation.py --profile standard
uv run python experiments/generate_rigorous_report.py

# 4. Paper gap-fill benchmark suite (Suites A–F: credit decomposition, 5-seed CI/p-values, L=64 depth, 5x4 matrix)
uv run python experiments/benchmark_paper_gaps.py

# 5. EleutherAI Pythia (14M–410M) scratch, pretrained fine-tuning, and model scaling
uv run python experiments/benchmark_pythia_llm.py
uv run python experiments/generate_pythia_report.py

# 6. Route A (MNIST / Fashion-MNIST / CIFAR-10 × 3 seeds + 87.15M OOM wall), Beyond-MNIST, and 3x3 ablation
uv run python experiments/benchmark_route_a.py
uv run python experiments/benchmark_beyond_mnist.py
uv run python experiments/benchmark_ablation_3x3.py
```

---

## 7. References

1. A. Nøkland, "Direct Feedback Alignment Provides Learning in Deep Neural Networks," *NeurIPS*, 2016.
2. C. Frenkel, M. Lefebvre, and D. Bol, "Learning Without Feedback: Fixed Random Learning Signals Allow for Feedforward Training of Deep Neural Networks (DRTP)," *Frontiers in Neuroscience*, 2021.
3. S. Malladi et al., "Fine-Tuning Language Models with Just Forward Passes (MeZO)," *NeurIPS*, 2023.
4. tsukushi-gate, "Griffith: Logic Gate Neural Network and Akiho Propagation (AP)," GitHub repository, 2025.
5. J. Song et al., "PocketNN: Integer-only Training and Inference of Neural Networks via Direct Feedback Alignment," *arXiv:2207.02058*, 2022.
6. K. Helwegen et al., "Latent Weights Do Not Exist: Rethinking Binarized Neural Network Optimization (Bop)," *NeurIPS*, 2019.
7. S. Gupta et al., "Deep Learning with Limited Numerical Precision," *ICML*, 2015.
8. P. Micikevicius et al., "FP8 Formats for Deep Learning," *arXiv:2209.05433*, 2022.
9. G. Hinton, "The Forward-Forward Algorithm: Some Preliminary Investigations," *arXiv:2212.13345*, 2022.
10. J. Zhao et al., "GaLore: Memory-Efficient LLM Training by Gradient Low-Rank Projection," *ICML*, 2024.
11. H. Zhu et al., "APOLLO: SGD-like Memory, AdamW-level Performance," *MLSys*, 2025 (*arXiv:2412.05270*).
12. K. Lv et al., "Full Parameter Fine-tuning for Large Language Models with Limited Resources (LOMO)," *ACL*, 2024.
