"""MLP and MLP-Mixer model builders for BP-free AP training."""

from __future__ import annotations

from collections.abc import Sequence
import math

import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F


def build_mlp(
    in_dim: int = 784,
    hidden_dims: Sequence[int] = (500, 500),
    num_classes: int = 10,
    activation: str = "leaky_relu",
    leaky_slope: float = 0.05,
) -> nn.Sequential:
    """Build a flattened sequential MLP with standard ``nn.Linear`` layers."""
    layers: list[nn.Module] = [nn.Flatten()]
    prev_dim = in_dim
    for h in hidden_dims:
        layers.append(nn.Linear(prev_dim, h))
        if activation == "leaky_relu":
            layers.append(nn.LeakyReLU(negative_slope=leaky_slope))
        elif activation == "relu":
            layers.append(nn.ReLU())
        elif activation == "none":
            pass
        else:
            raise ValueError(f"Unsupported activation: {activation!r}")
        prev_dim = h
    layers.append(nn.Linear(prev_dim, num_classes))
    return nn.Sequential(*layers)


_BASIS_CACHE: dict[tuple[int, int, torch.device, torch.dtype], Tensor] = {}


def _get_haar_dct_basis(
    k_modes: int, t_len: int, device: torch.device, dtype: torch.dtype
) -> Tensor:
    """Return fixed-mode orthonormal Haar+DCT temporal projection matrix ``(k_modes, t_len)``.

    Keeping ``k_modes`` rows constant across all sequence lengths ``t_len`` (zero-padding
    unused modes when ``t_len < k_modes``) guarantees strict O(1) projection cache memory.
    """
    key = (int(k_modes), int(t_len), device, dtype)
    cached = _BASIS_CACHE.get(key)
    if cached is not None:
        return cached
    t_grid = (torch.arange(t_len, dtype=torch.float32) + 0.5) / max(float(t_len), 1.0)
    raw = [torch.ones(t_len, dtype=torch.float32)]
    n_dct = min(8, int(k_modes))
    for k_i in range(1, n_dct):
        raw.append(torch.cos(math.pi * float(k_i) * t_grid))
    if k_modes > n_dct:
        raw.append(torch.where(t_grid < 0.5, 1.0, -1.0))
    if k_modes > n_dct + 1:
        raw.append(torch.where(t_grid < 0.25, 1.0, torch.where(t_grid < 0.5, -1.0, 0.0)))
    if k_modes > n_dct + 2:
        raw.append(torch.where(t_grid >= 0.75, 1.0, torch.where(t_grid >= 0.5, -1.0, 0.0)))
    if k_modes > n_dct + 3:
        raw.append(0.80 ** (float(max(t_len - 1, 0)) - torch.arange(t_len, dtype=torch.float32)))
    while len(raw) < k_modes:
        k_i = len(raw)
        raw.append(torch.cos(math.pi * float(k_i) * t_grid))
    m_mat = torch.stack(raw[:k_modes], dim=1)  # (T, K)
    q_mat, _ = torch.linalg.qr(m_mat, mode="reduced")  # (T, min(T, K))
    phi = torch.zeros(k_modes, t_len, dtype=torch.float32)
    phi[: q_mat.shape[1], :] = q_mat.T
    res = phi.to(device=device, dtype=dtype)
    _BASIS_CACHE[key] = res
    return res


def _rms_norm(x: Tensor, eps: float = 1e-5) -> Tensor:
    """Compute parameter-free RMS normalization safely in float32."""
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)).to(x.dtype)


VALID_ATTN_QK_MODES = ("frozen", "trainable")
VALID_ATTN_FORWARD_MODES = ("full", "chunked")


def _linear_weight_bias(layer: nn.Linear, dtype: torch.dtype) -> tuple[Tensor, Tensor | None]:
    """Return effective weight and bias tensors for batched recurrent projections."""
    if hasattr(layer, "w_scale") and layer.weight.element_size() == 1:
        w = layer.weight.data.to(dtype) * float(layer.w_scale)  # type: ignore[arg-type]
        row_shift = getattr(layer, "w_row_shift", None)
        if row_shift is not None:
            w = w * torch.exp2(row_shift.to(torch.float32)).to(dtype).unsqueeze(1)
        b = (
            layer.bias.data.to(dtype) * float(layer.b_scale)  # type: ignore[arg-type]
            if layer.bias is not None
            else None
        )
        return w, b
    return layer.weight, layer.bias


class MixerBlock(nn.Module):
    """All-Linear Token-Mixing and Channel-Mixing block for 3D patch tensors ``(B, T, D)``."""

    def __init__(
        self,
        num_patches: int,
        embed_dim: int,
        token_mlp_dim: int,
        channel_mlp_dim: int,
        leaky_slope: float = 0.05,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.token_fc1 = nn.Linear(num_patches, token_mlp_dim)
        self.act1 = nn.LeakyReLU(negative_slope=leaky_slope)
        self.token_fc2 = nn.Linear(token_mlp_dim, num_patches)
        self.token_fc2._ap_no_gate = True  # type: ignore[attr-defined]

        self.channel_fc1 = nn.Linear(embed_dim, channel_mlp_dim)
        self.act2 = nn.LeakyReLU(negative_slope=leaky_slope)
        self.channel_fc2 = nn.Linear(channel_mlp_dim, embed_dim)
        self.channel_fc2._ap_no_gate = True  # type: ignore[attr-defined]

    def forward(self, x: Tensor) -> Tensor:
        # Token mixing over transposed (B, D, T) with Pre-RMSNorm
        y = _rms_norm(x).transpose(1, 2).contiguous()
        y = self.token_fc2(self.act1(self.token_fc1(y)))
        x = x + 0.5 * y.transpose(1, 2).contiguous()
        # Channel mixing over (B, T, D) with Pre-RMSNorm
        z = self.channel_fc2(self.act2(self.channel_fc1(_rms_norm(x))))
        return x + 0.5 * z


class MLPMixer(nn.Module):
    """All-Linear Patch MLP-Mixer compatible with :func:`convert_to_fp8` and :class:`SRULPOptimizer`."""

    def __init__(
        self,
        in_channels: int = 3,
        image_size: int = 32,
        patch_size: int = 8,
        embed_dim: int = 128,
        depth: int = 1,
        token_mlp_dim: int = 64,
        channel_mlp_dim: int = 256,
        num_classes: int = 10,
        leaky_slope: float = 0.05,
    ) -> None:
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError(
                f"image_size ({image_size}) must be divisible by patch_size ({patch_size})"
            )
        self.in_channels = in_channels
        self.image_size = image_size
        self.patch_size = patch_size
        grid = image_size // patch_size
        self.num_patches = grid * grid
        self.patch_dim = in_channels * patch_size * patch_size
        self.embed_dim = embed_dim

        self.patch_embed = nn.Linear(self.patch_dim, embed_dim)
        self.patch_act = nn.LeakyReLU(negative_slope=leaky_slope)
        self.blocks = nn.ModuleList(
            [
                MixerBlock(
                    num_patches=self.num_patches,
                    embed_dim=embed_dim,
                    token_mlp_dim=token_mlp_dim,
                    channel_mlp_dim=channel_mlp_dim,
                    leaky_slope=leaky_slope,
                )
                for _ in range(depth)
            ]
        )
        self.head_fc1 = nn.Linear(self.num_patches * embed_dim, 512)
        self.head_act = nn.LeakyReLU(negative_slope=leaky_slope)
        self.head = nn.Linear(512, num_classes)

    def _to_patches(self, x: Tensor) -> Tensor:
        b = x.shape[0]
        if x.ndim == 2:
            x = x.view(b, self.in_channels, self.image_size, self.image_size)
        p = self.patch_size
        g = self.image_size // p
        # (B, C, g, p, g, p) -> (B, g, g, C, p, p) -> (B, T, C*p*p)
        patches = (
            x.view(b, self.in_channels, g, p, g, p)
            .permute(0, 2, 4, 1, 3, 5)
            .contiguous()
            .view(b, self.num_patches, self.patch_dim)
        )
        return patches

    def encode_stem(self, x: Tensor) -> Tensor:
        """Project input image patches into initial token sequence ``(B, T, D)``."""
        tokens = self._to_patches(x)
        return self.patch_act(self.patch_embed(tokens))

    def apply_head(self, h: Tensor) -> Tensor:
        """Normalize token sequence ``(B, T, D)`` and run classifier head."""
        b = h.shape[0]
        flat = _rms_norm(h).reshape(b, self.num_patches * self.embed_dim)
        return self.head(self.head_act(self.head_fc1(flat)))

    def forward(self, x: Tensor) -> Tensor:
        h = self.encode_stem(x)
        for blk in self.blocks:
            h = blk(h)
        return self.apply_head(h)


def build_mlp_mixer(
    in_channels: int = 3,
    image_size: int = 32,
    patch_size: int = 8,
    embed_dim: int = 128,
    depth: int = 1,
    token_mlp_dim: int = 64,
    channel_mlp_dim: int = 256,
    num_classes: int = 10,
    leaky_slope: float = 0.05,
) -> MLPMixer:
    """Build an all-Linear Patch MLP-Mixer ready for :func:`convert_to_fp8` and :class:`SRULPOptimizer`."""
    return MLPMixer(
        in_channels=in_channels,
        image_size=image_size,
        patch_size=patch_size,
        embed_dim=embed_dim,
        depth=depth,
        token_mlp_dim=token_mlp_dim,
        channel_mlp_dim=channel_mlp_dim,
        num_classes=num_classes,
        leaky_slope=leaky_slope,
    )


def _make_sinusoidal_pos_encoding(max_len: int, embed_dim: int) -> Tensor:
    pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(
        torch.arange(0, embed_dim, 2, dtype=torch.float32)
        * (-math.log(10000.0) / max(embed_dim, 1))
    )
    pe = torch.zeros(max_len, embed_dim, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div[: pe[:, 1::2].shape[1]])
    return pe.unsqueeze(0) * 0.35


def _make_multiscale_attn_bias(
    num_heads: int,
    max_seq_len: int,
    causal: bool,
    *,
    trainable_qk: bool = False,
) -> Tensor:
    t_idx = torch.arange(max_seq_len).unsqueeze(1)
    s_idx = torch.arange(max_seq_len).unsqueeze(0)
    lag = t_idx - s_idx
    if trainable_qk:
        slopes = (0.12, 0.06, 0.03, 0.01)
        ab = torch.zeros((1, num_heads, max_seq_len, max_seq_len), dtype=torch.float32)
        if causal:
            cm = lag >= 0
            for h_i in range(num_heads):
                sl = slopes[h_i % len(slopes)]
                ab[0, h_i] = torch.where(cm, -sl * lag.float(), -1e4)
        else:
            dist = lag.abs().float()
            for h_i in range(num_heads):
                sl = slopes[h_i % len(slopes)]
                ab[0, h_i] = -sl * dist
        return ab
    ab = torch.full((1, num_heads, max_seq_len, max_seq_len), -1e4, dtype=torch.float32)
    if causal:
        cm = lag >= 0
        ab[0, 0] = torch.where((lag == 1) | ((t_idx == 0) & (lag == 0)), 12.0, -1e4)
        if num_heads >= 2:
            ab[0, 1] = torch.where(
                (lag == 2) | ((t_idx == 1) & (lag == 1)) | ((t_idx == 0) & (lag == 0)),
                12.0,
                -1e4,
            )
        slopes = (0.36, 0.16, 0.08, 0.04)
        for h_i in range(2, num_heads):
            sl = slopes[(h_i - 2) % len(slopes)]
            ab[0, h_i] = torch.where(cm, -sl * lag.float(), -1e4)
    else:
        dist = lag.abs().float()
        ab[0, 0] = -0.60 * dist
        if num_heads >= 2:
            ab[0, 1] = torch.where(lag.abs() == 1, 4.0, -0.25 * dist)
        slopes = (0.18, 0.05, 0.10, 0.02)
        for h_i in range(2, num_heads):
            sl = slopes[(h_i - 2) % len(slopes)]
            ab[0, h_i] = -sl * dist
    return ab


class TransformerBlock(nn.Module):
    """All-Linear Multi-Head Attention + FFN block compatible with :func:`convert_to_fp8` and :class:`SRULPOptimizer`.

    Supports both frozen orthogonal Q/K routing buffers (``attn_qk_mode='frozen'``) and
    trainable 1-byte Q/K linear projections (``attn_qk_mode='trainable'`` / ``trainable_qk=True``),
    as well as full or $O(1)$-memory chunked online-softmax attention
    (``attn_forward_mode='full' | 'chunked'``).
    """

    def __init__(
        self,
        embed_dim: int = 128,
        num_heads: int = 4,
        ffn_dim: int = 256,
        max_seq_len: int = 128,
        causal: bool = True,
        leaky_slope: float = 0.05,
        attn_qk_mode: str = "frozen",
        trainable_qk: bool = False,
        attn_forward_mode: str = "full",
        attn_chunk_size: int = 64,
    ) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"
            )
        resolved_qk = "trainable" if trainable_qk else attn_qk_mode
        if resolved_qk not in VALID_ATTN_QK_MODES:
            raise ValueError(
                f"attn_qk_mode must be one of {VALID_ATTN_QK_MODES}, got {resolved_qk!r}"
            )
        if attn_forward_mode not in VALID_ATTN_FORWARD_MODES:
            raise ValueError(
                f"attn_forward_mode must be one of {VALID_ATTN_FORWARD_MODES}, got {attn_forward_mode!r}"
            )
        if int(attn_chunk_size) < 1:
            raise ValueError(f"attn_chunk_size must be >= 1, got {attn_chunk_size}")

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.causal = causal
        self.attn_qk_mode = resolved_qk
        self.trainable_qk = resolved_qk == "trainable"
        self.attn_forward_mode = attn_forward_mode
        self.attn_chunk_size = int(attn_chunk_size)

        if self.trainable_qk:
            self.register_buffer("q_weight", None)
            self.register_buffer("k_weight", None)
            self.q_proj = nn.Linear(embed_dim, embed_dim, bias=False)
            self.k_proj = nn.Linear(embed_dim, embed_dim, bias=False)
            with torch.no_grad():
                nn.init.orthogonal_(self.q_proj.weight, gain=0.25 / math.sqrt(self.head_dim))
                nn.init.orthogonal_(self.k_proj.weight, gain=0.25 / math.sqrt(self.head_dim))
            self.q_proj._ap_no_gate = True  # type: ignore[attr-defined]
            self.k_proj._ap_no_gate = True  # type: ignore[attr-defined]
        else:
            q_w = torch.empty(embed_dim, embed_dim, dtype=torch.float32)
            k_w = torch.empty(embed_dim, embed_dim, dtype=torch.float32)
            nn.init.orthogonal_(q_w, gain=0.25 / math.sqrt(self.head_dim))
            nn.init.orthogonal_(k_w, gain=0.25 / math.sqrt(self.head_dim))
            self.register_buffer("q_weight", q_w)
            self.register_buffer("k_weight", k_w)

        ab = _make_multiscale_attn_bias(
            num_heads, max_seq_len, causal, trainable_qk=self.trainable_qk
        )
        self.register_buffer("attn_bias", ab)
        self.register_buffer("static_attn", F.softmax(ab, dim=-1).to(torch.float16))
        if causal:
            mask = torch.tril(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool))
            self.register_buffer("causal_mask", mask.view(1, 1, max_seq_len, max_seq_len))
        else:
            self.register_buffer("causal_mask", None)

        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.v_act = nn.LeakyReLU(negative_slope=leaky_slope)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj._ap_no_gate = True  # type: ignore[attr-defined]

        self.ffn_fc1 = nn.Linear(embed_dim, ffn_dim)
        self.ffn_act1 = nn.LeakyReLU(negative_slope=leaky_slope)
        self.ffn_fc2 = nn.Linear(ffn_dim, embed_dim)
        self.ffn_fc2._ap_no_gate = True  # type: ignore[attr-defined]
        self._qw_kw_cache: dict[tuple[torch.device, torch.dtype], tuple[Tensor, Tensor]] = {}
        self._sa_t_cache: dict[tuple[int, torch.device, torch.dtype], Tensor] = {}

    def trainable_linears(self) -> list[nn.Linear]:
        """Return trainable linear submodules in forward order."""
        if self.trainable_qk:
            return [
                self.q_proj,
                self.k_proj,
                self.v_proj,
                self.out_proj,
                self.ffn_fc1,
                self.ffn_fc2,
            ]
        return [self.v_proj, self.out_proj, self.ffn_fc1, self.ffn_fc2]

    def _apply(self, fn):
        self._qw_kw_cache.clear()
        self._sa_t_cache.clear()
        return super()._apply(fn)

    def get_static_attn_t(self, t_len: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        """Return cached transposed static attention slice ``(1, H, t_len, t_len)``."""
        key = (int(t_len), device, dtype)
        cached = self._sa_t_cache.get(key)
        if cached is None:
            cached = (
                self.static_attn[:, :, :t_len, :t_len]
                .transpose(-2, -1)
                .contiguous()
                .to(device=device, dtype=dtype)
            )
            self._sa_t_cache[key] = cached
        return cached

    def get_qk_weights(self, device: torch.device, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
        if self.trainable_qk:
            qw, _ = _linear_weight_bias(self.q_proj, dtype)
            kw, _ = _linear_weight_bias(self.k_proj, dtype)
            return qw.T, kw.T
        qkey = (device, dtype)
        cached_qk = self._qw_kw_cache.get(qkey)
        if cached_qk is None:
            qw = self.q_weight.to(dtype=dtype, device=device)
            kw = self.k_weight.to(dtype=dtype, device=device)
            cached_qk = (qw, kw)
            self._qw_kw_cache[qkey] = cached_qk
        return cached_qk

    def forward(self, x: Tensor) -> Tensor:
        b, t, d = x.shape
        nh, hd = self.num_heads, self.head_dim

        hn = _rms_norm(x)
        if self.trainable_qk:
            q = self.q_proj(hn).view(b, t, nh, hd).transpose(1, 2)
            k = self.k_proj(hn).view(b, t, nh, hd).transpose(1, 2)
        else:
            qw, kw = self.get_qk_weights(x.device, x.dtype)
            q = (hn @ qw).view(b, t, nh, hd).transpose(1, 2)
            k = (hn @ kw).view(b, t, nh, hd).transpose(1, 2)
        v = self.v_act(self.v_proj(hn)).view(b, t, nh, hd).transpose(1, 2)

        if self.attn_forward_mode == "chunked":
            cs = self.attn_chunk_size
            ctx_f = torch.empty((b, nh, t, hd), device=x.device, dtype=torch.float32)
            qf = q.float()
            kf = k.float()
            vf = v.float()
            ab = self.attn_bias[:, :, :t, :t].float()
            for t0 in range(0, t, cs):
                t1 = min(t, t0 + cs)
                qc = qf[:, :, t0:t1, :]
                m_i = torch.full((b, nh, t1 - t0, 1), -1e9, device=x.device, dtype=torch.float32)
                l_i = torch.zeros((b, nh, t1 - t0, 1), device=x.device, dtype=torch.float32)
                o_i = torch.zeros((b, nh, t1 - t0, hd), device=x.device, dtype=torch.float32)
                k_limit = t1 if self.causal else t
                for s0 in range(0, k_limit, cs):
                    s1 = min(k_limit, s0 + cs)
                    sc = torch.matmul(qc, kf[:, :, s0:s1, :].transpose(-2, -1)) + ab[:, :, t0:t1, s0:s1]
                    m_blk = sc.amax(dim=-1, keepdim=True)
                    m_new = torch.maximum(m_i, m_blk)
                    alpha = torch.exp(m_i - m_new)
                    p_blk = torch.exp(sc - m_new)
                    l_i = l_i * alpha + p_blk.sum(dim=-1, keepdim=True)
                    o_i = o_i * alpha + torch.matmul(p_blk, vf[:, :, s0:s1, :])
                    m_i = m_new
                ctx_f[:, :, t0:t1, :] = o_i / l_i.clamp_min(1e-12)
            ctx = ctx_f.to(x.dtype).transpose(1, 2).contiguous().view(b, t, d)
        else:
            scores = torch.matmul(q, k.transpose(-2, -1)).float() + self.attn_bias[:, :, :t, :t].float()
            attn = F.softmax(scores, dim=-1).to(x.dtype)
            ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, t, d)

        x = x + 0.5 * self.out_proj(ctx)
        hn2 = _rms_norm(x)
        ffn_out = self.ffn_fc2(self.ffn_act1(self.ffn_fc1(hn2)))
        return x + 0.5 * ffn_out


class CausalTransformer(nn.Module):
    """Autoregressive Causal Transformer for Next-Token Prediction compatible with :func:`convert_to_fp8`."""

    def __init__(
        self,
        vocab_size: int = 32,
        embed_dim: int = 128,
        num_heads: int = 4,
        ffn_dim: int = 256,
        depth: int = 2,
        max_seq_len: int = 128,
        leaky_slope: float = 0.05,
        attn_qk_mode: str = "frozen",
        trainable_qk: bool = False,
        attn_forward_mode: str = "full",
        attn_chunk_size: int = 64,
        dtype: torch.dtype | str | None = None,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.max_seq_len = max_seq_len
        self._last_seq_shape: tuple[int, int] | None = None

        self.token_embed = nn.Linear(vocab_size, embed_dim)
        self.embed_act = nn.LeakyReLU(negative_slope=leaky_slope)
        self.register_buffer(
            "pos_encoding", _make_sinusoidal_pos_encoding(max_seq_len, embed_dim)
        )
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    ffn_dim=ffn_dim,
                    max_seq_len=max_seq_len,
                    causal=True,
                    leaky_slope=leaky_slope,
                    attn_qk_mode=attn_qk_mode,
                    trainable_qk=trainable_qk,
                    attn_forward_mode=attn_forward_mode,
                    attn_chunk_size=attn_chunk_size,
                )
                for _ in range(depth)
            ]
        )
        self.head = nn.Linear(embed_dim, vocab_size)

        if dtype is not None:
            dt_key = dtype.strip().lower() if isinstance(dtype, str) else dtype
            if dt_key in ("fp8", "fp8_e4m3fn", "float8_e4m3fn"):
                from .layers import convert_to_fp8

                with torch.no_grad():
                    for p in self.parameters():
                        if p.is_floating_point():
                            p.data = p.data.to(torch.float16)
                    for b in self.buffers():
                        if b.is_floating_point():
                            b.data = b.data.clamp(-65504.0, 65504.0).to(torch.float16)
                convert_to_fp8(self, inplace=True)
            else:
                dt_map = {
                    "fp16": torch.float16,
                    "float16": torch.float16,
                    "bf16": torch.bfloat16,
                    "bfloat16": torch.bfloat16,
                    "fp32": torch.float32,
                    "float32": torch.float32,
                }
                resolved = dt_map[dt_key] if isinstance(dt_key, str) and dt_key in dt_map else dt_key
                if not isinstance(resolved, torch.dtype):
                    raise ValueError(f"Unsupported CausalTransformer dtype: {dtype!r}")
                with torch.no_grad():
                    for p in self.parameters():
                        if p.is_floating_point():
                            p.data = (
                                p.data.clamp(-65504.0, 65504.0).to(resolved)
                                if resolved == torch.float16
                                else p.data.to(resolved)
                            )
                    for b in self.buffers():
                        if b.is_floating_point():
                            b.data = (
                                b.data.clamp(-65504.0, 65504.0).to(resolved)
                                if resolved == torch.float16
                                else b.data.to(resolved)
                            )

    def encode_stem(self, x: Tensor) -> Tensor:
        """Embed input token indices/vectors with positional encoding into ``(B, T, D)``."""
        if x.dtype in (torch.int64, torch.int32, torch.int16, torch.uint8):
            comp_dt = (
                self.token_embed.weight.dtype
                if self.token_embed.weight.dtype
                in (torch.float16, torch.bfloat16, torch.float32)
                else torch.float16
            )
            scale_oh = math.sqrt(float(self.vocab_size)) * 0.5
            ap_tok_fn = (
                getattr(self.token_embed, "_ap_token_record", None)
                if self.training
                else None
            )
            has_legacy_hook = (
                self.training
                and (ap_tok_fn is None)
                and (len(self.token_embed._forward_hooks) > 0)
                and (self.vocab_size <= 1024)
            )
            if not has_legacy_hook:
                tok_long = x.long()
                b, t = int(tok_long.shape[0]), int(tok_long.shape[1])
                if (
                    hasattr(self.token_embed, "w_scale")
                    and self.token_embed.weight.element_size() == 1
                ):
                    w_cols = self.token_embed.weight.data[:, tok_long]
                    z_embed = w_cols.permute(1, 2, 0).to(comp_dt) * float(
                        self.token_embed.w_scale * scale_oh  # type: ignore[operator]
                    )
                    rs = getattr(self.token_embed, "w_row_shift", None)
                    if rs is not None:
                        z_embed = z_embed * torch.exp2(rs.float()).to(comp_dt)
                    if self.token_embed.bias is not None:
                        z_embed = z_embed + (
                            self.token_embed.bias.data.to(comp_dt)
                            * float(self.token_embed.b_scale)  # type: ignore[arg-type]
                        )
                else:
                    z_embed = F.embedding(tok_long, self.token_embed.weight.T) * scale_oh
                    if self.token_embed.bias is not None:
                        z_embed = z_embed + self.token_embed.bias
                if ap_tok_fn is not None:
                    ap_tok_fn(tok_long, z_embed, scale_oh)
                if self.training:
                    self._last_seq_shape = (b, t)
                pos = self.pos_encoding[:, :t, :].to(
                    dtype=z_embed.dtype, device=z_embed.device
                )
                return self.embed_act(z_embed) + pos
            x_oh = F.one_hot(x.long(), num_classes=self.vocab_size).to(comp_dt) * scale_oh
        else:
            x_oh = x
        b, t, _ = x_oh.shape
        if self.training:
            self._last_seq_shape = (int(b), int(t))
        pos = self.pos_encoding[:, :t, :].to(dtype=x_oh.dtype, device=x_oh.device)
        return self.embed_act(self.token_embed(x_oh)) + pos

    def apply_head(self, h: Tensor) -> Tensor:
        """Apply RMSNorm and output vocabulary projection on ``(B, T, D)``."""
        return self.head(_rms_norm(h))

    def forward(self, x: Tensor) -> Tensor:
        h = self.encode_stem(x)
        for blk in self.blocks:
            h = blk(h)
        return self.apply_head(h)


class SequenceTransformer(nn.Module):
    """Bidirectional Sequence Classification Transformer compatible with :func:`convert_to_fp8`."""

    def __init__(
        self,
        in_dim: int = 28,
        seq_len: int = 28,
        embed_dim: int = 96,
        num_heads: int = 4,
        ffn_dim: int = 192,
        depth: int = 1,
        head_dim: int = 256,
        num_classes: int = 10,
        leaky_slope: float = 0.05,
        attn_qk_mode: str = "frozen",
        trainable_qk: bool = False,
        attn_forward_mode: str = "full",
        attn_chunk_size: int = 64,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.seq_len = seq_len
        self.embed_dim = embed_dim
        self._last_seq_shape: tuple[int, int] | None = None

        self.input_proj = nn.Linear(in_dim, embed_dim)
        self.input_act = nn.LeakyReLU(negative_slope=leaky_slope)
        self.register_buffer(
            "pos_encoding", _make_sinusoidal_pos_encoding(seq_len, embed_dim)
        )
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    ffn_dim=ffn_dim,
                    max_seq_len=seq_len,
                    causal=False,
                    leaky_slope=leaky_slope,
                    attn_qk_mode=attn_qk_mode,
                    trainable_qk=trainable_qk,
                    attn_forward_mode=attn_forward_mode,
                    attn_chunk_size=attn_chunk_size,
                )
                for _ in range(depth)
            ]
        )
        self.head_fc1 = nn.Linear(seq_len * embed_dim, head_dim)
        self.head_act = nn.LeakyReLU(negative_slope=leaky_slope)
        self.head = nn.Linear(head_dim, num_classes)

    def encode_stem(self, x: Tensor) -> Tensor:
        """Project sequence features with positional encoding into ``(B, T, D)``."""
        b = x.shape[0]
        if x.ndim == 2:
            x = x.view(b, self.seq_len, self.in_dim)
        t = x.shape[1]
        if self.training:
            self._last_seq_shape = (int(b), int(t))
        pos = self.pos_encoding[:, :t, :].to(dtype=x.dtype, device=x.device)
        return self.input_act(self.input_proj(x)) + pos

    def apply_head(self, h: Tensor) -> Tensor:
        """Flatten RMS-normalized sequence tokens and run classifier head."""
        b, t, _ = h.shape
        flat = _rms_norm(h).reshape(b, t * self.embed_dim)
        return self.head(self.head_act(self.head_fc1(flat)))

    def forward(self, x: Tensor) -> Tensor:
        h = self.encode_stem(x)
        for blk in self.blocks:
            h = blk(h)
        return self.apply_head(h)


class LeakyRNN(nn.Module):
    """All-Linear Recurrent Neural Network supporting O(1)-memory BPTT-free Eligibility-Trace training.

    Uses multi-scale per-neuron leak rates, split input/orthogonal recurrent initialization,
    batched input projection across time, and FP16 O(1) eligibility accumulation with 0 B extra state.
    """

    def __init__(
        self,
        in_dim: int = 28,
        hidden_dim: int = 256,
        readout_dim: int = 256,
        num_classes: int = 10,
        alpha: float = 0.75,
        return_sequences: bool = False,
        leaky_slope: float = 0.05,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.alpha = float(alpha)
        self.return_sequences = bool(return_sequences)
        self._last_seq_shape: tuple[int, int] | None = None

        self.cell = nn.Linear(in_dim + hidden_dim, hidden_dim)
        with torch.no_grad():
            nn.init.kaiming_uniform_(self.cell.weight[:, :in_dim], a=leaky_slope)
            nn.init.orthogonal_(self.cell.weight[:, in_dim:], gain=0.85)
            self.cell.bias.zero_()
        if return_sequences:
            lo = max(0.05, self.alpha - 0.35)
            hi = min(0.90, self.alpha + 0.35)
        else:
            lo, hi = 0.12, 0.94
        self.register_buffer("alphas", torch.linspace(lo, hi, hidden_dim).view(1, hidden_dim))
        self.cell_act = nn.LeakyReLU(negative_slope=leaky_slope)
        self.readout_fc = nn.Linear(2 * hidden_dim, readout_dim)
        self.readout_act = nn.LeakyReLU(negative_slope=leaky_slope)
        self.head = nn.Linear(readout_dim, num_classes)

    def encode_features(self, x: Tensor) -> Tensor:
        """Run the leaky recurrent scan and return the readout feature tensor before ``readout_fc``."""
        if x.dtype in (torch.int64, torch.int32, torch.int16, torch.uint8):
            comp_dt = (
                self.cell.weight.dtype
                if self.cell.weight.dtype
                in (torch.float16, torch.bfloat16, torch.float32)
                else torch.float16
            )
            scale_oh = math.sqrt(float(self.in_dim)) * 0.4
            x = F.one_hot(x.long(), num_classes=self.in_dim).to(comp_dt) * scale_oh
        b, t_len, _ = x.shape
        if self.training:
            self._last_seq_shape = (int(b), int(t_len))

        al = self.alphas.to(device=x.device, dtype=x.dtype)
        om_al = 1.0 - al
        h = torch.zeros(b, self.hidden_dim, device=x.device, dtype=x.dtype)
        h_sum = torch.zeros(b, self.hidden_dim, device=x.device, dtype=x.dtype)

        ap_hook_fn = getattr(self.cell, "_ap_recurrent_record", None) if self.training else None
        use_legacy_cell_call = (
            self.training and ap_hook_fn is None and len(self.cell._forward_hooks) > 0
        )

        if not use_legacy_cell_call:
            w_cell, b_cell = _linear_weight_bias(self.cell, x.dtype)
            w_hh = w_cell[:, self.in_dim :]
            wx_all = F.linear(x, w_cell[:, : self.in_dim], b_cell)

        seq_hs: list[Tensor] = []
        ap_xhs: list[Tensor] = []
        ap_gates: list[Tensor] = []
        use_trace_proj = ap_hook_fn is not None and not self.return_sequences
        if use_trace_proj:
            k_modes = 20
            phi = _get_haar_dct_basis(k_modes, t_len, x.device, x.dtype)
            g_proj = torch.zeros(b, k_modes, self.hidden_dim, device=x.device, dtype=x.dtype)
            h_proj = torch.zeros(b, k_modes, self.hidden_dim, device=x.device, dtype=x.dtype)
            ir_proj = torch.zeros(b, k_modes, 1, device=x.device, dtype=x.dtype)
            hn_buf: list[Tensor] = []
            gt_buf: list[Tensor] = []
            ir_buf: list[Tensor] = []
            chunk_start = 0
        slp = float(self.cell_act.negative_slope)
        one_m_slp = 1.0 - slp

        for t in range(t_len):
            if t > 0:
                hf = h.float()
                ir_t = torch.rsqrt(hf.square().mean(dim=-1, keepdim=True) + 1e-5)
                hn = (hf * ir_t).to(x.dtype)
                ir_h = ir_t.to(x.dtype)
            else:
                hn = h
                ir_h = None
            if use_legacy_cell_call:
                xh = torch.cat([x[:, t, :], hn], dim=-1)
                z = self.cell(xh)
            else:
                z = wx_all[:, t, :] + F.linear(hn, w_hh)
            cand = self.cell_act(z)
            if self.return_sequences:
                seq_hs.append(_rms_norm(torch.cat([cand, hn], dim=-1)))
                if ap_hook_fn is not None:
                    ap_xhs.append(torch.cat([x[:, t, :], hn], dim=-1))
                    ap_gates.append(z > 0.0)
            h = al * h + om_al * cand
            if not self.return_sequences:
                h_sum = h_sum + h
                if use_trace_proj:
                    gt = (z > 0.0).to(x.dtype) * one_m_slp + slp
                    hn_buf.append(hn)
                    gt_buf.append(gt)
                    ir_buf.append(
                        ir_h if ir_h is not None else torch.zeros(b, 1, device=x.device, dtype=x.dtype)
                    )
                    if len(hn_buf) == 16 or t == t_len - 1:
                        p_sub = phi[:, chunk_start : t + 1]
                        h_proj = h_proj + torch.matmul(p_sub, torch.stack(hn_buf, dim=1))
                        g_proj = g_proj + torch.matmul(p_sub, torch.stack(gt_buf, dim=1))
                        ir_proj = ir_proj + torch.matmul(p_sub, torch.stack(ir_buf, dim=1))
                        hn_buf.clear()
                        gt_buf.clear()
                        ir_buf.clear()
                        chunk_start = t + 1

        if ap_hook_fn is not None:
            if self.return_sequences:
                x_all = torch.stack(ap_xhs, dim=1).reshape(-1, self.in_dim + self.hidden_dim)
                g_all = torch.stack(ap_gates, dim=1).reshape(-1, self.hidden_dim)
                ap_hook_fn(x_all, g_all, None, None)
            else:
                x_only_proj = torch.matmul(phi, x)
                x_proj = torch.cat([x_only_proj, h_proj], dim=-1)
                gate_k = (z > 0.0).unsqueeze(1).expand(b, k_modes, self.hidden_dim).reshape(b * k_modes, self.hidden_dim)
                ap_hook_fn(
                    x_proj.reshape(b * k_modes, self.in_dim + self.hidden_dim),
                    gate_k,
                    g_proj,
                    (h_proj, ir_proj, int(t_len)),
                )

        if self.return_sequences:
            return torch.stack(seq_hs, dim=1)

        h_mean = h_sum * (1.0 / max(float(t_len), 1.0))
        return _rms_norm(torch.cat([h_mean - 0.35 * h, h], dim=-1))

    def forward(self, x: Tensor) -> Tensor:
        feat = self.encode_features(x)
        return self.head(self.readout_act(self.readout_fc(feat)))


class MinGRU(nn.Module):
    """Parallel-Scan Minimal Gated Recurrent Unit (MinGRU) compatible with :func:`convert_to_fp8` and :class:`SRULPOptimizer`.

    Uses a trainable :class:`nn.Linear` / :class:`FP8Linear` forget/update gate, causal multi-tap
    temporal context, :math:`O(\\log T)` associative parallel prefix scan, and fixed-:math:`K`
    orthonormal Haar+DCT sensitivity projection for strict :math:`O(1)` memory training.
    """

    def __init__(
        self,
        in_dim: int = 28,
        hidden_dim: int = 256,
        readout_dim: int = 256,
        num_classes: int = 10,
        leaky_slope: float = 0.05,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim

        ctx_w = torch.empty(3 * in_dim, hidden_dim, dtype=torch.float32)
        nn.init.orthogonal_(ctx_w, gain=0.8)
        self.register_buffer("ctx_weight", ctx_w)

        self.cell_candidate = nn.Linear(in_dim + hidden_dim, hidden_dim)
        with torch.no_grad():
            nn.init.kaiming_uniform_(self.cell_candidate.weight[:, :in_dim], a=leaky_slope)
            nn.init.orthogonal_(self.cell_candidate.weight[:, in_dim:], gain=0.85)
            self.cell_candidate.bias.zero_()
        self.gate_proj = nn.Linear(in_dim + hidden_dim, hidden_dim)
        with torch.no_grad():
            nn.init.orthogonal_(self.gate_proj.weight, gain=0.6)
            self.gate_proj.bias.copy_(torch.linspace(-2.6, 1.4, hidden_dim, dtype=torch.float32))
        self.gate_proj._ap_no_gate = True  # type: ignore[attr-defined]
        self.cell_act = nn.LeakyReLU(negative_slope=leaky_slope)
        self.readout_fc = nn.Linear(2 * hidden_dim, readout_dim)
        self.readout_act = nn.LeakyReLU(negative_slope=leaky_slope)
        self.head = nn.Linear(readout_dim, num_classes)

    def encode_features(self, x: Tensor) -> Tensor:
        """Run the parallel-scan MinGRU and return readout features before ``readout_fc``."""
        b, t_len, _ = x.shape
        x_pad = F.pad(x, (0, 0, 2, 0))
        x_taps = torch.cat([x, x_pad[:, 1:-1, :], x_pad[:, :-2, :]], dim=-1)
        x_ctx = torch.tanh(x_taps @ self.ctx_weight.to(dtype=x.dtype, device=x.device))
        xh_all = torch.cat([x, x_ctx], dim=-1)

        ap_cand_fn = getattr(self.cell_candidate, "_ap_recurrent_record", None) if self.training else None
        ap_gate_fn = getattr(self.gate_proj, "_ap_recurrent_record", None) if self.training else None
        use_legacy_call = (
            self.training
            and ap_cand_fn is None
            and (len(self.cell_candidate._forward_hooks) > 0 or len(self.gate_proj._forward_hooks) > 0)
        )

        if use_legacy_call:
            xh_flat = xh_all.reshape(-1, self.in_dim + self.hidden_dim)
            z_gate = torch.sigmoid(self.gate_proj(xh_flat).view(b, t_len, self.hidden_dim))
            z_cand = self.cell_candidate(xh_flat).view(b, t_len, self.hidden_dim)
        else:
            w_gate, b_gate = _linear_weight_bias(self.gate_proj, x.dtype)
            z_gate = torch.sigmoid(F.linear(xh_all, w_gate, b_gate))
            w_cand, b_cand = _linear_weight_bias(self.cell_candidate, x.dtype)
            z_cand = F.linear(xh_all, w_cand, b_cand)
        cand = self.cell_act(z_cand)

        # Hillis-Steele O(log2 T) parallel associative prefix scan
        a_raw = 1.0 - z_gate
        a = a_raw
        b_val = z_gate * cand
        step = 1
        while step < t_len:
            a_prev = a[:, :-step, :]
            b_prev = b_val[:, :-step, :]
            a_cur = a[:, step:, :]
            b_cur = b_val[:, step:, :]
            b_new = a_cur * b_prev + b_cur
            a_new = a_cur * a_prev
            a = torch.cat([a[:, :step, :], a_new], dim=1)
            b_val = torch.cat([b_val[:, :step, :], b_new], dim=1)
            step *= 2
        h_all = b_val

        if ap_cand_fn is not None:
            with torch.no_grad():
                k_modes = 20
                phi = _get_haar_dct_basis(k_modes, t_len, x.device, x.dtype)
                slp = float(self.cell_act.negative_slope)
                la = torch.log(a_raw.float().clamp_min(1e-4))
                cs = torch.cumsum(la, dim=1)
                s_last = torch.exp(cs[:, -1:, :] - cs).to(x.dtype)
                rem = (float(t_len) - torch.arange(t_len, device=x.device, dtype=torch.float32)).view(1, t_len, 1)
                a_cl = a_raw.float().clamp(0.01, 0.99)
                s_mean = ((1.0 - torch.pow(a_cl, rem)) / (float(t_len) * (1.0 - a_cl))).to(x.dtype)
                h_prev = torch.cat(
                    [torch.zeros(b, 1, self.hidden_dim, device=x.device, dtype=x.dtype), h_all[:, :-1, :]],
                    dim=1,
                )
                c_fac = z_gate * ((z_cand > 0.0).to(x.dtype) * (1.0 - slp) + slp)
                g_fac = z_gate * a_raw * (cand - h_prev)

                x_proj = torch.einsum("kt,bti->bki", phi, xh_all).reshape(b * k_modes, self.in_dim + self.hidden_dim)
                cm_p = torch.einsum("kt,bth->bkh", phi, c_fac * s_mean).reshape(b * k_modes, self.hidden_dim)
                cl_p = torch.einsum("kt,bth->bkh", phi, c_fac * s_last).reshape(b * k_modes, self.hidden_dim)
                gate_k = (
                    (z_cand[:, -1, :] > 0.0)
                    .unsqueeze(1)
                    .expand(b, k_modes, self.hidden_dim)
                    .reshape(b * k_modes, self.hidden_dim)
                )
                ap_cand_fn(x_proj, gate_k, cm_p, cl_p)
                if ap_gate_fn is not None:
                    gm_p = torch.einsum("kt,bth->bkh", phi, g_fac * s_mean).reshape(b * k_modes, self.hidden_dim)
                    gl_p = torch.einsum("kt,bth->bkh", phi, g_fac * s_last).reshape(b * k_modes, self.hidden_dim)
                    empty_g = torch.empty(0, device=x.device, dtype=torch.bool)
                    ap_gate_fn(x_proj, empty_g, gm_p, gl_p)

        h_mean = h_all.mean(dim=1)
        h_last = h_all[:, -1, :]
        return _rms_norm(torch.cat([h_mean - 0.35 * h_last, h_last], dim=-1))

    def forward(self, x: Tensor) -> Tensor:
        feat = self.encode_features(x)
        return self.head(self.readout_act(self.readout_fc(feat)))


def build_causal_transformer(
    vocab_size: int = 32,
    embed_dim: int = 128,
    num_heads: int = 4,
    ffn_dim: int = 256,
    depth: int = 2,
    max_seq_len: int = 128,
    leaky_slope: float = 0.05,
    attn_qk_mode: str = "frozen",
    trainable_qk: bool = False,
    attn_forward_mode: str = "full",
    attn_chunk_size: int = 64,
    dtype: torch.dtype | str | None = None,
) -> CausalTransformer:
    """Build an all-Linear Causal Transformer for Next-Token Prediction."""
    return CausalTransformer(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        num_heads=num_heads,
        ffn_dim=ffn_dim,
        depth=depth,
        max_seq_len=max_seq_len,
        leaky_slope=leaky_slope,
        attn_qk_mode=attn_qk_mode,
        trainable_qk=trainable_qk,
        attn_forward_mode=attn_forward_mode,
        attn_chunk_size=attn_chunk_size,
        dtype=dtype,
    )


def build_sequence_transformer(
    in_dim: int = 28,
    seq_len: int = 28,
    embed_dim: int = 96,
    num_heads: int = 4,
    ffn_dim: int = 192,
    depth: int = 1,
    head_dim: int = 256,
    num_classes: int = 10,
    leaky_slope: float = 0.05,
    attn_qk_mode: str = "frozen",
    trainable_qk: bool = False,
    attn_forward_mode: str = "full",
    attn_chunk_size: int = 64,
) -> SequenceTransformer:
    """Build an all-Linear Sequence Classification Transformer."""
    return SequenceTransformer(
        in_dim=in_dim,
        seq_len=seq_len,
        embed_dim=embed_dim,
        num_heads=num_heads,
        ffn_dim=ffn_dim,
        depth=depth,
        head_dim=head_dim,
        num_classes=num_classes,
        leaky_slope=leaky_slope,
        attn_qk_mode=attn_qk_mode,
        trainable_qk=trainable_qk,
        attn_forward_mode=attn_forward_mode,
        attn_chunk_size=attn_chunk_size,
    )


def build_rnn(
    in_dim: int = 28,
    hidden_dim: int = 256,
    readout_dim: int = 256,
    num_classes: int = 10,
    alpha: float = 0.75,
    return_sequences: bool = False,
    leaky_slope: float = 0.05,
) -> LeakyRNN:
    """Build an all-Linear LeakyRNN supporting O(1)-memory BPTT-free Eligibility-Trace training."""
    return LeakyRNN(
        in_dim=in_dim,
        hidden_dim=hidden_dim,
        readout_dim=readout_dim,
        num_classes=num_classes,
        alpha=alpha,
        return_sequences=return_sequences,
        leaky_slope=leaky_slope,
    )


def build_min_gru(
    in_dim: int = 28,
    hidden_dim: int = 256,
    readout_dim: int = 256,
    num_classes: int = 10,
    leaky_slope: float = 0.05,
) -> MinGRU:
    """Build an all-Linear MinGRU supporting O(1)-memory BPTT-free Eligibility-Trace training."""
    return MinGRU(
        in_dim=in_dim,
        hidden_dim=hidden_dim,
        readout_dim=readout_dim,
        num_classes=num_classes,
        leaky_slope=leaky_slope,
    )


class ResMLPBlock(nn.Module):
    """Pre-RMSNorm Residual MLP block compatible with :func:`convert_to_fp8` and :class:`SRULPOptimizer`."""

    def __init__(
        self,
        hidden_dim: int = 512,
        bottleneck_dim: int = 512,
        leaky_slope: float = 0.05,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.bottleneck_dim = bottleneck_dim
        self.fc1 = nn.Linear(hidden_dim, bottleneck_dim)
        self.act = nn.LeakyReLU(negative_slope=leaky_slope)
        self.fc2 = nn.Linear(bottleneck_dim, hidden_dim)
        self.fc2._ap_no_gate = True  # type: ignore[attr-defined]

    def forward(self, x: Tensor) -> Tensor:
        return x + 0.5 * self.fc2(self.act(self.fc1(_rms_norm(x))))


class ResMLP(nn.Module):
    """Deep Residual MLP compatible with :func:`convert_to_fp8` and :class:`SRULPOptimizer`."""

    def __init__(
        self,
        in_dim: int = 3072,
        hidden_dim: int = 512,
        bottleneck_dim: int = 512,
        depth: int = 4,
        num_classes: int = 100,
        leaky_slope: float = 0.05,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.bottleneck_dim = bottleneck_dim
        self.num_classes = num_classes

        self.stem = nn.Linear(in_dim, hidden_dim)
        self.stem_act = nn.LeakyReLU(negative_slope=leaky_slope)
        self.blocks = nn.ModuleList(
            [
                ResMLPBlock(
                    hidden_dim=hidden_dim,
                    bottleneck_dim=bottleneck_dim,
                    leaky_slope=leaky_slope,
                )
                for _ in range(depth)
            ]
        )
        self.head = nn.Linear(hidden_dim, num_classes)

    def encode_stem(self, x: Tensor) -> Tensor:
        """Flatten arbitrary image/feature inputs and project through the residual stem."""
        if x.ndim > 2:
            x = x.reshape(x.shape[0], -1)
        return self.stem_act(self.stem(x))

    def apply_head(self, h: Tensor) -> Tensor:
        """Apply RMSNorm and final linear classifier head."""
        return self.head(_rms_norm(h))

    def forward(self, x: Tensor) -> Tensor:
        h = self.encode_stem(x)
        for blk in self.blocks:
            h = blk(h)
        return self.apply_head(h)


def build_res_mlp(
    in_dim: int = 3072,
    hidden_dim: int = 512,
    bottleneck_dim: int = 512,
    depth: int = 4,
    num_classes: int = 100,
    leaky_slope: float = 0.05,
) -> ResMLP:
    """Build an all-Linear deep Residual MLP ready for :func:`convert_to_fp8` and :class:`SRULPOptimizer`."""
    return ResMLP(
        in_dim=in_dim,
        hidden_dim=hidden_dim,
        bottleneck_dim=bottleneck_dim,
        depth=depth,
        num_classes=num_classes,
        leaky_slope=leaky_slope,
    )


class VisionTransformer(SequenceTransformer):
    """All-Linear Patch Vision Transformer compatible with :func:`convert_to_fp8` and :class:`SRULPOptimizer`."""

    def __init__(
        self,
        in_channels: int = 3,
        image_size: int = 32,
        patch_size: int = 4,
        embed_dim: int = 128,
        num_heads: int = 4,
        ffn_dim: int = 256,
        depth: int = 3,
        head_dim: int = 256,
        num_classes: int = 100,
        leaky_slope: float = 0.05,
        attn_qk_mode: str = "frozen",
        trainable_qk: bool = False,
        attn_forward_mode: str = "full",
        attn_chunk_size: int = 64,
    ) -> None:
        if image_size % patch_size != 0:
            raise ValueError(
                f"image_size ({image_size}) must be divisible by patch_size ({patch_size})"
            )
        grid = image_size // patch_size
        num_patches = grid * grid
        patch_dim = in_channels * patch_size * patch_size
        super().__init__(
            in_dim=patch_dim,
            seq_len=num_patches,
            embed_dim=embed_dim,
            num_heads=num_heads,
            ffn_dim=ffn_dim,
            depth=depth,
            head_dim=head_dim,
            num_classes=num_classes,
            leaky_slope=leaky_slope,
            attn_qk_mode=attn_qk_mode,
            trainable_qk=trainable_qk,
            attn_forward_mode=attn_forward_mode,
            attn_chunk_size=attn_chunk_size,
        )
        self.in_channels = in_channels
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_patches = num_patches
        self.patch_dim = patch_dim

    def encode_stem(self, x: Tensor) -> Tensor:
        """Patchify 4D ``(B, C, H, W)`` or flat ``(B, C*H*W)`` images and encode tokens."""
        b = x.shape[0]
        if x.ndim == 2:
            x = x.view(b, self.in_channels, self.image_size, self.image_size)
        if x.ndim == 4:
            p = self.patch_size
            g = self.image_size // p
            x = (
                x.view(b, self.in_channels, g, p, g, p)
                .permute(0, 2, 4, 1, 3, 5)
                .contiguous()
                .view(b, self.num_patches, self.patch_dim)
            )
        return super().encode_stem(x)


def build_vit(
    in_channels: int = 3,
    image_size: int = 32,
    patch_size: int = 4,
    embed_dim: int = 128,
    num_heads: int = 4,
    ffn_dim: int = 256,
    depth: int = 3,
    head_dim: int = 256,
    num_classes: int = 100,
    leaky_slope: float = 0.05,
    attn_qk_mode: str = "frozen",
    trainable_qk: bool = False,
    attn_forward_mode: str = "full",
    attn_chunk_size: int = 64,
) -> VisionTransformer:
    """Build an all-Linear Patch Vision Transformer ready for :func:`convert_to_fp8` and :class:`SRULPOptimizer`."""
    return VisionTransformer(
        in_channels=in_channels,
        image_size=image_size,
        patch_size=patch_size,
        embed_dim=embed_dim,
        num_heads=num_heads,
        ffn_dim=ffn_dim,
        depth=depth,
        head_dim=head_dim,
        num_classes=num_classes,
        leaky_slope=leaky_slope,
        attn_qk_mode=attn_qk_mode,
        trainable_qk=trainable_qk,
        attn_forward_mode=attn_forward_mode,
        attn_chunk_size=attn_chunk_size,
    )


