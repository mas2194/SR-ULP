"""Strictly bit-independent, pure-boolean-flip Akiho Propagation (BoolFlipAP) optimizer."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .codec import bit_powers

DEFAULT_REDUNDANT_WEIGHTS: tuple[int, ...] = (4, 4, 2, 2, 1, 1, 1, 1)


def _resolve_bit_weights(
    bit_weights: tuple[int, ...] | list[int] | None,
    n_bits: int | None = None,
) -> tuple[int, ...]:
    """Validate and normalize redundant bit weights."""
    resolved = tuple(DEFAULT_REDUNDANT_WEIGHTS if bit_weights is None else bit_weights)
    if not resolved:
        raise ValueError("bit_weights must be non-empty for encoding='redundant'")
    if any((not isinstance(w, int)) or isinstance(w, bool) or w <= 0 for w in resolved):
        raise ValueError(f"All bit_weights entries must be positive ints, got {resolved!r}")
    if n_bits is not None and len(resolved) != n_bits:
        raise ValueError(
            f"len(bit_weights) ({len(resolved)}) must equal n_bits ({n_bits})"
        )
    if sum(resolved) % 2 != 0:
        raise ValueError(f"sum(bit_weights) must be even for symmetric offset, got {sum(resolved)}")
    return resolved


def encode_bool_bits(
    w: Tensor,
    scale: float,
    n_bits: int,
    encoding: str = "gray",
    bit_weights: tuple[int, ...] | None = None,
) -> Tensor:
    """Quantize continuous weights and encode as ``torch.bool`` bit vectors.

    Supported encodings are:
    - ``'gray'``: reflected Gray code over offset-binary integers (``1 <= n_bits <= 63``)
    - ``'binary'``: plain offset-binary integers (``1 <= n_bits <= 63``)
    - ``'popcount'``: offset-unary thermometer/popcount code (``1 <= n_bits <= 256``)
    - ``'redundant'``: redundant positive weighted sum (e.g. ``(4,4,2,2,1,1,1,1)``)
    """
    if encoding not in ("gray", "binary", "popcount", "redundant"):
        raise ValueError(
            f"encoding must be 'gray', 'binary', 'popcount', or 'redundant', got {encoding!r}"
        )
    if scale <= 0.0:
        raise ValueError(f"scale must be > 0, got {scale}")

    if encoding == "popcount":
        if not (1 <= n_bits <= 256):
            raise ValueError(f"n_bits must be in [1, 256] for popcount, got {n_bits}")
        work_dtype = torch.float32 if w.device.type == "mps" else torch.float64
        c = (
            torch.round((w.to(work_dtype) / float(scale) + float(n_bits)) * 0.5)
            .clamp(0.0, float(n_bits))
            .to(torch.int64)
        )
        slots = torch.arange(n_bits, device=w.device, dtype=torch.int64)
        return slots < c.unsqueeze(-1)

    if encoding == "redundant":
        resolved_w = _resolve_bit_weights(bit_weights, n_bits=n_bits)
        total_w = sum(resolved_w)
        half_w = total_w // 2
        work_dtype = torch.float32 if w.device.type == "mps" else torch.float64
        u = (
            torch.round(w.to(work_dtype) / float(scale) + float(half_w))
            .clamp(0.0, float(total_w))
            .to(torch.int64)
        )
        rem = u.clone()
        bits = torch.zeros((*w.shape, len(resolved_w)), device=w.device, dtype=torch.bool)
        for k in sorted(range(len(resolved_w)), key=lambda i: (-resolved_w[i], i)):
            cw = resolved_w[k]
            take = rem >= cw
            bits[..., k] = take
            rem = rem - take.to(torch.int64) * cw
        return bits

    if not (1 <= n_bits <= 63):
        raise ValueError(f"n_bits must be in [1, 63], got {n_bits}")

    if w.device.type == "mps" and n_bits > 24:
        return encode_bool_bits(w.detach().cpu(), scale, n_bits, encoding).to(device=w.device)

    work_dtype = torch.float32 if (w.device.type == "mps" and n_bits <= 24) else torch.float64
    offset = 1 << (n_bits - 1)
    max_u = (1 << n_bits) - 1
    if n_bits <= 53:
        upper_f = float(max_u)
    else:
        upper_f = float((1 << n_bits) - (1 << (n_bits - 53)))

    u_cont = torch.round(w.to(work_dtype) / float(scale)) + float(offset)
    u = u_cont.clamp(0.0, upper_f).to(torch.int64).clamp(0, max_u)

    code = (u ^ (u >> 1)) if encoding == "gray" else u
    shifts = torch.arange(n_bits - 1, -1, -1, device=w.device, dtype=torch.int64)
    return ((code.unsqueeze(-1) >> shifts) & 1).to(torch.bool)


def decode_bool_bits_int(
    bits: Tensor,
    encoding: str = "gray",
    bit_weights: tuple[int, ...] | None = None,
) -> Tensor:
    """Decode ``torch.bool`` bit vectors into signed ``int64`` integers."""
    if bits.dtype != torch.bool:
        raise TypeError(f"bits must have dtype torch.bool, got {bits.dtype}")
    if encoding not in ("gray", "binary", "popcount", "redundant"):
        raise ValueError(
            f"encoding must be 'gray', 'binary', 'popcount', or 'redundant', got {encoding!r}"
        )

    n_bits = bits.shape[-1]
    if encoding == "popcount":
        if not (1 <= n_bits <= 256):
            raise ValueError(f"n_bits must be in [1, 256] for popcount, got {n_bits}")
        return 2 * bits.to(torch.int64).sum(dim=-1) - n_bits

    if encoding == "redundant":
        resolved_w = _resolve_bit_weights(bit_weights, n_bits=n_bits)
        half_w = sum(resolved_w) // 2
        w_t = torch.tensor(resolved_w, device=bits.device, dtype=torch.int64)
        return (bits.to(torch.int64) * w_t).sum(dim=-1) - half_w

    if not (1 <= n_bits <= 63):
        raise ValueError(f"n_bits must be in [1, 63], got {n_bits}")

    g = bits.to(torch.int64)
    if encoding == "gray":
        b = torch.remainder(torch.cumsum(g, dim=-1), 2)
    else:
        b = g

    powers = bit_powers(n_bits, device=bits.device, dtype=torch.int64)
    return (b * powers).sum(dim=-1) - (1 << (n_bits - 1))


def decode_bool_bits(
    bits: Tensor,
    scale: float,
    encoding: str = "gray",
    out_dtype: torch.dtype = torch.float32,
    powers_f: Tensor | None = None,
    bit_weights: tuple[int, ...] | None = None,
) -> Tensor:
    """Decode ``torch.bool`` bit vectors into floating-point weights."""
    if bits.dtype != torch.bool:
        raise TypeError(f"bits must have dtype torch.bool, got {bits.dtype}")
    if encoding not in ("gray", "binary", "popcount", "redundant"):
        raise ValueError(
            f"encoding must be 'gray', 'binary', 'popcount', or 'redundant', got {encoding!r}"
        )
    if scale <= 0.0:
        raise ValueError(f"scale must be > 0, got {scale}")

    n_bits = bits.shape[-1]
    if encoding == "popcount":
        if not (1 <= n_bits <= 256):
            raise ValueError(f"n_bits must be in [1, 256] for popcount, got {n_bits}")
        if out_dtype == torch.float32:
            return (2.0 * bits.to(torch.float32).sum(dim=-1) - float(n_bits)) * scale
        q = decode_bool_bits_int(bits, encoding="popcount")
        return q.to(out_dtype) * scale

    if encoding == "redundant":
        resolved_w = _resolve_bit_weights(bit_weights, n_bits=n_bits)
        half_w = sum(resolved_w) // 2
        if out_dtype == torch.float32:
            if powers_f is None:
                powers_f = torch.tensor(resolved_w, device=bits.device, dtype=torch.float32)
            return ((bits.to(torch.float32) @ powers_f) - float(half_w)) * scale
        q = decode_bool_bits_int(bits, encoding="redundant", bit_weights=resolved_w)
        return q.to(out_dtype) * scale

    if not (1 <= n_bits <= 63):
        raise ValueError(f"n_bits must be in [1, 63], got {n_bits}")

    if n_bits <= 24 and out_dtype == torch.float32:
        if encoding == "gray":
            x = bits
            step = 1
            while step < n_bits:
                x = x ^ F.pad(x[..., :-step], (step, 0), value=False)
                step <<= 1
        else:
            x = bits
        if powers_f is None:
            powers_f = bit_powers(n_bits, device=bits.device, dtype=torch.float32)
        return ((x.to(torch.float32) @ powers_f) - float(1 << (n_bits - 1))) * scale

    q = decode_bool_bits_int(bits, encoding=encoding)
    return q.to(out_dtype) * scale


def _gray_parity_wire(bits: Tensor) -> Tensor:
    """Compute exclusive prefix XOR parity per bit strictly in ``torch.bool``."""
    n_bits = bits.shape[-1]
    if n_bits == 1:
        return torch.zeros_like(bits)
    x = F.pad(bits[..., :-1], (1, 0), value=False)
    step = 1
    while step < n_bits:
        x = x ^ F.pad(x[..., :-step], (step, 0), value=False)
        step <<= 1
    return x


def _make_device_generator(seed: int, device: torch.device) -> torch.Generator:
    """Create a seeded Generator on ``device``, falling back to CPU if unsupported."""
    try:
        gen = torch.Generator(device=device)
        gen.manual_seed(seed)
        torch.rand(1, generator=gen, device=device, dtype=torch.float32)
        return gen
    except (RuntimeError, NotImplementedError, TypeError):
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed)
        return gen


class BoolFlipAPOptimizer(torch.optim.Optimizer):
    """Bit-level pure-boolean-flip AP optimizer supporting all 4 trilemma solutions.

    Every weight/bias state is stored strictly as ``torch.bool`` without any continuous
    shadow probabilities or activation derivatives. Supports:
    - ``encoding='popcount'`` / ``'redundant'`` (Solution 1: strictly bit-independent monotonic sum)
    - ``encoding='binary', bit_rate_mode='exp'`` (Solution 2: strictly bit-independent inertia)
    - ``encoding='gray', use_parity_wire=True`` (Solution 3: 1-bit XOR parity wire)
    - ``flip_rule='keep_or_revert'`` / ``'polarity_memory'`` (Solution 4: polarity-free)
    """

    VALID_ENCODINGS = ("gray", "binary", "popcount", "redundant")
    VALID_FLIP_RULES = (
        "io_majority",
        "io_stochastic",
        "blind_toggle",
        "keep_or_revert",
        "polarity_memory",
    )
    VALID_BIT_RATE_MODES = ("uniform", "exp", "inv_weight")
    VALID_HIDDEN_IO = ("local", "routed")
    VALID_ERROR_MODES = ("argmax", "threshold")

    def __init__(
        self,
        model: nn.Module,
        flip_prob: float = 1.0,
        n_bits: int = 8,
        encoding: str = "gray",
        flip_rule: str = "io_majority",
        hidden_io: str = "local",
        error_mode: str = "argmax",
        x_thresh: float = 0.0,
        scale_mult: float = 2.5,
        bias_w_max: float = 1.0,
        seed: int = 0,
        freeze_autograd: bool = True,
        bit_rate_mode: str = "uniform",
        use_parity_wire: bool = False,
        bit_weights: tuple[int, ...] | None = None,
    ) -> None:
        if encoding not in self.VALID_ENCODINGS:
            raise ValueError(f"encoding must be one of {self.VALID_ENCODINGS}, got {encoding!r}")
        if flip_rule not in self.VALID_FLIP_RULES:
            raise ValueError(
                f"flip_rule must be one of {self.VALID_FLIP_RULES}, got {flip_rule!r}"
            )
        if bit_rate_mode not in self.VALID_BIT_RATE_MODES:
            raise ValueError(
                f"bit_rate_mode must be one of {self.VALID_BIT_RATE_MODES}, got {bit_rate_mode!r}"
            )
        if hidden_io not in self.VALID_HIDDEN_IO:
            raise ValueError(
                f"hidden_io must be one of {self.VALID_HIDDEN_IO}, got {hidden_io!r}"
            )
        if error_mode not in self.VALID_ERROR_MODES:
            raise ValueError(
                f"error_mode must be one of {self.VALID_ERROR_MODES}, got {error_mode!r}"
            )
        if flip_prob <= 0.0:
            raise ValueError(f"flip_prob must be > 0, got {flip_prob}")

        resolved_bit_weights: tuple[int, ...] | None = None
        if encoding == "redundant":
            resolved_bit_weights = _resolve_bit_weights(bit_weights, n_bits=None)
            n_bits = len(resolved_bit_weights)
        elif encoding == "popcount":
            if not (1 <= n_bits <= 256):
                raise ValueError(f"n_bits must be in [1, 256] for popcount, got {n_bits}")
        else:
            if not (1 <= n_bits <= 63):
                raise ValueError(f"n_bits must be in [1, 63], got {n_bits}")

        if use_parity_wire and encoding != "gray":
            raise ValueError(
                f"use_parity_wire=True requires encoding='gray', got {encoding!r}"
            )
        if bit_rate_mode == "exp" and encoding not in ("binary", "gray"):
            raise ValueError(
                f"bit_rate_mode='exp' requires encoding='binary' or 'gray', got {encoding!r}"
            )
        if bit_rate_mode == "inv_weight" and encoding != "redundant":
            raise ValueError(
                f"bit_rate_mode='inv_weight' requires encoding='redundant', got {encoding!r}"
            )

        self.model = model
        self.flip_prob = float(flip_prob)
        self.n_bits = n_bits
        self.encoding = encoding
        self.flip_rule = flip_rule
        self.bit_rate_mode = bit_rate_mode
        self.use_parity_wire = bool(use_parity_wire)
        self.bit_weights = resolved_bit_weights
        self.hidden_io = hidden_io
        self.error_mode = error_mode
        self.x_thresh = float(x_thresh)
        self.scale_mult = float(scale_mult)
        self.bias_w_max = float(bias_w_max)
        self.seed = int(seed)

        self.layers: list[nn.Linear] = []
        self._layer_names: list[str] = []
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                self.layers.append(module)
                self._layer_names.append(name or f"linear_{len(self.layers) - 1}")

        if not self.layers:
            raise ValueError("Model must contain at least one nn.Linear layer")

        params: list[nn.Parameter] = []
        for layer in self.layers:
            params.append(layer.weight)
            if layer.bias is not None:
                params.append(layer.bias)

        super().__init__(params, {"flip_prob": self.flip_prob})

        if freeze_autograd:
            for p in params:
                p.requires_grad_(False)

        self._cache: dict[nn.Linear, tuple[Tensor, Tensor]] = {}
        self._capture_enabled = True
        self._hooks = [
            layer.register_forward_hook(self._make_hook(layer))
            for layer in self.layers
        ]

        self._routing_tables: list[Tensor | None] = []
        self._routing_dev_cache: dict[tuple[int, torch.device], Tensor] = {}
        self._powers_f_cache: dict[tuple[torch.device, torch.dtype], Tensor] = {}
        self._bit_rates_cache: dict[torch.device, Tensor] = {}
        self._param_rngs: dict[nn.Parameter, torch.Generator] = {}

        self._last_step_flips_t: Tensor = torch.zeros((), dtype=torch.int64)
        self._last_pol_flips_t: Tensor = torch.zeros((), dtype=torch.int64)
        self.last_step_total_bits: int = 0
        self.last_trial_accepted: bool = True

        self._init_bool_states()
        self._build_routing_tables()

    @property
    def last_step_flips(self) -> int:
        """Number of bit flips performed (and kept) in the most recent ``step()``."""
        return int(self._last_step_flips_t.item())

    @property
    def last_flip_rate(self) -> float:
        """Fraction of total bits flipped (and kept) in the most recent ``step()``."""
        return float(self._last_step_flips_t.item()) / max(self.last_step_total_bits, 1)

    @property
    def last_pol_flips(self) -> int:
        """Number of polarity-memory bit flips in the most recent ``step()``."""
        return int(self._last_pol_flips_t.item())

    @property
    def last_pol_flip_rate(self) -> float:
        """Fraction of polarity-memory bits flipped in the most recent ``step()``."""
        return float(self._last_pol_flips_t.item()) / max(self.last_step_total_bits, 1)

    def _get_powers_f(self, device: torch.device, dtype: torch.dtype) -> Tensor | None:
        if dtype != torch.float32:
            return None
        if self.encoding == "popcount":
            return None
        if self.encoding == "redundant":
            key = (device, dtype)
            powers = self._powers_f_cache.get(key)
            if powers is None:
                assert self.bit_weights is not None
                powers = torch.tensor(self.bit_weights, device=device, dtype=dtype)
                self._powers_f_cache[key] = powers
            return powers
        if self.n_bits > 24:
            return None
        key = (device, dtype)
        powers = self._powers_f_cache.get(key)
        if powers is None:
            powers = bit_powers(self.n_bits, device=device, dtype=dtype)
            self._powers_f_cache[key] = powers
        return powers

    def _get_bit_rates(self, device: torch.device) -> Tensor | None:
        if self.bit_rate_mode == "uniform":
            return None
        rates = self._bit_rates_cache.get(device)
        if rates is None:
            if self.bit_rate_mode == "exp":
                exps = -torch.arange(self.n_bits - 1, -1, -1, device=device, dtype=torch.float32)
                rates = torch.pow(2.0, exps)
            else:  # inv_weight
                assert self.bit_weights is not None
                min_w = float(min(self.bit_weights))
                rates = torch.tensor(
                    [min_w / float(cw) for cw in self.bit_weights],
                    device=device,
                    dtype=torch.float32,
                )
            self._bit_rates_cache[device] = rates
        return rates

    def _make_hook(self, layer: nn.Linear):
        def _hook(module: nn.Module, inputs: tuple[Tensor, ...], output: Tensor) -> None:
            if self._capture_enabled and module.training:
                self._cache[layer] = (inputs[0].detach(), output.detach())

        return _hook

    def _init_bool_states(self) -> None:
        with torch.no_grad():
            for idx, layer in enumerate(self.layers):
                in_dim = layer.in_features
                w = layer.weight
                w_max = max(
                    self.scale_mult / math.sqrt(in_dim),
                    2.0 * float(w.data.abs().max().item()),
                )
                self._init_param_state(w, w_max, self.seed + 1009 * idx)

                if layer.bias is not None:
                    b = layer.bias
                    b_max = max(self.bias_w_max, 2.0 * float(b.data.abs().max().item()))
                    self._init_param_state(b, b_max, self.seed + 1009 * idx + 503)

        self.sync_weights()

    def _init_param_state(self, param: nn.Parameter, w_max: float, rng_seed: int) -> None:
        if self.encoding == "popcount":
            scale = float(w_max) / float(self.n_bits)
        elif self.encoding == "redundant":
            assert self.bit_weights is not None
            scale = float(w_max) / float(sum(self.bit_weights) // 2)
        else:
            scale = float(w_max) / (2.0 ** (self.n_bits - 1))

        bits = encode_bool_bits(
            param.data,
            scale=scale,
            n_bits=self.n_bits,
            encoding=self.encoding,
            bit_weights=self.bit_weights,
        )
        state_entry: dict[str, object] = {
            "bits": bits,
            "scale": scale,
            "w_max": float(w_max),
            "n_bits": self.n_bits,
        }
        if self.flip_rule == "polarity_memory":
            state_entry["polarity"] = torch.zeros_like(bits)
        self.state[param] = state_entry
        self._param_rngs[param] = _make_device_generator(rng_seed, param.device)

    def _build_routing_tables(self) -> None:
        num_classes = self.layers[-1].out_features
        self._routing_tables = []
        for idx, layer in enumerate(self.layers):
            if idx == len(self.layers) - 1:
                self._routing_tables.append(None)
                continue
            table = torch.arange(layer.out_features, dtype=torch.long) % num_classes
            self._routing_tables.append(table)

    def _get_routing_table(self, idx: int, device: torch.device) -> Tensor:
        key = (idx, device)
        cached = self._routing_dev_cache.get(key)
        if cached is None:
            table = self._routing_tables[idx]
            assert table is not None
            cached = table.to(device=device)
            self._routing_dev_cache[key] = cached
        return cached

    def _decode_param(self, param: nn.Parameter) -> Tensor:
        st = self.state[param]
        bits: Tensor = st["bits"]
        powers_f = self._get_powers_f(bits.device, param.dtype)
        return decode_bool_bits(
            bits,
            scale=st["scale"],
            encoding=self.encoding,
            out_dtype=param.dtype,
            powers_f=powers_f,
            bit_weights=self.bit_weights,
        )

    def sync_weights(self) -> None:
        """Decode every parameter's ``torch.bool`` bit state into ``param.data``."""
        with torch.no_grad():
            for group in self.param_groups:
                for p in group["params"]:
                    p.data.copy_(self._decode_param(p))

    def get_integer_weights(self) -> dict[str, Tensor]:
        """Return exact integer-decoded weights (int64) keyed by parameter name."""
        result: dict[str, Tensor] = {}
        with torch.no_grad():
            for name, layer in zip(self._layer_names, self.layers, strict=True):
                for suffix, p in (("weight", layer.weight), ("bias", layer.bias)):
                    if p is None:
                        continue
                    q = decode_bool_bits_int(
                        self.state[p]["bits"],
                        encoding=self.encoding,
                        bit_weights=self.bit_weights,
                    )
                    result[f"{name}.{suffix}"] = q.cpu()
        return result

    def _compute_flip_probs(
        self,
        param: nn.Parameter,
        err_l: Tensor,
        y_out_l: Tensor,
        x_active: Tensor | None,
        flip_prob: float,
    ) -> Tensor:
        """Compute per-bit flip probabilities without ever modifying ``bits``."""
        st = self.state[param]
        bits: Tensor = st["bits"]
        batch_size = float(err_l.shape[0])
        rates = self._get_bit_rates(bits.device)

        if self.flip_rule in ("blind_toggle", "keep_or_revert"):
            if param.ndim == 2:
                assert x_active is not None
                r_err = (err_l.to(torch.float32).T @ x_active.to(torch.float32)) / batch_size
            else:
                r_err = err_l.to(torch.float32).mean(dim=0)
            p_base = flip_prob * r_err.unsqueeze(-1)
            if rates is not None:
                p_base = p_base * rates
            return p_base.clamp_(0.0, 1.0).expand_as(bits)

        a_up = (err_l & (~y_out_l)).to(torch.float32)
        a_down = (err_l & y_out_l).to(torch.float32)
        if param.ndim == 2:
            assert x_active is not None
            x_f = x_active.to(torch.float32)
            r_up = (a_up.T @ x_f) / batch_size
            r_down = (a_down.T @ x_f) / batch_size
        else:
            r_up = a_up.mean(dim=0)
            r_down = a_down.mean(dim=0)

        if self.flip_rule == "io_stochastic":
            p0_2d = flip_prob * r_up.unsqueeze(-1)
            p1_2d = flip_prob * r_down.unsqueeze(-1)
        else:  # io_majority or polarity_memory
            net = r_up - r_down
            p0_2d = flip_prob * net.unsqueeze(-1)
            p1_2d = flip_prob * (-net).unsqueeze(-1)

        eff_bits = bits
        if self.flip_rule == "polarity_memory":
            eff_bits = eff_bits ^ st["polarity"]
        if self.use_parity_wire:
            eff_bits = eff_bits ^ _gray_parity_wire(bits)

        p_flip = torch.where(eff_bits, p1_2d, p0_2d)
        if rates is not None:
            p_flip.mul_(rates)
        p_flip.clamp_(0.0, 1.0)
        return p_flip

    def _sample_flip_mask(
        self,
        param: nn.Parameter,
        err_l: Tensor,
        y_out_l: Tensor,
        x_active: Tensor | None,
        flip_prob: float,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        p_flip = self._compute_flip_probs(param, err_l, y_out_l, x_active, flip_prob=flip_prob)
        bits: Tensor = self.state[param]["bits"]
        gen = generator if generator is not None else self._param_rngs[param]
        u = torch.rand(bits.shape, generator=gen, device=gen.device, dtype=torch.float32)
        if u.device != bits.device:
            u = u.to(bits.device)
        return u < p_flip

    def _flip_param_bits(
        self,
        param: nn.Parameter,
        err_l: Tensor,
        y_out_l: Tensor,
        x_active: Tensor | None,
        flip_prob: float,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, int]:
        """Update boolean bit states independently for a single parameter."""
        bits: Tensor = self.state[param]["bits"]
        flip_mask = self._sample_flip_mask(
            param, err_l, y_out_l, x_active, flip_prob=flip_prob, generator=generator
        )
        bits.bitwise_xor_(flip_mask)
        param.data.copy_(self._decode_param(param))
        return flip_mask.sum(), bits.numel()

    def _layer_signals(
        self, idx: int, err_out: Tensor, pred_out: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        layer = self.layers[idx]
        if layer not in self._cache:
            raise RuntimeError(
                f"Layer {self._layer_names[idx]} missing from forward cache; "
                "ensure model.train() and run forward before optimizer.step()."
            )
        x_in, z_out = self._cache[layer]
        x_active = x_in > self.x_thresh

        if idx == len(self.layers) - 1:
            return err_out, pred_out, x_active

        group_idx = self._get_routing_table(idx, err_out.device)
        err_l = err_out[:, group_idx]
        if self.hidden_io == "local":
            y_out_l = z_out > 0.0
        else:
            y_out_l = pred_out[:, group_idx]
        return err_l, y_out_l, x_active

    def _update_layer(
        self,
        idx: int,
        err_out: Tensor,
        pred_out: Tensor,
        flip_prob: float,
    ) -> tuple[Tensor, int]:
        layer = self.layers[idx]
        err_l, y_out_l, x_active = self._layer_signals(idx, err_out, pred_out)
        flips_w, total_w = self._flip_param_bits(
            layer.weight, err_l, y_out_l, x_active, flip_prob=flip_prob
        )
        if layer.bias is not None:
            flips_b, total_b = self._flip_param_bits(
                layer.bias, err_l, y_out_l, None, flip_prob=flip_prob
            )
            return flips_w + flips_b, total_w + total_b
        return flips_w, total_w

    @torch.no_grad()
    def step(
        self,
        closure=None,
        *,
        logits: Tensor | None = None,
        target: Tensor | None = None,
        reverse_layer_order: bool = False,
        eval_inputs: Tensor | None = None,
    ) -> float | None:
        """Perform one BP-free pure-boolean-flip AP update step."""
        loss: float | None = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        if target is None:
            raise ValueError("target must be provided to BoolFlipAPOptimizer.step(target=...)")

        if self.flip_rule in ("keep_or_revert", "polarity_memory") and eval_inputs is None:
            raise ValueError(
                f"eval_inputs must be provided to step() when flip_rule={self.flip_rule!r}"
            )

        if logits is None:
            last_layer = self.layers[-1]
            if last_layer not in self._cache:
                raise RuntimeError("No cached forward pass found; run model(x) before step().")
            logits = self._cache[last_layer][1]

        num_classes = logits.shape[-1]
        target_dev = target.to(logits.device)
        target_oh = F.one_hot(target_dev, num_classes=num_classes).to(torch.bool)
        if self.error_mode == "argmax":
            pred_out = F.one_hot(logits.argmax(dim=-1), num_classes=num_classes).to(torch.bool)
        else:
            pred_out = logits > 0.0

        err_out = pred_out ^ target_oh
        flip_prob = float(self.param_groups[0]["flip_prob"])
        order = (
            range(len(self.layers) - 1, -1, -1)
            if reverse_layer_order
            else range(len(self.layers))
        )

        if self.flip_rule in ("keep_or_revert", "polarity_memory"):
            assert eval_inputs is not None
            trial_records: list[tuple[int, nn.Parameter, Tensor]] = []
            total_bits = 0
            for idx in order:
                layer = self.layers[idx]
                err_l, y_out_l, x_active = self._layer_signals(idx, err_out, pred_out)
                for p, x_act in ((layer.weight, x_active), (layer.bias, None)):
                    if p is None:
                        continue
                    mask = self._sample_flip_mask(
                        p, err_l, y_out_l, x_act, flip_prob=flip_prob
                    )
                    self.state[p]["bits"].bitwise_xor_(mask)
                    p.data.copy_(self._decode_param(p))
                    trial_records.append((idx, p, mask))
                    total_bits += mask.numel()

            prev_capture = self._capture_enabled
            self._capture_enabled = False
            try:
                logits_after = self.model(eval_inputs)
            finally:
                self._capture_enabled = prev_capture

            if self.flip_rule == "keep_or_revert":
                miscls_before = (logits.argmax(dim=-1) != target_dev).sum()
                miscls_after = (logits_after.argmax(dim=-1) != target_dev).sum()
                accepted = bool((miscls_after < miscls_before).item())
                self.last_trial_accepted = accepted

                if accepted:
                    total_flips_t: Tensor | None = None
                    for _, _, mask in trial_records:
                        f_t = mask.sum()
                        total_flips_t = f_t if total_flips_t is None else (total_flips_t + f_t)
                    self._last_step_flips_t = (
                        total_flips_t
                        if total_flips_t is not None
                        else torch.zeros((), dtype=torch.int64, device=logits.device)
                    )
                else:
                    for _, p, mask in trial_records:
                        self.state[p]["bits"].bitwise_xor_(mask)
                        p.data.copy_(self._decode_param(p))
                    self._last_step_flips_t = torch.zeros(
                        (), dtype=torch.int64, device=logits.device
                    )
                self._last_pol_flips_t = torch.zeros(
                    (), dtype=torch.int64, device=logits.device
                )
            else:  # polarity_memory
                if self.error_mode == "argmax":
                    pred_after = F.one_hot(
                        logits_after.argmax(dim=-1), num_classes=num_classes
                    ).to(torch.bool)
                else:
                    pred_after = logits_after > 0.0
                err_after = pred_after ^ target_oh
                class_err_before = err_out.sum(dim=0)
                class_err_after = err_after.sum(dim=0)
                class_not_improved = class_err_after >= class_err_before

                total_kept_t: Tensor | None = None
                total_pol_t: Tensor | None = None
                for idx, p, mask in trial_records:
                    if idx == len(self.layers) - 1:
                        not_imp_l = class_not_improved
                    else:
                        not_imp_l = class_not_improved[
                            self._get_routing_table(idx, logits.device)
                        ]
                    not_imp_mask = (
                        not_imp_l[:, None, None] if p.ndim == 2 else not_imp_l[:, None]
                    )
                    failed_flips = mask & not_imp_mask
                    st = self.state[p]
                    st["polarity"].bitwise_xor_(failed_flips)
                    st["bits"].bitwise_xor_(failed_flips)
                    p.data.copy_(self._decode_param(p))

                    kept_t = (mask & (~failed_flips)).sum()
                    pol_t = failed_flips.sum()
                    total_kept_t = kept_t if total_kept_t is None else (total_kept_t + kept_t)
                    total_pol_t = pol_t if total_pol_t is None else (total_pol_t + pol_t)

                self._last_step_flips_t = (
                    total_kept_t
                    if total_kept_t is not None
                    else torch.zeros((), dtype=torch.int64, device=logits.device)
                )
                self._last_pol_flips_t = (
                    total_pol_t
                    if total_pol_t is not None
                    else torch.zeros((), dtype=torch.int64, device=logits.device)
                )

            self.last_step_total_bits = total_bits
            self._cache.clear()
            return loss

        total_flips_t = None
        total_bits = 0
        for idx in order:
            f_cnt_t, b_cnt = self._update_layer(idx, err_out, pred_out, flip_prob=flip_prob)
            total_flips_t = f_cnt_t if total_flips_t is None else (total_flips_t + f_cnt_t)
            total_bits += b_cnt

        self._last_step_flips_t = (
            total_flips_t
            if total_flips_t is not None
            else torch.zeros((), dtype=torch.int64, device=logits.device)
        )
        self._last_pol_flips_t = torch.zeros((), dtype=torch.int64, device=logits.device)
        self.last_step_total_bits = total_bits

        self._cache.clear()
        return loss

    def remove_hooks(self) -> None:
        """Detach forward hooks registered on the model."""
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()
