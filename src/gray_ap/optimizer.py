"""BP-free layer-parallel Gray-coded offset-binary AP optimizer."""

from __future__ import annotations

from contextlib import contextmanager
import math
from typing import Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .codec import (
    bit_powers,
    bit_rates,
    decode_hard_binary,
    decode_hard_binary_int,
    decode_hard_gray,
    decode_hard_gray_int,
    decode_hard_ieee_float64_gray,
    decode_soft_binary,
    decode_soft_gray,
    encode_continuous_binary,
    encode_continuous_gray,
    encode_ieee_float64_gray,
    float64_to_ordered_int64,
    gray_prefix_parity,
)


class GrayAPOptimizer(torch.optim.Optimizer):
    """Custom PyTorch optimizer applying BP-free layer-parallel AP on Gray-coded weights.

    Supports both fixed-point offset-binary Gray weights (1..64 bits, with ``reflect``
    triangle-wave updates for high bit widths) and true IEEE 754 ``float64`` bit-pattern
    Gray weights (``encoding="ieee_float64"``). Forward hooks capture each ``nn.Linear``
    layer's local input and pre-activation output, and ``step()`` updates every layer
    independently inside ``torch.no_grad()`` without autograd.
    """

    VALID_ENCODINGS = ("gray", "gray_no_parity", "binary", "ieee_float64")
    VALID_DECODE_MODES = ("hard", "soft")
    VALID_UPDATE_MODES = ("auto", "clamp", "reflect")
    VALID_ROUTINGS = ("group", "sparse_ap", "dfa")
    VALID_GATES = ("leaky_relu", "relu", "none")

    def __init__(
        self,
        model: nn.Module,
        lr: float = 0.05,
        n_bits: int = 8,
        encoding: str = "gray",
        decode_mode: str = "hard",
        update_mode: str = "auto",
        routing: str = "group",
        gate: str = "leaky_relu",
        leaky_slope: float = 0.05,
        tau: float = 1.0,
        scale_mult: float = 2.5,
        bias_w_max: float = 1.0,
        max_int_step: float | None = 0.9,
        max_w_step_frac: float | None = 0.01,
        sparse_k: int = 2,
        seed: int = 0,
        weight_decay: float = 0.0,
        freeze_autograd: bool = True,
    ) -> None:
        if encoding not in self.VALID_ENCODINGS:
            raise ValueError(f"encoding must be one of {self.VALID_ENCODINGS}, got {encoding!r}")
        if decode_mode not in self.VALID_DECODE_MODES:
            raise ValueError(
                f"decode_mode must be one of {self.VALID_DECODE_MODES}, got {decode_mode!r}"
            )
        if update_mode not in self.VALID_UPDATE_MODES:
            raise ValueError(
                f"update_mode must be one of {self.VALID_UPDATE_MODES}, got {update_mode!r}"
            )
        if routing not in self.VALID_ROUTINGS:
            raise ValueError(f"routing must be one of {self.VALID_ROUTINGS}, got {routing!r}")
        if gate not in self.VALID_GATES:
            raise ValueError(f"gate must be one of {self.VALID_GATES}, got {gate!r}")
        if lr <= 0.0:
            raise ValueError(f"lr must be > 0, got {lr}")
        if tau <= 0.0:
            raise ValueError(f"tau must be > 0, got {tau}")

        if encoding == "ieee_float64":
            if decode_mode != "hard":
                raise ValueError("encoding='ieee_float64' only supports decode_mode='hard'")
            n_bits = 64
        elif not (1 <= n_bits <= 64):
            raise ValueError(f"n_bits must be in [1, 64], got {n_bits}")

        if update_mode == "auto":
            resolved_update_mode = "clamp" if (n_bits <= 8 and encoding != "ieee_float64") else "reflect"
        else:
            resolved_update_mode = update_mode

        if resolved_update_mode == "reflect" and encoding not in ("gray", "ieee_float64"):
            raise ValueError(
                f"update_mode='reflect' requires encoding='gray' or 'ieee_float64', got {encoding!r}"
            )

        self.model = model
        self.n_bits = n_bits
        self.encoding = encoding
        self.decode_mode = decode_mode
        self.update_mode = update_mode
        self._resolved_update_mode = resolved_update_mode
        self.routing = routing
        self.gate = gate
        self.leaky_slope = leaky_slope
        self.tau = tau
        self.scale_mult = scale_mult
        self.bias_w_max = bias_w_max
        self.max_int_step = max_int_step
        self.max_w_step_frac = max_w_step_frac
        self.sparse_k = sparse_k
        self.seed = seed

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

        if encoding == "ieee_float64":
            for p in params:
                if p.dtype != torch.float64:
                    raise ValueError(
                        f"encoding='ieee_float64' requires float64 parameters, got {p.dtype}"
                    )

        defaults = {"lr": lr, "weight_decay": weight_decay}
        super().__init__(params, defaults)

        if freeze_autograd:
            for p in params:
                p.requires_grad_(False)

        self._cache: dict[nn.Linear, tuple[Tensor, Tensor]] = {}
        self._capture_enabled = True
        self._hooks = [
            layer.register_forward_hook(self._make_hook(layer))
            for layer in self.layers
        ]
        self._rates_cache: dict[tuple[torch.device, torch.dtype], Tensor] = {}
        self._powers_cache: dict[tuple[torch.device, torch.dtype], Tensor] = {}
        self._neg_powers_cache: dict[tuple[torch.device, torch.dtype], Tensor] = {}
        self._reflect_powers_cache: dict[tuple[torch.device, torch.dtype], Tensor] = {}
        self._routing_dev_cache: dict[tuple[int, torch.device, torch.dtype], Tensor] = {}

        self._init_bit_states()
        self._build_routing_tables()

    def _make_hook(self, layer: nn.Linear):
        def _hook(module: nn.Module, inputs: tuple[Tensor, ...], output: Tensor) -> None:
            if self._capture_enabled and module.training:
                self._cache[layer] = (inputs[0].detach(), output.detach())

        return _hook

    def _init_bit_states(self) -> None:
        with torch.no_grad():
            for layer in self.layers:
                in_dim = layer.in_features
                w = layer.weight
                w_max = max(
                    self.scale_mult / math.sqrt(in_dim),
                    2.0 * float(w.data.abs().max().item()),
                )
                self._init_param_state(w, w_max)

                if layer.bias is not None:
                    b = layer.bias
                    b_max = max(self.bias_w_max, 2.0 * float(b.data.abs().max().item()))
                    self._init_param_state(b, b_max)

        self.sync_weights()

    def _init_param_state(self, param: nn.Parameter, w_max: float) -> None:
        if self.encoding == "ieee_float64":
            bits = encode_ieee_float64_gray(param.data)
            self.state[param] = {
                "gray_bits": bits,
                "scale": 0.0,
                "w_max": w_max,
                "n_bits": 64,
            }
            return

        scale = float(w_max) / (2.0 ** (self.n_bits - 1))
        if self.encoding == "binary":
            bits = encode_continuous_binary(param.data, scale, self.n_bits)
        else:
            bits = encode_continuous_gray(param.data, scale, self.n_bits)
        self.state[param] = {
            "gray_bits": bits,
            "scale": scale,
            "w_max": w_max,
            "n_bits": self.n_bits,
        }

    def _build_routing_tables(self) -> None:
        num_classes = self.layers[-1].out_features
        self._routing_tables: list[Tensor | None] = []
        for idx, layer in enumerate(self.layers):
            if idx == len(self.layers) - 1:
                self._routing_tables.append(None)
                continue

            out_dim = layer.out_features
            gen = torch.Generator()
            gen.manual_seed(self.seed + 1009 * idx)

            if self.routing == "group":
                table = torch.arange(out_dim, dtype=torch.long) % num_classes
            elif self.routing == "sparse_ap":
                k = min(self.sparse_k, num_classes)
                table = torch.zeros(num_classes, out_dim, dtype=torch.float32)
                for j in range(out_dim):
                    chosen = torch.randperm(num_classes, generator=gen)[:k]
                    table[chosen, j] = 1.0 / float(k)
            else:  # dfa
                table = torch.randn(
                    num_classes, out_dim, generator=gen, dtype=torch.float32
                ) / math.sqrt(float(num_classes))

            self._routing_tables.append(table)

    def _get_rates(self, device: torch.device, dtype: torch.dtype) -> Tensor:
        key = (device, dtype)
        rates = self._rates_cache.get(key)
        if rates is None:
            rates = bit_rates(self.n_bits, device=device, dtype=dtype)
            self._rates_cache[key] = rates
        return rates

    def _get_powers(self, device: torch.device, dtype: torch.dtype) -> Tensor:
        key = (device, dtype)
        powers = self._powers_cache.get(key)
        if powers is None:
            powers = bit_powers(self.n_bits, device=device, dtype=dtype)
            self._powers_cache[key] = powers
        return powers

    def _get_neg_powers(self, device: torch.device, dtype: torch.dtype) -> Tensor:
        key = (device, dtype)
        neg_powers = self._neg_powers_cache.get(key)
        if neg_powers is None:
            neg_powers = torch.pow(
                2.0,
                -torch.arange(1, self.n_bits, device=device, dtype=dtype),
            )
            self._neg_powers_cache[key] = neg_powers
        return neg_powers

    def _get_reflect_powers(self, device: torch.device, dtype: torch.dtype) -> Tensor:
        key = (device, dtype)
        pow2_k = self._reflect_powers_cache.get(key)
        if pow2_k is None:
            pow2_k = torch.pow(
                2.0,
                torch.arange(1, self.n_bits, device=device, dtype=dtype),
            )
            self._reflect_powers_cache[key] = pow2_k
        return pow2_k

    def _decode_param(self, param: nn.Parameter, mode: str) -> Tensor:
        st = self.state[param]
        bits = st["gray_bits"]
        scale = st["scale"]

        if self.encoding == "ieee_float64":
            if mode != "hard":
                raise ValueError("encoding='ieee_float64' only supports decode_mode='hard'")
            return decode_hard_ieee_float64_gray(bits)

        if self.encoding == "binary":
            if mode == "hard":
                if self.n_bits <= 20 and bits.dtype in (torch.float32, torch.float64):
                    powers = self._get_powers(bits.device, bits.dtype)
                    u_float = ((bits > 0.5).to(bits.dtype) * powers).sum(dim=-1)
                    return (u_float - float(1 << (self.n_bits - 1))) * scale
                return decode_hard_binary(bits, scale)
            return decode_soft_binary(bits, scale)

        neg_powers = (
            self._get_neg_powers(bits.device, bits.dtype) if self.n_bits > 1 else None
        )
        if mode == "hard":
            return decode_hard_gray(bits, scale, neg_powers=neg_powers)
        return decode_soft_gray(bits, scale, neg_powers=neg_powers)

    def sync_weights(self, mode: str | None = None) -> None:
        """Write decoded weights (``'hard'`` or ``'soft'``) into every managed parameter."""
        target_mode = mode or self.decode_mode
        if target_mode not in self.VALID_DECODE_MODES:
            raise ValueError(f"mode must be one of {self.VALID_DECODE_MODES}, got {target_mode!r}")
        if self.encoding == "ieee_float64" and target_mode != "hard":
            raise ValueError("encoding='ieee_float64' only supports decode_mode='hard'")
        with torch.no_grad():
            for group in self.param_groups:
                for p in group["params"]:
                    p.data.copy_(self._decode_param(p, target_mode))

    @contextmanager
    def use_decoded_weights(self, mode: str) -> Iterator[None]:
        """Temporarily swap model parameters to hard or soft decoded weights."""
        if mode not in self.VALID_DECODE_MODES:
            raise ValueError(f"mode must be one of {self.VALID_DECODE_MODES}, got {mode!r}")
        if self.encoding == "ieee_float64" and mode != "hard":
            raise ValueError("encoding='ieee_float64' only supports decode_mode='hard'")
        prev_capture = self._capture_enabled
        self._capture_enabled = False
        saved: list[tuple[nn.Parameter, Tensor]] = []
        with torch.no_grad():
            for group in self.param_groups:
                for p in group["params"]:
                    saved.append((p, p.data.clone()))
                    p.data.copy_(self._decode_param(p, mode))
        try:
            yield
        finally:
            with torch.no_grad():
                for p, orig in saved:
                    p.data.copy_(orig)
            self._capture_enabled = prev_capture

    def get_integer_weights(self) -> dict[str, Tensor]:
        """Return exact integer-decoded weights (int64) keyed by parameter name."""
        result: dict[str, Tensor] = {}
        with torch.no_grad():
            for name, layer in zip(self._layer_names, self.layers, strict=True):
                for suffix, p in (("weight", layer.weight), ("bias", layer.bias)):
                    if p is None:
                        continue
                    bits = self.state[p]["gray_bits"]
                    if self.encoding == "ieee_float64":
                        q = float64_to_ordered_int64(decode_hard_ieee_float64_gray(bits))
                    elif self.encoding == "binary":
                        q = decode_hard_binary_int(bits)
                    else:
                        q = decode_hard_gray_int(bits)
                    result[f"{name}.{suffix}"] = q.cpu()
        return result

    def _compute_local_error(self, idx: int, class_error: Tensor, z_out: Tensor) -> Tensor:
        if idx == len(self.layers) - 1:
            return class_error

        table = self._routing_tables[idx]
        assert table is not None
        if self.routing == "group":
            key = (idx, class_error.device, torch.long)
            table_dev = self._routing_dev_cache.get(key)
            if table_dev is None:
                table_dev = table.to(device=class_error.device)
                self._routing_dev_cache[key] = table_dev
            e_l = class_error[:, table_dev]
        else:
            key = (idx, class_error.device, class_error.dtype)
            table_dev = self._routing_dev_cache.get(key)
            if table_dev is None:
                table_dev = table.to(device=class_error.device, dtype=class_error.dtype)
                self._routing_dev_cache[key] = table_dev
            e_l = class_error @ table_dev

        if self.gate == "leaky_relu":
            gamma = torch.where(
                z_out > 0.0,
                1.0,
                self.leaky_slope,
            )
            return e_l * gamma
        if self.gate == "relu":
            return e_l * (z_out > 0.0).to(z_out.dtype)
        return e_l

    def _gray_prefix_parity_fast(self, bits: Tensor) -> Tensor:
        if self.n_bits <= 64 and bits.dtype in (torch.float32, torch.float64):
            g_hard = (bits > 0.5).to(bits.dtype)
            z = 1.0 - 2.0 * g_hard
            c = torch.cumprod(z, dim=-1)
            if self.n_bits == 1:
                return torch.ones_like(bits)
            return F.pad(c[..., :-1], (1, 0), value=1.0)
        return gray_prefix_parity(bits)

    def _effective_max_int_step(self) -> float | None:
        cap = self.max_int_step
        if self.max_w_step_frac is not None:
            w_cap_x = self.max_w_step_frac * (2.0 ** (self.n_bits - 1))
            cap = w_cap_x if cap is None else min(cap, w_cap_x)
        return cap

    def _update_ieee_float64_bits(self, param: nn.Parameter, grad: Tensor, lr: float) -> None:
        st = self.state[param]
        bits: Tensor = st["gray_bits"]
        w_cur = param.data

        delta_w = lr * grad
        if self.max_w_step_frac is not None:
            cap_w = self.max_w_step_frac * float(st["w_max"])
            delta_w = delta_w.clamp(-cap_w, cap_w)

        w_tgt = w_cur + delta_w
        s_cur = float64_to_ordered_int64(w_cur)
        s_tgt = float64_to_ordered_int64(w_tgt)
        changed_mask = s_tgt != s_cur

        if changed_mask.any():
            bits[changed_mask] = encode_ieee_float64_gray(w_tgt[changed_mask])

        sub_mask = (~changed_mask) & (delta_w != 0.0)
        if sub_mask.any():
            w_sub = w_cur[sub_mask]
            dw_sub = delta_w[sub_mask]
            direction = torch.where(
                dw_sub >= 0.0,
                torch.full_like(w_sub, float("inf")),
                torch.full_like(w_sub, float("-inf")),
            )
            ulp = (torch.nextafter(w_sub, direction) - w_sub).abs().clamp_min(5e-324)
            delta_ulp = (dw_sub / ulp).clamp(-0.9, 0.9)
            rates = self._get_rates(bits.device, bits.dtype)
            parity = self._gray_prefix_parity_fast(bits[sub_mask])
            bits[sub_mask] = (bits[sub_mask] + delta_ulp.unsqueeze(-1) * rates * parity).clamp(
                0.0, 1.0
            )

        param.data.copy_(decode_hard_ieee_float64_gray(bits))

    def _update_reflect_bits(
        self, param: nn.Parameter, grad: Tensor, lr: float, decode_mode: str
    ) -> None:
        st = self.state[param]
        bits: Tensor = st["gray_bits"]
        w_max = float(st["w_max"])

        delta_w = lr * grad
        if self.max_w_step_frac is not None:
            cap_w = self.max_w_step_frac * w_max
            delta_w = delta_w.clamp(-cap_w, cap_w)

        delta_p0 = delta_w / (2.0 * w_max)
        p0_old = bits[..., 0]
        p0_raw = p0_old + delta_p0
        hit_high = p0_raw >= 1.0
        hit_low = p0_raw <= 0.0

        # Preserve full float64 precision of delta_p0 away from saturation boundaries.
        delta_p0_eff = torch.where(
            hit_high,
            1.0 - p0_old,
            torch.where(hit_low, -p0_old, delta_p0),
        )

        if self.n_bits > 1:
            sign = self._gray_prefix_parity_fast(bits)
            phi = 1.0 - sign[..., 1:] * (1.0 - bits[..., 1:])
            pow2_k = self._get_reflect_powers(bits.device, bits.dtype)
            dphi_mod2 = torch.remainder(delta_p0_eff.unsqueeze(-1) * pow2_k, 2.0)
            phi_new = torch.remainder(phi + dphi_mod2, 2.0)
            low_new = (1.0 - torch.abs(phi_new - 1.0)).clamp(0.0, 1.0)
            low_new = torch.where((hit_high | hit_low).unsqueeze(-1), 0.0, low_new)
            bits[..., 1:] = low_new

        bits[..., 0] = p0_raw.clamp(0.0, 1.0)
        param.data.copy_(self._decode_param(param, decode_mode))

    def _update_param_bits(
        self, param: nn.Parameter, grad: Tensor, lr: float, decode_mode: str
    ) -> None:
        if self.encoding == "ieee_float64":
            self._update_ieee_float64_bits(param, grad, lr=lr)
            return

        if self._resolved_update_mode == "reflect":
            self._update_reflect_bits(param, grad, lr=lr, decode_mode=decode_mode)
            return

        st = self.state[param]
        bits: Tensor = st["gray_bits"]
        scale: float = st["scale"]

        delta_x = (lr / scale) * grad
        cap = self._effective_max_int_step()
        if cap is not None:
            delta_x = delta_x.clamp(-cap, cap)

        rates = self._get_rates(bits.device, bits.dtype)
        step_tensor = delta_x.unsqueeze(-1) * rates
        if self.encoding == "gray":
            step_tensor = step_tensor * self._gray_prefix_parity_fast(bits)

        bits.add_(step_tensor).clamp_(0.0, 1.0)
        param.data.copy_(self._decode_param(param, decode_mode))

    def _update_layer(self, idx: int, class_error: Tensor, lr: float, weight_decay: float) -> None:
        layer = self.layers[idx]
        if layer not in self._cache:
            raise RuntimeError(
                f"Layer {self._layer_names[idx]} missing from forward cache; "
                "ensure model.train() and run forward before optimizer.step()."
            )
        x_in, z_out = self._cache[layer]
        e_gated = self._compute_local_error(idx, class_error, z_out)

        batch_size = float(x_in.shape[0])
        grad_w = (e_gated.transpose(0, 1) @ x_in) / batch_size
        if weight_decay > 0.0:
            grad_w = grad_w - weight_decay * layer.weight.data
        self._update_param_bits(layer.weight, grad_w, lr=lr, decode_mode=self.decode_mode)

        if layer.bias is not None:
            grad_b = e_gated.mean(dim=0)
            self._update_param_bits(layer.bias, grad_b, lr=lr, decode_mode=self.decode_mode)

    @torch.no_grad()
    def step(
        self,
        closure=None,
        *,
        logits: Tensor | None = None,
        target: Tensor | None = None,
        reverse_layer_order: bool = False,
    ) -> float | None:
        """Perform one BP-free, layer-parallel AP update step."""
        loss: float | None = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        if target is None:
            raise ValueError("target must be provided to GrayAPOptimizer.step(target=...)")

        if logits is None:
            last_layer = self.layers[-1]
            if last_layer not in self._cache:
                raise RuntimeError("No cached forward pass found; run model(x) before step().")
            logits = self._cache[last_layer][1]

        num_classes = logits.shape[-1]
        probs = F.softmax(logits / self.tau, dim=-1)
        target_oh = F.one_hot(target.to(logits.device), num_classes=num_classes).to(logits.dtype)
        class_error = (target_oh - probs) / self.tau

        lr = float(self.param_groups[0]["lr"])
        weight_decay = float(self.param_groups[0]["weight_decay"])

        order = range(len(self.layers) - 1, -1, -1) if reverse_layer_order else range(len(self.layers))
        for idx in order:
            self._update_layer(idx, class_error, lr=lr, weight_decay=weight_decay)

        self._cache.clear()
        return loss

    def remove_hooks(self) -> None:
        """Detach forward hooks registered on the model."""
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()
