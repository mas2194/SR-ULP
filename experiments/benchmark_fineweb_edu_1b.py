"""1B-Parameter LLM Pretraining Investigation on HuggingFaceFW/fineweb-edu with SR-ULP.

Investigates feasibility, convergence, and performance of Zero-State In-Place
Ordered-ULP Stochastic Rounding (SR-ULP) on a 1.012B-parameter GPTNeoXForCausalLM
(Pythia-1B: L=16, H=2048, heads=8, FFN=8192, V=50,304) using shard-disjoint
streaming Parquet HTTP-Range subsets of ``HuggingFaceFW/fineweb-edu`` (sample-10BT).

Suites:
  1. feasibility  - Subprocess-isolated 1B memory breakdown, OOM wall, seq-len sweep
                    (T=128..2048), throughput/energy, and Chinchilla 20B projections.
  2. head_to_head - Controlled 1B pretraining on FineWeb-Edu comparing SR-ULP FP8
                    variants against BP+AdamW (FP16), Adafactor (FP16), and LOMO.
  3. long_horizon - Extended 1B pretraining (1M+ tokens), power-law curve fitting,
                    1B layerwise gradient alignment vs exact BP, and row_e8m0 dynamics.
  4. scaling_law  - Model-size scaling (70M -> 160M -> 410M -> 1.01B) on FineWeb-Edu.
  5. ablations    - 1B width-scaling/init ablation and zero-state batch-size sweep.

Usage:
  uv run python experiments/benchmark_fineweb_edu_1b.py --profile quick
  uv run python experiments/benchmark_fineweb_edu_1b.py --profile standard
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import http.client
import io
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any
import urllib.parse
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, GPTNeoXConfig, GPTNeoXForCausalLM

from gray_ap import (
    AppleSiliconEnergyProfiler,
    FP8Embedding,
    FP8Linear,
    IntraStepMPSPeakHook,
    PrecisionSpec,
    SRULPOptimizer,
    ShadowApolloStateTracker,
    StepLatencyTracker,
    capture_experiment_manifest,
    compute_flops_and_hw_metrics,
    convert_to_fp8,
    measure_inference_memory,
    measure_strict_memory_breakdown,
    probe_apollo_update_alignment,
    query_gpu_utilization_and_thermal,
    resolve_kernel_backend,
)
from gray_ap.apollo_core import (
    apollo_lowrank_scale_from_projected,
    apollo_lowrank_update,
    apollo_proj_spec,
    apollo_regular_adamw_update,
    is_apollo_lowrank_2d,
    round_f32_to_bf16_sr,
)
from gray_ap.float_ap import _compute_row_e8m0_shifts, _is_gpt_neox_causal_lm
from gray_ap.telemetry import _restore_ap_optimizer_state, _snapshot_ap_optimizer_state
from experiments.baselines_zoo import (
    All2DRankScaledOptimizer,
    ApolloAll2DOptimizer,
    ApolloMiniOptimizer,
    ApolloOptimizer,
    Blockwise8BitAdamW,
    ECOTrainer,
    FactoredAdafactor,
    LOMOAdamWFP32MomentsTrainer,
    LOMOTrainer,
    PureApolloOptimizer,
    WideExpAdamW,
    enable_activation_checkpointing,
)
from experiments.benchmark_beyond_mnist import SavedActivationCounter


FINEWEB_TRAIN_URL = (
    "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/main/"
    "sample/10BT/000_00000.parquet"
)
FINEWEB_VAL_URL = (
    "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/main/"
    "sample/10BT/001_00000.parquet"
)
FINEWEB_API_LIST = (
    "https://datasets-server.huggingface.co/parquet?"
    "dataset=HuggingFaceFW/fineweb-edu&config=sample-10BT"
)

PYTHIA_CONFIGS: dict[str, dict[str, Any]] = {
    "pythia-70m": {
        "hidden_size": 512,
        "num_hidden_layers": 6,
        "num_attention_heads": 8,
        "intermediate_size": 2048,
    },
    "pythia-160m": {
        "hidden_size": 768,
        "num_hidden_layers": 12,
        "num_attention_heads": 12,
        "intermediate_size": 3072,
    },
    "pythia-410m": {
        "hidden_size": 1024,
        "num_hidden_layers": 24,
        "num_attention_heads": 16,
        "intermediate_size": 4096,
    },
    "pythia-1b": {
        "hidden_size": 2048,
        "num_hidden_layers": 16,
        "num_attention_heads": 8,
        "intermediate_size": 8192,
    },
}

VOCAB_SIZE = 50304


def _sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def _release(device: torch.device) -> None:
    gc.collect()
    if device.type == "mps":
        torch.mps.synchronize()
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _device_alloc_bytes(device: torch.device) -> tuple[int, int]:
    if device.type == "mps":
        return int(torch.mps.current_allocated_memory()), int(torch.mps.driver_allocated_memory())
    if device.type == "cuda":
        return int(torch.cuda.memory_allocated(device)), int(torch.cuda.memory_reserved(device))
    return 0, 0


# =============================================================================
# Shard-Disjoint FineWeb-Edu HTTP-Range Parquet Streaming Loader
# =============================================================================


class HttpRangeFile(io.RawIOBase):
    """Seekable read-only HTTP Range file for streaming Parquet columns without full download."""

    def __init__(self, url: str, timeout: float = 30.0) -> None:
        super().__init__()
        self.orig_url = url
        self.timeout = float(timeout)
        self._pos = 0
        self._resolved_url, self._size = self._probe_url(url)
        self._parsed = urllib.parse.urlparse(self._resolved_url)
        self._conn: http.client.HTTPConnection | None = None

    def _probe_url(self, url: str) -> tuple[str, int]:
        req = urllib.request.Request(
            url, headers={"Range": "bytes=0-0", "User-Agent": "sr-ulp-fineweb-probe/1.0"}
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            resolved = resp.geturl()
            cr = resp.headers.get("Content-Range", "")
            cl = resp.headers.get("Content-Length", "")
            resp.read(1)
            if "/" in cr:
                total = int(cr.split("/")[-1])
                return resolved, total
            if cl:
                return resolved, int(cl)
        raise RuntimeError(f"Could not determine content length for {url}")

    def _ensure_conn(self) -> http.client.HTTPConnection:
        if self._conn is None:
            if self._parsed.scheme == "https":
                self._conn = http.client.HTTPSConnection(
                    self._parsed.netloc, timeout=self.timeout
                )
            else:
                self._conn = http.client.HTTPConnection(
                    self._parsed.netloc, timeout=self.timeout
                )
        return self._conn

    def _reset_conn(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            new_pos = int(offset)
        elif whence == io.SEEK_CUR:
            new_pos = self._pos + int(offset)
        elif whence == io.SEEK_END:
            new_pos = self._size + int(offset)
        else:
            raise ValueError(f"Unsupported whence={whence}")
        self._pos = max(0, min(self._size, new_pos))
        return self._pos

    def read(self, size: int = -1) -> bytes:
        if self._pos >= self._size:
            return b""
        n_req = (self._size - self._pos) if (size is None or size < 0) else int(size)
        if n_req <= 0:
            return b""
        end = min(self._size - 1, self._pos + n_req - 1)
        path = self._parsed.path + (f"?{self._parsed.query}" if self._parsed.query else "")
        headers = {
            "Range": f"bytes={self._pos}-{end}",
            "User-Agent": "sr-ulp-fineweb-probe/1.0",
            "Connection": "keep-alive",
        }
        last_exc: Exception | None = None
        for attempt in range(4):
            try:
                conn = self._ensure_conn()
                conn.request("GET", path, headers=headers)
                resp = conn.getresponse()
                data = resp.read()
                if resp.status not in (200, 206):
                    raise RuntimeError(f"HTTP {resp.status} reading {self._pos}-{end}")
                if resp.status == 200 and len(data) > (end - self._pos + 1):
                    data = data[self._pos : end + 1]
                self._pos += len(data)
                return data
            except Exception as exc:
                last_exc = exc
                self._reset_conn()
                if attempt == 1:
                    try:
                        self._resolved_url, self._size = self._probe_url(self.orig_url)
                        self._parsed = urllib.parse.urlparse(self._resolved_url)
                    except Exception:
                        pass
                time.sleep(0.3 * (attempt + 1))
        raise RuntimeError(f"Failed HTTP range read after retries: {last_exc}")

    def readinto(self, b: bytearray | memoryview) -> int:
        data = self.read(len(b))
        n = len(data)
        b[:n] = data
        return n

    def close(self) -> None:
        self._reset_conn()
        super().close()


def _resolve_fineweb_shard_urls() -> tuple[str, str]:
    try:
        req = urllib.request.Request(
            FINEWEB_TRAIN_URL,
            headers={"Range": "bytes=0-0", "User-Agent": "sr-ulp-fineweb-probe/1.0"},
        )
        with urllib.request.urlopen(req, timeout=15) as r:
            if r.status in (200, 206):
                return FINEWEB_TRAIN_URL, FINEWEB_VAL_URL
    except Exception:
        pass
    req_api = urllib.request.Request(
        FINEWEB_API_LIST, headers={"User-Agent": "sr-ulp-fineweb-probe/1.0"}
    )
    with urllib.request.urlopen(req_api, timeout=15) as r:
        pfiles = json.loads(r.read().decode()).get("parquet_files", [])
    if len(pfiles) < 2:
        raise RuntimeError("FineWeb-Edu parquet API returned fewer than 2 shards")
    return str(pfiles[0]["url"]), str(pfiles[1]["url"])


def _stream_tokenize_parquet_shard(
    url: str,
    tokenizer: Any,
    *,
    need_tokens: int,
    skip_docs: int = 0,
    batch_rows: int = 512,
) -> tuple[torch.Tensor, int, int]:
    """Stream text column from a remote FineWeb-Edu Parquet shard until ``need_tokens`` reached."""
    eos_id = int(tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0)
    rf = HttpRangeFile(url, timeout=30.0)
    pf = pq.ParquetFile(pa.PythonFile(rf, mode="r"))
    tokens: list[int] = []
    docs_seen = 0
    docs_used = 0
    try:
        for batch in pf.iter_batches(batch_size=batch_rows, columns=["text"]):
            texts = batch.column(0).to_pylist()
            if docs_seen + len(texts) <= skip_docs:
                docs_seen += len(texts)
                continue
            start_idx = max(0, skip_docs - docs_seen)
            docs_seen += len(texts)
            slice_texts = [t for t in texts[start_idx:] if isinstance(t, str) and t.strip()]
            if not slice_texts:
                continue
            enc = tokenizer(slice_texts, add_special_tokens=False, truncation=False)
            for ids in enc["input_ids"]:
                tokens.extend(ids)
                tokens.append(eos_id)
                docs_used += 1
                if len(tokens) >= need_tokens:
                    arr = torch.tensor(tokens[:need_tokens], dtype=torch.uint16)
                    return arr, docs_used, docs_seen
    finally:
        rf.close()
    raise RuntimeError(
        f"Shard {url} ended with only {len(tokens)} tokens (needed {need_tokens})"
    )


def load_fineweb_edu_tokens(
    data_dir: Path,
    *,
    profile: str,
) -> dict[str, Any]:
    """Load or stream-cache shard-disjoint FineWeb-Edu tokens (uint16)."""
    cache_dir = data_dir / "fineweb_edu"
    cache_dir.mkdir(parents=True, exist_ok=True)
    tok_counts = {
        "quick": (524_288, 32_768, 32_768),
        "standard": (2_097_152, 32_768, 32_768),
        "long": (10_485_760, 262_144, 262_144),
    }[profile]
    n_tr_tok, n_va_tok, n_te_tok = tok_counts
    cache_path = cache_dir / f"fineweb_edu_10bt_{profile}.pt"
    if cache_path.exists():
        d = torch.load(cache_path, weights_only=True)
        return d

    print(
        f"Streaming FineWeb-Edu (sample-10BT) tokens for profile={profile!r} "
        f"(train={n_tr_tok:,}, val={n_va_tok:,}, test={n_te_tok:,})..."
    )
    tokenizer = AutoTokenizer.from_pretrained("EleutherAI/pythia-14m")
    tr_url, va_url = _resolve_fineweb_shard_urls()
    t0 = time.perf_counter()
    tr_ids, tr_docs, _ = _stream_tokenize_parquet_shard(
        tr_url, tokenizer, need_tokens=n_tr_tok + 4096, skip_docs=0
    )
    va_ids, va_docs, va_cursor = _stream_tokenize_parquet_shard(
        va_url, tokenizer, need_tokens=n_va_tok + 4096, skip_docs=0
    )
    te_ids, te_docs, _ = _stream_tokenize_parquet_shard(
        va_url, tokenizer, need_tokens=n_te_tok + 4096, skip_docs=va_cursor + 16
    )
    tr_ids = tr_ids[:n_tr_tok].contiguous()
    va_ids = va_ids[:n_va_tok].contiguous()
    te_ids = te_ids[:n_te_tok].contiguous()
    sha_tr = hashlib.sha256(tr_ids.numpy().tobytes()).hexdigest()[:16]
    sha_va = hashlib.sha256(va_ids.numpy().tobytes()).hexdigest()[:16]
    sha_te = hashlib.sha256(te_ids.numpy().tobytes()).hexdigest()[:16]

    payload: dict[str, Any] = {
        "train": tr_ids,
        "val": va_ids,
        "test": te_ids,
        "meta": {
            "dataset": "HuggingFaceFW/fineweb-edu",
            "subset": "sample/10BT",
            "train_shard": "000_00000.parquet",
            "val_test_shard": "001_00000.parquet",
            "tokenizer": "EleutherAI/pythia-14m",
            "vocab_size": VOCAB_SIZE,
            "train_tokens": int(tr_ids.numel()),
            "val_tokens": int(va_ids.numel()),
            "test_tokens": int(te_ids.numel()),
            "train_docs": tr_docs,
            "val_docs": va_docs,
            "test_docs": te_docs,
            "train_sha256": sha_tr,
            "val_sha256": sha_va,
            "test_sha256": sha_te,
            "stream_sec": round(time.perf_counter() - t0, 2),
        },
    }
    torch.save(payload, cache_path)
    print(f"  Cached FineWeb-Edu tokens to {cache_path} in {payload['meta']['stream_sec']}s")
    return payload


def make_seq_batch(
    tokens_u16: torch.Tensor,
    step_idx: int,
    batch_size: int,
    seq_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministically slice a contiguous ``(B, T)`` LM batch from 1D token stream."""
    stride = batch_size * seq_len
    n_tot = int(tokens_u16.numel())
    max_start = max(1, n_tot - (seq_len + 1))
    starts = [(step_idx * stride + b * seq_len) % max_start for b in range(batch_size)]
    arr = torch.stack([tokens_u16[s : s + seq_len + 1].long() for s in starts], dim=0).to(device)
    return arr[:, :-1].contiguous(), arr[:, 1:].contiguous()


def make_eval_sequences(
    tokens_u16: torch.Tensor,
    seq_len: int,
    max_tokens: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert 1D token stream into non-overlapping ``(N, T)`` evaluation sequences on CPU."""
    use = tokens_u16[:max_tokens] if max_tokens is not None else tokens_u16
    n_seqs = max(1, (int(use.numel()) - 1) // seq_len)
    usable = use[: n_seqs * seq_len + 1].long()
    x = usable[:-1].view(n_seqs, seq_len).contiguous()
    y = usable[1:].view(n_seqs, seq_len).contiguous()
    return x, y


# =============================================================================
# Matched-Init Streaming GPTNeoX Builder (FP16 & Direct 1-Byte FP8)
# =============================================================================


def _module_init_std(full_name: str, hidden_size: int, num_layers: int, init_mode: str) -> float:
    if init_mode == "std002":
        return 0.02
    if full_name.endswith("attention.dense") or full_name.endswith("mlp.dense_4h_to_h"):
        return 2.0 / (float(max(num_layers, 1)) * math.sqrt(float(hidden_size)))
    return math.sqrt(2.0 / (5.0 * float(hidden_size)))


def build_pythia_fineweb_model(
    scale_name: str,
    *,
    precision: str,
    device: torch.device,
    seed: int = 0,
    init_mode: str = "wang",
    weight_scale_mode: str = "row_e8m0",
    scale_mult: float = 2.8,
    keep_head_fp16: bool = False,
) -> GPTNeoXForCausalLM:
    """Build GPTNeoX (up to 1.012B) from meta device with matched deterministic layerwise init.

    Ensures FP16/FP32 and direct-to-FP8 models start from identical underlying continuous weights
    while never allocating >1 layer of FP16 temporary memory during 1B FP8 construction.
    """
    sp = PYTHIA_CONFIGS[scale_name]
    h_dim = int(sp["hidden_size"])
    n_lay = int(sp["num_hidden_layers"])
    n_hd = int(sp["num_attention_heads"])
    ffn_dim = int(sp["intermediate_size"])

    cfg = GPTNeoXConfig(
        vocab_size=VOCAB_SIZE,
        hidden_size=h_dim,
        num_hidden_layers=n_lay,
        num_attention_heads=n_hd,
        intermediate_size=ffn_dim,
        hidden_act="gelu",
        rotary_pct=0.25,
        max_position_embeddings=2048,
        tie_word_embeddings=False,
        use_parallel_residual=True,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        attn_implementation="sdpa",
    )
    with torch.device("meta"):
        model = GPTNeoXForCausalLM(cfg)

    is_fp8 = precision == "fp8"
    target_dt = torch.float32 if precision == "fp32" else torch.float16
    gen_dev = device.type if device.type in ("mps", "cuda") else "cpu"
    fp8_dtype = getattr(torch, "float8_e4m3fn", None)

    def _mat_rec(parent: nn.Module, prefix: str) -> None:
        for cname, child in list(parent.named_children()):
            full_name = f"{prefix}.{cname}" if prefix else cname
            m_seed = (
                int(seed) * 1000003 + int.from_bytes(hashlib.blake2b(full_name.encode(), digest_size=4).digest(), "little")
            ) & 0x7FFFFFFF
            gen = torch.Generator(device=gen_dev).manual_seed(m_seed)
            std = _module_init_std(full_name, h_dim, n_lay, init_mode)

            if isinstance(child, nn.Linear):
                has_bias = child.bias is not None
                use_fp8_lin = is_fp8 and not (keep_head_fp16 and full_name in ("lm_head", "embed_out"))
                if use_fp8_lin:
                    assert fp8_dtype is not None
                    fp8_l = FP8Linear(
                        1,
                        1,
                        bias=has_bias,
                        device=device,
                        scale_mult=scale_mult,
                        bias_w_max=2.0,
                        weight_scale_mode=weight_scale_mode,
                    )
                    with torch.no_grad():
                        w_f16 = torch.empty(
                            (child.out_features, child.in_features),
                            device=device,
                            dtype=torch.float16,
                        ).normal_(mean=0.0, std=std, generator=gen)
                        w_f32 = w_f16.float()
                        del w_f16
                        w_max = max(
                            float(scale_mult) / math.sqrt(max(child.in_features, 1)),
                            2.5 * float(w_f32.abs().max().item()),
                        )
                        w_scale = float(w_max) / 448.0
                        if weight_scale_mode == "row_e8m0":
                            rs = _compute_row_e8m0_shifts(w_f32, w_scale).to(device=device, dtype=torch.int8)
                            row_sc = (w_scale * torch.exp2(rs.float())).unsqueeze(1)
                            w_fp8 = (w_f32 / row_sc).clamp(-448.0, 448.0).to(fp8_dtype)
                        else:
                            rs = None
                            w_fp8 = (w_f32 / w_scale).clamp(-448.0, 448.0).to(fp8_dtype)
                        del w_f32
                        fp8_l.in_features = int(child.in_features)
                        fp8_l.out_features = int(child.out_features)
                        fp8_l.w_max = float(w_max)
                        fp8_l.w_scale = float(w_scale)
                        fp8_l.w_row_shift = rs
                        fp8_l.weight = nn.Parameter(w_fp8, requires_grad=False)
                        if has_bias:
                            fp8_l.b_max = 2.0
                            fp8_l.b_scale = 2.0 / 448.0
                            fp8_l.bias = nn.Parameter(
                                torch.zeros(child.out_features, device=device, dtype=fp8_dtype),
                                requires_grad=False,
                            )
                    setattr(parent, cname, fp8_l)
                else:
                    lin = child.to_empty(device=device).to(dtype=target_dt)
                    with torch.no_grad():
                        if target_dt == torch.float16:
                            lin.weight.normal_(mean=0.0, std=std, generator=gen)
                        else:
                            w_f16 = torch.empty_like(lin.weight, dtype=torch.float16).normal_(
                                mean=0.0, std=std, generator=gen
                            )
                            lin.weight.copy_(w_f16.to(target_dt))
                            del w_f16
                        if lin.bias is not None:
                            lin.bias.zero_()
                    setattr(parent, cname, lin)
            elif isinstance(child, nn.Embedding):
                if is_fp8:
                    assert fp8_dtype is not None
                    fp8_e = FP8Embedding(
                        1,
                        1,
                        device=device,
                        scale_mult=scale_mult,
                        weight_scale_mode=weight_scale_mode,
                        compute_dtype=torch.float16,
                    )
                    with torch.no_grad():
                        w_f16 = torch.empty(
                            (child.num_embeddings, child.embedding_dim),
                            device=device,
                            dtype=torch.float16,
                        ).normal_(mean=0.0, std=std, generator=gen)
                        w_f32 = w_f16.float()
                        del w_f16
                        w_max = max(
                            float(scale_mult) / math.sqrt(max(child.embedding_dim, 1)),
                            2.5 * max(float(w_f32.abs().max().item()), 0.08),
                        )
                        w_scale = float(w_max) / 448.0
                        if weight_scale_mode == "row_e8m0":
                            rs = _compute_row_e8m0_shifts(w_f32, w_scale).to(device=device, dtype=torch.int8)
                            row_sc = (w_scale * torch.exp2(rs.float())).unsqueeze(1)
                            w_fp8 = (w_f32 / row_sc).clamp(-448.0, 448.0).to(fp8_dtype)
                        else:
                            rs = None
                            w_fp8 = (w_f32 / w_scale).clamp(-448.0, 448.0).to(fp8_dtype)
                        del w_f32
                        fp8_e.num_embeddings = int(child.num_embeddings)
                        fp8_e.embedding_dim = int(child.embedding_dim)
                        fp8_e.w_max = float(w_max)
                        fp8_e.w_scale = float(w_scale)
                        fp8_e.w_row_shift = rs
                        fp8_e.weight = nn.Parameter(w_fp8, requires_grad=False)
                    setattr(parent, cname, fp8_e)
                else:
                    emb = child.to_empty(device=device).to(dtype=target_dt)
                    with torch.no_grad():
                        if target_dt == torch.float16:
                            emb.weight.normal_(mean=0.0, std=std, generator=gen)
                        else:
                            w_f16 = torch.empty_like(emb.weight, dtype=torch.float16).normal_(
                                mean=0.0, std=std, generator=gen
                            )
                            emb.weight.copy_(w_f16.to(target_dt))
                            del w_f16
                    setattr(parent, cname, emb)
            elif isinstance(child, nn.LayerNorm):
                ln = nn.LayerNorm(
                    child.normalized_shape,
                    eps=child.eps,
                    elementwise_affine=child.elementwise_affine,
                    device=device,
                    dtype=target_dt,
                )
                setattr(parent, cname, ln)
            elif len(list(child.children())) == 0:
                child.to_empty(device=device)
                if hasattr(child, "inv_freq"):
                    rot_dim = int((h_dim // n_hd) * 0.25)
                    inv_freq = 1.0 / (
                        10000.0
                        ** (torch.arange(0, rot_dim, 2, device=device, dtype=torch.float32) / rot_dim)
                    )
                    child.register_buffer("inv_freq", inv_freq, persistent=False)
            else:
                _mat_rec(child, full_name)

    _mat_rec(model, "")
    return model


@torch.no_grad()
def evaluate_lm_split(
    model: nn.Module,
    x_cpu: torch.Tensor,
    y_cpu: torch.Tensor,
    device: torch.device,
    *,
    batch_size: int = 4,
    max_seqs: int | None = None,
) -> tuple[float, float, float]:
    """Evaluate cross-entropy loss, perplexity, and top-1 accuracy on CPU sequence tensors."""
    was_train = model.training
    model.eval()
    n_use = min(int(x_cpu.shape[0]), max_seqs) if max_seqs is not None else int(x_cpu.shape[0])
    loss_sum = 0.0
    correct = 0
    count = 0
    for s in range(0, n_use, batch_size):
        xb = x_cpu[s : s + batch_size].to(device)
        yb = y_cpu[s : s + batch_size].to(device)
        logits = model(xb, use_cache=False).logits.float()
        loss_sum += float(
            F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), yb.reshape(-1), reduction="sum").item()
        )
        correct += int((logits.argmax(dim=-1) == yb).sum().item())
        count += int(yb.numel())
        del xb, yb, logits
    if was_train:
        model.train()
    mean_loss = loss_sum / max(count, 1)
    if not math.isfinite(mean_loss):
        return float("nan"), float("nan"), 0.0
    ppl = math.exp(min(mean_loss, 20.0))
    acc = 100.0 * correct / max(count, 1)
    return mean_loss, ppl, acc


# =============================================================================
# Unified Method Builder for 1B FineWeb-Edu Experiments
# =============================================================================


class FineWebMethodHandle:
    """Unified training/telemetry wrapper for 1B SR-ULP variants and BP/low-memory baselines."""

    def __init__(
        self,
        method_id: str,
        model: nn.Module,
        device: torch.device,
        lr: float,
    ) -> None:
        self.method_id = method_id
        self.model = model
        self.device = device
        self.lr = float(lr)
        self.kind = "bp"
        self.compute_dtype = torch.float16
        self.prec_spec = PrecisionSpec("fp16", "fp16", "fp16/fp32", "fp16", "fp16", "none")
        self.opt_bp: torch.optim.Optimizer | None = None
        self.opt_ap: SRULPOptimizer | None = None
        self.lomo: LOMOTrainer | None = None
        self.eco: ECOTrainer | None = None
        self.fp32mom_adamw: LOMOAdamWFP32MomentsTrainer | None = None
        self.ckpt_restorers: list[Any] = []
        self.extra_opt_bytes_override: int | None = None
        self.extra_grad_bytes_override: int | None = None
        self.is_ckpt = False
        self.is_streaming = False
        self.pre_build_alloc_bytes = 0
        self.pre_build_driver_bytes = 0

    def set_lr(self, new_lr: float) -> None:
        if self.opt_ap is not None:
            self.opt_ap.param_groups[0]["lr"] = float(new_lr)
        elif self.opt_bp is not None:
            for g in self.opt_bp.param_groups:
                g["lr"] = float(new_lr)
        elif self.lomo is not None:
            self.lomo.lr = float(new_lr)
        elif self.eco is not None:
            self.eco.set_lr(float(new_lr))
        elif self.fp32mom_adamw is not None:
            self.fp32mom_adamw.set_lr(float(new_lr))

    def step_batch(
        self,
        xb: torch.Tensor,
        yb: torch.Tensor,
        peak_hook: IntraStepMPSPeakHook | None = None,
        *,
        grad_accum: int = 1,
    ) -> float:
        if self.opt_ap is not None:
            lg = self.opt_ap.forward_step(xb, yb)
            if peak_hook is not None:
                peak_hook.sample("after_ap")
            cached_loss_t = getattr(self.opt_ap, "_last_step_loss_t", None)
            if cached_loss_t is not None:
                lv = float(cached_loss_t.item())
                self.opt_ap._last_step_loss_t = None
            else:
                with torch.no_grad():
                    lv = float(
                        F.cross_entropy(lg.detach().reshape(-1, VOCAB_SIZE).float(), yb.reshape(-1)).item()
                    )
            del lg
            return lv
        if self.lomo is not None:
            lg = self.lomo.step_batch(xb, yb, VOCAB_SIZE)
            if peak_hook is not None:
                peak_hook.sample("after_lomo")
            with torch.no_grad():
                lv = float(F.cross_entropy(lg.reshape(-1, VOCAB_SIZE).float(), yb.reshape(-1)).item())
            del lg
            return lv
        if self.eco is not None:
            lg = self.eco.step_batch(xb, yb, VOCAB_SIZE)
            if peak_hook is not None:
                peak_hook.sample("after_eco")
            with torch.no_grad():
                lv = float(F.cross_entropy(lg.reshape(-1, VOCAB_SIZE).float(), yb.reshape(-1)).item())
            del lg
            return lv
        if self.fp32mom_adamw is not None:
            lg = self.fp32mom_adamw.step_batch(xb, yb, VOCAB_SIZE)
            if peak_hook is not None:
                peak_hook.sample("after_fp32mom")
            with torch.no_grad():
                lv = float(F.cross_entropy(lg.reshape(-1, VOCAB_SIZE).float(), yb.reshape(-1)).item())
            del lg
            return lv
        assert self.opt_bp is not None
        is_canonical_ap_bp = self.method_id in (
            "apollo_fp16",
            "apollo_all2d_fp16",
            "apollo_mini_fp16",
        )
        self.opt_bp.zero_grad(set_to_none=True)
        if grad_accum <= 1:
            lg = self.model(xb, use_cache=False).logits
            loss = F.cross_entropy(lg.reshape(-1, VOCAB_SIZE).float(), yb.reshape(-1))
            if peak_hook is not None:
                peak_hook.sample("after_fwd")
            lv = float(loss.item())
            del lg
            loss.backward()
            del loss
            if peak_hook is not None:
                peak_hook.sample("after_bwd")
            if not is_canonical_ap_bp:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.opt_bp.step()
            if peak_hook is not None:
                peak_hook.sample("after_opt")
            return lv

        # Gradient accumulation path (e.g., B=8 simulated via 2x B=4 microbatches)
        x_chunks = torch.chunk(xb, grad_accum, dim=0)
        y_chunks = torch.chunk(yb, grad_accum, dim=0)
        loss_sum = 0.0
        for xc, yc in zip(x_chunks, y_chunks, strict=True):
            lg = self.model(xc, use_cache=False).logits
            l_mb = F.cross_entropy(lg.reshape(-1, VOCAB_SIZE).float(), yc.reshape(-1)) / float(grad_accum)
            loss_sum += float(l_mb.item())
            del lg
            l_mb.backward()
            del l_mb
        if not is_canonical_ap_bp:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.opt_bp.step()
        return loss_sum

    def cleanup(self) -> None:
        if self.opt_ap is not None:
            self.opt_ap.remove_hooks()
            self.opt_ap.state.clear()
        if self.opt_bp is not None:
            self.opt_bp.state.clear()
        if self.lomo is not None:
            self.lomo.remove_hooks()
        if self.eco is not None:
            self.eco.remove_hooks()
        if self.fp32mom_adamw is not None:
            self.fp32mom_adamw.remove_hooks()
        for r in self.ckpt_restorers:
            r()
        self.ckpt_restorers.clear()
        self.opt_ap = None
        self.opt_bp = None
        self.lomo = None
        self.eco = None
        self.fp32mom_adamw = None
        self.model = None  # type: ignore[assignment]
        _release(self.device)


def build_fineweb_method(
    method_id: str,
    scale_name: str,
    *,
    lr: float,
    device: torch.device,
    seed: int = 0,
    total_steps: int = 200,
    init_mode: str = "wang",
    ortho_max_dim: int = 512,
    opt_overrides: dict[str, Any] | None = None,
) -> FineWebMethodHandle:
    """Build matched-init model + optimizer/trainer for any 1B SR-ULP or baseline configuration."""
    _release(device)
    pre_a, pre_d = _device_alloc_bytes(device)
    kb = resolve_kernel_backend("auto", device)
    kw = dict(opt_overrides or {})

    if "fp32" in method_id and "fp16" not in method_id:
        prec = "fp32"
    elif "fp16" in method_id:
        prec = "fp16"
    elif "fp8" in method_id:
        prec = "fp8"
    else:
        prec = "fp16"

    wsm = str(kw.get("weight_scale_mode", "row_e8m0" if prec == "fp8" else "static_tensor"))
    scale_mult = float(kw.pop("scale_mult", 2.8 if prec == "fp8" else 4.0))
    keep_head_fp16 = bool(kw.pop("keep_head_fp16", ("_qctrl" in method_id and prec == "fp8")))

    model = build_pythia_fineweb_model(
        scale_name,
        precision=prec,
        device=device,
        seed=seed,
        init_mode=init_mode,
        weight_scale_mode=wsm,
        scale_mult=scale_mult,
        keep_head_fp16=keep_head_fp16,
    )
    h = FineWebMethodHandle(method_id, model, device, lr)
    h.compute_dtype = torch.float32 if prec == "fp32" else torch.float16
    h.pre_build_alloc_bytes = pre_a
    h.pre_build_driver_bytes = pre_d

    if method_id.startswith("sr_ulp_"):
        h.kind = "ap"
        fb_mode = "local_jacobian"
        par_mode = "none"
        if "streaming" in method_id:
            par_mode = "streaming_block_local"
            h.is_streaming = True
        elif "skip_sdfa" in method_id:
            fb_mode = "skip_sdfa"
            kw.setdefault("train_layernorm", True)
            if "_recomp" in method_id:
                kw.setdefault("skip_recompute", True)
            for hk in (16, 8, 4, 2, 1):
                if f"_k{hk}" in method_id:
                    kw.setdefault("skip_hop_blocks", hk)
                    break
        elif "td_ndfa" in method_id:
            fb_mode = "td_ndfa"
            kw.setdefault("ndfa_rank", 64)
            kw.setdefault("td_lr", 2e-3)
            kw.setdefault("train_layernorm", True)
        elif "sdfa" in method_id:
            fb_mode = "stateless_sign_dfa"
            kw.setdefault("sdfa_subspace_dim", 512)

        use_fp8_act = (prec == "fp8") or ("act8" in method_id) or (kw.get("act_cache_mode") == "fp8")
        if (
            "4pillar" in method_id
            or "streaming" in method_id
            or "sdfa" in method_id
            or "td_ndfa" in method_id
        ):
            if prec == "fp8":
                kw.setdefault("weight_scale_mode", "row_e8m0")
                kw.setdefault("rescale_interval", 25)
            if use_fp8_act:
                kw.setdefault("act_cache_mode", "fp8")
                kw.setdefault("act_quant_mode", "sr_ulp")
                kw.setdefault(
                    "act_scale_mode",
                    "token_e8m0" if "act8" in method_id else "dynamic_pot",
                )
            kw.setdefault("gate_mode", "auto")
            kw.setdefault("gate_pack_mode", "bit2")
            kw.setdefault("dedup_act_cache", True)

        if "_ema" in method_id:
            kw.setdefault("channel_adapt_mode", "row_rms_ema")
        elif "_sketch_trust" in method_id or "_sketch_apollo" in method_id:
            kw.setdefault("channel_adapt_mode", "sketch_trust")
            is_mini_ap = "_mini" in method_id
            if is_mini_ap:
                kw.setdefault("apollo_mini", True)
            explicit_r = next(
                (rk for rk in (64, 32, 16, 8, 4) if f"_r{rk}" in method_id),
                None,
            )
            if explicit_r is not None:
                kw.setdefault("apollo_rank", explicit_r)
            elif is_mini_ap:
                kw.setdefault("apollo_rank", 4)
            else:
                kw.setdefault(
                    "apollo_rank",
                    32 if scale_name in ("pythia-410m", "pythia-1b") else 16,
                )
            kw.setdefault("train_layernorm", True)
            kw.setdefault("train_1d_adam", True)
            kw.setdefault("apollo_norm_limiter", False)
            kw.setdefault("apollo_scale_clamp_mode", "trust_abs")
            kw.setdefault("apollo_dim_scale", True)
            kw.setdefault("apollo_row_step_cap", True)
            kw.setdefault("weight_decay", 0.05)
        elif "_apollo_all2d" in method_id:
            kw.setdefault("channel_adapt_mode", "apollo_all2d")
            is_mini_ap = "_mini" in method_id
            explicit_r = next(
                (rk for rk in (64, 32, 16, 8, 4, 1) if f"_r{rk}" in method_id),
                None,
            )
            if explicit_r is not None:
                kw.setdefault("apollo_rank", explicit_r)
            elif is_mini_ap:
                kw.setdefault("apollo_rank", 1)
            else:
                kw.setdefault(
                    "apollo_rank",
                    32 if scale_name in ("pythia-410m", "pythia-1b") else 16,
                )
            kw.setdefault("apollo_scale", 128.0 if is_mini_ap else 1.0)
            kw.setdefault("apollo_scale_type", "tensor" if is_mini_ap else "channel")
            kw.setdefault("train_layernorm", True)
            kw.setdefault("train_1d_adam", True)
            kw.setdefault("weight_decay", 0.05)
        elif "_apollo" in method_id:
            kw.setdefault("channel_adapt_mode", "apollo")
            is_mini_ap = "_mini" in method_id
            explicit_r = next(
                (rk for rk in (64, 32, 16, 8, 4, 1) if f"_r{rk}" in method_id),
                None,
            )
            if explicit_r is not None:
                kw.setdefault("apollo_rank", explicit_r)
            elif is_mini_ap:
                kw.setdefault("apollo_rank", 1)
            else:
                kw.setdefault(
                    "apollo_rank",
                    32 if scale_name in ("pythia-410m", "pythia-1b") else 16,
                )
            kw.setdefault("apollo_scale", 128.0 if is_mini_ap else 1.0)
            kw.setdefault("apollo_scale_type", "tensor" if is_mini_ap else "channel")
            kw.setdefault("train_layernorm", True)
            kw.setdefault("train_1d_adam", True)
            kw.setdefault("weight_decay", 0.05)
        elif "_adamw" in method_id:
            kw.setdefault("channel_adapt_mode", "adamw")
            kw.setdefault("train_layernorm", True)
            kw.setdefault("train_1d_adam", True)
            kw.setdefault("weight_decay", 0.05)
        elif "_colrms" in method_id:
            kw.setdefault("channel_adapt_mode", "col_rms_zero")

        if "_bf16sr" in method_id:
            kw.setdefault("apollo_moment_dtype", "bfloat16_sr")
        elif "_bf16mom" in method_id:
            kw.setdefault("apollo_moment_dtype", "bfloat16")
        elif "_fp32mom" in method_id:
            kw.setdefault("apollo_moment_dtype", "float32")

        if "_qctrl" in method_id:
            kw.setdefault("quant_noise_mode", "var_precision")
            kw.setdefault("head_fp16", True)
        elif "_qstep" in method_id:
            kw.setdefault("quant_noise_mode", "var_step")

        if "anneal" in method_id:
            is_adapt = (
                ("_apollo" in method_id)
                or ("_sketch_trust" in method_id)
                or ("_sketch_apollo" in method_id)
                or ("_adamw" in method_id)
            )
            is_adapt_fp16 = (prec == "fp16") and is_adapt
            if not is_adapt_fp16:
                kw.setdefault("wmax_schedule", "cosine")
            kw.setdefault("wmax_mult_init", 1.2)
            kw.setdefault("wmax_mult_final", 2.8)
            is_sdfa_only = ("sdfa" in method_id) and ("skip_sdfa" not in method_id)
            kw.setdefault("step_cap_init", 0.080 if is_sdfa_only else 0.060)
            kw.setdefault("step_cap_final", 0.030 if is_adapt else (0.008 if is_sdfa_only else 0.005))
            kw.setdefault("tau_init", 0.85)
            kw.setdefault("tau_final", 1.0)
            kw.setdefault("anneal_steps", max(total_steps, 20))
            kw.setdefault("wmax_warmup_steps", min(40, max(8, total_steps // 4)))
            kw.setdefault("boundary_rms_div_init", 2.4)
            kw.setdefault("boundary_rms_div_final", 4.2)

        act_cache = str(kw.pop("act_cache_mode", "fp8" if use_fp8_act else "fp16"))
        h.opt_ap = SRULPOptimizer(
            model,
            float_dtype=prec,
            act_cache_mode=act_cache,
            feedback_mode=fb_mode,
            parallel_mode=par_mode,
            lr=lr,
            weight_decay=float(kw.pop("weight_decay", 1e-3)),
            kernel_backend=kb,
            ortho_max_dim=int(kw.pop("ortho_max_dim", ortho_max_dim)),
            scale_mult=scale_mult,
            bias_w_max=(2.0 if prec == "fp8" else 1.0),
            seed=seed,
            **kw,
        )
        q_mode = (f"{wsm}+anneal" if "anneal" in method_id else wsm) if prec == "fp8" else (
            "anneal" if "anneal" in method_id else "none"
        )
        h.prec_spec = PrecisionSpec(
            weight_storage="fp8_e4m3fn" if prec == "fp8" else prec,
            gemm_compute="fp16" if prec == "fp8" else prec,
            accumulator="fp32",
            update_rounding=f"sr_ulp_{prec}",
            activation_cache=act_cache,
            quant_scale_mode=q_mode,
        )
        return h

    if method_id == "bp_adamw_fp32":
        h.opt_bp = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05, eps=1e-8)
        h.prec_spec = PrecisionSpec("fp32", "fp32", "fp32", "fp32", "fp32", "none")
    elif method_id == "bp_adamw_fp16":
        h.opt_bp = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05, eps=1e-4)
        h.prec_spec = PrecisionSpec("fp16", "fp16", "fp16/fp32", "fp16", "fp16", "none")
    elif method_id == "bp_adamw_fp16_wide_mom":
        h.opt_bp = WideExpAdamW(model.parameters(), lr=lr, weight_decay=0.05, eps=1e-5)
        h.prec_spec = PrecisionSpec("fp16", "fp16", "fp32", "fp16", "fp16", "bf16_8bit_exp_moments")
    elif method_id == "bp_activation_checkpointing":
        h.ckpt_restorers = enable_activation_checkpointing(model)
        h.opt_bp = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05, eps=1e-4)
        h.is_ckpt = True
        h.prec_spec = PrecisionSpec("fp16", "fp16", "fp16/fp32", "fp16", "fp16_ckpt", "none")
    elif method_id == "adamw_8bit":
        h.opt_bp = Blockwise8BitAdamW(model.parameters(), lr=lr, weight_decay=0.05)
        h.prec_spec = PrecisionSpec("fp16", "fp16", "fp32", "fp16", "fp16", "8bit_opt")
    elif method_id == "adafactor":
        h.opt_bp = FactoredAdafactor(model.parameters(), lr=lr, weight_decay=0.05)
        h.prec_spec = PrecisionSpec("fp16", "fp16", "fp32", "fp16", "fp16", "factored_v")
    elif method_id == "apollo_fp16":
        h.opt_bp = ApolloOptimizer(
            model.named_parameters(), lr=lr, rank=32, weight_decay=0.05, seed=seed
        )
        h.prec_spec = PrecisionSpec("fp16", "fp16", "fp16/fp32", "fp16", "fp16", "apollo_canonical_r32")
    elif method_id == "apollo_all2d_fp16":
        h.opt_bp = ApolloAll2DOptimizer(
            model.named_parameters(), lr=lr, rank=32, weight_decay=0.05, seed=seed
        )
        h.prec_spec = PrecisionSpec("fp16", "fp16", "fp16/fp32", "fp16", "fp16", "apollo_all2d_canonical_r32")
    elif method_id == "apollo_mini_fp16":
        h.opt_bp = ApolloMiniOptimizer(
            model.named_parameters(), lr=lr, weight_decay=0.05, seed=seed
        )
        h.prec_spec = PrecisionSpec("fp16", "fp16", "fp16/fp32", "fp16", "fp16", "apollo_mini_r1")
    elif method_id in ("lowrank_all2d_fp16", "apollo_pure_fp16"):
        h.opt_bp = All2DRankScaledOptimizer(
            model.named_parameters(), lr=lr, rank=32, weight_decay=0.05, seed=seed
        )
        h.prec_spec = PrecisionSpec("fp16", "fp16", "fp16/fp32", "fp16", "fp16", "lowrank_all2d_r32")
    elif method_id == "bp_adamw_fp16_fp32mom":
        h.fp32mom_adamw = LOMOAdamWFP32MomentsTrainer(
            model, lr=lr, weight_decay=0.05, eps=1e-5, use_ckpt=True
        )
        h.is_ckpt = True
        h.extra_opt_bytes_override = h.fp32mom_adamw.optimizer_state_bytes()
        h.extra_grad_bytes_override = 0
        h.prec_spec = PrecisionSpec("fp16", "fp16", "fp32", "fp16", "fp16_ckpt", "fp32_moments")
    elif method_id == "eco_fp8":
        h.eco = ECOTrainer(
            model, lr=lr, weight_decay=0.05, rescale_interval=25, seed=seed
        )
        h.extra_opt_bytes_override = h.eco.optimizer_state_bytes()
        h.extra_grad_bytes_override = 0
        h.prec_spec = PrecisionSpec(
            "fp8_e4m3fn", "fp16", "fp16/fp32", "sr_ulp_fp8+eco", "fp16", "row_e8m0+eco_m_f16"
        )
    elif method_id == "lomo":
        h.lomo = LOMOTrainer(model, lr=lr, weight_decay=1e-4)
        h.extra_opt_bytes_override = 0
        h.extra_grad_bytes_override = 0
        h.prec_spec = PrecisionSpec("fp16", "fp16", "fp16/fp32", "fp16", "fp16", "fused_bwd_sgd")
    else:
        raise ValueError(f"Unknown method_id={method_id!r}")
    return h


def _measure_handle_mem(
    h: FineWebMethodHandle,
    xb: torch.Tensor,
    yb: torch.Tensor,
) -> dict[str, Any]:
    _release(h.device)
    base_a = h.pre_build_alloc_bytes
    base_d = h.pre_build_driver_bytes
    inf_mem = measure_inference_memory(h.model, xb, h.device, baseline_alloc_bytes=base_a)
    _release(h.device)
    h.model.train()
    saved_act_bytes = 0
    with IntraStepMPSPeakHook(h.model, h.device, baseline_alloc_bytes=base_a, baseline_driver_bytes=base_d) as pk:
        if h.kind == "bp" and h.opt_bp is not None and h.lomo is None and h.eco is None:
            h.opt_bp.zero_grad(set_to_none=True)
            with SavedActivationCounter(h.model) as act_ctr:
                lg = h.model(xb, use_cache=False).logits
                loss = F.cross_entropy(lg.reshape(-1, VOCAB_SIZE).float(), yb.reshape(-1))
                pk.sample("after_fwd")
            saved_act_bytes = int(act_ctr.total_bytes)
            del lg, act_ctr
            loss.backward()
            del loss
            pk.sample("after_bwd")
            h.opt_bp.step()
            pk.sample("after_opt")
        elif h.lomo is not None:
            with SavedActivationCounter(h.model) as act_ctr:
                lg = h.model(xb, use_cache=False).logits
                loss = F.cross_entropy(lg.reshape(-1, VOCAB_SIZE).float(), yb.reshape(-1))
                pk.sample("after_fwd")
            saved_act_bytes = int(act_ctr.total_bytes)
            del lg, act_ctr
            loss.backward()
            del loss
            pk.sample("after_bwd")
        elif h.eco is not None:
            h.eco._step_num += 1
            with SavedActivationCounter(h.model) as act_ctr:
                lg = h.model(xb, use_cache=False).logits
                loss = F.cross_entropy(lg.reshape(-1, VOCAB_SIZE).float(), yb.reshape(-1))
                pk.sample("after_fwd")
            saved_act_bytes = int(act_ctr.total_bytes)
            del lg, act_ctr
            loss.backward()
            del loss
            pk.sample("after_bwd")
            h.eco._step_aux_params()
            h.eco._dummy_anchor.grad = None
            pk.sample("after_opt")
        elif h.fp32mom_adamw is not None:
            with SavedActivationCounter(h.model) as act_ctr:
                lg = h.model(xb, use_cache=False).logits
                loss = F.cross_entropy(lg.reshape(-1, VOCAB_SIZE).float(), yb.reshape(-1))
                pk.sample("after_fwd")
            saved_act_bytes = int(act_ctr.total_bytes)
            del lg, act_ctr
            loss.backward()
            del loss
            pk.sample("after_bwd")
        else:
            h.step_batch(xb, yb, peak_hook=pk)
    _sync(h.device)
    return measure_strict_memory_breakdown(
        h.model,
        kind=h.kind,
        batch_size=int(xb.shape[0]),
        seq_len=int(xb.shape[1]),
        vocab_size=VOCAB_SIZE,
        compute_dtype=h.compute_dtype,
        opt_bp=h.opt_bp,
        opt_ap=h.opt_ap,
        saved_act_bytes=saved_act_bytes,
        peak_hook=pk,
        inference_peak_mb=inf_mem["inference_peak_mb"],
        extra_opt_bytes_override=h.extra_opt_bytes_override,
        extra_grad_bytes_override=h.extra_grad_bytes_override,
    )


# =============================================================================
# Isolated Subprocess Worker for 1B Memory & SeqLen Feasibility Probes
# =============================================================================


def _analytical_1b_min_mb(scale_name: str, mid: str) -> float:
    sp = PYTHIA_CONFIGS[scale_name]
    h = sp["hidden_size"]
    l = sp["num_hidden_layers"]
    p = 2 * VOCAB_SIZE * h + l * (4 * h * h + 8 * h * h)
    if mid == "eco_fp8":
        bpp = 5.0
    elif mid in ("apollo_fp16", "apollo_mini_fp16"):
        bpp = 6.0
    elif mid in ("apollo_all2d_fp16", "lowrank_all2d_fp16", "apollo_pure_fp16"):
        bpp = 4.2
    elif mid == "bp_adamw_fp16_fp32mom":
        bpp = 10.0
    elif mid == "bp_adamw_fp32":
        bpp = 16.0
    elif mid in ("bp_adamw_fp16", "bp_adamw_fp16_wide_mom", "bp_activation_checkpointing"):
        bpp = 8.0
    elif "_apollo_all2d" in mid:
        bpp = 2.15 if "fp16" in mid else 1.15
    elif "_apollo" in mid:
        if "_bf16mom" in mid or "_bf16sr" in mid:
            bpp = 2.9 if "fp16" in mid else 1.9
        else:
            bpp = 3.7 if "fp16" in mid else 2.7
    elif "fp16" in mid:
        bpp = 2.0
    elif "fp8" in mid:
        bpp = 1.0
    else:
        bpp = 2.0
    return (p * bpp) / (1024.0 ** 2)


def run_worker_probe(
    scale_name: str,
    mid: str,
    batch_size: int,
    seq_len: int,
    ortho_max_dim: int = 512,
) -> dict[str, Any]:
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    min_mb = _analytical_1b_min_mb(scale_name, mid)
    if device.type == "mps":
        rec_mb = torch.mps.recommended_max_memory() / (1024.0 ** 2)
        if min_mb > rec_mb * 1.05:
            return {
                "status": "oom_exceeds_hw",
                "analytical_min_mb": round(min_mb, 1),
                "recommended_max_mb": round(rec_mb, 1),
            }
    elif device.type == "cuda":
        rec_mb = torch.cuda.get_device_properties(device).total_memory / (1024.0 ** 2)
        if min_mb > rec_mb * 1.05:
            return {
                "status": "oom_exceeds_hw",
                "analytical_min_mb": round(min_mb, 1),
                "recommended_max_mb": round(rec_mb, 1),
            }
    try:
        lr = (
            4e-4
            if (
                mid.startswith("bp_")
                or mid in ("adamw_8bit", "adafactor", "apollo_fp16", "apollo_all2d_fp16", "apollo_mini_fp16", "lowrank_all2d_fp16", "apollo_pure_fp16", "eco_fp8")
                or "_apollo" in mid
                or "_sketch_trust" in mid
                or "_sketch_apollo" in mid
            )
            else (0.05 if mid == "lomo" else (0.04 if ("sdfa" in mid and "skip_sdfa" not in mid) else 0.16))
        )
        h = build_fineweb_method(
            mid, scale_name, lr=lr, device=device, seed=0, total_steps=50, ortho_max_dim=ortho_max_dim
        )
        xb = torch.randint(0, VOCAB_SIZE, (batch_size, seq_len), device=device, dtype=torch.long)
        yb = torch.randint(0, VOCAB_SIZE, (batch_size, seq_len), device=device, dtype=torch.long)
        mem = _measure_handle_mem(h, xb, yb)
        # Warmup 3 steps (reaches step 4 after _measure_handle_mem so first anneal_interval=4
        # boundary update + Triton/SDPA/allocator caches stabilize before timing), then measure
        # 4 steady steps (one full anneal_interval=4 cycle for faithful steady-state throughput).
        for _ in range(3):
            h.step_batch(xb, yb)
        _sync(device)
        t0 = time.perf_counter()
        n_rep = 4
        for _ in range(n_rep):
            h.step_batch(xb, yb)
        _sync(device)
        ms_step = (time.perf_counter() - t0) * 1000.0 / n_rep
        tok_s = (batch_size * seq_len) / max(ms_step / 1000.0, 1e-6)
        hw = compute_flops_and_hw_metrics(
            h.model,
            method_kind=h.kind,
            batch_size=batch_size,
            seq_len=seq_len,
            prec_spec=h.prec_spec,
            step_ms=ms_step,
            ortho_mode=bool(h.opt_ap.ortho_mode) if h.opt_ap else False,
            is_ckpt=h.is_ckpt,
            is_streaming=h.is_streaming,
            sdfa_subspace_dim=(
                h.opt_ap.sdfa_subspace_dim
                if (h.opt_ap is not None and h.opt_ap.feedback_mode == "stateless_sign_dfa")
                else None
            ),
        )
        h.cleanup()
        del h, xb, yb
        _release(device)
        return {
            "status": "ok",
            "ms_per_step": round(ms_step, 2),
            "tokens_per_sec": round(tok_s, 1),
            "memory": mem,
            "hw": hw,
        }
    except Exception as exc:
        return {"status": "oom_or_error", "error": str(exc)[:220], "analytical_min_mb": round(min_mb, 1)}


def _spawn_worker_probe(
    scale_name: str, mid: str, batch_size: int, seq_len: int, ortho_max_dim: int = 512, timeout: float = 120.0
) -> dict[str, Any]:
    min_mb = _analytical_1b_min_mb(scale_name, mid)
    if torch.backends.mps.is_available():
        rec_mb = torch.mps.recommended_max_memory() / (1024.0 ** 2)
        if min_mb > rec_mb * 1.05:
            return {
                "status": "oom_exceeds_hw",
                "analytical_min_mb": round(min_mb, 1),
                "recommended_max_mb": round(rec_mb, 1),
            }
    elif torch.cuda.is_available():
        rec_mb = torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 2)
        if min_mb > rec_mb * 1.05:
            return {
                "status": "oom_exceeds_hw",
                "analytical_min_mb": round(min_mb, 1),
                "recommended_max_mb": round(rec_mb, 1),
            }
    script = str(Path(__file__).resolve())
    try:
        proc = subprocess.run(
            [
                sys.executable,
                script,
                "--worker-probe",
                scale_name,
                mid,
                str(batch_size),
                str(seq_len),
                "--worker-ortho-max",
                str(ortho_max_dim),
            ],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("{")]
        if proc.returncode == 0 and lines:
            return json.loads(lines[-1])
        return {
            "status": "oom_subprocess_killed",
            "returncode": proc.returncode,
            "stderr": proc.stderr[-220:],
        }
    except subprocess.TimeoutExpired:
        return {"status": "timeout"}


# =============================================================================
# Suite 1: 1B Feasibility — Memory Breakdown, OOM Wall, Context Sweep & Projections
# =============================================================================


def run_suite1_feasibility(
    profile: str,
    *,
    reuse_s1: dict[str, Any] | None = None,
) -> dict[str, Any]:
    print("\n=== Suite 1: 1B (1.012B params) Feasibility — Memory, OOM Wall & Context Sweep ===")
    if profile == "quick":
        methods = [
            "bp_adamw_fp16",
            "apollo_fp16",
            "eco_fp8",
            "sr_ulp_4pillar_fp16_anneal",
            "sr_ulp_4pillar_fp16_act8_anneal",
            "sr_ulp_4pillar_fp8_anneal",
            "sr_ulp_streaming_fp8_anneal",
        ]
    else:
        methods = [
            "bp_adamw_fp32",
            "bp_adamw_fp16_fp32mom",
            "bp_adamw_fp16_wide_mom",
            "bp_adamw_fp16",
            "bp_activation_checkpointing",
            "adamw_8bit",
            "adafactor",
            "apollo_fp16",
            "apollo_all2d_fp16",
            "lowrank_all2d_fp16",
            "eco_fp8",
            "lomo",
            "sr_ulp_e2e_fp16",
            "sr_ulp_4pillar_fp16_anneal",
            "sr_ulp_4pillar_fp16_adamw_anneal",
            "sr_ulp_4pillar_fp16_apollo_anneal",
            "sr_ulp_4pillar_fp16_sketch_trust_anneal",
            "sr_ulp_4pillar_fp16_act8_anneal",
            "sr_ulp_4pillar_fp8_anneal",
            "sr_ulp_4pillar_fp8_ema_anneal",
            "sr_ulp_4pillar_fp8_adamw_anneal",
            "sr_ulp_4pillar_fp8_apollo_anneal",
            "sr_ulp_4pillar_fp8_apollo_all2d_anneal",
            "sr_ulp_4pillar_fp8_sketch_trust_anneal",
            "sr_ulp_streaming_fp8_anneal",
            "sr_ulp_sdfa_subspace_fp8_anneal",
        ]
    prev_mem = (reuse_s1 or {}).get("mem_1b_b4_t256", {})
    mem_1b: dict[str, Any] = {}
    for mid in methods:
        if isinstance(prev_mem.get(mid), dict) and prev_mem[mid]:
            res = prev_mem[mid]
            print(f"  [1B B=4,T=256] {mid:34s} | REUSED ({res.get('status')})")
        else:
            probe_timeout = 240.0 if mid == "bp_adamw_fp16_fp32mom" else 120.0
            res = _spawn_worker_probe("pythia-1b", mid, batch_size=4, seq_len=256, timeout=probe_timeout)
            if res.get("status") == "ok":
                m = res["memory"]
                print(
                    f"  [1B B=4,T=256] {mid:34s} | OK | Pers={m['analytical_persistent_mb']:7.1f}MB "
                    f"PeakMPS={m['mps_intra_step_peak_mb']:7.1f}MB OS={m['os_phys_footprint_mb']:7.1f}MB "
                    f"| B/p={m['live_peak_bytes_per_param']:.2f} | {res['ms_per_step']:6.1f}ms ({res['tokens_per_sec']:6.1f} tok/s)"
                )
            else:
                print(
                    f"  [1B B=4,T=256] {mid:34s} | {res.get('status')} (min={res.get('analytical_min_mb', '?')} MB)"
                )
        mem_1b[mid] = res

    seq_lens = [128, 256] if profile == "quick" else [128, 256, 512, 1024, 2048]
    seq_methods = (
        [
            "bp_adamw_fp16",
            "sr_ulp_4pillar_fp16_anneal",
            "sr_ulp_4pillar_fp8_anneal",
            "sr_ulp_streaming_fp8_anneal",
        ]
        if profile == "quick"
        else [
            "bp_adamw_fp16",
            "bp_activation_checkpointing",
            "sr_ulp_4pillar_fp16_anneal",
            "sr_ulp_4pillar_fp16_act8_anneal",
            "sr_ulp_4pillar_fp8_anneal",
            "sr_ulp_4pillar_fp8_adamw_anneal",
            "sr_ulp_4pillar_fp8_apollo_anneal",
            "sr_ulp_streaming_fp8_anneal",
            "sr_ulp_sdfa_subspace_fp8_anneal",
        ]
    )
    prev_seq = (reuse_s1 or {}).get("seq_len_sweep", {})
    seq_sweep: dict[str, Any] = {}
    for t_len in seq_lens:
        bs = 2 if t_len <= 512 else 1
        t_key = f"T_{t_len}"
        prev_t = prev_seq.get(t_key, {}) if isinstance(prev_seq, dict) else {}
        row: dict[str, Any] = {}
        for mid in seq_methods:
            if isinstance(prev_t.get(mid), dict) and prev_t[mid]:
                r = prev_t[mid]
                print(f"  [1B T={t_len:4d} B={bs}] {mid:34s} | REUSED ({r.get('status')})")
            else:
                r = _spawn_worker_probe("pythia-1b", mid, batch_size=bs, seq_len=t_len, timeout=150.0)
                if r.get("status") == "ok":
                    m = r["memory"]
                    print(
                        f"  [1B T={t_len:4d} B={bs}] {mid:34s} | PeakMPS={m['mps_intra_step_peak_mb']:7.1f}MB "
                        f"| Act={m['physical_activation_mb']:6.1f}MB | {r['ms_per_step']:6.1f}ms ({r['tokens_per_sec']:6.1f} tok/s)"
                    )
                else:
                    print(f"  [1B T={t_len:4d} B={bs}] {mid:34s} | {r.get('status')}")
            row[mid] = r
        seq_sweep[t_key] = row

    # Check native B=8, T=256 feasibility for Suite 3 comparison
    prev_b8 = (reuse_s1 or {}).get("b8_t256_probe", {})
    b8_probe: dict[str, Any] = {}
    if profile != "quick":
        for mid in (
            "bp_adamw_fp16",
            "sr_ulp_4pillar_fp16_anneal",
            "sr_ulp_4pillar_fp16_act8_anneal",
            "sr_ulp_4pillar_fp8_anneal",
            "sr_ulp_sdfa_subspace_fp8_anneal",
        ):
            if isinstance(prev_b8.get(mid), dict) and prev_b8[mid]:
                b8_probe[mid] = prev_b8[mid]
                pk = b8_probe[mid].get("memory", {}).get("mps_intra_step_peak_mb", "OOM")
                print(f"  [1B B=8,T=256] {mid:34s} | REUSED | PeakMPS={pk}")
            else:
                b8_probe[mid] = _spawn_worker_probe("pythia-1b", mid, batch_size=8, seq_len=256, timeout=150.0)
                st = b8_probe[mid].get("status")
                pk = b8_probe[mid].get("memory", {}).get("mps_intra_step_peak_mb", "OOM")
                print(f"  [1B B=8,T=256] {mid:34s} | status={st} | PeakMPS={pk}")

    # Chinchilla 20B-token analytical projection based on measured 1B step throughput & FLOPs
    chinchilla_tokens = 20_000_000_000
    projections: dict[str, Any] = {}
    for mid in (
        "bp_adamw_fp16",
        "sr_ulp_4pillar_fp16_anneal",
        "sr_ulp_4pillar_fp16_apollo_anneal",
        "sr_ulp_4pillar_fp16_act8_anneal",
        "sr_ulp_4pillar_fp8_anneal",
        "sr_ulp_4pillar_fp8_apollo_anneal",
        "sr_ulp_streaming_fp8_anneal",
        "sr_ulp_sdfa_subspace_fp8_anneal",
    ):
        r = mem_1b.get(mid, {})
        if r.get("status") != "ok":
            continue
        tps_m5 = float(r["tokens_per_sec"])
        flops_tok = float(r["hw"]["flops_per_token"])
        # Estimate effective TFLOP/s achieved on M5 and scale to H100 SXM FP8/BF16 (~250-500 effective TFLOP/s)
        eff_tflops_m5 = (flops_tok * tps_m5) / 1e12
        total_flops = flops_tok * chinchilla_tokens
        days_m5 = (chinchilla_tokens / max(tps_m5, 1.0)) / 86400.0
        # 1x H100 (assuming 280 TFLOP/s effective utilization for BP FP16 / SR-ULP FP8)
        days_1x_h100 = (total_flops / 280e12) / 86400.0
        days_8x_h100 = days_1x_h100 / 7.2  # ~90% scaling efficiency across 8x H100
        projections[mid] = {
            "measured_m5_tok_per_sec": tps_m5,
            "measured_m5_eff_tflops": round(eff_tflops_m5, 2),
            "flops_per_token_g": round(flops_tok / 1e9, 2),
            "chinchilla_20b_total_exaflops": round(total_flops / 1e18, 2),
            "est_days_single_m5_16gb": round(days_m5, 1),
            "est_days_1x_h100_80gb": round(days_1x_h100, 2),
            "est_days_8x_h100_node": round(days_8x_h100, 2),
            "min_gpu_vram_required_gb": round(r["memory"]["mps_intra_step_peak_mb"] / 1024.0, 2),
        }

    return {
        "mem_1b_b4_t256": mem_1b,
        "seq_len_sweep": seq_sweep,
        "b8_t256_probe": b8_probe,
        "chinchilla_20b_projections": projections,
    }


# =============================================================================
# Training Runner + LR Calibration on FineWeb-Edu
# =============================================================================


def _calibrate_1b_lr(
    method_id: str,
    scale_name: str,
    candidates: list[float],
    train_toks: torch.Tensor,
    x_va_fast: torch.Tensor,
    y_va_fast: torch.Tensor,
    device: torch.device,
    *,
    batch_size: int = 4,
    seq_len: int = 256,
    cal_steps: int = 10,
    total_steps: int = 120,
    init_mode: str = "wang",
) -> float:
    best_lr = candidates[0]
    best_val = float("inf")
    for cand in candidates:
        _release(device)
        h = build_fineweb_method(
            method_id,
            scale_name,
            lr=cand,
            device=device,
            seed=0,
            total_steps=total_steps,
            init_mode=init_mode,
        )
        try:
            h.model.train()
            warmup_steps = min(20, max(4, total_steps // 10))
            decay_start = max(warmup_steps + 1, int(0.65 * total_steps))
            for s_i in range(cal_steps):
                st_i = s_i + 1
                xb, yb = make_seq_batch(train_toks, s_i, batch_size, seq_len, device)
                if st_i <= warmup_steps:
                    w_frac = float(st_i) / float(max(warmup_steps, 1))
                    if (
                        (h.kind == "bp" and h.lomo is None)
                        or h.eco is not None
                        or ("_apollo" in method_id or "_sketch_trust" in method_id or "_sketch_apollo" in method_id or "_adamw" in method_id)
                    ):
                        lr_cur = cand * w_frac
                    else:
                        lr_cur = cand * (0.25 + 0.75 * w_frac)
                    if h.opt_ap is not None and "anneal" in method_id:
                        h.opt_ap.set_anneal_progress(0.05 * w_frac)
                else:
                    lr_cur = cand
                    if h.opt_ap is not None and "anneal" in method_id:
                        s_frac = float(st_i - warmup_steps) / float(max(decay_start - warmup_steps, 1))
                        h.opt_ap.set_anneal_progress(0.05 + 0.25 * s_frac)
                h.set_lr(lr_cur)
                lv = h.step_batch(xb, yb)
                del xb, yb
                if not math.isfinite(lv):
                    raise RuntimeError("NaN/Inf in calibration")
            eval_bs = (
                8
                if scale_name != "pythia-1b"
                else (
                    8
                    if (method_id.startswith("sr_ulp_") or method_id in ("lomo", "eco_fp8"))
                    else 4
                )
            )
            val_l, _, _ = evaluate_lm_split(h.model, x_va_fast, y_va_fast, device, batch_size=eval_bs)
            if math.isfinite(val_l) and val_l < best_val:
                best_val = val_l
                best_lr = cand
        except Exception:
            pass
        finally:
            h.cleanup()
            del h
            _release(device)
    print(f"    [Calibrate {scale_name} {method_id:32s}] {candidates} -> lr={best_lr} (val={best_val:.4f})")
    return best_lr


def _extract_pythia_fp16_bp_grads_cpu(
    scale_name: str,
    model: nn.Module,
    opt_ap: SRULPOptimizer | None,
    xb: torch.Tensor,
    yb: torch.Tensor,
    device: torch.device,
    *,
    need_weights: bool = False,
    cached_bp_model: nn.Module | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], float]:
    """Extract all-param exact FP16 BP oracle grads and CPU effective weights with minimal VRAM.

    When ``cached_bp_model`` is supplied (resting on CPU between calls), it is temporarily
    moved onto ``device`` for the weight-sync + backward pass and moved back to CPU in
    ``finally`` so repeated calls avoid rebuilding a fresh 1B model every step.
    """
    owns_model = cached_bp_model is None
    if owns_model:
        bp_model = build_pythia_fineweb_model(scale_name, precision="fp16", device=device, seed=0)
    else:
        assert cached_bp_model is not None
        bp_model = cached_bp_model.to(device)
    grads_cpu: dict[str, torch.Tensor] = {}
    weights_cpu: dict[str, torch.Tensor] = {}
    loss_bp_val = 0.0
    try:
        with torch.no_grad():
            if opt_ap is not None:
                bp_linears = [m for _, m in bp_model.named_modules() if isinstance(m, nn.Linear)]
                for l_src, l_dst in zip(opt_ap.layers, bp_linears, strict=True):
                    l_dst.weight.data.copy_(opt_ap._effective_weight(l_src, torch.float16))
                    if l_src.bias is not None and l_dst.bias is not None:
                        b_eff = opt_ap._effective_bias(l_src, torch.float16)
                        if b_eff is not None:
                            l_dst.bias.data.copy_(b_eff)
                for e_src, e_dst in zip(
                    opt_ap._untied_embeddings, [bp_model.gpt_neox.embed_in], strict=False
                ):
                    w_e = opt_ap._effective_param_f32(e_src.weight)
                    e_dst.weight.data.copy_(w_e.to(torch.float16))
                bp_lns = [m for _, m in bp_model.named_modules() if isinstance(m, nn.LayerNorm)]
                for ln_src, ln_dst in zip(opt_ap._layernorms, bp_lns, strict=False):
                    ln_dst.weight.data.copy_(ln_src.weight.data.to(torch.float16))
                    if ln_src.bias is not None and ln_dst.bias is not None:
                        ln_dst.bias.data.copy_(ln_src.bias.data.to(torch.float16))
            else:
                src_map = dict(model.named_parameters())
                for name, p_dst in bp_model.named_parameters():
                    if name in src_map:
                        p_dst.data.copy_(src_map[name].detach().to(torch.float16))
        bp_model.train()
        bp_model.zero_grad(set_to_none=True)
        n_tok = int(xb.shape[0]) * int(xb.shape[1])
        if n_tok > 512 and int(xb.shape[0]) >= 2:
            xb_chunks = torch.chunk(xb, 2, dim=0)
            yb_chunks = torch.chunk(yb, 2, dim=0)
            total_elem = float(xb.numel())
            loss_acc = 0.0
            for xc, yc in zip(xb_chunks, yb_chunks, strict=True):
                frac = float(xc.numel()) / max(total_elem, 1.0)
                lg_c = bp_model(xc, use_cache=False).logits
                loss_c = F.cross_entropy(lg_c.reshape(-1, VOCAB_SIZE).float(), yc.reshape(-1))
                loss_acc += float(loss_c.item()) * frac
                del lg_c
                (loss_c * frac).backward()
                del loss_c
            loss_bp_val = loss_acc
        else:
            lg_bp = bp_model(xb, use_cache=False).logits
            loss_bp = F.cross_entropy(lg_bp.reshape(-1, VOCAB_SIZE).float(), yb.reshape(-1))
            loss_bp_val = float(loss_bp.item())
            del lg_bp
            loss_bp.backward()
            del loss_bp
        for name, p_bp in bp_model.named_parameters():
            grads_cpu[name] = (
                p_bp.grad.detach().to(torch.bfloat16).cpu()
                if p_bp.grad is not None
                else torch.zeros(p_bp.shape, dtype=torch.bfloat16)
            )
            if need_weights:
                weights_cpu[name] = p_bp.detach().to(torch.bfloat16).cpu()
    finally:
        bp_model.zero_grad(set_to_none=True)
        if owns_model:
            del bp_model
        else:
            bp_model.to("cpu")
        _release(device)
    return grads_cpu, weights_cpu, loss_bp_val


def _run_training_trajectory(
    method_id: str,
    scale_name: str,
    lr: float,
    train_toks: torch.Tensor,
    x_va_full: torch.Tensor,
    y_va_full: torch.Tensor,
    x_te_full: torch.Tensor,
    y_te_full: torch.Tensor,
    device: torch.device,
    *,
    batch_size: int = 4,
    seq_len: int = 256,
    total_steps: int = 120,
    eval_every: int = 30,
    fast_val_seqs: int = 32,
    full_val_always: bool = False,
    seed: int = 0,
    init_mode: str = "wang",
    grad_accum: int = 1,
    step_offset: int = 0,
    opt_overrides: dict[str, Any] | None = None,
    record_e8m0: bool = False,
    probe_update_steps: list[int] | tuple[int, ...] | None = None,
    track_fp32_shadow_apollo: bool = False,
) -> dict[str, Any]:
    _release(device)
    h = build_fineweb_method(
        method_id,
        scale_name,
        lr=lr,
        device=device,
        seed=seed,
        total_steps=total_steps,
        init_mode=init_mode,
        opt_overrides=opt_overrides,
    )
    n_params = sum(int(p.numel()) for p in h.model.parameters())
    eval_bs = (
        8
        if scale_name != "pythia-1b"
        else (
            8
            if (method_id.startswith("sr_ulp_") or method_id in ("lomo", "eco_fp8"))
            else 4
        )
    )
    val_max_seqs = None if full_val_always else fast_val_seqs
    init_val_l, init_val_p, _ = evaluate_lm_split(
        h.model, x_va_full, y_va_full, device, batch_size=eval_bs, max_seqs=val_max_seqs
    )
    traj: list[dict[str, float]] = [
        {
            "step": 0,
            "tokens": 0.0,
            "time_sec": 0.0,
            "energy_j": 0.0,
            "val_loss": round(init_val_l, 4),
            "val_ppl": round(init_val_p, 2),
        }
    ]
    lat_tracker = StepLatencyTracker()
    warmup_steps = min(20, max(4, total_steps // 10))
    decay_start = max(warmup_steps + 1, int(0.65 * total_steps))
    cum_tokens = 0
    cum_time = 0.0
    cum_energy_j = 0.0
    power_samples: list[float] = []
    peak_power_w = 0.0
    train_losses: list[float] = []
    diverged = False
    nan_steps = 0
    e8m0_snapshots: list[dict[str, Any]] = []
    update_align_traj: list[dict[str, Any]] = []
    min_lr_ratio = 0.15
    last_full_val: tuple[float, float, float] | None = None

    probe_steps_set = set(int(s) for s in (probe_update_steps or ()))
    max_probe_step = max(probe_steps_set) if probe_steps_set else -1
    shadow_tracker: ShadowApolloStateTracker | None = None
    cached_bp: nn.Module | None = None
    xb_probe: torch.Tensor | None = None
    yb_probe: torch.Tensor | None = None
    if probe_steps_set and h.opt_ap is not None:
        xb_probe, yb_probe = make_seq_batch(
            train_toks, 997, batch_size=min(batch_size, 2), seq_len=min(seq_len, 128), device=device
        )
        cached_bp = build_pythia_fineweb_model(
            scale_name, precision="fp16", device=torch.device("cpu"), seed=0
        )
        if track_fp32_shadow_apollo or (not h.opt_ap._is_canonical_apollo_mode):
            shadow_tracker = ShadowApolloStateTracker(
                h.model,
                rank=int(h.opt_ap.apollo_rank if h.opt_ap._is_canonical_apollo_mode else 32),
                include_vocab_lowrank=("_all2d" in method_id),
                seed=seed,
            )

    if record_e8m0 and h.opt_ap is not None:
        e8m0_snapshots.append(_collect_e8m0_stats(h.model, step=0))

    base_a = h.pre_build_alloc_bytes
    peak_alloc_bytes = 0
    h.model.train()
    ep_prof = AppleSiliconEnergyProfiler(track_peak_power=True)
    _sync(device)
    ep_prof.start()

    try:
        for st_i in range(1, total_steps + 1):
            # Unified Warmup-Stable-Decay (WSD) LR + SR-ULP annealing schedule across all methods
            if st_i <= warmup_steps:
                w_frac = float(st_i) / float(max(warmup_steps, 1))
                if (
                    (h.kind == "bp" and h.lomo is None)
                    or h.eco is not None
                    or ("_apollo" in method_id or "_sketch_trust" in method_id or "_sketch_apollo" in method_id or "_adamw" in method_id)
                ):
                    lr_cur = lr * w_frac
                else:
                    lr_cur = lr * (0.25 + 0.75 * w_frac)
                if h.opt_ap is not None and "anneal" in method_id:
                    h.opt_ap.set_anneal_progress(0.05 * w_frac)
            elif st_i <= decay_start:
                lr_cur = lr
                if h.opt_ap is not None and "anneal" in method_id:
                    s_frac = float(st_i - warmup_steps) / float(max(decay_start - warmup_steps, 1))
                    h.opt_ap.set_anneal_progress(0.05 + 0.25 * s_frac)
            else:
                d_frac = float(st_i - decay_start) / float(max(total_steps - decay_start, 1))
                cos_f = 0.5 * (1.0 + math.cos(math.pi * d_frac))
                lr_cur = lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cos_f)
                if h.opt_ap is not None and "anneal" in method_id:
                    h.opt_ap.set_anneal_progress(0.30 + 0.70 * d_frac)
            h.set_lr(lr_cur)

            xb, yb = make_seq_batch(train_toks, step_offset + st_i - 1, batch_size, seq_len, device)
            if (st_i in probe_steps_set) and (h.opt_ap is not None) and (xb_probe is not None) and (yb_probe is not None):
                e_pause = ep_prof.stop(n_steps=max(st_i - 1, 1), total_tokens=max(cum_tokens, 1))
                cum_energy_j += float(e_pause["total_energy_j"])
                bp_g_pr, _, loss_bp_pr = _extract_pythia_fp16_bp_grads_cpu(
                    scale_name, h.model, h.opt_ap, xb_probe, yb_probe, device, cached_bp_model=cached_bp
                )
                ua = probe_apollo_update_alignment(
                    h.model,
                    h.opt_ap,
                    xb_probe,
                    yb_probe,
                    loss_fn=lambda lg, tgt: F.cross_entropy(lg.reshape(-1, VOCAB_SIZE).float(), tgt.reshape(-1)),
                    apollo_tracker=shadow_tracker,
                    mc_samples=1,
                    bp_grads_cpu=bp_g_pr,
                    pre_step_loss=loss_bp_pr,
                )
                del bp_g_pr
                update_align_traj.append(
                    {
                        "step": int(st_i),
                        "tokens": float(cum_tokens),
                        "lr_cur": float(lr_cur),
                        "cos_update_pre": ua["cos_update_pre"],
                        "relative_error_update_pre": ua["relative_error_update_pre"],
                        "update_norm_ratio_pre": ua["update_norm_ratio_pre"],
                        "cos_update_expected_post": ua["cos_update_expected_post"],
                        "relative_error_update_expected_post": ua["relative_error_update_expected_post"],
                        "cos_expected_vs_pre": ua["cos_expected_vs_pre"],
                        "relative_error_expected_vs_pre": ua["relative_error_expected_vs_pre"],
                        "pre_round_clip_rate": ua["pre_round_clip_rate"],
                        "cos_update_post": ua["cos_update_post"],
                        "relative_error_update_post": ua["relative_error_update_post"],
                        "cos_update_oracle_grad": ua["cos_update_oracle_grad"],
                        "relative_error_update_oracle_grad": ua["relative_error_update_oracle_grad"],
                        "cos_credit": ua["cos_credit"],
                    }
                )
                if st_i >= max_probe_step and cached_bp is not None:
                    del cached_bp
                    cached_bp = None
                    _release(device)
                h.model.train()
                ep_prof = AppleSiliconEnergyProfiler(track_peak_power=True)
                _sync(device)
                ep_prof.start()

            if shadow_tracker is not None and st_i < max_probe_step:
                e_pause_s = ep_prof.stop(n_steps=max(st_i - 1, 1), total_tokens=max(cum_tokens, 1))
                cum_energy_j += float(e_pause_s["total_energy_j"])
                bp_g_s, _, _ = _extract_pythia_fp16_bp_grads_cpu(
                    scale_name,
                    h.model,
                    h.opt_ap,
                    xb,
                    yb,
                    device,
                    need_weights=False,
                    cached_bp_model=cached_bp,
                )
                assert cached_bp is not None
                shadow_tracker.step_from_grads(
                    bp_g_s,
                    {n: p.detach() for n, p in cached_bp.named_parameters()},
                    lr=lr_cur,
                    weight_decay=float(h.opt_ap.weight_decay if h.opt_ap else 0.05),
                )
                del bp_g_s
                h.model.train()
                ep_prof = AppleSiliconEnergyProfiler(track_peak_power=True)
                _sync(device)
                ep_prof.start()
            _sync(device)
            ts0 = time.perf_counter()
            lv = h.step_batch(xb, yb, grad_accum=grad_accum)
            _sync(device)
            dt_ms = (time.perf_counter() - ts0) * 1000.0
            del xb, yb

            if st_i == 1:
                lat_tracker.record_warmup(dt_ms)
            else:
                lat_tracker.record_step(dt_ms)
            cum_time += dt_ms / 1000.0
            cum_tokens += batch_size * seq_len
            cur_a, _ = _device_alloc_bytes(device)
            peak_alloc_bytes = max(peak_alloc_bytes, max(0, cur_a - base_a))

            if not math.isfinite(lv) or lv > 25.0:
                diverged = True
                nan_steps += 1
            train_losses.append(lv if math.isfinite(lv) else 25.0)

            if st_i % eval_every == 0 or st_i == total_steps:
                e_snap = ep_prof.stop(n_steps=max(st_i, 1), total_tokens=cum_tokens)
                cum_energy_j += float(e_snap["total_energy_j"])
                power_samples.append(float(e_snap["avg_power_w"]))
                peak_power_w = max(peak_power_w, float(e_snap["peak_power_w"]))

                cur_max_seqs = None if st_i == total_steps else val_max_seqs
                vl, vp, va = evaluate_lm_split(
                    h.model,
                    x_va_full,
                    y_va_full,
                    device,
                    batch_size=eval_bs,
                    max_seqs=cur_max_seqs,
                )
                if st_i == total_steps and cur_max_seqs is None:
                    last_full_val = (vl, vp, va)
                if not math.isfinite(vl) or vl > 25.0:
                    diverged = True
                traj.append(
                    {
                        "step": st_i,
                        "tokens": float(cum_tokens),
                        "time_sec": round(cum_time, 2),
                        "energy_j": round(cum_energy_j, 3),
                        "train_loss_ema": round(float(np.mean(train_losses[-min(10, len(train_losses)):])), 4),
                        "val_loss": round(vl, 4) if math.isfinite(vl) else float("nan"),
                        "val_ppl": round(vp, 2) if math.isfinite(vp) else float("nan"),
                    }
                )
                if record_e8m0 and h.opt_ap is not None and (st_i == total_steps or st_i == total_steps // 2):
                    e8m0_snapshots.append(_collect_e8m0_stats(h.model, step=st_i))
                print(
                    f"    [{scale_name} s={seed} {method_id:28s}] step {st_i:3d}/{total_steps} ({cum_tokens/1e3:6.1f}K tok) "
                    f"| tr={traj[-1]['train_loss_ema']:.3f} val={vl:.4f} PPL={vp:7.1f} | {cum_time:6.1f}s"
                )
                h.model.train()
                ep_prof = AppleSiliconEnergyProfiler(track_peak_power=True)
                _sync(device)
                ep_prof.start()

        ep_prof.stop(n_steps=max(total_steps, 1), total_tokens=cum_tokens)
        te_l, te_p, te_a = evaluate_lm_split(
            h.model, x_te_full, y_te_full, device, batch_size=eval_bs
        )
        if last_full_val is not None:
            va_full_l, va_full_p, va_full_a = last_full_val
        else:
            va_full_l, va_full_p, va_full_a = evaluate_lm_split(
                h.model, x_va_full, y_va_full, device, batch_size=eval_bs
            )
    finally:
        h.cleanup()
        del h, xb_probe, yb_probe, shadow_tracker, cached_bp
        _release(device)

    lsum = lat_tracker.summary(batch_size * seq_len)
    val_hist = [p["val_loss"] for p in traj if math.isfinite(p["val_loss"])]
    out: dict[str, Any] = {
        "method_id": method_id,
        "scale": scale_name,
        "seed": int(seed),
        "total_params": n_params,
        "lr": lr,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "grad_accum": grad_accum,
        "total_steps": total_steps,
        "total_tokens": cum_tokens,
        "init_val_loss": round(init_val_l, 4),
        "init_val_ppl": round(init_val_p, 2),
        "best_val_loss": min(val_hist) if val_hist else float("nan"),
        "final_val_loss": round(va_full_l, 4) if math.isfinite(va_full_l) else float("nan"),
        "final_val_ppl": round(va_full_p, 2) if math.isfinite(va_full_p) else float("nan"),
        "final_val_acc": round(va_full_a, 2),
        "final_test_loss": round(te_l, 4) if math.isfinite(te_l) else float("nan"),
        "final_test_ppl": round(te_p, 2) if math.isfinite(te_p) else float("nan"),
        "final_test_acc": round(te_a, 2),
        "diverged": diverged,
        "nan_steps": nan_steps,
        "total_time_sec": round(cum_time, 2),
        "ms_per_step": lsum["mean_ms"],
        "p95_ms": lsum["p95_ms"],
        "tokens_per_sec": lsum["tokens_per_sec"],
        "total_energy_j": round(cum_energy_j, 2),
        "avg_power_w": round(float(np.mean(power_samples)) if power_samples else 0.0, 2),
        "peak_power_w": round(peak_power_w, 2),
        "steady_alloc_mb": round(peak_alloc_bytes / (1024.0 ** 2), 2),
        "trajectory": traj,
    }
    if e8m0_snapshots:
        out["e8m0_snapshots"] = e8m0_snapshots
    if update_align_traj:
        out["update_alignment_trajectory"] = update_align_traj
    return out


def _collect_e8m0_stats(model: nn.Module, *, step: int) -> dict[str, Any]:
    shifts: list[int] = []
    sat_cnt = 0
    tot_cnt = 0
    for mod in model.modules():
        if isinstance(mod, FP8Linear):
            tot_cnt += int(mod.weight.numel())
            w_abs = mod.weight.data.float().abs()
            sat_cnt += int((w_abs >= 447.9).sum().item())
            if mod.w_row_shift is not None:
                shifts.extend(mod.w_row_shift[:16].cpu().tolist())
    return {
        "step": step,
        "fp8_linear_params": tot_cnt,
        "saturation_rate": round(sat_cnt / max(tot_cnt, 1), 6),
        "row_shift_min": min(shifts) if shifts else 0,
        "row_shift_max": max(shifts) if shifts else 0,
        "row_shift_mean": round(float(np.mean(shifts)) if shifts else 0.0, 3),
    }


# =============================================================================
# Suite 2: 1B Head-to-Head Pretraining Comparison on FineWeb-Edu
# =============================================================================


def run_suite2_head_to_head(
    data: dict[str, Any],
    device: torch.device,
    *,
    profile: str,
    reuse_s2: dict[str, Any] | None = None,
) -> dict[str, Any]:
    print("\n=== Suite 2: 1B Head-to-Head Pretraining on FineWeb-Edu ===")
    tr_toks: torch.Tensor = data["train"]
    x_va, y_va = make_eval_sequences(data["val"], seq_len=256)
    x_te, y_te = make_eval_sequences(data["test"], seq_len=256)
    x_va_fast, y_va_fast = x_va[:32], y_va[:32]

    steps = 16 if profile == "quick" else 100
    eval_every = 8 if profile == "quick" else 25
    cal_steps = 4 if profile == "quick" else 25
    full_val_always = profile != "quick"

    specs: list[tuple[str, list[float]]] = [
        ("bp_adamw_fp16", [1e-4, 2e-4, 4e-4]),
        ("bp_adamw_fp16_wide_mom", [1e-4, 2e-4, 4e-4]),
        ("adafactor", [1e-3, 2e-3]),
        ("apollo_fp16", [2e-4, 4e-4, 8e-4]),
        ("lowrank_all2d_fp16", [1e-4, 2e-4, 4e-4]),
        ("eco_fp8", [1e-4, 2e-4]),
        ("lomo", [0.03, 0.06]),
        ("sr_ulp_4pillar_fp16_anneal", [0.08, 0.12, 0.16]),
        ("sr_ulp_4pillar_fp16_adamw_anneal", [1e-4, 2e-4, 4e-4]),
        ("sr_ulp_4pillar_fp16_apollo_anneal", [1e-4, 2e-4, 4e-4]),
        ("sr_ulp_4pillar_fp16_act8_anneal", [0.08, 0.12, 0.16]),
        ("sr_ulp_4pillar_fp8_anneal", [0.08, 0.12, 0.16]),
        ("sr_ulp_4pillar_fp8_ema_anneal", [0.08, 0.12, 0.16]),
        ("sr_ulp_4pillar_fp8_adamw_anneal", [1e-4, 2e-4, 4e-4]),
        ("sr_ulp_4pillar_fp8_apollo_anneal", [1e-4, 2e-4, 4e-4]),
        ("sr_ulp_streaming_fp8_anneal", [0.08, 0.12, 0.16]),
        ("sr_ulp_sdfa_subspace_fp8_anneal", [0.025, 0.05]),
    ]
    prev_cal = (reuse_s2 or {}).get("calibrated_lrs", {})
    prev_runs = (reuse_s2 or {}).get("runs", {})
    prev_ms = (reuse_s2 or {}).get("multi_seed_summary", {})
    cal_lrs: dict[str, float] = {}
    runs: dict[str, Any] = {}
    for mid, cands in specs:
        if mid in prev_cal and isinstance(prev_runs.get(mid), dict) and prev_runs[mid]:
            lr = float(prev_cal[mid])
            cal_lrs[mid] = lr
            runs[mid] = prev_runs[mid]
            print(
                f"  [Reuse S2 seed=0 {mid:34s}] lr={lr} val={runs[mid]['final_val_loss']:.4f} "
                f"PPL={runs[mid]['final_val_ppl']:.2f}"
            )
            continue
        lr = _calibrate_1b_lr(
            mid,
            "pythia-1b",
            cands,
            tr_toks,
            x_va_fast,
            y_va_fast,
            device,
            batch_size=4,
            seq_len=256,
            cal_steps=cal_steps,
            total_steps=steps,
        )
        cal_lrs[mid] = lr
        is_fp8_weights = (mid == "eco_fp8") or ("fp8" in mid and "fp16" not in mid)
        runs[mid] = _run_training_trajectory(
            mid,
            "pythia-1b",
            lr,
            tr_toks,
            x_va,
            y_va,
            x_te,
            y_te,
            device,
            batch_size=4,
            seq_len=256,
            total_steps=steps,
            eval_every=eval_every,
            fast_val_seqs=32,
            full_val_always=full_val_always,
            seed=0,
            record_e8m0=is_fp8_weights,
        )

    # Multi-seed repeatability for core methods (seed 0 reused + extra seeds)
    seeds = [0, 1] if profile == "quick" else [0, 1, 2]
    core_methods = (
        "sr_ulp_4pillar_fp16_anneal",
        "sr_ulp_4pillar_fp16_adamw_anneal",
        "sr_ulp_4pillar_fp16_apollo_anneal",
        "sr_ulp_4pillar_fp16_act8_anneal",
        "sr_ulp_4pillar_fp8_anneal",
        "sr_ulp_4pillar_fp8_ema_anneal",
        "sr_ulp_4pillar_fp8_adamw_anneal",
        "sr_ulp_4pillar_fp8_apollo_anneal",
        "sr_ulp_streaming_fp8_anneal",
        "bp_adamw_fp16",
        "bp_adamw_fp16_wide_mom",
        "eco_fp8",
        "apollo_fp16",
        "lowrank_all2d_fp16",
    )
    multi_seed_summary: dict[str, Any] = {}
    for mid in core_methods:
        if isinstance(prev_ms.get(mid), dict) and prev_ms[mid].get("seeds") == list(seeds):
            multi_seed_summary[mid] = prev_ms[mid]
            ms = multi_seed_summary[mid]
            print(
                f"  [Reuse MultiSeed {mid:30s}] val={ms['mean_val_loss']:.4f}+/-{ms['std_val_loss']:.4f} "
                f"PPL={ms['mean_val_ppl']:.1f}+/-{ms['std_val_ppl']:.1f}"
            )
            continue
        lr = cal_lrs[mid]
        seed_runs: list[dict[str, Any]] = [runs[mid]]
        for s_idx in seeds[1:]:
            seed_runs.append(
                _run_training_trajectory(
                    mid,
                    "pythia-1b",
                    lr,
                    tr_toks,
                    x_va,
                    y_va,
                    x_te,
                    y_te,
                    device,
                    batch_size=4,
                    seq_len=256,
                    total_steps=steps,
                    eval_every=eval_every,
                    fast_val_seqs=32,
                    full_val_always=full_val_always,
                    seed=s_idx,
                    step_offset=s_idx * steps,
                    record_e8m0=False,
                )
            )
        v_losses = [float(r["final_val_loss"]) for r in seed_runs if math.isfinite(r["final_val_loss"])]
        v_ppls = [float(r["final_val_ppl"]) for r in seed_runs if math.isfinite(r["final_val_ppl"])]
        t_losses = [float(r["final_test_loss"]) for r in seed_runs if math.isfinite(r["final_test_loss"])]
        t_ppls = [float(r["final_test_ppl"]) for r in seed_runs if math.isfinite(r["final_test_ppl"])]
        multi_seed_summary[mid] = {
            "seeds": list(seeds),
            "mean_val_loss": round(float(np.mean(v_losses)), 4) if v_losses else float("nan"),
            "std_val_loss": round(float(np.std(v_losses)), 4) if v_losses else float("nan"),
            "mean_val_ppl": round(float(np.mean(v_ppls)), 2) if v_ppls else float("nan"),
            "std_val_ppl": round(float(np.std(v_ppls)), 2) if v_ppls else float("nan"),
            "mean_test_loss": round(float(np.mean(t_losses)), 4) if t_losses else float("nan"),
            "std_test_loss": round(float(np.std(t_losses)), 4) if t_losses else float("nan"),
            "mean_test_ppl": round(float(np.mean(t_ppls)), 2) if t_ppls else float("nan"),
            "std_test_ppl": round(float(np.std(t_ppls)), 2) if t_ppls else float("nan"),
            "per_seed": [
                {
                    "seed": int(r["seed"]),
                    "final_val_loss": r["final_val_loss"],
                    "final_val_ppl": r["final_val_ppl"],
                    "final_test_loss": r["final_test_loss"],
                    "final_test_ppl": r["final_test_ppl"],
                    "total_time_sec": r["total_time_sec"],
                }
                for r in seed_runs
            ],
        }
        ms = multi_seed_summary[mid]
        print(
            f"  [MultiSeed {mid:30s}] val={ms['mean_val_loss']:.4f}+/-{ms['std_val_loss']:.4f} "
            f"PPL={ms['mean_val_ppl']:.1f}+/-{ms['std_val_ppl']:.1f}"
        )

    return {"calibrated_lrs": cal_lrs, "runs": runs, "multi_seed_summary": multi_seed_summary}


# =============================================================================
# Suite 3: 1B Extended-Horizon Convergence, Power-Law Fit & Layerwise Alignment
# =============================================================================


def _fit_power_law_loss(tokens: list[float], losses: list[float]) -> dict[str, Any]:
    """Fit L(D) = L_inf + A * D^(-alpha) via grid search on L_inf + OLS on log(L - L_inf)."""
    pts = [(t, l) for t, l in zip(tokens, losses) if t > 0 and math.isfinite(l)]
    if len(pts) < 3:
        return {"fitted": False}
    ts = np.array([p[0] for p in pts], dtype=np.float64)
    ls = np.array([p[1] for p in pts], dtype=np.float64)
    log_t = np.log(ts)
    min_l = float(ls.min())
    best: dict[str, Any] = {"r2": -1e9}
    for l_inf in np.linspace(max(1.5, min_l - 4.5), max(1.6, min_l - 0.05), 80):
        diff = ls - l_inf
        if np.any(diff <= 1e-4):
            continue
        log_d = np.log(diff)
        slope, intercept = np.polyfit(log_t, log_d, 1)
        alpha = -float(slope)
        if not (0.01 <= alpha <= 1.5):
            continue
        pred = l_inf + np.exp(intercept + slope * log_t)
        ss_res = float(np.sum((ls - pred) ** 2))
        ss_tot = float(np.sum((ls - np.mean(ls)) ** 2))
        r2 = 1.0 - (ss_res / max(ss_tot, 1e-12))
        if r2 > best["r2"]:
            best = {
                "fitted": True,
                "L_inf": round(float(l_inf), 4),
                "A": round(float(math.exp(intercept)), 3),
                "alpha": round(alpha, 4),
                "r2": round(r2, 4),
            }
    return best if best.get("fitted") else {"fitted": False}


def probe_1b_layerwise_alignment(
    device: torch.device,
    xb: torch.Tensor,
    yb: torch.Tensor,
    *,
    method_id: str,
    lr: float = 0.16,
    opt_overrides: dict[str, Any] | None = None,
    warmup_steps: int = 0,
    train_toks: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Memory-safe 1B layerwise & all-param same-state alignment + update-conversion probe."""
    _release(device)
    h = build_fineweb_method(
        method_id,
        "pythia-1b",
        lr=lr,
        device=device,
        seed=0,
        total_steps=max(100, warmup_steps + 10),
        opt_overrides=opt_overrides,
    )
    opt = h.opt_ap
    assert opt is not None
    h.model.train()

    shadow_tracker: ShadowApolloStateTracker | None = None
    cached_bp: nn.Module | None = None
    if warmup_steps > 0 and train_toks is not None:
        if not opt._is_canonical_apollo_mode:
            shadow_tracker = ShadowApolloStateTracker(
                h.model,
                rank=32,
                include_vocab_lowrank=("_all2d" in method_id),
                seed=0,
            )
            cached_bp = build_pythia_fineweb_model(
                "pythia-1b", precision="fp16", device=torch.device("cpu"), seed=0
            )
        shadow_tail = min(warmup_steps, 10)
        for wi in range(warmup_steps):
            wbx, wby = make_seq_batch(train_toks, wi, batch_size=4, seq_len=256, device=device)
            if shadow_tracker is not None and wi >= (warmup_steps - shadow_tail):
                w_g, _, _ = _extract_pythia_fp16_bp_grads_cpu(
                    "pythia-1b",
                    h.model,
                    opt,
                    wbx[:2, :128],
                    wby[:2, :128],
                    device,
                    need_weights=False,
                    cached_bp_model=cached_bp,
                )
                assert cached_bp is not None
                shadow_tracker.step_from_grads(
                    w_g,
                    {n: p.detach() for n, p in cached_bp.named_parameters()},
                    lr=lr,
                    weight_decay=float(opt.weight_decay),
                )
                del w_g
            h.step_batch(wbx, wby)
            del wbx, wby
        _sync(device)

    # 1. Exact BP reference on compact B=2, T=128 probe batch -> offload all-param grads to CPU BF16
    bp_grads_cpu, _, loss_bp_val = _extract_pythia_fp16_bp_grads_cpu(
        "pythia-1b", h.model, opt, xb, yb, device, cached_bp_model=cached_bp
    )
    if cached_bp is not None:
        del cached_bp
        cached_bp = None
        _release(device)

    # Pre-step snapshot on CPU signed_dtype for opt.layers (legacy layerwise metrics)
    # and exact FP32 effective weights on CPU for non-layer params (embed_in, bias, LayerNorm).
    layer_pid_to_idx = {id(lyr.weight): idx for idx, lyr in enumerate(opt.layers)}
    pid_to_name = {id(p): n for n, p in h.model.named_parameters()}
    pre_raw_cpu = [
        opt.state[lyr.weight]["storage"]
        .detach()
        .view(opt.state[lyr.weight].get("signed_dtype", opt.signed_dtype))
        .cpu()
        .clone()
        for lyr in opt.layers
    ]
    pre_scales = [float(opt.state[lyr.weight]["scale"]) for lyr in opt.layers]
    pre_rs = [
        opt.state[lyr.weight].get("row_shift").detach().cpu().clone()
        if opt.state[lyr.weight].get("row_shift") is not None
        else None
        for lyr in opt.layers
    ]
    pre_other_cpu: dict[str, tuple[nn.Parameter, str, torch.Tensor]] = {}
    for pname, p in h.model.named_parameters():
        if id(p) in layer_pid_to_idx:
            continue
        cat_o = opt._param_category(pname, p)
        pre_other_cpu[pname] = (p, cat_o, opt._effective_param_f32(p).float().cpu())

    with torch.no_grad():
        lg_pre = h.model(xb, use_cache=False).logits
        loss_sr_before = float(F.cross_entropy(lg_pre.reshape(-1, VOCAB_SIZE).float(), yb.reshape(-1)).item())
        del lg_pre

    def _new_pair() -> dict[str, float]:
        return {"dot": 0.0, "na2": 0.0, "nb2": 0.0, "diff2": 0.0}

    def _accum_pair(acc: dict[str, float], ref_t: torch.Tensor, sr_t: torch.Tensor) -> None:
        a = ref_t.detach().float()
        b = sr_t.detach().float()
        acc["dot"] += float((a * b).sum().item())
        acc["na2"] += float((a * a).sum().item())
        acc["nb2"] += float((b * b).sum().item())
        d = b - a
        acc["diff2"] += float((d * d).sum().item())

    def _final_pair(acc: dict[str, float]) -> tuple[float, float, float]:
        na = math.sqrt(max(acc["na2"], 0.0))
        nb = math.sqrt(max(acc["nb2"], 0.0))
        c = acc["dot"] / max(na * nb, 1e-12) if (na > 1e-12 and nb > 1e-12) else 0.0
        re = math.sqrt(max(acc["diff2"], 0.0)) / max(na, 1e-12) if na > 1e-12 else 0.0
        nr = nb / max(na, 1e-12) if na > 1e-12 else 0.0
        return c, re, nr

    # 2. Stream non-destructive pre-rounding updates using live optimizer state
    layer_stats: list[dict[str, Any]] = [
        {"idx": i, "name": opt._layer_names[i], "shape": list(lyr.weight.shape), "cos_pre": 0.0, "cos_opt_pre": 0.0}
        for i, lyr in enumerate(opt.layers)
    ]
    pre_dots = 0.0
    pre_na2 = 0.0
    pre_nb2 = 0.0
    opt_pre_dots = 0.0
    opt_pre_na2 = 0.0
    w_sq_sum = 0.0
    exp_noise_var_sum = 0.0

    upd_pre_glob = _new_pair()
    upd_exp_glob = _new_pair()
    upd_exp_pre_glob = _new_pair()
    upd_ora_glob = _new_pair()
    upd_post_glob = _new_pair()
    cat_upd_pre: dict[str, dict[str, float]] = {}
    cat_upd_exp: dict[str, dict[str, float]] = {}
    cat_upd_ora: dict[str, dict[str, float]] = {}
    cat_upd_post: dict[str, dict[str, float]] = {}
    cat_crd: dict[str, dict[str, float]] = {}
    u_apollo_cpu: dict[str, torch.Tensor] = {}
    clip_weighted_sum = 0.0
    total_clip_elems = 0

    eff_wd = float(opt.weight_decay)
    rk_ref = int(opt.apollo_rank if opt._is_canonical_apollo_mode else 32)
    inc_vocab_ref = (opt.channel_adapt_mode == "apollo_all2d")
    betas_ref = tuple(getattr(opt, "apollo_betas", (0.9, 0.999)))
    eps_ref = float(getattr(opt, "apollo_eps", 1e-6))
    gap_ref = int(getattr(opt, "apollo_update_proj_gap", 200))
    scale_ref = float(getattr(opt, "apollo_scale", 1.0))
    scale_type_ref = str(getattr(opt, "apollo_scale_type", "channel"))
    scale_front_ref = bool(getattr(opt, "apollo_scale_front", False))
    disable_nl_ref = bool(getattr(opt, "apollo_disable_nl", False))
    nl_gamma_ref = float(getattr(opt, "apollo_nl_gamma", 1.01))

    with torch.no_grad():
        for item in opt.iter_pre_rounding_updates(xb, yb):
            p_obj: nn.Parameter = item["param"]
            pname = pid_to_name.get(id(p_obj), str(item["name"]))
            cat = str(item["category"])
            w_cur = item["w_cur"]
            g_sr_desc = item["g_sr_descent"]
            delta_w_pre = item["u_sr_pre"]
            g_bp_cpu = bp_grads_cpu.get(pname)
            g_bp_f = (
                g_bp_cpu.to(device=device, dtype=torch.float32)
                if g_bp_cpu is not None
                else torch.zeros_like(w_cur, dtype=torch.float32)
            )
            w_sq_sum += float(w_cur.square().sum().item())
            exp_noise_var_sum += float(item.get("expected_round_var", 0.0))

            lidx = layer_pid_to_idx.get(id(p_obj))
            if lidx is not None:
                dot = float((g_sr_desc * g_bp_f).sum().item())
                na2 = float(g_sr_desc.square().sum().item())
                nb2 = float(g_bp_f.square().sum().item())
                cos_pre = dot / max(math.sqrt(na2 * nb2), 1e-12)
                pre_dots += dot
                pre_na2 += na2
                pre_nb2 += nb2

                dot_opt = float((delta_w_pre * (-g_bp_f)).sum().item())
                na2_opt = float(delta_w_pre.square().sum().item())
                cos_opt_pre = dot_opt / max(math.sqrt(na2_opt * nb2), 1e-12)
                opt_pre_dots += dot_opt
                opt_pre_na2 += na2_opt
                layer_stats[lidx]["cos_pre"] = round(cos_pre, 4)
                layer_stats[lidx]["cos_opt_pre"] = round(cos_opt_pre, 4)

            if shadow_tracker is not None and pname in shadow_tracker.states:
                u_ap = shadow_tracker.evaluate_or_step(
                    pname, g_bp_f, w_cur, lr=float(lr), weight_decay=eff_wd, dry_run=True
                )
            elif opt._is_canonical_apollo_mode:
                w_st_p = opt.state.get(p_obj)
                ln_st_p = opt._ln_adam_state.get(p_obj)
                if w_st_p is not None and w_st_p.get("ap_canonical"):
                    u_ap = apollo_lowrank_update(
                        g_bp_f,
                        w_st_p["ap_m"],
                        w_st_p["ap_v"],
                        None if disable_nl_ref else w_st_p.get("ap_nl_prev"),
                        step_zero_idx=int(w_st_p.get("ap_step", 0)),
                        base_seed=int(w_st_p["ap_seed"]),
                        lr=float(lr),
                        weight_decay=eff_wd,
                        w_cur=w_cur,
                        rank=int(opt.apollo_rank),
                        betas=betas_ref,
                        eps=eps_ref,
                        scale=scale_ref,
                        scale_type=scale_type_ref,
                        update_proj_gap=gap_ref,
                        proj_type="std",
                        scale_front=scale_front_ref,
                        disable_nl=disable_nl_ref,
                        nl_gamma=nl_gamma_ref,
                        correct_bias=True,
                        apply_wd=bool(p_obj.ndim >= 2),
                        dry_run=True,
                    )
                elif w_st_p is not None and w_st_p.get("adam_canonical"):
                    u_ap = apollo_regular_adamw_update(
                        g_bp_f,
                        w_st_p["adam_m"],
                        w_st_p["adam_v"],
                        step_one_idx=int(w_st_p.get("adam_step", 0)) + 1,
                        lr=float(lr),
                        weight_decay=eff_wd,
                        w_cur=w_cur,
                        betas=betas_ref,
                        eps=eps_ref,
                        correct_bias=True,
                        apply_wd=bool(p_obj.ndim >= 2),
                        m_sign=-1.0,
                        dry_run=True,
                    )
                elif w_st_p is not None and "b_adam_m" in w_st_p:
                    u_ap = apollo_regular_adamw_update(
                        g_bp_f,
                        w_st_p["b_adam_m"],
                        w_st_p["b_adam_v"],
                        step_one_idx=int(w_st_p.get("b_adam_step", 0)) + 1,
                        lr=float(lr),
                        weight_decay=eff_wd,
                        w_cur=w_cur,
                        betas=betas_ref,
                        eps=eps_ref,
                        correct_bias=True,
                        apply_wd=False,
                        m_sign=-1.0,
                        dry_run=True,
                    )
                elif ln_st_p is not None:
                    u_ap = apollo_regular_adamw_update(
                        g_bp_f,
                        ln_st_p["m"],
                        ln_st_p["v"],
                        step_one_idx=int(ln_st_p.get("step", 0)) + 1,
                        lr=float(lr),
                        weight_decay=eff_wd,
                        w_cur=w_cur,
                        betas=betas_ref,
                        eps=eps_ref,
                        correct_bias=True,
                        apply_wd=False,
                        m_sign=-1.0,
                        dry_run=True,
                    )
                else:
                    u_ap = apollo_regular_adamw_update(
                        g_bp_f,
                        torch.zeros_like(w_cur),
                        torch.zeros_like(w_cur),
                        step_one_idx=opt._step_counter + 1,
                        lr=float(lr),
                        weight_decay=eff_wd,
                        w_cur=w_cur,
                        betas=betas_ref,
                        eps=eps_ref,
                        correct_bias=True,
                        apply_wd=bool(p_obj.ndim >= 2),
                        m_sign=1.0,
                        dry_run=True,
                    )
            else:
                if is_apollo_lowrank_2d(pname, p_obj.shape, rk_ref, include_vocab=inc_vocab_ref):
                    _rp, lr_sh, _nd, _ca = apollo_proj_spec((int(p_obj.shape[0]), int(p_obj.shape[1])), rk_ref)
                    w_st_p = opt.state.get(p_obj)
                    b_seed = int(w_st_p["ap_seed"]) if (w_st_p is not None and "ap_seed" in w_st_p) else int(opt.seed)
                    u_ap = apollo_lowrank_update(
                        g_bp_f,
                        torch.zeros(lr_sh, device=device, dtype=torch.float32),
                        torch.zeros(lr_sh, device=device, dtype=torch.float32),
                        torch.full((1,), -1.0, device=device, dtype=torch.float32),
                        step_zero_idx=0,
                        base_seed=b_seed,
                        lr=float(lr),
                        weight_decay=eff_wd,
                        w_cur=w_cur,
                        rank=rk_ref,
                        betas=betas_ref,
                        eps=eps_ref,
                        scale=scale_ref,
                        scale_type=scale_type_ref,
                        update_proj_gap=gap_ref,
                        proj_type="std",
                        scale_front=scale_front_ref,
                        disable_nl=disable_nl_ref,
                        nl_gamma=nl_gamma_ref,
                        correct_bias=True,
                        apply_wd=True,
                        dry_run=True,
                    )
                else:
                    u_ap = apollo_regular_adamw_update(
                        g_bp_f,
                        torch.zeros_like(w_cur),
                        torch.zeros_like(w_cur),
                        step_one_idx=1,
                        lr=float(lr),
                        weight_decay=eff_wd,
                        w_cur=w_cur,
                        betas=betas_ref,
                        eps=eps_ref,
                        correct_bias=True,
                        apply_wd=bool(p_obj.ndim >= 2),
                        m_sign=1.0,
                        dry_run=True,
                    )

            e_dw_p, clip_f_p = opt.compute_expected_post_rounding_delta(p_obj, w_cur, delta_w_pre)
            n_el_p = int(w_cur.numel())
            clip_weighted_sum += float(clip_f_p) * float(n_el_p)
            total_clip_elems += n_el_p
            _accum_pair(upd_pre_glob, u_ap, delta_w_pre)
            _accum_pair(upd_exp_glob, u_ap, e_dw_p)
            _accum_pair(upd_exp_pre_glob, delta_w_pre, e_dw_p)
            _accum_pair(cat_upd_pre.setdefault(cat, _new_pair()), u_ap, delta_w_pre)
            _accum_pair(cat_upd_exp.setdefault(cat, _new_pair()), u_ap, e_dw_p)
            _accum_pair(cat_crd.setdefault(cat, _new_pair()), g_bp_f, g_sr_desc)
            u_apollo_cpu[pname] = u_ap.detach().to(torch.bfloat16).cpu()
            del delta_w_pre, g_sr_desc, w_cur, e_dw_p
            item["u_sr_pre"] = torch.empty(0)
            item["g_sr_descent"] = torch.empty(0)

            u_sr_ora = item["oracle_fn"](g_bp_f)
            _accum_pair(upd_ora_glob, u_ap, u_sr_ora)
            _accum_pair(cat_upd_ora.setdefault(cat, _new_pair()), u_ap, u_sr_ora)
            del g_bp_f, u_ap, u_sr_ora, item
            if p_obj.numel() > 20_000_000:
                if device.type == "mps":
                    torch.mps.empty_cache()
                elif device.type == "cuda":
                    torch.cuda.empty_cache()

    bp_grads_cpu_lin: dict[int, torch.Tensor] = {
        idx: bp_grads_cpu[f"{opt._layer_names[idx]}.weight"]
        for idx in range(len(opt.layers))
        if f"{opt._layer_names[idx]}.weight" in bp_grads_cpu
    }
    del bp_grads_cpu, shadow_tracker
    _release(device)

    # 3. Execute 1 real step and compare post-rounding storage diff vs -g_bp & U_APOLLO
    h.step_batch(xb, yb)
    _sync(device)

    with torch.no_grad():
        h.model.eval()
        lg_after = h.model(xb, use_cache=False).logits
        loss_sr_after = float(F.cross_entropy(lg_after.reshape(-1, VOCAB_SIZE).float(), yb.reshape(-1)).item())
        del lg_after

    post_dots = 0.0
    post_na2 = 0.0
    post_nb2 = 0.0
    total_elems = 0
    changed_elems = 0
    sat_elems = 0
    by_cat: dict[str, list[int]] = {}
    for idx, lyr in enumerate(opt.layers):
        lname = opt._layer_names[idx]
        pname = f"{lname}.weight"
        g_bp_cpu = bp_grads_cpu_lin.get(idx)
        st = opt.state[lyr.weight]
        w_eff_sdt_p: torch.dtype = st.get("signed_dtype", opt.signed_dtype)
        post_raw = st["storage"]
        pre_s = pre_raw_cpu[idx].to(device)
        chg = int((post_raw.view(w_eff_sdt_p) != pre_s).sum().item())
        n_el = int(post_raw.numel())
        total_elems += n_el
        changed_elems += chg

        pre_f = pre_s.view(post_raw.dtype).float() * pre_scales[idx]
        if pre_rs[idx] is not None:
            pre_f = pre_f * torch.exp2(pre_rs[idx].to(device).float()).unsqueeze(1)
        post_f = post_raw.float() * float(st["scale"])
        rs_post = st.get("row_shift")
        if rs_post is not None:
            post_f = post_f * torch.exp2(rs_post.float()).unsqueeze(1)
        lim_thr = float(st["lim"]) * 0.999
        sat_elems += int((post_raw.float().abs() >= lim_thr).sum().item())

        delta_w = post_f - pre_f
        if g_bp_cpu is not None:
            g_bp_f = g_bp_cpu.to(device=device, dtype=torch.float32)
            dot_p = float((delta_w * (-g_bp_f)).sum().item())
            na2_p = float(delta_w.square().sum().item())
            nb2_p = float(g_bp_f.square().sum().item())
            cos_post = dot_p / max(math.sqrt(na2_p * nb2_p), 1e-12)
            post_dots += dot_p
            post_na2 += na2_p
            post_nb2 += nb2_p
            del g_bp_f
        else:
            cos_post = 0.0

        u_ap_cpu = u_apollo_cpu.get(pname)
        if u_ap_cpu is not None:
            u_ap_d = u_ap_cpu.to(device=device, dtype=torch.float32)
            p_cat = opt._param_category(pname, lyr.weight)
            _accum_pair(upd_post_glob, u_ap_d, delta_w)
            _accum_pair(cat_upd_post.setdefault(p_cat, _new_pair()), u_ap_d, delta_w)
            del u_ap_d

        cat = (
            "attn_qkv"
            if "query_key_value" in lname
            else ("attn_out" if "attention.dense" in lname else ("mlp_fc1" if "dense_h_to_4h" in lname else ("mlp_fc2" if "dense_4h_to_h" in lname else "lm_head")))
        )
        c_rec = by_cat.setdefault(cat, [0, 0])
        c_rec[0] += chg
        c_rec[1] += n_el
        if idx < len(layer_stats):
            layer_stats[idx]["cos_post"] = round(cos_post, 4)
            layer_stats[idx]["update_cov"] = round(chg / max(n_el, 1), 4)
        del pre_s, pre_f, post_f, delta_w

    for pname, (p_obj, cat_o, pre_o_cpu) in pre_other_cpu.items():
        u_ap_cpu = u_apollo_cpu.get(pname)
        if u_ap_cpu is None:
            continue
        delta_o = opt._effective_param_f32(p_obj) - pre_o_cpu.to(device=device, dtype=torch.float32)
        u_ap_d = u_ap_cpu.to(device=device, dtype=torch.float32)
        _accum_pair(upd_post_glob, u_ap_d, delta_o)
        _accum_pair(cat_upd_post.setdefault(cat_o, _new_pair()), u_ap_d, delta_o)
        del delta_o, u_ap_d

    h.cleanup()
    del h, pre_raw_cpu, pre_other_cpu, bp_grads_cpu_lin, u_apollo_cpu
    _release(device)

    global_cos_credit = pre_dots / max(math.sqrt(pre_na2 * pre_nb2), 1e-12)
    global_cos_opt_pre = opt_pre_dots / max(math.sqrt(opt_pre_na2 * pre_nb2), 1e-12)
    global_cos_post = post_dots / max(math.sqrt(post_na2 * post_nb2), 1e-12)
    w_norm = math.sqrt(max(w_sq_sum, 1e-12))

    upd_pre_c, upd_pre_re, upd_pre_nr = _final_pair(upd_pre_glob)
    upd_exp_c, upd_exp_re, upd_exp_nr = _final_pair(upd_exp_glob)
    exp_pre_c, exp_pre_re, exp_pre_nr = _final_pair(upd_exp_pre_glob)
    upd_post_c, upd_post_re, upd_post_nr = _final_pair(upd_post_glob)
    upd_ora_c, upd_ora_re, upd_ora_nr = _final_pair(upd_ora_glob)
    clip_rate_glob = clip_weighted_sum / max(float(total_clip_elems), 1.0)
    upd_by_cat: dict[str, dict[str, float]] = {}
    for cat_k in sorted(cat_upd_pre.keys()):
        c_p, re_p, nr_p = _final_pair(cat_upd_pre[cat_k])
        c_e, re_e, nr_e = _final_pair(cat_upd_exp[cat_k])
        c_o, re_o, _ = _final_pair(cat_upd_ora[cat_k])
        c_ps, re_ps, _ = _final_pair(cat_upd_post[cat_k]) if cat_k in cat_upd_post else (c_p, re_p, nr_p)
        c_cr, _, _ = _final_pair(cat_crd[cat_k])
        upd_by_cat[cat_k] = {
            "cos_update_pre": round(c_p, 6),
            "relative_error_update_pre": round(re_p, 6),
            "cos_update_expected_post": round(c_e, 6),
            "relative_error_update_expected_post": round(re_e, 6),
            "update_norm_ratio_expected_post": round(nr_e, 6),
            "cos_update_post": round(c_ps, 6),
            "relative_error_update_post": round(re_ps, 6),
            "cos_update_oracle_grad": round(c_o, 6),
            "relative_error_update_oracle_grad": round(re_o, 6),
            "cos_credit": round(c_cr, 6),
            "update_norm_ratio_pre": round(nr_p, 6),
        }

    return {
        "method_id": method_id,
        "global_cos_pre": round(global_cos_credit, 4),
        "global_cos_credit": round(global_cos_credit, 4),
        "global_cos_opt_pre_round": round(global_cos_opt_pre, 4),
        "global_cos_post": round(global_cos_post, 4),
        "cos_update_pre": round(upd_pre_c, 6),
        "relative_error_update_pre": round(upd_pre_re, 6),
        "update_norm_ratio_pre": round(upd_pre_nr, 6),
        "cos_update_expected_post": round(upd_exp_c, 6),
        "relative_error_update_expected_post": round(upd_exp_re, 6),
        "update_norm_ratio_expected_post": round(upd_exp_nr, 6),
        "cos_expected_vs_pre": round(exp_pre_c, 6),
        "relative_error_expected_vs_pre": round(exp_pre_re, 6),
        "norm_ratio_expected_vs_pre": round(exp_pre_nr, 6),
        "pre_round_clip_rate": round(clip_rate_glob, 6),
        "cos_update_post": round(upd_post_c, 6),
        "relative_error_update_post": round(upd_post_re, 6),
        "update_norm_ratio_post": round(upd_post_nr, 6),
        "cos_update_oracle_grad": round(upd_ora_c, 6),
        "relative_error_update_oracle_grad": round(upd_ora_re, 6),
        "update_norm_ratio_oracle_grad": round(upd_ora_nr, 6),
        "update_metrics_by_category": upd_by_cat,
        "first_order_descent_dot": round(opt_pre_dots, 6),
        "realized_descent_dot": round(post_dots, 6),
        "relative_update_norm_pre": round(math.sqrt(opt_pre_na2) / w_norm, 6),
        "relative_update_norm_post": round(math.sqrt(post_na2) / w_norm, 6),
        "expected_rounding_noise_var": round(exp_noise_var_sum, 6),
        "one_step_loss_before": round(loss_sr_before, 5),
        "one_step_loss_after": round(loss_sr_after, 5),
        "one_step_loss_delta": round(loss_sr_after - loss_sr_before, 5),
        "bp_batch_loss": round(loss_bp_val, 5),
        "parameter_update_coverage": round(changed_elems / max(total_elems, 1), 5),
        "zero_update_rate": round(1.0 - changed_elems / max(total_elems, 1), 5),
        "weight_saturation_rate": round(sat_elems / max(total_elems, 1), 6),
        "coverage_by_category": {k: round(v[0] / max(v[1], 1), 4) for k, v in by_cat.items()},
        "layerwise": layer_stats,
    }


def run_suite3_long_horizon(
    data: dict[str, Any],
    device: torch.device,
    *,
    profile: str,
    cal_lrs: dict[str, float] | None = None,
    reuse_s3: dict[str, Any] | None = None,
) -> dict[str, Any]:
    print("\n=== Suite 3: 1B Extended-Horizon Matched-Token Convergence, Power-Law Fit & 1B Alignment Audit ===")
    tr_toks: torch.Tensor = data["train"]
    x_va, y_va = make_eval_sequences(data["val"], seq_len=256)
    x_te, y_te = make_eval_sequences(data["test"], seq_len=256)
    full_val_always = profile != "quick"

    if profile == "quick":
        steps_u, eval_ev_u = 20, 10
    elif profile == "long":
        steps_u, eval_ev_u = 1000, 200
    else:
        # Strictly matched 300 steps @ B=4, T=256, grad_accum=1 => 307,200 tokens for ALL methods
        steps_u, eval_ev_u = 300, 50

    lr_4p_fp16 = (cal_lrs or {}).get("sr_ulp_4pillar_fp16_anneal", 0.12)
    lr_4p_fp16_ad = (cal_lrs or {}).get("sr_ulp_4pillar_fp16_adamw_anneal", 2e-4)
    lr_4p_fp16_ap = (cal_lrs or {}).get("sr_ulp_4pillar_fp16_apollo_anneal", 2e-4)
    lr_4p_fp16_act8 = (cal_lrs or {}).get("sr_ulp_4pillar_fp16_act8_anneal", 0.12)
    lr_4p = (cal_lrs or {}).get("sr_ulp_4pillar_fp8_anneal", 0.12)
    lr_4p_ema = (cal_lrs or {}).get("sr_ulp_4pillar_fp8_ema_anneal", 0.12)
    lr_4p_ad = (cal_lrs or {}).get("sr_ulp_4pillar_fp8_adamw_anneal", 2e-4)
    lr_4p_ap = (cal_lrs or {}).get("sr_ulp_4pillar_fp8_apollo_anneal", 2e-4)
    lr_stream = (cal_lrs or {}).get("sr_ulp_streaming_fp8_anneal", 0.12)
    lr_sdfa = (cal_lrs or {}).get("sr_ulp_sdfa_subspace_fp8_anneal", 0.025)
    lr_bp = (cal_lrs or {}).get("bp_adamw_fp16", 2e-4)
    lr_bp_wide = (cal_lrs or {}).get("bp_adamw_fp16_wide_mom", 2e-4)
    lr_eco = (cal_lrs or {}).get("eco_fp8", 2e-4)
    lr_ap = (cal_lrs or {}).get("apollo_fp16", 2e-4)
    lr_ap_pure = (cal_lrs or {}).get("lowrank_all2d_fp16", (cal_lrs or {}).get("apollo_pure_fp16", 2e-4))

    prev_runs = (reuse_s3 or {}).get("runs", {})
    prev_pw = (reuse_s3 or {}).get("power_laws", {})
    prev_al = (reuse_s3 or {}).get("alignment_1b", {})
    runs: dict[str, Any] = {}
    power_laws: dict[str, Any] = {}

    for mid, lr_u in [
        ("sr_ulp_4pillar_fp16_anneal", lr_4p_fp16),
        ("sr_ulp_4pillar_fp16_adamw_anneal", lr_4p_fp16_ad),
        ("sr_ulp_4pillar_fp16_apollo_anneal", lr_4p_fp16_ap),
        ("sr_ulp_4pillar_fp16_act8_anneal", lr_4p_fp16_act8),
        ("sr_ulp_4pillar_fp8_anneal", lr_4p),
        ("sr_ulp_4pillar_fp8_ema_anneal", lr_4p_ema),
        ("sr_ulp_4pillar_fp8_adamw_anneal", lr_4p_ad),
        ("sr_ulp_4pillar_fp8_apollo_anneal", lr_4p_ap),
        ("sr_ulp_streaming_fp8_anneal", lr_stream),
        ("sr_ulp_sdfa_subspace_fp8_anneal", lr_sdfa),
        ("bp_adamw_fp16", lr_bp),
        ("bp_adamw_fp16_wide_mom", lr_bp_wide),
        ("eco_fp8", lr_eco),
        ("apollo_fp16", lr_ap),
        ("lowrank_all2d_fp16", lr_ap_pure),
    ]:
        if isinstance(prev_runs.get(mid), dict) and prev_runs[mid]:
            runs[mid] = prev_runs[mid]
            power_laws[mid] = prev_pw.get(mid) or _fit_power_law_loss(
                [p["tokens"] for p in runs[mid]["trajectory"]],
                [p["val_loss"] for p in runs[mid]["trajectory"]],
            )
            print(
                f"  [Reuse S3 {mid:32s}] tok={runs[mid]['total_tokens']:,} "
                f"val={runs[mid]['final_val_loss']:.4f} PPL={runs[mid]['final_val_ppl']:.2f}"
            )
            continue
        is_fp8_weights = (mid == "eco_fp8") or ("fp8" in mid and "fp16" not in mid)
        res = _run_training_trajectory(
            mid,
            "pythia-1b",
            lr_u,
            tr_toks,
            x_va,
            y_va,
            x_te,
            y_te,
            device,
            batch_size=4,
            seq_len=256,
            total_steps=steps_u,
            eval_every=eval_ev_u,
            fast_val_seqs=32,
            full_val_always=full_val_always,
            seed=0,
            grad_accum=1,
            record_e8m0=is_fp8_weights,
        )
        runs[mid] = res
        toks = [p["tokens"] for p in res["trajectory"]]
        vals = [p["val_loss"] for p in res["trajectory"]]
        power_laws[mid] = _fit_power_law_loss(toks, vals)
        print(f"  [PowerLaw {mid:30s}] {power_laws[mid]}")

    align_specs = [
        ("sr_ulp_4pillar_fp16_anneal", lr_4p_fp16),
        ("sr_ulp_4pillar_fp16_adamw_anneal", lr_4p_fp16_ad),
        ("sr_ulp_4pillar_fp16_apollo_anneal", lr_4p_fp16_ap),
        ("sr_ulp_4pillar_fp16_act8_anneal", lr_4p_fp16_act8),
        ("sr_ulp_4pillar_fp8_anneal", lr_4p),
        ("sr_ulp_4pillar_fp8_ema_anneal", lr_4p_ema),
        ("sr_ulp_4pillar_fp8_adamw_anneal", lr_4p_ad),
        ("sr_ulp_4pillar_fp8_apollo_anneal", lr_4p_ap),
        ("sr_ulp_streaming_fp8_anneal", lr_stream),
        ("sr_ulp_sdfa_subspace_fp8_anneal", lr_sdfa),
    ]
    alignment: dict[str, Any] = {}
    missing_align = [mid for mid, _ in align_specs if not (isinstance(prev_al.get(mid), dict) and prev_al[mid])]
    if missing_align:
        xb_p, yb_p = make_seq_batch(tr_toks, 0, batch_size=2, seq_len=128, device=device)
    else:
        xb_p = yb_p = None
    for mid, lr_u in align_specs:
        if isinstance(prev_al.get(mid), dict) and prev_al[mid]:
            alignment[mid] = prev_al[mid]
        else:
            assert xb_p is not None and yb_p is not None
            alignment[mid] = probe_1b_layerwise_alignment(device, xb_p, yb_p, method_id=mid, lr=lr_u)
    if xb_p is not None:
        del xb_p, yb_p
        _release(device)
    for k, v in alignment.items():
        print(
            f"  [1B Align {k:32s}] cos_pre={v['global_cos_pre']:+.4f} cos_post={v['global_cos_post']:+.4f} "
            f"cov={v['parameter_update_coverage']:.4f} by_cat={v['coverage_by_category']}"
        )

    return {"runs": runs, "power_laws": power_laws, "alignment_1b": alignment}


# =============================================================================
# Suite 4: Model-Size Scaling Law (70M -> 160M -> 410M -> 1.01B)
# =============================================================================


def run_suite4_scaling_law(
    data: dict[str, Any],
    device: torch.device,
    *,
    profile: str,
    reuse_1b: dict[str, Any] | None = None,
    reuse_s4: dict[str, Any] | None = None,
) -> dict[str, Any]:
    print("\n=== Suite 4: FineWeb-Edu Model-Size Scaling Law (70M -> 160M -> 410M -> 1.01B) ===")
    tr_toks: torch.Tensor = data["train"]
    x_va, y_va = make_eval_sequences(data["val"], seq_len=256)
    x_te, y_te = make_eval_sequences(data["test"], seq_len=256)

    steps = 30 if profile == "quick" else 100
    eval_ev = 15 if profile == "quick" else 25
    full_val_always = profile != "quick"
    scales = ("pythia-70m", "pythia-160m", "pythia-410m", "pythia-1b")
    out: dict[str, Any] = {}

    for sc in scales:
        prev_sc = (reuse_s4 or {}).get(sc, {})
        row: dict[str, Any] = {}
        for mid, lr_u in [
            ("sr_ulp_4pillar_fp16_anneal", 0.12),
            ("sr_ulp_4pillar_fp8_anneal", 0.12),
            ("sr_ulp_4pillar_fp8_adamw_anneal", 2e-4),
            ("sr_ulp_4pillar_fp8_apollo_anneal", 2e-4),
            ("bp_adamw_fp16", 2e-4),
        ]:
            if isinstance(prev_sc.get(mid), dict) and prev_sc[mid]:
                row[mid] = prev_sc[mid]
                continue
            if (
                sc == "pythia-1b"
                and reuse_1b
                and isinstance(reuse_1b.get(mid), dict)
                and reuse_1b[mid].get("lr") == lr_u
            ):
                row[mid] = reuse_1b[mid]
                continue
            row[mid] = _run_training_trajectory(
                mid,
                sc,
                lr_u,
                tr_toks,
                x_va,
                y_va,
                x_te,
                y_te,
                device,
                batch_size=4,
                seq_len=256,
                total_steps=steps,
                eval_every=eval_ev,
                fast_val_seqs=32,
                full_val_always=full_val_always,
                seed=0,
            )
        out[sc] = row
    return out


# =============================================================================
# Suite 5: 1B Width-Scaling/Init & Zero-State Batch-Size Ablations
# =============================================================================


def run_suite5_ablations(
    data: dict[str, Any],
    device: torch.device,
    *,
    profile: str,
    reuse_s5: dict[str, Any] | None = None,
) -> dict[str, Any]:
    tr_toks: torch.Tensor = data["train"]
    x_va, y_va = make_eval_sequences(data["val"], seq_len=256)
    x_te, y_te = make_eval_sequences(data["test"], seq_len=256)
    full_val_always = profile != "quick"
    n_tok_iso = 32_768 if profile == "quick" else 65_536

    if (
        isinstance(reuse_s5, dict)
        and reuse_s5.get("init_ablation")
        and reuse_s5.get("w_rms_scaling_ablation")
        and reuse_s5.get("w_rms_alignment_probe")
        and reuse_s5.get("batch_size_iso_tokens")
    ):
        print("\n=== Suite 5: Reusing existing 1B init/w_rms/batch ablations + checking channel_adapt_ablation ===")
        init_ablation = reuse_s5["init_ablation"]
        w_rms_scaling_ablation = reuse_s5["w_rms_scaling_ablation"]
        w_rms_alignment_probe = reuse_s5["w_rms_alignment_probe"]
        bs_ablation = reuse_s5["batch_size_iso_tokens"]
        prev_ch = reuse_s5.get("channel_adapt_ablation", {})
        ch_ablation: dict[str, Any] = {
            "zero_state_row_rms": init_ablation["wang_smallinit"],
        }
        for ch_key, ch_mid, ch_lr in [
            ("zero_state_col_row_rms", "sr_ulp_4pillar_fp8_colrms_anneal", 0.12),
            ("sublinear_row_rms_ema", "sr_ulp_4pillar_fp8_ema_anneal", 0.12),
            ("sublinear_sketch_apollo_r16", "sr_ulp_4pillar_fp8_apollo_anneal", 2e-4),
            ("stateful_adamw_bf16", "sr_ulp_4pillar_fp8_adamw_anneal", 2e-4),
        ]:
            if isinstance(prev_ch.get(ch_key), dict) and prev_ch[ch_key]:
                ch_ablation[ch_key] = prev_ch[ch_key]
            else:
                ch_ablation[ch_key] = _run_training_trajectory(
                    ch_mid,
                    "pythia-1b",
                    ch_lr,
                    tr_toks,
                    x_va,
                    y_va,
                    x_te,
                    y_te,
                    device,
                    batch_size=4,
                    seq_len=256,
                    total_steps=n_tok_iso // 1024,
                    eval_every=max(16, (n_tok_iso // 1024) // 2),
                    fast_val_seqs=32,
                    full_val_always=full_val_always,
                    init_mode="wang",
                )
        out_s5 = {
            "init_ablation": init_ablation,
            "w_rms_scaling_ablation": w_rms_scaling_ablation,
            "w_rms_alignment_probe": w_rms_alignment_probe,
            "batch_size_iso_tokens": bs_ablation,
            "channel_adapt_ablation": ch_ablation,
        }
        for passthrough_k in ("apollo_rank_ablation", "td_lr_ablation"):
            if isinstance(reuse_s5.get(passthrough_k), dict) and reuse_s5[passthrough_k]:
                out_s5[passthrough_k] = reuse_s5[passthrough_k]
        if isinstance(reuse_s5.get("apollo_scaling_reconciliation"), dict) and reuse_s5["apollo_scaling_reconciliation"]:
            out_s5["apollo_scaling_reconciliation"] = reuse_s5["apollo_scaling_reconciliation"]
        if isinstance(reuse_s5.get("apollo_moment_ablation"), dict) and reuse_s5["apollo_moment_ablation"]:
            out_s5["apollo_moment_ablation"] = reuse_s5["apollo_moment_ablation"]
        else:
            out_s5["apollo_moment_ablation"] = run_apollo_moment_precision_ablation(
                data,
                device,
                profile=profile,
                existing_reconcile=out_s5.get("apollo_scaling_reconciliation"),
            )
        if isinstance(reuse_s5.get("fp8_expected_update_verification"), dict) and reuse_s5["fp8_expected_update_verification"]:
            out_s5["fp8_expected_update_verification"] = reuse_s5["fp8_expected_update_verification"]
        else:
            out_s5["fp8_expected_update_verification"] = run_fp8_expected_update_verification(
                data, device, profile=profile
            )
        if isinstance(reuse_s5.get("skip_sdfa_ablation"), dict) and reuse_s5["skip_sdfa_ablation"]:
            out_s5["skip_sdfa_ablation"] = reuse_s5["skip_sdfa_ablation"]
        else:
            out_s5["skip_sdfa_ablation"] = run_skip_sdfa_ablation(
                data, device, profile=profile, reuse_existing=reuse_s5.get("skip_sdfa_ablation")
            )
        return out_s5
    print("\n=== Suite 5: 1B Width-Scaling/Init, w_rms Floor & Zero-State Microbatch Ablations ===")
    # 1. Init mode ablation: Wang/SmallInit vs std=0.02 (both with fan-in w_rms bounds)
    init_ablation = {
        "wang_smallinit": _run_training_trajectory(
            "sr_ulp_4pillar_fp8_anneal",
            "pythia-1b",
            0.12,
            tr_toks,
            x_va,
            y_va,
            x_te,
            y_te,
            device,
            batch_size=4,
            seq_len=256,
            total_steps=n_tok_iso // 1024,
            eval_every=max(16, (n_tok_iso // 1024) // 2),
            fast_val_seqs=32,
            full_val_always=full_val_always,
            init_mode="wang",
            opt_overrides={"w_rms_scaling": "fan_in"},
        ),
        "std002_legacy": _run_training_trajectory(
            "sr_ulp_4pillar_fp8_anneal",
            "pythia-1b",
            0.12,
            tr_toks,
            x_va,
            y_va,
            x_te,
            y_te,
            device,
            batch_size=4,
            seq_len=256,
            total_steps=n_tok_iso // 1024,
            eval_every=max(16, (n_tok_iso // 1024) // 2),
            fast_val_seqs=32,
            full_val_always=full_val_always,
            init_mode="std002",
            opt_overrides={"w_rms_scaling": "fan_in"},
        ),
    }

    # 2. Pure single-factor width-scaling w_rms ablation under identical Wang init (0.35/sqrt(I) vs legacy 0.03)
    w_rms_scaling_ablation = {
        "fan_in_035_sqrt_d": init_ablation["wang_smallinit"],
        "legacy_fixed_003": _run_training_trajectory(
            "sr_ulp_4pillar_fp8_anneal",
            "pythia-1b",
            0.12,
            tr_toks,
            x_va,
            y_va,
            x_te,
            y_te,
            device,
            batch_size=4,
            seq_len=256,
            total_steps=n_tok_iso // 1024,
            eval_every=max(16, (n_tok_iso // 1024) // 2),
            fast_val_seqs=32,
            full_val_always=full_val_always,
            init_mode="wang",
            opt_overrides={"w_rms_scaling": "legacy_fixed"},
        ),
    }
    xb_p, yb_p = make_seq_batch(tr_toks, 0, batch_size=2, seq_len=128, device=device)
    w_rms_alignment_probe = {
        "fan_in_035_sqrt_d": probe_1b_layerwise_alignment(
            device,
            xb_p,
            yb_p,
            method_id="sr_ulp_4pillar_fp8_anneal",
            lr=0.12,
            opt_overrides={"w_rms_scaling": "fan_in"},
        ),
        "legacy_fixed_003": probe_1b_layerwise_alignment(
            device,
            xb_p,
            yb_p,
            method_id="sr_ulp_4pillar_fp8_anneal",
            lr=0.12,
            opt_overrides={"w_rms_scaling": "legacy_fixed"},
        ),
    }
    del xb_p, yb_p
    _release(device)

    # 3. Iso-token batch-size variance ablation (zero-state without grad_accum)
    bs_ablation: dict[str, Any] = {}
    for bs in (1, 4, 8):
        if bs == 4:
            bs_ablation["B_4"] = init_ablation["wang_smallinit"]
            continue
        steps_b = max(4, n_tok_iso // (bs * 256))
        bs_ablation[f"B_{bs}"] = _run_training_trajectory(
            "sr_ulp_4pillar_fp8_anneal",
            "pythia-1b",
            0.12,
            tr_toks,
            x_va,
            y_va,
            x_te,
            y_te,
            device,
            batch_size=bs,
            seq_len=256,
            total_steps=steps_b,
            eval_every=max(4, steps_b // 2),
            fast_val_seqs=32,
            full_val_always=full_val_always,
            init_mode="wang",
        )
    ch_ablation = {
        "zero_state_row_rms": init_ablation["wang_smallinit"],
        "zero_state_col_row_rms": _run_training_trajectory(
            "sr_ulp_4pillar_fp8_colrms_anneal",
            "pythia-1b",
            0.12,
            tr_toks,
            x_va,
            y_va,
            x_te,
            y_te,
            device,
            batch_size=4,
            seq_len=256,
            total_steps=n_tok_iso // 1024,
            eval_every=max(16, (n_tok_iso // 1024) // 2),
            fast_val_seqs=32,
            full_val_always=full_val_always,
            init_mode="wang",
        ),
        "sublinear_row_rms_ema": _run_training_trajectory(
            "sr_ulp_4pillar_fp8_ema_anneal",
            "pythia-1b",
            0.12,
            tr_toks,
            x_va,
            y_va,
            x_te,
            y_te,
            device,
            batch_size=4,
            seq_len=256,
            total_steps=n_tok_iso // 1024,
            eval_every=max(16, (n_tok_iso // 1024) // 2),
            fast_val_seqs=32,
            full_val_always=full_val_always,
            init_mode="wang",
        ),
        "sublinear_sketch_apollo_r16": _run_training_trajectory(
            "sr_ulp_4pillar_fp8_apollo_anneal",
            "pythia-1b",
            2e-4,
            tr_toks,
            x_va,
            y_va,
            x_te,
            y_te,
            device,
            batch_size=4,
            seq_len=256,
            total_steps=n_tok_iso // 1024,
            eval_every=max(16, (n_tok_iso // 1024) // 2),
            fast_val_seqs=32,
            full_val_always=full_val_always,
            init_mode="wang",
        ),
        "stateful_adamw_bf16": _run_training_trajectory(
            "sr_ulp_4pillar_fp8_adamw_anneal",
            "pythia-1b",
            2e-4,
            tr_toks,
            x_va,
            y_va,
            x_te,
            y_te,
            device,
            batch_size=4,
            seq_len=256,
            total_steps=n_tok_iso // 1024,
            eval_every=max(16, (n_tok_iso // 1024) // 2),
            fast_val_seqs=32,
            full_val_always=full_val_always,
            init_mode="wang",
        ),
    }
    ap_reconcile = run_apollo_scaling_reconciliation_ablation(
        data, device, profile=profile
    )
    ap_mom_ab = run_apollo_moment_precision_ablation(
        data, device, profile=profile, existing_reconcile=ap_reconcile
    )
    fp8_exp_ver = run_fp8_expected_update_verification(
        data, device, profile=profile
    )
    skip_ab = run_skip_sdfa_ablation(data, device, profile=profile)
    return {
        "init_ablation": init_ablation,
        "w_rms_scaling_ablation": w_rms_scaling_ablation,
        "w_rms_alignment_probe": w_rms_alignment_probe,
        "batch_size_iso_tokens": bs_ablation,
        "channel_adapt_ablation": ch_ablation,
        "apollo_scaling_reconciliation": ap_reconcile,
        "apollo_moment_ablation": ap_mom_ab,
        "fp8_expected_update_verification": fp8_exp_ver,
        "skip_sdfa_ablation": skip_ab,
    }


def run_skip_sdfa_ablation(
    data: dict[str, Any],
    device: torch.device,
    *,
    profile: str = "standard",
    total_steps: int = 64,
    reuse_existing: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare surrogate-free Skip-SDFA (K-hop & boundary recompute) vs TD-NDFA and 4-Pillar on 1B."""
    tr_toks = data["train"]
    x_va, y_va = make_eval_sequences(data["val"], 256)
    x_te, y_te = make_eval_sequences(data["test"], 256)
    n_steps = 16 if profile == "quick" else total_steps
    full_val_always = profile == "long"
    eval_ev = max(16, n_steps // 2)
    xb_p, yb_p = make_seq_batch(tr_toks, 0, batch_size=2, seq_len=128, device=device)

    specs: list[tuple[str, str, float, dict[str, Any] | None]] = [
        ("skip_k1_apollo", "sr_ulp_skip_sdfa_fp8_apollo_anneal", 2e-4, None),
        ("skip_k1_recomp_apollo", "sr_ulp_skip_sdfa_recomp_fp8_apollo_anneal", 2e-4, None),
        ("skip_k2_apollo", "sr_ulp_skip_sdfa_k2_fp8_apollo_anneal", 2e-4, None),
        ("skip_k2_recomp_apollo", "sr_ulp_skip_sdfa_k2_recomp_fp8_apollo_anneal", 2e-4, None),
        ("skip_k4_apollo", "sr_ulp_skip_sdfa_k4_fp8_apollo_anneal", 2e-4, None),
        ("td_ndfa_lr0_apollo", "sr_ulp_td_ndfa_fp8_apollo_anneal", 2e-4, {"td_lr": 0.0}),
        ("td_ndfa_lr2e3_apollo", "sr_ulp_td_ndfa_fp8_apollo_anneal", 2e-4, None),
        ("four_pillar_apollo_ref", "sr_ulp_4pillar_fp8_apollo_anneal", 2e-4, None),
    ]
    out: dict[str, Any] = {}
    for key, mid, lr_val, ov in specs:
        if isinstance(reuse_existing, dict) and isinstance(reuse_existing.get(key), dict) and reuse_existing[key]:
            out[key] = reuse_existing[key]
            continue
        traj = _run_training_trajectory(
            mid,
            "pythia-1b",
            lr_val,
            tr_toks,
            x_va,
            y_va,
            x_te,
            y_te,
            device,
            batch_size=4,
            seq_len=256,
            total_steps=n_steps,
            eval_every=eval_ev,
            fast_val_seqs=32,
            full_val_always=full_val_always,
            init_mode="wang",
            opt_overrides=ov,
        )
        al = probe_1b_layerwise_alignment(
            device,
            xb_p,
            yb_p,
            method_id=mid,
            lr=lr_val,
            opt_overrides=ov,
            warmup_steps=40,
            train_toks=tr_toks,
        )
        m_probe = _spawn_worker_probe("pythia-1b", mid, batch_size=4, seq_len=256, timeout=150.0)
        mem_d = m_probe.get("memory", {}) if m_probe.get("status") == "ok" else {}
        hk = (ov or {}).get("skip_hop_blocks")
        if hk is None:
            hk = 16 if "4pillar" in mid else (1 if "td_ndfa" in mid else next((k for k in (16, 8, 4, 2, 1) if f"_k{k}" in mid), 1))
        traj["skip_hop_blocks"] = int(hk)
        traj["skip_recompute"] = bool("_recomp" in mid or (ov or {}).get("skip_recompute", False))
        traj["cos_credit"] = al.get("global_cos_credit", al.get("global_cos_pre"))
        traj["cos_opt_pre"] = al.get("global_cos_opt_pre_round")
        traj["cos_post"] = al.get("global_cos_post")
        traj["feedback_mb"] = mem_d.get("feedback_mb", 0.0)
        traj["physical_activation_mb"] = mem_d.get("physical_activation_mb", 0.0)
        traj["mps_intra_step_peak_mb"] = mem_d.get("mps_intra_step_peak_mb", 0.0)
        traj["probe_ms_per_step"] = m_probe.get("ms_per_step")
        out[key] = traj
        print(
            f"  [SkipSDFA Ablation {key:24s}] val={traj['final_val_loss']:.4f} "
            f"PPL={traj['final_val_ppl']:.2f} w40_cos={traj['cos_credit']} "
            f"act={traj['physical_activation_mb']}MB ms={traj.get('probe_ms_per_step')}"
        )
    del xb_p, yb_p
    _release(device)
    return out


def run_apollo_scaling_reconciliation_ablation(
    data: dict[str, Any],
    device: torch.device,
    *,
    profile: str = "standard",
    total_steps: int = 64,
) -> dict[str, Any]:
    """Single-factor reconciliation of Canonical APOLLO, All2DRankScaled, and SR-ULP APOLLO/SketchTrust on 1B."""
    tr_toks = data["train"]
    x_va, y_va = make_eval_sequences(data["val"], 256)
    x_te, y_te = make_eval_sequences(data["test"], 256)
    full_val_always = profile == "long"
    eval_ev = max(16, total_steps // 2)
    p_steps = [1, max(2, total_steps // 4), max(3, total_steps // 2), total_steps]
    configs: list[tuple[str, str, float, dict[str, Any] | None, list[int] | None]] = [
        ("apollo_fp16_canonical_lr4e4", "apollo_fp16", 4e-4, None, None),
        ("apollo_all2d_fp16_canonical_lr4e4", "apollo_all2d_fp16", 4e-4, None, None),
        ("lowrank_all2d_fp16_ref_lr2e4", "lowrank_all2d_fp16", 2e-4, None, None),
        ("sr_ulp_fp16_canonical_apollo_lr4e4", "sr_ulp_4pillar_fp16_apollo_anneal", 4e-4, None, p_steps),
        ("sr_ulp_fp8_canonical_apollo_lr4e4", "sr_ulp_4pillar_fp8_apollo_anneal", 4e-4, None, p_steps),
        ("sr_ulp_fp8_canonical_apollo_all2d_lr4e4", "sr_ulp_4pillar_fp8_apollo_all2d_anneal", 4e-4, None, p_steps),
        ("sr_ulp_fp16_sketch_trust_lr2e4", "sr_ulp_4pillar_fp16_sketch_trust_anneal", 2e-4, None, p_steps),
        ("sr_ulp_fp8_sketch_trust_lr2e4", "sr_ulp_4pillar_fp8_sketch_trust_anneal", 2e-4, None, p_steps),
    ]
    out: dict[str, Any] = {}
    for key, mid, lr_val, ov, ps in configs:
        out[key] = _run_training_trajectory(
            mid,
            "pythia-1b",
            lr_val,
            tr_toks,
            x_va,
            y_va,
            x_te,
            y_te,
            device,
            batch_size=4,
            seq_len=256,
            total_steps=total_steps,
            eval_every=eval_ev,
            fast_val_seqs=32,
            full_val_always=full_val_always,
            init_mode="wang",
            opt_overrides=ov,
            probe_update_steps=ps,
        )
    return out


def _run_moment_stagnation_audit(device: torch.device) -> dict[str, Any]:
    """Quantify BF16 RNE decay-freeze / upward-ratchet vs BF16-SR vs FP32 over 500 non-stationary steps."""
    torch.manual_seed(7)
    r_dim, c_dim = 2048, 32
    m32 = torch.zeros((r_dim, c_dim), device=device, dtype=torch.float32)
    v32 = torch.zeros((r_dim, c_dim), device=device, dtype=torch.float32)
    mbf = torch.zeros((r_dim, c_dim), device=device, dtype=torch.bfloat16)
    vbf = torch.zeros((r_dim, c_dim), device=device, dtype=torch.bfloat16)
    m_sr = torch.zeros((r_dim, c_dim), device=device, dtype=torch.bfloat16)
    v_sr = torch.zeros((r_dim, c_dim), device=device, dtype=torch.bfloat16)

    traj_audit: list[dict[str, Any]] = []
    for t in range(1, 501):
        sigma = 1e-2 if t <= 50 else 1e-3
        g = torch.randn((r_dim, c_dim), device=device, dtype=torch.float32) * sigma
        s32, _ = apollo_lowrank_scale_from_projected(g, m32, v32, step_one_idx=t, moment_sr=False)
        sbf, _ = apollo_lowrank_scale_from_projected(g, mbf, vbf, step_one_idx=t, moment_sr=False)
        ssr, _ = apollo_lowrank_scale_from_projected(
            g, m_sr, v_sr, step_one_idx=t, moment_sr=True, sr_seed=(t * 1315423911 + 17) & 0x7FFFFFFF
        )
        if t in (50, 150, 300, 500):
            traj_audit.append(
                {
                    "step": t,
                    "v_ratio_bf16_rne": round(float((vbf.float().mean() / v32.mean().clamp_min(1e-20)).item()), 4),
                    "v_ratio_bf16_sr": round(float((v_sr.float().mean() / v32.mean().clamp_min(1e-20)).item()), 4),
                    "scale_rel_err_bf16_rne": round(float(((sbf - s32).norm() / s32.norm().clamp_min(1e-12)).item()), 4),
                    "scale_rel_err_bf16_sr": round(float(((ssr - s32).norm() / s32.norm().clamp_min(1e-12)).item()), 4),
                    "scale_ratio_bf16_rne": round(float((sbf.mean() / s32.mean().clamp_min(1e-12)).item()), 4),
                    "scale_ratio_bf16_sr": round(float((ssr.mean() / s32.mean().clamp_min(1e-12)).item()), 4),
                }
            )

    # Sparse inactive embedding decay audit (g = 0 for 200 steps after initial spike)
    v_emb_32 = torch.full((1024,), 1e-6, device=device, dtype=torch.float32)
    v_emb_bf = v_emb_32.to(torch.bfloat16)
    v_emb_sr = v_emb_32.to(torch.bfloat16)
    for t in range(1, 201):
        v_emb_32.mul_(0.999)
        v_emb_bf = (v_emb_bf.float() * 0.999).to(torch.bfloat16)
        v_emb_sr = round_f32_to_bf16_sr(v_emb_sr.float() * 0.999, (t * 2654435761 + 99) & 0x7FFFFFFF)
    return {
        "projected_nonstationary_500": traj_audit,
        "inactive_emb_200steps_v_ratio": {
            "float32": 1.0,
            "bfloat16_rne": round(float((v_emb_bf.float().mean() / v_emb_32.mean()).item()), 4),
            "bfloat16_sr": round(float((v_emb_sr.float().mean() / v_emb_32.mean()).item()), 4),
        },
    }


def _run_live_1b_same_grad_moment_drift(
    data: dict[str, Any],
    device: torch.device,
    *,
    total_steps: int = 64,
) -> dict[str, Any]:
    """Measure live 1B FineWeb-Edu update drift across (FP32, BF16-SR, BF16-RNE) under identical gradients."""
    _release(device)
    tr_toks = data["train"]
    n_steps = max(int(total_steps), 4)
    marks = sorted({1, max(2, n_steps // 4), max(3, n_steps // 2), n_steps})

    bp_model = build_pythia_fineweb_model(
        "pythia-1b", precision="fp16", device=device, seed=0, init_mode="wang"
    )
    opt_bp = ApolloOptimizer(bp_model.named_parameters(), lr=4e-4, rank=32, weight_decay=0.05, seed=0)

    lowrank_names = {
        "gpt_neox.layers.0.attention.query_key_value.weight",
        "gpt_neox.layers.7.attention.dense.weight",
        "gpt_neox.layers.8.mlp.dense_h_to_4h.weight",
        "gpt_neox.layers.15.mlp.dense_4h_to_h.weight",
    }
    vocab_names = {"gpt_neox.embed_in.weight", "lm_head.weight"}
    param_map = dict(bp_model.named_parameters())

    lr_states: dict[str, dict[str, Any]] = {}
    for idx_n, pname in enumerate(sorted(lowrank_names)):
        if pname not in param_map:
            continue
        p = param_map[pname]
        _, sh, _, _ = apollo_proj_spec((int(p.shape[0]), int(p.shape[1])), 32)
        lr_states[pname] = {
            "seed": 1009 + idx_n * 101,
            "fp32": (
                torch.zeros(sh, device=device, dtype=torch.float32),
                torch.zeros(sh, device=device, dtype=torch.float32),
                torch.full((1,), -1.0, device=device, dtype=torch.float32),
            ),
            "bf16_sr": (
                torch.zeros(sh, device=device, dtype=torch.bfloat16),
                torch.zeros(sh, device=device, dtype=torch.bfloat16),
                torch.full((1,), -1.0, device=device, dtype=torch.float32),
            ),
            "bf16_rne": (
                torch.zeros(sh, device=device, dtype=torch.bfloat16),
                torch.zeros(sh, device=device, dtype=torch.bfloat16),
                torch.full((1,), -1.0, device=device, dtype=torch.float32),
            ),
        }

    vocab_rows = min(2048, VOCAB_SIZE)
    voc_states: dict[str, dict[str, Any]] = {}
    for idx_v, pname in enumerate(sorted(vocab_names)):
        if pname not in param_map:
            continue
        p = param_map[pname]
        sh = (vocab_rows, int(p.shape[1]))
        voc_states[pname] = {
            "seed": 5009 + idx_v * 101,
            "fp32": (
                torch.zeros(sh, device=device, dtype=torch.float32),
                torch.zeros(sh, device=device, dtype=torch.float32),
            ),
            "bf16_sr": (
                torch.zeros(sh, device=device, dtype=torch.bfloat16),
                torch.zeros(sh, device=device, dtype=torch.bfloat16),
            ),
            "bf16_rne": (
                torch.zeros(sh, device=device, dtype=torch.bfloat16),
                torch.zeros(sh, device=device, dtype=torch.bfloat16),
            ),
        }

    seen_first_half = torch.zeros(vocab_rows, device=device, dtype=torch.bool)
    seen_second_half = torch.zeros(vocab_rows, device=device, dtype=torch.bool)
    half_step = n_steps // 2
    warmup_steps = min(20, max(4, n_steps // 10))
    decay_start = max(warmup_steps + 1, int(0.65 * n_steps))
    min_lr_ratio = 0.15
    lr_base = 4e-4
    traj: list[dict[str, Any]] = []

    def _pair_stats(ref_t: torch.Tensor, cand_t: torch.Tensor) -> tuple[float, float, float, float]:
        dot = float((ref_t * cand_t).sum().item())
        na2 = float((ref_t * ref_t).sum().item())
        nb2 = float((cand_t * cand_t).sum().item())
        d = cand_t - ref_t
        d2 = float((d * d).sum().item())
        return dot, na2, nb2, d2

    def _fin_stats(acc: list[float]) -> tuple[float, float]:
        na = math.sqrt(max(acc[1], 0.0))
        nb = math.sqrt(max(acc[2], 0.0))
        c = acc[0] / max(na * nb, 1e-12) if (na > 1e-12 and nb > 1e-12) else 0.0
        re = math.sqrt(max(acc[3], 0.0)) / max(na, 1e-12) if na > 1e-12 else 0.0
        return round(c, 6), round(re, 6)

    try:
        bp_model.train()
        for st_i in range(1, n_steps + 1):
            if st_i <= warmup_steps:
                lr_cur = lr_base * (float(st_i) / float(max(warmup_steps, 1)))
            elif st_i <= decay_start:
                lr_cur = lr_base
            else:
                d_frac = float(st_i - decay_start) / float(max(n_steps - decay_start, 1))
                lr_cur = lr_base * (min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * d_frac)))
            for pg in opt_bp.param_groups:
                pg["lr"] = lr_cur

            xb, yb = make_seq_batch(tr_toks, st_i - 1, batch_size=4, seq_len=256, device=device)
            toks_sub = xb[xb < vocab_rows]
            if toks_sub.numel() > 0:
                if st_i <= half_step:
                    seen_first_half[toks_sub] = True
                else:
                    seen_second_half[toks_sub] = True

            opt_bp.zero_grad(set_to_none=True)
            for xc, yc in zip(torch.chunk(xb, 2, dim=0), torch.chunk(yb, 2, dim=0), strict=True):
                lg_c = bp_model(xc, use_cache=False).logits
                loss_c = F.cross_entropy(lg_c.reshape(-1, VOCAB_SIZE).float(), yc.reshape(-1)) * 0.5
                del lg_c
                loss_c.backward()
                del loss_c
            del xb, yb

            is_mark = st_i in marks
            acc_all_rne = [0.0, 0.0, 0.0, 0.0]
            acc_all_sr = [0.0, 0.0, 0.0, 0.0]
            acc_lr_rne = [0.0, 0.0, 0.0, 0.0]
            acc_lr_sr = [0.0, 0.0, 0.0, 0.0]
            acc_voc_rne = [0.0, 0.0, 0.0, 0.0]
            acc_voc_sr = [0.0, 0.0, 0.0, 0.0]

            with torch.no_grad():
                for pname, st_d in lr_states.items():
                    p = param_map[pname]
                    if p.grad is None:
                        continue
                    g_f = p.grad.detach().float()
                    w_f = p.detach().float()
                    m32, v32, nl32 = st_d["fp32"]
                    msr, vsr, nlsr = st_d["bf16_sr"]
                    mrne, vrne, nlrne = st_d["bf16_rne"]
                    sr_sd = (int(st_d["seed"]) + st_i * 1315423911) & 0x7FFFFFFF
                    u32 = apollo_lowrank_update(
                        g_f, m32, v32, nl32, step_zero_idx=st_i - 1, base_seed=int(st_d["seed"]),
                        lr=lr_cur, weight_decay=0.05, w_cur=w_f, rank=32, moment_sr=False, dry_run=False,
                    )
                    usr = apollo_lowrank_update(
                        g_f, msr, vsr, nlsr, step_zero_idx=st_i - 1, base_seed=int(st_d["seed"]),
                        lr=lr_cur, weight_decay=0.05, w_cur=w_f, rank=32, moment_sr=True, sr_seed=sr_sd, dry_run=False,
                    )
                    urne = apollo_lowrank_update(
                        g_f, mrne, vrne, nlrne, step_zero_idx=st_i - 1, base_seed=int(st_d["seed"]),
                        lr=lr_cur, weight_decay=0.05, w_cur=w_f, rank=32, moment_sr=False, dry_run=False,
                    )
                    if is_mark:
                        for idx_k, val_k in enumerate(_pair_stats(u32, urne)):
                            acc_lr_rne[idx_k] += val_k
                            acc_all_rne[idx_k] += val_k
                        for idx_k, val_k in enumerate(_pair_stats(u32, usr)):
                            acc_lr_sr[idx_k] += val_k
                            acc_all_sr[idx_k] += val_k
                    del g_f, w_f, u32, usr, urne

                for pname, st_d in voc_states.items():
                    p = param_map[pname]
                    if p.grad is None:
                        continue
                    g_f = p.grad[:vocab_rows].detach().float()
                    w_f = p[:vocab_rows].detach().float()
                    m32, v32 = st_d["fp32"]
                    msr, vsr = st_d["bf16_sr"]
                    mrne, vrne = st_d["bf16_rne"]
                    sr_sd = (int(st_d["seed"]) + st_i * 1315423911) & 0x7FFFFFFF
                    u32 = apollo_regular_adamw_update(
                        g_f, m32, v32, step_one_idx=st_i, lr=lr_cur, weight_decay=0.05, w_cur=w_f,
                        m_sign=1.0, moment_sr=False, dry_run=False,
                    )
                    usr = apollo_regular_adamw_update(
                        g_f, msr, vsr, step_one_idx=st_i, lr=lr_cur, weight_decay=0.05, w_cur=w_f,
                        m_sign=1.0, moment_sr=True, sr_seed=sr_sd, dry_run=False,
                    )
                    urne = apollo_regular_adamw_update(
                        g_f, mrne, vrne, step_one_idx=st_i, lr=lr_cur, weight_decay=0.05, w_cur=w_f,
                        m_sign=1.0, moment_sr=False, dry_run=False,
                    )
                    if is_mark:
                        for idx_k, val_k in enumerate(_pair_stats(u32, urne)):
                            acc_voc_rne[idx_k] += val_k
                            acc_all_rne[idx_k] += val_k
                        for idx_k, val_k in enumerate(_pair_stats(u32, usr)):
                            acc_voc_sr[idx_k] += val_k
                            acc_all_sr[idx_k] += val_k
                    del g_f, w_f, u32, usr, urne

            opt_bp.step()
            opt_bp.zero_grad(set_to_none=True)

            if is_mark:
                c_all_r, re_all_r = _fin_stats(acc_all_rne)
                c_all_s, re_all_s = _fin_stats(acc_all_sr)
                c_lr_r, re_lr_r = _fin_stats(acc_lr_rne)
                c_lr_s, re_lr_s = _fin_stats(acc_lr_sr)
                c_v_r, re_v_r = _fin_stats(acc_voc_rne)
                c_v_s, re_v_s = _fin_stats(acc_voc_sr)
                traj.append(
                    {
                        "step": int(st_i),
                        "cos_bf16_rne_vs_fp32": c_all_r,
                        "rel_err_bf16_rne_vs_fp32": re_all_r,
                        "cos_bf16_sr_vs_fp32": c_all_s,
                        "rel_err_bf16_sr_vs_fp32": re_all_s,
                        "lowrank_cos_bf16_rne": c_lr_r,
                        "lowrank_rel_bf16_rne": re_lr_r,
                        "lowrank_cos_bf16_sr": c_lr_s,
                        "lowrank_rel_bf16_sr": re_lr_s,
                        "vocab_cos_bf16_rne": c_v_r,
                        "vocab_rel_bf16_rne": re_v_r,
                        "vocab_cos_bf16_sr": c_v_s,
                        "vocab_rel_bf16_sr": re_v_s,
                    }
                )

        # Inactive vocab row decay ratio on embed_in rows active in first half and silent in second half
        emb_st = voc_states.get("gpt_neox.embed_in.weight")
        inactive_ratio = {"n_inactive_rows": 0, "bfloat16_rne": 1.0, "bfloat16_sr": 1.0}
        if emb_st is not None:
            v32_e = emb_st["fp32"][1]
            vsr_e = emb_st["bf16_sr"][1]
            vrne_e = emb_st["bf16_rne"][1]
            inact_mask = seen_first_half & (~seen_second_half) & (v32_e.sum(dim=1) > 0)
            n_inact = int(inact_mask.sum().item())
            if n_inact > 0:
                v32_m = float(v32_e[inact_mask].mean().item())
                vrne_m = float(vrne_e[inact_mask].float().mean().item())
                vsr_m = float(vsr_e[inact_mask].float().mean().item())
                inactive_ratio = {
                    "n_inactive_rows": n_inact,
                    "bfloat16_rne": round(vrne_m / max(v32_m, 1e-20), 4),
                    "bfloat16_sr": round(vsr_m / max(v32_m, 1e-20), 4),
                }
        return {"steps": marks, "trajectory": traj, "inactive_embed_v_ratio": inactive_ratio}
    finally:
        opt_bp.zero_grad(set_to_none=True)
        del bp_model, opt_bp, lr_states, voc_states, seen_first_half, seen_second_half
        _release(device)


def run_apollo_moment_precision_ablation(
    data: dict[str, Any],
    device: torch.device,
    *,
    profile: str = "standard",
    total_steps: int = 64,
    existing_reconcile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare float32 (default), bfloat16_sr (stochastic), and bfloat16 (deterministic RNE) APOLLO moments on 1B."""
    print("\n=== Suite 5b: 1B APOLLO Moment Precision & Rounding Ablation (FP32 vs BF16-SR vs BF16-RNE) ===")
    tr_toks = data["train"]
    x_va, y_va = make_eval_sequences(data["val"], 256)
    x_te, y_te = make_eval_sequences(data["test"], 256)
    n_steps = 16 if profile == "quick" else total_steps
    full_val_always = profile == "long"
    eval_ev = max(8, n_steps // 2)
    p_steps = [1, max(2, n_steps // 4), max(3, n_steps // 2), n_steps]

    rec = existing_reconcile or {}
    specs: list[tuple[str, str, str, str, float]] = [
        ("fp16_apollo_fp32mom", "sr_ulp_fp16_canonical_apollo_lr4e4", "sr_ulp_4pillar_fp16_apollo_anneal", "float32", 4e-4),
        ("fp16_apollo_bf16sr", "", "sr_ulp_4pillar_fp16_apollo_bf16sr_anneal", "bfloat16_sr", 4e-4),
        ("fp16_apollo_bf16rne", "", "sr_ulp_4pillar_fp16_apollo_bf16mom_anneal", "bfloat16", 4e-4),
        ("fp8_apollo_fp32mom", "sr_ulp_fp8_canonical_apollo_lr4e4", "sr_ulp_4pillar_fp8_apollo_anneal", "float32", 4e-4),
        ("fp8_apollo_bf16sr", "", "sr_ulp_4pillar_fp8_apollo_bf16sr_anneal", "bfloat16_sr", 4e-4),
        ("fp8_apollo_bf16rne", "", "sr_ulp_4pillar_fp8_apollo_bf16mom_anneal", "bfloat16", 4e-4),
        ("fp8_apollo_all2d_fp32mom", "sr_ulp_fp8_canonical_apollo_all2d_lr4e4", "sr_ulp_4pillar_fp8_apollo_all2d_anneal", "float32", 4e-4),
        ("fp8_apollo_all2d_bf16rne", "", "sr_ulp_4pillar_fp8_apollo_all2d_bf16mom_anneal", "bfloat16", 4e-4),
    ]
    runs: dict[str, Any] = {}
    for key, rec_key, mid, mom_dt, lr_val in specs:
        if rec_key and isinstance(rec.get(rec_key), dict) and rec[rec_key].get("total_steps") == n_steps:
            entry = dict(rec[rec_key])
        else:
            entry = _run_training_trajectory(
                mid,
                "pythia-1b",
                lr_val,
                tr_toks,
                x_va,
                y_va,
                x_te,
                y_te,
                device,
                batch_size=4,
                seq_len=256,
                total_steps=n_steps,
                eval_every=eval_ev,
                fast_val_seqs=32,
                full_val_always=full_val_always,
                init_mode="wang",
                probe_update_steps=p_steps,
                track_fp32_shadow_apollo=False,
            )
        m_probe = _spawn_worker_probe("pythia-1b", mid, batch_size=4, seq_len=256, timeout=150.0)
        mem_d = m_probe.get("memory", {}) if m_probe.get("status") == "ok" else {}
        entry["moment_dtype"] = mom_dt
        entry["optimizer_state_mb"] = mem_d.get("optimizer_state_mb", 0.0)
        entry["analytical_persistent_mb"] = mem_d.get("analytical_persistent_mb", 0.0)
        entry["mps_intra_step_peak_mb"] = mem_d.get("mps_intra_step_peak_mb", 0.0)
        entry["os_phys_footprint_mb"] = mem_d.get("os_phys_footprint_mb", 0.0)
        entry["probe_ms_per_step"] = m_probe.get("ms_per_step", entry.get("ms_per_step"))
        runs[key] = entry
        ut_last = (entry.get("update_alignment_trajectory") or [{}])[-1]
        print(
            f"  [MomentAbl {key:25s}] dt={mom_dt:11s} val={entry['final_val_loss']:.4f} "
            f"PPL={entry['final_val_ppl']:.2f} optMB={entry['optimizer_state_mb']} "
            f"peakMB={entry['mps_intra_step_peak_mb']} upd_cos={ut_last.get('cos_update_pre', '-')}"
        )

    return {
        "runs": runs,
        "stagnation_audit": _run_moment_stagnation_audit(device),
        "live_1b_same_grad_drift": _run_live_1b_same_grad_moment_drift(
            data, device, total_steps=n_steps
        ),
    }


def run_fp8_expected_update_verification(
    data: dict[str, Any],
    device: torch.device,
    *,
    profile: str = "standard",
    max_k: int = 64,
) -> dict[str, Any]:
    """Verify exact analytical expectation and 1/sqrt(K) MC convergence of FP8 SR-ULP on 1B."""
    print("\n=== Suite 5c: 1B FP8 Stochastic Rounding Expected-Update & MC Verification ===")
    tr_toks = data["train"]
    xb_p, yb_p = make_seq_batch(tr_toks, 0, batch_size=2, seq_len=128, device=device)
    k_eff = 16 if profile == "quick" else int(max_k)
    k_marks = [k for k in (1, 4, 16, 64) if k <= k_eff]
    if k_eff not in k_marks:
        k_marks.append(k_eff)

    configs: list[tuple[str, str, float, int]] = [
        ("fp8_apollo_step6_pre_rescale", "sr_ulp_4pillar_fp8_apollo_anneal", 4e-4, 5),
        ("fp8_apollo_step27_post_rescale", "sr_ulp_4pillar_fp8_apollo_anneal", 4e-4, 26),
        ("fp8_apollo_all2d_step27_post_rescale", "sr_ulp_4pillar_fp8_apollo_all2d_anneal", 4e-4, 26),
        ("fp8_4pillar_step27_post_rescale", "sr_ulp_4pillar_fp8_anneal", 0.12, 26),
    ]
    out: dict[str, Any] = {}
    for key, mid, lr_val, warm_s in configs:
        _release(device)
        h = build_fineweb_method(
            mid, "pythia-1b", lr=lr_val, device=device, seed=0, total_steps=max(64, warm_s + 10)
        )
        opt = h.opt_ap
        assert opt is not None
        h.model.train()
        for wi in range(warm_s):
            wbx, wby = make_seq_batch(tr_toks, wi + 1, batch_size=4, seq_len=256, device=device)
            h.step_batch(wbx, wby)
            del wbx, wby
        _sync(device)

        bp_grads_cpu, _, _ = _extract_pythia_fp16_bp_grads_cpu(
            "pythia-1b", h.model, opt, xb_p, yb_p, device
        )

        def _new_pair() -> dict[str, float]:
            return {"dot": 0.0, "na2": 0.0, "nb2": 0.0, "diff2": 0.0}

        def _acc(acc: dict[str, float], a_t: torch.Tensor, b_t: torch.Tensor) -> None:
            a = a_t.detach().float()
            b = b_t.detach().float()
            acc["dot"] += float((a * b).sum().item())
            acc["na2"] += float((a * a).sum().item())
            acc["nb2"] += float((b * b).sum().item())
            d = b - a
            acc["diff2"] += float((d * d).sum().item())

        def _fin(acc: dict[str, float]) -> dict[str, float]:
            na = math.sqrt(max(acc["na2"], 0.0))
            nb = math.sqrt(max(acc["nb2"], 0.0))
            return {
                "cos": round(acc["dot"] / max(na * nb, 1e-12) if (na > 1e-12 and nb > 1e-12) else 0.0, 6),
                "rel_err": round(math.sqrt(max(acc["diff2"], 0.0)) / max(na, 1e-12) if na > 1e-12 else 0.0, 6),
                "norm_ratio": round(nb / max(na, 1e-12) if na > 1e-12 else 0.0, 6),
            }

        pid_to_name = {id(p): n for n, p in h.model.named_parameters()}
        layer_pid_set = {id(l.weight) for l in opt.layers}
        emb_pid_set = {id(e.weight) for e in opt._untied_embeddings}
        seed_map = {n: int(opt.seed) for _, n in [(0, "")] }
        from gray_ap.telemetry import _apollo_param_seed_map, _compute_canonical_apollo_delta_for_param
        seed_map = _apollo_param_seed_map(h.model, base_seed=int(opt.seed))

        pre_raw_cpu: dict[str, tuple[torch.Tensor, float, torch.Tensor | None]] = {}
        w_other_cpu: dict[str, torch.Tensor] = {}
        u_sr_pre_cpu: dict[str, torch.Tensor] = {}
        u_ap_cpu: dict[str, torch.Tensor] = {}
        param_list: list[tuple[str, str, nn.Parameter]] = []
        seen_pnames: set[str] = set()

        g_pre_ap = _new_pair()
        g_exp_ap = _new_pair()
        g_exp_pre = _new_pair()
        exp_var_sum = 0.0
        pre_norm_sq = 0.0
        clip_w_sum = 0.0
        n_el_tot = 0
        min_fp8_lim = 448.0
        min_fp8_ord_max = 126

        with torch.no_grad():
            for item in opt.iter_pre_rounding_updates(xb_p, yb_p):
                p_obj: nn.Parameter = item["param"]
                pname = pid_to_name.get(id(p_obj), str(item["name"]))
                if pname in seen_pnames:
                    continue
                seen_pnames.add(pname)
                cat = str(item["category"])
                w_cur = item["w_cur"]
                u_pre = item["u_sr_pre"]
                g_bp_cpu = bp_grads_cpu.get(pname)
                g_bp = (
                    g_bp_cpu.to(device=w_cur.device, dtype=torch.float32)
                    if g_bp_cpu is not None
                    else torch.zeros_like(w_cur, dtype=torch.float32)
                )
                u_ap = _compute_canonical_apollo_delta_for_param(
                    pname,
                    p_obj,
                    opt,
                    g_bp,
                    w_cur,
                    lr=float(lr_val),
                    weight_decay=float(opt.weight_decay),
                    apollo_rank=int(opt.apollo_rank if opt._is_canonical_apollo_mode else 32),
                    apollo_include_vocab_lowrank=(opt.channel_adapt_mode == "apollo_all2d"),
                    apollo_seed_default=seed_map.get(pname, int(opt.seed)),
                )
                e_dw, cf = opt.compute_expected_post_rounding_delta(p_obj, w_cur, u_pre)
                n_el = int(w_cur.numel())
                n_el_tot += n_el
                clip_w_sum += float(cf) * float(n_el)
                exp_var_sum += float(item.get("expected_round_var", 0.0))
                pre_norm_sq += float(u_pre.square().sum().item())

                _acc(g_pre_ap, u_ap, u_pre)
                _acc(g_exp_ap, u_ap, e_dw)
                _acc(g_exp_pre, u_pre, e_dw)

                st_p = opt.state.get(p_obj)
                if st_p is not None and (id(p_obj) in layer_pid_set or id(p_obj) in emb_pid_set):
                    if int(st_p.get("word_bits", 16)) == 8:
                        min_fp8_lim = min(min_fp8_lim, float(st_p["lim"]))
                        min_fp8_ord_max = min(min_fp8_ord_max, int(st_p["ord_max"]))
                    rs_p = st_p.get("row_shift")
                    pre_raw_cpu[pname] = (
                        st_p["storage"].detach().cpu().clone(),
                        float(st_p["scale"]),
                        rs_p.detach().cpu().clone() if rs_p is not None else None,
                    )
                else:
                    w_other_cpu[pname] = w_cur.detach().float().cpu()

                u_sr_pre_cpu[pname] = u_pre.detach().to(torch.bfloat16).cpu()
                u_ap_cpu[pname] = u_ap.detach().to(torch.bfloat16).cpu()
                param_list.append((pname, cat, p_obj))

                del g_bp, u_ap, e_dw, u_pre, w_cur, item
                if p_obj.numel() > 20_000_000:
                    if device.type == "mps":
                        torch.mps.empty_cache()
                    elif device.type == "cuda":
                        torch.cuda.empty_cache()

        del bp_grads_cpu
        _release(device)

        ap_snap = _snapshot_ap_optimizer_state(h.model, opt)
        mc_sum_cpu = {
            pname: torch.zeros(p_obj.shape, dtype=torch.float32, device="cpu")
            for pname, _cat, p_obj in param_list
        }
        mc_curve: list[dict[str, Any]] = []
        cat_mc_final: dict[str, dict[str, float]] = {}

        try:
            for mc_i in range(k_eff):
                _restore_ap_optimizer_state(h.model, opt, ap_snap)
                opt.set_sr_round_seed_offset(mc_i)
                with torch.no_grad():
                    h.model.train()
                    opt.forward_step(xb_p, yb_p)
                    for pname, _cat, p_obj in param_list:
                        if pname in pre_raw_cpu:
                            raw_t, sc_v, rs_t = pre_raw_cpu[pname]
                            w_bef = raw_t.float() * sc_v
                            if rs_t is not None:
                                w_bef = w_bef * torch.exp2(rs_t.float()).unsqueeze(1)
                        else:
                            w_bef = w_other_cpu[pname]
                        dw_cpu = opt._effective_param_f32(p_obj).cpu() - w_bef
                        mc_sum_cpu[pname].add_(dw_cpu)
                        del dw_cpu, w_bef
                k_now = mc_i + 1
                if k_now in k_marks:
                    p_mc_pre = _new_pair()
                    p_mc_ap = _new_pair()
                    for pname, cat, _p_obj in param_list:
                        avg_t = mc_sum_cpu[pname] * (1.0 / float(k_now))
                        _acc(p_mc_pre, u_sr_pre_cpu[pname], avg_t)
                        _acc(p_mc_ap, u_ap_cpu[pname], avg_t)
                        if k_now == k_eff:
                            _acc(cat_mc_final.setdefault(cat, _new_pair()), u_sr_pre_cpu[pname], avg_t)
                    s_pre = _fin(p_mc_pre)
                    s_ap = _fin(p_mc_ap)
                    theo_rel = math.sqrt(max(exp_var_sum, 0.0) / max(float(k_now) * pre_norm_sq, 1e-12))
                    mc_curve.append(
                        {
                            "k": int(k_now),
                            "cos_mc_vs_pre": s_pre["cos"],
                            "rel_err_mc_vs_pre": s_pre["rel_err"],
                            "norm_ratio_mc_vs_pre": s_pre["norm_ratio"],
                            "theoretical_rel_err_1_over_sqrt_k": round(theo_rel, 6),
                            "cos_update_mc_vs_apollo": s_ap["cos"],
                            "rel_err_update_mc_vs_apollo": s_ap["rel_err"],
                            "norm_ratio_mc_vs_apollo": s_ap["norm_ratio"],
                        }
                    )
        finally:
            opt.set_sr_round_seed_offset(0)
            _restore_ap_optimizer_state(h.model, opt, ap_snap)
            h.cleanup()
            del mc_sum_cpu, pre_raw_cpu, w_other_cpu, u_sr_pre_cpu, u_ap_cpu, ap_snap, h
            _release(device)

        out[key] = {
            "method_id": mid,
            "warmup_steps": warm_s,
            "max_k": k_eff,
            "min_fp8_lim": round(min_fp8_lim, 3),
            "min_fp8_ord_max": int(min_fp8_ord_max),
            "pre_round_clip_rate": round(clip_w_sum / max(float(n_el_tot), 1.0), 6),
            "pre_vs_apollo": _fin(g_pre_ap),
            "analytical_expected_vs_pre": _fin(g_exp_pre),
            "analytical_expected_vs_apollo": _fin(g_exp_ap),
            "mc_convergence_curve": mc_curve,
            "mc_final_vs_pre_by_category": {c: _fin(v) for c, v in sorted(cat_mc_final.items())},
        }
        last_pt = mc_curve[-1]
        print(
            f"  [FP8 Expected {key:35s}] lim={min_fp8_lim:.1f} ord_max={min_fp8_ord_max} "
            f"E_analyt_cos={out[key]['analytical_expected_vs_pre']['cos']:.6f} "
            f"MC(K={k_eff}) cos={last_pt['cos_mc_vs_pre']:.4f} rel={last_pt['rel_err_mc_vs_pre']:.4f} "
            f"(theo={last_pt['theoretical_rel_err_1_over_sqrt_k']:.4f})"
        )

    del xb_p, yb_p
    _release(device)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="1B LLM FineWeb-Edu Pretraining Investigation")
    parser.add_argument("--profile", choices=("quick", "standard", "long"), default="standard")
    parser.add_argument(
        "--suite",
        choices=("all", "feasibility", "head_to_head", "long_horizon", "scaling_law", "ablations"),
        default="all",
    )
    parser.add_argument(
        "--reuse-existing",
        action="store_true",
        help="Reuse already-completed method results matching --profile in results/fineweb_edu_1b_results.json",
    )
    parser.add_argument("--worker-probe", nargs=4, metavar=("SCALE", "METHOD", "BATCH", "SEQLEN"))
    parser.add_argument("--worker-ortho-max", type=int, default=512)
    args = parser.parse_args()

    if args.worker_probe:
        sc, mid, bs_s, t_s = args.worker_probe
        res = run_worker_probe(sc, mid, int(bs_s), int(t_s), ortho_max_dim=args.worker_ortho_max)
        print(json.dumps(res))
        return

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    out_path = root / "results" / "fineweb_edu_1b_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    kb = resolve_kernel_backend("auto", device)

    t_all = time.perf_counter()
    data = load_fineweb_edu_tokens(data_dir, profile=args.profile)
    results: dict[str, Any] = {}
    prev_elapsed = 0.0
    if out_path.exists() and (args.suite != "all" or args.reuse_existing):
        with open(out_path) as f:
            prev = json.load(f)
        if prev.get("manifest", {}).get("profile") == args.profile:
            results = prev
            prev_elapsed = float(prev.get("elapsed_sec", 0.0))

    results["manifest"] = capture_experiment_manifest(
        device=device,
        kernel_backend=kb,
        seeds=([0, 1] if args.profile == "quick" else [0, 1, 2]),
        micro_batch_size=4,
        grad_accum_steps=1,
        seq_len=256,
        eval_interval_tokens=30 * 1024,
        lr_search_budget=2,
        dataset_info=data["meta"],
        profile=args.profile,
    )

    def _save_partial() -> None:
        cur_sec = time.perf_counter() - t_all
        results["elapsed_sec"] = (
            round(prev_elapsed + cur_sec, 2) if (args.suite != "all" or args.reuse_existing) else round(cur_sec, 2)
        )
        tmp_p = out_path.with_suffix(".json.tmp")
        with open(tmp_p, "w") as f:
            json.dump(results, f, indent=2)
        tmp_p.replace(out_path)

    if args.suite in ("all", "feasibility"):
        results["suite1_feasibility"] = run_suite1_feasibility(
            args.profile,
            reuse_s1=(results.get("suite1_feasibility") if args.reuse_existing else None),
        )
        _save_partial()
    if args.suite in ("all", "head_to_head"):
        results["suite2_head_to_head"] = run_suite2_head_to_head(
            data,
            device,
            profile=args.profile,
            reuse_s2=(results.get("suite2_head_to_head") if args.reuse_existing else None),
        )
        _save_partial()
    if args.suite in ("all", "long_horizon"):
        cal_lrs = results.get("suite2_head_to_head", {}).get("calibrated_lrs")
        results["suite3_long_horizon"] = run_suite3_long_horizon(
            data,
            device,
            profile=args.profile,
            cal_lrs=cal_lrs,
            reuse_s3=(results.get("suite3_long_horizon") if args.reuse_existing else None),
        )
        _save_partial()
    if args.suite in ("all", "scaling_law"):
        reuse_1b = results.get("suite2_head_to_head", {}).get("runs")
        results["suite4_scaling_law"] = run_suite4_scaling_law(
            data,
            device,
            profile=args.profile,
            reuse_1b=reuse_1b,
            reuse_s4=(results.get("suite4_scaling_law") if args.reuse_existing else None),
        )
        _save_partial()
    if args.suite in ("all", "ablations"):
        results["suite5_ablations"] = run_suite5_ablations(
            data,
            device,
            profile=args.profile,
            reuse_s5=(results.get("suite5_ablations") if args.reuse_existing else None),
        )
        _save_partial()

    run_sec = time.perf_counter() - t_all
    _save_partial()
    print(f"\nSaved 1B FineWeb-Edu investigation results to {out_path} in {run_sec:.1f}s (total={results['elapsed_sec']:.1f}s)")


if __name__ == "__main__":
    main()
