# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Canonical FP8 sparse MLA prefill & single-launch dual-bank public API."""

import math

import torch

from aiter.jit.utils.chip_info import get_gfx_runtime
from csrc.cpp_itfs.torch_utils import direct_register_custom_op

__all__ = ["mla_prefill_sparse_fp8"]

_SUPPORTED_KV_FORMATS = ("fp8_e4m3fn",)
_NOPE_DIM = 512
_ROPE_DIM = 64
_KV_DIM = _NOPE_DIM + _ROPE_DIM
_MAX_I32 = (1 << 31) - 1
_MAX_U32 = 0xFFFFFFFF
_MAX_STRIDE_H = 1 << 30
_VALID_ROWS_DTYPES = (
    torch.bool,
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
)


def _is_fake_tensor(t: torch.Tensor) -> bool:
    return type(t).__name__ == "FakeTensor" or "fake_tensor" in type(t).__module__


def _can_inspect_ptr(t: torch.Tensor) -> bool:
    return (
        t.numel() > 0 and not torch.compiler.is_compiling() and not _is_fake_tensor(t)
    )


def _require_plain_tensor(name: str, t: torch.Tensor) -> None:
    if not isinstance(t, torch.Tensor) or t.layout != torch.strided:
        raise ValueError(
            f"{name}: expected plain strided tensor without lazy negation or conjugation"
        )
    # Dynamo cannot trace is_neg()/is_conj() into FX graphs; eager calls check
    # here and compiled runtime checks inside the opaque custom op.
    if not torch.compiler.is_compiling() and (t.is_neg() or t.is_conj()):
        raise ValueError(
            f"{name}: expected plain strided tensor without lazy negation or conjugation"
        )


def _require_aligned_ptr(name: str, t: torch.Tensor, align: int) -> None:
    if _can_inspect_ptr(t) and (t.data_ptr() % align) != 0:
        raise ValueError(
            f"{name}: data_ptr must be {align}-byte aligned, got {hex(t.data_ptr())}"
        )


def _tensor_byte_range(t: torch.Tensor | None) -> tuple[int, int] | None:
    if t is None or not _can_inspect_ptr(t):
        return None
    start = t.data_ptr()
    span = (
        sum((s - 1) * st for s, st in zip(t.shape, t.stride())) + 1
    ) * t.element_size()
    return (start, start + span)


def _check_no_storage_overlap(
    out_entries: list[tuple[str, torch.Tensor | None]],
    in_entries: list[tuple[str, torch.Tensor | None]],
) -> None:
    if torch.compiler.is_compiling():
        return
    out_ranges = []
    for name, t in out_entries:
        r = _tensor_byte_range(t)
        if r is not None:
            out_ranges.append((name, r))
    for i in range(len(out_ranges)):
        n1, (s1, e1) = out_ranges[i]
        for j in range(i + 1, len(out_ranges)):
            n2, (s2, e2) = out_ranges[j]
            if s1 < e2 and s2 < e1:
                raise ValueError(f"{n1} and {n2} must not alias or overlap in memory")
    for in_name, t in in_entries:
        r_in = _tensor_byte_range(t)
        if r_in is None:
            continue
        si, ei = r_in
        for out_name, (so, eo) in out_ranges:
            if so < ei and si < eo:
                raise ValueError(
                    f"{out_name} must not alias or overlap input {in_name} in memory"
                )


def _as_kv_2d(
    name: str, kv: torch.Tensor, *, allow_empty: bool = False
) -> torch.Tensor:
    _require_plain_tensor(name, kv)
    if kv.ndim == 2:
        kv_2d = kv
    elif kv.ndim == 3 and kv.shape[1] == 1:
        kv_2d = kv.squeeze(1)
    elif kv.ndim == 4 and kv.shape[1:3] == (1, 1):
        kv_2d = kv.squeeze(2).squeeze(1)
    elif kv.ndim >= 3:
        try:
            kv_2d = kv.view(-1, kv.shape[-1])
        except RuntimeError as exc:
            raise ValueError(
                f"{name}: shape {list(kv.shape)} with strides {tuple(kv.stride())} "
                "is not view-flattenable to 2D without copying"
            ) from exc
    else:
        raise ValueError(f"{name}: expected >=2D KV tensor, got {list(kv.shape)}")
    if (
        (not allow_empty and kv_2d.shape[0] <= 0)
        or kv_2d.shape[0] > _MAX_I32
        or kv_2d.shape[1] < _KV_DIM
    ):
        raise ValueError(
            f"{name}: expected non-empty shape [N<={_MAX_I32}, >={_KV_DIM}], "
            f"got {list(kv.shape)}"
        )
    if kv_2d.stride(1) != 1:
        raise ValueError(
            f"{name}: expected unit last stride, got {tuple(kv_2d.stride())}"
        )
    if not (_KV_DIM <= kv_2d.stride(0) <= _MAX_U32):
        raise ValueError(
            f"{name}: expected row stride in [{_KV_DIM}, {_MAX_U32}], "
            f"got {kv_2d.stride(0)}"
        )
    if kv_2d.dtype != torch.float8_e4m3fn:
        raise ValueError(f"{name}: expected float8_e4m3fn, got {kv_2d.dtype}")
    _require_aligned_ptr(name, kv_2d, 4)
    return kv_2d


def _validate_scale(
    name: str, scale: torch.Tensor | None, device: torch.device
) -> torch.Tensor | None:
    if scale is None:
        return None
    _require_plain_tensor(name, scale)
    if scale.numel() != 1 or scale.dtype != torch.float32 or scale.device != device:
        raise ValueError(
            f"{name}: expected 1-element float32 tensor on {device}, got "
            f"{type(scale).__name__} {getattr(scale, 'dtype', None)}"
        )
    out = scale if scale.is_contiguous() else scale.contiguous()
    _require_aligned_ptr(name, out, 4)
    return out


def _validate_i32_1d(
    name: str, tensor: torch.Tensor | None, min_len: int, device: torch.device
) -> torch.Tensor | None:
    if tensor is None:
        return None
    _require_plain_tensor(name, tensor)
    if tensor.device != device:
        raise ValueError(f"{name}: expected device {device}, got {tensor.device}")
    if tensor.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"{name}: expected int32 or int64, got {tensor.dtype}")
    t = tensor.reshape(-1)
    if t.numel() < min_len:
        raise ValueError(
            f"{name}: expected at least {min_len} elements, got {t.numel()}"
        )
    if t.dtype != torch.int32:
        t = t.to(torch.int32)
    t = t if t.is_contiguous() else t.contiguous()
    _require_aligned_ptr(name, t, 4)
    return t


def _validate_indices(
    name: str,
    indices: torch.Tensor,
    indptr: torch.Tensor | None,
    M: int,
    device: torch.device,
) -> torch.Tensor:
    _require_plain_tensor(name, indices)
    if indices.device != device:
        raise ValueError(f"{name}: expected device {device}, got {indices.device}")
    if indices.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"{name}: expected int32 or int64, got {indices.dtype}")
    if indptr is not None:
        if indices.ndim != 1:
            raise ValueError(
                f"{name}: CSR mode requires 1D indices, got {list(indices.shape)}"
            )
        idx = indices if indices.dtype == torch.int32 else indices.to(torch.int32)
        idx = idx if idx.is_contiguous() else idx.contiguous()
        _require_aligned_ptr(name, idx, 4)
        return idx
    idx = indices.squeeze(1) if indices.ndim == 3 and indices.shape[1] == 1 else indices
    if idx.ndim != 2 or idx.shape[0] != M or idx.shape[1] > _MAX_I32:
        raise ValueError(
            f"{name}: expected shape [{M}, K<={_MAX_I32}] or [{M}, 1, K], "
            f"got {list(indices.shape)}"
        )
    if idx.dtype != torch.int32:
        idx = idx.to(torch.int32)
    idx = idx if idx.stride(1) == 1 else idx.contiguous()
    _require_aligned_ptr(name, idx, 4)
    return idx


def _validate_valid_rows(
    valid_rows: torch.Tensor | None, M: int, device: torch.device
) -> torch.Tensor | None:
    if valid_rows is None:
        return None
    _require_plain_tensor("valid_rows", valid_rows)
    if valid_rows.device != device:
        raise ValueError(
            f"valid_rows: expected device {device}, got {valid_rows.device}"
        )
    if valid_rows.dtype not in _VALID_ROWS_DTYPES:
        raise ValueError(
            f"valid_rows: expected bool or integer dtype, got {valid_rows.dtype}"
        )
    vr = valid_rows.reshape(-1)
    if vr.numel() < M:
        raise ValueError(
            f"valid_rows: expected at least {M} elements, got {vr.numel()}"
        )
    if vr.dtype not in (torch.bool, torch.uint8, torch.int8):
        vr = (vr != 0).to(torch.uint8)
    return vr if vr.is_contiguous() else vr.contiguous()


def _mla_prefill_sparse_fp8_out(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor | None,
    softmax_scale: float,
    indptr: torch.Tensor | None = None,
    topk_length: torch.Tensor | None = None,
    q_scale: torch.Tensor | None = None,
    kv_scale: torch.Tensor | None = None,
    kv_b: torch.Tensor | None = None,
    indices_b: torch.Tensor | None = None,
    indptr_b: torch.Tensor | None = None,
    topk_length_b: torch.Tensor | None = None,
    kv_scale_b: torch.Tensor | None = None,
    valid_rows: torch.Tensor | None = None,
) -> None:
    # Runtime target discovery stays inside the opaque op, outside Dynamo.
    arch = str(get_gfx_runtime() or "").split(":", 1)[0]
    if arch != "gfx1250":
        raise NotImplementedError(
            "mla_prefill_sparse_fp8 requires non-strict gfx1250 "
            f"(plain FP8 K128 WMMA), got {arch or 'unknown'}"
        )
    if q_nope.shape[0] == 0:
        return
    from aiter.ops.flydsl.mla_kernels import flydsl_mla_prefill_sparse_fp8

    flydsl_mla_prefill_sparse_fp8(
        q_nope,
        q_rope,
        kv,
        indices,
        softmax_scale,
        indptr_a=indptr,
        topk_length_a=topk_length,
        q_scale=q_scale,
        kv_scale_a=kv_scale,
        kv_b=kv_b,
        indices_b=indices_b,
        indptr_b=indptr_b,
        topk_length_b=topk_length_b,
        kv_scale_b=kv_scale_b,
        valid_rows=valid_rows,
        return_lse=lse is not None,
        out=out,
        lse_out=lse,
    )


def _fake_mla_prefill_sparse_fp8_out(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor | None,
    softmax_scale: float,
    indptr: torch.Tensor | None = None,
    topk_length: torch.Tensor | None = None,
    q_scale: torch.Tensor | None = None,
    kv_scale: torch.Tensor | None = None,
    kv_b: torch.Tensor | None = None,
    indices_b: torch.Tensor | None = None,
    indptr_b: torch.Tensor | None = None,
    topk_length_b: torch.Tensor | None = None,
    kv_scale_b: torch.Tensor | None = None,
    valid_rows: torch.Tensor | None = None,
) -> None:
    return None


direct_register_custom_op(
    "mla_prefill_sparse_fp8_out",
    _mla_prefill_sparse_fp8_out,
    ["out", "lse"],
    fake_impl=_fake_mla_prefill_sparse_fp8_out,
)


def mla_prefill_sparse_fp8(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    softmax_scale: float,
    *,
    kv_format: str = "fp8_e4m3fn",
    q_rope: torch.Tensor | None = None,
    indptr: torch.Tensor | None = None,
    topk_length: torch.Tensor | None = None,
    q_scale: torch.Tensor | None = None,
    kv_scale: torch.Tensor | None = None,
    kv_b: torch.Tensor | None = None,
    indices_b: torch.Tensor | None = None,
    kv_format_b: str | None = None,
    indptr_b: torch.Tensor | None = None,
    topk_length_b: torch.Tensor | None = None,
    kv_scale_b: torch.Tensor | None = None,
    valid_rows: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    return_lse: bool = False,
    lse_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """FP8 sparse MLA prefill and optional single-launch dual-bank attention.

    Accepts either concatenated ``q`` ``[M, H, 576]`` (zero-copy split into
    512 NoPE + 64 RoPE) or split ``q`` ``[M, H, 512]`` + ``q_rope`` ``[M, H, 64]``
    in BF16 or FP8 E4M3FN, raw 576-byte FP8 E4M3FN KV pools (``[N, 576]``,
    ``[N, 1, 576]``, or view-flattenable ``[blocks, block_size, 576]``), dense
    ``[M, K]`` or CSR ``(indptr[M+1], indices[nnz])`` int32 slot indices with
    ``-1`` / out-of-range masking, and optional per-bank device FP32 decoding
    scales. ``q_scale`` is applied only for FP8 ``q`` and is ignored when
    ``q.dtype == torch.bfloat16`` (BF16 queries are dynamically quantized
    per head inside the kernel).

    Empty or invalid rows write exact ``0.0`` to ``out`` and ``-inf`` to the
    natural-log FP32 ``lse`` ``[M, H]``.
    """
    if (
        not isinstance(softmax_scale, (int, float))
        or isinstance(softmax_scale, bool)
        or not math.isfinite(softmax_scale)
        or softmax_scale < 0.0
    ):
        raise ValueError(
            f"softmax_scale: expected finite non-negative int/float, got {softmax_scale!r}"
        )
    if kv_format not in _SUPPORTED_KV_FORMATS:
        raise ValueError(
            f"unsupported kv_format={kv_format!r}, expected one of {_SUPPORTED_KV_FORMATS}"
        )
    if (kv_b is None) != (indices_b is None):
        raise ValueError("kv_b and indices_b must be provided together")
    if kv_b is None and (
        kv_format_b is not None
        or indptr_b is not None
        or topk_length_b is not None
        or kv_scale_b is not None
    ):
        raise ValueError("bank-B arguments require kv_b and indices_b")
    if kv_b is not None:
        fmt_b = kv_format if kv_format_b is None else kv_format_b
        if fmt_b not in _SUPPORTED_KV_FORMATS:
            raise ValueError(
                f"unsupported kv_format_b={fmt_b!r}, expected one of {_SUPPORTED_KV_FORMATS}"
            )

    _require_plain_tensor("q", q)
    if q.ndim != 3:
        raise ValueError(f"expected 3D q tensor, got {list(q.shape)}")
    if not q.is_cuda:
        raise ValueError(f"q must be a CUDA/ROCm tensor, got {q.device}")
    M, H, q_dim = q.shape
    if not (0 <= M <= _MAX_I32):
        raise ValueError(f"M: expected 0 <= M <= {_MAX_I32}, got {M}")
    if H <= 0 or (H % 16) != 0:
        raise ValueError(f"expected H positive multiple of 16, got {H}")
    if q.dtype not in (torch.bfloat16, torch.float8_e4m3fn):
        raise ValueError(f"q must be bfloat16 or float8_e4m3fn, got {q.dtype}")

    if q_rope is None:
        if q_dim != _KV_DIM:
            raise ValueError(
                f"expected concatenated q=[M, H, {_KV_DIM}] when q_rope is None, got {list(q.shape)}"
            )
        q_nope = q[..., :_NOPE_DIM]
        q_rope_view = q[..., _NOPE_DIM:]
    else:
        _require_plain_tensor("q_rope", q_rope)
        if q_dim != _NOPE_DIM:
            raise ValueError(
                f"expected split q=[M, H, {_NOPE_DIM}] when q_rope is given, got {list(q.shape)}"
            )
        if q_rope.ndim != 3 or tuple(q_rope.shape) != (M, H, _ROPE_DIM):
            raise ValueError(
                f"expected q_rope=[{M}, {H}, {_ROPE_DIM}], got {list(q_rope.shape)}"
            )
        if q_rope.dtype != q.dtype or q_rope.device != q.device:
            raise ValueError(
                f"q_rope dtype/device mismatch: {q_rope.dtype}/{q_rope.device} vs {q.dtype}/{q.device}"
            )
        q_nope = q
        q_rope_view = q_rope

    if q_nope.stride(-1) != 1 or q_rope_view.stride(-1) != 1:
        raise ValueError("q_nope and q_rope must have unit last stride")
    if not (
        0 <= q_nope.stride(1) < _MAX_STRIDE_H
        and 0 <= q_rope_view.stride(1) < _MAX_STRIDE_H
    ):
        raise ValueError(
            f"q_nope/q_rope head stride must be in [0, {_MAX_STRIDE_H}), "
            f"got {q_nope.stride(1)}, {q_rope_view.stride(1)}"
        )
    q_elem = q_nope.element_size()
    if (
        (q_nope.stride(1) * q_elem) % 16 != 0
        or (q_rope_view.stride(1) * q_elem) % 16 != 0
        or (M > 1 and (q_nope.stride(0) * q_elem) % 16 != 0)
        or (M > 1 and (q_rope_view.stride(0) * q_elem) % 16 != 0)
    ):
        raise ValueError("q_nope and q_rope row/head strides must be 16-byte aligned")
    _require_aligned_ptr("q_nope", q_nope, 16)
    _require_aligned_ptr("q_rope", q_rope_view, 16)

    device = q.device
    kv_2d = _as_kv_2d("kv", kv, allow_empty=(M == 0))
    if kv_2d.device != device:
        raise ValueError(f"kv: expected device {device}, got {kv_2d.device}")
    indptr_a = _validate_i32_1d("indptr", indptr, M + 1, device)
    idx_a = _validate_indices("indices", indices, indptr_a, M, device)
    tl_a = _validate_i32_1d("topk_length", topk_length, M, device)

    q_scale_v = _validate_scale("q_scale", q_scale, device)
    if q.dtype == torch.bfloat16:
        q_scale_v = None
    kv_scale_a = _validate_scale("kv_scale", kv_scale, device)

    if kv_b is not None:
        kv_b_2d = _as_kv_2d("kv_b", kv_b, allow_empty=(M == 0))
        if kv_b_2d.device != device:
            raise ValueError(f"kv_b: expected device {device}, got {kv_b_2d.device}")
        indptr_b_v = _validate_i32_1d("indptr_b", indptr_b, M + 1, device)
        idx_b = _validate_indices("indices_b", indices_b, indptr_b_v, M, device)
        tl_b = _validate_i32_1d("topk_length_b", topk_length_b, M, device)
        kv_scale_b_v = _validate_scale("kv_scale_b", kv_scale_b, device)
    else:
        kv_b_2d = None
        indptr_b_v = None
        idx_b = None
        tl_b = None
        kv_scale_b_v = None

    vr = _validate_valid_rows(valid_rows, M, device)

    if out is None:
        out = torch.empty((M, H, _NOPE_DIM), dtype=torch.bfloat16, device=device)
    else:
        _require_plain_tensor("out", out)
        if (
            out.dtype != torch.bfloat16
            or tuple(out.shape) != (M, H, _NOPE_DIM)
            or out.stride(2) != 1
            or not (_NOPE_DIM <= out.stride(1) < _MAX_STRIDE_H)
            or (M > 1 and out.stride(0) < H * out.stride(1))
            or (out.stride(1) * 2) % 16 != 0
            or (M > 1 and (out.stride(0) * 2) % 16 != 0)
            or out.device != device
        ):
            raise ValueError(
                f"out: expected non-overlapping 16B-aligned bf16 [{M}, {H}, {_NOPE_DIM}] "
                f"with unit last stride on {device}, got {out.dtype} {list(out.shape)} "
                f"stride={tuple(out.stride())} on {out.device}"
            )
        _require_aligned_ptr("out", out, 16)

    if lse_out is not None and not return_lse:
        raise ValueError("supplying lse_out requires return_lse=True")
    if return_lse:
        if lse_out is None:
            lse_out = torch.empty((M, H), dtype=torch.float32, device=device)
        else:
            _require_plain_tensor("lse_out", lse_out)
            if (
                lse_out.dtype != torch.float32
                or tuple(lse_out.shape) != (M, H)
                or lse_out.stride(1) != 1
                or (M > 1 and lse_out.stride(0) < H)
                or lse_out.device != device
            ):
                raise ValueError(
                    f"lse_out: expected non-overlapping fp32 [{M}, {H}] with stride(1)==1 "
                    f"on {device}, got {lse_out.dtype} {list(lse_out.shape)} "
                    f"stride={tuple(lse_out.stride())} on {lse_out.device}"
                )
            _require_aligned_ptr("lse_out", lse_out, 4)

    _check_no_storage_overlap(
        [("out", out), ("lse_out", lse_out)],
        [
            ("q", q),
            ("q_rope", q_rope),
            ("kv", kv),
            ("indices", indices),
            ("indptr", indptr),
            ("topk_length", topk_length),
            ("q_scale", q_scale),
            ("kv_scale", kv_scale),
            ("kv_b", kv_b),
            ("indices_b", indices_b),
            ("indptr_b", indptr_b),
            ("topk_length_b", topk_length_b),
            ("kv_scale_b", kv_scale_b),
            ("valid_rows", valid_rows),
        ],
    )

    torch.ops.aiter.mla_prefill_sparse_fp8_out(
        q_nope,
        q_rope_view,
        kv_2d,
        idx_a,
        out,
        lse_out,
        float(softmax_scale),
        indptr_a,
        tl_a,
        q_scale_v,
        kv_scale_a,
        kv_b_2d,
        idx_b,
        indptr_b_v,
        tl_b,
        kv_scale_b_v,
        vr,
    )
    return out, lse_out
