# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.runtime.device import get_rocm_arch

from aiter.jit.utils.chip_info import get_gfx_runtime, get_lds_capacity_bytes

from .kernels.tensor_shim import _run_compiled, current_stream_arg, ptr_arg, span_bytes

__all__ = [
    "flydsl_mla_decode_reduce",
    "flydsl_mla_pagesize1_bf16_bf16",
    "flydsl_mla_pagesize1_fp8_fp8",
    "flydsl_mla_pagesize64_fp8_fp8",
    "flydsl_mla_prefill_sparse_fp8",
    "flydsl_mla_prefill_sparse_fp8_supported",
]

_PAGESIZE1_NUM_Q_HEADS = (16, 32, 64, 96, 128)
_PAGESIZE1_PACKED_Q_HEADS = 64


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _require_runtime(condition, message):
    if not condition:
        raise RuntimeError(message)


def _require_layout(name, tensor, dtype, shape=None):
    """Check the dtype, shape and contiguity a kernel argument must satisfy.

    ``shape`` entries may be ``None`` to leave a dimension free.
    """
    _require(tensor.dtype == dtype, f"{name}: expected {dtype}, got {tensor.dtype}")
    if shape is not None:
        actual = tuple(tensor.shape)
        ok = len(actual) == len(shape) and all(
            want is None or got == want for got, want in zip(actual, shape)
        )
        _require(ok, f"{name}: expected shape {list(shape)}, got {list(actual)}")
    _require(tensor.is_contiguous(), f"{name}: expected a contiguous tensor")


def _validate_pagesize1_inputs(
    split_data,
    split_lse,
    final_output,
    q,
    kv_buffer,
    kv_page_indices,
    work_indptr,
    work_info,
    softmax_scale,
    q_scale,
    kv_scale,
    final_lse,
    max_seqlen_q,
    causal,
    qkv_dtype,
):
    arch = str(get_rocm_arch() or "").split(":", 1)[0]
    _require_runtime(
        arch in ("gfx1250", "gfx1250-strict"),
        f"expected gfx1250, got {arch or 'unknown'}",
    )
    softmax_scale = float(softmax_scale)
    max_seqlen_q = int(max_seqlen_q)
    total_q = q.size(0)
    num_q_heads = q.size(1)
    _require(
        num_q_heads in _PAGESIZE1_NUM_Q_HEADS,
        f"q: expected one of {list(_PAGESIZE1_NUM_Q_HEADS)} heads, got {num_q_heads}",
    )
    _require(
        max_seqlen_q in (1, 2, 3, 4) or num_q_heads > _PAGESIZE1_PACKED_Q_HEADS,
        f"max_seqlen_q: expected one of [1, 2, 3, 4], got {max_seqlen_q}",
    )
    _require(
        num_q_heads > _PAGESIZE1_PACKED_Q_HEADS
        or num_q_heads * max_seqlen_q <= 2 * _PAGESIZE1_PACKED_Q_HEADS,
        f"q: {num_q_heads} heads support max_seqlen_q up to "
        f"{min(4, 2 * _PAGESIZE1_PACKED_Q_HEADS // num_q_heads)}, got {max_seqlen_q}",
    )
    _require_layout("q", q, qkv_dtype, (total_q, num_q_heads, 576))
    _require_layout("kv_buffer", kv_buffer, qkv_dtype, (None, 1, 1, 576))
    _require_layout("split_data", split_data, torch.float32, (None, num_q_heads, 512))
    _require_layout(
        "split_lse", split_lse, torch.float32, (split_data.size(0), num_q_heads)
    )
    _require_layout(
        "final_output", final_output, torch.bfloat16, (total_q, num_q_heads, 512)
    )
    _require_layout("kv_page_indices", kv_page_indices, torch.int32)
    _require_layout("work_indptr", work_indptr, torch.int32)
    _require_layout("work_info", work_info, torch.int32, (None, 8))
    if qkv_dtype == torch.float8_e4m3fn:
        for name, scale in (("q_scale", q_scale), ("kv_scale", kv_scale)):
            _require(scale is not None, f"{name}: expected a float32 scalar tensor")
    # Only the work items the planner left un-split write here; the ones it did
    # split are the reduce's job. None means the caller wants no LSE at all.
    if final_lse is not None:
        _require_layout("final_lse", final_lse, torch.float32, (total_q, num_q_heads))

    properties = torch.cuda.get_device_properties(q.device)
    lds_size = getattr(properties, "shared_memory_per_multiprocessor", None)
    lds_size = int(lds_size) if lds_size is not None else get_lds_capacity_bytes(arch)
    return (
        work_indptr.numel() - 1,
        lds_size,
        softmax_scale,
        num_q_heads,
        max_seqlen_q,
        int(bool(causal)),
        int(final_lse is not None),
    )


def _run_pagesize1(
    launch,
    qkv_dtype,
    qkv_type,
    split_data,
    split_lse,
    final_output,
    q,
    kv_buffer,
    kv_page_indices,
    work_indptr,
    work_info,
    softmax_scale,
    q_scale,
    kv_scale,
    final_lse,
    max_seqlen_q,
    causal,
    qo_indptr,
    kv_indptr,
    g_kv_indptr,
    cp_world_size,
    cp_rank,
    stream,
):
    (
        num_cus,
        lds_size,
        softmax_scale,
        num_q_heads,
        max_seqlen_q,
        causal,
        write_final_lse,
    ) = _validate_pagesize1_inputs(
        split_data,
        split_lse,
        final_output,
        q,
        kv_buffer,
        kv_page_indices,
        work_indptr,
        work_info,
        softmax_scale,
        q_scale,
        kv_scale,
        final_lse,
        max_seqlen_q,
        causal,
        qkv_dtype,
    )
    cp_world_size = int(cp_world_size)
    cp_rank = int(cp_rank)
    _require(cp_world_size >= 1, f"cp_world_size: expected >= 1, got {cp_world_size}")
    cp_round_robin = int(cp_world_size > 1 and bool(causal))
    if cp_round_robin:
        _require(
            0 <= cp_rank < cp_world_size,
            f"cp_rank: expected in [0, {cp_world_size}), got {cp_rank}",
        )
        _require(
            qo_indptr is not None and kv_indptr is not None and g_kv_indptr is not None,
            "round-robin CP needs qo_indptr, kv_indptr and g_kv_indptr",
        )
        _require_layout("qo_indptr", qo_indptr, torch.int32, (None,))
        _require_layout("kv_indptr", kv_indptr, torch.int32, (qo_indptr.numel(),))
        _require_layout("g_kv_indptr", g_kv_indptr, torch.int32, (qo_indptr.numel(),))
    if stream is None:
        stream = torch.cuda.current_stream(q.device)
    buffers = (
        ptr_arg(split_data, fx.Float32),
        ptr_arg(split_lse, fx.Float32),
        ptr_arg(final_output, fx.BFloat16),
        (
            flyc.from_c_void_p(fx.Float32, 0)
            if final_lse is None
            else ptr_arg(final_lse, fx.Float32)
        ),
        ptr_arg(q, qkv_type),
        ptr_arg(kv_buffer, qkv_type),
        ptr_arg(kv_page_indices, fx.Int32),
        ptr_arg(work_indptr, fx.Int32),
        ptr_arg(work_info, fx.Int32),
        *(
            (
                flyc.from_c_void_p(fx.Float32, 0)
                if scale is None
                else ptr_arg(scale, fx.Float32)
            )
            for scale in (q_scale, kv_scale)
        ),
        softmax_scale,
        kv_buffer.size(0),
        kv_page_indices.numel(),
        (
            ptr_arg(qo_indptr, fx.Int32)
            if cp_round_robin
            else flyc.from_c_void_p(fx.Int32, 0)
        ),
        (
            ptr_arg(kv_indptr, fx.Int32)
            if cp_round_robin
            else flyc.from_c_void_p(fx.Int32, 0)
        ),
        (
            ptr_arg(g_kv_indptr, fx.Int32)
            if cp_round_robin
            else flyc.from_c_void_p(fx.Int32, 0)
        ),
        cp_world_size if cp_round_robin else 1,
        cp_rank if cp_round_robin else 0,
    )
    _run_compiled(
        launch,
        *buffers,
        num_q_heads,
        max_seqlen_q,
        causal,
        cp_round_robin,
        write_final_lse,
        num_cus,
        lds_size,
        stream,
        specialization_key=(
            num_q_heads,
            max_seqlen_q,
            causal,
            cp_round_robin,
            write_final_lse,
            num_cus,
            lds_size,
        ),
    )


def flydsl_mla_pagesize1_fp8_fp8(
    split_data,
    split_lse,
    final_output,
    q,
    kv_buffer,
    kv_page_indices,
    work_indptr,
    work_info,
    softmax_scale,
    *,
    q_scale,
    kv_scale,
    final_lse=None,
    max_seqlen_q=1,
    causal=False,
    qo_indptr=None,
    kv_indptr=None,
    g_kv_indptr=None,
    cp_world_size=1,
    cp_rank=0,
    stream=None,
):
    from .kernels.mla_gfx1250.mla_pagesize1_fp8_fp8 import (
        launch_mla_pagesize1_fp8_fp8,
    )

    _run_pagesize1(
        launch_mla_pagesize1_fp8_fp8,
        torch.float8_e4m3fn,
        fx.Int8,
        split_data,
        split_lse,
        final_output,
        q,
        kv_buffer,
        kv_page_indices,
        work_indptr,
        work_info,
        softmax_scale,
        q_scale,
        kv_scale,
        final_lse,
        max_seqlen_q,
        causal,
        qo_indptr,
        kv_indptr,
        g_kv_indptr,
        cp_world_size,
        cp_rank,
        stream,
    )


def flydsl_mla_pagesize1_bf16_bf16(
    split_data,
    split_lse,
    final_output,
    q,
    kv_buffer,
    kv_page_indices,
    work_indptr,
    work_info,
    softmax_scale,
    *,
    final_lse=None,
    max_seqlen_q=1,
    causal=False,
    qo_indptr=None,
    kv_indptr=None,
    g_kv_indptr=None,
    cp_world_size=1,
    cp_rank=0,
    stream=None,
):
    """BF16 Q/KV form of :func:`flydsl_mla_pagesize1_fp8_fp8`; no scales."""
    from .kernels.mla_gfx1250.mla_pagesize1_bf16_bf16 import (
        launch_mla_pagesize1_bf16_bf16,
    )

    _run_pagesize1(
        launch_mla_pagesize1_bf16_bf16,
        torch.bfloat16,
        fx.BFloat16,
        split_data,
        split_lse,
        final_output,
        q,
        kv_buffer,
        kv_page_indices,
        work_indptr,
        work_info,
        softmax_scale,
        None,
        None,
        final_lse,
        max_seqlen_q,
        causal,
        qo_indptr,
        kv_indptr,
        g_kv_indptr,
        cp_world_size,
        cp_rank,
        stream,
    )


def _validate_pagesize64_inputs(
    split_data,
    split_lse,
    q,
    kv_buffer,
    kv_indptr,
    kv_page_indices,
    kv_last_page_lens,
    qo_indptr,
    num_kv_splits_indptr,
    q_scale,
    kv_scale,
    num_splits,
    page_size,
):

    batch = q.size(0)
    fp8 = torch.float8_e4m3fn
    _require_layout("kv_buffer", kv_buffer, fp8, (None, 64 * 576))
    for name, tensor, shape in (
        ("kv_indptr", kv_indptr, (batch + 1,)),
        ("kv_page_indices", kv_page_indices, None),
        ("kv_last_page_lens", kv_last_page_lens, (batch,)),
        ("qo_indptr", qo_indptr, (batch + 1,)),
        ("num_kv_splits_indptr", num_kv_splits_indptr, (batch + 1,)),
        ("q_scale", q_scale, (1,)),
        ("kv_scale", kv_scale, (1,)),
    ):
        dtype = torch.float32 if name.endswith("scale") else torch.int32
        _require_layout(name, tensor, dtype, shape)

    if num_splits == 1:
        _require_layout("split_data", split_data, torch.bfloat16, (batch, 128, 512))
    else:
        _require_layout(
            "split_data", split_data, torch.float32, (batch, num_splits, 128, 512)
        )
    _require_layout("split_lse", split_lse, torch.float32, (batch, num_splits, 128, 1))
    return batch


def flydsl_mla_pagesize64_fp8_fp8(
    split_data,
    split_lse,
    q,
    kv_buffer,
    kv_indptr,
    kv_page_indices,
    kv_last_page_lens,
    qo_indptr,
    num_kv_splits_indptr,
    q_scale,
    kv_scale,
    softmax_scale,
    num_splits,
    *,
    page_size=64,
    stream=None,
):
    batch = _validate_pagesize64_inputs(
        split_data,
        split_lse,
        q,
        kv_buffer,
        kv_indptr,
        kv_page_indices,
        kv_last_page_lens,
        qo_indptr,
        num_kv_splits_indptr,
        q_scale,
        kv_scale,
        num_splits,
        page_size,
    )
    from .kernels.mla_gfx1250.mla_pagesize64_fp8_fp8 import (
        launch_mla_pagesize64_fp8_fp8,
    )

    if stream is None:
        stream = torch.cuda.current_stream(q.device)
    output_type = fx.BFloat16 if num_splits == 1 else fx.Float32
    _run_compiled(
        launch_mla_pagesize64_fp8_fp8,
        ptr_arg(split_data, output_type),
        ptr_arg(split_lse, fx.Float32),
        ptr_arg(q, fx.Int8),
        ptr_arg(kv_buffer, fx.Int8),
        ptr_arg(kv_indptr, fx.Int32),
        ptr_arg(kv_page_indices, fx.Int32),
        ptr_arg(kv_last_page_lens, fx.Int32),
        ptr_arg(qo_indptr, fx.Int32),
        ptr_arg(num_kv_splits_indptr, fx.Int32),
        ptr_arg(q_scale, fx.Float32),
        ptr_arg(kv_scale, fx.Float32),
        float(softmax_scale),
        batch,
        num_splits,
        int(num_splits == 1),
        stream,
        specialization_key=int(num_splits == 1),
    )


def flydsl_mla_decode_reduce(
    split_data,  # fp32 [total_tokens, num_splits, num_heads, v_head_dim]
    split_lse,  # fp32 [total_tokens, num_splits, num_heads, 1]
    seqused_k,  # int32 [batch]
    out,  # [total_tokens, num_heads, v_head_dim]
    num_splits,
    num_tokens_per_seq,
    stream=None,
):
    """Merge the per-split partials of :func:`flydsl_mla_decode_fwd` into ``out``.

    Split out as its own entry point so a caller that ran stage 1 with
    ``skip_reduce`` can drive the merge itself, and so the two stages can be
    timed independently.
    """
    from .kernels.mla_reduce import compile_mla_decode_reduce

    total_tokens, _, num_heads, v_head_dim = split_data.shape
    out_dtype = "bf16" if out.dtype == torch.bfloat16 else "fp16"
    launch = compile_mla_decode_reduce(H=num_heads, Dv=v_head_dim, out_dtype=out_dtype)
    if stream is None:
        stream = torch.cuda.current_stream(out.device)
    out_type = fx.BFloat16 if out_dtype == "bf16" else fx.Float16
    _run_compiled(
        launch,
        ptr_arg(split_data, fx.Float32),
        ptr_arg(split_lse, fx.Float32),
        ptr_arg(seqused_k, fx.Int32),
        ptr_arg(out, out_type),
        total_tokens,
        seqused_k.numel(),
        num_splits,
        num_tokens_per_seq,
        stream,
    )
    return out


_SPARSE_PREFILL_INT16_MAX_ROWS = 32767
_SPARSE_PREFILL_MAX_I32 = (1 << 31) - 1
_SPARSE_PREFILL_MAX_U32 = 0xFFFFFFFF
_SPARSE_PREFILL_MAX_STRIDE_H = 1 << 30
_SPARSE_PREFILL_Q_DTYPES = (torch.bfloat16, torch.float8_e4m3fn)
_SPARSE_PREFILL_KV_DTYPES = (torch.float8_e4m3fn,)
_SPARSE_PREFILL_IDX_DTYPES = (torch.int32, torch.int64)
_SPARSE_PREFILL_VALID_ROWS_DTYPES = (
    torch.bool,
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
)


def _is_fake_tensor(t) -> bool:
    return type(t).__name__ == "FakeTensor" or "fake_tensor" in type(t).__module__


def _is_plain_tensor(t) -> bool:
    return (
        isinstance(t, torch.Tensor)
        and t.layout == torch.strided
        and not t.is_neg()
        and not t.is_conj()
    )


def _require_plain_tensor(name, t):
    _require(
        _is_plain_tensor(t),
        f"{name}: expected plain strided tensor without lazy negation or conjugation",
    )


def _require_aligned_ptr(name, t, align):
    if t.numel() > 0 and not _is_fake_tensor(t):
        _require(
            t.data_ptr() % align == 0,
            f"{name}: data_ptr must be {align}-byte aligned, got {hex(t.data_ptr())}",
        )


def _tensor_byte_range(t):
    if t is None or t.numel() == 0 or _is_fake_tensor(t):
        return None
    start = t.data_ptr()
    return (start, start + span_bytes(t))


def _check_no_storage_overlap(out_entries, in_entries):
    out_ranges = []
    for name, t in out_entries:
        r = _tensor_byte_range(t)
        if r is not None:
            out_ranges.append((name, r))
    for i in range(len(out_ranges)):
        n1, (s1, e1) = out_ranges[i]
        for j in range(i + 1, len(out_ranges)):
            n2, (s2, e2) = out_ranges[j]
            _require(
                not (s1 < e2 and s2 < e1),
                f"{n1} and {n2} must not alias or overlap in memory",
            )
    for in_name, t in in_entries:
        r_in = _tensor_byte_range(t)
        if r_in is None:
            continue
        si, ei = r_in
        for out_name, (so, eo) in out_ranges:
            _require(
                not (so < ei and si < eo),
                f"{out_name} must not alias or overlap input {in_name} in memory",
            )


def _try_flatten_sparse_kv_2d(kv):
    if kv.dim() == 2:
        return kv
    if kv.dim() == 3 and kv.shape[1] == 1:
        return kv.squeeze(1)
    if kv.dim() == 4 and kv.shape[1:3] == (1, 1):
        return kv.squeeze(2).squeeze(1)
    if kv.dim() >= 3:
        try:
            return kv.view(-1, kv.shape[-1])
        except RuntimeError:
            return None
    return None


def _as_sparse_kv_2d(name, kv, device, kv_dim=576, *, allow_empty=False):
    _require_plain_tensor(name, kv)
    _require(kv.device == device, f"{name}: expected device {device}, got {kv.device}")
    if kv.dim() < 2:
        raise ValueError(f"{name}: expected >=2D KV tensor, got {list(kv.shape)}")
    kv_2d = _try_flatten_sparse_kv_2d(kv)
    if kv_2d is None:
        raise ValueError(
            f"{name}: shape {list(kv.shape)} with strides {tuple(kv.stride())} "
            "is not view-flattenable to 2D without copying"
        )
    _require(
        kv_2d.dim() == 2
        and (allow_empty or kv_2d.shape[0] > 0)
        and kv_2d.shape[0] <= _SPARSE_PREFILL_MAX_I32
        and kv_2d.shape[1] >= kv_dim,
        f"{name}: expected non-empty shape [P<={_SPARSE_PREFILL_MAX_I32}, >={kv_dim}], "
        f"got {list(kv.shape)}",
    )
    _require(
        kv_2d.stride(1) == 1,
        f"{name}: expected unit last stride, got {tuple(kv_2d.stride())}",
    )
    _require(
        kv_dim <= kv_2d.stride(0) <= _SPARSE_PREFILL_MAX_U32,
        f"{name}: expected row stride in [{kv_dim}, {_SPARSE_PREFILL_MAX_U32}], "
        f"got {kv_2d.stride(0)}",
    )
    _require(
        kv_2d.dtype in _SPARSE_PREFILL_KV_DTYPES,
        f"{name}: expected float8_e4m3fn, got {kv_2d.dtype}",
    )
    _require_aligned_ptr(name, kv_2d, 4)
    return kv_2d


def _as_sparse_idx_2d(name, idx, M, device):
    _require_plain_tensor(name, idx)
    _require(
        idx.device == device, f"{name}: expected device {device}, got {idx.device}"
    )
    _require(
        idx.dtype in _SPARSE_PREFILL_IDX_DTYPES,
        f"{name}: expected int32 or int64, got {idx.dtype}",
    )
    idx_2d = idx.squeeze(1) if idx.dim() == 3 and idx.shape[1] == 1 else idx
    _require(
        idx_2d.dim() == 2
        and idx_2d.shape[0] == M
        and idx_2d.shape[1] <= _SPARSE_PREFILL_MAX_I32,
        f"{name}: expected shape [{M}, K<={_SPARSE_PREFILL_MAX_I32}] or [{M}, 1, K], "
        f"got {list(idx.shape)}",
    )
    if idx_2d.dtype != torch.int32:
        idx_2d = idx_2d.to(torch.int32)
    if idx_2d.stride(1) != 1:
        idx_2d = idx_2d.contiguous()
    _require_aligned_ptr(name, idx_2d, 4)
    return idx_2d


def _as_sparse_idx_1d(name, idx, device):
    _require_plain_tensor(name, idx)
    _require(
        idx.device == device, f"{name}: expected device {device}, got {idx.device}"
    )
    _require(
        idx.dtype in _SPARSE_PREFILL_IDX_DTYPES,
        f"{name}: expected int32 or int64, got {idx.dtype}",
    )
    _require(idx.dim() == 1, f"{name}: CSR indices must be 1D, got {list(idx.shape)}")
    if idx.dtype != torch.int32:
        idx = idx.to(torch.int32)
    if not idx.is_contiguous():
        idx = idx.contiguous()
    _require_aligned_ptr(name, idx, 4)
    return idx


def _as_sparse_i32_1d(name, tensor, min_len, device):
    _require_plain_tensor(name, tensor)
    _require(
        tensor.device == device,
        f"{name}: expected device {device}, got {tensor.device}",
    )
    _require(
        tensor.dtype in _SPARSE_PREFILL_IDX_DTYPES,
        f"{name}: expected int32 or int64, got {tensor.dtype}",
    )
    t = tensor.reshape(-1)
    _require(
        t.numel() >= min_len,
        f"{name}: expected at least {min_len} elements, got {t.numel()}",
    )
    if t.dtype != torch.int32:
        t = t.to(torch.int32)
    if not t.is_contiguous():
        t = t.contiguous()
    _require_aligned_ptr(name, t, 4)
    return t


def _as_sparse_valid_rows(valid_rows, M, device):
    _require_plain_tensor("valid_rows", valid_rows)
    _require(
        valid_rows.device == device,
        f"valid_rows: expected device {device}, got {valid_rows.device}",
    )
    _require(
        valid_rows.dtype in _SPARSE_PREFILL_VALID_ROWS_DTYPES,
        f"valid_rows: expected bool or integer dtype, got {valid_rows.dtype}",
    )
    vr = valid_rows.reshape(-1)
    _require(
        vr.numel() >= M,
        f"valid_rows: expected at least {M} elements, got {vr.numel()}",
    )
    if vr.dtype not in (torch.bool, torch.uint8, torch.int8):
        vr = (vr != 0).to(torch.uint8)
    if not vr.is_contiguous():
        vr = vr.contiguous()
    return vr


def _as_sparse_scale_ptr(name, scale, device, *, use_value=True):
    if scale is None:
        return flyc.from_c_void_p(fx.Float32, 0)
    _require_plain_tensor(name, scale)
    _require(
        scale.numel() == 1 and scale.dtype == torch.float32 and scale.device == device,
        f"{name}: expected 1-element float32 tensor on {device}, "
        f"got {type(scale).__name__} "
        f"{getattr(scale, 'dtype', None)} {list(scale.shape) if isinstance(scale, torch.Tensor) else ''}",
    )
    if not scale.is_contiguous():
        scale = scale.contiguous()
    _require_aligned_ptr(name, scale, 4)
    if not use_value:
        return flyc.from_c_void_p(fx.Float32, 0)
    return ptr_arg(scale, fx.Float32)


def flydsl_mla_prefill_sparse_fp8_supported(q_nope, q_rope, kv, d_v=512):
    """Return True if inputs match the gfx1250 raw-576B FlyDSL sparse MLA prefill kernel."""
    arch = str(get_gfx_runtime() or "").split(":", 1)[0]
    if arch != "gfx1250" or d_v != 512:
        return False
    if not (
        _is_plain_tensor(q_nope) and _is_plain_tensor(q_rope) and _is_plain_tensor(kv)
    ):
        return False
    if not (
        q_nope.is_cuda
        and q_rope.device == q_nope.device
        and kv.device == q_nope.device
        and q_nope.dim() == 3
        and q_rope.dim() == 3
    ):
        return False
    M, H, d_nope = q_nope.shape
    if not (
        0 <= M <= _SPARSE_PREFILL_MAX_I32
        and H > 0
        and H % 16 == 0
        and d_nope == 512
        and tuple(q_rope.shape) == (M, H, 64)
        and q_nope.dtype in _SPARSE_PREFILL_Q_DTYPES
        and q_rope.dtype == q_nope.dtype
        and q_nope.stride(-1) == 1
        and q_rope.stride(-1) == 1
        and 0 <= q_nope.stride(1) < _SPARSE_PREFILL_MAX_STRIDE_H
        and 0 <= q_rope.stride(1) < _SPARSE_PREFILL_MAX_STRIDE_H
    ):
        return False
    q_elem = q_nope.element_size()
    if (
        (q_nope.stride(1) * q_elem) % 16 != 0
        or (q_rope.stride(1) * q_elem) % 16 != 0
        or (M > 1 and (q_nope.stride(0) * q_elem) % 16 != 0)
        or (M > 1 and (q_rope.stride(0) * q_elem) % 16 != 0)
    ):
        return False
    if (
        M > 0
        and not _is_fake_tensor(q_nope)
        and (q_nope.data_ptr() % 16 != 0 or q_rope.data_ptr() % 16 != 0)
    ):
        return False
    if kv.dim() < 2 or kv.dtype not in _SPARSE_PREFILL_KV_DTYPES:
        return False
    kv_2d = _try_flatten_sparse_kv_2d(kv)
    if kv_2d is None:
        return False
    if not (
        (M == 0 or kv_2d.shape[0] > 0)
        and kv_2d.shape[0] <= _SPARSE_PREFILL_MAX_I32
        and kv_2d.shape[1] >= 576
        and kv_2d.stride(1) == 1
        and 576 <= kv_2d.stride(0) <= _SPARSE_PREFILL_MAX_U32
    ):
        return False
    return not (
        kv_2d.numel() > 0 and not _is_fake_tensor(kv_2d) and kv_2d.data_ptr() % 4 != 0
    )


def flydsl_mla_prefill_sparse_fp8(
    q_nope,
    q_rope,
    kv_a,
    indices_a,
    sm_scale,
    *,
    indptr_a=None,
    topk_length_a=None,
    q_scale=None,
    kv_scale_a=None,
    kv_b=None,
    indices_b=None,
    indptr_b=None,
    topk_length_b=None,
    kv_scale_b=None,
    valid_rows=None,
    return_lse=False,
    out=None,
    lse_out=None,
    allow_int16_idx=True,
    num_waves=None,
    pad_amount=16,
    num_stages=2,
    split_kv=1,
    stream=None,
):
    """Raw-576B FP8 sparse MLA prefill & single-launch dual-bank on gfx1250."""
    arch = str(get_gfx_runtime() or "").split(":", 1)[0]
    if arch != "gfx1250":
        raise NotImplementedError(
            "flydsl_mla_prefill_sparse_fp8 requires non-strict gfx1250 "
            f"(plain FP8 K128 WMMA), got {arch or 'unknown'}"
        )
    _require(
        isinstance(sm_scale, (int, float))
        and not isinstance(sm_scale, bool)
        and math.isfinite(sm_scale)
        and sm_scale >= 0.0,
        f"sm_scale: expected finite non-negative int/float, got {sm_scale!r}",
    )
    _require_plain_tensor("q_nope", q_nope)
    _require_plain_tensor("q_rope", q_rope)
    _require(
        q_nope.dim() == 3 and q_rope.dim() == 3,
        f"expected 3D q_nope/q_rope, got {list(q_nope.shape)} and {list(q_rope.shape)}",
    )
    _require(
        q_nope.is_cuda,
        f"q_nope must be a CUDA/ROCm tensor, got {q_nope.device}",
    )
    device = q_nope.device
    _require(
        q_rope.device == device,
        f"q_rope: expected device {device}, got {q_rope.device}",
    )
    M, H, d_nope = q_nope.shape
    _require(
        0 <= M <= _SPARSE_PREFILL_MAX_I32,
        f"M: expected 0 <= M <= {_SPARSE_PREFILL_MAX_I32}, got {M}",
    )
    _require(
        tuple(q_rope.shape) == (M, H, 64),
        f"expected q_rope=[{M}, {H}, 64], got {list(q_rope.shape)}",
    )
    _require(d_nope == 512, f"expected D_nope=512, got {d_nope}")
    _require(H > 0 and H % 16 == 0, f"expected H positive multiple of 16, got {H}")
    _require(
        q_nope.dtype in _SPARSE_PREFILL_Q_DTYPES and q_rope.dtype == q_nope.dtype,
        f"unsupported Q dtypes: {q_nope.dtype}, {q_rope.dtype}",
    )
    _require(
        q_nope.stride(-1) == 1 and q_rope.stride(-1) == 1,
        "expected unit last stride for q_nope and q_rope",
    )
    _require(
        0 <= q_nope.stride(1) < _SPARSE_PREFILL_MAX_STRIDE_H
        and 0 <= q_rope.stride(1) < _SPARSE_PREFILL_MAX_STRIDE_H,
        f"q_nope/q_rope head stride must be in [0, {_SPARSE_PREFILL_MAX_STRIDE_H}), "
        f"got {q_nope.stride(1)}, {q_rope.stride(1)}",
    )
    q_elem = q_nope.element_size()
    _require(
        (q_nope.stride(1) * q_elem) % 16 == 0
        and (q_rope.stride(1) * q_elem) % 16 == 0
        and (M <= 1 or (q_nope.stride(0) * q_elem) % 16 == 0)
        and (M <= 1 or (q_rope.stride(0) * q_elem) % 16 == 0),
        "q_nope and q_rope row/head strides must be 16-byte aligned",
    )
    _require_aligned_ptr("q_nope", q_nope, 16)
    _require_aligned_ptr("q_rope", q_rope, 16)
    _require(
        (kv_b is None) == (indices_b is None),
        "kv_b and indices_b must be provided together",
    )
    _require(
        kv_b is not None
        or (indptr_b is None and topk_length_b is None and kv_scale_b is None),
        "bank-B arguments require kv_b and indices_b",
    )
    _require(
        lse_out is None or return_lse,
        "supplying lse_out requires return_lse=True",
    )
    if num_waves is not None:
        _require(
            type(num_waves) is int and num_waves in (1, 2, 4),
            f"num_waves: expected 1, 2, or 4, got {num_waves!r}",
        )
    _require(
        type(pad_amount) is int and pad_amount in (0, 16),
        f"pad_amount: expected 0 or 16, got {pad_amount!r}",
    )
    _require(
        type(num_stages) is int and num_stages in (2, 3),
        f"num_stages: expected 2 or 3, got {num_stages!r}",
    )
    _require(
        type(split_kv) is int and split_kv in (0, 1),
        f"split_kv: expected 0 or 1, got {split_kv!r}",
    )
    if stream is not None:
        if isinstance(stream, torch.cuda.Stream):
            _require(
                stream.device == device,
                f"stream: expected device {device}, got {stream.device}",
            )
        elif not isinstance(stream, fx.Stream):
            raise ValueError(
                f"stream: expected torch.cuda.Stream or fx.Stream, got {type(stream).__name__}"
            )

    kv_a_2d = _as_sparse_kv_2d("kv_a", kv_a, device, allow_empty=(M == 0))
    P_a = int(kv_a_2d.shape[0])
    csr_a = indptr_a is not None
    if csr_a:
        indptr_a_1d = _as_sparse_i32_1d("indptr_a", indptr_a, M + 1, device)
        idx_a_buf = _as_sparse_idx_1d("indices_a", indices_a, device)
        topk_a = 0
        idx_a_stride_m = 0
    else:
        idx_a_buf = _as_sparse_idx_2d("indices_a", indices_a, M, device)
        topk_a = int(idx_a_buf.shape[1])
        idx_a_stride_m = int(idx_a_buf.stride(0))

    len_a = topk_length_a is not None
    if len_a:
        tl_a_1d = _as_sparse_i32_1d("topk_length_a", topk_length_a, M, device)

    two_banks = int(kv_b is not None)
    csr_b = False
    len_b = False
    if two_banks:
        kv_b_2d = _as_sparse_kv_2d("kv_b", kv_b, device, allow_empty=(M == 0))
        P_b = int(kv_b_2d.shape[0])
        csr_b = indptr_b is not None
        if csr_b:
            indptr_b_1d = _as_sparse_i32_1d("indptr_b", indptr_b, M + 1, device)
            idx_b_buf = _as_sparse_idx_1d("indices_b", indices_b, device)
            topk_b = 0
            idx_b_stride_m = 0
        else:
            idx_b_buf = _as_sparse_idx_2d("indices_b", indices_b, M, device)
            topk_b = int(idx_b_buf.shape[1])
            idx_b_stride_m = int(idx_b_buf.stride(0))
        len_b = topk_length_b is not None
        if len_b:
            tl_b_1d = _as_sparse_i32_1d("topk_length_b", topk_length_b, M, device)

    has_valid_rows = int(valid_rows is not None)
    if has_valid_rows:
        vr = _as_sparse_valid_rows(valid_rows, M, device)

    if out is None:
        out = torch.empty((M, H, d_nope), dtype=torch.bfloat16, device=device)
    else:
        _require_plain_tensor("out", out)
    _require(
        out.dtype == torch.bfloat16
        and tuple(out.shape) == (M, H, d_nope)
        and out.stride(2) == 1
        and d_nope <= out.stride(1) < _SPARSE_PREFILL_MAX_STRIDE_H
        and (M <= 1 or out.stride(0) >= H * out.stride(1))
        and (out.stride(1) * 2) % 16 == 0
        and (M <= 1 or (out.stride(0) * 2) % 16 == 0)
        and out.device == device,
        f"out: expected non-overlapping 16B-aligned bf16 [{M}, {H}, {d_nope}] "
        f"with unit last stride on {device}, got {out.dtype} {list(out.shape)} "
        f"stride={tuple(out.stride())} on {out.device}",
    )
    _require_aligned_ptr("out", out, 16)

    if return_lse:
        if lse_out is None:
            lse = torch.empty((M, H), dtype=torch.float32, device=device)
        else:
            _require_plain_tensor("lse_out", lse_out)
            _require(
                lse_out.dtype == torch.float32
                and tuple(lse_out.shape) == (M, H)
                and lse_out.stride(1) == 1
                and (M <= 1 or lse_out.stride(0) >= H)
                and lse_out.device == device,
                f"lse_out: expected non-overlapping fp32 [{M}, {H}] with stride(1)==1 "
                f"on {device}, got {lse_out.dtype} {list(lse_out.shape)} "
                f"stride={tuple(lse_out.stride())} on {lse_out.device}",
            )
            _require_aligned_ptr("lse_out", lse_out, 4)
            lse = lse_out
    else:
        lse = None

    q_is_fp8 = int(q_nope.dtype == torch.float8_e4m3fn)
    eff_q_scale = q_scale if q_is_fp8 else None
    q_scale_ptr = _as_sparse_scale_ptr(
        "q_scale", q_scale, device, use_value=bool(q_is_fp8)
    )
    kv_scale_a_ptr = _as_sparse_scale_ptr("kv_scale_a", kv_scale_a, device)
    kv_scale_b_ptr = _as_sparse_scale_ptr(
        "kv_scale_b", kv_scale_b if two_banks else None, device
    )

    _check_no_storage_overlap(
        [("out", out), ("lse_out", lse)],
        [
            ("q_nope", q_nope),
            ("q_rope", q_rope),
            ("kv_a", kv_a),
            ("indices_a", indices_a),
            ("indptr_a", indptr_a),
            ("topk_length_a", topk_length_a),
            ("q_scale", q_scale),
            ("kv_scale_a", kv_scale_a),
            ("kv_b", kv_b),
            ("indices_b", indices_b),
            ("indptr_b", indptr_b),
            ("topk_length_b", topk_length_b),
            ("kv_scale_b", kv_scale_b),
            ("valid_rows", valid_rows),
        ],
    )

    if M == 0:
        if return_lse:
            return out, lse
        return out

    indptr_a_ptr = (
        ptr_arg(indptr_a_1d, fx.Int32) if csr_a else flyc.from_c_void_p(fx.Int32, 0)
    )
    tl_a_ptr = ptr_arg(tl_a_1d, fx.Int32) if len_a else flyc.from_c_void_p(fx.Int32, 0)
    even_n = int((not csr_a) and (not len_a) and ((topk_a % 64) == 0))
    use_i16 = int(bool(allow_int16_idx) and (P_a <= _SPARSE_PREFILL_INT16_MAX_ROWS))

    if two_banks:
        indptr_b_ptr = (
            ptr_arg(indptr_b_1d, fx.Int32) if csr_b else flyc.from_c_void_p(fx.Int32, 0)
        )
        tl_b_ptr = (
            ptr_arg(tl_b_1d, fx.Int32) if len_b else flyc.from_c_void_p(fx.Int32, 0)
        )
        even_n = int(
            bool(even_n) and (not csr_b) and (not len_b) and ((topk_b % 64) == 0)
        )
        use_i16 = int(bool(use_i16) and (P_b <= _SPARSE_PREFILL_INT16_MAX_ROWS))
        kv_b_stride_n = int(kv_b_2d.stride(0))
    else:
        kv_b_2d = kv_a_2d
        idx_b_buf = idx_a_buf
        P_b = 1
        topk_b = 0
        kv_b_stride_n = int(kv_a_2d.stride(0))
        idx_b_stride_m = idx_a_stride_m
        indptr_b_ptr = flyc.from_c_void_p(fx.Int32, 0)
        tl_b_ptr = flyc.from_c_void_p(fx.Int32, 0)

    if csr_a and (csr_b or not two_banks):
        use_csr = 1
    elif csr_a:
        use_csr = 2
    elif csr_b:
        use_csr = 3
    else:
        use_csr = 0
    has_topk_len = int(len_a) | (int(len_b) << 1)
    has_scales = int(
        eff_q_scale is not None
        or kv_scale_a is not None
        or (bool(two_banks) and kv_scale_b is not None)
    )
    vr_ptr = ptr_arg(vr, fx.Int8) if has_valid_rows else flyc.from_c_void_p(fx.Int8, 0)
    if return_lse:
        lse_ptr = ptr_arg(lse, fx.Float32)
        lse_stride_m, lse_stride_h = int(lse.stride(0)), int(lse.stride(1))
    else:
        lse_ptr = flyc.from_c_void_p(fx.Float32, 0)
        lse_stride_m, lse_stride_h = 0, 0

    from .kernels.mla_gfx1250.mla_prefill_sparse_fp8 import (
        launch_mla_prefill_sparse_fp8,
    )

    q_fx_ty = fx.Int8 if q_is_fp8 else fx.BFloat16
    kv_a_stride_n = int(kv_a_2d.stride(0))

    if num_waves is None:
        num_waves = 1 if use_i16 else 2

    spec_key = (
        int(H),
        kv_a_stride_n,
        kv_b_stride_n,
        q_is_fp8,
        two_banks,
        even_n,
        has_valid_rows,
        int(bool(return_lse)),
        use_i16,
        int(num_waves),
        int(pad_amount),
        int(num_stages),
        int(split_kv),
        use_csr,
        has_topk_len,
        has_scales,
    )

    with torch.cuda.device(device):
        launch_stream = current_stream_arg(device) if stream is None else stream
        _run_compiled(
            launch_mla_prefill_sparse_fp8,
            ptr_arg(q_nope, q_fx_ty),
            ptr_arg(q_rope, q_fx_ty),
            ptr_arg(kv_a_2d, fx.Int8),
            ptr_arg(idx_a_buf, fx.Int32),
            ptr_arg(kv_b_2d, fx.Int8),
            ptr_arg(idx_b_buf, fx.Int32),
            vr_ptr,
            indptr_a_ptr,
            indptr_b_ptr,
            tl_a_ptr,
            tl_b_ptr,
            q_scale_ptr,
            kv_scale_a_ptr,
            kv_scale_b_ptr,
            ptr_arg(out, fx.BFloat16),
            lse_ptr,
            int(M),
            P_a,
            P_b,
            topk_a,
            topk_b,
            int(q_nope.stride(0)),
            int(q_nope.stride(1)),
            int(q_rope.stride(0)),
            int(q_rope.stride(1)),
            idx_a_stride_m,
            idx_b_stride_m,
            int(out.stride(0)),
            int(out.stride(1)),
            lse_stride_m,
            lse_stride_h,
            float(sm_scale),
            *spec_key,
            launch_stream,
            specialization_key=spec_key,
        )
    if return_lse:
        return out, lse
    return out
