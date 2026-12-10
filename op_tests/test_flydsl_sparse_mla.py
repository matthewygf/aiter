# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL sparse MLA on the fp8_ds_mla cache vs a float64 torch reference.

The call is the one DeepSeek-V3.2 / Kimi-K3 prefill makes to ``sparse_mla_fwd``:
bf16 q ``[T, H, 576]``, a ``[slots, 1, 656]`` uint8 fp8_ds_mla cache (512 native
e4m3 | 4 f32 per-128 pow2 scales | 64 bf16 rope), CSR top-k indices and a
preallocated ``out``. Torch is the reference only (not timed); Gluon's
``sparse_mla_fwd`` is the other candidate.

Shape mapping (Kimi-K3.1-Pro prefill): ``heads`` = local heads (12 at TP8),
``tokens`` = query rows of the chunk (16384 at TP8), ``topk`` = keys per row.

``case`` is the index stream as the call sites build it:
- fixed: ``topk`` entries per row, -1 past the valid count (DCP non-compact).
- ragged: min(pos + 1, topk) valid entries per row and no -1 (non-DCP).
- holes: fixed, plus rows with no valid entry, rows shorter than one tile and
  -1 inside the valid prefix.

``q_gain`` scales q: at 1 the softmax is near uniform, at 30 it is sharp, so a
missed rescale or a dropped Q residual shows in the output.

``test_sparse_mla_fp8ds_past_4gib`` reads rows below 2 GiB, between 2 and 4 GiB
and past 4 GiB of a 5 GiB pool, as the non-DCP call hands the kernel its whole
block-row space.
"""

import argparse
import itertools
import statistics

import numpy as np
import pandas as pd
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.sparse_mla import (
    flydsl_sparse_mla_fp8ds_fwd,
    flydsl_sparse_mla_fp8ds_supported,
)
from aiter.ops.triton.attention.sparse_mla import SUPPORTED_ARCHS, sparse_mla_fwd
from aiter.test_common import benchmark, checkAllclose, run_perftest

torch.set_default_device("cuda")

SUPPORTED_GFX = ["gfx942", "gfx950", "gfx1250", "gfx1250-strict"]
KV_LORA_RANK = 512
ROPE_DIM = 64
# fp8_ds_mla record: 512 fp8 latent, 4 f32 per-128 scales, 64 bf16 rope.
RECORD_BYTES = KV_LORA_RANK + 4 * 4 + ROPE_DIM * 2
SCALE = (KV_LORA_RANK + ROPE_DIM) ** -0.5
# Query rows the reference handles at once: [rows, topk, 576] f64 keys.
REF_CHUNK = 64
POOL_BYTES = 5 * 2**30


def make_cache(num_slots, gen):
    """[num_slots, 656] uint8 records in the arch's native e4m3, with pow2
    per-128 scales that differ per block, as the fp8_ds_mla writer stores them."""
    latent = (torch.randn(num_slots, KV_LORA_RANK, generator=gen) * 0.3).to(dtypes.fp8)
    scales = torch.exp2(torch.randint(-6, 1, (num_slots, 4), generator=gen).float())
    rope = (torch.randn(num_slots, ROPE_DIM, generator=gen) * 0.5).to(dtypes.bf16)
    return torch.cat(
        [latent.view(torch.uint8), scales.view(torch.uint8), rope.view(torch.uint8)],
        dim=1,
    )


def make_indices(case, tokens, topk, num_slots, gen):
    """(indptr, indices, has_invalid) for one of the ``case`` index streams."""
    positions = torch.randint(0, 3 * topk, (tokens,), generator=gen)
    edges = torch.tensor([0, 1, topk - 1, topk])[:tokens]
    positions[: len(edges)] = edges
    lens = torch.clamp(positions + 1, max=topk)
    if case == "ragged":
        indptr = torch.zeros(tokens + 1, dtype=torch.int32)
        indptr[1:] = lens.cumsum(0)
        indices = torch.randint(
            0, num_slots, (int(indptr[-1]),), generator=gen, dtype=torch.int32
        )
        return indptr, indices, False
    if case == "holes":
        edges = torch.tensor([0, 1, 63, 64, 65, topk - 1, topk, 0])[:tokens]
        lens = torch.randint(0, topk + 1, (tokens,), generator=gen)
        lens[: len(edges)] = edges
    slots = torch.randint(
        0, num_slots, (tokens, topk), generator=gen, dtype=torch.int32
    )
    indices = torch.where(torch.arange(topk) < lens[:, None], slots, -1)
    if case == "holes":
        holes = torch.rand(tokens, topk, generator=gen) < 0.1
        holes[: len(edges)] = False
        indices[holes] = -1
    indptr = torch.arange(tokens + 1, dtype=torch.int32) * topk
    return indptr, indices.flatten(), True


def make_q(tokens, heads, q_gain, gen):
    q = torch.randn(tokens, heads, KV_LORA_RANK + ROPE_DIM, generator=gen)
    return (q * 0.5 * q_gain).to(dtypes.bf16)


def dequant(cache):
    """[N, 656] records -> f64 [N, 576] keys (scaled latent | rope)."""
    n = cache.shape[0]
    latent = cache[:, :KV_LORA_RANK].contiguous().view(dtypes.fp8).float()
    scales = cache[:, KV_LORA_RANK : KV_LORA_RANK + 16].contiguous().view(dtypes.fp32)
    rope = cache[:, KV_LORA_RANK + 16 :].contiguous().view(dtypes.bf16).float()
    latent = latent.view(n, 4, -1) * scales.view(n, 4, 1)
    return torch.cat([latent.view(n, KV_LORA_RANK), rope], dim=1).double()


def run_torch(q, cache, indptr, indices, scale):
    """f64 (out, natural-log lse) over each row's entries >= 0; a row with none
    gives out 0 and lse -inf."""
    kv = dequant(cache)
    tokens, heads, _ = q.shape
    out = torch.zeros(tokens, heads, KV_LORA_RANK, dtype=torch.float64)
    lse = torch.full((tokens, heads), float("-inf"), dtype=torch.float64)
    starts = indptr[:-1].long()
    lens = (indptr[1:] - indptr[:-1]).long()
    # One -1 past the end, for the positions past a row's length.
    padded = torch.cat([indices.long(), torch.full((1,), -1, dtype=torch.long)])
    for r0 in range(0, tokens, REF_CHUNK):
        r1 = min(r0 + REF_CHUNK, tokens)
        width = int(lens[r0:r1].max())
        if width == 0:
            continue
        pos = torch.arange(width)
        inside = pos < lens[r0:r1, None]
        slot = padded[torch.where(inside, starts[r0:r1, None] + pos, indices.numel())]
        k = kv[slot.clamp(min=0)]
        s = torch.einsum("chd,cwd->chw", q[r0:r1].double(), k) * scale
        s = s.masked_fill((slot < 0)[:, None, :], float("-inf"))
        row_lse = torch.logsumexp(s, dim=-1)
        p = torch.exp(s - row_lse[..., None]).nan_to_num(nan=0.0)
        out[r0:r1] = torch.einsum("chw,cwd->chd", p, k[..., :KV_LORA_RANK])
        lse[r0:r1] = row_lse
    return out, lse


def check_candidate(name, out, lse, ref_out, ref_lse, return_lse):
    """Assert one candidate's (out, lse) against the reference; returns the
    out mismatch fraction."""
    live = ref_lse[:, 0] > float("-inf")
    # Gluon gives NaN out for a row with no valid key (FlyDSL gives 0, -inf),
    # and is itself up to ~1.2e-3 off the f64 reference.
    rows = None if name == "flydsl" else live
    atol = 1e-3 if name == "flydsl" else 2e-3
    err = checkAllclose(
        ref_out.float(),
        out.float(),
        rtol=2e-2,
        atol=atol,
        mask=None if rows is None else rows[:, None, None],
        msg=f"{name}: out ",
    )
    assert err == 0, f"{name}: {err:.2%} of out outside rtol/atol"
    if live.any():
        # Element-wise at the output's scale misses a small gain error.
        delta = (out.double() - ref_out)[live].norm() / ref_out[live].norm()
        assert delta < 1e-2, f"{name}: relative error {delta:.2e}"
    if name == "flydsl":
        assert not out[~live].any(), "flydsl: a row with no valid key is not 0"
        assert (lse is not None) == return_lse
    if return_lse:
        if name == "flydsl":
            assert torch.isneginf(lse[~live]).all(), "flydsl: empty-row LSE is not -inf"
        lse_err = checkAllclose(
            ref_lse.float(),
            lse.float(),
            rtol=1e-4,
            atol=1e-3,
            mask=None if rows is None else rows[:, None],
            msg=f"{name}: lse ",
        )
        assert lse_err == 0, f"{name}: {lse_err:.2%} of lse outside rtol/atol"
    return err


def roofline(ret, name, us, heads, tokens, indices, return_lse):
    n_keys = int((indices >= 0).sum())
    # QK over 576 dims and PV over 512, per kept key and head.
    flops = 2 * heads * n_keys * (KV_LORA_RANK + ROPE_DIM + KV_LORA_RANK)
    nbytes = (
        tokens * heads * (KV_LORA_RANK + ROPE_DIM) * 2
        + tokens * heads * KV_LORA_RANK * 2
        + (tokens * heads * 4 if return_lse else 0)
        + n_keys * RECORD_BYTES
        + indices.numel() * 4
    )
    ret[f"{name} us"] = us
    ret[f"{name} TFLOPS"] = flops / us / 1e6
    ret[f"{name} TB/s"] = nbytes / us / 1e6


def candidates(q, kv, indptr, indices, has_invalid, return_lse):
    """The model's call on each kernel, each into its own NaN-filled out."""

    def call(fwd):
        out = torch.full(
            (q.shape[0], q.shape[1], KV_LORA_RANK), float("nan"), dtype=dtypes.bf16
        )
        return lambda: fwd(
            q,
            kv,
            indptr,
            indices,
            SCALE,
            has_invalid=has_invalid,
            out=out,
            return_lse=return_lse,
        )

    result = {"flydsl": call(flydsl_sparse_mla_fp8ds_fwd)}
    if get_gfx_runtime() in SUPPORTED_ARCHS:
        result["gluon"] = call(sparse_mla_fwd)
    return result


@benchmark()
def test_sparse_mla_fp8ds(heads, tokens, topk, case, return_lse, q_gain):
    gen = torch.Generator(device="cuda").manual_seed(heads * 1000 + tokens)
    num_slots = 3 * topk
    cache = make_cache(num_slots, gen)
    # One record per page, as the model hands the cache over.
    kv = cache.unsqueeze(1)
    indptr, indices, has_invalid = make_indices(case, tokens, topk, num_slots, gen)
    q = make_q(tokens, heads, q_gain, gen)
    assert flydsl_sparse_mla_fp8ds_supported(
        q, kv, indptr, indices, has_invalid=has_invalid, return_lse=return_lse
    )
    ref_out, ref_lse = run_torch(q, cache, indptr, indices, SCALE)

    ret = {"gfx": get_gfx_runtime()}
    for name, fn in candidates(q, kv, indptr, indices, has_invalid, return_lse).items():
        (out, lse), us = run_perftest(fn)
        ret[f"{name} err"] = check_candidate(
            name, out, lse, ref_out, ref_lse, return_lse
        )
        roofline(ret, name, us, heads, tokens, indices, return_lse)
    return ret


@benchmark()
def test_sparse_mla_fp8ds_past_4gib(heads, tokens, topk):
    gen = torch.Generator(device="cuda").manual_seed(3)
    num_slots = POOL_BYTES // RECORD_BYTES
    small = make_cache(3 * topk, gen)
    n = small.shape[0]
    # The rows that get read: below 2 GiB, between 2 and 4 GiB, past 4 GiB.
    lines = [0, 2**31 // RECORD_BYTES + 1, 2**32 // RECORD_BYTES + 1, num_slots]
    counts = [n // 3, n // 3, n - 2 * (n // 3)]
    slots = torch.cat(
        [
            lo + torch.randperm(hi - lo, generator=gen)[:c]
            for lo, hi, c in zip(lines[:-1], lines[1:], counts)
        ]
    )
    big = torch.empty(num_slots, RECORD_BYTES, dtype=torch.uint8)
    big[slots] = small
    indptr, local, has_invalid = make_indices("ragged", tokens, topk, n, gen)
    indices = slots[local.long()].to(torch.int32)
    offsets = indices.long() * RECORD_BYTES
    assert int(offsets.max()) >= 2**32
    assert bool(((offsets >= 2**31) & (offsets < 2**32)).any())
    q = make_q(tokens, heads, 1.0, gen)
    ref_out, ref_lse = run_torch(q, small, indptr, local, SCALE)
    # The same kernel over the compact cache with local ids does the same work
    # in the same order, so the big pool must give the same bits.
    out_small, lse_small = flydsl_sparse_mla_fp8ds_fwd(
        q,
        small.unsqueeze(1),
        indptr,
        local,
        SCALE,
        has_invalid=has_invalid,
        return_lse=True,
    )

    ret = {"gfx": get_gfx_runtime()}
    kv = big.unsqueeze(1)
    for name, fn in candidates(q, kv, indptr, indices, has_invalid, True).items():
        (out, lse), us = run_perftest(fn)
        if name == "flydsl":
            assert torch.equal(out, out_small) and torch.equal(lse, lse_small)
        ret[f"{name} err"] = check_candidate(name, out, lse, ref_out, ref_lse, True)
        roofline(ret, name, us, heads, tokens, indices, True)
    return ret


@benchmark()
def test_sparse_mla_fp8ds_strided(heads, tokens, wide):
    gen = torch.Generator(device="cuda").manual_seed(73)
    topk, slots = 128, 384
    cache = make_cache(slots, gen)
    indptr, indices, has_invalid = make_indices("holes", tokens, topk, slots, gen)

    def backing(width):
        row_stride = (1 << 29) + 16 if wide else 128 * width
        # Only touch the heads under test and their neighbors. Five rows with
        # a pitch just over 1 GiB put the last row past 4 GiB in each tensor.
        storage = torch.empty(
            2 + (tokens - 1) * row_stride + 128 * width, dtype=dtypes.bf16
        )
        return storage.as_strided((tokens, 128, width), (row_stride, width, 1), 2)

    q_full = backing(KV_LORA_RANK + ROPE_DIM)
    out_full = backing(KV_LORA_RANK)
    q = q_full[:, 1 : heads + 1, :]
    out = out_full[:, 1 : heads + 1, :]
    q.copy_(make_q(tokens, heads, 1.0, gen))
    out_full[:, : heads + 2, :].fill_(1)
    out.fill_(float("nan"))
    for view in (q, out):
        assert view.storage_offset() > 0 and not view.is_contiguous()
        assert view.data_ptr() % 16 == 4  # only dword-aligned, as the gate permits
        assert ((tokens - 1) * view.stride(0) * view.element_size() > 2**32) == wide

    kv = cache.unsqueeze(1)
    assert flydsl_sparse_mla_fp8ds_supported(q, kv, indptr, indices, out=out)
    ref_out, ref_lse = run_torch(q, cache, indptr, indices, SCALE)
    result = {"gfx": get_gfx_runtime()}
    calls = {
        "flydsl": lambda: flydsl_sparse_mla_fp8ds_fwd(
            q, kv, indptr, indices, SCALE,
            has_invalid=has_invalid, out=out, return_lse=True,
        )
    }
    for name, call in calls.items():
        (actual, lse), us = run_perftest(call)
        assert actual is out
        result[f"{name} err"] = check_candidate(name, actual, lse, ref_out, ref_lse, True)
        roofline(result, name, us, heads, tokens, indices, True)
    assert (out_full[:, 0, :] == 1).all()
    assert (out_full[:, heads + 1, :] == 1).all()
    return result


def check_empty_query_batch():
    heads = 3
    q = torch.empty(0, heads, KV_LORA_RANK + ROPE_DIM, dtype=dtypes.bf16)
    out = torch.empty(0, heads, KV_LORA_RANK, dtype=dtypes.bf16)
    kv = torch.zeros(1, RECORD_BYTES, dtype=torch.uint8)
    indptr = torch.zeros(1, dtype=torch.int32)
    indices = torch.empty(0, dtype=torch.int32)
    assert flydsl_sparse_mla_fp8ds_supported(q, kv, indptr, indices, out=out)
    for return_lse in (False, True):
        actual, lse = flydsl_sparse_mla_fp8ds_fwd(
            q, kv, indptr, indices, SCALE, out=out, return_lse=return_lse
        )
        assert actual is out
        if return_lse:
            assert lse.shape == (0, heads) and lse.dtype == torch.float32
            assert lse.device == q.device
        else:
            assert lse is None
    aiter.logger.info("sparse_mla_fp8ds: empty query batch passed")


def check_supported_gate():
    """Calls outside the kernel's slice are declined, not run."""
    gen = torch.Generator(device="cuda").manual_seed(1)
    kv = make_cache(64, gen).unsqueeze(1)
    indptr, indices, _ = make_indices("ragged", 4, 64, 64, gen)
    q = make_q(4, 16, 1.0, gen)
    call = {"q": q, "kv_buffer": kv, "kv_indptr": indptr, "kv_indices": indices}
    assert flydsl_sparse_mla_fp8ds_supported(**call)
    padded_pitch = torch.zeros(4, 16, RECORD_BYTES + 16, dtype=torch.uint8)
    declined = {
        "17 heads": {"q": make_q(4, 17, 1.0, gen)},
        "fp32 q": {"q": q.float()},
        "attention sink": {"attn_sink": torch.zeros(16)},
        "kv_scale": {"kv_scale": torch.ones(1)},
        "q_scale": {"q_scale": torch.ones(1)},
        "fp8 dots": {"dot_precision": "fp8"},
        "split-K": {"kv_splits": 2},
        "rope-free geometry": {"qk_rope_head_dim": 0},
        "padded page pitch": {"kv_buffer": padded_pitch[..., :RECORD_BYTES]},
        "584 B records": {"kv_buffer": torch.zeros(64, 1, 584, dtype=torch.uint8)},
        "indices on the host": {"kv_indices": indices.cpu()},
        "out narrower than 512": {"out": torch.empty(4, 16, 256, dtype=dtypes.bf16)},
    }
    # Expand metadata only: the guard must reject before allocating IPTR/LSE.
    for what, tokens, heads in (("LSE span", 1 << 26, 16), ("IPTR span", (1 << 30) - 1, 1)):
        declined[what] = {
            "q": q[:1, :1].expand(tokens, heads, -1),
            "kv_indptr": indptr[:1].expand(tokens + 1),
        }
    for what, override in declined.items():
        assert not flydsl_sparse_mla_fp8ds_supported(**(call | override)), what
    aiter.logger.info("sparse_mla_fp8ds: %d unsupported calls declined", len(declined))


def cold_workloads(tokens, topk, slots):
    """Stage 0A's index streams (same seed, pool and index order)."""
    rng = np.random.default_rng(17821)
    idx = np.empty((tokens, topk), dtype=np.int32)
    for t in range(0, tokens, 32):
        sample = rng.choice(slots, 3 * topk // 4 + 32 * topk // 4, replace=False)
        tile = idx[t : t + 32].reshape(32, topk // 4, 4)
        tile[:, :, :3] = sample[: 3 * topk // 4].reshape(1, topk // 4, 3)
        tile[:, :, 3] = sample[3 * topk // 4 :].reshape(32, topk // 4)
    yield "neighbor32-shared75", idx, False, 2048
    idx = np.stack([rng.choice(slots, topk, replace=False) for _ in range(tokens)])
    yield "uniform-random", idx.astype(np.int32), False, 2048
    idx = np.full((tokens, topk), -1, dtype=np.int32)
    keys = rng.choice(slots, 8 * 1249, replace=False).reshape(8, 1249)
    for prompt in range(8):
        for t in range(1024):
            m = 225 + prompt % 2 + t
            idx[prompt * 1024 + t, :m] = keys[prompt, :m]
    yield "causal-737", idx, True, 737


def benchmark_cold_hbm():
    tokens, heads, topk, slots = 8192, 12, 2048, 1 << 20
    gen = torch.Generator(device="cuda").manual_seed(17821)
    q = make_q(tokens, heads, 1.0, gen)
    pool = torch.empty(slots, RECORD_BYTES, dtype=torch.uint8)
    for chunk in pool.split(8192):
        chunk.copy_(make_cache(len(chunk), gen))
    flush = torch.zeros(512 * 2**20 // 4, dtype=torch.int32)
    assert pool.nbytes >= 512 * 2**20 and flush.nbytes == 512 * 2**20
    indptr = torch.arange(tokens + 1, dtype=torch.int32) * topk
    baseline_ms = {
        "neighbor32-shared75": 8.31,
        "uniform-random": 8.37,
        "causal-737": 7.56,
    }
    aiter.logger.info(
        "cold HBM: T=%d H=%d topk=%d pool=%d B flush=%d B",
        tokens,
        heads,
        topk,
        pool.nbytes,
        flush.nbytes,
    )
    for workload, idx, has_invalid, mean_valid in cold_workloads(tokens, topk, slots):
        assert (idx >= 0).sum() == tokens * mean_valid
        indices = torch.as_tensor(idx, device=q.device).flatten()
        for name, call in candidates(
            q, pool, indptr, indices, has_invalid, False
        ).items():
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            timings = []
            for rep in range(-5, 15):
                # Same-stream sweep before every sample, outside the event interval.
                flush.add_(1)
                start.record()
                call()
                end.record()
                end.synchronize()
                if rep >= 0:
                    timings.append(start.elapsed_time(end))
            med = statistics.median(timings)
            aiter.logger.info(
                "cold HBM %s %s median=%.6f ms min=%.6f ms max=%.6f ms "
                "Stage 0A=%.2f ms speedup=%.3fx samples_ms=%s",
                workload,
                name,
                med,
                min(timings),
                max(timings),
                baseline_ms[workload],
                baseline_ms[workload] / med,
                ",".join(f"{ms:.6f}" for ms in timings),
            )


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "flydsl sparse_mla_fp8ds unsupported on %s; skipping", get_gfx_runtime()
        )
        return

    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="config input of test",
    )
    parser.add_argument(
        "-s",
        "--shape",
        type=dtypes.str2tuple,
        nargs="*",
        default=[(12, 300), (16, 37), (8, 160), (1, 70), (4, 1), (12, 16384)],
        help="(heads, tokens) pairs; 12,16384 is the Kimi-K3.1-Pro TP8 chunk.\n"
        "    e.g.: -s 12,16384 16,37",
    )
    parser.add_argument(
        "-k",
        "--topk",
        type=int,
        nargs="*",
        default=[2048],
        help="Keys per row.\n    e.g.: -k 2048",
    )
    parser.add_argument(
        "-c",
        "--case",
        type=str,
        nargs="*",
        default=["fixed", "ragged", "holes"],
        choices=["fixed", "ragged", "holes"],
        help="Index stream (see the module docstring).\n    e.g.: -c holes",
    )
    parser.add_argument(
        "--return-lse",
        type=dtypes.str2bool,
        nargs="*",
        default=[False, True],
        help="Also return the LSE.\n    e.g.: --return-lse 1",
    )
    parser.add_argument(
        "--q-gain",
        type=float,
        nargs="*",
        default=[1.0, 30.0],
        help="q scale: 1 gives a near-uniform softmax, 30 a sharp one.\n"
        "    e.g.: --q-gain 30",
    )
    parser.add_argument(
        "--cold-hbm",
        action="store_true",
        help="Run the Stage 0A cold-HBM workloads instead of accuracy tests.",
    )
    args = parser.parse_args()
    if args.cold_hbm:
        benchmark_cold_hbm()
        return

    check_supported_gate()
    check_empty_query_batch()

    if get_gfx_runtime() in ("gfx1250", "gfx1250-strict"):
        # The >4 GiB rebasing and this strided-path regression are for gfx1250.
        df = [
            test_sparse_mla_fp8ds_strided(3, 5, False),
            test_sparse_mla_fp8ds_strided(12, 5, True),
        ]
        aiter.logger.info(
            "sparse_mla_fp8ds strided Q/OUT summary (markdown):\n%s",
            pd.DataFrame(df).to_markdown(index=False),
        )

    df = [
        test_sparse_mla_fp8ds(heads, tokens, topk, case, return_lse, q_gain)
        for (heads, tokens), topk, case, return_lse, q_gain in itertools.product(
            args.shape, args.topk, args.case, args.return_lse, args.q_gain
        )
    ]
    aiter.logger.info(
        "sparse_mla_fp8ds summary (markdown):\n%s",
        pd.DataFrame(df).to_markdown(index=False),
    )

    free, _ = torch.cuda.mem_get_info()
    if free < POOL_BYTES + 2**30:
        aiter.logger.warning(
            "sparse_mla_fp8ds past 4 GiB: needs %.1f GiB free, %.1f free; skipping",
            (POOL_BYTES + 2**30) / 2**30,
            free / 2**30,
        )
        return
    df = [test_sparse_mla_fp8ds_past_4gib(16, 64, topk) for topk in args.topk]
    aiter.logger.info(
        "sparse_mla_fp8ds past 4 GiB summary (markdown):\n%s",
        pd.DataFrame(df).to_markdown(index=False),
    )


if __name__ == "__main__":
    main()
