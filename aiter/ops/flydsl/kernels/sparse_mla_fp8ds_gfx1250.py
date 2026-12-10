# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Wave32 sparse MLA over 656-byte fp8_ds_mla records (gfx1250 A0/B0).

One CTA per query, one 16-key QK fragment per wave. In PV the same wave
owns one 128-column scale block: the scale multiplies P, not the LDS V.
The two 64-row latent stages are shared by QK and PV. Q hi/lo is shared by
all waves; Q RoPE stays in registers. A 16-byte pad on each latent/Q row
rotates its four-bank groups across the 64 LDS banks.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from flydsl.runtime.device import get_rocm_arch

from .mla_gfx1250.mla_common import _xor16_f32
from .tensor_shim import GTensor, buf_base_i64, ptr_buf_tensor
from .tensor_shim import _to_raw as _raw

__all__ = [
    "KV_LORA_RANK",
    "MAX_HEADS",
    "QK_ROPE_HEAD_DIM",
    "RECORD_BYTES",
    "build_sparse_mla_fp8ds_module",
]

KV_LORA_RANK = 512
MAX_HEADS = 16
QK_ROPE_HEAD_DIM = 64
RECORD_BYTES = KV_LORA_RANK + 16 + 2 * QK_ROPE_HEAD_DIM

_BLOCK_N = 64
_THREADS = 128
_ROW = 528
_P_ROW = 144
_STAGE_BYTES = _BLOCK_N * _ROW
_Q_BYTES = MAX_HEADS * _ROW
# Small operands first: [head][wave] max, [wave][scale block][key] scales,
# P' hi and residual, each [scale block][head][key], then Q hi/lo and K.
_SCALE_OFF = 256
_P_OFF = _SCALE_OFF + 1024
_P_BYTES = 4 * MAX_HEADS * _P_ROW
_Q_OFF = _P_OFF + 2 * _P_BYTES
_K_OFF = _Q_OFF + 2 * _Q_BYTES
_LDS_BYTES = _K_OFF + 2 * _STAGE_BYTES
_LN2 = 0.6931471805599453


def _ptr(elem, addr, space, align):
    return fx.inttoptr(fx.PointerType.get(elem, space, align), addr)


def _lds(addr, elem=None, align=16):
    return _ptr(
        T.i32 if elem is None else elem, fx.Int32(addr), fx.AddressSpace.Shared, align
    )


def _read(addr, n, elem=None, align=16):
    elem = T.i32 if elem is None else elem
    return Vec(fx.ptr_load(_lds(addr, elem, align), result_type=T.vec(n, elem)))


def _write(addr, data, elem=None, align=16):
    fx.ptr_store(_raw(Vec(data)), _lds(addr, elem, align))


def _global(addr, elem, align=16):
    return _ptr(elem, fx.Int64(addr), fx.AddressSpace.Global, align)


def _side(addr, align=16):
    return Vec(fx.generic_load(_global(addr, T.i32, align), dtype=fx.Vector[fx.Int32, 4]))


def _pair(a, b, n):
    return Vec(a).shuffle(Vec(b), list(range(2 * n)))


def _wmma(op, a, b, c):
    return Vec(
        op(
            T.vec(8, T.f32), _raw(a), _raw(b), _raw(c), reuseA=False, reuseB=False
        ).result
    )


def _bf16_dot(a, b, c):
    return _wmma(
        rocdl.wmma_f32_16x16x32_bf16,
        Vec(a).bitcast(fx.BFloat16),
        Vec(b).bitcast(fx.BFloat16),
        c,
    )


def _pack(x):
    return Vec(
        rocdl.cvt_scalef32_pk8_fp8_f32(T.vec(2, T.i32), _raw(x), _raw(fx.Float32(1)))
    )


def _decode_e4m3(byte):
    bits = fx.Int32(byte)
    mag = bits & 0x7F
    # Normal: re-bias the exponent from 7 to 127 and align the mantissa.
    normal = (mag << 20) + (120 << 23)
    # Subnormal: mantissa * 2**-9, computed exactly using 1 + mantissa/8.
    subnormal = ((0x3F800000 | (mag << 20)).bitcast(fx.Float32) - 1.0) * (1.0 / 64)
    decoded = (mag < 8).select(subnormal.bitcast(fx.Int32), normal)
    decoded = (mag == 0x7F).select(fx.Int32(0x7FC00000), decoded)
    return (decoded | ((bits & 0x80) << 24)).bitcast(fx.Float32)


def _unpack(x, strict):
    if strict:
        # A0 cannot use the B0 block16 conversion or the packed-pair FP8
        # decode (LLVM rejects both). Decode unit-scale E4M3 in registers.
        return Vec.from_elements(
            [_decode_e4m3(x.bitcast(fx.Uint8)[i]) for i in range(8)], fx.Float32
        )
    return Vec(
        rocdl.cvt_scale_pk8_f32_fp8(T.vec(8, T.f32), _raw(x), _raw(fx.Int32(127)), 0)
    )


def _fmax(a, b):
    return fx.maxnumf(a, b)


def _uniform(x):
    return fx.Int32(rocdl.readfirstlane(T.i32, _raw(fx.Int32(x))))


class _BoundedIndices(GTensor):
    def __init__(self, tensor, nbytes):
        super().__init__(tensor, dtype=T.i32, shape=(-1,))
        self.nbytes = nbytes

    def _view(self, elem, unit_elems):
        return ptr_buf_tensor(
            self.base_i64,
            elem,
            unit_elems=unit_elems,
            unit_stride=1,
            num_records_bytes=fx.Int64(self.nbytes),
        )


def build_sparse_mla_fp8ds_module(num_heads, has_invalid, return_lse, strict=None):
    H = num_heads
    if strict is None:
        strict = get_rocm_arch().split(":", 1)[0] == "gfx1250-strict"
    if not 1 <= H <= MAX_HEADS:
        raise ValueError(f"num_heads must be in [1, {MAX_HEADS}], got {H}")
    name = (
        f"sparse_mla_fp8ds_gfx1250_h{H}_i{int(has_invalid)}_l{int(return_lse)}_flydsl"
    )

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, _LDS_BYTES, 16]

    @flyc.kernel(name=name, known_block_size=[_THREADS, 1, 1])
    def kernel(
        Q: fx.Tensor,
        KV: fx.Tensor,
        IDX: fx.Tensor,
        IPTR: fx.Tensor,
        OUT: fx.Tensor,
        LSE: fx.Tensor,
        stride_q: fx.Int32,
        stride_qh: fx.Int32,
        stride_o: fx.Int32,
        stride_oh: fx.Int32,
        c_log2: fx.Float32,
        n_q: fx.Int32,
        idx_bytes: fx.Int32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        w = _uniform(tid // 32)
        lane = tid % 32
        h, g = lane % 16, lane // 16
        qi = n_q - 1 - fx.Int32(fx.block_idx.x)
        ip_t = GTensor(IPTR, dtype=T.i32, shape=(-1,))
        idx_t = _BoundedIndices(IDX, idx_bytes)
        lse_t = GTensor(LSE, dtype=T.i32, shape=(-1,))
        kv_base = buf_base_i64(KV)
        lds = fx.SharedAllocator().allocate(Smem).peek()
        base = _uniform(fx.ptrtoint(lds.raw.ptr))
        beg = _uniform(ip_t[qi])
        length = _uniform(ip_t[qi + 1]) - beg
        length = (length > 0).select(length, fx.Int32(0))
        neg_inf = fx.Float32(float("-inf"))
        zero = Vec.filled(8, 0.0, fx.Float32)

        # Trailing invalid keys need neither QK nor a cache transaction. The
        # last valid slot is also a finite substitute for holes and tail lanes.
        if const_expr(has_invalid):
            for part, scan in range(
                0, (length + 127) // 128, 1, init=[_raw(fx.Int32(0))]
            ):
                last = fx.Int32(scan[0])
                p = fx.Int32(part) * 128 + lane * 4
                slots = Vec(idx_t.load(beg + p, vec_size=4))
                for j in range_constexpr(4):
                    valid = ((p + j) < length) & (fx.Int32(slots[j]) >= 0)
                    last = valid.select(p + j + 1, last)
                scan_fin = yield [last]
            last = fx.Int32(scan_fin)
            for sh in (1, 2, 4, 8, 16):
                peer = last.shuffle_xor(sh, 32)
                last = (last > peer).select(last, peer)
            length = _uniform(last)
        nt = (length + _BLOCK_N - 1) // _BLOCK_N
        fallback = _uniform(idx_t[beg + (length > 0).select(length - 1, fx.Int32(0))])
        fallback = (fallback >= 0).select(fallback, fx.Int32(0))

        def idx(p):
            ix = fx.Int32(idx_t[beg + p])
            return (p < length).select(ix, fx.Int32(-1))

        def record(ix):
            return kv_base + fx.Int64((ix >= 0).select(ix, fallback)) * RECORD_BYTES

        def dma(stage, pos):
            # Lane [8r+c] copies row r, 16-byte chunk c, with the next
            # three groups shifted by 128 B in both address spaces.
            slots = idx(pos + w * 16 + h)
            for r in range_constexpr(4):
                slot = fx.Int32(
                    rocdl.ds_bpermute(T.i32, _raw((lane // 8 + 4 * r) * 4), _raw(slots))
                )
                src = record(slot) + fx.Int64((lane % 8) * 16)
                dst = _lds(
                    stage + (w * 16 + lane // 8 + 4 * r) * _ROW + (lane % 8) * 16
                )
                for c in range_constexpr(4):
                    rocdl.global_load_async_to_lds_b128(
                        fx.to_llvm_ptr(_global(src, T.i8)),
                        fx.to_llvm_ptr(dst),
                        c * 128,
                    )

        if nt > 0:
            dma(base + _K_OFF, fx.Int32(0))

        # One wave quantizes one 128-d Q block. Pow2 normalization puts the
        # largest abs value in [128,256); Q = (hi + lo/32) * q_scale.
        h_ok = h < H
        h_safe = h_ok.select(h, fx.Int32(0))
        # Use global pointers: a byte offset from the tensor base can exceed
        # the 32-bit buffer offset even when the strides themselves fit i32.
        q_row = buf_base_i64(Q) + fx.Int64(qi) * fx.Int64(stride_q) * 2
        q_head = q_row + fx.Int64(h_safe) * fx.Int64(stride_qh) * 2
        qaddr = base + _Q_OFF + h * _ROW + g * 16
        qvec = [
            _side(q_head + fx.Int64(w * 256 + g * 32) + 64 * j + 16 * k, align=4)
            .bitcast(fx.BFloat16)
            .to(fx.Float32)
            for j in range_constexpr(4)
            for k in range_constexpr(2)
        ]
        amax = fx.Float32(0.0)
        for v in qvec:
            for k in range_constexpr(8):
                x = fx.Float32(v[k])
                amax = _fmax(amax, _fmax(x, fx.Float32(0.0) - x))
        amax = _fmax(amax, _xor16_f32(amax))
        e = ((amax.bitcast(fx.Int32) >> 23) & 255) - 7
        e = (e > 1).select(e, fx.Int32(1))
        q_scale = (e << 23).bitcast(fx.Float32)
        inv = ((254 - e) << 23).bitcast(fx.Float32)
        for j in range_constexpr(4):
            x = [
                qvec[2 * j + k] * Vec.from_elements([inv] * 8, fx.Float32)
                for k in range_constexpr(2)
            ]
            hi = [_pack(y) for y in x]
            lo = [
                _pack((y - _unpack(p, strict)) * Vec.filled(8, 32.0, fx.Float32))
                for y, p in zip(x, hi)
            ]
            _write(qaddr + w * 128 + j * 32, _pair(*hi, 2))
            _write(qaddr + _Q_BYTES + w * 128 + j * 32, _pair(*lo, 2))
        # Use the pad of the hi row for the four per-head Q scales.
        if g == 0:
            _write(
                base + _Q_OFF + h * _ROW + 512 + w * 4,
                Vec.from_elements([q_scale], fx.Float32),
                T.f32,
                4,
            )
        rocdl.s_wait_dscnt(0)
        qrope = [
            _pair(
                _side(q_head + fx.Int64(g * 16) + 1024 + j * 64, align=4),
                _side(q_head + fx.Int64(g * 16) + 1056 + j * 64, align=4),
                4,
            )
            for j in range_constexpr(2)
        ]
        mx_wr = base + (h * 4 + w) * 4
        mx_rd = base + h * 16
        scale_wr = base + _SCALE_OFF + (w * 64 + h + g * 32) * 4
        scale_rd = base + _SCALE_OFF + (w * 64 + g * 8) * 4
        p_wr = base + _P_OFF + h * _P_ROW + (w * 16 + g * 8) * 2
        p_rd = base + _P_OFF + (w * MAX_HEADS + h) * _P_ROW + g * 16
        v_rd = (g * 8 + ((h // 8) * 4) + h % 4) * _ROW + ((h // 4) % 2) * 8 + w * 128

        init = [_raw(neg_inf), _raw(fx.Float32(0.0))] + [_raw(zero)] * 8
        for tile, st in range(0, nt, 1, init=init):
            m_old, l_old = fx.Float32(st[0]), fx.Float32(st[1])
            out = [Vec(st[2 + j]) for j in range(8)]
            pos = fx.Int32(tile) * _BLOCK_N
            stage = base + _K_OFF + (fx.Int32(tile) % 2) * _STAGE_BYTES
            slot = idx(pos + w * 16 + h)
            row = record(slot)
            svec = _side(row + 512)
            rope = [
                _pair(
                    _side(row + 528 + j * 64 + g * 16),
                    _side(row + 560 + j * 64 + g * 16),
                    4,
                )
                for j in range_constexpr(2)
            ]
            rocdl.s_wait_asynccnt(0)
            gpu.barrier()
            if fx.Int32(tile) + 1 < nt:
                dma(
                    base + _K_OFF + ((fx.Int32(tile) + 1) % 2) * _STAGE_BYTES,
                    pos + _BLOCK_N,
                )

            # Each half writes two scale blocks. Use -1 in block 0 as a
            # validity sentinel (zero is a legitimate scale).
            for j in range_constexpr(2):
                x = fx.Int32(svec[g * 2 + j]).bitcast(fx.Float32)
                if const_expr(j == 0):
                    x = ((g == 0) & (slot < 0)).select(fx.Float32(-1.0), x)
                _write(scale_wr + j * 64, Vec.from_elements([x], fx.Float32), T.f32, 4)
            scales = [_read(scale_rd + b * 64, 8, T.f32) for b in range_constexpr(4)]
            qs = _read(base + _Q_OFF + h * _ROW + 512, 4, T.f32)
            kaddr = stage + (w * 16 + h) * _ROW + g * 16
            s = _bf16_dot(rope[0], qrope[0], zero)
            s = _bf16_dot(rope[1], qrope[1], s)
            for b in range_constexpr(4):
                hi, lo = zero, zero
                for j in range_constexpr(2):
                    off = b * 128 + j * 64
                    a = _pair(_read(kaddr + off, 4), _read(kaddr + off + 32, 4), 4)
                    b_hi = _pair(_read(qaddr + off, 4), _read(qaddr + off + 32, 4), 4)
                    b_lo = _pair(
                        _read(qaddr + _Q_BYTES + off, 4),
                        _read(qaddr + _Q_BYTES + off + 32, 4),
                        4,
                    )
                    hi = _wmma(rocdl.wmma_f32_16x16x64_fp8_fp8, a, b_hi, hi)
                    lo = _wmma(rocdl.wmma_f32_16x16x64_fp8_fp8, a, b_lo, lo)
                sc = Vec.from_elements([fx.Float32(qs[b])] * 8, fx.Float32)
                s = (
                    s
                    + (hi + lo * Vec.filled(8, 1.0 / 32.0, fx.Float32)) * sc * scales[b]
                )

            scores = [
                (fx.Float32(scales[0][k]) >= 0.0).select(
                    fx.Float32(s[k]) * c_log2, neg_inf
                )
                for k in range_constexpr(8)
            ]
            m = neg_inf
            for x in scores:
                m = _fmax(m, x)
            m = _fmax(m, _xor16_f32(m))
            if g == 0:
                _write(mx_wr, Vec.from_elements([m], fx.Float32), T.f32, 4)
            rocdl.s_wait_dscnt(0)
            gpu.barrier()
            mx = _read(mx_rd, 4, T.f32)
            for i in range_constexpr(4):
                m = _fmax(m, fx.Float32(mx[i]))
            m_new = (m > m_old + 8.0).select(m, m_old)
            # Avoid -inf - -inf if there is no key yet.
            anchor = (m_new == neg_inf).select(fx.Float32(0.0), m_new)
            alpha = (m_old == m_new).select(
                fx.Float32(1.0), (m_old - anchor).exp2(fastmath="afn")
            )
            p = [(x - anchor).exp2(fastmath="afn") for x in scores]
            pvec = Vec.from_elements(p, fx.Float32)
            p_sum = fx.Float32(0.0)
            for x in p:
                p_sum = p_sum + x
            l_new = l_old * alpha + p_sum
            for b in range_constexpr(4):
                # Invalid tokens have exactly zero P', independent of which
                # real record supplied their latent data.
                prob = pvec * scales[b]
                hi = prob.to(fx.BFloat16)
                # A single bf16 round of P' can swamp a small PV result when
                # large signed V contributions cancel. Keep its residual.
                lo = (prob - hi.to(fx.Float32)).to(fx.BFloat16)
                p_addr = p_wr + b * MAX_HEADS * _P_ROW
                _write(p_addr, hi.bitcast(fx.Int32))
                _write(p_addr + _P_BYTES, lo.bitcast(fx.Int32))
            rocdl.s_wait_dscnt(0)
            gpu.barrier()

            def read_p(addr):
                return [
                    _pair(_read(addr + k * 64, 4), _read(addr + k * 64 + 32, 4), 4)
                    for k in range_constexpr(2)
                ]

            pv_hi = read_p(p_rd)
            pv_lo = read_p(p_rd + _P_BYTES)
            av = Vec.from_elements([alpha] * 8, fx.Float32)
            for d in range_constexpr(8):
                acc = out[d] * av
                for k in range_constexpr(2):
                    a = stage + v_rd + d * 16 + k * 32 * _ROW
                    va = [
                        _unpack(
                            Vec(
                                rocdl.ds_load_tr8_b64(
                                    T.vec(2, T.i32),
                                    fx.to_llvm_ptr(_lds(a + j * 16 * _ROW, align=8)),
                                )
                            ),
                            strict,
                        )
                        for j in range_constexpr(2)
                    ]
                    v = _pair(*va, 8).to(fx.BFloat16).bitcast(fx.Int32)
                    acc = _bf16_dot(v, pv_hi[k], acc)
                    acc = _bf16_dot(v, pv_lo[k], acc)
                out[d] = acc
            fin = yield [m_new, l_new] + out

        den = fx.Float32(fin[1])
        den = den + _xor16_f32(den)
        # Last tile's PV can still be reading P, but the max area is dead.
        if g == 0:
            _write(mx_wr, Vec.from_elements([den], fx.Float32), T.f32, 4)
        rocdl.s_wait_dscnt(0)
        gpu.barrier()
        sums = _read(mx_rd, 4, T.f32)
        den = (
            fx.Float32(sums[0])
            + fx.Float32(sums[1])
            + fx.Float32(sums[2])
            + fx.Float32(sums[3])
        )
        live = den > 0.0
        inv_den = live.select(fx.Float32(1.0) / den, fx.Float32(0.0))

        def store_out():
            o_row = buf_base_i64(OUT) + fx.Int64(qi) * fx.Int64(stride_o) * 2
            ob = o_row + fx.Int64(h) * fx.Int64(stride_oh) * 2 + fx.Int64(w * 256 + g * 16)
            for d in range_constexpr(8):
                v = (Vec(fin[2 + d]) * Vec.from_elements([inv_den] * 8, fx.Float32)).to(
                    fx.BFloat16
                )
                fx.generic_store(_global(ob + d * 32, T.i32, 4), v.bitcast(fx.Int32))

        # Keep the GTensor .store() out of the rewritten branch body.
        def store_lse():
            lse = live.select(
                (fx.Float32(fin[0]) + fx.Float32(fx.log2(den))) * _LN2, neg_inf
            )
            lse_t.store(qi * H + h, lse.bitcast(fx.Int32))

        if h_ok:
            store_out()
        if const_expr(return_lse):
            if h_ok & ((w + g) == 0):
                store_lse()

    @flyc.jit
    def launch(
        Q,
        KV,
        IDX,
        IPTR,
        OUT,
        LSE,
        n_q,
        stride_q,
        stride_qh,
        stride_o,
        stride_oh,
        c_log2,
        idx_bytes,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        kernel(
            Q,
            KV,
            IDX,
            IPTR,
            OUT,
            LSE,
            stride_q,
            stride_qh,
            stride_o,
            stride_oh,
            c_log2,
            n_q,
            idx_bytes,
        ).launch(
            grid=(fx.Int64(n_q), 1, 1),
            block=(_THREADS, 1, 1),
            stream=stream,
        )

    launch.compile_hints = {
        "waves_per_eu": 3,
        "fast_fp_math": False,
        "llvm_options": {"amdgpu-expert-scheduling-mode": True},
    }
    return launch
