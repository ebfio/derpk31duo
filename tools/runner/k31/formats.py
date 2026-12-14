"""Weight and activation formats for the derpk31pro runner.

- The official MXFP4 experts: e2m1 codes (low nibble = even column) with one UE8M0 scale per 32 inputs.
- Bit-plane truncation of those codes (sign, high exponent bit, low exponent bit, mantissa: depth p keeps the first p
  planes) with two reconstructions:
    "centroid": per matrix, each cell of magnitudes that share the kept bits is reconstructed at its mean magnitude,
                weighted by the blocks' squared scales (the MSE-optimal table for that matrix);
    "onesfill": the missing bits are filled with ones and the matrix gets one least-squares gain.
  Depth 4 is the official weight exactly.
- MX fake quantizers (quantize, then dequantize) along the last dimension in blocks of 32 with a shared power-of-two
  scale, as in the OCP MX spec: "mxfp8" (FP8 E4M3 elements, the activation format K3.1 was trained with) and "fp6"
  (FP6 E2M3 elements, a dense-weight candidate).
"""
import math

import torch

FP4 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])
MAG = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float64)
# each magnitude code with its dropped low bits set to one (stats1.py ONES), per depth
ONES = {1: [6.0] * 8, 2: [1.5] * 4 + [6.0] * 4, 3: [.5, .5, 1.5, 1.5, 3, 3, 6, 6]}
# "trick": what the engine's stager can do with no multiply: each cell of kept bits maps to one fixed e2m1 magnitude
# code, and a power-of-two gain is folded into the scale code. The maps are the best fixed ones on real K3.1 experts
# (searched 11-16 over all code maps x gains 1/4..2): depth 2 = codes 3, 7 at gain 1/2 -> 0.75 / 3.0 (the earlier design's
# nibble (pair << 2) | 3 with the scale code lowered by one; weight MSE 0.148 against the centroids' 0.135); depth 3 =
# codes 1, 2, 4, 6 at gain 1 -> 0.5 / 1 / 2 / 4 (MSE 0.065 against 0.042; filling with ones gives 0.134)
TRICK_MAP = {1: (1.0, [3]), 2: (0.5, [3, 7]), 3: (1.0, [1, 2, 4, 6])}


def _trick_table(depth, device):
    gain, codes = TRICK_MAP[depth]
    cell = torch.arange(8, device=device) >> (4 - depth)
    return gain * MAG.to(device)[torch.tensor(codes, device=device)][cell]


def unpack(packed: torch.Tensor) -> torch.Tensor:
    """[out, in/2] uint8 -> e2m1 codes [out, in] uint8 (low nibble = even column)."""
    return torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)


def _apply_scale(values: torch.Tensor, scale: torch.Tensor, dtype) -> torch.Tensor:
    s = torch.exp2(scale.float() - 127)
    return (values.view(*scale.shape, 32) * s.unsqueeze(-1)).view(values.shape).to(dtype)


def decode_mxfp4(packed: torch.Tensor, scale: torch.Tensor, dtype=torch.bfloat16) -> torch.Tensor:
    """The official weight: packed [out, in/2] uint8, scale [out, in/32] uint8 (E8M0) -> [out, in]. Every value is
    exact in bfloat16."""
    codes = unpack(packed).long()
    return _apply_scale(FP4.to(packed.device, torch.float32)[codes], scale, dtype)


def plane_table(codes: torch.Tensor, scale: torch.Tensor, depth: int, recon: str = "centroid") -> torch.Tensor:
    """Reconstructed magnitude (in units of the block scale) for each of the 8 magnitude codes at `depth` planes,
    fitted to this matrix. Returns float64 [8]."""
    if depth >= 4:
        return MAG.clone()
    dev = codes.device
    mag = (codes & 7).long().flatten()
    rel = scale.float() - scale.float().max()
    energy = torch.exp2(2.0 * rel).repeat_interleave(32, dim=-1).flatten().double()   # squared block scale
    count = torch.zeros(8, dtype=torch.float64, device=dev).index_add_(0, mag, energy)
    m = MAG.to(dev)
    if recon == "centroid":
        cell = torch.arange(8, device=dev) >> (4 - depth)       # depth 1: one cell; 2: two; 3: four
        table = torch.zeros(8, dtype=torch.float64, device=dev)
        for c in range(1 << (depth - 1)):
            sel = cell == c
            den = count[sel].sum()
            table[sel] = (count[sel] * m[sel]).sum() / den if den > 0 else 0.0
        return table
    if recon == "onesfill":
        fill = torch.tensor(ONES[depth], dtype=torch.float64, device=dev)
        gain = (count * m * fill).sum() / (count * fill * fill).sum()
        return gain * fill
    if recon == "trick":
        return _trick_table(depth, dev)
    if recon == "trick_vm":
        trick = _trick_table(depth, dev)
        den = (count * trick * trick).sum()
        gain = torch.sqrt((count * m * m).sum() / den) if den > 0 else torch.zeros((), dtype=torch.float64, device=dev)
        return gain * trick
    raise ValueError(f"unknown reconstruction {recon!r}")


def decode_planes(packed: torch.Tensor, scale: torch.Tensor, depth: int, recon: str = "centroid",
                  dtype=torch.bfloat16) -> torch.Tensor:
    """The expert weight as stored at `depth` bit planes (signs always kept)."""
    if depth >= 4:
        return decode_mxfp4(packed, scale, dtype)
    codes = unpack(packed)
    table = plane_table(codes, scale, depth, recon).float()
    mag = table[(codes & 7).long()]
    sign = 1.0 - 2.0 * (codes >> 3).float()
    return _apply_scale(mag * sign, scale, dtype)


def plane_tables(packed: torch.Tensor, scale: torch.Tensor, depth: int, recon: str = "centroid",
                 chunk: int = 8, device=None) -> torch.Tensor:
    """plane_table for a stack of experts at once: packed [E, out, in/2], scale [E, out, in/32] -> float32 [E, 8]
    (no host syncs; `chunk` experts at a time bound the transient memory). If `device` is given (e.g. CUDA with
    CPU-resident packed experts), statistics are computed on `device` in chunks and the table is returned there."""
    E = packed.shape[0]
    dev = packed.device if device is None else torch.device(device)
    m = MAG.to(dev)
    if depth >= 4:
        return m.float().expand(E, 8).contiguous()
    if recon == "trick":                          # fixed: no statistics needed
        return _trick_table(depth, dev).float().expand(E, 8).contiguous()
    cell = torch.arange(8, device=dev) >> (4 - depth)
    ncell = 1 << (depth - 1)
    fill = torch.tensor(ONES[depth], dtype=torch.float64, device=dev) if recon == "onesfill" else None
    count = _energy_counts(packed, scale, compute_device=dev, chunk=chunk)        # [E, 8]
    if recon == "centroid":
        num = torch.zeros(E, ncell, dtype=torch.float64, device=dev).index_add_(1, cell, count * m)
        den = torch.zeros(E, ncell, dtype=torch.float64, device=dev).index_add_(1, cell, count)
        out = (num / den.clamp_min(1e-300))[:, cell]
    elif recon == "onesfill":
        gain = (count * m * fill).sum(1, keepdim=True) / (count * fill * fill).sum(1, keepdim=True)
        out = gain * fill
    elif recon == "trick_vm":
        trick = _trick_table(depth, dev)
        gain = torch.sqrt((count * m * m).sum(1, keepdim=True)
                          / (count * trick * trick).sum(1, keepdim=True).clamp_min(1e-300))
        out = gain * trick
    else:
        raise ValueError(f"unknown reconstruction {recon!r}")
    return out.float()


def decode_stack_torch(packed: torch.Tensor, scale: torch.Tensor, table: torch.Tensor,
                       dtype=torch.bfloat16) -> torch.Tensor:
    """packed [C, out, in/2], scale [C, out, in/32], table [C, 8] magnitudes -> [C, out, in] (PyTorch reference)."""
    codes = unpack(packed)
    C = codes.shape[0]
    mag = (codes & 7).long()
    val = torch.gather(table.view(C, 1, 8).expand(C, codes.shape[1], 8), 2, mag)
    val = torch.where(codes >= 8, -val, val)
    return _apply_scale(val, scale, dtype)


try:
    import triton
    import triton.language as tl

    @triton.jit
    def _decode_kernel(packed_ptr, scale_ptr, table_ptr, out_ptr, ROWS, COLS,
                       BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
        e = tl.program_id(0)
        rows = tl.program_id(1) * BLOCK_R + tl.arange(0, BLOCK_R)
        cols = tl.program_id(2) * BLOCK_C + tl.arange(0, BLOCK_C)
        rmask = (rows < ROWS)[:, None]
        e64 = e.to(tl.int64)
        r64 = rows.to(tl.int64)[:, None]
        p = tl.load(packed_ptr + e64 * ROWS * (COLS // 2) + r64 * (COLS // 2) + (cols // 2)[None, :], mask=rmask,
                    other=0)
        nib = tl.where((cols % 2 == 0)[None, :], p & 15, p >> 4)
        mag = tl.load(table_ptr + e * 8 + (nib & 7).to(tl.int32))
        val = tl.where(nib >= 8, -mag, mag)
        s = tl.load(scale_ptr + e64 * ROWS * (COLS // 32) + r64 * (COLS // 32) + (cols // 32)[None, :], mask=rmask,
                    other=127)
        val = val * tl.exp2(s.to(tl.float32) - 127.0)
        tl.store(out_ptr + e64 * ROWS * COLS + r64 * COLS + cols[None, :], val.to(tl.bfloat16), mask=rmask)

    @triton.jit
    def _hist_kernel(packed_ptr, scale_ptr, smax_ptr, hist_ptr, ROWS, COLS,
                     BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
        """hist int32 [E, 256]: counts of (binades below the expert matrix's largest scale, clipped at 31) x 8 + mag.
        Full tiles only (ROWS % BLOCK_R == 0, COLS % BLOCK_C == 0: the caller checks)."""
        e = tl.program_id(0)
        rows = tl.program_id(1) * BLOCK_R + tl.arange(0, BLOCK_R)
        cols = tl.program_id(2) * BLOCK_C + tl.arange(0, BLOCK_C)
        e64 = e.to(tl.int64)
        r64 = rows.to(tl.int64)[:, None]
        p = tl.load(packed_ptr + e64 * ROWS * (COLS // 2) + r64 * (COLS // 2) + (cols // 2)[None, :])
        nib = tl.where((cols % 2 == 0)[None, :], p & 15, p >> 4)
        s = tl.load(scale_ptr + e64 * ROWS * (COLS // 32) + r64 * (COLS // 32) + (cols // 32)[None, :]).to(tl.int32)
        d = tl.minimum(tl.load(smax_ptr + e).to(tl.int32) - s, 31)
        key = d * 8 + (nib & 7).to(tl.int32)
        h = tl.histogram(tl.reshape(key, (BLOCK_R * BLOCK_C,)), 256)
        tl.atomic_add(hist_ptr + e * 256 + tl.arange(0, 256), h)

    @triton.jit
    def _k2_exc0_scores_kernel(x_ptr, u0_ptr, e_exp_ptr, best_p_mask_ptr,
                               K, B, BLOCK_B: tl.constexpr):
        """Zero-atomic k2_exc0 block scorer: loads [BLOCK_B, 32] FP32 elements into registers,
        evaluates all 10 exponent x 2 preset candidates purely in registers, writes coalesced
        e_exp [N, 10, B] (fp32) and best_p_mask [N, B] (int16, bit k = sc1 < sc0)."""
        r = tl.program_id(0)
        b_offs = tl.program_id(1) * BLOCK_B + tl.arange(0, BLOCK_B)
        bmask = b_offs < B
        r64 = r.to(tl.int64)

        u0_int = tl.load(u0_ptr + r).to(tl.int32)
        scale_bits = (-u0_int + 127) << 23                               # exact IEEE-754 2^(-u0), -u0 in [-118, 127]
        scale = scale_bits.to(tl.float32, bitcast=True)

        j = tl.arange(0, 32)
        x = tl.load(x_ptr + r64 * K + b_offs[:, None].to(tl.int64) * 32 + j[None, :],
                    mask=bmask[:, None], other=0.0)
        y_s = tl.abs(x) * scale
        s_y = tl.sum(y_s, axis=1)

        mask_bits = tl.zeros((BLOCK_B,), dtype=tl.int32)
        g0 = 1.0
        bit = 1
        for k in tl.static_range(10):
            g1 = 1.5 * g0
            t0 = 2.5 * g0
            t1 = 2.5 * g1

            hi0 = y_s >= t0
            n0 = tl.sum(hi0.to(tl.float32), axis=1)
            sh0 = tl.sum(tl.where(hi0, y_s, 0.0), axis=1)
            sc0 = g0 * (g0 * (32.0 + 15.0 * n0) - 2.0 * (s_y + 3.0 * sh0))

            hi1 = y_s >= t1
            n1 = tl.sum(hi1.to(tl.float32), axis=1)
            sh1 = tl.sum(tl.where(hi1, y_s, 0.0), axis=1)
            sc1 = g1 * (g1 * (32.0 + 15.0 * n1) - 2.0 * (s_y + 3.0 * sh1))

            p1 = sc1 < sc0
            e_k = tl.where(p1, sc1, sc0)
            mask_bits = tl.where(p1, mask_bits | bit, mask_bits)
            tl.store(e_exp_ptr + (r64 * 10 + k) * B + b_offs.to(tl.int64), e_k, mask=bmask)

            g0 = g0 * 2.0
            bit = bit * 2

        tl.store(best_p_mask_ptr + r64 * B + b_offs.to(tl.int64), mask_bits.to(tl.int16), mask=bmask)

    @triton.jit
    def _k2_exc0_pack_kernel(x_ptr, bp_ptr, u_base_ptr, q_packed_ptr, blk_q_sq_ptr,
                             K, B, BLOCK_B: tl.constexpr):
        """Packs 32 FP32 elements per block into 8 uint8 bytes (2 bits/elem: bit 0 = mag_hi, bit 1 = sign)
        and records exact per-block sum(q^2) in FP32 for float64 matrix-level VM norm accumulation."""
        r = tl.program_id(0)
        b_offs = tl.program_id(1) * BLOCK_B + tl.arange(0, BLOCK_B)
        bmask = b_offs < B
        r64 = r.to(tl.int64)

        u_base = tl.load(u_base_ptr + r).to(tl.int32)
        bp = tl.load(bp_ptr + r64 * B + b_offs.to(tl.int64), mask=bmask, other=0).to(tl.int32)
        use_hi = bp & 1
        p1 = (bp & 2) != 0
        u_blk = u_base + use_hi
        g_bits = tl.where(
            u_blk == -127,
            tl.where(p1, 0x00600000, 0x00400000),
            ((u_blk + 127) << 23) | tl.where(p1, 0x00400000, 0),
        )
        g_blk = g_bits.to(tl.float32, bitcast=True)
        thresh = 2.5 * g_blk

        j = tl.arange(0, 32)
        x = tl.load(x_ptr + r64 * K + b_offs[:, None].to(tl.int64) * 32 + j[None, :],
                    mask=bmask[:, None], other=0.0)
        y = tl.abs(x)
        mag_hi = y >= thresh[:, None]
        sign = x < 0.0

        q_mag = tl.where(mag_hi, 4.0 * g_blk[:, None], g_blk[:, None])
        blk_sq = tl.sum(q_mag * q_mag, axis=1)
        tl.store(blk_q_sq_ptr + r64 * B + b_offs.to(tl.int64), blk_sq, mask=bmask)

        code = mag_hi.to(tl.int32) | (sign.to(tl.int32) << 1)
        code3 = tl.reshape(code, (BLOCK_B, 8, 4))
        shifts = (tl.arange(0, 4) * 2)[None, None, :]
        packed = tl.sum(code3 << shifts, axis=2).to(tl.uint8)
        jb = tl.arange(0, 8)
        tl.store(q_packed_ptr + r64 * (K // 4) + b_offs[:, None].to(tl.int64) * 8 + jb[None, :],
                 packed, mask=bmask[:, None])

    @triton.jit
    def _k2_exc0_decode_kernel(q_packed_ptr, bp_ptr, u_base_ptr, scale_ptr, out_ptr, ROWS, COLS,
                               BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr, OUT_BF16: tl.constexpr):
        """Decode packed 2-bit k2_exc0 stack [C, ROWS, COLS//4] with per-matrix scalar scale [C]
        directly to BF16 or FP32 [C, ROWS, COLS]."""
        e = tl.program_id(0)
        rows = tl.program_id(1) * BLOCK_R + tl.arange(0, BLOCK_R)
        cols = tl.program_id(2) * BLOCK_C + tl.arange(0, BLOCK_C)
        rmask = (rows < ROWS)[:, None]
        cmask = (cols < COLS)[None, :]
        mask = rmask & cmask
        e64 = e.to(tl.int64)
        r64 = rows.to(tl.int64)[:, None]

        p = tl.load(q_packed_ptr + e64 * ROWS * (COLS // 4) + r64 * (COLS // 4) + (cols // 4)[None, :],
                    mask=mask, other=0).to(tl.int32)
        shift = ((cols & 3) * 2)[None, :]
        code = (p >> shift) & 3
        mag_hi = (code & 1) != 0
        sign = (code & 2) != 0

        bp = tl.load(bp_ptr + e64 * ROWS * (COLS // 32) + r64 * (COLS // 32) + (cols // 32)[None, :],
                     mask=mask, other=0).to(tl.int32)
        u_base = tl.load(u_base_ptr + e64 * ROWS + r64, mask=rmask, other=0).to(tl.int32)
        use_hi = bp & 1
        p1 = (bp & 2) != 0
        u_blk = u_base + use_hi
        g_bits = tl.where(
            u_blk == -127,
            tl.where(p1, 0x00600000, 0x00400000),
            ((u_blk + 127) << 23) | tl.where(p1, 0x00400000, 0),
        )
        g = g_bits.to(tl.float32, bitcast=True)
        val = tl.where(mag_hi, 4.0 * g, g)
        val = tl.where(sign, -val, val)
        sc = tl.load(scale_ptr + e)
        val = val * sc
        out_val = val.to(tl.bfloat16) if OUT_BF16 else val
        tl.store(out_ptr + e64 * ROWS * COLS + r64 * COLS + cols[None, :], out_val, mask=mask)

    HAVE_TRITON = True
except Exception:                                 # no triton (or no GPU backend): the PyTorch path does the work
    HAVE_TRITON = False


def _energy_counts(packed: torch.Tensor, scale: torch.Tensor, compute_device=None, chunk: int = 32) -> torch.Tensor:
    """float64 [E, 8]: per expert matrix, the count of each magnitude code weighted by its block's squared scale
    relative to the matrix's largest (the weights plane_table fits); one Triton histogram pass on a GPU."""
    E, R, half = packed.shape
    cols = half * 2
    dev = packed.device if compute_device is None else torch.device(compute_device)
    if dev != packed.device:
        out = torch.empty(E, 8, dtype=torch.float64, device=dev)
        step = max(1, chunk)
        for a in range(0, E, step):
            b = min(E, a + step)
            p = packed[a:b].to(dev, non_blocking=packed.is_pinned())
            s = scale[a:b].to(dev, non_blocking=scale.is_pinned())
            out[a:b] = _energy_counts(p, s)
        return out
    if packed.is_cuda and HAVE_TRITON and cols % 256 == 0 and R % 32 == 0:
        smax = scale.view(E, -1).amax(1).to(torch.int32).contiguous()
        hist = torch.zeros(E, 256, dtype=torch.int32, device=packed.device)
        _hist_kernel[(E, triton.cdiv(R, 32), cols // 256)](packed.contiguous(), scale.contiguous(), smax, hist, R, cols,
                                                           BLOCK_R=32, BLOCK_C=256)
        w = 4.0 ** -torch.arange(32, dtype=torch.float64, device=packed.device)
        return (hist.view(E, 32, 8).double() * w.view(1, 32, 1)).sum(1)
    out = torch.empty(E, 8, dtype=torch.float64, device=packed.device)
    for a in range(0, E, 8):                     # PyTorch reference, 8 experts at a time
        p, s = packed[a:a + 8], scale[a:a + 8]
        C = p.shape[0]
        mag = (unpack(p) & 7).long().view(C, -1)
        rel = s.float() - s.float().amax(dim=(1, 2), keepdim=True)
        energy = torch.exp2(2.0 * rel).repeat_interleave(32, dim=-1).view(C, -1).double()
        out[a:a + C] = torch.zeros(C, 8, dtype=torch.float64, device=packed.device).scatter_add_(1, mag, energy)
    return out


def decode_stack(packed: torch.Tensor, scale: torch.Tensor, table: torch.Tensor,
                 dtype=torch.bfloat16) -> torch.Tensor:
    """Decode a stack of experts with per-expert magnitude tables (MAG = the official weights): one Triton kernel on a
    GPU (bfloat16 out), the PyTorch reference otherwise."""
    C, R, half = packed.shape
    cols = half * 2
    if packed.is_cuda and HAVE_TRITON and dtype == torch.bfloat16 and cols % 256 == 0:
        out = torch.empty((C, R, cols), dtype=torch.bfloat16, device=packed.device)
        grid = (C, triton.cdiv(R, 32), cols // 256)
        _decode_kernel[grid](packed.contiguous(), scale.contiguous(), table.float().contiguous(), out, R, cols,
                             BLOCK_R=32, BLOCK_C=256)
        return out
    return decode_stack_torch(packed, scale, table, dtype)


_E2M3 = torch.tensor(sorted({m / 8 for m in range(8)} | {(1 + m / 8) * 2.0 ** (e - 1) for e in (1, 2, 3)
                                                          for m in range(8)}))          # 32 magnitudes, max 7.5
_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])                       # FP4 magnitudes, max 6
_EMAX = {"mxfp8": 8, "fp6": 2, "mxfp4": 2}                                              # exponent of the largest normal
_MAXV = {"mxfp8": 448.0, "fp6": 7.5, "mxfp4": 6.0}                                      # largest element magnitude


def _round_e2m1(y: torch.Tensor) -> torch.Tensor:
    grid = _E2M1.to(y.device)
    mid = (grid[1:] + grid[:-1]) / 2
    q = grid[torch.bucketize(y.abs().clamp(max=6.0), mid)]
    return torch.where(y < 0, -q, q)


def _round_e2m3(y: torch.Tensor) -> torch.Tensor:
    grid = _E2M3.to(y.device)
    mid = (grid[1:] + grid[:-1]) / 2
    q = grid[torch.bucketize(y.abs().clamp(max=7.5), mid)]
    return torch.where(y < 0, -q, q)


def mx_fake_quant(x: torch.Tensor, fmt: str, block: int = 32, scale_rule: str = "ceil") -> torch.Tensor:
    """Quantize then dequantize x along its last dimension in blocks of `block` sharing a power-of-two scale;
    elements round to nearest and saturate. Returns x's dtype.
    scale_rule "ceil": the smallest power of two with amax / scale <= the element maximum (nothing clips; what most
    MXFP8 kernels do). "ocp": 2^(floor(log2(amax)) - emax) as the OCP MX spec writes it (E4M3 then clips the part of
    a block between 448 and 512)."""
    if fmt in (None, "bf16", "none"):
        return x
    shape = x.shape
    xf = x.float().reshape(-1, block)
    amax = xf.abs().amax(-1, keepdim=True).clamp_min(2.0 ** -126)
    if scale_rule == "ceil":
        s = torch.exp2(torch.ceil(torch.log2(amax / _MAXV[fmt])))
    elif scale_rule == "ocp":
        s = torch.exp2(torch.floor(torch.log2(amax)) - _EMAX[fmt])
    else:
        raise ValueError(f"unknown scale rule {scale_rule!r}")
    y = xf / s
    if fmt == "mxfp8":
        q = y.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    elif fmt == "fp6":
        q = _round_e2m3(y)
    elif fmt == "mxfp4":
        q = _round_e2m1(y)
    else:
        raise ValueError(f"unknown MX format {fmt!r}")
    return (q * s).reshape(shape).to(x.dtype)


def nvfp4_fake_quant(x: torch.Tensor) -> torch.Tensor:
    """NVFP4 (as Blackwell's kind::mxf4nvf4 and vLLM's/ModelOpt's checkpoints store it): E2M1 elements in blocks of 16
    along the last dimension, each block's scale an FP8 E4M3 value, times one float32 scale per tensor
    (global = amax / (448 * 6)). Quantize then dequantize; returns x's dtype."""
    shape = x.shape
    xf = x.float()
    g = (xf.abs().amax().clamp_min(2.0 ** -126) / (448.0 * 6.0))
    xb = xf.reshape(-1, 16)
    s = (xb.abs().amax(-1, keepdim=True) / 6.0 / g).clamp(max=448.0).to(torch.float8_e4m3fn).float()
    s = torch.where(s > 0, s, torch.ones_like(s))
    q = _round_e2m1((xb / (s * g)).clamp(-6.0, 6.0))
    return (q * s * g).reshape(shape).to(x.dtype)


def relative_mse(w: torch.Tensor, ref: torch.Tensor) -> float:
    w, ref = w.double(), ref.double()
    return float(((w - ref) ** 2).sum() / (ref ** 2).sum())


def _make_h32() -> torch.Tensor:
    h = torch.ones((1, 1), dtype=torch.float64)
    for _ in range(5):
        h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
    return h / math.sqrt(32.0)


_H32_F64 = _make_h32()
_H32_CACHE: dict = {}
_2P_GRID_CACHE: dict = {}
_2P_N_EXP = 10


def _h32(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (device, dtype)
    h = _H32_CACHE.get(key)
    if h is None:
        h = _H32_F64.to(device=device, dtype=dtype).contiguous()
        _H32_CACHE[key] = h
    return h


def wht32(x: torch.Tensor) -> torch.Tensor:
    """Exact orthogonal normalized Walsh-Hadamard transform along the last dimension (K % 32 == 0).
    Uses a precomputed [32, 32] matrix H_32 / sqrt(32) cached per (device, dtype)."""
    if x.shape[-1] % 32 != 0:
        raise ValueError(f"wht32 requires last dim divisible by 32, got {tuple(x.shape)}")
    h = _h32(x.device, x.dtype)
    return (x.reshape(*x.shape[:-1], -1, 32) @ h).reshape(x.shape)


def _2p_grid(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    pair = _2P_GRID_CACHE.get(device)
    if pair is None:
        pow2 = torch.exp2(torch.arange(_2P_N_EXP, device=device, dtype=torch.float32))
        g_base = torch.stack((pow2, 1.5 * pow2), dim=1).reshape(-1).contiguous()   # [2*N_EXP]
        t_base = (2.5 * g_base).contiguous()                                       # exact binary floats
        pair = (g_base, t_base)
        _2P_GRID_CACHE[device] = pair
    return pair


def _quant_2p_exc0_rows(x: torch.Tensor) -> torch.Tensor:
    """Quantize FP32 [N, K] (K % 32 == 0) using exact per-row k2_exc0 1-bit UE8M0 exponent window
    (exp in {base, base+1}, base in [0, 253]) and per-32-block 2-preset {1.0, 4.0} | {1.5, 6.0} (0 exceptions)."""
    N, K = x.shape
    B = K // 32
    dev = x.device
    xb = x.reshape(N, B, 32)
    y = xb.abs()
    rms = torch.sqrt((y * y).mean(dim=(1, 2)))
    n_exp = _2P_N_EXP
    u_hi = torch.floor(torch.log2(rms.clamp_min(2.0 ** -126))).clamp(-127 + n_exp - 1, 127)
    u_0 = u_hi - (n_exp - 1)                                                       # [N], in [-127, 127 - n_exp + 1]
    y_s = y * torch.exp2(-u_0).view(N, 1, 1)                                       # exact power-of-two rescaling
    g_base, t_base = _2p_grid(dev)
    M = 2 * n_exp
    NB = N * B
    bins_f = torch.bucketize(y_s, t_base, right=True).reshape(NB, 32)              # 0..M; bin > j <=> y >= 2.5*g_j
    ys_f = y_s.reshape(NB, 32)
    cnt = torch.zeros((NB, M + 1), dtype=torch.float32, device=dev)
    sy = torch.zeros((NB, M + 1), dtype=torch.float32, device=dev)
    cnt.scatter_add_(1, bins_f, torch.ones_like(ys_f))
    sy.scatter_add_(1, bins_f, ys_f)
    n_hi = cnt[:, 1:].flip(1).cumsum(1).flip(1)                                    # [NB, M]
    s_hi = sy[:, 1:].flip(1).cumsum(1).flip(1)                                     # [NB, M]
    s_y = ys_f.sum(dim=1, keepdim=True)                                            # [NB, 1]
    score = g_base * (g_base * (32.0 + 15.0 * n_hi) - 2.0 * (s_y + 3.0 * s_hi))    # MSE - sum(y_s^2), exact up to const
    score = score.view(N, B, n_exp, 2)
    e_exp = torch.minimum(score[..., 0], score[..., 1])                            # [N, B, n_exp]
    best_p = (score[..., 1] < score[..., 0]).long()                                # [N, B, n_exp]
    row_score = torch.minimum(e_exp[:, :, :-1], e_exp[:, :, 1:]).sum(dim=1)        # [N, n_exp - 1]
    k_star = row_score.argmin(dim=1)                                               # [N], optimal base index
    idx0 = k_star.view(N, 1, 1).expand(N, B, 1)
    e0 = e_exp.gather(2, idx0).squeeze(2)
    e1 = e_exp.gather(2, idx0 + 1).squeeze(2)
    use_hi = (e1 < e0).long()                                                      # [N, B], 0 or 1
    k_blk = k_star.unsqueeze(1) + use_hi                                           # [N, B]
    p_blk = best_p.gather(2, k_blk.unsqueeze(2)).squeeze(2)                        # [N, B], 0 or 1
    u_blk = u_0.unsqueeze(1) + k_blk.float()
    g_blk = (torch.exp2(u_blk) * torch.where(p_blk == 0, 1.0, 1.5)).unsqueeze(-1)  # [N, B, 1]
    q_mag = torch.where(y < 2.5 * g_blk, g_blk, 4.0 * g_blk)
    zero_row = rms == 0
    if zero_row.any():
        q_mag = torch.where(zero_row.view(N, 1, 1), torch.full((1, 1, 1), 2.0 ** -127, device=dev), q_mag)
    return torch.where(xb < 0, -q_mag, q_mag).reshape(N, K)


def _pack_2p_exc0_rows_torch(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """PyTorch reference packer for FP32 [N, K] (K % 32 == 0).
    Returns (q_packed [N, K//4] uint8, bp [N, K//32] uint8, u_base [N] int16, row_q_sq [N] float64)."""
    N, K = x.shape
    B = K // 32
    dev = x.device
    xb = x.reshape(N, B, 32)
    y = xb.abs()
    rms = torch.sqrt((y * y).mean(dim=(1, 2)))
    n_exp = _2P_N_EXP
    u_hi = torch.floor(torch.log2(rms.clamp_min(2.0 ** -126))).clamp(-127 + n_exp - 1, 127)
    u_0 = u_hi - (n_exp - 1)
    y_s = y * torch.exp2(-u_0).view(N, 1, 1)
    g_base, t_base = _2p_grid(dev)
    M = 2 * n_exp
    NB = N * B
    bins_f = torch.bucketize(y_s, t_base, right=True).reshape(NB, 32)
    ys_f = y_s.reshape(NB, 32)
    cnt = torch.zeros((NB, M + 1), dtype=torch.float32, device=dev)
    sy = torch.zeros((NB, M + 1), dtype=torch.float32, device=dev)
    cnt.scatter_add_(1, bins_f, torch.ones_like(ys_f))
    sy.scatter_add_(1, bins_f, ys_f)
    n_hi = cnt[:, 1:].flip(1).cumsum(1).flip(1)
    s_hi = sy[:, 1:].flip(1).cumsum(1).flip(1)
    s_y = ys_f.sum(dim=1, keepdim=True)
    score = g_base * (g_base * (32.0 + 15.0 * n_hi) - 2.0 * (s_y + 3.0 * s_hi))
    score = score.view(N, B, n_exp, 2)
    e_exp = torch.minimum(score[..., 0], score[..., 1])
    best_p = (score[..., 1] < score[..., 0]).long()
    row_score = torch.minimum(e_exp[:, :, :-1], e_exp[:, :, 1:]).sum(dim=1)
    k_star = row_score.argmin(dim=1)
    idx0 = k_star.view(N, 1, 1).expand(N, B, 1)
    e0 = e_exp.gather(2, idx0).squeeze(2)
    e1 = e_exp.gather(2, idx0 + 1).squeeze(2)
    use_hi = (e1 < e0).long()
    k_blk = k_star.unsqueeze(1) + use_hi
    p_blk = best_p.gather(2, k_blk.unsqueeze(2)).squeeze(2)
    u_base = (u_0.to(torch.int32) + k_star.to(torch.int32)).to(torch.int16)
    bp = (use_hi | (p_blk << 1)).to(torch.uint8)
    zero_row = rms == 0
    if zero_row.any():
        u_base = torch.where(zero_row, torch.full_like(u_base, -127), u_base)
        bp = torch.where(zero_row.unsqueeze(1), torch.zeros_like(bp), bp)
    u_blk = u_base.to(torch.int32).unsqueeze(1) + (bp & 1).to(torch.int32)
    g_blk = (torch.exp2(u_blk.float()) * torch.where((bp & 2) != 0, 1.5, 1.0)).unsqueeze(-1)
    mag_hi = y >= 2.5 * g_blk
    sign = xb < 0
    q_mag = torch.where(mag_hi, 4.0 * g_blk, g_blk)
    row_q_sq = (q_mag * q_mag).sum(dim=(1, 2), dtype=torch.float64)
    code = mag_hi.to(torch.uint8) | (sign.to(torch.uint8) << 1)
    c4 = code.reshape(N, K // 4, 4)
    q_packed = (c4[..., 0] | (c4[..., 1] << 2) | (c4[..., 2] << 4) | (c4[..., 3] << 6)).contiguous()
    return q_packed, bp.contiguous(), u_base.contiguous(), row_q_sq


def _pack_2p_exc0_rows_triton(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-atomic Triton GPU packer for contiguous FP32 [N, K] (K % 32 == 0).
    Returns (q_packed [N, K//4] uint8, bp [N, K//32] uint8, u_base [N] int16, row_q_sq [N] float64)."""
    N, K = x.shape
    B = K // 32
    dev = x.device
    xc = x.contiguous()
    rms = torch.linalg.vector_norm(xc, dim=1) * (K ** -0.5)
    zero_row = rms == 0
    n_exp = _2P_N_EXP
    u_hi = torch.floor(torch.log2(rms.clamp_min(2.0 ** -126))).clamp(-127 + n_exp - 1, 127)
    u_0 = (u_hi - (n_exp - 1)).to(torch.int32).contiguous()

    e_exp = torch.empty((N, n_exp, B), dtype=torch.float32, device=dev)
    best_p_mask = torch.empty((N, B), dtype=torch.int16, device=dev)
    block_b = 16
    grid = (N, triton.cdiv(B, block_b))
    _k2_exc0_scores_kernel[grid](xc, u_0, e_exp, best_p_mask, K, B, BLOCK_B=block_b, num_warps=1)

    row_score = torch.minimum(e_exp[:, :-1, :], e_exp[:, 1:, :]).sum(dim=2, dtype=torch.float64)
    k_star = row_score.argmin(dim=1)                                               # [N]
    idx0 = k_star.view(N, 1, 1).expand(N, 1, B)
    e0 = e_exp.gather(1, idx0).squeeze(1)                                          # [N, B]
    e1 = e_exp.gather(1, idx0 + 1).squeeze(1)                                      # [N, B]
    use_hi = (e1 < e0).to(torch.int16)                                             # [N, B]
    k_blk = k_star.to(torch.int16).unsqueeze(1) + use_hi                           # [N, B]
    p_blk = ((best_p_mask >> k_blk) & 1).to(torch.uint8)                           # [N, B]
    bp = (use_hi.to(torch.uint8) | (p_blk << 1)).contiguous()
    u_base = (u_0 + k_star.to(torch.int32)).to(torch.int16).contiguous()
    if zero_row.any():
        u_base = torch.where(zero_row, torch.full_like(u_base, -127), u_base).contiguous()
        bp = torch.where(zero_row.unsqueeze(1), torch.zeros_like(bp), bp).contiguous()

    q_packed = torch.empty((N, K // 4), dtype=torch.uint8, device=dev)
    blk_q_sq = torch.empty((N, B), dtype=torch.float32, device=dev)
    _k2_exc0_pack_kernel[grid](xc, bp, u_base, q_packed, blk_q_sq, K, B, BLOCK_B=block_b, num_warps=1)
    row_q_sq = blk_q_sq.sum(dim=1, dtype=torch.float64)
    return q_packed, bp, u_base, row_q_sq


def pack_2p_exc0(W: torch.Tensor, rotate: bool = True,
                 _strip_elems: int = 96 << 20) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack [..., out, in] (in % 32 == 0) into 2-bit k2_exc0 representation with per-matrix VM scale.
    Returns (q_packed [..., out, in//4] uint8, bp [..., out, in//32] uint8,
             u_base [..., out] int16, vm_scale [...] float32).
    Uses zero-atomic Triton kernels on CUDA when available, PyTorch fallback otherwise."""
    if W.ndim < 2 or W.shape[-1] % 32 != 0:
        raise ValueError(f"2p_exc0 requires [..., out, in] with in % 32 == 0, got {tuple(W.shape)}")
    prefix = W.shape[:-2]
    R, K = W.shape[-2], W.shape[-1]
    B = K // 32
    W3 = W.reshape(-1, R, K)
    C = W3.shape[0]
    dev = W.device
    use_triton = W.is_cuda and HAVE_TRITON
    pack_rows = _pack_2p_exc0_rows_triton if use_triton else _pack_2p_exc0_rows_torch

    q_packed = torch.empty((C, R, K // 4), dtype=torch.uint8, device=dev)
    bp = torch.empty((C, R, B), dtype=torch.uint8, device=dev)
    u_base = torch.empty((C, R), dtype=torch.int16, device=dev)
    vm_scale = torch.empty((C,), dtype=torch.float32, device=dev)

    strip_elems = max(K, _strip_elems if use_triton else min(_strip_elems, 4 << 20))
    if R * K <= strip_elems:
        c_step = max(1, strip_elems // (R * K))
        for c0 in range(0, C, c_step):
            c1 = min(C, c0 + c_step)
            x_raw = W3[c0:c1].float()
            w_sq = torch.linalg.vector_norm(x_raw, dim=(1, 2), dtype=torch.float64) ** 2
            x = wht32(x_raw) if rotate else x_raw
            qp, bpc, ubc, rq_sq = pack_rows(x.reshape(-1, K))
            cc = c1 - c0
            q_packed[c0:c1] = qp.view(cc, R, K // 4)
            bp[c0:c1] = bpc.view(cc, R, B)
            u_base[c0:c1] = ubc.view(cc, R)
            q_sq = rq_sq.view(cc, R).sum(dim=1)
            vm_scale[c0:c1] = torch.sqrt(w_sq / q_sq.clamp_min(1e-300)).to(torch.float32)
    else:
        row_step = max(1, strip_elems // K)
        for c in range(C):
            w_sq = torch.zeros((), dtype=torch.float64, device=dev)
            q_sq = torch.zeros((), dtype=torch.float64, device=dev)
            for r0 in range(0, R, row_step):
                r1 = min(R, r0 + row_step)
                x_raw = W3[c, r0:r1].float()
                w_sq += torch.linalg.vector_norm(x_raw, dtype=torch.float64) ** 2
                x = wht32(x_raw) if rotate else x_raw
                qp, bpc, ubc, rq_sq = pack_rows(x)
                q_packed[c, r0:r1] = qp
                bp[c, r0:r1] = bpc
                u_base[c, r0:r1] = ubc
                q_sq += rq_sq.sum()
            vm_scale[c] = torch.sqrt(w_sq / q_sq.clamp_min(1e-300)).to(torch.float32)
    return (q_packed.reshape(*prefix, R, K // 4),
            bp.reshape(*prefix, R, B),
            u_base.reshape(*prefix, R),
            vm_scale.reshape(*prefix))


def _decode_2p_exc0_torch(q_packed: torch.Tensor, bp: torch.Tensor, u_base: torch.Tensor,
                          scale: torch.Tensor, dtype=torch.bfloat16) -> torch.Tensor:
    """PyTorch reference decoder for 2-bit k2_exc0 stack [C, R, K//4]."""
    C, R, qcols = q_packed.shape
    K = qcols * 4
    B = K // 32
    dev = q_packed.device
    shifts = torch.tensor([0, 2, 4, 6], dtype=torch.uint8, device=dev)
    codes = ((q_packed.unsqueeze(-1) >> shifts) & 3).reshape(C, R, B, 32)
    mag_hi = (codes & 1) != 0
    sign = (codes & 2) != 0
    u_blk = u_base.to(torch.int32).unsqueeze(-1) + (bp & 1).to(torch.int32)
    g_blk = (torch.exp2(u_blk.float()) * torch.where((bp & 2) != 0, 1.5, 1.0)).unsqueeze(-1)
    val = torch.where(mag_hi, 4.0 * g_blk, g_blk)
    val = torch.where(sign, -val, val)
    return (val.reshape(C, R, K) * scale.float().view(C, 1, 1)).to(dtype)


def decode_2p_exc0(q_packed: torch.Tensor, bp: torch.Tensor, u_base: torch.Tensor,
                   scale: float | torch.Tensor = 1.0, dtype=torch.bfloat16) -> torch.Tensor:
    """Decode packed 2-bit k2_exc0 representation [..., R, K//4] into [..., R, K] of `dtype`
    (BF16 or FP32 via Triton on CUDA, PyTorch reference otherwise)."""
    prefix = q_packed.shape[:-2]
    R, qcols = q_packed.shape[-2], q_packed.shape[-1]
    K = qcols * 4
    B = K // 32
    dev = q_packed.device
    qp3 = q_packed.reshape(-1, R, qcols)
    C = qp3.shape[0]
    bp3 = bp.reshape(C, R, B)
    ub2 = u_base.reshape(C, R)
    if isinstance(scale, (int, float)):
        sc1 = torch.full((C,), float(scale), dtype=torch.float32, device=dev)
    else:
        sc1 = scale.to(device=dev, dtype=torch.float32).reshape(C)
    if qp3.is_cuda and HAVE_TRITON and dtype in (torch.bfloat16, torch.float32):
        out = torch.empty((C, R, K), dtype=dtype, device=dev)
        grid = (C, triton.cdiv(R, 32), triton.cdiv(K, 256))
        _k2_exc0_decode_kernel[grid](
            qp3.contiguous(), bp3.contiguous(), ub2.contiguous(), sc1.contiguous(), out,
            R, K, BLOCK_R=32, BLOCK_C=256, OUT_BF16=(dtype == torch.bfloat16),
        )
        return out.reshape(*prefix, R, K)
    return _decode_2p_exc0_torch(qp3, bp3, ub2, sc1, dtype=dtype).reshape(*prefix, R, K)


def _quant_2p_exc0_ref(W: torch.Tensor, rotate: bool, gain: float = 1.0, vm: bool = False,
                       _strip_elems: int = 4 << 20) -> torch.Tensor:
    """Reference PyTorch 2-preset {1.0, 4.0}|{1.5, 6.0} exc0 quantizer over [..., out, in] in FP32."""
    if W.ndim < 2 or W.shape[-1] % 32 != 0:
        raise ValueError(f"2p_exc0 requires [..., out, in] with in % 32 == 0, got {tuple(W.shape)}")
    shape = W.shape
    R, K = shape[-2], shape[-1]
    W3 = W.reshape(-1, R, K)
    C = W3.shape[0]
    out = torch.empty_like(W3)
    strip_elems = max(K, _strip_elems)                                             # ~16 MB FP32 strip -> <100 MB scratch
    row_step = max(1, strip_elems // K)
    if not vm:
        W2 = W3.reshape(C * R, K)
        out2 = out.reshape(C * R, K)
        for r0 in range(0, C * R, row_step):
            r1 = min(C * R, r0 + row_step)
            x = W2[r0:r1].float()
            if rotate:
                x = wht32(x)
            q = _quant_2p_exc0_rows(x)
            if gain != 1.0:
                q = q * gain
            out2[r0:r1] = q.to(out.dtype)
    elif R * K <= strip_elems:
        c_step = max(1, strip_elems // (R * K))
        for c0 in range(0, C, c_step):
            c1 = min(C, c0 + c_step)
            x_raw = W3[c0:c1].float()
            x = wht32(x_raw) if rotate else x_raw
            q = _quant_2p_exc0_rows(x.reshape(-1, K)).reshape(c1 - c0, R, K)
            w_norm = torch.sqrt((x_raw * x_raw).sum(dim=(1, 2), dtype=torch.float64))
            q_norm = torch.sqrt((q * q).sum(dim=(1, 2), dtype=torch.float64)).clamp_min(1e-300)
            scale = (w_norm / q_norm).to(torch.float32).view(-1, 1, 1)
            out[c0:c1] = (q * scale).to(out.dtype)
    else:
        for c in range(C):
            q_mat = torch.empty((R, K), dtype=torch.float32, device=W.device)
            w_sq = torch.zeros((), dtype=torch.float64, device=W.device)
            q_sq = torch.zeros((), dtype=torch.float64, device=W.device)
            for r0 in range(0, R, row_step):
                r1 = min(R, r0 + row_step)
                x_raw = W3[c, r0:r1].float()
                w_sq += (x_raw * x_raw).sum(dtype=torch.float64)
                x = wht32(x_raw) if rotate else x_raw
                q = _quant_2p_exc0_rows(x)
                q_sq += (q * q).sum(dtype=torch.float64)
                q_mat[r0:r1] = q
            scale = torch.sqrt(w_sq / q_sq.clamp_min(1e-300)).to(torch.float32)
            out[c] = (q_mat * scale).to(out.dtype)
    return out.reshape(shape)


def _quant_2p_exc0(W: torch.Tensor, rotate: bool, gain: float = 1.0, vm: bool = False,
                   _strip_elems: int = 4 << 20) -> torch.Tensor:
    """Vectorized 2-preset {1.0, 4.0}|{1.5, 6.0} exc0 quantizer over [..., out, in] in FP32 with bounded workspace."""
    if W.is_cuda and HAVE_TRITON and W.dtype in (torch.bfloat16, torch.float32):
        qp, bp, ub, vm_scale = pack_2p_exc0(W, rotate=rotate, _strip_elems=max(_strip_elems, 48 << 20))
        return decode_2p_exc0(qp, bp, ub, vm_scale if vm else gain, dtype=W.dtype)
    return _quant_2p_exc0_ref(W, rotate=rotate, gain=gain, vm=vm, _strip_elems=_strip_elems)


def quant_wht32_2p_exc0(W: torch.Tensor, gain: float = 1.0, vm: bool = False) -> torch.Tensor:
    """WHT-32 rotated 2-preset {1.0, 4.0}|{1.5, 6.0} k2_exc0 quantizer (0 exceptions per row).
    Returns quantized weights in the WHT-32 rotated basis, scaled by per-matrix ||W||_F / ||W_q_rot||_F if vm else gain."""
    return _quant_2p_exc0(W, rotate=True, gain=gain, vm=vm)


def quant_unrot_2p_exc0(W: torch.Tensor, gain: float = 1.0, vm: bool = False) -> torch.Tensor:
    """Unrotated 2-preset {1.0, 4.0}|{1.5, 6.0} k2_exc0 quantizer (0 exceptions per row; used for w2 in hybrid)."""
    return _quant_2p_exc0(W, rotate=False, gain=gain, vm=vm)
