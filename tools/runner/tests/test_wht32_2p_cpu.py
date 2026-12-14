"""Fast CPU unit tests for wht32_2p, trick_vm, StreamMoE rotated activations, hi2-wht32-kld.json, and HTTP Shards."""
import http.server
import json
import os
import re
import socketserver
import sys
import tempfile
import threading
import urllib.error

import torch
import torch.nn as nn
from safetensors.torch import save_file

HERE = os.path.dirname(os.path.abspath(__file__))
RUNNER_DIR = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, RUNNER_DIR)

from k31.formats import (_quant_2p_exc0, _quant_2p_exc0_ref, decode_2p_exc0, decode_mxfp4, decode_planes,  # noqa: E402
                         mx_fake_quant, pack_2p_exc0, plane_table, plane_tables, quant_unrot_2p_exc0,
                         quant_wht32_2p_exc0, relative_mse, wht32)
from k31.policy import Universe, load_universes  # noqa: E402
from k31.stream import PREFIX, Shards, StreamMoE  # noqa: E402


def mxfp4_encode(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[out, in] float -> packed [out, in/2] uint8, scale [out, in/32] uint8."""
    out, cin = w.shape
    blk = w.float().view(out, cin // 32, 32)
    ex = torch.round(torch.log2(blk.abs().amax(-1).clamp_min(1e-30) / 6.0)).clamp(-126, 127)
    nrm = (blk / torch.pow(2.0, ex).unsqueeze(-1)).clamp(-6.0, 6.0)
    codes = torch.bucketize(nrm.abs(), torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])) + nrm.signbit() * 8
    codes = codes.view(out, cin).to(torch.uint8)
    return (codes[:, ::2] | (codes[:, 1::2] << 4)).to(torch.uint8), (ex + 127).to(torch.uint8)


class _SituAndMul(nn.Module):
    """Exact copy of Kimi K3.1 SituAndMul (beta * tanh(gate / beta) * sigmoid(gate) * up)."""

    def __init__(self, beta: float = 1.0, linear_beta=None):
        super().__init__()
        self.beta = beta
        self.linear_beta = linear_beta

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d = x.shape[-1] // 2
        gate = x[..., :d].float()
        up = x[..., d:].float()
        a = self.beta * torch.tanh(gate / self.beta) * torch.sigmoid(gate)
        if self.linear_beta is not None:
            up = self.linear_beta * torch.tanh(up / self.linear_beta)
        return (a * up).to(x.dtype)


def _verify_k2_exc0_legal(W_q: torch.Tensor) -> int:
    """Black-box check on quantized tensor [..., out, in]: every 32-block uses ONLY {1.0, 4.0} or {1.5, 6.0}
    scaled by 2^(e - 127) with at most 2 consecutive UE8M0 exponents {base, base+1} (base in 0..253) per row,
    0 exceptions! Returns total checked blocks."""
    rows = W_q.float().reshape(-1, W_q.shape[-1] // 32, 32)
    checked = 0
    for r in range(rows.shape[0]):
        row = rows[r]
        block_opts = []
        for b in range(row.shape[0]):
            mags = row[b].abs()
            # Every element must be positive and match one of {1, 4}*2^u or {1.5, 6}*2^u for some u in [-127, 127]
            mmin = float(mags.min().item())
            mmax = float(mags.max().item())
            assert mmin > 0.0, f"row {r} block {b}: zero magnitude forbidden in exc0 2-preset"
            valid_exps = set()
            # Candidate (u, preset): either mmin is the low level (1*2^u or 1.5*2^u) or mmin is the high level (4*2^u or 6*2^u)
            for p, lo_v, hi_v in ((0, 1.0, 4.0), (1, 1.5, 6.0)):
                for ref in (mmin / lo_v, mmin / hi_v, mmax / lo_v, mmax / hi_v):
                    if ref <= 0:
                        continue
                    u = int(round(torch.log2(torch.tensor(ref)).item()))
                    if not (-127 <= u <= 127):
                        continue
                    s = 2.0 ** u
                    lo, hi = lo_v * s, hi_v * s
                    ok_lo = (mags - lo).abs() <= max(1e-6 * lo, 1e-44)
                    ok_hi = (mags - hi).abs() <= max(1e-6 * hi, 1e-44)
                    if bool((ok_lo | ok_hi).all()):
                        valid_exps.add(u + 127)                                    # UE8M0 byte in [0, 254]
            assert valid_exps, f"row {r} block {b}: illegal magnitudes {mags.unique().tolist()}"
            block_opts.append(valid_exps)
            checked += 1
        # Must exist one UE8M0 base in [0, 253] covering every block in this row with {base, base+1}
        cand_bases = set()
        for opts in block_opts:
            for e in opts:
                if 0 <= e <= 253:
                    cand_bases.add(e)
                if 0 <= e - 1 <= 253:
                    cand_bases.add(e - 1)
        ok_row = any(all((base in opts or (base + 1) in opts) for opts in block_opts) for base in cand_bases)
        assert ok_row, f"row {r}: no single 2-consecutive UE8M0 window {{base, base+1}} covers all blocks: {block_opts}"
    return checked


def _brute_force_row_mse(x_row: torch.Tensor) -> float:
    """Independent exhaustive verifier over all plausible UE8M0 exponents for a single row [B, 32]."""
    y = x_row.abs()
    nz = y[y > 0]
    if nz.numel() == 0:
        return float(((y - 2.0 ** -127) ** 2).sum().item())
    u_lo = max(-127, int(torch.floor(torch.log2(nz.min())).item()) - 3)
    u_hi = min(127, int(torch.ceil(torch.log2(nz.max())).item()) + 2)
    us = list(range(u_lo, u_hi + 1))
    errs = []
    for u in us:
        s = 2.0 ** u
        e0 = ((y - torch.where(y < 2.5 * s, s, 4.0 * s)) ** 2).sum(-1)
        e1 = ((y - torch.where(y < 3.75 * s, 1.5 * s, 6.0 * s)) ** 2).sum(-1)
        errs.append(torch.minimum(e0, e1))
    E = torch.stack(errs, dim=1)                                                   # [B, U]
    return min(float(torch.minimum(E[:, k], E[:, k + 1]).sum().item()) for k in range(len(us) - 1))


def test_wht32_orthogonality():
    g = torch.Generator().manual_seed(0)
    for shape in ((64,), (17, 128), (3, 19, 96)):
        x = torch.randn(shape, generator=g, dtype=torch.float32)
        y = wht32(x)
        x2 = wht32(y)
        err = float((x2 - x).abs().max().item())
        assert err < 1e-5, f"wht32 involution failed for {shape}: max err {err}"
        norm_rel = abs(float(y.norm().item()) - float(x.norm().item())) / float(x.norm().item())
        assert norm_rel < 1e-5, f"wht32 norm failed for {shape}: rel {norm_rel}"
    # Inner product preservation on non-contiguous input
    a = torch.randn((16, 128), generator=g)[::2]
    b = torch.randn((24, 128), generator=g)[::3]
    ip_diff = float(((wht32(a) @ wht32(b).T) - (a @ b.T)).abs().max().item())
    assert ip_diff < 1e-4, f"wht32 inner product diff {ip_diff}"
    # Invalid last dim raises ValueError
    try:
        wht32(torch.randn(4, 30))
        raise AssertionError("expected ValueError for K % 32 != 0")
    except ValueError:
        pass
    print("PASS wht32 orthogonality & involution (<1e-5)")


def test_k2_exc0_legality_and_optimality():
    g = torch.Generator().manual_seed(1)
    # Mix normal, heavy-tailed, multi-scale, extreme-outlier, constant, and zero rows
    W = torch.randn((2, 24, 128), generator=g) * 0.08
    W[0, 0] = 0.0
    W[0, 1] = 1.99
    W[0, 2, 0] = 25.0                                                              # extreme outlier
    W[1, :8] *= 16.0
    W[1, 8:16] *= 0.005
    # Encode then decode as real native MXFP4 inputs
    W_nat = torch.stack([decode_mxfp4(*mxfp4_encode(W[c]), dtype=torch.float32) for c in range(W.shape[0])])

    Wq_rot = quant_wht32_2p_exc0(W_nat, gain=1.0, vm=False)
    Wq_unrot = quant_unrot_2p_exc0(W_nat, gain=1.0, vm=False)
    n_rot = _verify_k2_exc0_legal(Wq_rot)
    n_unrot = _verify_k2_exc0_legal(Wq_unrot)
    assert n_rot == 2 * 24 * 4 and n_unrot == 2 * 24 * 4

    # Exact MSE optimality against independent brute force
    Wr = wht32(W_nat)
    for c in range(Wr.shape[0]):
        for r in range(Wr.shape[1]):
            ref_mse = _brute_force_row_mse(Wr[c, r].view(-1, 32))
            got_mse = float(((Wr[c, r] - Wq_rot[c, r]) ** 2).sum().item())
            rel = abs(got_mse - ref_mse) / max(ref_mse, 1e-30)
            assert rel < 1e-5, f"row ({c},{r}) MSE mismatch: got {got_mse:.6e} vs brute {ref_mse:.6e}"

    # Fixed gain scaling
    Wq_g11 = quant_wht32_2p_exc0(W_nat, gain=1.10, vm=False)
    Wq_g12 = quant_wht32_2p_exc0(W_nat, gain=1.20, vm=False)
    assert torch.allclose(Wq_g11, Wq_rot * 1.10, rtol=1e-5, atol=1e-6)
    assert torch.allclose(Wq_g12, Wq_rot * 1.20, rtol=1e-5, atol=1e-6)

    # BF16 native input is bit-exact MXFP4 -> matches FP32 quantization closely
    Wq_bf16 = quant_wht32_2p_exc0(W_nat.to(torch.bfloat16), gain=1.0, vm=False)
    assert Wq_bf16.dtype == torch.bfloat16
    assert torch.allclose(Wq_bf16.float(), Wq_rot.to(torch.bfloat16).float(), rtol=1e-4, atol=1e-6)

    # pack_2p_exc0 + decode_2p_exc0 matches _quant_2p_exc0_ref bit-for-bit on CPU
    for rot in (True, False):
        qp, bp, ub, vms = pack_2p_exc0(W_nat, rotate=rot)
        for gain, vm in ((1.0, False), (1.10, False), (1.20, False), (1.0, True)):
            dec = decode_2p_exc0(qp, bp, ub, vms if vm else gain, dtype=torch.float32)
            ref = _quant_2p_exc0_ref(W_nat, rotate=rot, gain=gain, vm=vm)
            assert torch.equal(dec, ref), f"CPU pack/decode mismatch rot={rot} gain={gain} vm={vm}"
    print(f"PASS k2_exc0 legality ({n_rot} rot + {n_unrot} unrot blocks, 0 exceptions) & exact brute-force MSE optimality")


def test_wht32_beats_trick_and_vm_norms():
    g = torch.Generator().manual_seed(7)
    N_tok, D, I = 64, 128, 256
    # Synthetic K3.1-like weights with occasional channel outliers + heavy tail
    def make_w(out_f, in_f):
        w = torch.randn((out_f, in_f), generator=g) * (in_f ** -0.5)
        w[:, ::32] *= 3.5                                                          # structured outlier channels
        p, s = mxfp4_encode(w)
        return p, s, decode_mxfp4(p, s, dtype=torch.float32)

    p1, s1, w1 = make_w(I, D)
    p3, s3, w3 = make_w(I, D)
    p2, s2, w2 = make_w(D, I)
    act = _SituAndMul(beta=1.0)
    h = torch.randn((N_tok, D), generator=g) * 0.8

    # Official W4A8 reference
    hq = mx_fake_quant(h, "mxfp8")
    z_ref = act(torch.cat((hq @ w1.T, hq @ w3.T), dim=-1))
    y_ref = mx_fake_quant(z_ref, "mxfp8") @ w2.T

    # hi2-trick baseline (depth=2, recon="trick")
    w1_t2 = decode_planes(p1, s1, depth=2, recon="trick", dtype=torch.float32)
    w3_t2 = decode_planes(p3, s3, depth=2, recon="trick", dtype=torch.float32)
    w2_t2 = decode_planes(p2, s2, depth=2, recon="trick", dtype=torch.float32)
    z_t2 = act(torch.cat((hq @ w1_t2.T, hq @ w3_t2.T), dim=-1))
    y_t2 = mx_fake_quant(z_t2, "mxfp8") @ w2_t2.T

    # wht32_2p (gain=1.0, rotated activations + MXFP8)
    w1_r = quant_wht32_2p_exc0(w1, gain=1.0, vm=False)
    w3_r = quant_wht32_2p_exc0(w3, gain=1.0, vm=False)
    w2_r = quant_wht32_2p_exc0(w2, gain=1.0, vm=False)
    hq_rot = mx_fake_quant(wht32(h), "mxfp8")
    z_r = act(torch.cat((hq_rot @ w1_r.T, hq_rot @ w3_r.T), dim=-1))
    y_r = mx_fake_quant(wht32(z_r), "mxfp8") @ w2_r.T

    mse_t2 = relative_mse(w1_t2, w1)
    mse_r = relative_mse(wht32(w1_r), w1)
    err_t2 = float((y_t2 - y_ref).norm().item() / y_ref.norm().item())
    err_r = float((y_r - y_ref).norm().item() / y_ref.norm().item())
    assert mse_r < mse_t2, f"wht32_2p weight MSE ({mse_r:.4f}) should beat hi2-trick ({mse_t2:.4f})"
    assert err_r < err_t2, f"wht32_2p SiTU matmul err ({err_r:.4f}) should beat hi2-trick ({err_t2:.4f})"

    # wht32_2p_vm exact per-matrix norm match: ||W_q|| / ||W|| == 1.000 (both small & large strip branches)
    W_stack = torch.stack((w1, w3), dim=0)
    W_vm = quant_wht32_2p_exc0(W_stack, vm=True)
    W_vm_striped = _quant_2p_exc0(W_stack, rotate=True, vm=True, _strip_elems=4096)
    assert torch.allclose(W_vm, W_vm_striped, rtol=1e-6, atol=1e-7)
    for idx in range(W_stack.shape[0]):
        ratio = float(W_vm[idx].double().norm().item() / W_stack[idx].double().norm().item())
        assert abs(ratio - 1.0) < 1e-6, f"wht32_2p_vm norm ratio {ratio:.8f} != 1.000"

    # depth-3 trick norm shrinkage vs trick_vm exact norm restoration
    w1_t3 = decode_planes(p1, s1, depth=3, recon="trick", dtype=torch.float32)
    w1_t3_vm = decode_planes(p1, s1, depth=3, recon="trick_vm", dtype=torch.float32)
    ratio_t3 = float(w1_t3.double().norm().item() / w1.double().norm().item())
    ratio_t3_vm = float(w1_t3_vm.double().norm().item() / w1.double().norm().item())
    assert ratio_t3 < 0.92, f"expected depth-3 trick norm shrinkage (<0.92), got {ratio_t3:.4f}"
    assert abs(ratio_t3_vm - 1.0) < 1e-6, f"trick_vm norm ratio {ratio_t3_vm:.8f} != 1.000"
    # plane_tables matches plane_table for trick_vm
    t_single = plane_table(torch.stack((p1 & 15, p1 >> 4), dim=-1).flatten(-2), s1, 3, "trick_vm").float()
    t_stack = plane_tables(p1.unsqueeze(0), s1.unsqueeze(0), 3, "trick_vm")[0]
    assert torch.allclose(t_single, t_stack, rtol=1e-5, atol=1e-6)
    print(f"PASS wht32_2p beats hi2-trick (weight MSE {mse_r:.4f} < {mse_t2:.4f}, SiTU rel L2 {err_r:.4f} < {err_t2:.4f}); "
          f"wht32_2p_vm ratio=1.0000; depth-3 trick ratio {ratio_t3:.4f} -> trick_vm {ratio_t3_vm:.6f}")


def test_stream_moe_and_universes_json():
    univ_path = os.path.join(RUNNER_DIR, "universes", "hi2-wht32-kld.json")
    us = load_universes(univ_path)
    want_names = [
        "official-w4a8", "p2-trick", "p2-wht32-g10", "p2-wht32-g11", "p2-wht32-g12",
        "p2-wht32-vm", "p2-wht32-hybrid", "p3-trick", "p3-trick-vm",
    ]
    assert [u.name for u in us] == want_names, [u.name for u in us]
    assert us[0].reference and not any(u.reference for u in us[1:])

    # Minimal mock ref & config to exercise StreamMoE.forward end-to-end across all 9 universes + WDEFER
    class _Cfg:
        num_experts = 8
        num_experts_per_token = 4
        routed_scaling_factor = 1.0
        moe_renormalize = True
        moe_router_activation_func = "sigmoid"
        num_expert_group = 1
        hidden_size = 64
        routed_expert_hidden_size = 64
        moe_intermediate_size = 64
        num_shared_experts = 1
        latent_moe_use_norm = True
        rms_norm_eps = 1e-5

    class _Gate(nn.Module):
        def __init__(self, c):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(c.num_experts, c.hidden_size) * 0.1)
            self.e_score_correction_bias = nn.Parameter(torch.zeros(c.num_experts))

    class _MLP(nn.Module):
        def __init__(self, config, intermediate_size):
            super().__init__()
            self.proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

        def forward(self, x):
            return self.proj(x) * 0.0

    class _RMSNorm(nn.Module):
        def __init__(self, d, eps=1e-5):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(d))
            self.eps = eps

        def forward(self, x):
            xf = x.float()
            return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight.float()).to(x.dtype)

    class _Ref:
        KimiMoEGate = _Gate
        KimiMLP = _MLP
        KimiRMSNorm = _RMSNorm
        SituAndMul = _SituAndMul

        @staticmethod
        def _get_situ_activation_params(cfg):
            return 1.0, None

    torch.manual_seed(11)
    moe = StreamMoE(_Cfg(), _Ref()).eval()
    moe.CHUNK = 3                                                                  # exercise multi-chunk + tail chunk
    E, D, I = 8, 64, 64
    packed = {}
    raw_w = {}
    for name, (r, c) in (("w1", (I, D)), ("w2", (D, I)), ("w3", (I, D))):
        ps, ss, ws = [], [], []
        for _ in range(E):
            p, s = mxfp4_encode(torch.randn(r, c) * 0.15)
            ps.append(p)
            ss.append(s)
            ws.append(decode_mxfp4(p, s, dtype=torch.float32))
        packed[name] = (torch.stack(ps), torch.stack(ss))
        raw_w[name] = torch.stack(ws)

    x = torch.randn(2, 6, D, dtype=torch.float32)
    outs = {}
    with torch.no_grad():
        for u in us:
            moe.packed, moe.universe, moe.layer = packed, u, 1
            outs[u.name] = moe(x)
            assert torch.isfinite(outs[u.name]).all(), f"{u.name}: non-finite output"

        # Check exact hardware-faithful equivalence against direct formula for wht32_2p and wht32_2p_hybrid
        h = moe.routed_expert_down_proj(x.reshape(-1, D))
        ids, rw = moe.route(x.reshape(-1, D))
        hq_rot = mx_fake_quant(wht32(h), "mxfp8")
        w1_r = quant_wht32_2p_exc0(raw_w["w1"], gain=1.0, vm=False)
        w3_r = quant_wht32_2p_exc0(raw_w["w3"], gain=1.0, vm=False)
        w2_r = quant_wht32_2p_exc0(raw_w["w2"], gain=1.0, vm=False)
        w2_u = quant_unrot_2p_exc0(raw_w["w2"], gain=1.0, vm=False)
        y_full = torch.zeros_like(h)
        y_hyb = torch.zeros_like(h)
        for t_i in range(h.shape[0]):
            for k_i in range(ids.shape[1]):
                e = int(ids[t_i, k_i].item())
                wt = float(rw[t_i, k_i].item())
                z = moe.act(torch.cat((hq_rot[t_i:t_i + 1] @ w1_r[e].T, hq_rot[t_i:t_i + 1] @ w3_r[e].T), dim=-1))
                y_full[t_i] += wt * (mx_fake_quant(wht32(z), "mxfp8") @ w2_r[e].T).squeeze(0)
                y_hyb[t_i] += wt * (mx_fake_quant(z, "mxfp8") @ w2_u[e].T).squeeze(0)
        want_full = moe.routed_expert_up_proj(moe.routed_expert_norm(y_full)).view(x.shape)
        want_hyb = moe.routed_expert_up_proj(moe.routed_expert_norm(y_hyb)).view(x.shape)
        assert torch.allclose(outs["p2-wht32-g10"], want_full, rtol=1e-4, atol=1e-4)
        assert torch.allclose(outs["p2-wht32-hybrid"], want_hyb, rtol=1e-4, atol=1e-4)
        # Also verify exact (<1e-5) equivalence with BF16 activations (no FP8 tie-flip noise)
        u_bf = Universe(name="wht32-bf16", experts="planes", depth=2, recon="wht32_2p", act="bf16")
        moe.packed, moe.universe, moe.layer = packed, u_bf, 1
        out_bf = moe(x)
        h_rot = wht32(h)
        y_bf = torch.zeros_like(h)
        for t_i in range(h.shape[0]):
            for k_i in range(ids.shape[1]):
                e = int(ids[t_i, k_i].item())
                wt = float(rw[t_i, k_i].item())
                z = moe.act(torch.cat((h_rot[t_i:t_i + 1] @ w1_r[e].T, h_rot[t_i:t_i + 1] @ w3_r[e].T), dim=-1))
                y_bf[t_i] += wt * (wht32(z) @ w2_r[e].T).squeeze(0)
        want_bf = moe.routed_expert_up_proj(moe.routed_expert_norm(y_bf)).view(x.shape)
        assert torch.allclose(out_bf, want_bf, rtol=1e-5, atol=1e-5)
        assert not torch.allclose(outs["p2-wht32-g10"], outs["p2-wht32-hybrid"])
        assert not torch.allclose(outs["p2-wht32-g10"], outs["p2-wht32-g11"])
        assert not torch.allclose(outs["p2-wht32-g10"], outs["p2-wht32-vm"])
        assert not torch.allclose(outs["p3-trick"], outs["p3-trick-vm"])

        # Also test WDEFER with wht32_2p (mixed native + rotated planes in same chunk)
        u_wd = Universe(name="wd-wht32", experts="hotcut", hot=2, strong=2, depth=2, recon="wht32_2p",
                        act="mxfp8", strong_mode="wdefer", miss="wdefer", halflife=4.0)
        moe.packed, moe.universe, moe.layer = packed, u_wd, 1
        y_wd = moe(x)
        assert torch.isfinite(y_wd).all() and moe.deferred is not None and torch.isfinite(moe.deferred).all()

        # Also test BF16 execution across all 9 universes (matches real GPU bf16 pass)
        moe_bf = moe.to(torch.bfloat16)
        x_bf = x.to(torch.bfloat16)
        for u in us:
            moe_bf.packed, moe_bf.universe, moe_bf.layer = packed, u, 1
            y_bf_u = moe_bf(x_bf)
            assert y_bf_u.dtype == torch.bfloat16 and torch.isfinite(y_bf_u).all(), f"{u.name} bf16 failed"
    print(f"PASS hi2-wht32-kld.json ({len(us)} universes) & StreamMoE hardware-faithful rotated MXFP8 execution")


def test_shards_http_range_bit_identical():
    work = tempfile.mkdtemp(prefix="k31-http-test-")
    g = torch.Generator().manual_seed(99)
    shard1 = {
        PREFIX + "layers.0.attn.q.weight": torch.randn((32, 64), generator=g, dtype=torch.bfloat16),
        PREFIX + "layers.0.attn.A_log": torch.randn((16,), generator=g, dtype=torch.float32),
        PREFIX + "layers.0.block_sparse_moe.experts.0.w1.weight_packed": torch.randint(0, 256, (17, 32), generator=g, dtype=torch.uint8),
        PREFIX + "layers.0.block_sparse_moe.experts.0.w1.weight_scale": torch.randint(100, 140, (17, 2), generator=g, dtype=torch.uint8),
        PREFIX + "layers.0.attn.unaligned_bf16": torch.randn((19, 37), generator=g, dtype=torch.bfloat16),
    }
    shard2 = {
        PREFIX + "layers.1.mlp.w.weight": torch.randn((48, 96), generator=g, dtype=torch.bfloat16),
        PREFIX + "layers.1.norm.weight": torch.randn((48,), generator=g, dtype=torch.float32),
    }
    save_file(shard1, os.path.join(work, "model-00001-of-00002.safetensors"))
    save_file(shard2, os.path.join(work, "model-00002-of-00002.safetensors"))
    wmap = {k: "model-00001-of-00002.safetensors" for k in shard1}
    wmap.update({k: "model-00002-of-00002.safetensors" for k in shard2})
    with open(os.path.join(work, "model.safetensors.index.json"), "w") as fh:
        json.dump({"weight_map": wmap}, fh)
    cfg_payload = {"text_config": {"hidden_size": 64, "num_hidden_layers": 2, "num_experts": 1}}
    with open(os.path.join(work, "config.json"), "w") as fh:
        json.dump(cfg_payload, fh)

    token = "test-k31-bearer-token-42"
    state = {"ranges": [], "injected_503": False}

    class _RangeHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_GET(self):
            if self.headers.get("Authorization") != f"Bearer {token}":
                self.send_response(401)
                self.end_headers()
                return
            rel = self.path.lstrip("/")
            full = os.path.join(work, rel)
            if not os.path.isfile(full):
                self.send_response(404)
                self.end_headers()
                return
            data = open(full, "rb").read()
            rng = self.headers.get("Range")
            if rng:
                # Inject one transient 503 to test retry recovery
                if not state["injected_503"] and rel.endswith(".safetensors") and rng != "bytes=0-7":
                    state["injected_503"] = True
                    self.send_response(503)
                    self.end_headers()
                    return
                m = re.match(r"^bytes=(\d+)-(\d+)$", rng)
                assert m, f"bad Range header: {rng}"
                a, b = int(m.group(1)), int(m.group(2))
                state["ranges"].append((rel, a, b))
                chunk = data[a:b + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {a}-{b}/{len(data)}")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)
            else:
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

    class _ThreadedServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True

    srv = _ThreadedServer(("127.0.0.1", 0), _RangeHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    old_tok = os.environ.get("K31_HTTP_TOKEN")
    try:
        url = f"http://127.0.0.1:{port}"
        # Wrong/missing token must fail fast with 401
        os.environ["K31_HTTP_TOKEN"] = "wrong-token"
        try:
            Shards(url)
            raise AssertionError("expected 401 HTTPError with wrong token")
        except urllib.error.HTTPError as ex:
            assert ex.code == 401, ex.code

        os.environ["K31_HTTP_TOKEN"] = token
        local = Shards(work)
        remote = Shards(url)
        assert remote.load_json("config.json") == local.load_json("config.json") == cfg_payload
        assert remote.by_layer == local.by_layer

        all_names = list(wmap.keys())
        t_local = local.read(all_names, workers=2, piece=1024, gap=64)
        t_remote = remote.read(all_names, workers=2, piece=1024, gap=64)
        assert set(t_remote.keys()) == set(t_local.keys())
        for name in all_names:
            tl, tr = t_local[name], t_remote[name]
            assert tl.dtype == tr.dtype and tl.shape == tr.shape, f"{name}: meta mismatch"
            assert torch.equal(tl, tr), f"{name}: HTTP tensor not bit-identical to local"
        assert state["injected_503"], "transient 503 retry path was not exercised"
        assert any(a == 0 and b == 7 for _, a, b in state["ranges"]), "expected bytes=0-7 header probe"
    finally:
        if old_tok is None:
            os.environ.pop("K31_HTTP_TOKEN", None)
        else:
            os.environ["K31_HTTP_TOKEN"] = old_tok
        srv.shutdown()
        srv.server_close()
    print(f"PASS Shards HTTP Range streaming bit-identical to local ({len(all_names)} tensors, "
          f"{len(state['ranges'])} Range GETs, 503 retry + Bearer auth verified)")


def main():
    test_wht32_orthogonality()
    test_k2_exc0_legality_and_optimality()
    test_wht32_beats_trick_and_vm_norms()
    test_stream_moe_and_universes_json()
    test_shards_http_range_bit_identical()
    print("ALL TESTS PASS")


if __name__ == "__main__":
    main()
