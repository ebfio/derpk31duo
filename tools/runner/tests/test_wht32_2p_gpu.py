"""GPU parity and speed verification for Triton k2_exc0 pack/decode and StreamMoE wht32_cache."""
import os
import sys
import time

import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
RUNNER_DIR = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, RUNNER_DIR)

from k31.formats import (HAVE_TRITON, _quant_2p_exc0_ref, decode_2p_exc0, decode_mxfp4,  # noqa: E402
                         pack_2p_exc0, quant_unrot_2p_exc0, quant_wht32_2p_exc0, wht32)
from k31.policy import load_universes  # noqa: E402
from k31.stream import StreamMoE  # noqa: E402


def mxfp4_encode(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    out, cin = w.shape
    blk = w.float().view(out, cin // 32, 32)
    ex = torch.round(torch.log2(blk.abs().amax(-1).clamp_min(1e-30) / 6.0)).clamp(-126, 127)
    nrm = (blk / torch.pow(2.0, ex).unsqueeze(-1)).clamp(-6.0, 6.0)
    codes = torch.bucketize(nrm.abs(), torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device=w.device)) + nrm.signbit() * 8
    codes = codes.view(out, cin).to(torch.uint8)
    return (codes[:, ::2] | (codes[:, 1::2] << 4)).to(torch.uint8), (ex + 127).to(torch.uint8)


def test_gpu_exact_parity():
    assert torch.cuda.is_available(), "CUDA required"
    assert HAVE_TRITON, "Triton required"
    dev = torch.device("cuda")
    g = torch.Generator(device="cpu").manual_seed(42)

    # 1. Edge cases (zero row, all-zero matrix, constant row, extreme outlier, multi-scale, non-256 K=96)
    for K in (96, 128, 3584):
        R = 64 if K < 3584 else 384
        C = 4 if K < 3584 else 2
        W_cpu = torch.randn((C, R, K), generator=g, dtype=torch.float32) * 0.08
        W_cpu[0, 0] = 0.0                                                          # zero row
        W_cpu[0, 1] = 1.99                                                         # constant row
        W_cpu[0, 2, 0] = 25.0                                                      # extreme outlier
        W_cpu[0, 3:10] *= 16.0
        W_cpu[0, 10:18] *= 0.005
        if C > 2:
            W_cpu[2] = 0.0                                                         # all-zero matrix
        W_nat = torch.stack([decode_mxfp4(*mxfp4_encode(W_cpu[c]), dtype=torch.bfloat16) for c in range(C)]).to(dev)
        if C > 2:
            W_nat[2] = 0.0                                                         # keep exact all-zero matrix

        for rotate in (True, False):
            qp, bp, ub, vm_scale = pack_2p_exc0(W_nat, rotate=rotate)
            for gain, vm in ((1.0, False), (1.10, False), (1.20, False), (1.0, True)):
                got = decode_2p_exc0(qp, bp, ub, vm_scale if vm else gain, dtype=torch.bfloat16)
                ref = _quant_2p_exc0_ref(W_nat, rotate=rotate, gain=gain, vm=vm)
                diff = (got.float() - ref.float()).abs()
                max_err = float(diff.max().item())
                n_mismatch = int((got != ref).sum().item())
                assert n_mismatch == 0 and max_err == 0.0, (
                    f"K={K} rotate={rotate} gain={gain} vm={vm}: "
                    f"{n_mismatch}/{got.numel()} mismatches, max_err={max_err:.3e}"
                )
        # Also verify quant_wht32_2p_exc0 / quant_unrot_2p_exc0 wrappers match reference in FP32
        W_f32 = W_nat.float()
        for fn, rot in ((quant_wht32_2p_exc0, True), (quant_unrot_2p_exc0, False)):
            got32 = fn(W_f32, vm=True)
            ref32 = _quant_2p_exc0_ref(W_f32, rotate=rot, vm=True)
            max_err = float((got32 - ref32).abs().max().item())
            assert max_err == 0.0, f"FP32 K={K} rotate={rot} vm=True max_err={max_err:.3e}"
        print(f"PASS GPU exact 0.0 parity for shape ({C}, {R}, {K}) [rot/unrot x g10/g11/g12/vm + zero_row + zero_mat]")

    # 2. Realistic K3.1 expert shape [8, 3072, 3584] BF16 (88,080,384 elements)
    W_big = torch.stack([
        decode_mxfp4(*mxfp4_encode(torch.randn((3072, 3584), generator=g) * 0.05), dtype=torch.bfloat16)
        for _ in range(8)
    ]).to(dev)
    for rotate in (True, False):
        qp, bp, ub, vm_scale = pack_2p_exc0(W_big, rotate=rotate)
        x_rot = wht32(W_big.float()) if rotate else W_big.float()
        q_tr_f32 = decode_2p_exc0(qp, bp, ub, 1.0, dtype=torch.float32)
        q_ref_f32 = _quant_2p_exc0_ref(W_big.cpu(), rotate=rotate, gain=1.0, vm=False).float().to(dev)
        for gain, vm in ((1.0, False), (1.10, False), (1.20, False), (1.0, True)):
            got = decode_2p_exc0(qp, bp, ub, vm_scale if vm else gain, dtype=torch.bfloat16)
            ref = _quant_2p_exc0_ref(W_big.cpu(), rotate=rotate, gain=gain, vm=vm).to(dev)
            n_mismatch = int((got != ref).sum().item())
            pct_eq = 100.0 * (1.0 - n_mismatch / got.numel())
            if n_mismatch == 0:
                print(f"  K3.1 [8, 3072, 3584] rotate={str(rotate):5s} gain={gain:.2f} vm={str(vm):5s}: "
                      f"exact_bf16=100.000000% (0 diff / {got.numel()}), max_err=0.0")
            else:
                # Verify any diff is strictly a <1e-6 FP32 row-MSE tie on unscaled q where Triton achieves <= ref f64 MSE
                diff_rows = (got != ref).any(dim=2).nonzero()
                for c_i, r_i in diff_rows.tolist():
                    target = x_rot[c_i, r_i].double()
                    mse_got = float(((target - q_tr_f32[c_i, r_i].double()) ** 2).sum().item())
                    mse_ref = float(((target - q_ref_f32[c_i, r_i].double()) ** 2).sum().item())
                    rel_tie = abs(mse_got - mse_ref) / max(mse_ref, 1e-30)
                    assert rel_tie < 1e-6 and mse_got <= mse_ref * (1.0 + 1e-9), (
                        f"row ({c_i},{r_i}) non-tie diff: mse_got={mse_got:.12e} mse_ref={mse_ref:.12e}"
                    )
                print(f"  K3.1 [8, 3072, 3584] rotate={str(rotate):5s} gain={gain:.2f} vm={str(vm):5s}: "
                      f"exact_bf16={pct_eq:.6f}% ({n_mismatch} diff in {len(diff_rows)}/24576 tied rows; "
                      f"Triton <= ref f64 MSE on every tie!)")
                assert pct_eq > 99.999
    del W_big
    torch.cuda.empty_cache()

    # 3. Cross-device bit parity (pack GPU -> decode CPU == pack CPU -> decode GPU)
    W_x = torch.randn((2, 64, 128), generator=g, dtype=torch.bfloat16) * 0.1
    qp_g, bp_g, ub_g, vm_g = pack_2p_exc0(W_x.to(dev), rotate=True)
    qp_c, bp_c, ub_c, vm_c = pack_2p_exc0(W_x, rotate=True)
    assert torch.equal(qp_g.cpu(), qp_c)
    assert torch.equal(bp_g.cpu(), bp_c)
    assert torch.equal(ub_g.cpu(), ub_c)
    assert torch.allclose(vm_g.cpu(), vm_c, rtol=1e-6, atol=1e-7)
    d_gc = decode_2p_exc0(qp_g.cpu(), bp_g.cpu(), ub_g.cpu(), vm_g.cpu(), dtype=torch.bfloat16)
    d_cg = decode_2p_exc0(qp_c.to(dev), bp_c.to(dev), ub_c.to(dev), vm_c.to(dev), dtype=torch.bfloat16).cpu()
    assert torch.equal(d_gc, d_cg)
    print("PASS cross-device GPU<->CPU bit-identical pack/decode parity")


def test_stream_moe_gpu_cache_reuse():
    """Verify StreamMoE GPU wht32_cache builds each (matrix, rotate) ONCE across all 5 wht32 universes + multi-batch."""
    import k31.stream as k31_stream

    class _SituAndMul(nn.Module):
        def __init__(self, beta=1.0, linear_beta=None):
            super().__init__()
            self.beta = beta

        def forward(self, x):
            d = x.shape[-1] // 2
            g, u = x[..., :d].float(), x[..., d:].float()
            return (self.beta * torch.tanh(g / self.beta) * torch.sigmoid(g) * u).to(x.dtype)

    class _Cfg:
        num_experts = 16
        num_experts_per_token = 4
        routed_scaling_factor = 1.0
        moe_renormalize = True
        moe_router_activation_func = "sigmoid"
        num_expert_group = 1
        hidden_size = 128
        routed_expert_hidden_size = 128
        moe_intermediate_size = 256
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

    dev = torch.device("cuda")
    torch.manual_seed(7)
    moe = StreamMoE(_Cfg(), _Ref()).to(device=dev, dtype=torch.bfloat16).eval()
    moe.CHUNK = 8
    E, D, I = 16, 128, 256
    packed = {}
    for name, (r, c) in (("w1", (I, D)), ("w2", (D, I)), ("w3", (I, D))):
        ps, ss = [], []
        for _ in range(E):
            p, s = mxfp4_encode(torch.randn(r, c) * 0.15)
            ps.append(p)
            ss.append(s)
        packed[name] = (torch.stack(ps).pin_memory(), torch.stack(ss).pin_memory())

    us = load_universes(os.path.join(RUNNER_DIR, "universes", "hi2-wht32-kld.json"))
    x1 = torch.randn(2, 16, D, dtype=torch.bfloat16, device=dev)
    x2 = torch.randn(2, 16, D, dtype=torch.bfloat16, device=dev)
    calls = []
    orig_pack = k31_stream.pack_2p_exc0

    def _counting_pack(*args, **kwargs):
        calls.append(kwargs.get("rotate", True))
        return orig_pack(*args, **kwargs)

    k31_stream.pack_2p_exc0 = _counting_pack
    try:
        with torch.no_grad():
            for u in us:
                moe.packed, moe.universe, moe.layer = packed, u, 1
                y1, y2 = moe(x1), moe(x2)
                assert torch.isfinite(y1).all() and torch.isfinite(y2).all(), f"{u.name} non-finite"
                # Verify forward_host matches batched forward() identically
                x_all = torch.cat((x1, x2), dim=0).cpu()
                acc = torch.zeros_like(x_all)
                moe.forward_host(x_all, acc, dev, act_batch=2)
                ref_cat = torch.cat((y1, y2), dim=0).cpu()
                max_d = float((acc.float() - ref_cat.float()).abs().max().item())
                assert max_d <= 2e-2, f"{u.name} forward_host vs forward diff {max_d:.3e}"
    finally:
        k31_stream.pack_2p_exc0 = orig_pack

    # E=16, CHUNK=8 -> 2 chunks per matrix x 4 unique (m, rotate) keys = 8 pack calls total across 9 universes x 2 batches!
    assert set(packed["wht32_cache"].keys()) == {("w1", True), ("w2", True), ("w3", True), ("w2", False)}
    assert len(calls) == 4 * (E // moe.CHUNK), f"expected {4 * (E // moe.CHUNK)} pack calls, got {len(calls)}"
    print(f"PASS StreamMoE GPU wht32_cache: 9 universes x 2 batches built {len(packed['wht32_cache'])} cached matrices "
          f"({len(calls)} chunk packs, 100% cache reuse across g10/g11/g12/vm/hybrid)")


def bench_layer_speed():
    dev = torch.device("cuda")
    w1_c = torch.randn((16, 3072, 3584), dtype=torch.bfloat16, device=dev)
    w2_c = torch.randn((16, 3584, 3072), dtype=torch.bfloat16, device=dev)
    qp, bp, ub, vm = pack_2p_exc0(w1_c, rotate=True)
    _ = decode_2p_exc0(qp, bp, ub, vm, dtype=torch.bfloat16)
    qp2, bp2, ub2, vm2 = pack_2p_exc0(w2_c, rotate=True)
    _ = decode_2p_exc0(qp2, bp2, ub2, vm2, dtype=torch.bfloat16)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(dev)

    # Benchmark packing a 512-expert layer (3 matrices: w1, w3 [512,3072,3584], w2 [512,3584,3072])
    t0 = time.perf_counter()
    for _ in range(512 // 16):
        pack_2p_exc0(w1_c, rotate=True)
        pack_2p_exc0(w1_c, rotate=True)
        pack_2p_exc0(w2_c, rotate=True)
    torch.cuda.synchronize()
    dt_512 = time.perf_counter() - t0
    vram_gb = torch.cuda.max_memory_allocated(dev) / (2 ** 30)
    print(f"BENCH 512-expert 3-matrix pack_2p_exc0 (rotate=True): {dt_512:.3f} s (peak VRAM {vram_gb:.2f} GiB)")
    assert dt_512 < 5.0, f"512-expert layer pack too slow: {dt_512:.3f}s (>= 5s)"

    # Benchmark 896-expert 4-matrix (w1_rot, w3_rot, w2_rot, w2_unrot) + D2H copy to pinned CPU RAM
    q1_pin = torch.empty((16, 3072, 3584 // 4), dtype=torch.uint8).pin_memory()
    bp1_pin = torch.empty((16, 3072, 3584 // 32), dtype=torch.uint8).pin_memory()
    ub1_pin = torch.empty((16, 3072), dtype=torch.int16).pin_memory()
    q2_pin = torch.empty((16, 3584, 3072 // 4), dtype=torch.uint8).pin_memory()
    bp2_pin = torch.empty((16, 3584, 3072 // 32), dtype=torch.uint8).pin_memory()
    ub2_pin = torch.empty((16, 3584), dtype=torch.int16).pin_memory()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(896 // 16):
        for w_mat, rot, qp_d, bp_d, ub_d in (
            (w1_c, True, q1_pin, bp1_pin, ub1_pin),
            (w1_c, True, q1_pin, bp1_pin, ub1_pin),
            (w2_c, True, q2_pin, bp2_pin, ub2_pin),
            (w2_c, False, q2_pin, bp2_pin, ub2_pin),
        ):
            qp_i, bp_i, ub_i, _ = pack_2p_exc0(w_mat, rotate=rot)
            qp_d.copy_(qp_i)
            bp_d.copy_(bp_i)
            ub_d.copy_(ub_i)
    torch.cuda.synchronize()
    dt_896 = time.perf_counter() - t0
    print(f"BENCH 896-expert 4-matrix pack+D2H (K3.1 full wht32_cache): {dt_896:.3f} s")

    # Benchmark 896-expert 1-matrix H2D + decode
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(896 // 16):
        qg = q1_pin.to(dev, non_blocking=True)
        bpg = bp1_pin.to(dev, non_blocking=True)
        ubg = ub1_pin.to(dev, non_blocking=True)
        _ = decode_2p_exc0(qg, bpg, ubg, vm, dtype=torch.bfloat16)
    torch.cuda.synchronize()
    dt_dec = time.perf_counter() - t0
    print(f"BENCH 896-expert 1-matrix H2D+decode_2p_exc0: {dt_dec:.3f} s")


def main():
    test_gpu_exact_parity()
    test_stream_moe_gpu_cache_reuse()
    bench_layer_speed()
    print("ALL GPU PARITY & SPEED TESTS PASS")


if __name__ == "__main__":
    main()
