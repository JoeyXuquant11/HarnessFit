import os, sys, torch, torch_musa
sys.path.insert(0, "/datapool/xuyijie/harnessfit/opt_s5000/mp31_ops")
import hfit_mp31_ops as mp31
from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
from vllm.model_executor.layers.mamba.gdn_linear_attn import (
    fused_recurrent_gated_delta_rule_packed_decode,
    fused_sigmoid_gating_delta_rule_update,
)
from vllm.model_executor.layers.fla.ops.layernorm_guard import rmsnorm_fn

device = torch.device("musa:0")
dtype = torch.bfloat16
torch.manual_seed(42)
DO_BENCH = os.environ.get("MUSA_LAUNCH_BLOCKING", "0") != "1"

def bench(name, fn, warmup=30, iters=200):
    if not DO_BENCH:
        return 0.0
    for _ in range(warmup):
        fn()
    torch.musa.synchronize()
    s = torch.musa.Event(enable_timing=True)
    e = torch.musa.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.musa.synchronize()
    us = s.elapsed_time(e) * 1000.0 / iters
    print(f"  {name:48s}: {us:8.2f} us/call")
    return us

print(f"=== Running mode: blocking={not DO_BENCH} ===")

# 1. GemmaRMSNorm
for bs in [1, 16, 64]:
    x = torch.randn(bs, 4096, device=device, dtype=dtype)
    res = torch.randn(bs, 4096, device=device, dtype=dtype)
    w = torch.randn(4096, device=device, dtype=dtype) * 0.2
    def eager_gemma():
        xx = x + res
        xf = xx.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * (1.0 + w.float())).to(dtype), xx
    u_e = bench(f"eager GemmaRMSNorm+add bs={bs}", eager_gemma)
    u_m = bench(f"mp31  gemma_fused_add_rms_norm bs={bs}", lambda: mp31.gemma_fused_add_rms_norm(x, res, w, 1e-6))
    if DO_BENCH:
        print(f"    -> GemmaRMSNorm speedup bs={bs}: {u_e/u_m:.2f}x")

# 2. fused_qkv_qknorm_rope + mul_sigmoid
for bs in [1, 16, 64]:
    qkv = torch.randn(bs, 16*512 + 8*256, device=device, dtype=dtype)
    qw = torch.randn(256, device=device, dtype=dtype) * 0.2
    kw = torch.randn(256, device=device, dtype=dtype) * 0.2
    cs = torch.randn(4096, 64, device=device, dtype=dtype)
    pos = torch.randint(0, 4096, (bs,), device=device, dtype=torch.int64)
    bench(f"mp31  fused_qkv_qknorm_rope bs={bs}", lambda: mp31.fused_qkv_qknorm_rope(qkv, qw, kw, cs, pos, 1e-6, 16, 4, True))
    ao = torch.randn(bs, 4096, device=device, dtype=dtype)
    gt = torch.randn(bs, 4096, device=device, dtype=dtype)
    bench(f"mp31  mul_sigmoid_inplace bs={bs}", lambda: mp31.mul_sigmoid_inplace(ao, gt))

# 3. RMSNormGated
for bs in [1, 16, 64]:
    x = torch.randn(bs, 32, 128, device=device, dtype=dtype)
    z = torch.randn(bs, 32, 128, device=device, dtype=dtype)
    w = torch.randn(128, device=device, dtype=dtype)
    u_t = bench(f"triton rmsnorm_fn (gated) bs={bs}", lambda: rmsnorm_fn(x, w, None, z=z, eps=1e-6, norm_before_gate=True, activation="swish"))
    u_m = bench(f"mp31   rms_norm_gated_d128 bs={bs}", lambda: mp31.rms_norm_gated_d128(x, z, w, 1e-6))
    if DO_BENCH:
        print(f"    -> RMSNormGated speedup bs={bs}: {u_t/u_m:.2f}x")

# 4. GDN packed decode T=1 (check against FP64 exact reference too!)
ssm_ref = torch.randn(64, 32, 128, 128, device=device, dtype=torch.float32) * 0.1
A_log = torch.randn(32, device=device, dtype=torch.float32) * 0.5
dt_bias = torch.randn(32, device=device, dtype=dtype) * 0.5
for bs in [1, 16, 32]:
    mixed_qkv = torch.randn(bs, 8192, device=device, dtype=dtype)
    a = torch.randn(bs, 32, device=device, dtype=dtype)
    b = torch.randn(bs, 32, device=device, dtype=dtype)
    idx = torch.arange(bs, device=device, dtype=torch.int32)
    s1 = ssm_ref.clone(); s2 = ssm_ref.clone()
    o1 = torch.empty(bs, 1, 32, 128, device=device, dtype=dtype)
    o2 = torch.empty(bs, 1, 32, 128, device=device, dtype=dtype)
    fused_recurrent_gated_delta_rule_packed_decode(
        mixed_qkv=mixed_qkv, a=a, b=b, A_log=A_log, dt_bias=dt_bias,
        scale=128**-0.5, initial_state=s1, out=o1, ssm_state_indices=idx,
        use_qk_l2norm_in_kernel=True)
    mp31.gdn_packed_decode(mixed_qkv, a, b, A_log, dt_bias, o2, s2, idx, 128**-0.5, 16, 32)
    do = (o1.float() - o2.float()).abs().max().item()
    ds = (s1[:bs] - s2[:bs]).abs().max().item()
    if bs == 1:
        # Compare both against FP64 reference!
        q0 = mixed_qkv[0, :2048].cpu().view(16, 128).double().repeat_interleave(2, dim=0)
        k0 = mixed_qkv[0, 2048:4096].cpu().view(16, 128).double().repeat_interleave(2, dim=0)
        v0 = mixed_qkv[0, 4096:].cpu().view(32, 128).double()
        q0 = q0 / torch.sqrt((q0*q0).sum(-1, keepdim=True) + 1e-6) * (128**-0.5)
        k0 = k0 / torch.sqrt((k0*k0).sum(-1, keepdim=True) + 1e-6)
        xsp = a[0].cpu().double() + dt_bias.cpu().double()
        sp = torch.where(xsp <= 20.0, torch.log1p(torch.exp(xsp)), xsp)
        g = torch.exp(-torch.exp(A_log.cpu().double()) * sp).view(32, 1, 1)
        beta = torch.sigmoid(b[0].cpu().float()).to(dtype).double().view(32, 1)
        h = ssm_ref[0].cpu().double() * g
        vu = (v0 - (h * k0.unsqueeze(1)).sum(-1)) * beta
        h = h + vu.unsqueeze(-1) * k0.unsqueeze(1)
        print(f"  [GDN T=1 vs FP64] triton_state_err={(s1[0].cpu().double()-h).abs().max().item():.2e}  mp31_state_err={(s2[0].cpu().double()-h).abs().max().item():.2e}")
    print(f"  [GDN T=1 bs={bs:2d}] max_diff out={do:.2e} state={ds:.2e}")
    assert do <= 2e-2 and ds <= 5e-3
    u_t = bench(f"triton gdn_packed_decode bs={bs}", lambda: fused_recurrent_gated_delta_rule_packed_decode(
        mixed_qkv=mixed_qkv, a=a, b=b, A_log=A_log, dt_bias=dt_bias,
        scale=128**-0.5, initial_state=s1, out=o1, ssm_state_indices=idx,
        use_qk_l2norm_in_kernel=True))
    u_m = bench(f"mp31   gdn_packed_decode bs={bs}", lambda: mp31.gdn_packed_decode(
        mixed_qkv, a, b, A_log, dt_bias, o2, s2, idx, 128**-0.5, 16, 32))
    if DO_BENCH:
        bw_m = (bs * 2 * 32 * 128 * 128 * 4) / (u_m * 1e-6) / 1e12
        print(f"    -> GDN T=1 speedup bs={bs}: {u_t/u_m:.2f}x (mp31 eff HBM BW = {bw_m:.2f} TB/s)")

# 5. GDN varlen spec decode T=4
ssm_ref2 = torch.randn(128, 32, 128, 128, device=device, dtype=torch.float32) * 0.1
for bs in [1, 8, 16]:
    T = 4; N = bs * T
    q = torch.randn(1, N, 16, 128, device=device, dtype=dtype)
    k = torch.randn(1, N, 16, 128, device=device, dtype=dtype)
    v = torch.randn(1, N, 32, 128, device=device, dtype=dtype)
    a = torch.randn(N, 32, device=device, dtype=dtype)
    b = torch.randn(N, 32, device=device, dtype=dtype)
    cu = torch.arange(0, N + 1, T, device=device, dtype=torch.int32)
    idx2d = torch.arange(bs * T, device=device, dtype=torch.int32).view(bs, T)
    nacc = torch.randint(1, T + 1, (bs,), device=device, dtype=torch.int32)
    s1 = ssm_ref2.clone(); s2 = ssm_ref2.clone()
    o1, _ = fused_sigmoid_gating_delta_rule_update(
        A_log=A_log, a=a, b=b, dt_bias=dt_bias, q=q, k=k, v=v,
        initial_state=s1, inplace_final_state=True, cu_seqlens=cu,
        ssm_state_indices=idx2d, num_accepted_tokens=nacc, use_qk_l2norm_in_kernel=True)
    o2 = mp31.gdn_varlen_decode(q, k, v, a, b, A_log, dt_bias, s2, cu, idx2d, nacc, 128**-0.5)
    do = (o1.float() - o2.float()).abs().max().item()
    ds = (s1[:bs*T] - s2[:bs*T]).abs().max().item()
    print(f"  [GDN SPEC T=4 bs={bs:2d}] max_diff out={do:.2e} state={ds:.2e}")
    assert do <= 3e-2 and ds <= 5e-3
    u_t = bench(f"triton gdn_varlen SPEC T=4 bs={bs}", lambda: fused_sigmoid_gating_delta_rule_update(
        A_log=A_log, a=a, b=b, dt_bias=dt_bias, q=q, k=k, v=v,
        initial_state=s1, inplace_final_state=True, cu_seqlens=cu,
        ssm_state_indices=idx2d, num_accepted_tokens=nacc, use_qk_l2norm_in_kernel=True))
    u_m = bench(f"mp31   gdn_varlen SPEC T=4 bs={bs}", lambda: mp31.gdn_varlen_decode(
        q, k, v, a, b, A_log, dt_bias, s2, cu, idx2d, nacc, 128**-0.5))
    if DO_BENCH:
        print(f"    -> GDN SPEC T=4 speedup bs={bs}: {u_t/u_m:.2f}x")

# 6. causal_conv1d_update T=1 AND SPEC T=4
cs_t1 = torch.randn(64, 3, 8192, device=device, dtype=dtype).transpose(-1, -2)
cs_sp = torch.randn(64, 6, 8192, device=device, dtype=dtype).transpose(-1, -2)
cw = torch.randn(8192, 4, device=device, dtype=dtype)
for bs in [1, 16, 32]:
    x0 = torch.randn(bs, 8192, device=device, dtype=dtype)
    idx = torch.arange(bs, device=device, dtype=torch.int32)
    x1 = x0.clone(); cs1 = cs_t1.clone()
    x2 = x0.clone(); cs2 = cs_t1.clone()
    causal_conv1d_update(x1, cs1, cw, None, "silu", conv_state_indices=idx, validate_data=False)
    mp31.causal_conv1d_update_w4_t1(x2, cs2, cw, None, idx, -1)
    dx = (x1.float() - x2.float()).abs().max().item()
    dcs = (cs1[:bs].float() - cs2[:bs].float()).abs().max().item()
    print(f"  [CONV T=1 bs={bs:2d}] max_diff x={dx:.2e} state={dcs:.2e}")
    assert dx <= 3.2e-2 and dcs == 0.0
    u_t = bench(f"triton conv1d T=1 bs={bs}", lambda: causal_conv1d_update(x1, cs1, cw, None, "silu", conv_state_indices=idx, validate_data=False))
    u_m = bench(f"mp31   conv1d T=1 bs={bs}", lambda: mp31.causal_conv1d_update_w4_t1(x2, cs2, cw, None, idx, -1))
    if DO_BENCH:
        print(f"    -> CONV T=1 speedup bs={bs}: {u_t/u_m:.2f}x")

for bs in [1, 8, 16]:
    T = 4; N = bs * T
    x0 = torch.randn(N, 8192, device=device, dtype=dtype)
    idx = torch.arange(bs, device=device, dtype=torch.int32)
    cu = torch.arange(0, N + 1, T, device=device, dtype=torch.int32)
    nacc = torch.randint(1, T + 1, (bs,), device=device, dtype=torch.int32)
    x1 = x0.clone(); cs1 = cs_sp.clone()
    x2 = x0.clone(); cs2 = cs_sp.clone()
    causal_conv1d_update(x1, cs1, cw, None, "silu", conv_state_indices=idx, num_accepted_tokens=nacc, query_start_loc=cu, max_query_len=T, validate_data=False)
    mp31.causal_conv1d_update_w4_spec(x2, cs2, cw, None, idx, nacc, cu, -1)
    dx = (x1.float() - x2.float()).abs().max().item()
    dcs = (cs1[:bs].float() - cs2[:bs].float()).abs().max().item()
    print(f"  [CONV SPEC T=4 bs={bs:2d}] max_diff x={dx:.2e} state={dcs:.2e}")
    assert dx <= 3.2e-2 and dcs == 0.0
    u_t = bench(f"triton conv1d SPEC T=4 bs={bs}", lambda: causal_conv1d_update(x1, cs1, cw, None, "silu", conv_state_indices=idx, num_accepted_tokens=nacc, query_start_loc=cu, max_query_len=T, validate_data=False))
    u_m = bench(f"mp31   conv1d SPEC T=4 bs={bs}", lambda: mp31.causal_conv1d_update_w4_spec(x2, cs2, cw, None, idx, nacc, cu, -1))
    if DO_BENCH:
        print(f"    -> CONV SPEC T=4 speedup bs={bs}: {u_t/u_m:.2f}x")

print("\nALL ACCURACY & BENCHMARK CHECKS PASSED!")
