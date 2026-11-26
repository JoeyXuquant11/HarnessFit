import sys, torch, torch.nn.functional as F, torch_musa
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

def bench(name, fn, warmup=20, iters=100):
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

print("=== TEST 1: GemmaRMSNorm (no residual & fused_add, D=4096 & D=256) ===")
for bs, D in [(1, 4096), (16, 4096), (64, 4096), (16, 256)]:
    x = torch.randn(bs, D, device=device, dtype=dtype)
    res = torch.randn(bs, D, device=device, dtype=dtype)
    w = torch.randn(D, device=device, dtype=dtype) * 0.2
    eps = 1e-6

    # no residual
    xf = x.float()
    ref_nores = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + w.float())).to(dtype)
    out_nores = mp31.gemma_rms_norm(x, w, eps)
    d1 = (ref_nores.float() - out_nores.float()).abs().max().item()

    # with residual
    ref_r = x + res
    rf = ref_r.float()
    ref_out = (rf * torch.rsqrt(rf.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + w.float())).to(dtype)
    res_c = res.clone()
    out_add, res_out = mp31.gemma_fused_add_rms_norm(x, res_c, w, eps)
    d2 = (ref_out.float() - out_add.float()).abs().max().item()
    d3 = (ref_r.float() - res_out.float()).abs().max().item()
    print(f"  [bs={bs:2d}, D={D:4d}] max_diff nores={d1:.2e} add_out={d2:.2e} res={d3:.2e}")
    assert d1 <= 1.6e-2 and d2 <= 1.6e-2 and d3 == 0.0, f"FAIL: {d1}, {d2}, {d3}"
    if D == 4096:
        bench(f"mp31.gemma_fused_add_rms_norm bs={bs}", lambda: mp31.gemma_fused_add_rms_norm(x, res.clone(), w, eps))

print("\n=== TEST 2: fused_qkv_qknorm_rope (H=16, HKV=4, D=256, rot=64, has_gate=True) ===")
for bs in [1, 16, 64]:
    H, HKV, D = 16, 4, 256
    qkv = torch.randn(bs, H*2*D + 2*HKV*D, device=device, dtype=dtype)
    qw = torch.randn(D, device=device, dtype=dtype) * 0.2
    kw = torch.randn(D, device=device, dtype=dtype) * 0.2
    cos_sin = torch.randn(4096, 64, device=device, dtype=dtype)
    pos = torch.randint(0, 4096, (bs,), device=device, dtype=torch.int64)
    eps = 1e-6

    # reference
    q_gate, k, v = qkv.split([H*2*D, HKV*D, HKV*D], dim=-1)
    q, gate = torch.chunk(q_gate.view(bs, H, 2*D), 2, dim=-1)
    q = q.reshape(bs, H, D); gate = gate.reshape(bs, H*D)
    k = k.reshape(bs, HKV, D)
    def gnorm(t, w):
        tf = t.float()
        return (tf * torch.rsqrt(tf.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + w.float())).to(dtype)
    qn = gnorm(q, qw); kn = gnorm(k, kw)
    cs = cos_sin[pos]
    c, s = cs.chunk(2, dim=-1)
    c = c.unsqueeze(1).float(); s = s.unsqueeze(1).float()
    def apply_r(t):
        r1 = t[..., :32].float(); r2 = t[..., 32:64].float()
        o1 = (r1 * c - r2 * s).to(dtype)
        o2 = (r2 * c + r1 * s).to(dtype)
        return torch.cat([o1, o2, t[..., 64:]], dim=-1).reshape(bs, -1)
    ref_q, ref_k, ref_v, ref_g = apply_r(qn), apply_r(kn), v.contiguous(), gate.contiguous()

    oq, ok, ov, og = mp31.fused_qkv_qknorm_rope(qkv, qw, kw, cos_sin, pos, eps, H, HKV, True)
    dq = (ref_q.float() - oq.float()).abs().max().item()
    dk = (ref_k.float() - ok.float()).abs().max().item()
    dv = (ref_v.float() - ov.float()).abs().max().item()
    dg = (ref_g.float() - og.float()).abs().max().item()
    print(f"  [bs={bs:2d}] max_diff q={dq:.2e} k={dk:.2e} v={dv:.2e} gate={dg:.2e}")
    assert dq <= 3.2e-2 and dk <= 3.2e-2 and dv == 0.0 and dg == 0.0
    bench(f"mp31.fused_qkv_qknorm_rope bs={bs}", lambda: mp31.fused_qkv_qknorm_rope(qkv, qw, kw, cos_sin, pos, eps, H, HKV, True))

print("\n=== TEST 3: mul_sigmoid_inplace ===")
x = torch.randn(16, 4096, device=device, dtype=dtype)
g = torch.randn(16, 4096, device=device, dtype=dtype)
ref = x * torch.sigmoid(g)
xc = x.clone()
mp31.mul_sigmoid_inplace(xc, g)
print(f"  max_diff = {(ref.float() - xc.float()).abs().max().item():.2e}")
assert (ref.float() - xc.float()).abs().max().item() <= 1.6e-2

print("\n=== TEST 4: rms_norm_gated_d128 ===")
for bs in [1, 16, 64]:
    x = torch.randn(bs, 32, 128, device=device, dtype=dtype)
    z = torch.randn(bs, 32, 128, device=device, dtype=dtype)
    w = torch.randn(128, device=device, dtype=dtype)
    ref = rmsnorm_fn(x, w, None, z=z, eps=1e-6, norm_before_gate=True, activation="swish")
    out = mp31.rms_norm_gated_d128(x, z, w, 1e-6)
    diff = (ref.float() - out.float()).abs().max().item()
    print(f"  [bs={bs:2d}] max_diff = {diff:.2e}")
    assert diff <= 3.2e-2
    bench(f"mp31.rms_norm_gated_d128 bs={bs}", lambda: mp31.rms_norm_gated_d128(x, z, w, 1e-6))

print("\n=== TEST 5: GDN packed decode (T=1) vs Triton ===")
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
    print(f"  [T=1 bs={bs:2d}] max_diff out={do:.2e} state={ds:.2e}")
    assert do <= 2e-2 and ds <= 1e-4, f"FAIL GDN T=1: {do}, {ds}"
    us_tri = bench(f"triton gdn_packed_decode bs={bs}", lambda: fused_recurrent_gated_delta_rule_packed_decode(
        mixed_qkv=mixed_qkv, a=a, b=b, A_log=A_log, dt_bias=dt_bias,
        scale=128**-0.5, initial_state=s1, out=o1, ssm_state_indices=idx,
        use_qk_l2norm_in_kernel=True))
    us_mp31 = bench(f"mp31   gdn_packed_decode bs={bs}", lambda: mp31.gdn_packed_decode(
        mixed_qkv, a, b, A_log, dt_bias, o2, s2, idx, 128**-0.5, 16, 32))
    print(f"  --> SPEEDUP bs={bs}: {us_tri / us_mp31:.2f}x ({us_tri:.1f} us -> {us_mp31:.1f} us)")

print("\n=== TEST 6: GDN varlen spec decode (T=4) vs Triton ===")
ssm_ref2 = torch.randn(128, 32, 128, 128, device=device, dtype=torch.float32) * 0.1
for bs in [1, 8, 16]:
    T = 4
    N = bs * T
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
    print(f"  [SPEC T=4 bs={bs:2d}] max_diff out={do:.2e} state={ds:.2e}")
    assert do <= 3e-2 and ds <= 1e-3, f"FAIL GDN SPEC: {do}, {ds}"
    us_tri = bench(f"triton gdn_varlen SPEC T=4 bs={bs}", lambda: fused_sigmoid_gating_delta_rule_update(
        A_log=A_log, a=a, b=b, dt_bias=dt_bias, q=q, k=k, v=v,
        initial_state=s1, inplace_final_state=True, cu_seqlens=cu,
        ssm_state_indices=idx2d, num_accepted_tokens=nacc, use_qk_l2norm_in_kernel=True))
    us_mp31 = bench(f"mp31   gdn_varlen SPEC T=4 bs={bs}", lambda: mp31.gdn_varlen_decode(
        q, k, v, a, b, A_log, dt_bias, s2, cu, idx2d, nacc, 128**-0.5))
    print(f"  --> SPEEDUP SPEC bs={bs}: {us_tri / us_mp31:.2f}x ({us_tri:.1f} us -> {us_mp31:.1f} us)")

print("\n=== TEST 7: causal_conv1d_update (T=1) vs Triton ===")
cs_base = torch.randn(64, 3, 8192, device=device, dtype=dtype).transpose(-1, -2) # [64, 8192, 3], dim contiguous!
cw = torch.randn(8192, 4, device=device, dtype=dtype)
for bs in [1, 16, 32]:
    x0 = torch.randn(bs, 8192, device=device, dtype=dtype)
    idx = torch.arange(bs, device=device, dtype=torch.int32)
    x1 = x0.clone(); cs1 = cs_base.clone()
    x2 = x0.clone(); cs2 = cs_base.clone()
    causal_conv1d_update(x1, cs1, cw, None, "silu", conv_state_indices=idx, validate_data=False)
    mp31.causal_conv1d_update_w4_t1(x2, cs2, cw, None, idx, -1)
    dx = (x1.float() - x2.float()).abs().max().item()
    dcs = (cs1[:bs].float() - cs2[:bs].float()).abs().max().item()
    print(f"  [CONV T=1 bs={bs:2d}] max_diff x={dx:.2e} state={dcs:.2e}")
    assert dx <= 3.2e-2 and dcs == 0.0, f"FAIL CONV T=1: {dx}, {dcs}"
    us_tri = bench(f"triton conv1d_update T=1 bs={bs}", lambda: causal_conv1d_update(x1.clone(), cs1, cw, None, "silu", conv_state_indices=idx, validate_data=False))
    us_mp31 = bench(f"mp31   conv1d_update T=1 bs={bs}", lambda: mp31.causal_conv1d_update_w4_t1(x2.clone(), cs2, cw, None, idx, -1))
    print(f"  --> SPEEDUP CONV bs={bs}: {us_tri / us_mp31:.2f}x")

print("\nALL 7 MP31 PURE MUSA C++ KERNEL TESTS PASSED!!")
