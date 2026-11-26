#include <musa_runtime.h>
#include <musa_bf16.h>
#include <stdint.h>
#include <math.h>

static __device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, offset);
    }
    return val;
}

static __device__ __forceinline__ float bf16_to_f(__mt_bfloat16 x) { return __bfloat162float(x); }
static __device__ __forceinline__ __mt_bfloat16 f_to_bf16(float x) { return __float2bfloat16_rn(x); }
static __device__ __forceinline__ float silu_f(float x) { return x / (1.0f + expf(-x)); }

// 1. GemmaRMSNorm (no residual & fused_add_residual)
template <int BLOCK_SIZE, bool WITH_RESIDUAL>
__global__ void gemma_rms_norm_bf16_kernel(
    __mt_bfloat16* __restrict__ out,
    const __mt_bfloat16* __restrict__ x,
    __mt_bfloat16* __restrict__ residual,
    const __mt_bfloat16* __restrict__ weight,
    float eps, int num_rows, int hidden_size
) {
    int row = blockIdx.x;
    if (row >= num_rows) return;
    int tid = threadIdx.x;
    const int vec_elems = hidden_size >> 3;
    const uint4* x_row = reinterpret_cast<const uint4*>(x + (int64_t)row * hidden_size);
    uint4* res_row = WITH_RESIDUAL ? reinterpret_cast<uint4*>(residual + (int64_t)row * hidden_size) : nullptr;
    uint4* out_row = reinterpret_cast<uint4*>(out + (int64_t)row * hidden_size);
    const uint4* w_vec = reinterpret_cast<const uint4*>(weight);

    float sum_sq = 0.0f;
    if (vec_elems <= BLOCK_SIZE * 2) {
        uint4 buf0, buf1;
        int idx0 = tid, idx1 = tid + BLOCK_SIZE;
        if (idx0 < vec_elems) {
            uint4 xv = x_row[idx0];
            if constexpr (WITH_RESIDUAL) {
                uint4 rv = res_row[idx0];
                __mt_bfloat16* xp = reinterpret_cast<__mt_bfloat16*>(&xv);
                __mt_bfloat16* rp = reinterpret_cast<__mt_bfloat16*>(&rv);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    __mt_bfloat16 s = f_to_bf16(bf16_to_f(xp[i]) + bf16_to_f(rp[i]));
                    xp[i] = s;
                    float sf = bf16_to_f(s);
                    sum_sq += sf * sf;
                }
                res_row[idx0] = xv;
                buf0 = xv;
            } else {
                const __mt_bfloat16* xp = reinterpret_cast<const __mt_bfloat16*>(&xv);
                #pragma unroll
                for (int i = 0; i < 8; ++i) { float sf = bf16_to_f(xp[i]); sum_sq += sf * sf; }
                buf0 = xv;
            }
        }
        if (idx1 < vec_elems) {
            uint4 xv = x_row[idx1];
            if constexpr (WITH_RESIDUAL) {
                uint4 rv = res_row[idx1];
                __mt_bfloat16* xp = reinterpret_cast<__mt_bfloat16*>(&xv);
                __mt_bfloat16* rp = reinterpret_cast<__mt_bfloat16*>(&rv);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    __mt_bfloat16 s = f_to_bf16(bf16_to_f(xp[i]) + bf16_to_f(rp[i]));
                    xp[i] = s;
                    float sf = bf16_to_f(s);
                    sum_sq += sf * sf;
                }
                res_row[idx1] = xv;
                buf1 = xv;
            } else {
                const __mt_bfloat16* xp = reinterpret_cast<const __mt_bfloat16*>(&xv);
                #pragma unroll
                for (int i = 0; i < 8; ++i) { float sf = bf16_to_f(xp[i]); sum_sq += sf * sf; }
                buf1 = xv;
            }
        }
        __shared__ float smem[BLOCK_SIZE / 32];
        float wsum = warp_reduce_sum(sum_sq);
        int lane = tid & 31, wid = tid >> 5;
        if (lane == 0) smem[wid] = wsum;
        __syncthreads();
        float total_sq = (tid < (BLOCK_SIZE / 32)) ? smem[tid] : 0.0f;
        if (wid == 0) {
            total_sq = warp_reduce_sum(total_sq);
            if (lane == 0) smem[0] = rsqrtf(total_sq / (float)hidden_size + eps);
        }
        __syncthreads();
        float inv_rms = smem[0];

        if (idx0 < vec_elems) {
            uint4 wv = w_vec[idx0];
            __mt_bfloat16* xp = reinterpret_cast<__mt_bfloat16*>(&buf0);
            const __mt_bfloat16* wp = reinterpret_cast<const __mt_bfloat16*>(&wv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) xp[i] = f_to_bf16(bf16_to_f(xp[i]) * inv_rms * (1.0f + bf16_to_f(wp[i])));
            out_row[idx0] = buf0;
        }
        if (idx1 < vec_elems) {
            uint4 wv = w_vec[idx1];
            __mt_bfloat16* xp = reinterpret_cast<__mt_bfloat16*>(&buf1);
            const __mt_bfloat16* wp = reinterpret_cast<const __mt_bfloat16*>(&wv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) xp[i] = f_to_bf16(bf16_to_f(xp[i]) * inv_rms * (1.0f + bf16_to_f(wp[i])));
            out_row[idx1] = buf1;
        }
    } else {
        for (int idx = tid; idx < vec_elems; idx += BLOCK_SIZE) {
            uint4 xv = x_row[idx];
            if constexpr (WITH_RESIDUAL) {
                uint4 rv = res_row[idx];
                __mt_bfloat16* xp = reinterpret_cast<__mt_bfloat16*>(&xv);
                __mt_bfloat16* rp = reinterpret_cast<__mt_bfloat16*>(&rv);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    __mt_bfloat16 s = f_to_bf16(bf16_to_f(xp[i]) + bf16_to_f(rp[i]));
                    xp[i] = s;
                    float sf = bf16_to_f(s);
                    sum_sq += sf * sf;
                }
                res_row[idx] = xv;
            } else {
                const __mt_bfloat16* xp = reinterpret_cast<const __mt_bfloat16*>(&xv);
                #pragma unroll
                for (int i = 0; i < 8; ++i) { float sf = bf16_to_f(xp[i]); sum_sq += sf * sf; }
            }
        }
        __shared__ float smem[BLOCK_SIZE / 32];
        float wsum = warp_reduce_sum(sum_sq);
        int lane = tid & 31, wid = tid >> 5;
        if (lane == 0) smem[wid] = wsum;
        __syncthreads();
        float total_sq = (tid < (BLOCK_SIZE / 32)) ? smem[tid] : 0.0f;
        if (wid == 0) {
            total_sq = warp_reduce_sum(total_sq);
            if (lane == 0) smem[0] = rsqrtf(total_sq / (float)hidden_size + eps);
        }
        __syncthreads();
        float inv_rms = smem[0];

        const uint4* src_row = WITH_RESIDUAL ? res_row : x_row;
        for (int idx = tid; idx < vec_elems; idx += BLOCK_SIZE) {
            uint4 xv = src_row[idx], wv = w_vec[idx];
            __mt_bfloat16* xp = reinterpret_cast<__mt_bfloat16*>(&xv);
            const __mt_bfloat16* wp = reinterpret_cast<const __mt_bfloat16*>(&wv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) xp[i] = f_to_bf16(bf16_to_f(xp[i]) * inv_rms * (1.0f + bf16_to_f(wp[i])));
            out_row[idx] = xv;
        }
    }
}

// 2. Fused QKV split + Q/K GemmaRMSNorm + NeoX Partial RoPE (D=256, rot=64)
__global__ void fused_qkv_qknorm_rope_d256_r64_bf16_kernel(
    const __mt_bfloat16* __restrict__ qkv,
    const __mt_bfloat16* __restrict__ q_weight,
    const __mt_bfloat16* __restrict__ k_weight,
    const __mt_bfloat16* __restrict__ cos_sin_cache,
    const int64_t* __restrict__ positions,
    __mt_bfloat16* __restrict__ q_out,
    __mt_bfloat16* __restrict__ k_out,
    __mt_bfloat16* __restrict__ v_out,
    __mt_bfloat16* __restrict__ gate_out,
    float eps, int num_tokens, int num_heads, int num_kv_heads,
    int qkv_stride, int cos_sin_is_fp32
) {
    int tok = blockIdx.x, task = blockIdx.y, tid = threadIdx.x;
    const __mt_bfloat16* qkv_tok = qkv + (int64_t)tok * qkv_stride;
    int has_gate = (gate_out != nullptr) ? 1 : 0;
    int q_block_size = has_gate ? (num_heads * 512) : (num_heads * 256);

    if (task >= num_heads + num_kv_heads) {
        int vh = task - (num_heads + num_kv_heads);
        if (tid < 32) {
            const uint4* src = reinterpret_cast<const uint4*>(qkv_tok + q_block_size + num_kv_heads * 256 + vh * 256);
            uint4* dst = reinterpret_cast<uint4*>(v_out + ((int64_t)tok * num_kv_heads + vh) * 256);
            dst[tid] = src[tid];
        }
        return;
    }

    const __mt_bfloat16* src_head;
    const __mt_bfloat16* w_head;
    __mt_bfloat16* dst_head;
    if (task < num_heads) {
        if (has_gate) {
            src_head = qkv_tok + task * 512;
            if (tid < 32) {
                const uint4* g_src = reinterpret_cast<const uint4*>(src_head + 256);
                uint4* g_dst = reinterpret_cast<uint4*>(gate_out + ((int64_t)tok * num_heads + task) * 256);
                g_dst[tid] = g_src[tid];
            }
        } else {
            src_head = qkv_tok + task * 256;
        }
        w_head = q_weight;
        dst_head = q_out + ((int64_t)tok * num_heads + task) * 256;
    } else {
        int kh = task - num_heads;
        src_head = qkv_tok + q_block_size + kh * 256;
        w_head = k_weight;
        dst_head = k_out + ((int64_t)tok * num_kv_heads + kh) * 256;
    }

    int i0, i1, i2, i3;
    if (tid < 32) { i0 = tid; i1 = tid + 32; i2 = 64 + tid; i3 = 96 + tid; }
    else { int u = tid - 32; i0 = 128 + u; i1 = 160 + u; i2 = 192 + u; i3 = 224 + u; }

    float x0 = bf16_to_f(src_head[i0]), x1 = bf16_to_f(src_head[i1]);
    float x2 = bf16_to_f(src_head[i2]), x3 = bf16_to_f(src_head[i3]);
    float wsum = warp_reduce_sum(x0*x0 + x1*x1 + x2*x2 + x3*x3);
    __shared__ float s_warp[2];
    if ((tid & 31) == 0) s_warp[tid >> 5] = wsum;
    __syncthreads();
    float inv_rms = rsqrtf((s_warp[0] + s_warp[1]) * (1.0f / 256.0f) + eps);

    float n0 = bf16_to_f(f_to_bf16(x0 * inv_rms * (1.0f + bf16_to_f(w_head[i0]))));
    float n1 = bf16_to_f(f_to_bf16(x1 * inv_rms * (1.0f + bf16_to_f(w_head[i1]))));
    __mt_bfloat16 b2 = f_to_bf16(x2 * inv_rms * (1.0f + bf16_to_f(w_head[i2])));
    __mt_bfloat16 b3 = f_to_bf16(x3 * inv_rms * (1.0f + bf16_to_f(w_head[i3])));

    if (tid < 32) {
        int64_t pos = positions[tok];
        float c, s;
        if (cos_sin_is_fp32) {
            const float* cs = reinterpret_cast<const float*>(cos_sin_cache) + pos * 64;
            c = cs[tid]; s = cs[tid + 32];
        } else {
            const __mt_bfloat16* cs = cos_sin_cache + pos * 64;
            c = bf16_to_f(cs[tid]); s = bf16_to_f(cs[tid + 32]);
        }
        dst_head[i0] = f_to_bf16(n0 * c - n1 * s);
        dst_head[i1] = f_to_bf16(n1 * c + n0 * s);
    } else {
        dst_head[i0] = f_to_bf16(n0);
        dst_head[i1] = f_to_bf16(n1);
    }
    dst_head[i2] = b2;
    dst_head[i3] = b3;
}

// 3. mul_sigmoid_inplace_bf16
__global__ void mul_sigmoid_inplace_bf16_kernel(__mt_bfloat16* __restrict__ out, const __mt_bfloat16* __restrict__ gate, int64_t num_vec8) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_vec8) return;
    uint4 ov = reinterpret_cast<uint4*>(out)[idx];
    uint4 gv = reinterpret_cast<const uint4*>(gate)[idx];
    __mt_bfloat16* op = reinterpret_cast<__mt_bfloat16*>(&ov);
    const __mt_bfloat16* gp = reinterpret_cast<const __mt_bfloat16*>(&gv);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float sig_bf = bf16_to_f(f_to_bf16(1.0f / (1.0f + expf(-bf16_to_f(gp[i])))));
        op[i] = f_to_bf16(bf16_to_f(op[i]) * sig_bf);
    }
    reinterpret_cast<uint4*>(out)[idx] = ov;
}

// 4. Strided RMSNormGated (zero-copy z!)
__global__ void rms_norm_gated_d128_strided_bf16_kernel(
    __mt_bfloat16* __restrict__ out, const __mt_bfloat16* __restrict__ x,
    const __mt_bfloat16* __restrict__ z, const __mt_bfloat16* __restrict__ weight,
    float eps, int num_tokens, int HV, int64_t z_tok_stride
) {
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int64_t row = (int64_t)blockIdx.x * 4 + wid;
    if (row >= (int64_t)num_tokens * HV) return;
    int64_t tok = row / HV, h = row - tok * HV;
    uint2 xv = reinterpret_cast<const uint2*>(x + row * 128)[lane];
    uint2 zv = reinterpret_cast<const uint2*>(z + tok * z_tok_stride + h * 128)[lane];
    uint2 wv = reinterpret_cast<const uint2*>(weight)[lane];
    const __mt_bfloat16* xp = reinterpret_cast<const __mt_bfloat16*>(&xv);
    const __mt_bfloat16* zp = reinterpret_cast<const __mt_bfloat16*>(&zv);
    const __mt_bfloat16* wp = reinterpret_cast<const __mt_bfloat16*>(&wv);
    float xf[4], sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) { xf[i] = bf16_to_f(xp[i]); sq += xf[i] * xf[i]; }
    float inv_rms = rsqrtf(warp_reduce_sum(sq) * (1.0f / 128.0f) + eps);
    uint2 ov;
    __mt_bfloat16* op = reinterpret_cast<__mt_bfloat16*>(&ov);
    #pragma unroll
    for (int i = 0; i < 4; ++i) op[i] = f_to_bf16(xf[i] * inv_rms * bf16_to_f(wp[i]) * silu_f(bf16_to_f(zp[i])));
    reinterpret_cast<uint2*>(out + row * 128)[lane] = ov;
}

// 5a. GDN Packed Decode T=1 (Tuned MP31 winner: NV_BLOCKS=32, WARPS=2 -> 0.93 TB/s, ZERO barriers!)
template <int NV_BLOCKS, int WARPS>
__global__ void gdn_packed_decode_k128_v128_bf16_kernel(
    const __mt_bfloat16* __restrict__ mixed_qkv,
    const __mt_bfloat16* __restrict__ a, const __mt_bfloat16* __restrict__ b,
    const float* __restrict__ A_log, const __mt_bfloat16* __restrict__ dt_bias,
    __mt_bfloat16* __restrict__ out, float* __restrict__ ssm_state,
    const int32_t* __restrict__ ssm_state_indices, float scale,
    int64_t stride_mixed_qkv_tok, int64_t stride_a_tok, int64_t stride_b_tok,
    int64_t stride_state_token, int64_t stride_indices_seq, int H, int HV
) {
    constexpr int VRB = 128 / NV_BLOCKS;
    constexpr int VRW = VRB / WARPS;
    int i_vb = blockIdx.x, i_nh = blockIdx.y;
    int i_n = i_nh / HV, i_hv = i_nh - i_n * HV, i_h = i_hv / (HV / H);
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int64_t state_idx = (int64_t)ssm_state_indices[i_n * stride_indices_seq];
    __mt_bfloat16* o_head = out + ((int64_t)i_n * HV + i_hv) * 128;
    int v_start = i_vb * VRB + wid * VRW;
    if (state_idx < 0) {
        if (lane == 0) {
            #pragma unroll
            for (int r = 0; r < VRW; ++r) o_head[v_start + r] = f_to_bf16(0.0f);
        }
        return;
    }
    const __mt_bfloat16* mq = mixed_qkv + i_n * stride_mixed_qkv_tok;
    uint2 qv = reinterpret_cast<const uint2*>(mq + i_h * 128)[lane];
    uint2 kv = reinterpret_cast<const uint2*>(mq + (H + i_h) * 128)[lane];
    const __mt_bfloat16* qp = reinterpret_cast<const __mt_bfloat16*>(&qv);
    const __mt_bfloat16* kp = reinterpret_cast<const __mt_bfloat16*>(&kv);
    float q0=bf16_to_f(qp[0]), q1=bf16_to_f(qp[1]), q2=bf16_to_f(qp[2]), q3=bf16_to_f(qp[3]);
    float k0=bf16_to_f(kp[0]), k1=bf16_to_f(kp[1]), k2=bf16_to_f(kp[2]), k3=bf16_to_f(kp[3]);
    float qinv = rsqrtf(warp_reduce_sum(q0*q0+q1*q1+q2*q2+q3*q3)+1e-6f)*scale;
    float kinv = rsqrtf(warp_reduce_sum(k0*k0+k1*k1+k2*k2+k3*k3)+1e-6f);
    q0*=qinv; q1*=qinv; q2*=qinv; q3*=qinv; k0*=kinv; k1*=kinv; k2*=kinv; k3*=kinv;

    float xsp = bf16_to_f(a[i_n * stride_a_tok + i_hv]) + bf16_to_f(dt_bias[i_hv]);
    float sp = (xsp <= 20.0f) ? logf(1.0f + expf(xsp)) : xsp;
    float g_exp = expf(-expf(A_log[i_hv]) * sp);
    float beta_val = bf16_to_f(f_to_bf16(1.0f / (1.0f + expf(-bf16_to_f(b[i_n * stride_b_tok + i_hv])))));

    const __mt_bfloat16* v_ptr = mq + (2 * H) * 128 + i_hv * 128;
    float* h_head = ssm_state + state_idx * stride_state_token + (int64_t)i_hv * (128 * 128);
    #pragma unroll
    for (int r = 0; r < VRW; ++r) {
        int vi = v_start + r;
        float4* hr = reinterpret_cast<float4*>(h_head + vi * 128);
        float4 h = hr[lane];
        h.x*=g_exp; h.y*=g_exp; h.z*=g_exp; h.w*=g_exp;
        float vu = (bf16_to_f(v_ptr[vi]) - warp_reduce_sum(h.x*k0+h.y*k1+h.z*k2+h.w*k3)) * beta_val;
        h.x = fmaf(vu, k0, h.x); h.y = fmaf(vu, k1, h.y); h.z = fmaf(vu, k2, h.z); h.w = fmaf(vu, k3, h.w);
        float o = warp_reduce_sum(h.x*q0+h.y*q1+h.z*q2+h.w*q3);
        hr[lane] = h;
        if (lane == 0) o_head[vi] = f_to_bf16(o);
    }
}

// 5b. GDN Varlen Spec Decode (Tuned MP31 winner: NV_BLOCKS=16, WARPS=2 -> 0.89 TB/s, ZERO barriers!)
template <int NV_BLOCKS, int WARPS>
__global__ void gdn_varlen_decode_k128_v128_bf16_kernel(
    const __mt_bfloat16* __restrict__ q, const __mt_bfloat16* __restrict__ k, const __mt_bfloat16* __restrict__ v,
    const __mt_bfloat16* __restrict__ a, const __mt_bfloat16* __restrict__ b,
    const float* __restrict__ A_log, const __mt_bfloat16* __restrict__ dt_bias,
    __mt_bfloat16* __restrict__ out, float* __restrict__ ssm_state,
    const int32_t* __restrict__ cu_seqlens, const int32_t* __restrict__ ssm_state_indices,
    const int32_t* __restrict__ num_accepted, float scale,
    int64_t stride_a_tok, int64_t stride_b_tok, int64_t stride_state_token, int64_t stride_indices_seq,
    int H, int HV
) {
    constexpr int VRB = 128 / NV_BLOCKS;
    constexpr int VRW = VRB / WARPS;
    int i_vb = blockIdx.x, i_nh = blockIdx.y;
    int i_n = i_nh / HV, i_hv = i_nh - i_n * HV, i_h = i_hv / (HV / H);
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;

    int64_t bos = (int64_t)cu_seqlens[i_n];
    int64_t eos = (int64_t)cu_seqlens[i_n + 1];
    int T = (int)(eos - bos);
    if (T <= 0) return;

    int init_t = (num_accepted != nullptr) ? (num_accepted[i_n] - 1) : 0;
    int64_t init_state_idx = (int64_t)ssm_state_indices[i_n * stride_indices_seq + init_t];
    if (init_state_idx < 0) return;

    float neg_exp_A = -expf(A_log[i_hv]);
    float dt_val = bf16_to_f(dt_bias[i_hv]);
    int v_start = i_vb * VRB + wid * VRW;
    float* h0_head = ssm_state + init_state_idx * stride_state_token + (int64_t)i_hv * (128 * 128);

    float4 h_reg[VRW];
    #pragma unroll
    for (int r = 0; r < VRW; ++r) h_reg[r] = reinterpret_cast<const float4*>(h0_head + (v_start + r) * 128)[lane];

    for (int t = 0; t < T; ++t) {
        int64_t tok = bos + t;
        uint2 qv = reinterpret_cast<const uint2*>(q + (tok * H + i_h) * 128)[lane];
        uint2 kv = reinterpret_cast<const uint2*>(k + (tok * H + i_h) * 128)[lane];
        const __mt_bfloat16* qp = reinterpret_cast<const __mt_bfloat16*>(&qv);
        const __mt_bfloat16* kp = reinterpret_cast<const __mt_bfloat16*>(&kv);
        float q0=bf16_to_f(qp[0]), q1=bf16_to_f(qp[1]), q2=bf16_to_f(qp[2]), q3=bf16_to_f(qp[3]);
        float k0=bf16_to_f(kp[0]), k1=bf16_to_f(kp[1]), k2=bf16_to_f(kp[2]), k3=bf16_to_f(kp[3]);
        float qinv = rsqrtf(warp_reduce_sum(q0*q0+q1*q1+q2*q2+q3*q3)+1e-6f)*scale;
        float kinv = rsqrtf(warp_reduce_sum(k0*k0+k1*k1+k2*k2+k3*k3)+1e-6f);
        q0*=qinv; q1*=qinv; q2*=qinv; q3*=qinv; k0*=kinv; k1*=kinv; k2*=kinv; k3*=kinv;

        float xsp = bf16_to_f(a[tok * stride_a_tok + i_hv]) + dt_val;
        float sp = (xsp <= 20.0f) ? logf(1.0f + expf(xsp)) : xsp;
        float g_exp = expf(neg_exp_A * sp);
        float beta_val = 1.0f / (1.0f + expf(-bf16_to_f(b[tok * stride_b_tok + i_hv])));

        const __mt_bfloat16* v_ptr = v + (tok * HV + i_hv) * 128;
        __mt_bfloat16* o_ptr = out + (tok * HV + i_hv) * 128;
        int64_t fidx = (int64_t)ssm_state_indices[i_n * stride_indices_seq + t];
        float* ht_head = (fidx >= 0) ? (ssm_state + fidx * stride_state_token + (int64_t)i_hv * (128 * 128)) : nullptr;

        #pragma unroll
        for (int r = 0; r < VRW; ++r) {
            int vi = v_start + r;
            float4 h = h_reg[r];
            h.x*=g_exp; h.y*=g_exp; h.z*=g_exp; h.w*=g_exp;
            float vu = (bf16_to_f(v_ptr[vi]) - warp_reduce_sum(h.x*k0+h.y*k1+h.z*k2+h.w*k3)) * beta_val;
            h.x = fmaf(vu, k0, h.x); h.y = fmaf(vu, k1, h.y); h.z = fmaf(vu, k2, h.z); h.w = fmaf(vu, k3, h.w);
            h_reg[r] = h;
            float o = warp_reduce_sum(h.x*q0+h.y*q1+h.z*q2+h.w*q3);
            if (lane == 0) o_ptr[vi] = f_to_bf16(o);
            if (ht_head != nullptr) reinterpret_cast<float4*>(ht_head + vi * 128)[lane] = h;
        }
    }
}

// 6. Causal Conv1D Update (w=4, silu, T=1 & SPEC)
__global__ void causal_conv1d_update_w4_t1_bf16_kernel(
    __mt_bfloat16* __restrict__ x, __mt_bfloat16* __restrict__ conv_state,
    const __mt_bfloat16* __restrict__ weight, const __mt_bfloat16* __restrict__ bias,
    const int32_t* __restrict__ conv_state_indices, int batch, int dim,
    int64_t stride_x_seq, int64_t stride_istate_seq, int64_t stride_istate_tok, int32_t pad_slot_id
) {
    int b = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch || d >= dim) return;
    int32_t slot = conv_state_indices[b];
    if (slot == pad_slot_id || slot < 0) return;
    __mt_bfloat16* cs = conv_state + (int64_t)slot * stride_istate_seq + d;
    float s0 = bf16_to_f(cs[0]), s1 = bf16_to_f(cs[stride_istate_tok]), s2 = bf16_to_f(cs[2 * stride_istate_tok]);
    float xc = bf16_to_f(x[b * stride_x_seq + d]);
    cs[0] = f_to_bf16(s1); cs[stride_istate_tok] = f_to_bf16(s2); cs[2 * stride_istate_tok] = f_to_bf16(xc);
    uint2 wv = reinterpret_cast<const uint2*>(weight)[d];
    const __mt_bfloat16* wp = reinterpret_cast<const __mt_bfloat16*>(&wv);
    float acc = (bias != nullptr) ? bf16_to_f(bias[d]) : 0.0f;
    acc = fmaf(s0, bf16_to_f(wp[0]), acc); acc = fmaf(s1, bf16_to_f(wp[1]), acc);
    acc = fmaf(s2, bf16_to_f(wp[2]), acc); acc = fmaf(xc, bf16_to_f(wp[3]), acc);
    x[b * stride_x_seq + d] = f_to_bf16(silu_f(acc));
}

__global__ void causal_conv1d_update_w4_spec_bf16_kernel(
    __mt_bfloat16* __restrict__ x, __mt_bfloat16* __restrict__ conv_state,
    const __mt_bfloat16* __restrict__ weight, const __mt_bfloat16* __restrict__ bias,
    const int32_t* __restrict__ conv_state_indices, const int32_t* __restrict__ num_accepted,
    const int32_t* __restrict__ query_start_loc, int batch, int dim,
    int64_t stride_x_tok, int64_t stride_istate_seq, int64_t stride_istate_tok, int32_t pad_slot_id
) {
    int b = blockIdx.y, d = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch || d >= dim) return;
    int32_t slot = conv_state_indices[b];
    if (slot == pad_slot_id || slot < 0) return;
    int bos = query_start_loc[b], eos = query_start_loc[b + 1], seqlen = eos - bos;
    if (seqlen <= 0) return;
    int off = num_accepted[b] - 1;
    __mt_bfloat16* cs = conv_state + (int64_t)slot * stride_istate_seq + d;
    float s0 = bf16_to_f(cs[(off + 0) * stride_istate_tok]);
    float s1 = bf16_to_f(cs[(off + 1) * stride_istate_tok]);
    float s2 = bf16_to_f(cs[(off + 2) * stride_istate_tok]);
    uint2 wv = reinterpret_cast<const uint2*>(weight)[d];
    const __mt_bfloat16* wp = reinterpret_cast<const __mt_bfloat16*>(&wv);
    float w0=bf16_to_f(wp[0]), w1=bf16_to_f(wp[1]), w2=bf16_to_f(wp[2]), w3=bf16_to_f(wp[3]);
    float bv = (bias != nullptr) ? bf16_to_f(bias[d]) : 0.0f;
    cs[0] = f_to_bf16(s1); cs[stride_istate_tok] = f_to_bf16(s2);
    for (int t = 0; t < seqlen; ++t) {
        float xc = bf16_to_f(x[(int64_t)(bos + t) * stride_x_tok + d]);
        cs[(2 + t) * stride_istate_tok] = f_to_bf16(xc);
        x[(int64_t)(bos + t) * stride_x_tok + d] = f_to_bf16(silu_f(bv + s0*w0 + s1*w1 + s2*w2 + xc*w3));
        s0 = s1; s1 = s2; s2 = xc;
    }
}

extern "C" {
void launch_gemma_rms_norm_bf16(void* out, const void* x, const void* weight, float eps, int num_rows, int hidden_size, musaStream_t stream) {
    if (num_rows <= 0) return;
    if (hidden_size <= 512) gemma_rms_norm_bf16_kernel<64, false><<<num_rows, 64, 0, stream>>>((__mt_bfloat16*)out, (const __mt_bfloat16*)x, nullptr, (const __mt_bfloat16*)weight, eps, num_rows, hidden_size);
    else gemma_rms_norm_bf16_kernel<256, false><<<num_rows, 256, 0, stream>>>((__mt_bfloat16*)out, (const __mt_bfloat16*)x, nullptr, (const __mt_bfloat16*)weight, eps, num_rows, hidden_size);
}
void launch_gemma_fused_add_rms_norm_bf16(void* out, const void* x, void* residual, const void* weight, float eps, int num_rows, int hidden_size, musaStream_t stream) {
    if (num_rows <= 0) return;
    if (hidden_size <= 512) gemma_rms_norm_bf16_kernel<64, true><<<num_rows, 64, 0, stream>>>((__mt_bfloat16*)out, (const __mt_bfloat16*)x, (__mt_bfloat16*)residual, (const __mt_bfloat16*)weight, eps, num_rows, hidden_size);
    else gemma_rms_norm_bf16_kernel<256, true><<<num_rows, 256, 0, stream>>>((__mt_bfloat16*)out, (const __mt_bfloat16*)x, (__mt_bfloat16*)residual, (const __mt_bfloat16*)weight, eps, num_rows, hidden_size);
}
void launch_fused_qkv_qknorm_rope_d256_r64_bf16(const void* qkv, const void* q_weight, const void* k_weight, const void* cos_sin_cache, const int64_t* positions, void* q_out, void* k_out, void* v_out, void* gate_out, float eps, int num_tokens, int num_heads, int num_kv_heads, int qkv_stride, int cos_sin_is_fp32, musaStream_t stream) {
    if (num_tokens <= 0) return;
    dim3 grid(num_tokens, num_heads + 2 * num_kv_heads);
    fused_qkv_qknorm_rope_d256_r64_bf16_kernel<<<grid, 64, 0, stream>>>((const __mt_bfloat16*)qkv, (const __mt_bfloat16*)q_weight, (const __mt_bfloat16*)k_weight, (const __mt_bfloat16*)cos_sin_cache, positions, (__mt_bfloat16*)q_out, (__mt_bfloat16*)k_out, (__mt_bfloat16*)v_out, (__mt_bfloat16*)gate_out, eps, num_tokens, num_heads, num_kv_heads, qkv_stride, cos_sin_is_fp32);
}
void launch_mul_sigmoid_inplace_bf16(void* out, const void* gate, int64_t numel, musaStream_t stream) {
    if (numel <= 0) return;
    int64_t nv = numel >> 3;
    mul_sigmoid_inplace_bf16_kernel<<<(int)((nv + 255) / 256), 256, 0, stream>>>((__mt_bfloat16*)out, (const __mt_bfloat16*)gate, nv);
}
void launch_rms_norm_gated_d128_strided_bf16(void* out, const void* x, const void* z, const void* weight, float eps, int num_tokens, int HV, int64_t z_tok_stride, musaStream_t stream) {
    int64_t tot = (int64_t)num_tokens * HV;
    if (tot <= 0) return;
    rms_norm_gated_d128_strided_bf16_kernel<<<(int)((tot + 3) / 4), 128, 0, stream>>>((__mt_bfloat16*)out, (const __mt_bfloat16*)x, (const __mt_bfloat16*)z, (const __mt_bfloat16*)weight, eps, num_tokens, HV, z_tok_stride);
}
void launch_gdn_packed_decode_k128_v128_bf16(const void* mixed_qkv, const void* a, const void* b, const float* A_log, const void* dt_bias, void* out, float* ssm_state, const int32_t* ssm_state_indices, float scale, int64_t stride_mixed_qkv_tok, int64_t stride_a_tok, int64_t stride_b_tok, int64_t stride_state_token, int64_t stride_indices_seq, int B, int H, int HV, musaStream_t stream) {
    if (B <= 0) return;
    dim3 grid(32, B * HV);
    gdn_packed_decode_k128_v128_bf16_kernel<32, 2><<<grid, 64, 0, stream>>>((const __mt_bfloat16*)mixed_qkv, (const __mt_bfloat16*)a, (const __mt_bfloat16*)b, A_log, (const __mt_bfloat16*)dt_bias, (__mt_bfloat16*)out, ssm_state, ssm_state_indices, scale, stride_mixed_qkv_tok, stride_a_tok, stride_b_tok, stride_state_token, stride_indices_seq, H, HV);
}
void launch_gdn_varlen_decode_k128_v128_bf16(const void* q, const void* k, const void* v, const void* a, const void* b, const float* A_log, const void* dt_bias, void* out, float* ssm_state, const int32_t* cu_seqlens, const int32_t* ssm_state_indices, const int32_t* num_accepted, float scale, int64_t stride_a_tok, int64_t stride_b_tok, int64_t stride_state_token, int64_t stride_indices_seq, int N, int H, int HV, musaStream_t stream) {
    if (N <= 0) return;
    dim3 grid(16, N * HV);
    gdn_varlen_decode_k128_v128_bf16_kernel<16, 2><<<grid, 64, 0, stream>>>((const __mt_bfloat16*)q, (const __mt_bfloat16*)k, (const __mt_bfloat16*)v, (const __mt_bfloat16*)a, (const __mt_bfloat16*)b, A_log, (const __mt_bfloat16*)dt_bias, (__mt_bfloat16*)out, ssm_state, cu_seqlens, ssm_state_indices, num_accepted, scale, stride_a_tok, stride_b_tok, stride_state_token, stride_indices_seq, H, HV);
}
void launch_causal_conv1d_update_w4_t1_bf16(void* x, void* conv_state, const void* weight, const void* bias, const int32_t* conv_state_indices, int batch, int dim, int64_t stride_x_seq, int64_t stride_istate_seq, int64_t stride_istate_tok, int32_t pad_slot_id, musaStream_t stream) {
    if (batch <= 0) return;
    dim3 grid((dim + 255) / 256, batch);
    causal_conv1d_update_w4_t1_bf16_kernel<<<grid, 256, 0, stream>>>((__mt_bfloat16*)x, (__mt_bfloat16*)conv_state, (const __mt_bfloat16*)weight, (const __mt_bfloat16*)bias, conv_state_indices, batch, dim, stride_x_seq, stride_istate_seq, stride_istate_tok, pad_slot_id);
}
void launch_causal_conv1d_update_w4_spec_bf16(void* x, void* conv_state, const void* weight, const void* bias, const int32_t* conv_state_indices, const int32_t* num_accepted, const int32_t* query_start_loc, int batch, int dim, int64_t stride_x_tok, int64_t stride_istate_seq, int64_t stride_istate_tok, int32_t pad_slot_id, musaStream_t stream) {
    if (batch <= 0) return;
    dim3 grid((dim + 255) / 256, batch);
    causal_conv1d_update_w4_spec_bf16_kernel<<<grid, 256, 0, stream>>>((__mt_bfloat16*)x, (__mt_bfloat16*)conv_state, (const __mt_bfloat16*)weight, (const __mt_bfloat16*)bias, conv_state_indices, num_accepted, query_start_loc, batch, dim, stride_x_tok, stride_istate_seq, stride_istate_tok, pad_slot_id);
}
}
