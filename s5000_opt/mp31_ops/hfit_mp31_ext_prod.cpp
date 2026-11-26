#include <torch/extension.h>
#include "torch_musa/csrc/core/MUSAStream.h"
#include <musa_runtime.h>
#include <stdint.h>

extern "C" {
void launch_gemma_rms_norm_bf16(void* out, const void* x, const void* weight, float eps, int num_rows, int hidden_size, musaStream_t stream);
void launch_gemma_fused_add_rms_norm_bf16(void* out, const void* x, void* residual, const void* weight, float eps, int num_rows, int hidden_size, musaStream_t stream);
void launch_fused_qkv_qknorm_rope_d256_r64_bf16(const void* qkv, const void* q_weight, const void* k_weight, const void* cos_sin_cache, const int64_t* positions, void* q_out, void* k_out, void* v_out, void* gate_out, float eps, int num_tokens, int num_heads, int num_kv_heads, int qkv_stride, int cos_sin_is_fp32, musaStream_t stream);
void launch_mul_sigmoid_inplace_bf16(void* out, const void* gate, int64_t numel, musaStream_t stream);
void launch_rms_norm_gated_d128_strided_bf16(void* out, const void* x, const void* z, const void* weight, float eps, int num_tokens, int HV, int64_t z_tok_stride, musaStream_t stream);
void launch_gdn_packed_decode_k128_v128_bf16(const void* mixed_qkv, const void* a, const void* b, const float* A_log, const void* dt_bias, void* out, float* ssm_state, const int32_t* ssm_state_indices, float scale, int64_t stride_mixed_qkv_tok, int64_t stride_a_tok, int64_t stride_b_tok, int64_t stride_state_token, int64_t stride_indices_seq, int B, int H, int HV, musaStream_t stream);
void launch_gdn_varlen_decode_k128_v128_bf16(const void* q, const void* k, const void* v, const void* a, const void* b, const float* A_log, const void* dt_bias, void* out, float* ssm_state, const int32_t* cu_seqlens, const int32_t* ssm_state_indices, const int32_t* num_accepted, float scale, int64_t stride_a_tok, int64_t stride_b_tok, int64_t stride_state_token, int64_t stride_indices_seq, int N, int H, int HV, musaStream_t stream);
void launch_causal_conv1d_update_w4_t1_bf16(void* x, void* conv_state, const void* weight, const void* bias, const int32_t* conv_state_indices, int batch, int dim, int64_t stride_x_seq, int64_t stride_istate_seq, int64_t stride_istate_tok, int32_t pad_slot_id, musaStream_t stream);
void launch_causal_conv1d_update_w4_spec_bf16(void* x, void* conv_state, const void* weight, const void* bias, const int32_t* conv_state_indices, const int32_t* num_accepted, const int32_t* query_start_loc, int batch, int dim, int64_t stride_x_tok, int64_t stride_istate_seq, int64_t stride_istate_tok, int32_t pad_slot_id, musaStream_t stream);
}

static inline musaStream_t cur_stream() { return c10::musa::getCurrentMUSAStream().stream(); }

torch::Tensor gemma_rms_norm(torch::Tensor x, torch::Tensor weight, double eps) {
    auto out = torch::empty_like(x);
    int hidden_size = (int)x.size(-1);
    launch_gemma_rms_norm_bf16(out.data_ptr(), x.data_ptr(), weight.data_ptr(), (float)eps, (int)(x.numel() / hidden_size), hidden_size, cur_stream());
    return out;
}

std::tuple<torch::Tensor, torch::Tensor> gemma_fused_add_rms_norm(torch::Tensor x, torch::Tensor residual, torch::Tensor weight, double eps) {
    auto out = torch::empty_like(x);
    int hidden_size = (int)x.size(-1);
    launch_gemma_fused_add_rms_norm_bf16(out.data_ptr(), x.data_ptr(), residual.data_ptr(), weight.data_ptr(), (float)eps, (int)(x.numel() / hidden_size), hidden_size, cur_stream());
    return std::make_tuple(out, residual);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, c10::optional<torch::Tensor>>
fused_qkv_qknorm_rope(torch::Tensor qkv, torch::Tensor q_weight, torch::Tensor k_weight, torch::Tensor cos_sin_cache, torch::Tensor positions, double eps, int num_heads, int num_kv_heads, bool has_gate) {
    int num_tokens = (int)qkv.size(0);
    auto opts = qkv.options();
    auto q_out = torch::empty({num_tokens, num_heads * 256}, opts);
    auto k_out = torch::empty({num_tokens, num_kv_heads * 256}, opts);
    auto v_out = torch::empty({num_tokens, num_kv_heads * 256}, opts);
    c10::optional<torch::Tensor> gate_opt = c10::nullopt;
    void* gate_ptr = nullptr;
    if (has_gate) { auto g = torch::empty({num_tokens, num_heads * 256}, opts); gate_ptr = g.data_ptr(); gate_opt = g; }
    int cos_sin_is_fp32 = (cos_sin_cache.scalar_type() == torch::kFloat32) ? 1 : 0;
    launch_fused_qkv_qknorm_rope_d256_r64_bf16(qkv.data_ptr(), q_weight.data_ptr(), k_weight.data_ptr(), cos_sin_cache.data_ptr(), positions.data_ptr<int64_t>(), q_out.data_ptr(), k_out.data_ptr(), v_out.data_ptr(), gate_ptr, (float)eps, num_tokens, num_heads, num_kv_heads, (int)qkv.stride(0), cos_sin_is_fp32, cur_stream());
    return std::make_tuple(q_out, k_out, v_out, gate_opt);
}

void mul_sigmoid_inplace(torch::Tensor out, torch::Tensor gate) {
    launch_mul_sigmoid_inplace_bf16(out.data_ptr(), gate.data_ptr(), out.numel(), cur_stream());
}

torch::Tensor rms_norm_gated_d128(torch::Tensor x, torch::Tensor z, torch::Tensor weight, double eps) {
    auto out = torch::empty_like(x);
    int64_t num_rows = x.numel() / 128;
    launch_rms_norm_gated_d128_strided_bf16(out.data_ptr(), x.data_ptr(), z.data_ptr(), weight.data_ptr(), (float)eps, (int)num_rows, 1, 128, cur_stream());
    return out;
}

torch::Tensor rms_norm_gated_d128_strided(torch::Tensor x, torch::Tensor z, torch::Tensor weight, double eps) {
    // x: [N, HV, 128] contiguous, z: [N, HV, 128] with z.stride(1)==128, z.stride(2)==1, arbitrary z.stride(0)
    int num_tokens = (int)x.size(0);
    int HV = (int)x.size(1);
    auto out = torch::empty({num_tokens, HV * 128}, x.options());
    launch_rms_norm_gated_d128_strided_bf16(out.data_ptr(), x.data_ptr(), z.data_ptr(), weight.data_ptr(), (float)eps, num_tokens, HV, z.stride(0), cur_stream());
    return out;
}

void gdn_packed_decode(torch::Tensor mixed_qkv, torch::Tensor a, torch::Tensor b, torch::Tensor A_log, torch::Tensor dt_bias, torch::Tensor out, torch::Tensor ssm_state, torch::Tensor ssm_state_indices, double scale, int H, int HV) {
    launch_gdn_packed_decode_k128_v128_bf16(mixed_qkv.data_ptr(), a.data_ptr(), b.data_ptr(), A_log.data_ptr<float>(), dt_bias.data_ptr(), out.data_ptr(), ssm_state.data_ptr<float>(), ssm_state_indices.data_ptr<int32_t>(), (float)scale, mixed_qkv.stride(0), a.stride(0), b.stride(0), ssm_state.stride(0), ssm_state_indices.stride(0), (int)mixed_qkv.size(0), H, HV, cur_stream());
}

torch::Tensor gdn_varlen_decode(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor a, torch::Tensor b, torch::Tensor A_log, torch::Tensor dt_bias, torch::Tensor ssm_state, torch::Tensor cu_seqlens, torch::Tensor ssm_state_indices, c10::optional<torch::Tensor> num_accepted, double scale) {
    int H = (int)q.size(2);
    int HV = (int)v.size(2);
    int N = (int)cu_seqlens.size(0) - 1;
    auto out = torch::empty_like(v);
    const int32_t* na_ptr = num_accepted.has_value() ? num_accepted.value().data_ptr<int32_t>() : nullptr;
    int64_t stride_idx_seq = ssm_state_indices.dim() >= 2 ? ssm_state_indices.stride(0) : 1;
    launch_gdn_varlen_decode_k128_v128_bf16(q.data_ptr(), k.data_ptr(), v.data_ptr(), a.data_ptr(), b.data_ptr(), A_log.data_ptr<float>(), dt_bias.data_ptr(), out.data_ptr(), ssm_state.data_ptr<float>(), cu_seqlens.data_ptr<int32_t>(), ssm_state_indices.data_ptr<int32_t>(), na_ptr, (float)scale, a.stride(0), b.stride(0), ssm_state.stride(0), stride_idx_seq, N, H, HV, cur_stream());
    return out;
}

void causal_conv1d_update_w4_t1(torch::Tensor x, torch::Tensor conv_state, torch::Tensor weight, c10::optional<torch::Tensor> bias, torch::Tensor conv_state_indices, int32_t pad_slot_id) {
    const void* b_ptr = bias.has_value() ? bias.value().data_ptr() : nullptr;
    launch_causal_conv1d_update_w4_t1_bf16(x.data_ptr(), conv_state.data_ptr(), weight.data_ptr(), b_ptr, conv_state_indices.data_ptr<int32_t>(), (int)x.size(0), (int)x.size(1), x.stride(0), conv_state.stride(0), conv_state.stride(2), pad_slot_id, cur_stream());
}

void causal_conv1d_update_w4_spec(torch::Tensor x, torch::Tensor conv_state, torch::Tensor weight, c10::optional<torch::Tensor> bias, torch::Tensor conv_state_indices, torch::Tensor num_accepted, torch::Tensor query_start_loc, int32_t pad_slot_id) {
    const void* b_ptr = bias.has_value() ? bias.value().data_ptr() : nullptr;
    launch_causal_conv1d_update_w4_spec_bf16(x.data_ptr(), conv_state.data_ptr(), weight.data_ptr(), b_ptr, conv_state_indices.data_ptr<int32_t>(), num_accepted.data_ptr<int32_t>(), query_start_loc.data_ptr<int32_t>(), (int)conv_state_indices.size(0), (int)x.size(1), x.stride(0), conv_state.stride(0), conv_state.stride(2), pad_slot_id, cur_stream());
}

PYBIND11_MODULE(hfit_mp31_ops, m) {
    m.def("gemma_rms_norm", &gemma_rms_norm);
    m.def("gemma_fused_add_rms_norm", &gemma_fused_add_rms_norm);
    m.def("fused_qkv_qknorm_rope", &fused_qkv_qknorm_rope);
    m.def("mul_sigmoid_inplace", &mul_sigmoid_inplace);
    m.def("rms_norm_gated_d128", &rms_norm_gated_d128);
    m.def("rms_norm_gated_d128_strided", &rms_norm_gated_d128_strided);
    m.def("gdn_packed_decode", &gdn_packed_decode);
    m.def("gdn_varlen_decode", &gdn_varlen_decode);
    m.def("causal_conv1d_update_w4_t1", &causal_conv1d_update_w4_t1);
    m.def("causal_conv1d_update_w4_spec", &causal_conv1d_update_w4_spec);
}
