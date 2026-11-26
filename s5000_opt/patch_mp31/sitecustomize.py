import importlib.abc
import importlib.util
import os
import sys

_MP31_OPS = None

def _get_mp31():
    global _MP31_OPS
    if _MP31_OPS is None:
        p = "/datapool/xuyijie/harnessfit/opt_s5000/mp31_ops"
        if p not in sys.path:
            sys.path.insert(0, p)
        import torch  # noqa: F401
        import torch_musa  # noqa: F401
        import hfit_mp31_ops
        _MP31_OPS = hfit_mp31_ops
    return _MP31_OPS

def _patch_torch_argsort():
    import torch
    if getattr(torch, "_hfit_argsort_patched", False):
        return
    _orig_argsort = torch.argsort
    def _safe_argsort(input, *args, **kwargs):
        if isinstance(input, torch.Tensor) and input.dtype == torch.bool and input.device.type == "musa":
            return _orig_argsort(input.to(torch.int32), *args, **kwargs)
        return _orig_argsort(input, *args, **kwargs)
    torch.argsort = _safe_argsort
    torch._hfit_argsort_patched = True

def _patch_eagle(module):
    import numpy as np
    import torch
    _patch_torch_argsort()
    EagleProposer = module.EagleProposer
    if getattr(EagleProposer, "_hfit_mtp_patched", False):
        return

    def prepare_next_token_ids_padded(
        self,
        sampled_token_ids: torch.Tensor,
        requests,
        gpu_input_batch,
        discard_request_mask: torch.Tensor,
    ):
        num_reqs = gpu_input_batch.num_reqs
        seq_lens_list = (gpu_input_batch.num_tokens_no_spec[:num_reqs] - 1).tolist()
        self.backup_next_token_ids.np[:num_reqs] = np.array(
            [
                requests[gpu_input_batch.req_ids[i]].get_token_id(seq_lens_list[i])
                for i in range(num_reqs)
            ],
            dtype=np.int32,
        )
        self.backup_next_token_ids.copy_to_gpu(num_reqs)
        backup_tokens_gpu = self.backup_next_token_ids.gpu

        batch_size, num_tokens = sampled_token_ids.shape
        device = sampled_token_ids.device
        vocab_size = gpu_input_batch.vocab_size

        is_valid = (sampled_token_ids != -1) & (sampled_token_ids < vocab_size)
        valid_count = is_valid.sum(dim=1, dtype=torch.int32)
        valid_count = torch.where(
            discard_request_mask[:batch_size],
            torch.zeros_like(valid_count),
            valid_count,
        )
        col_idx = torch.arange(num_tokens, device=device, dtype=torch.int32).unsqueeze(0)
        last_valid_idx = torch.where(is_valid, col_idx, -1).max(dim=1).values
        has_valid = (valid_count > 0) & (~discard_request_mask[:batch_size])
        gathered = (
            sampled_token_ids.gather(
                1, last_valid_idx.clamp(min=0).unsqueeze(1).to(torch.int64)
            )
            .squeeze(1)
            .to(torch.int32)
        )
        next_token_ids = torch.where(has_valid, gathered, backup_tokens_gpu[:batch_size])
        return next_token_ids, valid_count

    EagleProposer.prepare_next_token_ids_padded = prepare_next_token_ids_padded
    EagleProposer._hfit_mtp_patched = True

def _patch_layernorm(module):
    if os.environ.get("HFIT_PATCH_MP31", "1") != "1":
        return
    import torch
    mp31 = _get_mp31()

    GemmaRMSNorm = module.GemmaRMSNorm
    if not getattr(GemmaRMSNorm, "_hfit_mp31_patched", False):
        _orig_gemma_native = GemmaRMSNorm.forward_native

        def _gemma_fast(self, x: torch.Tensor, residual=None):
            if (
                x.device.type == "musa"
                and x.dtype == torch.bfloat16
                and x.is_contiguous()
                and (x.size(-1) & 7) == 0
                and self.weight.dtype == torch.bfloat16
            ):
                if residual is None:
                    return mp31.gemma_rms_norm(x, self.weight.data, self.variance_epsilon)
                elif residual.dtype == torch.bfloat16 and residual.is_contiguous():
                    return mp31.gemma_fused_add_rms_norm(
                        x, residual, self.weight.data, self.variance_epsilon
                    )
            return _orig_gemma_native(self, x, residual)

        GemmaRMSNorm.forward_native = _gemma_fast
        GemmaRMSNorm.forward_cuda = _gemma_fast
        GemmaRMSNorm._hfit_mp31_patched = True

    RMSNormGated = module.RMSNormGated
    if not getattr(RMSNormGated, "_hfit_mp31_patched", False):
        _orig_gated_cuda = RMSNormGated.forward_cuda

        def _gated_fast(self, x: torch.Tensor, z=None):
            if (
                z is not None
                and x.device.type == "musa"
                and x.dtype == torch.bfloat16
                and z.dtype == torch.bfloat16
                and self.weight.dtype == torch.bfloat16
                and self.norm_before_gate
                and self.group_size is None
                and self.bias is None
                and self.activation in ("swish", "silu")
                and x.size(-1) == 128
            ):
                xc = x if x.is_contiguous() else x.contiguous()
                zc = z if z.is_contiguous() else z.contiguous()
                return mp31.rms_norm_gated_d128(xc, zc, self.weight.data, self.eps)
            return _orig_gated_cuda(self, x, z)

        RMSNormGated.forward_native = _gated_fast
        RMSNormGated.forward_cuda = _gated_fast
        RMSNormGated._hfit_mp31_patched = True

def _patch_qwen3_next(module):
    if os.environ.get("HFIT_PATCH_MP31", "1") != "1":
        return
    import torch
    mp31 = _get_mp31()
    Attn = module.Qwen3NextAttention
    if getattr(Attn, "_hfit_mp31_patched", False):
        return
    _orig_fwd = Attn.forward

    def _fast_attn_forward(self, positions: torch.Tensor, output: torch.Tensor, hidden_states: torch.Tensor):
        if (
            positions.ndim == 1
            and hidden_states.device.type == "musa"
            and hidden_states.dtype == torch.bfloat16
            and self.head_dim == 256
            and self.rotary_emb.rotary_dim == 64
            and self.rotary_emb.is_neox_style
        ):
            qkv, _ = self.qkv_proj(hidden_states)
            if qkv.is_contiguous() and qkv.dtype == torch.bfloat16:
                pos64 = positions if positions.dtype == torch.int64 else positions.to(torch.int64)
                cos_sin_cache = self.rotary_emb._match_cos_sin_cache_dtype(qkv)
                q, k, v, gate = mp31.fused_qkv_qknorm_rope(
                    qkv,
                    self.q_norm.weight.data,
                    self.k_norm.weight.data,
                    cos_sin_cache,
                    pos64,
                    self.q_norm.variance_epsilon,
                    self.num_heads,
                    self.num_kv_heads,
                    self.attn_output_gate,
                )
                attn_output = self.attn(q, k, v)
                if self.attn_output_gate:
                    if attn_output.is_contiguous() and attn_output.dtype == torch.bfloat16:
                        mp31.mul_sigmoid_inplace(attn_output, gate)
                    else:
                        attn_output = attn_output * torch.sigmoid(gate)
                output[:], _ = self.o_proj(attn_output)
                return
        return _orig_fwd(self, positions, output, hidden_states)

    Attn.forward = _fast_attn_forward
    Attn._hfit_mp31_patched = True

def _patch_gdn(module):
    if os.environ.get("HFIT_PATCH_MP31", "1") != "1":
        return
    import torch
    import torch.nn.functional as F
    mp31 = _get_mp31()
    if getattr(module, "_hfit_mp31_patched", False):
        return

    # Patch GatedDeltaNetAttention.forward: fuse in_proj_qkvz + in_proj_ba into ONE GEMM (zero extra VRAM!)
    # and use zero-copy strided rms_norm_gated_d128_strided + drop einops.rearrange!
    GDN = module.GatedDeltaNetAttention
    _orig_gdn_fwd = GDN.forward

    def _fast_gdn_forward(self, hidden_states: torch.Tensor, output: torch.Tensor):
        if (
            not hasattr(self, "in_proj_qkv")
            and not self.gqa_interleaved_layout
            and self.tp_size == 1
            and hidden_states.device.type == "musa"
            and hidden_states.dtype == torch.bfloat16
            and self.head_v_dim == 128
            and getattr(self.in_proj_qkvz, "bias", None) is None
            and getattr(self.in_proj_ba, "bias", None) is None
            and self.in_proj_qkvz.weight.dtype == torch.bfloat16
            and self.in_proj_ba.weight.dtype == torch.bfloat16
            and self.norm.norm_before_gate
            and self.norm.group_size is None
            and self.norm.bias is None
            and self.norm.activation in ("swish", "silu")
        ):
            fused_w = getattr(self, "_hfit_fused_qkvzba_w", None)
            if fused_w is None:
                wq = self.in_proj_qkvz.weight.data
                wb = self.in_proj_ba.weight.data
                fused_w = torch.cat([wq, wb], dim=0).contiguous()
                n_qkvz = wq.size(0)
                # Point original parameter data to views of fused_w -> ZERO extra VRAM!
                self.in_proj_qkvz.weight.data = fused_w[:n_qkvz]
                self.in_proj_ba.weight.data = fused_w[n_qkvz:]
                self._hfit_fused_qkvzba_w = fused_w

            num_tokens = hidden_states.size(0)
            qkv_size = self.key_dim * 2 + self.value_dim
            z_size = self.value_dim
            hv = self.num_v_heads

            qkvzba = F.linear(hidden_states, fused_w)
            mixed_qkv = qkvzba[:, :qkv_size]
            z_view = qkvzba[:, qkv_size : qkv_size + z_size].view(num_tokens, hv, 128)
            b = qkvzba[:, qkv_size + z_size : qkv_size + z_size + hv].contiguous()
            a = qkvzba[:, qkv_size + z_size + hv :].contiguous()

            core_attn_out = torch.zeros(
                (num_tokens, hv, 128),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
            torch.ops.vllm.gdn_attention_core(
                mixed_qkv, b, a, core_attn_out, self.prefix
            )
            normed_2d = mp31.rms_norm_gated_d128_strided(
                core_attn_out, z_view, self.norm.weight.data, self.norm.eps
            )
            output[:num_tokens], _ = self.out_proj(normed_2d)
            return

        return _orig_gdn_fwd(self, hidden_states, output)

    GDN.forward = _fast_gdn_forward

    _orig_packed = module.fused_recurrent_gated_delta_rule_packed_decode
    def _fast_packed_decode(
        mixed_qkv, a, b, A_log, dt_bias, scale, initial_state, out,
        ssm_state_indices, use_qk_l2norm_in_kernel=False,
    ):
        if (
            use_qk_l2norm_in_kernel
            and mixed_qkv.device.type == "musa"
            and mixed_qkv.dtype == torch.bfloat16
            and initial_state.dtype == torch.float32
            and initial_state.size(-1) == 128
            and initial_state.size(-2) == 128
            and ssm_state_indices.dtype == torch.int32
            and mixed_qkv.stride(-1) == 1
            and a.stride(-1) == 1
            and b.stride(-1) == 1
            and out.is_contiguous()
        ):
            HV = initial_state.size(1)
            H = (mixed_qkv.size(1) - HV * 128) // (2 * 128)
            mp31.gdn_packed_decode(
                mixed_qkv, a, b, A_log, dt_bias, out,
                initial_state, ssm_state_indices, float(scale), H, HV
            )
            return out, initial_state
        return _orig_packed(
            mixed_qkv=mixed_qkv, a=a, b=b, A_log=A_log, dt_bias=dt_bias,
            scale=scale, initial_state=initial_state, out=out,
            ssm_state_indices=ssm_state_indices,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )
    module.fused_recurrent_gated_delta_rule_packed_decode = _fast_packed_decode

    _orig_sigmoid = module.fused_sigmoid_gating_delta_rule_update
    def _fast_sigmoid_update(
        A_log, a, b, dt_bias, q, k, v,
        beta=1.0, threshold=20.0, scale=None, initial_state=None,
        inplace_final_state=True, cu_seqlens=None, ssm_state_indices=None,
        num_accepted_tokens=None, use_qk_l2norm_in_kernel=False, is_kda=False,
    ):
        if (
            use_qk_l2norm_in_kernel
            and not is_kda
            and beta == 1.0
            and threshold == 20.0
            and inplace_final_state
            and initial_state is not None
            and cu_seqlens is not None
            and ssm_state_indices is not None
            and q.device.type == "musa"
            and q.dtype == torch.bfloat16
            and initial_state.dtype == torch.float32
            and q.size(-1) == 128
            and v.size(-1) == 128
            and a.stride(-1) == 1
            and b.stride(-1) == 1
            and cu_seqlens.dtype == torch.int32
            and ssm_state_indices.dtype == torch.int32
        ):
            sc = (q.size(-1) ** -0.5) if scale is None else float(scale)
            qc = q if q.is_contiguous() else q.contiguous()
            kc = k if k.is_contiguous() else k.contiguous()
            vc = v if v.is_contiguous() else v.contiguous()
            out = mp31.gdn_varlen_decode(
                qc, kc, vc, a, b, A_log, dt_bias,
                initial_state, cu_seqlens, ssm_state_indices,
                num_accepted_tokens, sc,
            )
            return out, initial_state
        return _orig_sigmoid(
            A_log=A_log, a=a, b=b, dt_bias=dt_bias, q=q, k=k, v=v,
            beta=beta, threshold=threshold, scale=scale,
            initial_state=initial_state, inplace_final_state=inplace_final_state,
            cu_seqlens=cu_seqlens, ssm_state_indices=ssm_state_indices,
            num_accepted_tokens=num_accepted_tokens,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, is_kda=is_kda,
        )
    module.fused_sigmoid_gating_delta_rule_update = _fast_sigmoid_update

    _orig_conv1d = module.causal_conv1d_update
    def _fast_conv1d_update(
        x, conv_state, weight, bias=None, activation=None,
        conv_state_indices=None, num_accepted_tokens=None,
        query_start_loc=None, max_query_len=-1, pad_slot_id=-1,
        block_idx_last_scheduled_token=None, initial_state_idx=None,
        validate_data=False,
    ):
        if (
            x.device.type == "musa"
            and x.dtype == torch.bfloat16
            and conv_state.dtype == torch.bfloat16
            and weight.dtype == torch.bfloat16
            and weight.ndim == 2
            and weight.size(1) == 4
            and weight.is_contiguous()
            and conv_state.stride(1) == 1
            and x.ndim == 2
            and x.stride(1) == 1
            and conv_state_indices is not None
            and conv_state_indices.dtype == torch.int32
            and activation in ("silu", "swish", True)
            and block_idx_last_scheduled_token is None
            and initial_state_idx is None
        ):
            if query_start_loc is None and num_accepted_tokens is None:
                mp31.causal_conv1d_update_w4_t1(
                    x, conv_state, weight, bias, conv_state_indices, int(pad_slot_id)
                )
                return x
            elif query_start_loc is not None and num_accepted_tokens is not None:
                mp31.causal_conv1d_update_w4_spec(
                    x, conv_state, weight, bias, conv_state_indices,
                    num_accepted_tokens, query_start_loc, int(pad_slot_id)
                )
                return x
        return _orig_conv1d(
            x, conv_state, weight, bias=bias, activation=activation,
            conv_state_indices=conv_state_indices,
            num_accepted_tokens=num_accepted_tokens,
            query_start_loc=query_start_loc,
            max_query_len=max_query_len,
            pad_slot_id=pad_slot_id,
            block_idx_last_scheduled_token=block_idx_last_scheduled_token,
            initial_state_idx=initial_state_idx,
            validate_data=validate_data,
        )
    module.causal_conv1d_update = _fast_conv1d_update
    module._hfit_mp31_patched = True

_HOOKS = {
    "vllm.v1.spec_decode.eagle": _patch_eagle,
    "vllm.model_executor.layers.layernorm": _patch_layernorm,
    "vllm.model_executor.models.qwen3_next": _patch_qwen3_next,
    "vllm.model_executor.layers.mamba.gdn_linear_attn": _patch_gdn,
}

class _HfitMp31Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        fn = _HOOKS.get(fullname)
        if fn is None:
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(fullname)
        finally:
            if _HOOKS:
                sys.meta_path.insert(0, self)
        if spec and spec.loader:
            orig_exec = spec.loader.exec_module
            def _wrapped_exec(module):
                orig_exec(module)
                try:
                    fn(module)
                except Exception as e:
                    print(f"[HFIT_MP31] WARNING patch failed for {fullname}: {e}", file=sys.stderr)
            spec.loader.exec_module = _wrapped_exec
        return spec

if os.environ.get("HFIT_PATCH_MTP", "1") == "1" or os.environ.get("HFIT_PATCH_MP31", "1") == "1":
    sys.meta_path.insert(0, _HfitMp31Finder())
