# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Functional A5 stand-in for the proposed mindiesd.magi2 module, for tests only."""

import functools
import logging

import torch
import torch_npu

from vllm_omni.diffusion.models.magi2.layers.native.attention_ops import correct_out_lse_with_sink
from vllm_omni.diffusion.models.magi2.layers.native.mh_moe import swiglu7_pair
from vllm_omni.platforms.npu.quant.kv_quant_npu import get_quant_attention_rotation


@functools.lru_cache
def _trace(op, weight, act):
    logging.getLogger(__name__).warning("TEST ONLY MindIE-SD mock %s weight=%s act=%s", op, weight, act)


def _quant(x, act_dtype, scale_alg):
    dtype = torch_npu.float4_e2m1fn_x2 if act_dtype == "fp4" else torch.float8_e4m3fn
    kwargs = {"scale_alg": scale_alg, "dst_type_max": 7.25} if act_dtype == "fp4" and scale_alg == 2 else {}
    return torch_npu.npu_dynamic_mx_quant(x.contiguous(), dst_type=dtype, **kwargs)


def _linear(x, weight, scale, weight_dtype, act_dtype, scale_alg):
    if not x.shape[0]:
        return x.new_empty((0, weight.shape[0]))
    a, a_scale = _quant(x, act_dtype, scale_alg)
    kwargs = {}
    if act_dtype == "fp4":
        kwargs["x1_dtype"] = torch_npu.float4_e2m1fn_x2
    if weight_dtype == "mxfp4":
        kwargs["x2_dtype"] = torch_npu.float4_e2m1fn_x2
        if weight.untyped_storage().nbytes() != weight.numel():
            weight = weight.clone()
    mixed = weight_dtype == "mxfp4" and act_dtype == "fp8"
    return torch_npu.npu_quant_matmul(
        a,
        weight.T,
        scale.view(weight.shape[0], -1, 2).transpose(0, 1),
        scale_dtype=torch_npu.float8_e8m0fnu,
        pertoken_scale=a_scale,
        pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
        output_dtype=torch.bfloat16,
        group_sizes=[0, 0, 32] if mixed else [1, 1, 32],
        **kwargs,
    )


def grouped_linear(x, *, weight, weight_scale, group_sizes, weight_dtype, act_dtype, scale_alg):
    _trace("grouped_linear", weight_dtype, act_dtype)
    return torch.cat(
        [
            _linear(part, weight[i], weight_scale[i], weight_dtype, act_dtype, scale_alg)
            for i, part in enumerate(x.split(group_sizes))
        ]
    )


def local_moe_ffn(
    x,
    topk_probs,
    topk_indices,
    num_experts,
    *,
    w_gate,
    w_up,
    w_down,
    x_shared,
    w_shared_fc1,
    w_shared_fc2,
    shared_group_sizes,
    fused,
    gate_scale,
    up_scale,
    down_scale,
    shared_fc1_scale,
    shared_fc2_scale,
    weight_dtype,
    act_dtype,
    scale_alg,
):
    """Proposed MX extension of MindIE-SD !1147. Both outputs stay BF16."""
    _trace("local_moe_ffn", weight_dtype, act_dtype)
    if not fused or weight_dtype not in ("mxfp4", "mxfp8"):
        raise ValueError("Expected fused MX local_moe_ffn")
    if topk_probs.dtype != torch.float32 or topk_indices.dtype != torch.int32:
        raise ValueError("Expected FP32 probabilities and int32 expert indices")
    top_k = topk_indices.shape[-1]
    probs = topk_probs.to(x.dtype)
    experts = num_experts
    outputs = []
    for h in range(x.shape[1]):
        rows, row_ids, ends = torch_npu.npu_moe_init_routing_v2(
            x[:, h].contiguous(),
            topk_indices[h],
            active_num=x.shape[0] * top_k,
            expert_num=experts,
            expert_tokens_num_type=0,
            expert_tokens_num_flag=True,
            active_expert_range=[0, experts],
            quant_mode=-1,
            row_idx_type=0,
        )[:3]
        bank = slice(h * experts, (h + 1) * experts)
        args = dict(split_item=2, group_list_type=0, group_type=0, group_list=ends.long())

        def project(tokens, weights, scales, bank=bank, args=args):
            w = weights[bank]
            s = scales[bank]
            if weight_dtype == "mxfp4" and act_dtype == "fp8":
                sizes = torch.diff(args["group_list"], prepend=args["group_list"].new_zeros(1)).tolist()
                return grouped_linear(
                    tokens,
                    weight=w,
                    weight_scale=s,
                    group_sizes=sizes,
                    weight_dtype=weight_dtype,
                    act_dtype=act_dtype,
                    scale_alg=scale_alg,
                )
            a, a_scale = _quant(tokens, act_dtype, scale_alg)
            if act_dtype == "fp4":
                w = w.clone()
                args.update(x_dtype=torch_npu.float4_e2m1fn_x2, weight_dtype=torch_npu.float4_e2m1fn_x2)
            return torch_npu.npu_grouped_matmul(
                x=[a],
                weight=[w.transpose(1, 2)],
                scale=[s.view(experts, w.shape[1], -1, 2).transpose(1, 2)],
                per_token_scale=[a_scale],
                output_dtype=torch.bfloat16,
                scale_dtype=torch_npu.float8_e8m0fnu,
                per_token_scale_dtype=torch_npu.float8_e8m0fnu,
                **args,
            )[0]

        hidden = swiglu7_pair(project(rows, w_gate, gate_scale), project(rows, w_up, up_scale))
        outputs.append(
            torch_npu.npu_moe_token_unpermute(
                permuted_tokens=project(hidden, w_down, down_scale),
                sorted_indices=row_ids.abs(),
                probs=probs[h],
            )
        )

    def shared_ffn(tokens, bank):
        def project_shared(x, weight, scale):
            return _linear(x, weight[bank], scale[bank], weight_dtype, act_dtype, scale_alg)

        gate_up = project_shared(tokens, w_shared_fc1, shared_fc1_scale)
        hidden = swiglu7_pair(gate_up[..., 0::2], gate_up[..., 1::2])
        return project_shared(hidden, w_shared_fc2, shared_fc2_scale)

    shared = shared_ffn(x_shared, 0)
    modality = torch.cat([shared_ffn(part, i + 1) for i, part in enumerate(x_shared.split(shared_group_sizes))])
    return torch.stack(outputs, dim=1), shared + modality


def packed_attention(q, k, v, *, cu_seqlens_q, cu_seqlens_k, sink, softmax_scale, softcap, act_dtype):
    _trace("packed_attention", None, act_dtype)
    if act_dtype != "fp8" or softcap > 0 or not torch.equal(cu_seqlens_q, cu_seqlens_k):
        raise NotImplementedError("Mock requires MXFP8 self-attention without softcap")
    lengths = torch.diff(cu_seqlens_q).tolist()
    pads = [(-n) % 64 for n in lengths]
    ends = []
    total = 0
    for n, pad in zip(lengths, pads):
        total += n + pad
        ends.append(total)

    def align(x):
        return torch.cat(
            [torch.nn.functional.pad(chunk, (0, 0, 0, 0, 0, pad)) for chunk, pad in zip(x.split(lengths), pads)]
        )

    rot = get_quant_attention_rotation(q.device, q.dtype, q.shape[-1])
    q8, qs = _quant(align(q) @ rot, "fp8", 0)
    k8, ks = _quant(align(k) @ rot, "fp8", 0)
    v8, vs = torch_npu.npu_dynamic_mx_quant(align(v), dst_type=torch.float8_e4m3fn, axis=0)
    out, lse = torch_npu.npu_fused_infer_attention_score_v2(
        q8,
        k8,
        v8,
        actual_seq_qlen=ends,
        actual_seq_kvlen=ends,
        input_layout="TND",
        num_query_heads=q.shape[1],
        num_key_value_heads=k.shape[1],
        softmax_scale=softmax_scale,
        query_quant_mode=6,
        key_quant_mode=6,
        value_quant_mode=8,
        dequant_scale_query=qs,
        dequant_scale_key=ks,
        dequant_scale_value=vs,
        query_dtype=torch.float8_e4m3fn,
        key_dtype=torch.float8_e4m3fn,
        value_dtype=torch.float8_e4m3fn,
        dequant_scale_query_dtype=torch_npu.float8_e8m0fnu,
        dequant_scale_key_dtype=torch_npu.float8_e8m0fnu,
        dequant_scale_value_dtype=torch_npu.float8_e8m0fnu,
        out_dtype=q.dtype,
        return_softmax_lse=True,
    )
    parts = []
    for end, length, pad in zip(ends, lengths, pads):
        span = slice(end - length - pad, end - pad)
        log_z = lse[span].squeeze(-1).float()
        adjustment = torch.log1p(-(pad * torch.exp(-log_z)).clamp_max(1 - 1e-6))
        values = (out[span].float() * torch.exp(-adjustment).unsqueeze(-1)).to(q.dtype)
        parts.append(correct_out_lse_with_sink(values, (log_z + adjustment).T, sink)[0])
    return torch.cat(parts)
