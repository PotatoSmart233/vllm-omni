# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""A5 test implementations of grouped linear and packed attention only."""

import functools
import logging

import torch
import torch_npu

from vllm_omni.diffusion.models.magi2.layers.native.attention_ops import correct_out_lse_with_sink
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
    return torch_npu.npu_quant_matmul(
        a,
        weight.T,
        scale.view(weight.shape[0], -1, 2).transpose(0, 1),
        scale_dtype=torch_npu.float8_e8m0fnu,
        pertoken_scale=a_scale,
        pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
        output_dtype=torch.bfloat16,
        group_sizes=[1, 1, 32],
        **kwargs,
    )


def grouped_linear(x, *, weight, weight_scale, group_sizes, weight_dtype, act_dtype, scale_alg):
    _trace("grouped_linear", weight_dtype, act_dtype)
    if (weight_dtype, act_dtype) not in (("mxfp4", "fp4"), ("mxfp8", "fp8")):
        raise ValueError("Expected W4A4 or W8A8")
    return torch.cat(
        [
            _linear(part, weight[i], weight_scale[i], weight_dtype, act_dtype, scale_alg)
            for i, part in enumerate(x.split(group_sizes))
        ]
    )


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
