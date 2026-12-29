# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Exercise the proposed SD contract with real MX operands on an Ascend 950."""

import sys

import pytest
import torch

pytest.importorskip("torch_npu")

from tests.diffusion.models.magi2 import mock_mindiesd
from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.models.magi2.attention import VarlenHandler, packed_attention_with_sink
from vllm_omni.diffusion.models.magi2.common_layers import Magi2GroupedLinear, ModalityDispatcher
from vllm_omni.diffusion.models.magi2.configuration_magi2 import Magi2MoEConfig, Magi2PreviewConfig
from vllm_omni.diffusion.models.magi2.layers.native.attention_ops import torch_varlen_attention_with_sink
from vllm_omni.diffusion.models.magi2.layers.native.mh_moe import Magi2MultiHeadMoE as NativeMoE
from vllm_omni.diffusion.models.magi2.modeling_magi2 import Magi2PreviewTransformer
from vllm_omni.diffusion.models.magi2.parallel import Magi2ParallelGroup
from vllm_omni.quantization.factory import build_quant_config

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model, *hardware_marks(res={"npu": "A5"}, num_cards=1)]


@pytest.fixture(autouse=True)
def mock_sd(monkeypatch):
    monkeypatch.setitem(sys.modules, "mindiesd.magi2", mock_mindiesd)


@pytest.mark.parametrize("method", ["mxfp4", "mxfp8"])
@torch.no_grad()
def test_mx_forward(method):
    config = build_quant_config(method)
    group = Magi2ParallelGroup(None, 1, 0)
    linear = Magi2GroupedLinear(
        256, 24, num_experts=3, quant_config=config, prefix="proj", device="npu", tp_group=group
    )
    torch.manual_seed(101)
    x = torch.randn(87, 256, dtype=torch.bfloat16, device="npu")
    w = torch.randn(72, 256, dtype=x.dtype, device=x.device) * 0.02
    linear.mx_method.load_online(linear, "weight", w)
    cpu = Magi2GroupedLinear(256, 24, num_experts=3, quant_config=config, prefix="proj", device="cpu", tp_group=group)
    cpu.mx_method.load_online(cpu, "weight", w.cpu())
    assert torch.equal(cpu.weight.view(torch.uint8), linear.weight.view(torch.uint8).cpu())
    assert torch.equal(cpu.weight_scale, linear.weight_scale.cpu())
    dispatcher = ModalityDispatcher(torch.tensor([0] * 50 + [2] * 37, device=x.device), 3)
    result = linear(x, dispatcher)
    expected = torch.cat([x[:50] @ w[:24].T, x[50:] @ w[-24:].T])
    assert torch.cosine_similarity(result.float().flatten(), expected.float().flatten(), dim=0) > 0.95


@torch.no_grad()
def test_packed_mxfp8_sink():
    torch.manual_seed(42)
    q, k, v = torch.randn(3, 145, 4, 128, dtype=torch.bfloat16).unbind()
    sink = torch.randn(1, 4)
    cu = torch.tensor([0, 66, 145], dtype=torch.int32)
    ref = torch_varlen_attention_with_sink(q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu, sink=sink)
    out = packed_attention_with_sink(q.npu(), k.npu(), v.npu(), VarlenHandler(cu, cu), sink=sink.npu(), mxfp8=True)
    assert out.shape == q.shape and out.dtype == q.dtype
    assert (out.cpu().float() - ref.float()).norm() / ref.float().norm() < 0.1


@pytest.mark.parametrize("method", ["mxfp4", "mxfp8"])
@torch.no_grad()
def test_local_moe_ffn_roundtrip(method):
    torch.manual_seed(30)
    config = Magi2PreviewConfig(
        num_layers=1,
        hidden_size=256,
        head_dim=128,
        num_query_groups=2,
        multimodal_layers=(0,),
        moe=Magi2MoEConfig(
            num_heads=2,
            num_experts=4,
            top_k=2,
            layers=(0,),
            expert_intermediate_size=256,
            shared_expert_intermediate_size=128,
            modality_shared_expert_intermediate_size=128,
        ),
    )
    ref = Magi2PreviewTransformer(config)
    for param in ref.parameters():
        param.normal_(std=0.02)
    online = Magi2PreviewTransformer(config, quant_config=build_quant_config(method)).to("npu")
    loaded = online.load_weights(ref.state_dict().items())
    assert loaded == set(online.state_dict())
    source = ref.layers[0].mlp.moe_mlp.W_gate
    expert = online.layers[0].mlp.moe_mlp
    packed, scales = expert.mx_method.spec.prepare(source.npu().transpose(-1, -2))
    assert expert.W_gate.dtype == packed.dtype
    assert torch.equal(expert.W_gate.view(torch.uint8), packed.view(torch.uint8))
    assert torch.equal(expert.W_gate_scale, scales)
    x = torch.randn(32, 256, dtype=torch.bfloat16, device="npu")
    shared_x = torch.randn_like(x)
    dispatcher = ModalityDispatcher(torch.tensor([0] * 13 + [2] * 19, device="npu"), 3)
    output, shared = online.layers[0].mlp.run_experts(shared_x, x, dispatcher)
    offline = Magi2PreviewTransformer(
        config, quant_config=build_quant_config(method, **{f"is_checkpoint_{method}_serialized": True})
    ).to("npu")
    offline.load_weights(reversed(list(online.state_dict().items())))
    actual = offline.layers[0].mlp.run_experts(shared_x, x, dispatcher)
    torch.testing.assert_close(actual, (output, shared), atol=0, rtol=0)

    ref_layer = ref.layers[0].mlp
    native = NativeMoE(expert.config)
    native.load_state_dict(ref_layer.moe_mlp.state_dict())
    oracle = native(x.cpu()).to("npu")
    expected_shared = ref_layer.to("npu")._shared_experts(shared_x, dispatcher)
    for span in (slice(0, 13), slice(13, 32)):
        assert (
            torch.cosine_similarity(shared[span].float().flatten(), expected_shared[span].float().flatten(), dim=0)
            > 0.9
        )
    assert shared.dtype == output.dtype == torch.bfloat16
    by_head = torch.cosine_similarity(
        output.float().reshape(32, 2, -1).transpose(0, 1).flatten(1),
        oracle.float().reshape(32, 2, -1).transpose(0, 1).flatten(1),
        dim=1,
    )
    assert (by_head > 0.9).all(), by_head
