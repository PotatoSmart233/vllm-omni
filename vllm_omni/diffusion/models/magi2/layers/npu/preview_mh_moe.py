# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright (c) 2025-2026 SandAI. All Rights Reserved.

"""Ascend NPU multi-head MoE implementation for MAGI-2 Preview."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from ...common_layers import Magi2GroupedLinear
from ...sd import Magi2MXMethod, bf16_local_moe_ffn
from ..native.mh_moe import Magi2MultiHeadMoEBase, Magi2MultiHeadMoEConfig

if TYPE_CHECKING:
    from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

    from vllm_omni.platforms.npu.quant.mx_weight import GroupedMXWeightSpec

    from ...parallel import Magi2ParallelGroup

SharedPair = tuple[Magi2GroupedLinear, Magi2GroupedLinear]


def _stack(pair: SharedPair, name: str) -> torch.Tensor:
    first, modalities = pair
    return torch.cat((getattr(first, name), getattr(modalities, name))).view(
        1 + modalities.num_experts, first.out_features, -1
    )


class Magi2MultiHeadMoE(Magi2MultiHeadMoEBase):
    """Route in FP32 and fuse the local routed and shared FFNs in MindIE-SD."""

    fuses_shared_experts = True

    def create_grouped_quant_method(self, prefix: str, spec: GroupedMXWeightSpec) -> Magi2MXMethod:
        return Magi2MXMethod(spec, "local_moe_ffn")

    def __init__(
        self,
        config: Magi2MultiHeadMoEConfig,
        *,
        ep_group: Magi2ParallelGroup | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__(config, ep_group=ep_group)
        self.mx_method: Magi2MXMethod | None = None
        if quant_config is not None:
            self.mx_method = quant_config.get_quant_method(self, prefix)
        if self.mx_method is None:
            self._create_unquantized_weights()
            return

        up = (self.local_flatten_num_experts, self.d_expert, self.d_head)
        down = (self.local_flatten_num_experts, self.d_head, self.d_expert)
        for name, shape in (("W_gate", up), ("W_up", up), ("W_down", down)):
            self.mx_method.create_weights(self, name, shape, self.gate.device)

    def forward(
        self,
        x: torch.Tensor,
        *,
        x_shared: torch.Tensor,
        shared_group_sizes: list[int],
        fc1: SharedPair,
        fc2: SharedPair,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x_heads, sizes = self._dispatch_heads(x)
        probs, indices = self._route(x_heads)
        args = dict(
            topk_probs=probs,
            topk_indices=indices.to(torch.int32),
            num_experts=self.num_experts,
            w_gate=self.W_gate,
            w_up=self.W_up,
            w_down=self.W_down,
            x_shared=x_shared,
            w_shared_fc1=_stack(fc1, "weight"),
            w_shared_fc2=_stack(fc2, "weight"),
            shared_group_sizes=shared_group_sizes,
            fused=True,
        )
        if self.mx_method is None:
            routed, shared = bf16_local_moe_ffn()(x_heads, **args)
        else:
            routed, shared = self.mx_method.apply(
                self,
                x_heads,
                **args,
                gate_scale=self.W_gate_scale,
                up_scale=self.W_up_scale,
                down_scale=self.W_down_scale,
                shared_fc1_scale=_stack(fc1, "weight_scale"),
                shared_fc2_scale=_stack(fc2, "weight_scale"),
            )
        if shared is None or shared.shape != x_shared.shape or routed.shape != x_heads.shape:
            raise RuntimeError("Invalid local_moe_ffn routed or shared output shape")
        return self._restore_heads(routed, sizes), shared
