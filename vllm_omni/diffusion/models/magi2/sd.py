# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""MAGI-2's MindIE-SD boundary. Only local weight storage belongs to Omni."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

import torch
from torch import nn
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase

from vllm_omni.platforms import current_omni_platform

if TYPE_CHECKING:
    from vllm_omni.platforms.npu.quant.mx_weight import GroupedMXWeightSpec


def sd_op(name: str, *, module: str = "mindiesd.magi2"):
    """Resolve lazily so other platforms and checkpoint tooling need no MindIE-SD."""
    try:
        op = getattr(import_module(module), name)
    except (ImportError, AttributeError) as exc:
        raise RuntimeError(f"MAGI-2 Preview on Ascend requires MindIE-SD with {module}.{name}") from exc
    if not callable(op):
        raise RuntimeError(f"Expected a callable {module}.{name}")
    return op


def bf16_local_moe_ffn():
    """MindIE-SD !1147 exposes the forced-fusion API only in this internal module."""
    return sd_op("local_moe_ffn", module="mindiesd.layers._local_moe_ffn")


def check_bf16_local_moe_ffn() -> None:
    """Verify the Ascend 950 operator before allocating the Preview transformer."""
    try:
        bf16_local_moe_ffn()
        check = sd_op("_check_kernel_availability", module="mindiesd.layers._local_moe_ffn")
    except RuntimeError as exc:
        raise RuntimeError(
            "MAGI-2 Preview BF16 requires the MindIE-SD !1147 build with local_moe_ffn. "
            "See recipes/SandAI/MAGI-2-preview/MAGI-2-preview-NPU.md for the Ascend 950 setup."
        ) from exc
    error = check()
    if error is not None:
        raise RuntimeError(f"MAGI-2 Preview BF16 local_moe_ffn is unavailable: {error}")


class Magi2MXMethod(QuantizeMethodBase):
    """Allocate packed shards directly and convert floating rows as they arrive."""

    def __init__(self, spec: GroupedMXWeightSpec, op: str) -> None:
        if (spec.method, spec.act_quant) not in (("mxfp4", "fp4"), ("mxfp8", "fp8")):
            raise NotImplementedError(
                f"MAGI-2 {op} does not support {spec.method} weights with {spec.act_quant} activations"
            )
        self.spec = spec
        self.op = op
        self.shapes: dict[str, tuple[int, ...]] = {}

    def create_weights(self, layer: nn.Module, name: str, shape: tuple[int, ...], device=None) -> None:
        data_shape, scale_shape = self.spec.storage_shapes(shape)
        data = torch.empty(data_shape, dtype=self.spec.weight_dtype, device=device)
        scale = torch.empty(scale_shape, dtype=torch.uint8, device=device)
        layer.register_parameter(name, nn.Parameter(data, requires_grad=False))
        layer.register_parameter(name + "_scale", nn.Parameter(scale, requires_grad=False))
        self.shapes[name] = shape

    @torch.no_grad()
    def load_online(self, layer: nn.Module, name: str, tensor: torch.Tensor) -> None:
        if tensor.ndim == 3:
            tensor = tensor.transpose(-1, -2)
        if tuple(tensor.shape) != self.shapes[name]:
            raise ValueError(f"Invalid MAGI-2 logical shape for {name}: {tensor.shape}, expected {self.shapes[name]}")
        target = getattr(layer, name)
        device = current_omni_platform.get_torch_device() if target.is_cpu else target.device
        weight, scale = self.spec.prepare(tensor.to(device))
        target.copy_(weight)
        getattr(layer, name + "_scale").copy_(scale)

    def apply(self, layer: nn.Module, x: torch.Tensor, **kwargs) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        return sd_op(self.op)(
            x,
            weight_dtype=self.spec.method,
            act_dtype=self.spec.act_quant,
            scale_alg=self.spec.scale_alg,
            **kwargs,
        )
