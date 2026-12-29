---
title: Diffusion Model Integration
kind: module
status: draft
owners:
  - "@fhfuih"
  - "@Bounty-hunter"
  - "@wtomin"
  - "@RuixiangMa"
  - "@timzsu"
primary_code_paths:
  - vllm_omni/diffusion/models/**
  - vllm_omni/diffusion/model_loader/**
primary_code_path_owners:
  # Additional owner for model pipelines, not the shared loader
  - paths:
      - vllm_omni/diffusion/models/**
    owners:
      - "@wtz2333"
related_code_paths:
  - vllm_omni/diffusion/layers/**
  - vllm_omni/diffusion/lora/**
  - vllm_omni/diffusion/utils/**
depends_on:
  - diffusion_runtime.md
  - ../input_output_modality_contracts.md
validation_paths:
  - tests/diffusion/models/**
  - tests/diffusion/model_loader/**
  - tests/diffusion/layers/**
  - tests/diffusion/lora/**
upstream_refs:
  - diffusers.DiffusionPipeline
last_reviewed: 2026-07-16
---

# Diffusion model integration

Diffusion model integration owns pipeline contracts, registration, checkpoint
loading, adapters, shared layers, and model-specific processing.

## Candidate invariants

### DIFF-MODEL-INV-001: Pipelines implement one runtime contract

**Rule:** A pipeline MUST declare its supported modalities, configuration,
inputs, outputs, loading path, and runtime capabilities (including its
merged-LoRA capability via `SupportsMergedLoRA` or an explicit registry entry in
`vllm_omni/lora/capability.py`).

### DIFF-MODEL-INV-002: Registration is the selection boundary

**Rule:** Runtime code MUST select model implementations through the registry or
loader contract rather than scattered model-name conditionals.

### DIFF-MODEL-INV-003: Model code does not schedule requests

**Rule:** Pipeline code MUST NOT own admission, batching, cancellation, or
cross-stage routing.

### DIFF-MODEL-INV-004: Shared behavior stays shared

**Rule:** Model directories SHOULD contain only genuine model differences.

### DIFF-MODEL-INV-005: Rank-local work stays in step

**Rule:** A pipeline that runs work on a subset of ranks MUST publish that
work's failure to every rank before the next collective, so that no rank
waits on a collective whose peer has already left. The publication reaches
the peers only while every rank that ran the work can still get to the
publication point.

**Why:** The failure is not reported, it is only felt by the peers. The rank
that failed returns to its caller, while its peers block in the next
collective until the collective timeout expires, or - when the failed rank's
process has already died - continue with an empty payload and report
success. The process stays alive and keeps answering health checks, so the
server keeps dispatching work that cannot finish, and every later request
fails for the same reason.

**How to apply:** Wrap rank-local work in a try, publish the exception through
the pipeline's rank-failure helper, and call that helper on every rank
immediately after the rank-local work and before the next collective. The
helper is itself a collective, so every rank must call it even when it did no
rank-local work; a rank that skips it desynchronizes the group.

The publication is not unconditional. A failure that happens while a peer is
still inside a collective strands that peer: the peer blocks in the collective
until the timeout and never reaches the publication point, so the failure
stays unreported. The same holds when the failing rank skips a collective its
peers still have to run. A pipeline that has to publish such a failure has to
exchange the peers' status before they enter the collective they would
otherwise block in.

MiniMax-H3's `encode_prompt` runs the text encoder on the first
`text_encoder_tp_size` DiT ranks and broadcasts the result to the others. The
preparation step already published its failures this way, but the encoder
forward did not, so an encoder operator failure on rank 0 left the other
ranks in the broadcast without the failure.

The publishing helper has to match the set of ranks that ran the work. A
rank-0-only broadcast carries rank 0's failure and ignores every other rank's
payload, so it is the wrong helper as soon as more than one rank runs the
work: with `text_encoder_tp_size > 1` a non-zero encoder rank can fail while
rank 0 succeeds, and the rank-0 broadcast drops that failure. The surviving
ranks then enter the output broadcast, which every DiT rank has to join,
without the failure: they either wait there until the collective times out
or, when the failed rank's process has already died, continue with an empty
payload. That is the same divergence as the rank-0 case, not a smaller one.
When the failing rank is not fixed, the helper has to collect the per-rank
failure status and let every rank raise the same failure.

The encoder's own collectives limit what the publication can reach. With
`text_encoder_tp_size == 1` the encoder has no peer, so every failure of the
encoder work is publishable. With more than one encoder rank only a failure
that happens after the encoder ranks have completed their last internal
collective reaches the peers; a failure that strands a peer inside one of
those collectives, or between two of them, is not published.

## Safe-change guide

Test registry selection, checkpoint loading, minimal inference, input and output
contracts, and every declared optional capability.

Qwen-Image-Edit-Plus initializes its Qwen2.5-VL encoder on CPU before sharding
and moving it to the execution device. Its non-persistent FP32 RoPE frequency
buffers must match Diffusers' CPU initialization: computing them on the
accelerator can change BF16 conditioning and image accuracy. The DiT retains
the loader's device context and the selected compilation and attention modes.

HunyuanImage3 uses `OmniDiffusionConfig.revision` for model configuration,
generation configuration, tokenizer, and weight loading, including preprocessing.
The shared-weight runtime pins remote loads to the commit resolved by AR;
local checkpoint directories must remain immutable throughout the session.

MiniMax-H3-Image resolves all requested release assets from the Hub, including
the PDD configuration and fused heads, tokenizer, processor, and VAE. Finding
`model_index.json` in a cold or partially populated cache does not establish
that these other required assets are available.

## Regenerate IC

IC owns its Ref2VA checkpoint, HyperFlow endpoints, silence and window schedule.
It shares the H3 draft, token budget, denoise and decode paths with the FL2VA
refiner. Both the draft and aligned output count toward each window's budget.
For variable-length MP4s, IC blends matching frames before the shared encoder
and copies AAC once. The HTTP layer passes `output_size` separately from `size`.

## HunyuanImage3 AR KV token identity

The HunyuanImage3 AR-to-DiT bridge carries the original prompt and generated
token IDs alongside display text. Scheduler preparation and worker execution
use those generated IDs for CoT sections, then build the uncached image suffix
with the existing template. Decoding and re-encoding generated text is not an
identity operation, even when the token count stays the same.

Before importing AR KV, the conditional prefix must match the original AR
sequence token by token. Dense reuse is bounded by the actual key and value
coverage of every decoder layer; native transfer uses confirmed computed-token
coverage. The closing CoT token remains outside the reused prefix. Dropping
cached thought tokens or receiving incomplete image/CFG coverage is rejected
before injection. Full recomputation can still drop thoughts. Standalone text
requests and AR outputs without a completed CoT retain their template path.

## Shared RMSNorm residual precision on NPU

The shared `RMSNorm.forward_npu` uses `torch_npu.npu_add_rms_norm` when `x`
and `residual` have the same dtype. With different dtypes, it materializes
`residual + x` using PyTorch's dtype promotion, then calls `npu_rms_norm`
with gamma converted to the sum's dtype. The returned residual and normalized
output preserve the promoted dtype.

Selection is automatic. Matching BF16 inputs use fusion, which can normalize
the sum before BF16 rounding; this policy does not enforce the native rounding
boundary for that case. Calls without a residual still use `npu_rms_norm`.

## MAGI-2 Preview on Ascend with MindIE-SD

On Ascend 950 the BF16 path calls the internal
[MindIE-SD !1147 implementation](https://github.com/Ascend/MindIE-SD/blob/89a82851b38083218c8f8e2f9347e84822f3af79/mindiesd/layers/_local_moe_ffn.py#L671-L718)
in `mindiesd.layers._local_moe_ffn` with `fused=True`. The build needs
the Ascend 950 kernel, ACLNN library and PyTorch registration. The
3.3.4 wheel predates this operator. Missing operators and kernel errors
propagate to the caller. Quantized calls use the proposed
`mindiesd.magi2` namespace. The SD build must supply the quantized
`local_moe_ffn` entry point for any MX expert layer. Missing MX operators
raise an error without falling back to BF16 or a native MoE implementation.

Omni owns checkpoint parsing, weight preparation, modality order,
FP32 routing, Ulysses and inter-rank reductions. SD owns all activation
quantization, local expert execution and temporary storage. Operations
consume read-only inputs on the current device and stream. Preserve
token order and return BF16 outputs. Packed FP4 slices with nonzero
storage offsets must address the correct bank.

### Precision and storage

Both `Magi2GroupedLinear` and the NPU MH-MoE layer use
`create_grouped_quant_method(prefix, spec)` to construct `Magi2MXMethod`.
It checks the requested weight and activation pair against the MX
policies below before allocating weights or calling MindIE-SD.
When parameters reside on CPU during loading, each floating local shard
is quantized on the worker's current NPU. The loader copies the packed
weights and scales back to the CPU parameters. Serialized loading skips
this conversion. With an explicit skip list, grouped linear resolves
its SD operation on first use so a skipped projection needs no MX kernel.

| Preview policy | `weight_dtype` | `act_dtype` | Weight source |
| --- | --- | --- | --- |
| BF16 or skipped MoE | Omitted | Omitted | BF16, no scales |
| `mxfp4` | `mxfp4` | `fp4` | Online or serialized |
| `mxfp8` | `mxfp8` | `fp8` | Online or serialized |

Use the [grouped weight contract](../../feature/quantization.md#grouped-mx-weight-preparation-on-ascend)
for the last two logical matrix axes `[N, K]`. Local K must be divisible
by 64. MXFP4 is uint8 `[..., N, K/2]` with E2M1 pairs in Ascend dynamic
MX order. MXFP8 is float8_e4m3fn `[..., N, K]`. Both use uint8 E8M0
scales `[..., N, K/32]`, one per 32 consecutive K values. The scale
axis is flat. SD can view adjacent scales as pairs for its kernels.
`scale_alg` is 0 for standard MX or 2 for FP4 UOS with maximum 7.25.
It applies to online W4 preparation and SD's FP4 activation quantizer.
Use the standard algorithm for FP8 activations. Serialized bytes never
undergo weight requantization. For either method, first select the
rank-local rows and columns. Online conversion transposes floating
expert matrices to logical [N, K] before quantizing. Offline expert
weights already use that orientation. Row-parallel slicing uses K/2
for stored W4, K for stored W8, and K/32 for both scale tensors.

### Modality projections

```python
grouped_linear(x, *, weight, weight_scale, group_sizes, weight_dtype,
               act_dtype, scale_alg) -> Tensor
```

- `x` is BF16 `[T, K]` sorted by modality. `group_sizes` is a Python
  list of G nonnegative lengths summing to T. G is 1 or 3. An empty
  group consumes no tokens and keeps its original weight index.
- `weight` and `weight_scale` have leading dimension G. Logical output
  width N is local to the TP rank. Apply each bias-free linear to its
  segment. Return `[T, N]`. Omni reduces row-parallel outputs.
- The linear gate projection can have only 24 output columns before TP.
  The Q, K and V output rows and their scales are sliced separately.

### Fused multi-head MoE

The BF16 call uses the following arguments. The outputs are separate
because only the routed branch needs the inverse head exchange.

```python
out_routed, out_shared = local_moe_ffn(
    x, topk_probs, topk_indices, num_experts,
    w_gate=w_gate, w_up=w_up, w_down=w_down,
    x_shared=x_shared, w_shared_fc1=w_shared_fc1, w_shared_fc2=w_shared_fc2,
    shared_group_sizes=shared_group_sizes, fused=True,
)
```

- `x` and `out_routed` are BF16 `[S, H, 256]`. H is the number of local
  heads, including any padding. Omni computes FP32 sigmoid scores
  independently per head. The main or EMA bias affects selection only.
  The selected unbiased scores are L1-normalized and scaled by 4.9.
  Pass the resulting FP32 `topk_probs` and int32 `topk_indices` as
  `[H, S, 6]`, with indices local to each head's 256 experts.
- BF16 gate/up weights use `[H*E, 256, 1280]`, down uses
  `[H*E, 1280, 256]`. Pass no MX arguments for this call.
- `x_shared` and `out_shared` are BF16 `[M, 3072]`. M counts local
  modality-sorted tokens. S counts tokens after head dispatch and can
  differ from M. The three sizes are in video, audio, text order and
  sum to M. Empty groups retain their weight slots. The BF16 kernel
  requires a nonempty shared input. A routed-only call would disable fusion.
- Stack the global shared expert first, followed by the three modality
  banks. BF16 FC1 uses `[4, 2560, 3072]` with alternating gate/up rows,
  FC2 uses `[4, 3072, 1280]`. Keep these projections unsharded under TP.
  SD returns their combined result. Add it once after the routed
  merge projection and its TP reduction.
- The proposed MX overload `mindiesd.magi2.local_moe_ffn` uses the
  same inputs and two outputs, plus `weight_dtype`, `act_dtype`,
  `scale_alg`, `gate_scale`, `up_scale`, `down_scale`,
  `shared_fc1_scale` and `shared_fc2_scale`. All five banks use
  the same precision. Use logical [N, K] packing for each MX weight,
  including gate/up [1280, 256] and down [256, 1280]. Each has
  its own E8M0 scales. SD quantizes inputs and clamped SwiGLU7
  outputs internally. It owns token dispatch and weighted aggregation.
  This extension is a proposal and is absent from !1147.

### Packed MXFP8 attention

```python
packed_attention(q, k, v, *, cu_seqlens_q, cu_seqlens_k, sink,
                 softmax_scale, softcap, act_dtype) -> Tensor
```

Q/K/V arrive in BF16 TND layout after Ulysses exchange. Preview uses
self-attention with D = 128 and 24 heads before partitioning. The CPU
int32 cumulative length vectors include the leading zero and final token
count. Sequences can be uneven and unaligned. Return the query shape.
Use noncausal attention, `softmax_scale = D**-0.5`, `softcap=-1`
(disabled), and `act_dtype="fp8"` for MXFP8 Q/K/V. SD owns rotation,
scales, and any padding correction. Preserve independent sequence
boundaries. Optional `sink[num_sink, local_query_heads]` adds logits
with zero values to the softmax denominator. MAGI-2 has no persistent KV cache.

### Validation of BF16 and the proposed MX extension

The BF16 NPU test requires the real !1147 kernel. The MX weight tests
exercise online packing and offline restoration independently of SD.
Only the grouped linear and packed attention NPU tests inject the test
implementations from `tests/diffusion/models/magi2/mock_mindiesd.py`.
Do not mount that file over an installed SD package.

The CPU tests inspect the MX call arguments and error propagation without
performing expert computation. The NPU test `test_sd_mx_local_moe_ffn`
calls the installed SD extension and compares both precision modes with
a native reference. It skips when the extension module is absent. An
installed extension missing the required operator fails the test.

```bash
pytest -q tests/diffusion/models/magi2/test_sd_quant_config.py
pytest -q tests/diffusion/models/magi2/{test_sd_local_moe_npu,test_sd_mx_npu}.py
```

## MAGI-2 TurboVAE on Ascend

Acceleration requires a MindIE-SD build that includes
[MindIE-SD !1174](https://gitcode.com/Ascend/MindIE-SD/merge_requests/1174).
The older `mindiesd==3.3.4` CPython 3.12 aarch64 wheel lacks
`channel_rms_norm_act`. Installations without this operator use PyTorch.

With a compatible build, eager NPU inference calls
`channel_rms_norm_act(..., fused=None)` automatically. MindIE-SD selects
the fused kernel or its PyTorch implementation for each call. The kernel
targets BF16 NCTHW tensors with 64, 128, 256 or 512 channels. It rounds
normalized values to BF16 before optional SiLU or ReLU. Small numerical
differences are possible.

The decoder keeps its original PyTorch path when the operator cannot be
imported, on other devices, with gradients enabled and during `torch.compile`
tracing. Errors from the operator propagate.

## Weight reloading

Pipelines that support live RL weight updates opt in with
`supports_weight_reload`. The shared loader integration records upstream vLLM
reload metadata before external checkpoint loading and postprocessing. Their
`load_weights` implementation must dispatch through parameter weight loaders so
upstream WTE can track layer completion and preserve live storage. See the
[weight-transfer contract](../../feature/weight_transfer.md#diffusion-loading-contract)
for support limits and validation requirements.

## Exact conditioning projection reuse

Models with repeated conditioning projections can use `ExactProjectionCache`
from `vllm_omni.diffusion.cache`. It stores actual projection outputs for identical
conditioning tensors and unchanged weights, with a byte budget and TP-wide hit
coordination. It has no model names, sampling schedules, projection layouts, or
artifact formats built in. MiniMax-H3 is its first model integration.

Keep one cache per model instance and prepare each conditioning tensor once
before its projections. For a leaf linear with fixed SiLU preprocessing:

```python
from torch.nn.functional import silu

from vllm_omni.diffusion.cache import ExactProjectionCache

cache = ExactProjectionCache(max_bytes=256 * 1024**2)

# Inside an inference forward, with gradients disabled:
cache.prepare(conditioning)
modulation = cache.project(
    "block.0.modulation",
    projection,
    conditioning,
    lambda: projection(silu(conditioning)),
)
```

The original computation must depend only on the supplied conditioning tensor,
the leaf projection's weights/buffers, and fixed preprocessing. Include prompt,
guidance, modality, or other request-dependent conditioning in the actual input;
a timestep-only key is unsafe when those affect the result. Do not mutate the
input between `prepare` and `project`, or modify outputs returned on cache hits.
Use separate cache instances for concurrent forwards with different inputs.

Call `clear()` when loading or switching adapters, changing projection behavior,
or moving the model. Weight-version checks invalidate individual entries.
Compilation, gradient-enabled execution, projection hooks, and unversioned
inference weights use the original computation. Validate cold/warm parity,
invalidation, and rank-local misses when integrating another model.
Hook checks include global hooks and hooks on wrapped submodules. Numerical
settings are captured at each projection call, so entering an autocast context
after `prepare()` cannot reuse an output from a different precision.

Validated offline results can be supplied through `_lookup_precomputed()`;
this extension is consulted only at TP1 on runtime-cache misses. Artifact
validation, weight binding, and model-specific layouts remain in the adapter.
H3's adapter retains its main/Ref2VA sidecars and their eager-only admission.

The cache retains projection results and leaves all original weights available.
It does not reduce weight residency or cancel layerwise prefetch. A future
integration that skips weight transfers must coordinate with `OffloadPlan`
before prefetch and provide a safe miss path; moving weight storage currently
causes conservative cache invalidation.
