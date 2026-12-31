# MAGI-2 Preview on Ascend 950DT

These clips are model-generated test artifacts for [PR #13310](https://github.com/vllm-project/vllm-omni/pull/13310). We tested stock MindIE-SD 3.3.4 against the upstream code and each PR mode against its [previous run](../review/README.md). Click an MP4 for the output with audio, or open a receipt for the revision, backend, stream properties and hashes.

| Code | Mode | Output | Validation |
| --- | --- | --- | --- |
| `737c4482` | Stock BF16 on main | [MP4](737c4482/bf16-stock/fox.mp4) | [Receipt](737c4482/bf16-stock/receipt.json) · [RGB](737c4482/bf16-stock/frames.sha256) · [PCM](737c4482/bf16-stock/pcm.sha256) · [PTS](737c4482/bf16-stock/timeline.csv) |
| `9258247f` | Stock BF16 | [MP4](9258247f/bf16-stock/fox.mp4) | [Receipt](9258247f/bf16-stock/receipt.json) · [RGB](9258247f/bf16-stock/frames.sha256) · [PCM](9258247f/bf16-stock/pcm.sha256) · [PTS](9258247f/bf16-stock/timeline.csv) |
| `9258247f` | SD fused BF16 | [MP4](9258247f/bf16-fused/fox.mp4) | [Receipt](9258247f/bf16-fused/receipt.json) · [RGB](9258247f/bf16-fused/frames.sha256) · [PCM](9258247f/bf16-fused/pcm.sha256) · [PTS](9258247f/bf16-fused/timeline.csv) |
| `9258247f` | Online W4A4 / W8A8 | [MP4](9258247f/mixed-online/fox.mp4) | [Receipt](9258247f/mixed-online/receipt.json) · [RGB](9258247f/mixed-online/frames.sha256) · [PCM](9258247f/mixed-online/pcm.sha256) · [PTS](9258247f/mixed-online/timeline.csv) |
| `9258247f` | Serialized W4A4 / W8A8 | [MP4](9258247f/mixed-offline/fox.mp4) | [Receipt](9258247f/mixed-offline/receipt.json) · [RGB](9258247f/mixed-offline/frames.sha256) · [PCM](9258247f/mixed-offline/pcm.sha256) · [PTS](9258247f/mixed-offline/timeline.csv) |

## Regression checks

The only prompt was `A fox walks through snow`. The request used seed 42, 30 steps, the 272p preset, 448 × 256, 125 frames, 12.5 fps and 10 seconds. Each service ran with two otherwise idle Ascend 950DT devices at launch, TP=1 and SP=2. Both BF16 paths used rank-local distributed layerwise offload. Both mixed paths used resident experts and packed MXFP8 attention. The serialized path loaded no floating Preview transformer. Each mode ran once with no warmup. Several jobs used different pairs concurrently. No performance comparison is intended.

The acceptance condition for each regression pair was zero differences in the container bytes, every decoded RGB frame, decoded PCM and the presentation timeline. All four modes matched the corresponding previous PR output. Stock BF16 also matched the unmodified main run exactly. The two mixed modes matched each other. Track start and end offsets were 0 ms. For stock 3.3.4, two DLO workers were checked on both revisions. The native BF16 selection message is specific to the PR. Main lacks that log message. Each stock environment imported the installed wheel, with no d256 BF16 API or SD source overlay.

## Decoding

FFmpeg 4.4.2 decoded all frames to RGB24 and stereo AAC to interleaved little-endian float32 PCM. There are 441,000 valid sample pairs and 344 extra AAC padding pairs. `pcm.sha256` includes padding. Different decoder builds can produce different decoded hashes. Compare files with the same decoder. Run the following inside a mode directory.

```bash
sha256sum fox.mp4
ffmpeg -nostdin -v error -xerror -threads 2 -i fox.mp4 -map 0:a:0 -f f32le - | sha256sum
ffmpeg -nostdin -v error -xerror -threads 2 -i fox.mp4 -map 0:v:0 -pix_fmt rgb24 -f rawvideo - |
  python -c 'import sys, hashlib
for frame in iter(lambda: sys.stdin.buffer.read(448*256*3), b""):
    assert len(frame)==448*256*3
    print(hashlib.sha256(frame).hexdigest())' | diff - frames.sha256
```

## Numerical checks

| Test on Ascend 950DT | Reference or gate | Measured |
| --- | --- | --- |
| Fused BF16, main and EMA router bias | Native routed and explicit shared reference, atol and rtol 0.03 | Max absolute errors 0.007813 routed, 0.001953 shared |
| Mixed d256 experts | Cosine > 0.90 vs floating weights | Minimum 0.97047 across routed heads, 0.99792 across nonempty shared groups |
| Grouped linear | Cosine > 0.95 vs floating matmul | 0.98603 MXFP4, 0.99910 MXFP8 |
| Packed MXFP8 attention | Relative L2 < 0.10 vs PyTorch | Maximum 0.05658 across three packed layouts |
| Mixed online vs serialized | Exact routed and shared output agreement | Passed |

The table uses a separate diagnostic repeat of the same 11 tests. A local observer read the test outputs and references at function return. The original uninstrumented run passed independently of the observer.

| Decoded pair at `9258247f` | RGB PSNR | PCM correlation |
| --- | ---: | ---: |
| Native vs fused BF16 | 28.85 dB | 0.99888 |
| Native BF16 vs online mixed | 14.29 dB | 0.11937 |
| Fused BF16 vs online mixed | 14.30 dB | 0.11897 |

PSNR uses the mean squared difference across all RGB24 channels and frames with peak 255. Pearson correlation uses the first 441,000 float32 stereo pairs flattened in interleaved order. These are descriptive comparisons without a cross-precision quality threshold.

The stock and fused BF16 backends are separate comparisons. The online and serialized pair checks storage-path consistency. Generated clips are not independent quality references. The observed timing alignment does not establish semantic synchronization.

## Inputs

The serialized weights were reused from the original validation. The external export harness uses [msModelSlim](https://github.com/Ascend/msmodelslim/tree/240e8d4c87e964078ce7244b914aa69dd92f3dd8/msmodelslim/core/dtype_ops) APIs. The PR consumes serialized shards. Transpose 3-D banks to logical [group, N, K], retain FC1 interleaving and use one E8M0 byte per 32 inputs. Supply UOS exponent bytes from `torch_npu.npu_dynamic_mx_quant(scale_alg=2, dst_type_max=7.25)` to Slim `mxfp4_quantize_sym` and pack E2M1 pairs low nibble first. Use Slim `mxfp8_quantize_dynamic_sym(fmt="e4m3")` for shared weights. Compare every block with the online operators. Recompute the 1,641 blocks with nonzero code discrepancies using CPU Slim, align signed zeros to the online encoding and require matching bytes and scales before saving.

The export contains 56 shards, 108 routed W4 tensors, 200 grouped W4 tensors, 144 shared W8 tensors, 452 scale tensors and 919 other entries. The original export validation checked every shape, dtype, index and shard digest. The source is a local model copy. The following SHA-256 values identify two manifests of relative paths and file hashes sorted by path. The linked receipts include the media hashes. The public bundle contains the original MP4s with audio and sanitized verification records. Weights and raw logs remain private.

- Source manifest, 83 files including codecs and text encoder `cba3f6ff75047d9a54c1724d411a41eb35b003440e51e5fa50d3b1db176242bf`
- Serialized Preview manifest, 58 files including index and config `0c8d5e60a0dc1aabb322a54a0f4fd1308b87cfa1ee785a9f27f1253b3ab3ed6a`

- Upstream `737c4482a5bdd4dd79b146424f46ea1b55512f00`
- Previous PR head `943fc0c2495f994a15ab291edacc9f5287232c83`
- Current PR head `9258247f0ed10b38bcd905f026ffd03e4243dc09`
- Compiled MindIE-SD for the fused and mixed arms `d82eda8123b861ea3e43b3848aa5672799d05830`
