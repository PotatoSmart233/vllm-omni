# MAGI-2 Preview on Ascend · PR #13310

These historical runs cover only the two revisions below. The second commit changed a configuration test. Later PR revisions require separate validation.

| Revision | Commit |
| --- | --- |
| Before | `342a664bbc27b9bfc3038eb97cacaccead4e13e6` |
| After | `067a7727d99effa8df914f92508d64f46819fda4` |

## Compare the clips

The MP4, timeline and decoded RGB and PCM hashes matched byte for byte across revisions within each mode. The online and offline mixed runs also matched each other. The BF16 output differed from the mixed output.

| Mode | Before | After |
| --- | --- | --- |
| BF16 | [MP4](342a664b/bf16/fox.mp4) · [Timing](342a664b/bf16/timeline.csv) · [Record](342a664b/bf16/evidence.txt) | [MP4](067a7727/bf16/fox.mp4) · [Timing](067a7727/bf16/timeline.csv) · [Record](067a7727/bf16/evidence.txt) |
| Mixed online | [MP4](342a664b/mixed-online/fox.mp4) · [Timing](342a664b/mixed-online/timeline.csv) · [Record](342a664b/mixed-online/evidence.txt) | [MP4](067a7727/mixed-online/fox.mp4) · [Timing](067a7727/mixed-online/timeline.csv) · [Record](067a7727/mixed-online/evidence.txt) |
| Mixed offline | [MP4](342a664b/mixed-offline/fox.mp4) · [Timing](342a664b/mixed-offline/timeline.csv) · [Record](342a664b/mixed-offline/evidence.txt) | [MP4](067a7727/mixed-offline/fox.mp4) · [Timing](067a7727/mixed-offline/timeline.csv) · [Record](067a7727/mixed-offline/evidence.txt) |

The earlier BF16 control was rerun on the before revision. Both earlier mixed clips come from saved runs on that revision.

## Run settings

Each request used the prompt “A fox walks through snow”, seed 42 and 30 steps on two Ascend 950DT devices with SP 2, Ulysses degree 2 and TP 1. Each 10-second MP4 contains 125 H.264 frames at 448 × 256 and 12.5 fps, plus 44.1 kHz stereo AAC.

BF16 used rank-local layerwise offload. Both mixed runs used routed W4A4, shared W8A8 and MXFP8 attention. The online path quantized at load time. The offline path loaded prequantized weights without a floating-point Preview checkpoint mounted.

## Read the records

Each `evidence.txt` lists the observed kernels, applicable scale settings, media checks and SHA-256 digests. Compare the digest of `fox.mp4` with `sha256_fox.mp4`. The sibling `frames.sha256` lists one digest per decoded RGB24 frame in order. The digest in `pcm.sha256` covers the entire interleaved float32 little-endian audio decode.

Both tracks start at 0 s and end at 10 s. The decoded audio timeline includes 344 padding samples per channel beyond the 441,000 valid samples, about 7.8 ms. The checks measure timestamp continuity and track alignment. They do not assess whether sounds match visible actions. One request per mode and revision cannot establish performance or general output quality.
