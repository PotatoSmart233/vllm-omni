# MAGI-2 Preview on Ascend 950DT

Compare the preceding PR 2 head `401596914c500cdb3b44c9a1b916a79b4edb7ff1` with `943fc0c2495f994a15ab291edacc9f5287232c83`. The [earlier comparison](../README.md) includes the `067a7727` fused BF16 and mixed controls.

| Mode | 40159691 | 943fc0c2 |
| --- | --- | --- |
| Native BF16 · MindIE-SD 3.3.4 | [MP4](40159691/bf16-stock/fox.mp4) · [Timing](40159691/bf16-stock/timeline.csv) · [Receipt](40159691/bf16-stock/evidence.txt) | [MP4](943fc0c2/bf16-stock/fox.mp4) · [Timing](943fc0c2/bf16-stock/timeline.csv) · [Receipt](943fc0c2/bf16-stock/evidence.txt) |
| Fused BF16 | [MP4](40159691/bf16-fused/fox.mp4) · [Timing](40159691/bf16-fused/timeline.csv) · [Receipt](40159691/bf16-fused/evidence.txt) | [MP4](943fc0c2/bf16-fused/fox.mp4) · [Timing](943fc0c2/bf16-fused/timeline.csv) · [Receipt](943fc0c2/bf16-fused/evidence.txt) |
| Online W4A4 / W8A8 | [MP4](40159691/mixed-online/fox.mp4) · [Timing](40159691/mixed-online/timeline.csv) · [Receipt](40159691/mixed-online/evidence.txt) | [MP4](943fc0c2/mixed-online/fox.mp4) · [Timing](943fc0c2/mixed-online/timeline.csv) · [Receipt](943fc0c2/mixed-online/evidence.txt) |
| Offline W4A4 / W8A8 | [MP4](40159691/mixed-offline/fox.mp4) · [Timing](40159691/mixed-offline/timeline.csv) · [Receipt](40159691/mixed-offline/evidence.txt) | [MP4](943fc0c2/mixed-offline/fox.mp4) · [Timing](943fc0c2/mixed-offline/timeline.csv) · [Receipt](943fc0c2/mixed-offline/evidence.txt) |

## Verification

Each request used the prompt “A fox walks through snow”, seed 42, 30 steps, two Ascend 950DT devices with SP=2 and TP=1, 448 × 256, 125 frames at 12.5 fps and stereo 44.1 kHz AAC. Both tracks present from 0 to 10 seconds. The 344 extra decoded AAC samples per channel are padding. Playback timing does not establish whether sounds match the depicted actions.

Stock BF16 used the installed MindIE-SD 3.3.4 wheel with no development mount. Both workers selected native NPU BF16 MoE. The other three modes used the d256 build at `d82eda8123b861ea3e43b3848aa5672799d05830`. Both BF16 modes used rank-local layerwise offload. The mixed modes used W4A4 routed experts, W8A8 shared experts and MXFP8 attention. Offline runs mounted serialized Preview weights and floating auxiliary components.

The MP4s include the original audio. Each receipt includes file hashes and selected verification events. FFmpeg 4.4.2-0ubuntu0.22.04.1 decoded the files. Each line of `frames.sha256` hashes one decoded RGB24 frame. The `pcm.sha256` value hashes the complete interleaved little-endian float32 audio, including padding. Different decoder builds may produce different decoded hashes. Compare MP4 bytes before comparing per-frame data.

For each mode the original MP4 and the full RGB, PCM, WAV and timeline checks matched byte for byte across these commits. Both mixed modes matched each other. Both BF16 backends produced continuous tracks with matching timestamps. Comparing their decoded samples gave an average absolute RGB channel difference of 3.774 on a 0–255 scale, aggregate RGB PSNR of 28.85 dB and a Pearson correlation of 0.99888 between valid PCM samples. The 067a7727 BF16 control used the fused backend.

This is a single-prompt compatibility check. Timing and output differences across backends do not establish relative speed or quality.
