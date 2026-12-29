# Generated Wan2.2 T2V examples for RFC #10598

[Additional A5 results](wan22-a5-fc4f45351d/README.md) cover online and converted checkpoints with FourOverSix on weights, activations or both. The earlier samples below use different settings.

Each file was generated with Wan-AI/Wan2.2-T2V-A14B-Diffusers on Ascend 950DT. The BF16 output is a generated reference. This is a single-prompt development comparison from a patched checkout of `7184ca919c869d8a7cbe886bff38df31be651991`. It predates the submission commits. The numbers describe these files only.

| Generated video | Mean RGB SSIM vs BF16 | PSNR (dB) | SHA-256 |
| --- | ---: | ---: | --- |
| [BF16](bf16.mp4?raw=true) | reference | reference | `76f1bae7add5cbac59c8666b3a7619f4571aaa5f847c16f32a5c6c76c9115116` |
| [MXFP4](mxfp4.mp4?raw=true) | 0.288983 | 10.3247 | `9d28ce47df4804874dafaf069ac312a4f3848147ef65d5861a75c3bb1b91b28f` |
| [FourOverSix](mxfp4_fouroversix.mp4?raw=true) | 0.420788 | 11.3381 | `4ff9fe654d97b75366609bead503c5ff9a0b01937bd1b5f5978f167cce2ff246` |

All three MP4s decode to 81 distinct 1280×720 frames at 16 FPS (5.0625 seconds). No audio was generated. All runs used the BF16 checkpoint, UniPC, shift 12, high-noise CFG 4 for 26 steps and low-noise CFG 3 for 14 steps. They used eager mode and the same prompt, negative prompt and seed. This comparison quantizes Linear layers only. It does not exercise attention quantization or mixed-precision fallback.

## Reproduction settings

The development harness also captured the noise and timestep schedule. These commands show the equivalent public inputs. Use the submitted FourOverSix implementation with MindIE SD 3.3.4 providing `quant_four_over_six_a5`. The test environment used Python 3.12, vLLM 0.35.0+empty, vllm-ascend 0.30.0.post2.dev232+ge1ee54b6c, torch 2.13.0+cpu and torch_npu 2.13.0.post1.

```bash
generate_video() {
  python examples/offline_inference/text_to_video/text_to_video.py \
    --model Wan-AI/Wan2.2-T2V-A14B-Diffusers --enforce-eager \
    --prompt 'Two anthropomorphic cats in comfy boxing gear and bright gloves fight intensely on a spotlighted stage.' \
    --negative-prompt '色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走' \
    --height 720 --width 1280 --num-frames 81 --fps 16 --seed 0 \
    --num-inference-steps 40 --flow-shift 12 --boundary-ratio 0.875 \
    --guidance-scale 4.0 --guidance-scale-high 3.0 "$@"
}
generate_video --output bf16.mp4
generate_video --output mxfp4.mp4 --quantization-config '{"method":"mxfp4"}'
generate_video --output mxfp4_fouroversix.mp4 --quantization-config '{"method":"mxfp4_fouroversix"}'
```

## Scoring the encoded outputs

Run beside the three files using imageio-ffmpeg 0.6.0 with FFmpeg 7.1, NumPy 2.3.5 and scikit-image 0.25.2. SSIM is the unweighted mean across all RGB frames. PSNR uses the mean squared error across the whole decoded clip.

```python
import imageio_ffmpeg
import numpy as np
from skimage.metrics import structural_similarity


def frames(path):
    stream = imageio_ffmpeg.read_frames(path, pix_fmt="rgb24", input_params=["-threads", "1"])
    meta = next(stream)
    assert meta["size"] == (1280, 720) and meta["fps"] == 16
    for buf in stream:
        yield np.frombuffer(buf, np.uint8).reshape(720, 1280, 3)


for name in ("mxfp4.mp4", "mxfp4_fouroversix.mp4"):
    ssim, mse = [], []
    for x, y in zip(frames("bf16.mp4"), frames(name), strict=True):
        ssim.append(structural_similarity(
            x, y, win_size=7, channel_axis=-1, data_range=255,
            gaussian_weights=False, use_sample_covariance=True, K1=0.01, K2=0.03,
        ))
        mse.append(np.square(x.astype(np.float32) - y).mean(dtype=np.float64))
    assert len(ssim) == 81
    print(name, np.mean(ssim), 10 * np.log10(255**2 / np.mean(mse)))
```

OpenAI Codex assisted with running the comparison, scoring, and preparing this report.

## Generated serving smoke sample at the W1 submission commit

[Download the FourOverSix serving response](smoke.mp4?raw=true) generated at `2a35f1dd13a19801d9f1328cfba15dd04941339a`. This separate smoke case checks the real Wan-AI/Wan2.2-T2V-A14B-Diffusers BF16 checkpoint and one Ascend 950DT using the software versions above. It does not enter the 720p quality comparison.

The server used `--quantization mxfp4_fouroversix --dtype bfloat16 --enforce-eager`. The request specified 512×512, 8 frames at 8 FPS, 2 steps, guidance 4.0 and seed 42. The response decoded to 9 distinct frames at 8 FPS (1.125 seconds).

- Prompt — Two anthropomorphic cats in boxing gear on a spotlighted stage.
- Negative prompt — low quality, blurry, watermark, text
- File SHA-256 — `c686e5da5d521cfc96fff476c7cf87a0a0e8cd7912035424bc37f1f3651e412b`

The test downloads the generated video from `/v1/videos`. A local pytest hook saved a copy of those bytes.

```bash
python -m pytest -s -v tests/e2e/online_serving/test_wan22_t2v.py -m 'core_model and npu and A5' --run-level core_model
```
