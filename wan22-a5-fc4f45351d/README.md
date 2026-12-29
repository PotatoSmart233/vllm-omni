# Wan2.2 T2V on Ascend A5 · FourOverSix comparison

Generated video from `Wan-AI/Wan2.2-T2V-A14B-Diffusers` for [vLLM-Omni #12902](https://github.com/vllm-project/vllm-omni/pull/12902). The model generated every sample, including the [BF16 reference](bf16.mp4?raw=true). The results describe a historical run at local revision `fc4f45351d99cc92ff811629277669571c07beca` on one Ascend 950DT per run. Later changes touched method lookup, the converter, Wan attention configuration and load diagnostics. No hardware results are claimed for those changes.

## One prompt, three Linear policies

| FourOverSix applied to | Offline | Online | Offline vs online | Offline vs BF16 | Online vs BF16 |
| --- | --- | --- | ---: | ---: | ---: |
| Weights | [MP4](weight-offline.mp4?raw=true) | [MP4](weight-online.mp4?raw=true) | 0.682729 | 0.301432 | 0.302106 |
| Activations | [MP4](activation-offline.mp4?raw=true) | [MP4](activation-online.mp4?raw=true) | 0.390661 | 0.318419 | 0.273901 |
| Both | [MP4](both-offline.mp4?raw=true) | [MP4](both-online.mp4?raw=true) | 0.597956 | 0.308879 | 0.314197 |

All three pairs differ on all 81 decoded frames. The numbers measure agreement under one prompt and seed. They do not establish a general quality gain, a speedup or parity with BF16.

### Settings and measurement

- [Inputs, software versions and per-run recipes](settings.json) · [Frame SSIM](frames.csv) · [MP4 checksums](SHA256SUMS.txt)
- 1280×720, 81 frames at 16 FPS, seed 0, 40 UniPC steps, flow shift 12, expert boundary 0.875 and CFG 4 / 3 for high / low noise. Use the exact prompts and schedule in the settings file.
- W4A4 throughout the quantized runs. Each operand uses ordinary MXFP4 unless marked FourOverSix. Online weights are quantized at load time. Offline weights came from direct msModelSlim quantizer and MindIEFormatSaver calls in an earlier run (`7f2267215d`), then the Wan converter at the measured revision. The full msModelSlim CLI was not exercised.
- FP8 self-attention with QuaRot on all blocks. The online comparison harness supplied the same exported Q/K rotation matrices as the offline runs. The Linear CLI flag alone does not configure these attention settings.
- For each offline run, all 640 loaded Linear weight, scale and bias sets matched their stored tensors. Whole-tensor hashes for weights and scales differed between the two paths at every compared layer. This does not quantify element-wise error.
- Decode the MP4 files to RGB24 with FFmpeg 7.1. For each frame use `skimage.metrics.structural_similarity(a, b, channel_axis=2, data_range=255, win_size=7, gaussian_weights=False, use_sample_covariance=True)` with scikit-image 0.25.2. Report the arithmetic mean across frames. In the CSV, W_FOS, A_FOS and WA_FOS compare offline with online. The other columns use the run IDs in settings.json.

## Separate video API check

[Generated response](service.mp4?raw=true) from `/v1/videos` on the same revision. Serve the BF16 model with `--quantization mxfp4_fouroversix --dtype bfloat16 --enforce-eager`. Request 512×512, eight frames at 8 FPS, two steps, guidance 4.0 and seed 42. The response decodes to nine frames.

- Prompt — Two anthropomorphic cats in boxing gear on a spotlighted stage.
- Negative prompt — low quality, blurry, watermark, text

```bash
python -m pytest -s -v tests/e2e/online_serving/test_wan22_t2v.py \
  -m 'core_model and npu and A5' --run-level core_model
```

OpenAI Codex assisted with validation, documentation and preparation of the sample comparison.
