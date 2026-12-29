# MAGI-2 Preview 昇腾接口适配

`codex/magi2-npu-mx-sd` 包含公共量化框架和 MAGI-2 Preview 模型适配。权重可在线量化或离线加载。量化 MH-MoE 的激活量化和计算由 MindIE-SD 提供。

## 首次拉取

在没有同名 `vllm-omni` 目录的父目录中执行以下 Bash 命令。

```bash
git clone --depth 1 --single-branch \
  --branch codex/magi2-npu-mx-sd \
  https://github.com/PotatoSmart233/vllm-omni.git

cd vllm-omni
git branch --show-current
git rev-parse --short HEAD
```

确认分支名为 `codex/magi2-npu-mx-sd`。请把最后一条命令输出的提交号记入实验记录，方便核对不同服务器的代码版本。

## 更新已拉取的代码

如果此前已按上述命令克隆仓库，请在仓库根目录执行以下命令。更新前请先保存本地修改。

```bash
git switch codex/magi2-npu-mx-sd
git pull --ff-only origin codex/magi2-npu-mx-sd
git rev-parse --short HEAD
```

## 正式 SD 后端

按[昇腾安装与算子检查](recipes/SandAI/MAGI-2-preview/MAGI-2-preview-NPU.md#ascend-950-preview-expert-operators)准备带有两个 d256 算子的 MindIE-SD。在启动 Python 前配置 `ASCEND_CUSTOM_OPP_PATH`。不要覆盖或挂载测试后端。

- BF16 使用 `mindiesd.layers.mhmoe.local_moe_ffn_bf16`，共享 FC1 的 gate/up 保持交错。
- 混合精度使用 `mindiesd.layers.mhmoe.local_moe_ffn_mixed_w4a4_w8a8`，路由 W4A4，普通和模态共享专家 W8A8。框架按组重排 FC1 权重和尺度。专家激活量化由 SD 执行。
- 其余分组线性投影用 W4A4。Attention 通过 `--diffusion-kv-cache-dtype mxfp8` 单独启用。两者使用 torch_npu 算子。

### 双卡 SP=2 复现

在隔离的 Ascend 950 环境中仅暴露两张空卡。设置 `MODEL_PATH` 为含有浮点 `preview`、文本编码器和音视频组件的模型根目录。双卡是实验配置，以下命令只对本次服务开启拓扑例外。选择一种模式，一次只启动一个服务。

```bash
MODE=mixed  # mixed 或 bf16
MX='{"transformer":{"method":"mxfp4","mxfp4_scale_alg":2},"transformer.shared_experts":{"method":"mxfp8"},"default":null}'
case "$MODE" in
  mixed) opts=(--diffusion-quantization-config "$MX" --diffusion-kv-cache-dtype mxfp8) ;;
  bf16) opts=(--enable-distributed-layerwise-offload --dlo-no-use-allgather) ;;
  *) exit 2 ;;
esac
MAGI2_ALLOW_UNSUPPORTED_TOPOLOGY=1 MAGI2_DETERMINISTIC=0 \
vllm serve "$MODEL_PATH" --omni --model-class-name Magi2Pipeline \
  --host 127.0.0.1 --port 28221 --num-gpus 2 --tensor-parallel-size 1 \
  --ulysses-degree 2 --enforce-eager --stage-init-timeout 1800 --init-timeout 1800 \
  --stage-overrides '{"0":{"pin_cpu_memory":false}}' "${opts[@]}"
```

服务就绪后，在同一容器另一个终端执行。更换模式前保存已生成的文件。

```bash
curl -fsS --max-time 3600 http://127.0.0.1:28221/v1/videos/sync \
  -H 'Accept: video/mp4' --form-string 'prompt=A fox walks through snow' \
  --form-string seconds=10 --form-string size=448x256 --form-string num_frames=125 \
  --form-string fps=12.5 --form-string num_inference_steps=30 --form-string seed=42 \
  --form-string 'extra_params={"resolution":"272p"}' -o fox.mp4
ffprobe -v error -count_frames -show_streams -show_format -of json fox.mp4
ffmpeg -nostdin -v error -xerror -i fox.mp4 -map 0:v:0 -map 0:a:0 -f null -
```

参见[权重配置](docs/user_guide/quantization/mxfp4.md#magi-2-preview-on-ascend-950)和[后端接口约定](docs/design/module/diffusion/diffusion_model_integration.md#magi-2-preview-on-ascend-with-mindie-sd)。

## 复现历史双卡实验

离线 W4A4F8 和在线 W8A8F8 的 SP=2 实验使用独立的[实验分支](https://github.com/PotatoSmart233/vllm-omni/blob/codex/magi2-preview-mx-sp2-experiment/USE.md)。在另一目录克隆该分支，以免覆盖当前工作区。

```bash
git clone --single-branch --branch codex/magi2-preview-mx-sp2-experiment \
  https://github.com/PotatoSmart233/vllm-omni.git magi2-sp2-experiment
```
