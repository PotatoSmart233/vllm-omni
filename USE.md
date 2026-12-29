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

## 后端要求

- BF16 专家需要 MindIE-SD !1147 的正式融合算子。
- 含量化专家的 W4A4F8 和 W8A8F8 需要 MindIE-SD 提供 `mindiesd.magi2.local_moe_ffn`、`grouped_linear` 和 `packed_attention`。缺少量化专家接口时，框架会报错。
- 本分支的测试替身仅覆盖分组线性层和注意力，不能用于替代量化专家接口。

参见[权重配置](docs/user_guide/quantization/mxfp4.md#magi-2-preview-on-ascend-950)和[后端接口约定](docs/design/module/diffusion/diffusion_model_integration.md#magi-2-preview-on-ascend-with-mindie-sd)。

## 复现历史双卡实验

离线 W4A4F8 和在线 W8A8F8 的 SP=2 实验使用独立的[实验分支](https://github.com/PotatoSmart233/vllm-omni/blob/codex/magi2-preview-mx-sp2-experiment/USE.md)。在另一目录克隆该分支，以免覆盖当前工作区。

```bash
git clone --single-branch --branch codex/magi2-preview-mx-sp2-experiment \
  https://github.com/PotatoSmart233/vllm-omni.git magi2-sp2-experiment
```
