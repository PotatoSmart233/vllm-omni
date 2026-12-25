# MAGI-2 Preview 昇腾实验分支

`codex/magi2-npu-mx-sd` 已包含公共量化框架和 MAGI-2 Preview 模型适配，在实验服务器上只需拉取这一个分支。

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

## 运行双卡实验

参见 [W4A4F8 双卡 SP=2 部署与验证步骤](docs/user_guide/quantization/mxfp4.md#two-device-w4a4f8-experiment-with-the-test-backend)。
模型权重和容器镜像需另行准备。该实验使用显式挂载的 MindIE-SD 量化测试后端（Mock）。
