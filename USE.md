# MAGI-2 Preview 双卡量化复现实验

此分支保留 `65071ff3` 的模型、测试后端和完整 MH-MoE 量化计算替身，仅用于集成验证。PR 2 所在的 `codex/magi2-npu-mx-sd` 分支由 MindIE-SD 提供量化专家算子。两条分支不要混用。

```bash
git clone --single-branch --branch codex/magi2-preview-mx-sp2-experiment \
  https://github.com/PotatoSmart233/vllm-omni.git magi2-sp2-experiment
cd magi2-sp2-experiment
git rev-parse HEAD
```

## 实验环境

本步骤适用于两张空闲的 Ascend 950DT，宿主机须有匹配的驱动、HCCL 拓扑与 hrn5 RDMA 库。容器基于 `quay.io/ascend/vllm-omni:v0.35.0rc1-a5`，其中 torch 2.13.0+cpu、torch_npu 2.13.0.post1、MindIE-SD 3.3.4 和 CANN 9.3.0.P253。另准备 vLLM 0.36.0 的 Python 依赖目录。可参考[仓库安装脚本](docker/install_npu_vllm.sh)，使用 vLLM 提交 `770a0d5eab903ce8c34f7fd24334cb190dabae94`。复现时使用 `VLLM_TARGET_DEVICE=empty`、`VLLM_VERSION_OVERRIDE=0.36.0` 和 `pip install --no-build-isolation --no-deps --target "$DEPS"` 安装该源码，并将 meteorjson 3.13.0 装入同一目录。950PR 另见[原有部署示例](docs/user_guide/quantization/mxfp4.md#two-device-w4a4f8-experiment-with-the-test-backend)。

- `BF16_ROOT` 指向完整的 MAGI-2 Preview 模型，包括浮点 `preview`、文本编码器和音视频解码组件。
- `W4_ROOT` 指向已导出的离线模型，包含 `preview/config.json` 和带权重及尺度的分片。原实验以 [msModelSlim 的 MXFP4 API](https://github.com/Ascend/msmodelslim/blob/240e8d4c87e964078ce7244b914aa69dd92f3dd8/msmodelslim/core/dtype_ops/mxfp4_ops.py) 导出 56 份分片，转换 452 个权重，专家矩阵按逻辑 [N, K] 存储，K 方向每 32 项一个 E8M0 尺度。其余组件可在容器内通过指向 `/bf16` 下相应子目录的软链接复用。模型和离线导出文件需自行准备。
- `DEPS` 指向包含 `vllm/` 的独立依赖目录。设置绝对路径，检查示例中的镜像、Python 安装目录和宿主机设备路径。
- 先用 `npu-smi info` 选两张无进程的卡，检查两个端口空闲。示例只在一次性容器内挂载本分支的测试后端，并把服务绑定到回环地址。

## 执行两个用例

在仓库根目录的 Bash 中填写以下变量。先以 `CASE=w4` 运行下方代码块。任务退出后，重新确认空卡，把 `CASE` 改为 `w8` 并再次运行同一代码块。W8 从浮点模型在线量化，无需 W4 权重。

```bash
export BF16_ROOT=/path/to/MAGI-2-preview W4_ROOT=/path/to/MAGI-2-preview-W4 DEPS=/path/to/deps
export CARD_A=0 CARD_B=1 PORT=28100 MASTER_PORT=29680 CASE=w4
```

```bash
(
  set -euo pipefail
  : "${BF16_ROOT:?set the BF16 root}" "${DEPS:?set the runtime dependency directory}"
  : "${CARD_A:?select a free NPU}" "${CARD_B:?select a second free NPU}" "${CASE:?select w4 or w8}"
  test "$CARD_A" != "$CARD_B"
  test -s "$BF16_ROOT/preview/model.safetensors.index.json"
  test -d "$DEPS/vllm"
  volumes=()
  case "$CASE" in
    w4)
      : "${W4_ROOT:?set the serialized W4 model root}"
      test -s "$W4_ROOT/preview/config.json"
      volumes+=(-v "$W4_ROOT:/w4:ro")
      model=/w4
      mx='{"quant_method":"mxfp4","is_checkpoint_mxfp4_serialized":true}'
      ;;
    w8)
      model=/bf16
      mx='{"quant_method":"mxfp8","is_checkpoint_mxfp8_serialized":false}'
      ;;
    *) exit 2 ;;
  esac
  mock=$PWD/tests/diffusion/models/magi2/mock_mindiesd.py
  grep -q '^def local_moe_ffn(' "$mock"
  devices=()
  status=$(npu-smi info)
  for id in "$CARD_A" "$CARD_B"; do
    [[ $id =~ ^[0-9]+$ ]] && grep -Eq "No running processes found in NPU $id([[:space:]]|$)" <<< "$status" || exit 3
    devices+=(--device="/dev/davinci$id")
  done
  out=$(mktemp -d "${TMPDIR:-/tmp}/magi2-$CASE.XXXXXXXX")
  echo "Output $out"
  docker run -i --rm --network host --shm-size=32g --ulimit memlock=-1:-1 "${devices[@]}" "${volumes[@]}" \
    --device=/dev/davinci_manager --device=/dev/hisi_hdc --device=/dev/ummu --device=/dev/uburma --device=/dev/infiniband \
    -v /etc/hccn.conf:/etc/hccn.conf:ro -v /etc/hccl_rootinfo.json:/etc/hccl_rootinfo.json:ro \
    -v /etc/libibverbs.d/hrn5.driver:/etc/libibverbs.d/hrn5.driver:ro \
    -v /usr/lib64/libhrn5-rdmav34.so:/opt/rdma/libhrn5-rdmav34.so:ro \
    -v /usr/lib64/libibv_extend/libibv_extend.so.4:/opt/rdma/libibv_extend.so.4:ro \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v /usr/local/dcmi:/usr/local/dcmi:ro \
    -v /etc/ascend_install.info:/etc/ascend_install.info:ro -v "$DEPS:/deps:ro" \
    -v "$BF16_ROOT:/bf16:ro" -v "$PWD:/source:ro" -v "$out:/out" -w /out \
    -v "$mock:/usr/local/python3.12.13/lib/python3.12/site-packages/mindiesd/magi2.py:ro" \
    -e MODEL="$model" -e MX="$mx" -e PORT="${PORT:-28100}" -e MASTER_PORT="${MASTER_PORT:-29680}" \
    -e GLOO_SOCKET_IFNAME=lo -e VLLM_HOST_IP=127.0.0.1 -e HF_HUB_OFFLINE=1 \
    -e VLLM_TARGET_DEVICE=npu -e VLLM_WORKER_MULTIPROC_METHOD=spawn -e OMP_NUM_THREADS=4 \
    -e VLLM_PLUGINS=ascend,vllm_omni_register_models,ascend_model,ascend_model_loader \
    -e PYTHONDONTWRITEBYTECODE=1 -e MAGI2_ALLOW_UNSUPPORTED_TOPOLOGY=1 -e MAGI2_DETERMINISTIC=0 \
    -e VLLM_USE_BREAKABLE_CUDAGRAPH=0 -e VLLM_OMNI_VIDEO_SYNC_TIMEOUT=3600 \
    -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True -e HCCL_CONNECT_TIMEOUT=600 \
    --entrypoint /bin/bash "${IMAGE:-quay.io/ascend/vllm-omni:v0.35.0rc1-a5}" -s <<'CONTAINER'
set -eo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || source /usr/local/Ascend/cann/set_env.sh
export LD_LIBRARY_PATH="/opt/rdma:$LD_LIBRARY_PATH"
export PYTHONPATH="/deps:/source:$PYTHONPATH"
export ASCEND_PROCESS_LOG_PATH=/out/hccl
vllm serve "$MODEL" --omni --model-class-name Magi2Pipeline \
  --num-gpus 2 --tensor-parallel-size 1 --ulysses-degree 2 --enforce-eager \
  --host 127.0.0.1 --port "$PORT" --stage-init-timeout 1800 --init-timeout 1800 \
  --stage-overrides '{"0":{"pin_cpu_memory":false}}' --diffusion-quantization-config "$MX" \
  --diffusion-kv-cache-dtype mxfp8 >server.log 2>&1 &
pid=$!
trap 'kill -TERM "$pid" 2>/dev/null || true' EXIT
url="http://127.0.0.1:$PORT"
for i in {1..900}; do
  kill -0 "$pid" 2>/dev/null || { tail -35 server.log; exit 4; }
  curl -fs --max-time 4 "$url/health" -o /dev/null && break
  sleep 2
done
kill -0 "$pid"
curl -fsS --max-time 5 "$url/health" -o /dev/null
curl -fsS --max-time 3600 "$url/v1/videos/sync" -D headers.txt \
  -H 'Accept: video/mp4' --form-string 'prompt=A fox walks through snow' \
  --form-string seconds=10 --form-string size=448x256 --form-string num_frames=125 \
  --form-string fps=12.5 --form-string num_inference_steps=30 --form-string seed=42 \
  --form-string 'extra_params={"resolution":"272p"}' -o fox.mp4 -w 'HTTP %{http_code} %{time_total}s\n'
ffprobe -v error -count_frames -show_streams -show_format -of json fox.mp4 >streams.json
ffmpeg -nostdin -v error -xerror -i fox.mp4 -map 0:v:0 -map 0:a:0 -f null -
grep -F 'TEST ONLY MindIE-SD mock' server.log
echo E2E_COMPLETE
CONTAINER
)
```

输出目录会在启动时打印，保留 `fox.mp4`、`headers.txt`、`server.log` 和 `streams.json`。两个进程应分别命中 `grouped_linear` 和 `local_moe_ffn`，W4 对应 `mxfp4/fp4`，W8 对应 `mxfp8/fp8`。两组的 `packed_attention` 都应使用 FP8。期望生成 125 帧、12.5 fps、10 秒、带 44.1 kHz 双声道音轨的 MP4。输出为模型生成内容，测试结果仅用于检查集成与音视频时间轴。请勿将本分支的测试后端用于生产部署或正式融合算子性能评测。
