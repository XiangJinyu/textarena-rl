# RunPod 操作文档（CLI 与 API）

更新时间：2026-02-24  
适用场景：本地快速开机/连机/停机，以及脚本化自动化管理

## 1. 文档目标

本手册给你一套可直接执行的 RunPod 标准流程：

- 用 `runpodctl`（CLI）快速创建、连接、停止、删除 Pod
- 用 REST API 做自动化或兜底
- 通过固定检查点避免“已创建但连不上”与“忘记停机继续计费”

## 2. 前置准备

### 2.1 安装 CLI

```bash
brew install runpod/runpodctl/runpodctl
runpodctl --version
```

### 2.2 设置 API Key（推荐环境变量）

```bash
export RUNPOD_API_KEY="<你的RunPodKey>"
```

> 不建议把 Key 写死在脚本或仓库里。若 Key 曾在聊天或日志中出现，建议立即轮换。

### 2.3 基础连通性检查

```bash
RUNPOD_API_KEY="$RUNPOD_API_KEY" runpodctl get pod
```

## 3. 推荐日常流程（CLI）

### 步骤 1：查看资源与价格

```bash
RUNPOD_API_KEY="$RUNPOD_API_KEY" runpodctl get cloud
```

建议先确认 GPU 型号和价格，避免 `--cost` 设置过低导致创建失败。

### 步骤 2：创建 Pod

#### 示例 A：GPU（开发/推理）

```bash
RUNPOD_API_KEY="$RUNPOD_API_KEY" runpodctl create pod \
  --name "dev-gpu-$(date +%Y%m%d-%H%M%S)" \
  --imageName runpod/base:0.0.2 \
  --gpuType "NVIDIA GeForce RTX 3070" \
  --communityCloud \
  --ports 22/tcp \
  --startSSH
```

#### 示例 B：CPU（轻量任务）

`runpodctl` 对 CPU-only 创建支持不如 REST API 直观。若要明确创建 CPU Pod，建议使用第 5 节 API 方案。

### 步骤 3：确认状态

```bash
RUNPOD_API_KEY="$RUNPOD_API_KEY" runpodctl get pod
```

### 步骤 4：等待 SSH 就绪

```bash
RUNPOD_API_KEY="$RUNPOD_API_KEY" runpodctl ssh connect <pod_id> -v
```

如果返回 `not yet ready`，每 10 到 15 秒重试一次，直到输出 `ssh ...` 命令。

### 步骤 5：连接并验证

拿到 `ssh root@<ip> -p <port>` 后，建议先跑一次非交互验证：

```bash
ssh -o StrictHostKeyChecking=no \
    -o UserKnownHostsFile=/tmp/runpod_known_hosts \
    -o ConnectTimeout=20 \
    -p <port> root@<ip> "echo CONNECTED && whoami && hostname"
```

### 步骤 6：任务结束后立即停机

```bash
RUNPOD_API_KEY="$RUNPOD_API_KEY" runpodctl stop pod <pod_id>
```

### 步骤 7：不再使用就删除

```bash
RUNPOD_API_KEY="$RUNPOD_API_KEY" runpodctl remove pod <pod_id>
```

## 4. 一组可直接复用的命令（CLI）

### 4.1 查看所有 Pod

```bash
RUNPOD_API_KEY="$RUNPOD_API_KEY" runpodctl get pod
```

### 4.2 停止全部运行中的 Pod（手工逐个执行）

```bash
RUNPOD_API_KEY="$RUNPOD_API_KEY" runpodctl stop pod <pod_id_1>
RUNPOD_API_KEY="$RUNPOD_API_KEY" runpodctl stop pod <pod_id_2>
```

### 4.3 查询单个 Pod 详情

```bash
RUNPOD_API_KEY="$RUNPOD_API_KEY" runpodctl get pod <pod_id> --allfields
```

## 5. API 操作流程（自动化/兜底）

Base URL：`https://rest.runpod.io/v1`

### 5.1 列出 Pod

```bash
curl -sS -H "Authorization: Bearer $RUNPOD_API_KEY" \
  https://rest.runpod.io/v1/pods
```

### 5.2 创建 CPU Pod（示例）

```bash
curl -sS -X POST https://rest.runpod.io/v1/pods \
  -H "Authorization: Bearer $RUNPOD_API_KEY" \
  -H "Content-Type: application/json" \
  --data '{
    "name": "cpu-dev-001",
    "computeType": "CPU",
    "cloudType": "SECURE",
    "cpuFlavorIds": ["cpu3c", "cpu3g", "cpu3m", "cpu5c", "cpu5g", "cpu5m"],
    "cpuFlavorPriority": "availability",
    "imageName": "runpod/base:0.0.2",
    "ports": ["22/tcp"],
    "containerDiskInGb": 20,
    "volumeInGb": 20
  }'
```

### 5.3 查询 Pod 连接信息

```bash
curl -sS -H "Authorization: Bearer $RUNPOD_API_KEY" \
  https://rest.runpod.io/v1/pods/<pod_id>
```

关注字段：

- `desiredStatus`（是否 RUNNING）
- `publicIp`
- `portMappings.22`（SSH 映射端口）

### 5.4 停止 / 删除 Pod

```bash
# 停止
curl -sS -X POST -H "Authorization: Bearer $RUNPOD_API_KEY" \
  https://rest.runpod.io/v1/pods/<pod_id>/stop

# 删除
curl -sS -X DELETE -H "Authorization: Bearer $RUNPOD_API_KEY" \
  https://rest.runpod.io/v1/pods/<pod_id>
```

## 6. 常见问题与处理

### 问题 1：`runpodctl` 报网络或 DNS 错误

- 现象：`lookup api.runpod.io: no such host`
- 处理：检查本机网络、代理、公司防火墙，或在允许网络访问的环境重试。

### 问题 2：Pod 显示 RUNNING 但 `ssh connect` 还没给命令

- 原因：SSH 映射信息还在分配。
- 处理：间隔 10 到 15 秒轮询 `runpodctl ssh connect <pod_id> -v`。

### 问题 3：创建时报价格过低

- 现象：`requested price ... less than current minimum`
- 处理：去掉 `--cost` 或提高到市场最低价以上。

### 问题 4：忘记关机导致计费

- 处理：做“结束任务三件事”：`get pod` -> `stop pod` ->（可选）`remove pod`。

## 7. 运行规范（建议执行）

1. 只在环境变量中保存 Key。
2. 每次开机前先看价格与库存。
3. 创建后先验证 SSH 再开始正式任务。
4. 任务结束 5 分钟内停机。
5. 周期性清理不再使用的 Pod。

## 8. 你当前环境的执行建议

- 你已经可用 `runpodctl`，后续手动操作优先用 CLI。
- 需要自动化批量管理时，再把第 5 节 API 命令写成脚本或 CI Job。

---

## 9. 实战经验记录（2026-03-11 textarena-rl 项目）

### 9.1 Spot vs On-Demand

- **Spot**: 竞价实例，便宜 40-60%，但随时可能被收回（5 秒通知）。适合可中断的任务。
- **On-demand**: 固定价格，不会被抢。适合长时间训练。
- 创建 3×L40S 时没有拿到 spot，实际价格 $2.37/h（on-demand）。

### 9.2 SSH Key 配置踩坑

**问题**: `runpodctl doctor` 生成的 RSA key 不会自动添加到已存在的 pod 的 `PUBLIC_KEY` 环境变量中。

**解决方案**: 创建 pod 时通过 `--env` 参数手动指定所有 SSH public key：

```bash
MY_KEY=$(cat ~/.ssh/id_ed25519.pub)
RSA_KEY=$(cat ~/.runpod/ssh/RunPod-Key-Go.pub)
EXISTING="ssh-ed25519 AAAA... user@host"

ALL_KEYS=$(printf '%s\n%s\n%s' "$EXISTING" "$MY_KEY" "$RSA_KEY")
ENV_JSON=$(python3 -c "import json; print(json.dumps({'PUBLIC_KEY': '''$ALL_KEYS'''}))")

runpodctl pod create ... --env "$ENV_JSON"
```

**教训**: 先 `runpodctl doctor` 生成 key，再创建 pod。不要先创建再加 key。

### 9.3 PyTorch 版本冲突

**问题**: RunPod 镜像 `runpod/pytorch:2.8.0-py3.11-cuda12.8.1` 自带 PyTorch 2.8，但 vLLM 0.17 需要 PyTorch 2.10。直接 `pip install` 会报 `OSError: [Errno 2] No such file or directory` 因为旧 torch 目录残留。

**解决方案**:

```bash
# 先删除旧的 torch 和 nvidia 包的残留目录
rm -rf /usr/local/lib/python3.11/dist-packages/torch* \
       /usr/local/lib/python3.11/dist-packages/nvidia*
# 再安装
pip install unstable-rl textarena
```

**教训**: 用带 CUDA 的基础镜像时，要注意预装的 PyTorch 版本和目标包的兼容性。

### 9.4 新版 CLI 参数变化

旧版 flag → 新版 flag:

- `--gpuType` → `--gpu-id`
- `--gpuCount` → `--gpu-count`
- `--imageName` → `--image`
- `--volumeSize` → `--volume-in-gb`
- `--containerDiskSize` → `--container-disk-in-gb`
- `--communityCloud` → `--cloud-type COMMUNITY`
- `--startSSH` → `--ssh`
- `--spot` → 新版 CLI 不支持（需用 API 创建 spot）

### 9.5 当前 Pod 信息

```
Pod ID: 8gtmbb4voxsy3s
IP: 216.249.100.66
SSH Port: 20572
SSH Command: ssh -i ~/.ssh/id_ed25519 root@216.249.100.66 -p 20572
GPU: 1x NVIDIA A100-SXM4-80GB (85GB VRAM)
Driver: 590.48.01, CUDA: 13.1
Cost: $1.39/h (on-demand)
Volume: /workspace (100GB)
Image: runpod/pytorch:2.1.0-py3.10-cuda11.8.0-devel-ubuntu22.04
```

Note: 之前的 3xL40S pod (bdlmd0q9d8056t) 已删除，因为 driver 550 和 CUDA 12.8 不兼容导致只有 1 个 GPU 能用。新 A100 pod driver 590 完全兼容。

### 9.6 已安装的关键包版本（最终可用版本）

```
PyTorch: 2.6.0+cu124     # 注意不是 2.8/2.10, driver 550 只兼容 cu124
vLLM: 0.8.4               # 不是 0.17, 需要和 transformers <5 配合
transformers: 4.51.3       # 不是 5.x, vLLM 0.8.4 不兼容 transformers 5
TextArena: 0.7.4
UnstableBaselines: 0.2.2
Ray: 2.54.0
PEFT: 0.18.1
```

### 9.7 CUDA GPU 设备映射问题

**问题**: 容器内 `/dev/nvidia{2,4,7}` 但 PyTorch 无法用默认方式初始化 CUDA。

**解决**: 必须设置 `CUDA_VISIBLE_DEVICES=2` (对应 nvidia-smi GPU 0)。

```bash
CUDA_VISIBLE_DEVICES=2 python3 your_script.py
```

**注意**: 虽然 nvidia-smi 看到 3 个 GPU, 但由于 driver 550 和 cu124 的兼容性，可能只有 1 个能被 PyTorch 使用。UnstableBaselines 的训练可能需要调整为单 GPU + Ray 多进程方式。

### 9.8 正确的安装顺序

1. 先删除镜像自带的 torch 和 nvidia 包
2. 安装 PyTorch 2.6 cu124: `pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124`
3. 安装 vLLM 0.8.4: `pip install vllm==0.8.4 --no-deps`
4. 降级 transformers: `pip uninstall transformers && pip install transformers==4.51.3`
5. 安装其余: `pip install unstable-rl textarena`

### 9.9 TextArena 注意事项

- TextArena 0.7.4 没有 `RandomAgent`，需要用 `OpenRouterAgent` 或自写 agent
- 对手调用: `ta.agents.OpenRouterAgent("google/gemini-2.0-flash-lite-001")`
- 需要环境变量 `OPENROUTER_API_KEY`
