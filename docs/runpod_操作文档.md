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
