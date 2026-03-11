# Lab Journal — TextArena Multi-Turn Agentic RL

Updated: 2026-03-11 20:40 UTC+8

## Current State

E0, E1, E3 completed. E3 benchmark eval (GSM8K/MATH500) completed with strong positive results.
E2 (uniform multi-game, 2xH100 Vast.ai) and E4 (learning progress, 3xA100 RunPod) training in progress.

**Key docs**:

- `docs/research-notes.md` — SOTA data, environment recommendations, paper list
- `docs/experiment-plan.md` — Full experiment plan with configs, timeline, adaptive sampling code
- `docs/runpod_操作文档.md` — RunPod/Vast.ai ops guide with troubleshooting

## Research Question

In multi-game self-play RL training for LLMs, does adaptive game curriculum (dynamically adjusting which game to train on based on model performance) improve over uniform random game selection?

## Core Contribution

**Adaptive Game Curriculum**: performance-aware game sampling for multi-game RL self-play.

Two variants implemented and tested:

1. **Inverse Win Rate** (E3) — focus on weakest game (completed)
2. **Learning Progress** (E4) — focus on fastest-improving game (running)

## Experiment Summary

| ID  | Type             | Sampling          | Status      | Hardware    |
| --- | ---------------- | ----------------- | ----------- | ----------- |
| E0  | Eval only        | N/A               | Completed   | 1xA100 SXM  |
| E1  | Single-game (KP) | N/A               | Completed   | 1xA100 SXM  |
| E2  | Multi-game       | Uniform           | **Running** | 2xH100 Vast |
| E3  | Multi-game       | Inverse WR        | Completed   | 3xA100 PCIe |
| E4  | Multi-game       | Learning Progress | **Running** | 3xA100 PCIe |

Model: Qwen3-1.7B-Base, LoRA (rank=32, alpha=32), UnstableBaselines framework, 200 steps.

## Key Findings

### Game Win Rates (vs Gemini-2.0-Flash-Lite)

| Game              | Base Model | E1 (Single KP) | E3 (Adaptive) |
| ----------------- | ---------- | -------------- | ------------- |
| KuhnPoker         | 26.2%      | 22.2%          | **27.6%**     |
| TicTacToe         | 41.5%      | 45.6%          | **56.8%**     |
| SimpleNegotiation | 21.9%      | 27.3%          | 22.3%         |

- Base model performance measured via UB framework's pre-training eval (iteration=-1, n=118-128 per game)
- E1 trained only on KuhnPoker; TTT and SN results are out-of-distribution transfer
- E3's TicTacToe +15.3% over base is the strongest single improvement

### Math Benchmark Transfer (E3, n=100 each)

| Benchmark | Base Model | E3 Ckpt-100     | E3 Ckpt-199     |
| --------- | ---------- | --------------- | --------------- |
| GSM8K     | 61.0%      | **78.0%** (+17) | **75.0%** (+14) |
| MATH500   | 41.0%      | **48.0%** (+7)  | **47.0%** (+6)  |

**Major finding**: Game RL self-play training significantly improved math reasoning without any math training data. Peak improvement at step 100; slight regression by step 199.

### Training Dynamics

- E3 loss stabilizes near 0 after ~80 steps
- Response length decreases from ~1200 to ~600 tokens (model learns conciseness)
- E3 trains ~24 steps/30min on 3xA100 PCIe
- E1 trains ~28 steps/30min on 1xA100 SXM (single game faster)

## Data Inventory

### Local (`data/`)

| Directory         | Contents                                                                           |
| ----------------- | ---------------------------------------------------------------------------------- |
| `data/e1/`        | learner.log, analysis_data.json, eval_summary.json, cases.md, cases_v2.json        |
| `data/e3/`        | learner.log, analysis_data.json, eval_summary.json, checkpoint-{1,50,100,148,199}/ |
| `data/benchmark/` | bench*{base,ckpt100,ckpt199}*{gsm8k,math500}.json                                  |

### Remote

| Machine            | Pod ID         | Status   | Data                                                  |
| ------------------ | -------------- | -------- | ----------------------------------------------------- |
| 3xA100 PCIe RunPod | 88tclq24nzmtcr | Running  | E3 backup on volume, E4 training                      |
| 2xH100 Vast.ai     | N/A            | Running  | E2 training                                           |
| 1xA100 SXM RunPod  | 8gtmbb4voxsy3s | **Stop** | E1 data lost (container disk wiped), no longer needed |

### HuggingFace

- Model: [XiangJinYu/Qwen3-1.7B-GameRL-AdaptiveCurriculum](https://huggingface.co/XiangJinYu/Qwen3-1.7B-GameRL-AdaptiveCurriculum)
- Contains E3 checkpoint-199 (adapter_model.safetensors + adapter_config.json)

## Open Questions

- Will E2 (uniform) vs E3 (adaptive) show meaningful difference? (core contribution)
- Will E4 (learning progress) outperform E3 (inverse WR)?
- E1 checkpoint lost — cannot run benchmark eval on single-game RL model
- E5 (Uncertainty sampling) deprioritized — E2/E3/E4 provide sufficient comparison for the paper

## Current Training Progress (as of 2026-03-11 21:00 UTC+8)

- **E4** (3xA100 RunPod): ~step 18/200, ~1.5 min/step, ETA ~4.5h
- **E2** (2xH100 Vast.ai): ~step 31/200, ~2 min/step, ETA ~5.5h

## Remaining Work

1. **Stop A100 SXM pod** (8gtmbb4voxsy3s) — no longer needed, save $1.39/h
2. Wait for E2 and E4 to complete (~4-5h)
3. Extract E2/E4 data locally (SSH works on both machines)
4. Run benchmark eval (GSM8K/MATH500) on E2 and E4 checkpoints
5. Generate cross-experiment comparison figures (E1 vs E2 vs E3 vs E4)
6. Write LaTeX paper

## Infrastructure Notes

- **RunPod SSH proxy** intermittently fails (kex_exchange_identification error). Workaround: webshell on port 8888 or wait and retry (switching local proxy node sometimes helps).
- **Vast.ai** SSH is more reliable but connections are slow to establish (~5s handshake).
- **Container disk vs volume**: Training outputs go to `/root/outputs/` (container disk, NOT persistent). Always backup to `/workspace/` (volume) after training completes. E1 data was lost due to this.
- **collector.py patch**: On machines with <3 GPUs, need `range(max(1, int(...)-1))` in collector.py line 71 to prevent vLLM Actor from claiming all GPUs.
- **game_scheduler.py patch**: For adaptive samplers, line 59 needs `env_id=job_info["env_id"]` added to `env_sampler.update()` call.
