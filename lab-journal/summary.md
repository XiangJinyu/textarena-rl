# Lab Journal — TextArena Multi-Turn Agentic RL

Updated: 2026-03-12 01:30 UTC+8

## Current State

E0, E1, E3, **E4 completed**. E3 + E4 benchmark eval in progress.
Paper draft v1 completed (`paper/main.tex`, 38 citations, compiled to PDF).
Analysis script overhauled; E4 figures generated; cross-experiment comparison plots updated (E1/E3/E4).

**E2 NaN investigated and resolved** — root cause: single NaN mini-batch corrupted all LoRA weights via gradient accumulation without NaN guard. Fixed by patching `reinforce_learner.py` with NaN detection + skip. Also fixed UB framework bug: `_load_lora_state` was referenced but never defined in `utils.py`. E2 resumed from ckpt-30 with NaN protection, currently at step ~45/170.

**E4 benchmark eval running** on RunPod (ckpt-100 + ckpt-199, GSM8K + MATH500 each 100 questions).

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

| ID  | Type             | Sampling          | Status                                  | Hardware    |
| --- | ---------------- | ----------------- | --------------------------------------- | ----------- |
| E0  | Eval only        | N/A               | Completed                               | 1xA100 SXM  |
| E1  | Single-game (KP) | N/A               | Completed                               | 1xA100 SXM  |
| E2  | Multi-game       | Uniform           | **Resumed** (step 45/170, from ckpt-30) | 2xH100 Vast |
| E3  | Multi-game       | Inverse WR        | Completed                               | 3xA100 PCIe |
| E4  | Multi-game       | Learning Progress | **Completed** (199 steps)               | 3xA100 PCIe |

Model: Qwen3-1.7B-Base, LoRA (rank=32, alpha=32), UnstableBaselines framework, 200 steps.

## Key Findings

### Game Win Rates (vs Gemini-2.0-Flash-Lite)

| Game              | Base Model | E1 (Single KP) | E3 (InvWR) | E4 (LearnProg) |
| ----------------- | ---------- | -------------- | ---------- | -------------- |
| KuhnPoker         | 26.2%      | 22.2%          | **27.6%**  | 23.5%          |
| TicTacToe         | 41.5%      | 45.6%          | 56.8%      | **65.0%**      |
| SimpleNegotiation | 21.9%      | 27.3%          | 22.3%      | 25.9%          |

- Base model performance measured via UB framework's pre-training eval (iteration=-1, n=118-128 per game)
- E1 trained only on KuhnPoker; TTT and SN results are out-of-distribution transfer
- E3's TicTacToe +15.3% over base; **E4's TicTacToe +23.5% over base is the strongest improvement**
- **E4 shows no late-stage regression** — TTT win rate rises continuously, reaching 75% in final 35 steps (vs E3's peak-then-dip pattern)

### Math Benchmark Transfer (n=100 each)

| Benchmark | Base Model | E3 Ckpt-100     | E3 Ckpt-199 | E4 Ckpt-100 | E4 Ckpt-199     |
| --------- | ---------- | --------------- | ----------- | ----------- | --------------- |
| GSM8K     | 61.0%      | **78.0%** (+17) | 75.0% (+14) | 74.0% (+13) | 72.0% (+11)     |
| MATH500   | 41.0%      | **48.0%** (+7)  | 47.0% (+6)  | 48.0% (+7)  | **53.0%** (+12) |

**Major findings**:

1. Game RL self-play significantly improves math reasoning without any math training data (both E3 and E4)
2. E3 (InvWR) peaks at GSM8K **78%** at ckpt-100 then regresses; E4 (LearnProg) shows similar but milder regression (74% -> 72%)
3. **E4 ckpt-199 MATH500 = 53% (+12)** is the best MATH500 result across all checkpoints — E4 keeps improving on harder math problems while E3 plateaus
4. Both strategies show ckpt-100 tends to be better for GSM8K, but E4's ckpt-199 is best for MATH500 — suggesting Learning Progress sampling enables longer-horizon capability gains on harder tasks

### Training Dynamics

- E3 loss stabilizes near 0 after ~80 steps
- Response length decreases from ~1200 to ~600 tokens (model learns conciseness)
- E3 trains ~24 steps/30min on 3xA100 PCIe
- E1 trains ~28 steps/30min on 1xA100 SXM (single game faster)

### E4 vs E3 Comparison (Key Discovery)

E4 (Learning Progress sampling) outperforms E3 (Inverse Win Rate) on TicTacToe:

- **E4 TTT 65.0%** vs E3 TTT 56.8% (final eval, last 30% of training)
- E4 shows **monotonically increasing** TTT win rate (75% in last 35 steps)
- E3 shows **peak-then-regress**: best around step 100, declining toward step 199
- Hypothesis: Learning Progress allocates more training to TTT when the model is actively improving there, while Inverse WR over-focuses on KP/SN (which have low WR but also low learnability)

### E2 NaN Root Cause (Resolved)

**Immediate cause**: At step 31, 1 of 64 mini-steps produced NaN loss. Since `loss.backward()` runs inside the loop but `clip_grad_norm_` runs after, the NaN gradient accumulated into `.grad` and poisoned all subsequent additions. `optimizer.step()` then wrote NaN into all 196 LoRA parameter tensors.

**Fix applied**: Patched `reinforce_learner.py` to check for NaN after each mini-step; if detected, zero gradients and skip the entire optimizer step. Also increased `grad_clip` from 0.2 to 1.0 and fixed UB framework bug (`_load_lora_state` function was missing from `utils.py`).

**Result**: E2 resumed from ckpt-30 successfully; NaN guard has triggered 1 skip so far and training continues normally.

## Data Inventory

### Local (`data/`)

| Directory         | Contents                                                                                                                              |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------------------- |
| `data/e1/`        | learner.log, analysis_data.json, eval_summary.json, cases.md, cases_v2.json                                                           |
| `data/e2/`        | logs/learner.log, checkpoint-30/ (last clean before NaN)                                                                              |
| `data/e3/`        | learner.log, analysis_data.json, eval_summary.json, checkpoint-{1,50,100,148,199}/                                                    |
| `data/e4/`        | logs/{learner,collector}.log, analysis_data.json, eval_summary.json, eval_data/ (820 CSVs), checkpoints/iteration-{1,50,100,150,199}/ |
| `data/benchmark/` | bench*{base,ckpt100,ckpt199}*{gsm8k,math500}.json (E3); E4 benchmark pending                                                          |

### Remote

| Machine            | Pod ID         | Status   | Data                                                  |
| ------------------ | -------------- | -------- | ----------------------------------------------------- |
| 3xA100 PCIe RunPod | 88tclq24nzmtcr | Running  | E3 backup on volume, E4 training                      |
| 2xH100 Vast.ai     | N/A            | Running  | E2 training                                           |
| 1xA100 SXM RunPod  | 8gtmbb4voxsy3s | **Stop** | E1 data lost (container disk wiped), no longer needed |

### HuggingFace

- Model: [XiangJinYu/Qwen3-1.7B-GameRL-AdaptiveCurriculum](https://huggingface.co/XiangJinYu/Qwen3-1.7B-GameRL-AdaptiveCurriculum)
- Contains E3 checkpoint-199 (adapter_model.safetensors + adapter_config.json)

## Analysis Notes

### Why E1 vs E3 plots show different starting points

The win-rate curves and response-length curves start at different values for E1 and E3 despite using the same base model. Root causes:

1. **Game mix difference**: E1 trains only KuhnPoker (shorter dialogues, ~400 tok), while E3 trains KP+TTT+SN (TTT/SN need longer responses for board state / negotiation). The avg response length is a **mix-weighted average**, so E3 is naturally higher. At step 1 both are ~550 tok; by step 10 E3 peaks at ~1100 while E1 only ~750 — purely from game type, not model divergence.

2. **Eval sparsity + async scheduling**: Each eval point has only 1-7 games. E1 (batch=64, 16 workers) and E3 (batch=128, 128 workers) trigger evals at different iteration numbers. The sliding window (n=30) at the leftmost edge has only a half-window of data, amplifying noise. The underlying base model is identical.

3. **Batch size difference**: E1 uses batch=64 (64 mini-batches/step), E3 uses batch=128 (128 mini-batches/step). Each "step" in E3 processes 2x more data, so per-step learning dynamics differ even at step 1.

**Conclusion**: Starting points are the same model; visual differences come from game composition and eval sampling noise. Not a bug.

## Open Questions

- Will E2 (uniform) vs E3/E4 (adaptive) show meaningful difference? (core contribution — E2 still running)
- ~~Will E4 (learning progress) outperform E3 (inverse WR)?~~ **YES on TTT (65% vs 57%), mixed on other games**
- Does E4 also show math benchmark transfer like E3? (benchmark running now)
- E1 checkpoint lost — cannot run benchmark eval on single-game RL model
- E5 (Uncertainty sampling) deprioritized — E2/E3/E4 provide sufficient comparison for the paper

## Current Status (as of 2026-03-12 05:30 UTC+8)

**ALL EXPERIMENTS AND BENCHMARKS COMPLETE.**

- E2 training finished: 170 steps (30+170=200 effective), 2 NaN skips total
- E2 benchmark done: GSM8K 72/74% (step 130/199), MATH500 45/49%
- E4 benchmark done: GSM8K 74/72% (ckpt-100/199), MATH500 48/53%
- Paper fully updated with all 4 experiments + appendix
- HuggingFace model card updated with E2 + E4 adapters

## Paper Status

- `paper/main.tex` + `paper/references.bib` — v1 draft completed
- 38 citations, all verified against source papers
- Figures embedded from `figures/` (PDF format)
- Key caveat noted: our eval uses Gemini-2.0-Flash-Lite while SPIRAL uses Gemini-2.0-Flash (stronger)
- Paper is honest about incomplete E2/E4 data — structured to work with E1/E3 comparison, E2/E4 to be added

## Remaining Work

All major tasks completed:

1. ~~Investigate E2 NaN~~ DONE
2. ~~E4 training~~ DONE
3. ~~E4 benchmark~~ DONE — GSM8K 74/72%, MATH500 48/53%
4. ~~E2 training~~ DONE — 170 steps, 2 NaN skips
5. ~~E2 benchmark~~ DONE — GSM8K 72/74% (step 130/199), MATH500 45/49%
6. ~~Paper update~~ DONE — all 4 experiments, appendix added
7. ~~HuggingFace model card~~ DONE — E2+E4 adapters uploaded
8. **Stop A100 SXM pod** (8gtmbb4voxsy3s) — no longer needed
9. **Stop Vast.ai pod** — E2 complete, no longer needed
10. Compile final PDF

## Infrastructure Notes

- **RunPod SSH proxy** intermittently fails (kex_exchange_identification error). Workaround: webshell on port 8888 or wait and retry (switching local proxy node sometimes helps).
- **Vast.ai** SSH is more reliable but connections are slow to establish (~5s handshake).
- **Container disk vs volume**: Training outputs go to `/root/outputs/` (container disk, NOT persistent). Always backup to `/workspace/` (volume) after training completes. E1 data was lost due to this.
- **collector.py patch**: On machines with <3 GPUs, need `range(max(1, int(...)-1))` in collector.py line 71 to prevent vLLM Actor from claiming all GPUs.
- **game_scheduler.py patch**: For adaptive samplers, line 59 needs `env_id=job_info["env_id"]` added to `env_sampler.update()` call.
- **reinforce_learner.py patch**: Added `import math` and NaN guard in `_update()` — checks for NaN loss in mini-steps and NaN gradients; zeros gradients and skips optimizer step if detected. Original had no protection.
- **utils.py patch**: Added `_load_lora_state()` function using `safetensors.torch.load_file` + `set_peft_model_state_dict`. Was referenced but never defined (UB framework bug).
- **vLLM V1 engine issue**: On RunPod after training completes, `VLLM_USE_V1=0` must be set for benchmark eval to avoid "No available memory for cache blocks" error.
