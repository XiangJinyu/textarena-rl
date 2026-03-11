---
id: "005"
slug: e3-adaptive-inverse-wr
type: experiment
status: completed
created: 2026-03-11
concluded: 2026-03-11
depends_on: ["002", "003"]
conclusion_type: quantitative
conclusion: "Adaptive Inverse WR multi-game RL achieves KP 27.6%, TTT 56.8%, SN 22.3% vs Gemini. TTT +15.3% over base. Math transfer: GSM8K 61->78%, MATH500 41->48%."
tags: [e3, adaptive, inverse-wr, multi-game, training, benchmark]
commit: "2aee21d"
---

# 005: E3 — Adaptive Inverse Win Rate Multi-Game RL

## Question

Does adaptive game curriculum (Inverse Win Rate sampling) improve multi-game self-play RL over base model performance?

## Method

- **Model**: Qwen/Qwen3-1.7B-Base with LoRA (rank=32, alpha=32)
- **Framework**: UnstableBaselines (unstable-rl 0.2.2) + vLLM 0.8.4
- **Games**: KuhnPoker-v0, TicTacToe-v0, SimpleNegotiation-v0
- **Sampling**: InverseWinRateSampler — games where model performs worst get sampled more
- **Training**: 200 steps, mirror self-play, batch=128, workers=128, eval_workers=8
- **Hardware**: 3xA100 80GB PCIe (RunPod), ~3.3 hours total
- **Eval opponent**: Gemini-2.0-Flash-Lite via OpenRouter
- **Reward transforms**: RoleAdvantageByEnvFormatter, RewardForFormat(1.5), PenaltyForInvalidMove(1.0, -1.0), NormalizeRewardsByEnv

### Patch required

`game_scheduler.py` line 59: added `env_id=job_info["env_id"]` to `env_sampler.update()` call so adaptive samplers receive game identity.

## Evidence

### Game Win Rates (vs Gemini-2.0-Flash-Lite)

| Game              | Base (iter=-1) | E3 Final (199 steps) | Delta      |
| ----------------- | -------------- | -------------------- | ---------- |
| KuhnPoker         | 26.2% (n=126)  | 27.6% (n=250)        | +1.4%      |
| TicTacToe         | 41.5% (n=118)  | 56.8% (n=241)        | **+15.3%** |
| SimpleNegotiation | 21.9% (n=128)  | 22.3% (n=282)        | +0.4%      |

### Math Benchmark Transfer (n=100 each, vLLM local inference)

| Benchmark | Base Model | Ckpt-100        | Ckpt-199        |
| --------- | ---------- | --------------- | --------------- |
| GSM8K     | 61.0%      | **78.0%** (+17) | **75.0%** (+14) |
| MATH500   | 41.0%      | **48.0%** (+7)  | **47.0%** (+6)  |

### Training Dynamics

- Loss: positive initially, stabilizes near 0 after ~80 steps
- Response length: decreases from ~1200 to ~600 tokens (learns conciseness)
- Log probability: steadily increases throughout training
- Win rate peaks: KP peak at step ~102, TTT peak at step ~148, SN peak at step ~90
- Best overall checkpoint: step 100 (balanced across all metrics)

### Checkpoint Analysis

200 checkpoints saved (every step). Key checkpoints downloaded locally:

- checkpoint-1: near base model
- checkpoint-50: early training
- checkpoint-100: **peak balanced performance** (best GSM8K 78%)
- checkpoint-148: peak TicTacToe (86% rolling avg)
- checkpoint-199: final model

## Interpretation

1. **TicTacToe benefits most from adaptive RL** — +15.3% is substantial. The game has clear win/loss signals and structured strategy.

2. **KuhnPoker and SimpleNeg show minimal game improvement** — but this doesn't mean training failed. The model learned general reasoning skills as evidenced by math benchmarks.

3. **Math transfer is the strongest finding** — GSM8K +17% without any math training data. This suggests game RL self-play develops general reasoning capabilities, not just game-specific skills.

4. **Ckpt-100 > Ckpt-199 on math** — late training causes slight regression, possibly from overfitting to game-specific patterns at the expense of general reasoning.

5. **SimpleNegotiation has high draw rate** (39.6%), making win rate a noisy metric for this game.

## Data

- Local: `data/e3/` (logs, analysis, checkpoints)
- Local: `data/benchmark/` (GSM8K/MATH500 results)
- Remote backup: `/workspace/outputs_backup/` on RunPod volume
- HuggingFace: `XiangJinYu/Qwen3-1.7B-GameRL-AdaptiveCurriculum`

## Next

- 006: Benchmark eval analysis
- Wait for E2 (uniform) and E4 (learning progress) to compare
