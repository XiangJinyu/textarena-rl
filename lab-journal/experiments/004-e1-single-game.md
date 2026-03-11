---
id: "004"
slug: e1-single-game-kuhnpoker
type: hypothesis
status: completed
created: 2026-03-11
concluded: 2026-03-11
depends_on: ["003"]
conclusion_type: quantitative
conclusion: "1.7B model trained on KuhnPoker self-play achieves 22.2% WR vs Gemini on KuhnPoker, 45.6% on TicTacToe (OOD), 27.3% on SimpleNegotiation (OOD). Massive improvement from 0% base."
tags: [e1, training, kuhnpoker, self-play, baseline]
commit: ""
---

# 004: E1 — Single-Game KuhnPoker Self-Play Training

## Question

Can Qwen3-1.7B-Base learn to play KuhnPoker through self-play RL, and does this transfer to other games?

## Method

- Model: Qwen/Qwen3-1.7B-Base, LoRA (rank=32, alpha=32)
- Framework: UnstableBaselines, REINFORCE learner
- Game: KuhnPoker-v0-train, mirror self-play
- Steps: 199 (of 200 target)
- Hardware: 1x A100 SXM 80GB, gpu_memory_utilization=0.6
- Training time: ~3.3 hours
- Config: batch=64, lr=1e-5, grad_clip=0.2, train_workers=16, eval_workers=2

## Evidence

### Win Rates vs Gemini-2.0-Flash-Lite (during training eval)

| Game                    | Base (E0)        | After E1 Training | Delta  |
| ----------------------- | ---------------- | ----------------- | ------ |
| KuhnPoker (trained)     | 0% (all invalid) | **22.2%**         | +22.2% |
| TicTacToe (OOD)         | 0% (all invalid) | **45.6%**         | +45.6% |
| SimpleNegotiation (OOD) | 0% (all invalid) | **27.3%**         | +27.3% |

### Training Metrics

- 199 learning steps completed, 0 OOM exceptions (after config tuning)
- 199 LoRA checkpoints saved
- ~250 eval games played during training
- Average response length: ~500-800 tokens
- Training was stable throughout (no thinking collapse observed)

## Interpretation

1. **Self-play works on 1.7B**: Even a 1.7B base model can learn game-playing through self-play RL — this is novel (SPIRAL only tested >=4B).

2. **Cross-game transfer is real**: The model was only trained on KuhnPoker but achieved 45.6% WR on TicTacToe — near competitive with Gemini on an unseen game. This validates SPIRAL's finding that game training transfers general reasoning.

3. **Format learning succeeded**: Base model started with 100% invalid actions (E0). After training, it learned to produce valid actions in the correct format.

4. **22.2% vs Gemini on KuhnPoker is reasonable**: The model is still weaker than Gemini (a much larger model), but going from 0% to 22% is significant improvement.

## Next

- 005: E2 — Multi-game uniform training. Will adding TicTacToe and SimpleNegotiation improve all three games?
