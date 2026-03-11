---
id: "003"
slug: e0-base-eval
type: exploration
status: running
created: 2026-03-11
concluded:
depends_on: ["002"]
conclusion_type: quantitative
conclusion: "1.7B base model produces 100% invalid actions against Gemini — 0% win rate. Expected for raw base model without instruction tuning."
tags: [eval, baseline, 1.7b, e0]
commit: ""
---

# 003: E0 — Base Model Evaluation

## Question

Can Qwen3-1.7B-Base play TextArena games at all without any training?

## Method

- Model: Qwen/Qwen3-1.7B-Base (no training, no instruction tuning)
- Opponent: Gemini-2.0-Flash-Lite via OpenRouter
- Games: KuhnPoker-v0-train, TicTacToe-v0-train, SimpleNegotiation-v0-train
- 30 games per env per direction (P0 and P1)
- vLLM 0.8.4, temperature=0.6, max_tokens=2048
- Hardware: 1x A100 SXM 80GB

## Evidence (partial — SimpleNegotiation still running)

| Game              | P0 WR   | P1 WR   | Avg WR  | Invalid |
| ----------------- | ------- | ------- | ------- | ------- |
| KuhnPoker         | 0.0%    | 0.0%    | 0.0%    | 60/60   |
| TicTacToe         | 0.0%    | 0.0%    | 0.0%    | 60/60   |
| SimpleNegotiation | pending | pending | pending | pending |

All games resulted in invalid actions — the base model cannot produce correctly formatted actions (e.g. `[Bet]`, `[Check]`, etc.).

## Interpretation

This is **expected and does not block RL training**:

1. Base models without instruction tuning don't know action format
2. SPIRAL's Qwen3-4B-Base also starts with very low win rates
3. UnstableBaselines has `RewardForFormat(1.5)` and `PenaltyForInvalidMove` to teach format
4. Self-play RL training is specifically designed to teach both format AND strategy from scratch

The key question for E1 is: can the model learn format within the first ~20-50 training steps?

## Next

- 004: E1 single-game KuhnPoker training — will show if 1.7B can learn
