---
id: "003"
slug: e0-base-eval
type: exploration
status: completed
created: 2026-03-11
concluded: 2026-03-11
depends_on: ["002"]
conclusion_type: quantitative
conclusion: "1.7B base model produces 100% invalid actions with raw prompt (0% WR), but achieves KP 26.2%, TTT 41.5%, SN 21.9% with UB's qwen3-zs prompt template."
tags: [eval, baseline, 1.7b, e0]
commit: ""
---

# 003: E0 — Base Model Evaluation

## Question

Can Qwen3-1.7B-Base play TextArena games at all without any training?

## Method

Two separate evaluations were conducted:

### E0 Script (raw prompt)

- Model: Qwen/Qwen3-1.7B-Base (no training, no instruction tuning)
- Opponent: Gemini-2.0-Flash-Lite via OpenRouter
- Games: KuhnPoker-v0-train, TicTacToe-v0-train, SimpleNegotiation-v0-train
- 30 games per env per direction (P0 and P1)
- vLLM 0.8.4, temperature=0.6, max_tokens=2048
- Hardware: 1x A100 SXM 80GB

### UB Framework Pre-Training Eval (iteration=-1)

- Same model, but using UB's `qwen3-zs` prompt template
- Automatically run by UnstableBaselines before training starts
- ~120 games per env, evaluated during E3 initialization

## Evidence

### E0 Script Results (raw prompt — no game-specific formatting)

| Game              | P0 WR | P1 WR | Avg WR | Invalid |
| ----------------- | ----- | ----- | ------ | ------- |
| KuhnPoker         | 0.0%  | 0.0%  | 0.0%   | 60/60   |
| TicTacToe         | 0.0%  | 0.0%  | 0.0%   | 60/60   |
| SimpleNegotiation | 0.0%  | 0.0%  | 0.0%   | 60/60   |

### UB Framework Results (qwen3-zs prompt template)

| Game              | Win Rate | n   |
| ----------------- | -------- | --- |
| KuhnPoker         | 26.2%    | 126 |
| TicTacToe         | 41.5%    | 118 |
| SimpleNegotiation | 21.9%    | 128 |

**The UB prompt template enables the base model to produce valid actions**, resulting in non-trivial win rates. This is the correct baseline for comparing against RL-trained models, since training also uses the same prompt template.

## Interpretation

1. **Prompt template matters enormously**: The same base model goes from 0% (raw) to 26-42% (with UB prompt) — prompt engineering alone accounts for significant game-playing ability.

2. **Base model is not starting from zero**: With proper prompting, the 1.7B base model already has meaningful game-playing ability. RL training improves upon this baseline, not from scratch.

3. **The correct baseline for RL comparison is the UB iteration=-1 data** (26.2%, 41.5%, 21.9%), not the E0 script's 0%. The E0 result demonstrates that prompt template design is critical, but is not a fair baseline for measuring RL improvement.

## Next

- 004: E1 single-game KuhnPoker training
