# Lab Journal — TextArena Multi-Turn Agentic RL

Updated: 2026-03-11

## Current State

Literature survey (exp 001) and experiment plan (exp 002) completed.
Ready to start execution: open RunPod and begin training.

**Key docs**:

- `docs/research-notes.md` — SOTA data, environment recommendations, paper list
- `docs/experiment-plan.md` — Full experiment plan with configs, timeline, adaptive sampling code

## Research Question

In multi-game self-play RL training for LLMs, does adaptive game curriculum (dynamically adjusting which game to train on based on model performance) improve over uniform random game selection?

## Core Contribution

**Adaptive Game Curriculum**: 3 variants of performance-aware game sampling:

1. Inverse Win Rate — focus on weakest game
2. Learning Progress — focus on fastest-improving game
3. Uncertainty — focus on most unstable game

## Experiment Summary

| ID  | Type             | Sampling          | Purpose               |
| --- | ---------------- | ----------------- | --------------------- |
| E0  | Eval only        | N/A               | Pre-training baseline |
| E1  | Single-game (KP) | N/A               | Single-game baseline  |
| E2  | Multi-game       | Uniform           | Core control group    |
| E3  | Multi-game       | Inverse WR        | Our method variant 1  |
| E4  | Multi-game       | Learning Progress | Our method variant 2  |
| E5  | Multi-game       | Uncertainty       | Our method variant 3  |

Model: Qwen3-1.7B-Base, LoRA, UnstableBaselines framework, 3xL40S, ~3h per run.

## Key Findings So Far

1. SPIRAL is SOTA but requires 8xH100; UnstableBaselines is practical for 3x24GB GPUs
2. Neither SPIRAL nor UB explored adaptive game selection — this is our gap
3. SPIRAL's RAE (alpha=0.95) and UB's RoleAdvantageByEnvFormatter (tau=0.001) implement the same idea differently
4. No one has trained models < 4B with self-play on TextArena — 1.7B results are novel regardless of direction

## Open Questions

- Will adaptive curriculum show meaningful gains over uniform in 200 steps?
- Will 1.7B model be large enough to exhibit reasoning transfer?
- Which adaptive strategy (Inv-WR / LP / Uncertainty) works best?

## Suggested Next

- 003: Execute experiments on RunPod
