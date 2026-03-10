---
id: "002"
slug: experiment-plan
type: exploration
status: completed
created: 2026-03-11
concluded: 2026-03-11
depends_on: ["001"]
conclusion_type: insight
conclusion: "Finalized experiment plan: adaptive game curriculum for multi-game self-play RL, 5 core experiments on 1.7B, ablation over 3 sampling strategies."
tags: [plan, curriculum, sampling, adaptive]
commit: ""
---

# 002: Experiment Plan — Adaptive Game Curriculum

## Question

How should we design experiments to demonstrate that adaptive game curriculum improves multi-game self-play RL training?

## Method

Discussion and iterative refinement of experiment design.

## Key Decisions

1. **Core contribution**: Adaptive game curriculum (not tau tuning)
2. **All ablation on 1.7B first**, 4B only as final verification
3. **Single controlled variable**: only change sampling strategy, fix everything else
4. **Three adaptive variants**: Inverse Win Rate, Learning Progress, Uncertainty
5. **Baselines**: no-training (E0), single-game (E1), multi-game uniform (E2)

## Full Plan

See `docs/experiment-plan.md` for complete details.

## Next

- 003: Start RunPod and run experiments
