# Experiment Plan: Adaptive Game Curriculum for Multi-Turn Self-Play RL

> Created: 2026-03-11
> Status: In progress (E0/E1/E3 completed, E2/E4 running)

---

## 1. Motivation

### Background

SPIRAL (arXiv:2506.24119) demonstrated that LLMs can develop transferable reasoning capabilities through self-play on zero-sum text games, without any human-curated data. When training on multiple games simultaneously (TicTacToe + KuhnPoker + SimpleNegotiation), multi-game training outperforms any single-game specialist.

### Problem

In multi-game training, SPIRAL and UnstableBaselines both use **uniform random sampling** to decide which game to play at each training step. This means each game receives equal training resources regardless of the model's current proficiency.

This is suboptimal because:

- A game where the model already achieves 80% win rate gets the same resources as one where it only achieves 30%
- Training compute is wasted on games where the model has already saturated
- Games where the model struggles (and has the most room to improve) are under-resourced

### Our Hypothesis

**Adaptive game curriculum** — dynamically adjusting the sampling probability of each game based on the model's current performance — should improve training efficiency and final performance compared to uniform sampling.

### Why This Is a Valid Contribution

1. Neither SPIRAL nor UnstableBaselines explored adaptive game selection
2. Curriculum learning is a well-established technique in RL (Bengio et al. 2009, Portelas et al. 2020), but has not been applied to multi-game LLM self-play
3. The implementation is simple (~20 lines of code change) but the insight is non-trivial
4. This naturally produces a clean ablation study: same model, same games, same hyperparameters, only the sampling strategy changes

---

## 2. Hardware

Original plan was 3xL40S, but actual hardware used:

- **E0/E1**: RunPod 1x A100 SXM 80GB ($1.39/h)
- **E3/E4**: RunPod 3x A100 PCIe 80GB ($3.57/h)
- **E2**: Vast.ai 2x H100 80GB HBM3
- **Benchmark eval**: RunPod 3x A100 PCIe (vLLM on single GPU)

## 3. Software Stack

- **Framework**: UnstableBaselines (pip install unstable-rl)
- **Environments**: TextArena v0.6.9 (pip install textarena)
- **Inference**: vLLM (bundled with unstable-rl)
- **Tracking**: Weights & Biases

## 4. Model

- **Primary**: `Qwen/Qwen3-1.7B-Base` (all ablations)
- **Final run** (if time permits): `Qwen/Qwen3-4B-Base` (best config only)

## 5. Training Configuration (Fixed Across All Experiments)

```
LoRA:
  rank: 32
  alpha: 32
  dropout: 0.0
  target_modules: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]

vLLM:
  temperature: 0.6
  max_tokens: 4096
  max_parallel_seq: 128
  max_loras: 8
  max_model_len: 8192

Training:
  learner: REINFORCELearner
  batch_size: 384
  mini_batch_size: 1
  learning_rate: 1e-5
  grad_clip: 0.2
  num_train_steps: 200
  num_train_workers: 384
  num_eval_workers: 16
  activation_checkpointing: true
  gradient_checkpointing: true

Reward Transforms:
  final: RoleAdvantageByEnvFormatter(tau=0.001)
  step: RewardForFormat(1.5) + PenaltyForInvalidMove(1.0, -1.0)
  sampling: NormalizeRewardsByEnv(True)

Games (multi-game experiments):
  train: [KuhnPoker-v0-train, TicTacToe-v0-train, SimpleNegotiation-v0-train]
  eval: [KuhnPoker-v0-train, TicTacToe-v0-train, SimpleTak-v0-train]

Eval Opponents:
  - google/gemini-2.0-flash-lite-001

Prompt Template: qwen3-zs
```

---

## 6. Experiment List

### Phase 0: Pre-Training Evaluation

| ID  | Description                                               | Purpose                         |
| --- | --------------------------------------------------------- | ------------------------------- |
| E0  | Qwen3-1.7B-Base, no training, eval on all games + MATH500 | Establish pre-training baseline |

### Phase 1: Baselines

| ID  | Games          | Sampling               | Purpose                           | Est. Time |
| --- | -------------- | ---------------------- | --------------------------------- | --------- |
| E1  | KuhnPoker only | N/A (single game)      | Single-game baseline              | ~3h       |
| E2  | KP + TTT + SN  | **Uniform** (1/3 each) | Multi-game baseline, core control | ~3h       |

### Phase 2: Adaptive Curriculum Variants (Our Method)

| ID  | Games         | Sampling Strategy     | Weight Formula         | Purpose                         | Est. Time |
| --- | ------------- | --------------------- | ---------------------- | ------------------------------- | --------- |
| E3  | KP + TTT + SN | **Inverse Win Rate**  | w(g) = 1 - WR(g)       | Focus on weakest game           | ~3h       |
| E4  | KP + TTT + SN | **Learning Progress** | w(g) = \|delta_WR(g)\| | Focus on fastest-improving game | ~3h       |
| E5  | KP + TTT + SN | **Uncertainty**       | w(g) = Var(WR(g))      | Focus on most unstable game     | ~3h       |

### Phase 3: Optional

| ID  | Games         | Sampling                       | Purpose                          |
| --- | ------------- | ------------------------------ | -------------------------------- |
| E6  | KP + TTT + SN | Inverse WR + temperature sweep | Sensitivity of temperature param |
| E7  | KP + TTT + SN | Best adaptive on Qwen3-4B      | Scale verification               |

### Controlled Variable Summary

| Variable | E1   | E2        | E3        | E4           | E5          |
| -------- | ---- | --------- | --------- | ------------ | ----------- |
| Model    | 1.7B | 1.7B      | 1.7B      | 1.7B         | 1.7B        |
| Games    | KP   | KP+TTT+SN | KP+TTT+SN | KP+TTT+SN    | KP+TTT+SN   |
| Sampling | -    | Uniform   | Inv-WR    | LearningProg | Uncertainty |
| LoRA     | same | same      | same      | same         | same        |
| LR       | 1e-5 | 1e-5      | 1e-5      | 1e-5         | 1e-5        |
| Steps    | 200  | 200       | 200       | 200          | 200         |
| Reward   | same | same      | same      | same         | same        |

**Only difference**: how the next game is sampled at each training step.

---

## 7. Evaluation Protocol

### During Training (automatic, every ~10 steps)

- Win rate vs gemini-flash-lite on each eval game (16 games per eval)

### Post-Training (manual, per experiment)

- In-domain win rates: KuhnPoker, TicTacToe, SimpleNegotiation (100 games each vs gemini-flash-lite)
- OOD win rates: PigDice, ConnectFour (50 games each vs gemini-flash-lite)
- MATH500 pass@1 (via lm-evaluation-harness, zero-shot)

### Metrics to Report

1. **Per-game win rate** (training games)
2. **Average in-domain win rate** (across 3 training games)
3. **Average OOD win rate** (across 2 unseen games)
4. **MATH500 accuracy** (reasoning transfer)
5. **Training curves** (win rate vs step)
6. **Game sampling distribution over time** (adaptive methods only)

---

## 8. Adaptive Curriculum Implementation

### E3: Inverse Win Rate Sampling

```python
class InverseWinRateSampler:
    """Sample games inversely proportional to current win rate."""

    def __init__(self, env_specs, ema_alpha=0.9, epsilon=0.05):
        self.env_specs = env_specs
        self.win_rates = {spec.env_id: EMA(alpha=ema_alpha) for spec in env_specs}
        self.epsilon = epsilon  # minimum sampling probability

    def update(self, env_id, win):
        self.win_rates[env_id].update(1.0 if win else 0.0)

    def sample(self):
        weights = {}
        for env_id, ema in self.win_rates.items():
            wr = ema.get() if ema.count > 0 else 0.5  # default 50% before data
            weights[env_id] = max(1.0 - wr, self.epsilon)
        total = sum(weights.values())
        probs = {k: v/total for k, v in weights.items()}
        return random.choices(list(probs.keys()), weights=list(probs.values()))[0]
```

### E4: Learning Progress Sampling

```python
class LearningProgressSampler:
    """Sample games proportional to recent win rate improvement."""

    def __init__(self, env_specs, window=20, epsilon=0.05):
        self.env_specs = env_specs
        self.history = {spec.env_id: deque(maxlen=window*2) for spec in env_specs}
        self.epsilon = epsilon

    def update(self, env_id, win):
        self.history[env_id].append(1.0 if win else 0.0)

    def sample(self):
        weights = {}
        for env_id, hist in self.history.items():
            if len(hist) < 10:
                weights[env_id] = 1.0  # not enough data, sample uniformly
            else:
                mid = len(hist) // 2
                old_wr = sum(list(hist)[:mid]) / mid
                new_wr = sum(list(hist)[mid:]) / (len(hist) - mid)
                progress = abs(new_wr - old_wr)  # learning speed
                weights[env_id] = max(progress, self.epsilon)
        total = sum(weights.values())
        probs = {k: v/total for k, v in weights.items()}
        return random.choices(list(probs.keys()), weights=list(probs.values()))[0]
```

### E5: Uncertainty-Based Sampling

```python
class UncertaintySampler:
    """Sample games proportional to win rate variance (uncertainty)."""

    def __init__(self, env_specs, window=30, epsilon=0.05):
        self.env_specs = env_specs
        self.history = {spec.env_id: deque(maxlen=window) for spec in env_specs}
        self.epsilon = epsilon

    def update(self, env_id, win):
        self.history[env_id].append(1.0 if win else 0.0)

    def sample(self):
        weights = {}
        for env_id, hist in self.history.items():
            if len(hist) < 5:
                weights[env_id] = 1.0
            else:
                variance = np.var(list(hist))
                weights[env_id] = max(variance, self.epsilon)
        total = sum(weights.values())
        probs = {k: v/total for k, v in weights.items()}
        return random.choices(list(probs.keys()), weights=list(probs.values()))[0]
```

---

## 9. Timeline

```
[T+0.0h]   Start RunPod 3xL40S, install env
[T+1.0h]   E0: base model eval
[T+1.5h]   E1 start: single-game baseline  |  code adaptive samplers
[T+4.5h]   E1 done → E2 start: uniform multi-game baseline
[T+7.5h]   E2 done → E3 start: inverse win rate
[T+10.5h]  E3 done → E4 start: learning progress
[T+13.5h]  E4 done → E5 start: uncertainty (if time permits)
[T+16.5h]  All training done
[T+16.5h]  Final evals: all checkpoints on games + MATH500 (~2h)
[T+18.5h]  Analysis + visualization (~1h)
[T+19.5h]  LaTeX paper writing (~3-4h)
[T+23h]    Done
[T+23h+]   Optional: 4B final run with best config
```

---

## 10. Expected Outcomes

### Optimistic Scenario

- Adaptive curriculum (E3 or E4) achieves 5-10% higher average win rate than uniform (E2)
- Training curves show faster convergence for adaptive methods
- Reasoning transfer (MATH500) also improves

### Neutral Scenario

- Final performance similar, but training curves show adaptive converges faster
- Different adaptive methods excel on different games → interesting analysis
- Still publishable: efficiency gain is valuable

### Pessimistic Scenario

- No significant difference between adaptive and uniform
- Analysis: the three games may be too similar in difficulty, or 200 steps too few to see curriculum effects
- Still reportable as negative result with analysis of why

---

## 11. Paper Outline

**Title**: Adaptive Game Curriculum for Multi-Turn Self-Play Reinforcement Learning

1. **Introduction**: Self-play RL for reasoning (SPIRAL), gap in curriculum design
2. **Related Work**: SPIRAL, UnstableBaselines, curriculum learning in RL
3. **Method**: Adaptive game sampling strategies (3 variants)
4. **Experiments**: Setup, baselines, results
5. **Analysis**:
   - Training dynamics (convergence speed)
   - Game sampling distribution evolution
   - Per-game performance breakdown
   - OOD transfer comparison
   - Reasoning benchmark transfer
6. **Discussion**: When does adaptive help? Which strategy is best and why?
7. **Conclusion**
