"""Adaptive game curriculum samplers for multi-game self-play RL.

These samplers dynamically adjust game selection probabilities based on
the model's current performance, replacing the uniform random strategy.
"""

import random, math
from collections import deque
from typing import List, Optional
from unstable._types import TrainEnvSpec, EvalEnvSpec, GameInformation
from unstable.samplers.env_samplers import BaseEnvSampler


class InverseWinRateSampler(BaseEnvSampler):
    """Sample games inversely proportional to current win rate.

    Games where the model performs poorly get more training resources.
    Intuition: "focus on the weakest game" — like a student studying
    their worst subject more.
    """

    def __init__(
        self,
        train_env_specs,
        eval_env_specs=None,
        rng_seed=489,
        ema_alpha=0.9,
        epsilon=0.05,
    ):
        super().__init__(train_env_specs, eval_env_specs, rng_seed)
        self.ema_alpha = ema_alpha
        self.epsilon = epsilon
        # Track win rate per environment
        self.win_rates = {}
        self.counts = {}
        for spec in self._train:
            self.win_rates[spec.env_id] = 0.5  # start at 50% (neutral)
            self.counts[spec.env_id] = 0
        # Track sampling history for analysis
        self.sample_history = []

    def sample(self, kind="train"):
        if kind == "eval":
            return self._rng.choice(self._eval)
        # Compute weights: lower win rate -> higher weight
        weights = {}
        for spec in self._train:
            wr = self.win_rates[spec.env_id]
            weights[spec.env_id] = max(1.0 - wr, self.epsilon)
        total = sum(weights.values())
        probs = {k: v / total for k, v in weights.items()}
        # Sample
        env_ids = list(probs.keys())
        chosen = self._rng.choices(env_ids, weights=[probs[e] for e in env_ids])[0]
        self.sample_history.append(chosen)
        return next(s for s in self._train if s.env_id == chosen)

    def update(self, avg_actor_reward, avg_opponent_reward=None, env_id=None):
        if env_id is None or avg_actor_reward is None:
            return
        win = 1.0 if avg_actor_reward > 0 else (0.5 if avg_actor_reward == 0 else 0.0)
        self.counts[env_id] = self.counts.get(env_id, 0) + 1
        old = self.win_rates.get(env_id, 0.5)
        self.win_rates[env_id] = self.ema_alpha * old + (1 - self.ema_alpha) * win


class LearningProgressSampler(BaseEnvSampler):
    """Sample games proportional to recent win rate improvement speed.

    Games where the model is actively improving get more resources.
    Intuition: "invest where you're making progress" — maximize ROI.
    """

    def __init__(
        self,
        train_env_specs,
        eval_env_specs=None,
        rng_seed=489,
        window=40,
        epsilon=0.05,
    ):
        super().__init__(train_env_specs, eval_env_specs, rng_seed)
        self.window = window
        self.epsilon = epsilon
        self.history = {}
        for spec in self._train:
            self.history[spec.env_id] = deque(maxlen=window * 2)
        self.sample_history = []

    def sample(self, kind="train"):
        if kind == "eval":
            return self._rng.choice(self._eval)
        weights = {}
        for spec in self._train:
            hist = self.history[spec.env_id]
            if len(hist) < 10:
                weights[spec.env_id] = 1.0  # not enough data
            else:
                mid = len(hist) // 2
                old_wr = sum(list(hist)[:mid]) / mid
                new_wr = sum(list(hist)[mid:]) / (len(hist) - mid)
                progress = abs(new_wr - old_wr)
                weights[spec.env_id] = max(progress, self.epsilon)
        total = sum(weights.values())
        probs = {k: v / total for k, v in weights.items()}
        env_ids = list(probs.keys())
        chosen = self._rng.choices(env_ids, weights=[probs[e] for e in env_ids])[0]
        self.sample_history.append(chosen)
        return next(s for s in self._train if s.env_id == chosen)

    def update(self, avg_actor_reward, avg_opponent_reward=None, env_id=None):
        if env_id is None or avg_actor_reward is None:
            return
        win = 1.0 if avg_actor_reward > 0 else (0.5 if avg_actor_reward == 0 else 0.0)
        self.history[env_id].append(win)


class UncertaintySampler(BaseEnvSampler):
    """Sample games proportional to win rate variance (uncertainty).

    Games where performance is most unstable get more resources.
    Intuition: "clarify what you're unsure about" — reduce uncertainty.
    """

    def __init__(
        self,
        train_env_specs,
        eval_env_specs=None,
        rng_seed=489,
        window=30,
        epsilon=0.05,
    ):
        super().__init__(train_env_specs, eval_env_specs, rng_seed)
        self.window = window
        self.epsilon = epsilon
        self.history = {}
        for spec in self._train:
            self.history[spec.env_id] = deque(maxlen=window)
        self.sample_history = []

    def sample(self, kind="train"):
        if kind == "eval":
            return self._rng.choice(self._eval)
        weights = {}
        for spec in self._train:
            hist = self.history[spec.env_id]
            if len(hist) < 5:
                weights[spec.env_id] = 1.0
            else:
                vals = list(hist)
                mean = sum(vals) / len(vals)
                variance = sum((v - mean) ** 2 for v in vals) / len(vals)
                weights[spec.env_id] = max(variance, self.epsilon)
        total = sum(weights.values())
        probs = {k: v / total for k, v in weights.items()}
        env_ids = list(probs.keys())
        chosen = self._rng.choices(env_ids, weights=[probs[e] for e in env_ids])[0]
        self.sample_history.append(chosen)
        return next(s for s in self._train if s.env_id == chosen)

    def update(self, avg_actor_reward, avg_opponent_reward=None, env_id=None):
        if env_id is None or avg_actor_reward is None:
            return
        win = 1.0 if avg_actor_reward > 0 else (0.5 if avg_actor_reward == 0 else 0.0)
        self.history[env_id].append(win)
