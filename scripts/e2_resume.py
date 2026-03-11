"""E2-Resume: Uniform multi-game, resumed from ckpt-30, with NaN guard.

Changes from original E2:
1. Loads iteration-30 adapter via initial_lora_path
2. Source-patched reinforce_learner.py to skip NaN gradients
3. grad_clip increased to 1.0 (from 0.2)
4. Runs 170 more steps (30 already done + 170 = 200 total)
"""

import os, time, ray, unstable
import unstable.reward_transformations as retra

os.environ["OPENROUTER_API_KEY"] = (
    "OPENROUTER_API_KEY_PLACEHOLDER"
)

MODEL = "Qwen/Qwen3-1.7B-Base"
CKPT = "/root/outputs/2026-03-11/11-57-27/E2-Uniform-MultiGame-Qwen3-1.7B-Base-1773230242/checkpoints/iteration-30"

lora_cfg = dict(
    lora_rank=32,
    lora_alpha=32,
    lora_dropout=0.0,
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
)
vllm_cfg = dict(
    model_name=MODEL,
    temperature=0.6,
    max_tokens=4096,
    max_parallel_seq=64,
    max_loras=4,
    lora_config=lora_cfg,
    max_model_len=8192,
    gpu_memory_utilization=0.85,
)


# ── Setup ──────────────────────────────────────────────────────────────────────
ray.init(namespace="unstable")

specs_t = [
    unstable.TrainEnvSpec(
        env_id="KuhnPoker-v0-train",
        num_players=2,
        num_actors=2,
        prompt_template="qwen3-zs",
    ),
    unstable.TrainEnvSpec(
        env_id="TicTacToe-v0-train",
        num_players=2,
        num_actors=2,
        prompt_template="qwen3-zs",
    ),
    unstable.TrainEnvSpec(
        env_id="SimpleNegotiation-v0-train",
        num_players=2,
        num_actors=2,
        prompt_template="qwen3-zs",
    ),
]
specs_e = [
    unstable.EvalEnvSpec(
        env_id="KuhnPoker-v0-train", num_players=2, prompt_template="qwen3-zs"
    ),
    unstable.EvalEnvSpec(
        env_id="TicTacToe-v0-train", num_players=2, prompt_template="qwen3-zs"
    ),
    unstable.EvalEnvSpec(
        env_id="SimpleNegotiation-v0-train", num_players=2, prompt_template="qwen3-zs"
    ),
]

env_sampler = unstable.samplers.env_samplers.UniformRandomEnvSampler(
    train_env_specs=specs_t,
    eval_env_specs=specs_e,
)

tracker = unstable.Tracker.options(name="Tracker").remote(
    run_name=f"E2-Resume-Uniform-{int(time.time())}",
    wandb_project=None,
)

model_registry = unstable.ModelRegistry.options(name="ModelRegistry").remote(
    tracker=tracker
)
ray.get(model_registry.add_checkpoint.remote(uid="base", path=CKPT, iteration=30))
ray.get(model_registry.add_fixed.remote(name="google/gemini-2.0-flash-lite-001"))

model_sampler = unstable.samplers.model_samplers.BaseModelSampler(
    model_registry=model_registry
)

game_scheduler = unstable.GameScheduler.options(name="GameScheduler").remote(
    model_sampler=model_sampler,
    env_sampler=env_sampler,
    logging_dir=ray.get(tracker.get_log_dir.remote()),
)

step_buffer = unstable.StepBuffer.options(name="Buffer").remote(
    max_buffer_size=128,
    tracker=tracker,
    final_reward_transformation=retra.ComposeFinalRewardTransforms(
        [
            retra.RoleAdvantageByEnvFormatter(),
        ]
    ),
    step_reward_transformation=retra.ComposeStepRewardTransforms(
        [
            retra.RewardForFormat(1.5),
            retra.PenaltyForInvalidMove(1.0, -1.0),
        ]
    ),
    sampling_reward_transformation=retra.ComposeSamplingRewardTransforms(
        [
            retra.NormalizeRewardsByEnv(True),
        ]
    ),
)

collector = unstable.Collector.options(name="Collector").remote(
    vllm_config=vllm_cfg,
    tracker=tracker,
    buffer=step_buffer,
    game_scheduler=game_scheduler,
)

learner = unstable.REINFORCELearner.options(num_gpus=0.5, name="Learner").remote(
    model_name=MODEL,
    lora_cfg=lora_cfg,
    batch_size=64,
    mini_batch_size=1,
    learning_rate=1e-5,
    grad_clip=1.0,
    buffer=step_buffer,
    tracker=tracker,
    model_registry=model_registry,
    activation_checkpointing=True,
    gradient_checkpointing=True,
    use_trainer_cache=False,
    initial_lora_path=CKPT,
)
ray.get(
    learner.initialize_algorithm.remote(
        max_train_len=None,
        max_generation_len=4096,
    )
)

try:
    collector.collect.remote(num_train_workers=32, num_eval_workers=4)
    ray.get(
        learner.train.remote(170)
    )  # 170 new steps; combined with 30 pre-crash = 200 total
finally:
    ray.kill(collector, no_restart=True)
    ray.shutdown()
