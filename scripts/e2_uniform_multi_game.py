"""E2: Multi-game Uniform baseline — KuhnPoker + TicTacToe + SimpleNegotiation.

Mirror self-play with uniform random game sampling (equal probability for each game).
This is the core control group for our adaptive curriculum experiments.
"""

import os, time, ray, unstable
import unstable.reward_transformations as retra

os.environ["OPENROUTER_API_KEY"] = (
    "OPENROUTER_API_KEY_PLACEHOLDER"
)

MODEL_NAME = "Qwen/Qwen3-1.7B-Base"
MAX_TRAIN_SEQ_LEN = None
MAX_GENERATION_LENGTH = 4096

lora_config = {
    "lora_rank": 32,
    "lora_alpha": 32,
    "lora_dropout": 0.0,
    "target_modules": [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
}
vllm_config = {
    "model_name": MODEL_NAME,
    "temperature": 0.6,
    "max_tokens": MAX_GENERATION_LENGTH,
    "max_parallel_seq": 32,
    "max_loras": 4,
    "lora_config": lora_config,
    "max_model_len": 4096,
    "gpu_memory_utilization": 0.6,
}

ray.init(namespace="unstable")

# Multi-game: KuhnPoker + TicTacToe + SimpleNegotiation with UNIFORM sampling
env_sampler = unstable.samplers.env_samplers.UniformRandomEnvSampler(
    train_env_specs=[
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
    ],
    eval_env_specs=[
        unstable.EvalEnvSpec(
            env_id="KuhnPoker-v0-train", num_players=2, prompt_template="qwen3-zs"
        ),
        unstable.EvalEnvSpec(
            env_id="TicTacToe-v0-train", num_players=2, prompt_template="qwen3-zs"
        ),
        unstable.EvalEnvSpec(
            env_id="SimpleNegotiation-v0-train",
            num_players=2,
            prompt_template="qwen3-zs",
        ),
    ],
)

tracker = unstable.Tracker.options(name="Tracker").remote(
    run_name=f"E2-Uniform-MultiGame-{MODEL_NAME.split('/')[-1]}-{int(time.time())}",
    wandb_project=None,
)

model_registry = unstable.ModelRegistry.options(name="ModelRegistry").remote(
    tracker=tracker
)
ray.get(model_registry.add_checkpoint.remote(uid="base", path=None, iteration=0))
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
    max_buffer_size=64 * 2,
    tracker=tracker,
    final_reward_transformation=retra.ComposeFinalRewardTransforms(
        [retra.RoleAdvantageByEnvFormatter()]
    ),
    step_reward_transformation=retra.ComposeStepRewardTransforms(
        [retra.RewardForFormat(1.5), retra.PenaltyForInvalidMove(1.0, -1.0)]
    ),
    sampling_reward_transformation=retra.ComposeSamplingRewardTransforms(
        [retra.NormalizeRewardsByEnv(True)]
    ),
)

collector = unstable.Collector.options(name="Collector").remote(
    vllm_config=vllm_config,
    tracker=tracker,
    buffer=step_buffer,
    game_scheduler=game_scheduler,
)

# Use num_gpus=0.5 to share single GPU between Learner and vLLM Actor
learner = unstable.REINFORCELearner.options(num_gpus=0.5, name="Learner").remote(
    model_name=MODEL_NAME,
    lora_cfg=lora_config,
    batch_size=64,
    mini_batch_size=1,
    learning_rate=1e-5,
    grad_clip=0.2,
    buffer=step_buffer,
    tracker=tracker,
    model_registry=model_registry,
    activation_checkpointing=True,
    gradient_checkpointing=True,
    use_trainer_cache=False,
)
ray.get(
    learner.initialize_algorithm.remote(
        max_train_len=MAX_TRAIN_SEQ_LEN, max_generation_len=MAX_GENERATION_LENGTH
    )
)

try:
    collector.collect.remote(num_train_workers=16, num_eval_workers=2)
    ray.get(learner.train.remote(200))
finally:
    ray.kill(collector, no_restart=True)
    ray.shutdown()
