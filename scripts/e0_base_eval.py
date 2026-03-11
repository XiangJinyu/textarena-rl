"""E0: Base model evaluation — Qwen3-1.7B-Base without any training.

Evaluates the raw base model on games against random opponent to establish
the pre-training baseline. This tells us: can 1.7B even play these games at all?
"""

import os, json, time

os.environ["OPENROUTER_API_KEY"] = (
    "OPENROUTER_API_KEY_PLACEHOLDER"
)

import textarena as ta
from vllm import LLM, SamplingParams


MODEL_NAME = "Qwen/Qwen3-1.7B-Base"
NUM_GAMES = 30  # per env per opponent
GAMES = ["KuhnPoker-v0-train", "TicTacToe-v0-train", "SimpleNegotiation-v0-train"]


# Simple prompt template for Qwen3 base
def format_prompt(observation):
    return f"""<|im_start|>system
You are playing a game. Think step by step, then provide your action inside \\boxed{{}}.
<|im_end|>
<|im_start|>user
{observation}
<|im_end|>
<|im_start|>assistant
"""


print(f"Loading model {MODEL_NAME}...")
llm = LLM(model=MODEL_NAME, max_model_len=4096, gpu_memory_utilization=0.4)
sampling_params = SamplingParams(temperature=0.6, top_p=0.95, max_tokens=2048)

import re


def extract_action(text, env_id):
    """Extract action from model output."""
    # Try \boxed{...}
    match = re.search(r"\\boxed\{([^}]*)\}", text)
    if match:
        action = match.group(1).strip()
        if "[" not in action:
            action = f"[{action}]"
        return action
    # Try [Action] format
    match = re.findall(r"\[([^\]]+)\]", text)
    if match:
        return f"[{match[-1]}]"
    return None


class VLLMAgent:
    def __init__(self, llm, sampling_params):
        self.llm = llm
        self.sampling_params = sampling_params

    def __call__(self, observation):
        prompt = format_prompt(observation)
        outputs = self.llm.generate([prompt], self.sampling_params)
        text = outputs[0].outputs[0].text
        action = extract_action(text, "")
        return action if action else "[Check]"  # fallback


def play_game(env_id, agent_player, opponent, num_games):
    results = {"win": 0, "loss": 0, "draw": 0, "invalid": 0, "total": num_games}

    for game_i in range(num_games):
        env = ta.make(env_id)
        env.reset(num_players=2, seed=int(time.time_ns()) % (2**31))

        agents = {agent_player: vllm_agent, 1 - agent_player: opponent}

        done = False
        turns = 0
        max_turns = 50
        while not done and turns < max_turns:
            try:
                pid, obs = env.get_observation()
                action = agents[pid](obs)
                if action is None:
                    results["invalid"] += 1
                    break
                done, info = env.step(action)
                turns += 1
            except Exception as e:
                print(f"  Game {game_i} error: {e}")
                results["invalid"] += 1
                done = True
                break

        if done:
            try:
                rewards = env.close()
                if rewards[agent_player] > rewards[1 - agent_player]:
                    results["win"] += 1
                elif rewards[agent_player] < rewards[1 - agent_player]:
                    results["loss"] += 1
                else:
                    results["draw"] += 1
            except:
                results["invalid"] += 1
        else:
            results["draw"] += 1  # timeout = draw

        if (game_i + 1) % 10 == 0:
            wr = results["win"] / (game_i + 1) * 100
            print(f"  [{env_id}] Game {game_i + 1}/{num_games}: WR={wr:.1f}%")

    results["win_rate"] = results["win"] / num_games
    return results


# Create agents
vllm_agent = VLLMAgent(llm, sampling_params)
gemini_agent = ta.agents.OpenRouterAgent("google/gemini-2.0-flash-lite-001")

# Run evaluation
all_results = {}
print("=" * 60)
print(f"E0: Base Model Evaluation — {MODEL_NAME}")
print(f"Games per env: {NUM_GAMES}")
print("=" * 60)

for env_id in GAMES:
    print(f"\n--- {env_id} vs Gemini-Flash-Lite ---")
    results = play_game(
        env_id, agent_player=0, opponent=gemini_agent, num_games=NUM_GAMES
    )
    all_results[f"{env_id}_vs_gemini_p0"] = results
    print(
        f"  Result: WR={results['win_rate'] * 100:.1f}%, W={results['win']}, L={results['loss']}, D={results['draw']}, Invalid={results['invalid']}"
    )

    # Also play as player 1
    print(f"\n--- {env_id} vs Gemini-Flash-Lite (as P1) ---")
    results_p1 = play_game(
        env_id, agent_player=1, opponent=gemini_agent, num_games=NUM_GAMES
    )
    all_results[f"{env_id}_vs_gemini_p1"] = results_p1
    print(
        f"  Result: WR={results_p1['win_rate'] * 100:.1f}%, W={results_p1['win']}, L={results_p1['loss']}, D={results_p1['draw']}, Invalid={results_p1['invalid']}"
    )

    avg_wr = (results["win_rate"] + results_p1["win_rate"]) / 2
    all_results[f"{env_id}_vs_gemini_avg"] = {"win_rate": avg_wr}
    print(f"  Average WR (P0+P1): {avg_wr * 100:.1f}%")

# Summary
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
for env_id in GAMES:
    avg = all_results[f"{env_id}_vs_gemini_avg"]["win_rate"]
    print(f"  {env_id}: {avg * 100:.1f}% avg win rate vs Gemini-Flash-Lite")

# Save results
output_path = "/workspace/e0_results.json"
with open(output_path, "w") as f:
    json.dump(
        {
            "experiment": "E0",
            "model": MODEL_NAME,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "num_games_per_env": NUM_GAMES,
            "results": all_results,
        },
        f,
        indent=2,
    )
print(f"\nResults saved to {output_path}")
