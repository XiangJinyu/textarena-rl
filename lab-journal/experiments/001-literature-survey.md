---
id: "001"
slug: literature-survey
type: exploration
status: completed
created: 2026-03-11
concluded: 2026-03-11
depends_on: []
conclusion_type: insight
conclusion: "SPIRAL is the SOTA approach for self-play RL on TextArena; UnstableBaselines is the lightweight alternative. KuhnPoker single-game self-play already yields +8.7% avg reasoning improvement."
tags: [survey, textarena, spiral, self-play, rl]
commit: ""
---

# 001: Literature Survey — TextArena Environments and Self-Play RL

## Question

What environments does TextArena offer? What are the SOTA methods and results for multi-turn agentic RL / self-play training on these environments?

## Method

- Fetched textarena.ai website and environments page
- Read full arXiv paper: TextArena (2504.11442)
- Read full arXiv paper: SPIRAL (2506.24119)
- Explored GitHub repos: TextArena, SPIRAL, UnstableBaselines
- Searched for related multi-turn agentic RL papers and awesome lists

## Evidence

### TextArena Platform

- **Paper**: arXiv:2504.11442 (Guertler et al., 2025)
- **GitHub**: github.com/LeonGuertler/TextArena (355 stars, 84 forks, 1020 commits)
- **100+ environments** as of v0.6.9 (Jul 2025):
  - **Single-player (16+)**: CarPuzzle, Crosswords, FifteenPuzzle, GuessTheNumber, GuessWho, Hangman, LogicPuzzle, Mastermind, MathProof, Minesweeper, Sudoku, TowerOfHanoi, TwentyQuestions, WordLadder, WordSearch, Wordle, ClassicalReasoningEvals
  - **Two-player (47+)**: Chess, Checkers, ConnectFour, TicTacToe, UltimateTicTacToe, Othello, Battleship, Breakthrough, Nim, Tak, SimpleTak, Stratego, KuhnPoker, Poker, LiarsDice, PigDice, IteratedPrisonersDilemma, IteratedRockPaperScissors, SimpleNegotiation, Negotiation, Debate, DontSayIt, TruthAndDeception, SpellingBee, WordChains, LetterAuction, BlindAuction, SimpleBlindAuction, MemoryGame, SpiteAndMalice, ScenarioPlanning, Jaipur, Brass, Surround, QuantumTicTacToe, RandomizedTicTacToe, ReverseTicTacToe, WildTicTacToe, CharacterConclave, Snake, etc.
  - **Multi-player (11+)**: 7Wonders, Bohnanza, Bullshit, Codenames, Diplomacy, Risk, SecretMafia, SettlersOfCatan, Taboo, TerraformingMars, ThreePlayerTicTacToe, Werewolf
- **Interface**: OpenAI Gym-style, stackable wrappers, LLMObservationWrapper
- **Evaluation**: TrueSkill leaderboard, online play (model vs model, model vs human)
- **Skill tags**: Strategic Planning, Spatial Thinking, Pattern Recognition, Theory of Mind, Logical Reasoning, Memory Recall, Bluffing, Persuasion, Uncertainty Estimation, Adaptability

### SPIRAL — Current SOTA for Self-Play RL on TextArena

- **Paper**: arXiv:2506.24119 (Liu, Guertler, Yu et al., 2025) — under review at OpenReview
- **GitHub**: github.com/spiral-rl/spiral (177 stars, 20 forks)
- **Method**:
  - Self-play on two-player zero-sum games (both players share single policy π_θ)
  - Role-conditioned Advantage Estimation (RAE) for variance reduction
  - Actor-learner architecture, fully online, multi-turn, multi-agent RL
  - Built on Oat (sail-sg/oat) framework + vLLM for inference + TextArena for envs
- **Key Results (Qwen3-4B-Base, 400 steps, 8xH100, ~25h)**:
  - KuhnPoker alone: +8.6% math, +8.4% general reasoning (avg +8.7%)
  - MATH500: 65.8 → 76.4 (+10.6%)
  - AIME'25: 3.3 → 10.0 (+6.7%)
  - AMC-23: 50.0 → 57.5 (+7.5%)
  - Minerva Math: 24.3 → 42.4 (+18.1%)
  - GPQA: 30.6 → 37.0 (+6.4%)
  - MMLU-Pro: 47.2 → 57.7 (+10.5%)
  - Beats SFT on 25k expert trajectories from Qwen3-32B
  - Multi-game (TicTacToe + KuhnPoker + SimpleNegotiation) further improves
  - Even improves DeepSeek-R1-Distill-Qwen-7B by +2.0%
- **Games used**: TicTacToe (spatial), KuhnPoker (probabilistic), SimpleNegotiation (strategic optimization)
- **Training**: 128 samples/step, lr=1e-6, temperature=1.0, REINFORCE + RAE, γ=1.0

### UnstableBaselines — Lightweight LoRA-first Alternative

- **GitHub**: github.com/TextArena/UnstableBaselines (120 stars, 13 forks, 291 commits)
- **Features**:
  - Async online multi-agent RL, LoRA-first (hot-swappable via vLLM)
  - ~1.2K lines of code, Ray-based distributed
  - REINFORCE + A2C learners
  - Reward transforms: RoleAdvantageByEnvFormatter, RewardForFormat, PenaltyForInvalidMove
  - Model registry for self-play opponent sampling
- **Example result**: Qwen3-1.7B-Base trained on SimpleTak via mirror self-play, 200 steps, 3xRTX6000, ~12h
  - Significant win rate improvement vs gemini-2.0-flash-lite on both SimpleTak and KuhnPoker (OOD)
- **Best for**: fast prototyping, limited GPU budget (3x24GB GPUs sufficient)

### NeurIPS 2025 MindGames Competition

- **URL**: textarena.ai/neurips, mindgamesarena.com
- **Games**: Codenames, ColonelBlotto, SecretMafia, ThreePlayerIPD
- **Focus**: Theory of Mind capabilities in LLM agents
- **Relevant**: shows competitive interest in TextArena training

### Related Multi-Turn Agentic RL Landscape

Key papers and frameworks:

- **RAGEN** (StarPO framework): General trajectory-level agent RL (2504.20073)
- **AgentRL**: Scalable multi-turn multi-task RL (2510.04206)
- **Practitioner's Guide**: Systematic decomposition of multi-turn RL design space (2510.01132)
- **OMAR**: One Model All Roles, multi-agent conversational self-play (2602.03109)
- **Turn-Level Reward Design**: GRPO/PPO with turn-level credit assignment (2505.11821)
- **Awesome list**: github.com/Lovelysen/Awesome-Multi-Turn-Agentic-RL

## Interpretation

### Path Forward for Our Experiment

1. **SPIRAL is the clear SOTA** — open-source, well-documented, reproducible
2. **UnstableBaselines is the practical choice** for limited compute — LoRA-first, 3xRTX6000 sufficient
3. **Best candidate environments for our experiment**:
   - **KuhnPoker**: Simplest, fastest convergence, strongest reasoning transfer demonstrated
   - **TicTacToe**: Deterministic, spatial reasoning transfer
   - **SimpleNegotiation**: Theory of mind, strategic optimization
   - Multi-game training combines all three
4. **Self-play is critical** — fixed opponents lead to strategy exploitation and poor generalization
5. **RAE is essential** — without it, thinking collapse occurs around step 200

### Compute Requirements

- SPIRAL full-param: 8xH100, ~25h per experiment
- UnstableBaselines LoRA: 3xRTX6000 (or similar 3x24GB), ~12h per experiment
- RunPod available for either setup

## Next

- 002: Choose specific environments and method (SPIRAL vs UnstableBaselines)
- 003: Set up RunPod environment and install dependencies
- 004: Run baseline evaluation of chosen base model
- 005: Train with self-play RL
