# TextArena RL 实验 — 关键调研参考

> 最后更新: 2026-03-11

---

## 1. TextArena 平台

- **论文**: arXiv:2504.11442 | **GitHub**: github.com/TextArena/TextArena (355 stars)
- **99 个环境**: 单人 28 / 双人 52 / 多人 19
- **API**: OpenAI Gym 风格, `ta.make("KuhnPoker-v0")`
- **Wrapper 后缀**: 默认(LLM用), `-raw`(无wrapper), `-train`(RL训练用, 必须用这个)
- **评估**: TrueSkill (μ=25, σ=25/3), 已评 283+ 模型

## 2. SOTA: SPIRAL 框架

- **论文**: arXiv:2506.24119 | **GitHub**: github.com/spiral-rl/spiral (177 stars)
- **方法**: 双人零和 self-play, 单策略扮演双方, REINFORCE + RAE
- **基座**: Oat (sail-sg/oat) + vLLM + TextArena
- **训练**: Qwen3-4B-Base, 400 steps, 128 samples/step, lr=1e-6, temp=1.0, γ=1.0, α=0.95
- **硬件**: 8×H100, ~25h
- **HuggingFace**: spiral-rl/Spiral-Qwen3-4B (multi-game 模型)

### 核心结果 — 推理 benchmark 迁移

| Benchmark     | Base | KuhnPoker | Multi-Game | SFT(25k) |
| ------------- | ---- | --------- | ---------- | -------- |
| MATH500       | 65.8 | 76.4      | **77.6**   | 76.0     |
| AIME'24       | 10.0 | 13.3      | **20.0**   | 16.7     |
| AIME'25       | 3.3  | 10.0      | **13.3**   | 13.3     |
| OlympiadBench | 33.3 | 38.4      | **40.6**   | 38.4     |
| AMC-23        | 50.0 | 57.5      | 55.0       | 50.0     |
| Minerva       | 24.3 | 42.4      | **43.8**   | 31.2     |
| GPQA          | 30.6 | 37.0      | **38.0**   | 33.0     |
| MMLU-Pro      | 47.2 | 57.7      | **58.8**   | 48.8     |
| **平均**      | 32.9 | 41.6      | **43.4**   | 39.7     |

### 核心结果 — 游戏胜率 (vs Gemini-2.0-Flash, PapersWithCode SOTA)

| 游戏      | Base  | TTT Spec  | KP Spec | Multi-Game | Random |
| --------- | ----- | --------- | ------- | ---------- | ------ |
| TicTacToe | 17.5% | **56.6%** | 31.0%   | 54.3%      | 24.5%  |
| KuhnPoker | 21.5% | 24.4%     | 48.5%   | **53.9%**  | 31.3%  |

### OOD 游戏迁移

- TicTacToe Spec → Snake: 56.0%（空间推理）
- KuhnPoker Spec → PigDice: **91.7%**（概率推理，极强迁移）
- Multi-Game 综合最优

### 关键技术点

1. **RAE (Role-conditioned Advantage Estimation)**: 每 game×role 维护 EMA baseline, 必须有, 否则 step~200 发生 thinking collapse
2. **Self-play >> Fixed opponent**: 固定对手→策略过拟合, Random→format learning 崩溃
3. **迁移机制**: Case-by-Case Analysis + Expected Value Calculation + Pattern Recognition

## 3. UnstableBaselines — 轻量替代

- **GitHub**: github.com/TextArena/UnstableBaselines (120 stars)
- **特点**: LoRA-first, Ray 异步, ~1.2K 行代码, A2C/REINFORCE
- **硬件**: 3×RTX6000 (24GB), ~12h
- **示例**: Qwen3-1.7B-Base, SimpleTak, 200 steps → 显著提升 vs gemini-flash-lite
- **适合**: 快速原型, 有限算力

## 4. 推荐实验环境

### Tier 1 (已有 SOTA, 最佳选择)

| Env-id               | 玩家 | 技能           | 为什么选                        |
| -------------------- | ---- | -------------- | ------------------------------- |
| KuhnPoker-v0         | 2    | 概率/bluff/ToM | 最简单, 迁移最强, SPIRAL 主实验 |
| TicTacToe-v0         | 2    | 空间/逻辑      | 确定性, 纯策略, 快速收敛        |
| SimpleNegotiation-v0 | 2    | ToM/说服/优化  | 战略沟通, SPIRAL 三游戏之一     |

### Tier 2 (好的 OOD 评估环境)

| Env-id               | 玩家 | 技能       | 用途               |
| -------------------- | ---- | ---------- | ------------------ |
| Snake-v0             | 2+   | 空间       | 评估空间推理迁移   |
| ConnectFour-v0       | 2    | 空间/逻辑  | 评估棋类迁移       |
| PigDice-v0           | 2    | 概率/风险  | 评估概率推理迁移   |
| LiarsDice-v0         | 2    | 概率/bluff | 评估 bluffing 迁移 |
| TruthAndDeception-v0 | 2    | ToM/欺骗   | 评估社交推理迁移   |

### Tier 3 (NeurIPS MindGames, 高难度)

| Env-id            | 玩家 | 备注                     |
| ----------------- | ---- | ------------------------ |
| SecretMafia-v0    | 6-15 | ToM 核心, 但多人训练复杂 |
| Codenames-v0      | 4    | 团队合作                 |
| ColonelBlotto-v0  | 2    | 资源分配博弈             |
| ThreePlayerIPD-v0 | 3    | 三人囚徒困境             |

## 5. 重要论文列表

| 论文                              | 年份 | 核心贡献                              |
| --------------------------------- | ---- | ------------------------------------- |
| SPIRAL (2506.24119)               | 2025 | Self-play RL on TextArena, SOTA       |
| TextArena (2504.11442)            | 2025 | 平台论文                              |
| RAGEN (2504.20073)                | 2025 | StarPO, 通用 agent RL                 |
| Practitioner's Guide (2510.01132) | 2025 | Multi-turn RL 设计空间分析            |
| OMAR (2602.03109)                 | 2026 | One Model All Roles, 多角色 self-play |
| Turn-Level Reward (2505.11821)    | 2025 | GRPO/PPO turn-level credit assignment |
| AgentRL (2510.04206)              | 2025 | 可扩展多任务 RL                       |
| DeepSeek-R1 (2501.12948)          | 2025 | RLVR 推理模型                         |

## 6. 开源资源

| 资源              | URL                                                |
| ----------------- | -------------------------------------------------- |
| TextArena pip     | `pip install textarena`                            |
| SPIRAL code       | github.com/spiral-rl/spiral                        |
| SPIRAL models     | huggingface.co/spiral-rl                           |
| UnstableBaselines | `pip install unstable-rl`                          |
| Oat RL framework  | github.com/sail-sg/oat                             |
| Awesome list      | github.com/Lovelysen/Awesome-Multi-Turn-Agentic-RL |
