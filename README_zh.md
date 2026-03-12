# 自适应游戏课程：面向多轮自博弈强化学习

[English](README.md)

> 本项目由向劲宇与他自己开发的 [OpenResearch Agent](https://xiangjinyu.github.io/open-research/) 共同完成——该 AI 研究 Agent 参与了实验设计、代码编写、结果分析与论文撰写的全过程。

通过竞争性文字游戏训练语言模型推理，采用**自适应游戏课程**根据模型表现动态选择训练游戏。

## 核心结果

在三个 TextArena 游戏（Kuhn 扑克、井字棋、简单谈判）上使用 LoRA 对 Qwen3-1.7B-Base 进行 200 步自博弈 RL 训练：

| 游戏     | 基线  | 均匀 (E2) | 逆胜率 (E3) | 学习进度 (E4) |
| -------- | ----- | --------- | ----------- | ------------- |
| Kuhn扑克 | 26.2% | **37.5%** | 27.6%       | 23.5%         |
| 井字棋   | 41.5% | 61.5%     | 56.8%       | **65.0%**     |
| 简单谈判 | 21.9% | 13.3%     | 22.3%       | **25.9%**     |

数学推理迁移（未使用任何数学训练数据）：

| 基准    | 基线 | E2 (最佳) | E3 (最佳) | E4 (最佳) |
| ------- | ---- | --------- | --------- | --------- |
| GSM8K   | 61%  | 74%       | **78%**   | 74%       |
| MATH500 | 41%  | 49%       | 48%       | **53%**   |

**学习进度采样（E4）**取得最佳综合结果：最高井字棋胜率（+23.5pp）、最强 MATH500 迁移（+12pp，以 2.3 倍更小模型匹配 SPIRAL）、性能单调递增无后期退化。

## 方法

我们提出两种基于性能感知的游戏采样策略，可直接替换均匀随机采样：

- **逆胜率采样**：以与当前胜率成反比的概率采样游戏（专注最弱游戏）
- **学习进度采样**：以与近期胜率变化幅度成正比的概率采样游戏（专注进步最快的游戏）

两者仅需约 20 行代码修改即可集成到现有自博弈框架中。

## 项目结构

```
paper/
  main.tex          # 英文论文
  main_zh.tex       # 中文论文
  references.bib    # 参考文献（42篇）
figures/            # 所有 PDF/PNG 图表
scripts/
  adaptive_samplers.py          # 逆胜率 & 学习进度采样器
  analyze_experiment.py         # 论文级绘图脚本
  eval_benchmark.py             # GSM8K + MATH500 评估
  e1_baseline_single_game.py    # E1: 单游戏 KP
  e2_uniform_multi_game.py      # E2: 多游戏均匀
  e3_inverse_wr.py              # E3: 逆胜率
  e4_learning_progress.py       # E4: 学习进度
data/               # 实验日志和检查点（已 gitignore）
docs/               # 研究笔记和操作指南
lab-journal/        # 实验追踪
```

## 实验

| 编号 | 类型   | 采样策略   | 游戏      | 硬件        |
| ---- | ------ | ---------- | --------- | ----------- |
| E0   | 仅评估 | 无         | —         | 1xA100 SXM  |
| E1   | 单游戏 | 无（仅KP） | KP        | 1xA100 SXM  |
| E2   | 多游戏 | 均匀       | KP+TTT+SN | 2xH100      |
| E3   | 多游戏 | 逆胜率     | KP+TTT+SN | 3xA100 PCIe |
| E4   | 多游戏 | 学习进度   | KP+TTT+SN | 3xA100 PCIe |

## 模型检查点

HuggingFace：[XiangJinYu/Qwen3-1.7B-GameRL-AdaptiveCurriculum](https://huggingface.co/XiangJinYu/Qwen3-1.7B-GameRL-AdaptiveCurriculum)

- `./`（根目录）：E3 — 逆胜率（ckpt-199）
- `e2-uniform/`：E2 — 均匀采样（有效 ckpt-199）
- `e4-learning-progress/`：E4 — 学习进度（ckpt-199）

### 使用方式

```python
from transformers import AutoModelForCausalLM
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-1.7B-Base")

# 加载 E4（学习进度）adapter — 综合最优
model = PeftModel.from_pretrained(
    base,
    "XiangJinYu/Qwen3-1.7B-GameRL-AdaptiveCurriculum",
    subfolder="e4-learning-progress"
)
```

## 编译论文

将 `paper/` 目录和 `figures/` 目录上传至 [Overleaf](https://www.overleaf.com)：

- **英文版**：使用 pdfLaTeX 编译 `main.tex`
- **中文版**：使用 XeLaTeX 编译 `main_zh.tex`（需要 `ctex` 宏包）

## 依赖框架

- [UnstableBaselines](https://github.com/TextArena/UnstableBaselines) — 自博弈 RL 框架
- [TextArena](https://github.com/textarena/textarena) — 文字游戏环境
- [vLLM](https://github.com/vllm-project/vllm) — 自博弈快速推理

## 引用

```bibtex
@article{adaptive-game-curriculum-2026,
  title={Adaptive Game Curriculum for Multi-Turn Self-Play Reinforcement Learning in Language Models},
  author={Xiang, Jinyu},
  year={2026}
}
```

## 许可证

Apache 2.0
