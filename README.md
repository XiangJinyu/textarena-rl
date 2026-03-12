# Adaptive Game Curriculum for Multi-Turn Self-Play RL

[中文版](README_zh.md)

> This project was conceived and executed by Jinyu Xiang together with [OpenResearch Agent](https://xiangjinyu.github.io/open-research/) — an AI research agent built by Jinyu Xiang that co-designed experiments, wrote code, ran analyses, and co-authored the paper.

Training language models to reason through competitive text games, with **adaptive game curriculum** that dynamically selects which game to train on based on model performance.

## Key Results

Training Qwen3-1.7B-Base with LoRA on three TextArena games (Kuhn Poker, TicTacToe, Simple Negotiation) via self-play RL for 200 steps:

| Game       | Base  | Uniform (E2) | Inv. Win Rate (E3) | Learning Progress (E4) |
| ---------- | ----- | ------------ | ------------------ | ---------------------- |
| KuhnPoker  | 26.2% | **37.5%**    | 27.6%              | 23.5%                  |
| TicTacToe  | 41.5% | 61.5%        | 56.8%              | **65.0%**              |
| SimpleNeg. | 21.9% | 13.3%        | 22.3%              | **25.9%**              |

Math reasoning transfer (no math training data):

| Benchmark | Base | E2 (best) | E3 (best) | E4 (best) |
| --------- | ---- | --------- | --------- | --------- |
| GSM8K     | 61%  | 74%       | **78%**   | 74%       |
| MATH500   | 41%  | 49%       | 48%       | **53%**   |

**Learning Progress sampling (E4)** achieves the best overall results: highest TicTacToe win rate (+23.5pp), strongest MATH500 transfer (+12pp matching SPIRAL with a 2.3x smaller model), and monotonically improving performance with no late-stage regression.

## Method

We propose two performance-aware game sampling strategies as drop-in replacements for uniform random sampling:

- **Inverse Win Rate**: Sample games inversely proportional to current win rate (focus on weakest game)
- **Learning Progress**: Sample games proportional to recent win rate change magnitude (focus on fastest-improving game)

Both require ~20 lines of code change to existing self-play frameworks.

## Project Structure

```
paper/
  main.tex          # English paper
  main_zh.tex       # Chinese paper
  references.bib    # Bibliography (42 entries)
figures/            # All PDF/PNG figures
scripts/
  adaptive_samplers.py          # InverseWinRate & LearningProgress samplers
  analyze_experiment.py         # Paper-quality plotting
  eval_benchmark.py             # GSM8K + MATH500 evaluation
  e1_baseline_single_game.py    # E1: single-game KP
  e2_uniform_multi_game.py      # E2: multi-game uniform
  e3_inverse_wr.py              # E3: inverse win rate
  e4_learning_progress.py       # E4: learning progress
data/               # Experiment logs & checkpoints (gitignored)
docs/               # Research notes & operation guides
lab-journal/        # Experiment tracking
```

## Experiments

| ID  | Type        | Sampling          | Games     | Hardware    |
| --- | ----------- | ----------------- | --------- | ----------- |
| E0  | Eval only   | N/A               | —         | 1xA100 SXM  |
| E1  | Single-game | N/A (KP only)     | KP        | 1xA100 SXM  |
| E2  | Multi-game  | Uniform           | KP+TTT+SN | 2xH100      |
| E3  | Multi-game  | Inverse WR        | KP+TTT+SN | 3xA100 PCIe |
| E4  | Multi-game  | Learning Progress | KP+TTT+SN | 3xA100 PCIe |

## Model Checkpoints

Available on HuggingFace: [XiangJinYu/Qwen3-1.7B-GameRL-AdaptiveCurriculum](https://huggingface.co/XiangJinYu/Qwen3-1.7B-GameRL-AdaptiveCurriculum)

- `./` (root): E3 — Inverse Win Rate (ckpt-199)
- `e2-uniform/`: E2 — Uniform sampling (ckpt-199 effective)
- `e4-learning-progress/`: E4 — Learning Progress (ckpt-199)

### Usage

```python
from transformers import AutoModelForCausalLM
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-1.7B-Base")

# Load E4 (Learning Progress) adapter — best overall
model = PeftModel.from_pretrained(
    base,
    "XiangJinYu/Qwen3-1.7B-GameRL-AdaptiveCurriculum",
    subfolder="e4-learning-progress"
)
```

## Compiling the Paper

Upload the `paper/` directory and `figures/` directory to [Overleaf](https://www.overleaf.com):

- **English**: Compile `main.tex` with pdfLaTeX
- **Chinese**: Compile `main_zh.tex` with XeLaTeX (requires `ctex` package)

## Framework

Built on:

- [UnstableBaselines](https://github.com/TextArena/UnstableBaselines) — Self-play RL framework
- [TextArena](https://github.com/textarena/textarena) — Text game environments
- [vLLM](https://github.com/vllm-project/vllm) — Fast inference for self-play

## Citation

```bibtex
@article{adaptive-game-curriculum-2026,
  title={Adaptive Game Curriculum for Multi-Turn Self-Play Reinforcement Learning in Language Models},
  author={Xiang, Jinyu},
  year={2026}
}
```

## License

Apache 2.0
