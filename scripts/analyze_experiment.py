"""Generic analysis and visualization script for TextArena RL experiments.

Usage:
    python scripts/analyze_experiment.py --data-dir data/e1 --name E1
    python scripts/analyze_experiment.py --all  # compare all experiments

Outputs PDF figures suitable for LaTeX inclusion.
"""

import argparse, json, os, re
from pathlib import Path
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

# ── Paper-quality defaults ──────────────────────────────────────────
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "axes.linewidth": 0.6,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.4,
        "lines.linewidth": 1.2,
        "lines.markersize": 3,
        "legend.framealpha": 0.9,
        "legend.edgecolor": "0.8",
        "legend.borderpad": 0.4,
        "legend.handlelength": 1.5,
    }
)

# ── Color palette (colorblind-friendly) ─────────────────────────────
COLORS = {
    "KuhnPoker-v0-train": "#D62728",  # red
    "TicTacToe-v0-train": "#1F77B4",  # blue
    "SimpleNegotiation-v0-train": "#2CA02C",  # green
}
LABELS = {
    "KuhnPoker-v0-train": "KuhnPoker",
    "TicTacToe-v0-train": "TicTacToe",
    "SimpleNegotiation-v0-train": "SimpleNegotiation",
}
EXP_COLORS = ["#D62728", "#1F77B4", "#2CA02C", "#FF7F0E", "#9467BD", "#8C564B"]


def parse_learner_log(log_path):
    """Extract per-step metrics from learner.log."""
    steps = []
    current_step = 0
    step_losses, step_logps, step_lens = [], [], []

    with open(log_path) as f:
        for line in f:
            if "Enough data" in line:
                if step_losses:
                    steps.append(
                        {
                            "step": current_step,
                            "loss": np.mean(step_losses),
                            "logp": np.mean(step_logps),
                            "resp_len": np.mean(step_lens),
                            "n_mini": len(step_losses),
                        }
                    )
                current_step += 1
                step_losses, step_logps, step_lens = [], [], []
            if "Mini-step metrics" in line:
                try:
                    m = re.search(r"'loss': ([0-9e.\-]+)", line)
                    l = re.search(r"'logp_mean': ([0-9e.\-]+)", line)
                    a = re.search(r"'avg_train_len': ([0-9.]+)", line)
                    if m:
                        step_losses.append(float(m.group(1)))
                    if l:
                        step_logps.append(float(l.group(1)))
                    if a:
                        step_lens.append(float(a.group(1)))
                except:
                    pass
    if step_losses:
        steps.append(
            {
                "step": current_step,
                "loss": np.mean(step_losses),
                "logp": np.mean(step_logps),
                "resp_len": np.mean(step_lens),
                "n_mini": len(step_losses),
            }
        )
    return steps


def parse_eval_results(analysis_data):
    """Extract per-iteration win rates from eval results, binned."""
    evals = analysis_data.get("eval_results", [])
    envs = sorted(set(r["env_id"] for r in evals))

    env_series = {}
    for env in envs:
        pts = [
            (r["iteration"], r["win"])
            for r in evals
            if r["env_id"] == env and r["iteration"] >= 0
        ]
        if not pts:
            continue
        pts.sort()
        max_it = max(p[0] for p in pts)
        n_bins = min(8, max(4, len(pts) // 5))
        bin_size = max(max_it // n_bins, 1)

        binned = []
        for b in range(0, max_it + 1, bin_size):
            in_bin = [w for it, w in pts if b <= it < b + bin_size]
            if len(in_bin) >= 3:  # need at least 3 games per bin for meaningful WR
                wr = np.mean(in_bin) * 100
                se = np.sqrt(wr * (100 - wr) / len(in_bin))
                binned.append((b + bin_size / 2, wr, se, len(in_bin)))
        env_series[env] = binned
    return env_series


def smooth(arr, w):
    if len(arr) <= w:
        return arr
    return np.convolve(arr, np.ones(w) / w, mode="valid")


# ═══════════════════════════════════════════════════════════════════
#  Single experiment plots
# ═══════════════════════════════════════════════════════════════════


def plot_training_curves(steps, name, out):
    """Fig: 3-panel training metrics (loss, logp, response length)."""
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.0))
    x = [s["step"] for s in steps]
    w = min(15, len(steps) // 5 + 1)

    panels = [
        ("loss", "Loss", "#1F77B4"),
        ("logp", "Mean Log Prob.", "#2CA02C"),
        ("resp_len", "Avg Response Len (tok)", "#FF7F0E"),
    ]
    for ax, (key, ylabel, color) in zip(axes, panels):
        raw = [s[key] for s in steps]
        ax.plot(x, raw, alpha=0.15, color=color, linewidth=0.5)
        if len(raw) > w:
            s = smooth(raw, w)
            ax.plot(x[w - 1 :], s, color=color, linewidth=1.4)
        ax.set_xlabel("Step")
        ax.set_ylabel(ylabel)
        if key == "loss":
            ax.axhline(0, color="k", linewidth=0.3, linestyle="--")
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3))

    fig.suptitle("%s — Training Metrics" % name, fontsize=10, y=1.02)
    plt.tight_layout(w_pad=1.0)
    path = out / ("%s_training_curves.pdf" % name)
    fig.savefig(path)
    plt.close(fig)
    print("  -> %s" % path.name)


def plot_winrate_curve(env_series, name, out):
    """Fig: win-rate vs training iteration with error bands."""
    fig, ax = plt.subplots(figsize=(3.4, 2.4))

    for env, binned in env_series.items():
        if not binned:
            continue
        xs = [b[0] for b in binned]
        wrs = [b[1] for b in binned]
        ses = [b[2] for b in binned]
        color = COLORS.get(env, "gray")
        label = LABELS.get(env, env)
        ax.plot(
            xs,
            wrs,
            color=color,
            marker="o",
            markersize=3.5,
            label=label,
            zorder=3,
            linewidth=1.5,
        )
        lo = [max(0, w - s) for w, s in zip(wrs, ses)]
        hi = [min(100, w + s) for w, s in zip(wrs, ses)]
        ax.fill_between(xs, lo, hi, color=color, alpha=0.07, linewidth=0, zorder=2)

    ax.axhline(50, color="k", linewidth=0.4, linestyle="--", alpha=0.4)
    ax.set_xlabel("Training Iteration")
    ax.set_ylabel("Win Rate vs Gemini (%)")
    ax.set_ylim(-5, 105)
    ax.set_title("%s — Win Rate" % name, fontsize=10)
    ax.legend(
        loc="upper right",
        fontsize=7,
        handlelength=1.2,
        handletextpad=0.4,
        borderpad=0.3,
        labelspacing=0.3,
    )
    plt.tight_layout()
    path = out / ("%s_winrate.pdf" % name)
    fig.savefig(path)
    plt.close(fig)
    print("  -> %s" % path.name)


def plot_final_bars(summary, name, out):
    """Fig: final win-rate bar chart."""
    game_order = ["KuhnPoker", "SimpleNegotiation", "TicTacToe"]
    bar_colors = ["#D62728", "#2CA02C", "#1F77B4"]

    games, wrs = [], []
    for g, c in zip(game_order, bar_colors):
        for key, v in summary.items():
            if g in key and v["total"] > 0:
                games.append(g)
                wrs.append(v["wins"] / v["total"] * 100)
                break

    fig, ax = plt.subplots(figsize=(3.0, 2.4))
    x = np.arange(len(games))
    bars = ax.bar(
        x,
        wrs,
        width=0.55,
        color=bar_colors[: len(games)],
        edgecolor="white",
        linewidth=0.3,
    )
    for bar, wr in zip(bars, wrs):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.5,
            "%.1f%%" % wr,
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(games, fontsize=8)
    ax.set_ylabel("Win Rate vs Gemini (%)")
    ax.set_ylim(0, 100)
    ax.axhline(50, color="k", linewidth=0.4, linestyle="--", alpha=0.4)
    ax.set_title("%s — Final Win Rates" % name, fontsize=10)
    plt.tight_layout()
    path = out / ("%s_final_winrates.pdf" % name)
    fig.savefig(path)
    plt.close(fig)
    print("  -> %s" % path.name)


def plot_single(data_dir, name, out):
    data_dir, out = Path(data_dir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    print("[%s]" % name)

    log = data_dir / "learner.log"
    if log.exists():
        steps = parse_learner_log(log)
        if steps:
            plot_training_curves(steps, name, out)

    analysis = data_dir / "analysis_data.json"
    if analysis.exists():
        with open(analysis) as f:
            ad = json.load(f)
        es = parse_eval_results(ad)
        if es:
            plot_winrate_curve(es, name, out)

    evs = data_dir / "eval_summary.json"
    if evs.exists():
        with open(evs) as f:
            s = json.load(f)
        plot_final_bars(s, name, out)


# ═══════════════════════════════════════════════════════════════════
#  Cross-experiment comparison plots
# ═══════════════════════════════════════════════════════════════════


def plot_comparison(experiments, out):
    """Side-by-side bar chart of final win rates across experiments."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    game_order = ["KuhnPoker", "SimpleNegotiation", "TicTacToe"]
    x = np.arange(len(game_order))
    n_exp = len(experiments)
    width = 0.7 / n_exp

    # ── Win-rate grouped bars ──
    fig, ax = plt.subplots(figsize=(4.5, 2.8))
    for i, (ename, ddir) in enumerate(experiments.items()):
        evs = Path(ddir) / "eval_summary.json"
        if not evs.exists():
            continue
        with open(evs) as f:
            summary = json.load(f)
        wrs = []
        for g in game_order:
            found = False
            for key, v in summary.items():
                if g in key and v["total"] > 0:
                    wrs.append(v["wins"] / v["total"] * 100)
                    found = True
                    break
            if not found:
                wrs.append(0)
        offset = (i - n_exp / 2 + 0.5) * width
        bars = ax.bar(
            x + offset,
            wrs,
            width * 0.9,
            label=ename,
            color=EXP_COLORS[i % len(EXP_COLORS)],
            alpha=0.85,
            edgecolor="white",
            linewidth=0.3,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(game_order, fontsize=8)
    ax.set_ylabel("Win Rate vs Gemini (%)")
    ax.set_ylim(0, 100)
    ax.axhline(50, color="k", linewidth=0.4, linestyle="--", alpha=0.4)
    ax.legend(fontsize=7, loc="upper left")
    ax.set_title("Win Rate Comparison", fontsize=10)
    plt.tight_layout()
    path = out / "comparison_winrates.pdf"
    fig.savefig(path)
    plt.close(fig)
    print("  -> %s" % path.name)

    # ── Loss comparison ──
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for i, (ename, ddir) in enumerate(experiments.items()):
        log = Path(ddir) / "learner.log"
        if not log.exists():
            continue
        steps = parse_learner_log(log)
        if not steps:
            continue
        xs = [s["step"] for s in steps]
        losses = [s["loss"] for s in steps]
        w = min(15, len(steps) // 5 + 1)
        if len(losses) > w:
            s = smooth(losses, w)
            ax.plot(
                xs[w - 1 :],
                s,
                color=EXP_COLORS[i % len(EXP_COLORS)],
                linewidth=1.4,
                label=ename,
            )
    ax.axhline(0, color="k", linewidth=0.3, linestyle="--")
    ax.set_xlabel("Step")
    ax.set_ylabel("Loss (smoothed)")
    ax.set_title("Training Loss", fontsize=10)
    ax.legend(fontsize=7)
    plt.tight_layout()
    path = out / "comparison_loss.pdf"
    fig.savefig(path)
    plt.close(fig)
    print("  -> %s" % path.name)

    # ── Response length comparison ──
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for i, (ename, ddir) in enumerate(experiments.items()):
        log = Path(ddir) / "learner.log"
        if not log.exists():
            continue
        steps = parse_learner_log(log)
        if not steps:
            continue
        xs = [s["step"] for s in steps]
        lens = [s["resp_len"] for s in steps]
        w = min(15, len(steps) // 5 + 1)
        if len(lens) > w:
            s = smooth(lens, w)
            ax.plot(
                xs[w - 1 :],
                s,
                color=EXP_COLORS[i % len(EXP_COLORS)],
                linewidth=1.4,
                label=ename,
            )
    ax.set_xlabel("Step")
    ax.set_ylabel("Avg Response Length (tok)")
    ax.set_title("Response Length", fontsize=10)
    ax.legend(fontsize=7)
    plt.tight_layout()
    path = out / "comparison_resp_len.pdf"
    fig.savefig(path)
    plt.close(fig)
    print("  -> %s" % path.name)


# ═══════════════════════════════════════════════════════════════════
#  Remote data extraction helper (prints command to run on pod)
# ═══════════════════════════════════════════════════════════════════

EXTRACT_SCRIPT = r"""
import csv, os, json
from collections import defaultdict

BASE = "{output_dir}"
TRAIN_DIR = os.path.join(BASE, "training_data")
EVAL_DIR = os.path.join(BASE, "eval_data")

# 1. Training cases at key steps
cases = {{}}
for step in [0, 10, 25, 50, 75, 100, 125, 150, 175, 198]:
    fpath = os.path.join(TRAIN_DIR, "train_data_step_%d.csv" % step)
    if not os.path.exists(fpath): continue
    with open(fpath) as f:
        rows = list(csv.DictReader(f))
        if rows:
            cases[step] = {{"reward": rows[0].get("reward"), "action": rows[0].get("act", "")[:1500], "env_id": rows[0].get("env_id")}}

# 2. Eval results
eval_results = []
for fn in sorted(os.listdir(EVAL_DIR)):
    if not fn.endswith(".csv"): continue
    with open(os.path.join(EVAL_DIR, fn)) as f:
        rows = list(csv.DictReader(f))
        if not rows: continue
        name_field = rows[0].get("name", "")
        iteration = -1
        if "iteration-" in name_field:
            try: iteration = int(name_field.split("iteration-")[-1].split("/")[0].split(",")[0])
            except: pass
        env_id = fn.rsplit("-", 1)[0]
        reward = float(rows[-1].get("final_reward", 0))
        eval_results.append({{"env_id": env_id, "iteration": iteration, "reward": reward,
                             "opponent": rows[-1].get("eval_opponent_name", ""),
                             "win": 1 if reward > 0 else 0}})

output = {{"cases": cases, "eval_results": eval_results}}
with open("/workspace/{exp_name}_analysis_data.json", "w") as f:
    json.dump(output, f, indent=2)
print("Extracted: %d cases, %d eval results" % (len(cases), len(eval_results)))
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", help="Path to experiment data directory")
    parser.add_argument("--name", help="Experiment name (e.g. E1)")
    parser.add_argument("--output-dir", default="figures", help="Output directory")
    parser.add_argument("--all", action="store_true", help="Compare all experiments")
    args = parser.parse_args()

    if args.all:
        data_root = Path("data")
        experiments = {}
        for d in sorted(data_root.iterdir()):
            if d.is_dir() and (d / "eval_summary.json").exists():
                experiments[d.name.upper()] = str(d)
        if experiments:
            print("Found: %s" % list(experiments.keys()))
            for ename, ddir in experiments.items():
                plot_single(ddir, ename, args.output_dir)
            if len(experiments) > 1:
                plot_comparison(experiments, args.output_dir)
        else:
            print("No experiment data found in data/")
    elif args.data_dir and args.name:
        plot_single(args.data_dir, args.name, args.output_dir)
    else:
        parser.print_help()
