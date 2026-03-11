"""Generic analysis and visualization script for TextArena RL experiments.

Usage:
    python scripts/analyze_experiment.py --data-dir data/e1 --name E1
    python scripts/analyze_experiment.py --all  # compare all experiments

Outputs PDF + PNG figures suitable for LaTeX inclusion.
"""

import argparse, json, re
from pathlib import Path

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
    "KuhnPoker-v0-train": "#D62728",
    "TicTacToe-v0-train": "#1F77B4",
    "SimpleNegotiation-v0-train": "#2CA02C",
}
LABELS = {
    "KuhnPoker-v0-train": "KuhnPoker",
    "TicTacToe-v0-train": "TicTacToe",
    "SimpleNegotiation-v0-train": "SimpleNeg.",
}
SHORT_LABELS = {
    "KuhnPoker": "KP",
    "SimpleNegotiation": "SN",
    "TicTacToe": "TTT",
}
EXP_COLORS = ["#D62728", "#1F77B4", "#2CA02C", "#FF7F0E", "#9467BD", "#8C564B"]

# ── Base model win rates (from UB iter=-1 eval, n=118-128 per game) ─
BASE_WR = {
    "KuhnPoker": 26.2,
    "SimpleNegotiation": 21.9,
    "TicTacToe": 41.5,
}
# Same data keyed by env_id (for win-rate curve dotted lines)
BASE_WR_BY_ENV = {
    "KuhnPoker-v0-train": 26.2,
    "TicTacToe-v0-train": 41.5,
    "SimpleNegotiation-v0-train": 21.9,
}


def savefig(fig, path):
    """Save figure as both PDF and PNG."""
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"))
    plt.close(fig)
    print("  -> %s (.pdf + .png)" % path.stem)


# ── Wilson score confidence interval (proper binomial CI) ───────────
def wilson_ci(wins, total, z=1.96):
    """Return (center, lower, upper) in [0, 1]."""
    if total == 0:
        return 0.5, 0.0, 1.0
    p = wins / total
    denom = 1 + z**2 / total
    center = (p + z**2 / (2 * total)) / denom
    margin = z * np.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / denom
    return center, max(0, center - margin), min(1, center + margin)


# ═══════════════════════════════════════════════════════════════════
#  Parsing
# ═══════════════════════════════════════════════════════════════════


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
                            "logp": np.mean(step_logps) if step_logps else 0,
                            "resp_len": np.mean(step_lens) if step_lens else 0,
                            "n_mini": len(step_losses),
                        }
                    )
                current_step += 1
                step_losses, step_logps, step_lens = [], [], []
            if "Mini-step metrics" in line:
                m = re.search(r"'loss': ([0-9e.\-]+)", line)
                l = re.search(r"'logp_mean': ([0-9e.\-]+)", line)
                a = re.search(r"'avg_train_len': ([0-9.]+)", line)
                if m:
                    step_losses.append(float(m.group(1)))
                if l:
                    step_logps.append(float(l.group(1)))
                if a:
                    step_lens.append(float(a.group(1)))
    if step_losses:
        steps.append(
            {
                "step": current_step,
                "loss": np.mean(step_losses),
                "logp": np.mean(step_logps) if step_logps else 0,
                "resp_len": np.mean(step_lens) if step_lens else 0,
                "n_mini": len(step_losses),
            }
        )
    return steps


def parse_eval_results(analysis_data, window=30):
    """Extract per-env win rate series using sliding window over full data.

    For each env, sorts all eval records by iteration, then computes a
    sliding-window win rate (window games centered on each point).
    Returns {env_id: [(iteration, wr%, se%, n_in_window), ...]}.
    """
    evals = analysis_data.get("eval_results", [])
    envs = sorted(set(r["env_id"] for r in evals))

    env_series = {}
    for env in envs:
        pts = sorted(
            [
                (r["iteration"], r["win"])
                for r in evals
                if r["env_id"] == env and r["iteration"] >= 0
            ]
        )
        if len(pts) < 3:
            continue

        iters = np.array([p[0] for p in pts])
        wins = np.array([p[1] for p in pts], dtype=float)

        half = window // 2
        series = []
        for i in range(len(pts)):
            lo = max(0, i - half)
            hi = min(len(pts), i + half + 1)
            chunk = wins[lo:hi]
            n = len(chunk)
            p = np.mean(chunk)
            se = np.sqrt(p * (1 - p) / n) if n > 1 else 0
            series.append((iters[i], p * 100, se * 100, n))

        env_series[env] = series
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
            # Scale loss to 1e-5 units for readability
            vals = [s[key] for s in steps]
            scale = max(abs(min(vals)), abs(max(vals)))
            if scale > 0 and scale < 1e-3:
                exp = int(np.floor(np.log10(scale)))
                factor = 10**exp
                ax.set_ylabel("Loss (×10$^{%d}$)" % exp)
                ax.yaxis.set_major_formatter(
                    mticker.FuncFormatter(lambda v, _, f=factor: "%.1f" % (v / f))
                )

    fig.suptitle("%s — Training Metrics" % name, fontsize=10, y=1.02)
    plt.tight_layout(w_pad=1.0)
    savefig(fig, out / ("%s_training_curves.pdf" % name))


def plot_winrate_curve(env_series, name, out):
    """Fig: win-rate vs training iteration with sliding window + CI band."""
    fig, ax = plt.subplots(figsize=(3.8, 2.6))

    for env, series in env_series.items():
        if not series:
            continue
        xs = [s[0] for s in series]
        wrs = [s[1] for s in series]
        ses = [s[2] for s in series]
        color = COLORS.get(env, "gray")
        label = LABELS.get(env, env)

        ax.plot(xs, wrs, color=color, label=label, zorder=3, linewidth=1.3, alpha=0.85)
        lo = [max(0, w - 1.96 * s) for w, s in zip(wrs, ses)]
        hi = [min(100, w + 1.96 * s) for w, s in zip(wrs, ses)]
        ax.fill_between(xs, lo, hi, color=color, alpha=0.10, linewidth=0, zorder=2)

        # Base model reference (global, consistent across experiments)
        if env in BASE_WR_BY_ENV:
            ax.axhline(
                BASE_WR_BY_ENV[env],
                color=color,
                linewidth=0.8,
                linestyle=":",
                alpha=0.5,
                zorder=1,
            )

    ax.axhline(50, color="k", linewidth=0.4, linestyle="--", alpha=0.3)
    ax.set_xlabel("Training Iteration")
    ax.set_ylabel("Win Rate vs Gemini (%)")
    ax.set_ylim(-5, 105)
    ax.set_title("%s — Win Rate (sliding window)" % name, fontsize=10)
    ax.legend(
        loc="best",
        fontsize=7,
        handlelength=1.2,
        handletextpad=0.4,
        borderpad=0.3,
        labelspacing=0.3,
    )
    plt.tight_layout()
    savefig(fig, out / ("%s_winrate.pdf" % name))


def plot_final_bars(summary, name, out):
    """Fig: final win-rate bar chart with base model markers + Wilson CI."""
    game_order = ["KuhnPoker", "SimpleNegotiation", "TicTacToe"]
    bar_colors = ["#D62728", "#2CA02C", "#1F77B4"]

    games, wrs, ci_lo, ci_hi = [], [], [], []
    for g in game_order:
        for key, v in summary.items():
            if g in key and v["total"] > 0:
                games.append(g)
                c, lo, hi = wilson_ci(v["wins"], v["total"])
                wrs.append(c * 100)
                ci_lo.append((c - lo) * 100)
                ci_hi.append((hi - c) * 100)
                break

    fig, ax = plt.subplots(figsize=(3.2, 2.6))
    x = np.arange(len(games))
    bars = ax.bar(
        x,
        wrs,
        width=0.55,
        color=bar_colors[: len(games)],
        edgecolor="white",
        linewidth=0.3,
        yerr=[ci_lo, ci_hi],
        capsize=3,
        error_kw={"linewidth": 0.8, "capthick": 0.8},
    )
    for bar, wr in zip(bars, wrs):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(ci_hi) + 2,
            "%.1f%%" % wr,
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )

    # Base model reference markers
    for i, g in enumerate(games):
        if g in BASE_WR:
            ax.plot(
                i,
                BASE_WR[g],
                marker="D",
                color="k",
                markersize=5,
                zorder=5,
                markeredgewidth=0.5,
                markeredgecolor="white",
            )
    # Add legend entry for base marker
    ax.plot(
        [],
        [],
        marker="D",
        color="k",
        linestyle="none",
        markersize=5,
        label="Base model",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(games, fontsize=8)
    ax.set_ylabel("Win Rate vs Gemini (%)")
    ax.set_ylim(0, 100)
    ax.axhline(50, color="k", linewidth=0.4, linestyle="--", alpha=0.4)
    ax.legend(fontsize=7, loc="upper right")
    ax.set_title("%s — Final Win Rates" % name, fontsize=10)
    plt.tight_layout()
    savefig(fig, out / ("%s_final_winrates.pdf" % name))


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
    """Cross-experiment comparison: bars, loss, resp_len, and win-rate overlay."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    game_order = ["KuhnPoker", "SimpleNegotiation", "TicTacToe"]
    all_names = ["Base"] + list(experiments.keys())
    n_groups = len(all_names)
    x = np.arange(len(game_order))
    width = 0.75 / n_groups

    # ── Win-rate grouped bars with value labels ──
    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    colors = ["#888888"] + EXP_COLORS[: len(experiments)]

    for i, ename in enumerate(all_names):
        if ename == "Base":
            wrs = [BASE_WR.get(g, 0) for g in game_order]
            errs_lo = [0] * len(game_order)
            errs_hi = [0] * len(game_order)
        else:
            ddir = experiments[ename]
            evs = Path(ddir) / "eval_summary.json"
            if not evs.exists():
                continue
            with open(evs) as f:
                summary = json.load(f)
            wrs, errs_lo, errs_hi = [], [], []
            for g in game_order:
                found = False
                for key, v in summary.items():
                    if g in key and v["total"] > 0:
                        c, lo, hi = wilson_ci(v["wins"], v["total"])
                        wrs.append(c * 100)
                        errs_lo.append((c - lo) * 100)
                        errs_hi.append((hi - c) * 100)
                        found = True
                        break
                if not found:
                    wrs.append(0)
                    errs_lo.append(0)
                    errs_hi.append(0)

        offset = (i - n_groups / 2 + 0.5) * width
        bars = ax.bar(
            x + offset,
            wrs,
            width * 0.88,
            label=ename,
            color=colors[i % len(colors)],
            alpha=0.85,
            edgecolor="white",
            linewidth=0.3,
            yerr=[errs_lo, errs_hi],
            capsize=2,
            error_kw={"linewidth": 0.6, "capthick": 0.6},
        )
        # Value labels
        for bar, wr in zip(bars, wrs):
            if wr > 0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 2.5,
                    "%.0f" % wr,
                    ha="center",
                    va="bottom",
                    fontsize=5.5,
                    fontweight="bold",
                    color=colors[i % len(colors)],
                )

    ax.set_xticks(x)
    ax.set_xticklabels(game_order, fontsize=8)
    ax.set_ylabel("Win Rate vs Gemini (%)")
    ax.set_ylim(0, 100)
    ax.axhline(50, color="k", linewidth=0.4, linestyle="--", alpha=0.4)
    ax.legend(fontsize=6.5, loc="upper left", ncol=2)
    ax.set_title("Win Rate Comparison", fontsize=10)
    plt.tight_layout()
    savefig(fig, out / "comparison_winrates.pdf")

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
    savefig(fig, out / "comparison_loss.pdf")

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
    savefig(fig, out / "comparison_resp_len.pdf")

    # ── Win-rate curves overlay (per game, all experiments) ──
    plot_comparison_winrate_curves(experiments, out)


def plot_comparison_winrate_curves(experiments, out):
    """Overlay win-rate curves from all experiments, one subplot per game."""
    game_envs = [
        ("KuhnPoker-v0-train", "KuhnPoker"),
        ("TicTacToe-v0-train", "TicTacToe"),
        ("SimpleNegotiation-v0-train", "SimpleNeg."),
    ]
    n_games = len(game_envs)
    fig, axes = plt.subplots(1, n_games, figsize=(7.0, 2.5), sharey=True)

    for gi, (env_id, game_label) in enumerate(game_envs):
        ax = axes[gi]
        for ei, (ename, ddir) in enumerate(experiments.items()):
            analysis = Path(ddir) / "analysis_data.json"
            if not analysis.exists():
                continue
            with open(analysis) as f:
                ad = json.load(f)
            env_series = parse_eval_results(ad)
            if env_id not in env_series:
                continue
            series = env_series[env_id]
            xs = [s[0] for s in series]
            wrs = [s[1] for s in series]
            ses = [s[2] for s in series]
            color = EXP_COLORS[ei % len(EXP_COLORS)]
            ax.plot(xs, wrs, color=color, linewidth=1.3, label=ename, alpha=0.85)
            lo = [max(0, w - 1.96 * s) for w, s in zip(wrs, ses)]
            hi = [min(100, w + 1.96 * s) for w, s in zip(wrs, ses)]
            ax.fill_between(xs, lo, hi, color=color, alpha=0.06, linewidth=0)

        # Base model line
        short = game_label.replace("SimpleNeg.", "SimpleNegotiation")
        if short in BASE_WR:
            ax.axhline(
                BASE_WR[short], color="k", linewidth=0.8, linestyle=":", alpha=0.5
            )

        ax.axhline(50, color="k", linewidth=0.3, linestyle="--", alpha=0.3)
        ax.set_title(game_label, fontsize=9)
        ax.set_xlabel("Iteration")
        if gi == 0:
            ax.set_ylabel("Win Rate (%)")
        ax.set_ylim(-5, 105)

    # Shared legend
    handles, labels = axes[0].get_legend_handles_labels()
    from matplotlib.lines import Line2D

    handles.append(Line2D([0], [0], color="k", linewidth=0.8, linestyle=":"))
    labels.append("Base")
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=len(labels),
        fontsize=7,
        bbox_to_anchor=(0.5, -0.05),
    )
    fig.suptitle("Win Rate Curves — All Experiments", fontsize=10, y=1.02)
    plt.tight_layout()
    savefig(fig, out / "comparison_winrate_curves.pdf")


# ═══════════════════════════════════════════════════════════════════
#  Remote data extraction helper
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
