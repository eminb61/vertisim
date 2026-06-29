"""
Build the unified validation figure (Figure 5 analogue): average cumulative REWARD
per policy on one consistent definition  reward = Fare*served - alpha*spill
(Fare = $3/mi * 9.13 mi, alpha = 50).

  - PPO and PPO+LSTM training curves (moving-average reward vs timesteps)
  - horizontal mean lines + min-max bands for Random, Greedy, Myopic IP, IP
Saves PDF only.
"""
import csv
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODELS = "models"
OUT_PDF = "rl_validation_all_training.pdf"
FARE = 3.0 * 9.13
ALPHA = 50.0
STEP_CAP = 3_000_000  # only plot training curves up to this many steps


def curve_reward(path, window=200):
    """Reward per episode from a training curve CSV (served, demand cols).
    Figure metric = Revenue - alpha*spill (no expenses), matching paper Fig 5 scale
    (IP ~21k). Training itself used the full reward incl. expenses."""
    if not os.path.exists(path):
        return None
    ts, rew = [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            try:
                step = int(row["timesteps"])
                if step > STEP_CAP:
                    continue
                served = float(row["served"]); demand = float(row["demand"])
                spill = demand - served
                ts.append(step); rew.append(FARE * served - ALPHA * spill)
            except (ValueError, KeyError):
                pass
    ts, rew = np.array(ts), np.array(rew)
    if len(rew) == 0:
        return None
    order = np.argsort(ts); ts, rew = ts[order], rew[order]
    w = window if len(rew) >= window else max(1, len(rew) // 5)
    # rolling mean and rolling std over the same window (variance across episodes)
    kernel = np.ones(w) / w
    mean = np.convolve(rew, kernel, mode="valid")
    mean_sq = np.convolve(rew ** 2, kernel, mode="valid")
    std = np.sqrt(np.maximum(mean_sq - mean ** 2, 0.0))
    return ts[w - 1:], mean, std


def eval_reward(path):
    """No-expense reward (Revenue - alpha*spill) from served/demand, matching the
    figure metric used for the RL curves."""
    if not os.path.exists(path):
        return None
    r = []
    with open(path) as f:
        for row in csv.DictReader(f):
            try:
                served = float(row["served"]); demand = float(row["demand"])
                r.append(FARE * served - ALPHA * (demand - served))
            except (ValueError, KeyError):
                pass
    if not r:
        return None
    r = np.array(r)
    return r.mean(), r.min(), r.max(), r.std()


def main():
    fig, ax = plt.subplots(figsize=(7, 4.3))
    # x-axis extent = furthest training step across the RL curves
    xmax = 2_300_000
    for p in (f"{MODELS}/ppo_2vp_curve.csv", f"{MODELS}/ppolstm_2vp_curve.csv"):
        c = curve_reward(p)
        if c is not None:
            xmax = max(xmax, c[0][-1])

    for pol, label, color in [
        ("random", "Random Policy", "#d62728"),
        ("greedy", "Greedy Policy", "#8c564b"),
        ("myopic_ip", "Myopic IP", "#ff7f0e"),
        ("ip", "Integer Program (upper bound)", "#1f77b4"),
    ]:
        st = eval_reward(f"eval_{pol}.csv")
        if st is None:
            continue
        mean, lo, hi, sd = st
        ax.hlines(mean, 0, xmax, colors=color, linestyles="--", linewidth=1.8, label=label)
        ax.fill_between([0, xmax], lo, hi, color=color, alpha=0.12)

    for path, label, color in [
        (f"{MODELS}/ppo_2vp_curve.csv", "PPO", "#2ca02c"),
        (f"{MODELS}/ppolstm_2vp_curve.csv", "PPO+LSTM", "#9467bd"),
    ]:
        c = curve_reward(path)
        if c is None:
            continue
        ts, mean, std = c
        # shaded band = variance in reward across episodes (mean +/- 1 std)
        ax.fill_between(ts, mean - std, mean + std, color=color, alpha=0.20, linewidth=0)
        ax.plot(ts, mean, color=color, linewidth=1.8, label=label)
        xmax = max(xmax, ts[-1])

    ax.set_xlabel("Training steps")
    ax.set_ylabel("Average cumulative reward")
    ax.set_xlim(0, xmax)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT_PDF, bbox_inches="tight")
    print(f"saved -> {OUT_PDF}")


if __name__ == "__main__":
    main()
