import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PLOT_NAMES = ["Queue-Aware", "Reducto-style", "Spatial-Redundancy", "Lyapunov", "Vanilla PPO", "Ours w/o ISSG", "Ours Full"]


def safe_name(name):
    return name.replace(" ", "_").replace("-", "_")


def load_array(plot_data_dir, algorithm, suffix):
    path = Path(plot_data_dir) / f"{safe_name(algorithm)}_{suffix}.npy"
    if path.exists():
        return np.load(path, allow_pickle=True).reshape(-1)
    return None


def plot_pareto(df, output_dir, sla_deadline):
    base = df[df["domain"] == df["domain"].iloc[0]].copy()
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.axvline(sla_deadline, linestyle="--", linewidth=2, label=f"{sla_deadline:.1f}s SLA")
    for _, row in base.iterrows():
        size = 220 if row["algorithm"] == "Ours Full" else 100
        ax.scatter(row["d95_mean"], row["eff_mean"], s=size, edgecolors="black", label=row["algorithm"])
    ax.set_xlabel("95th-percentile delay (s)")
    ax.set_ylabel("Effective accuracy")
    ax.set_title("Accuracy-delay trade-off")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(Path(output_dir) / "pareto_tradeoff.pdf")
    fig.savefig(Path(output_dir) / "pareto_tradeoff.png", dpi=300)
    plt.close(fig)


def plot_delay_cdf(plot_data_dir, output_dir, sla_deadline):
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    plotted = 0
    for name in PLOT_NAMES:
        delay = load_array(plot_data_dir, name, "delay")
        if delay is None or len(delay) < 2:
            continue
        x = np.sort(delay.astype(float))
        y = np.arange(len(x)) / max(len(x) - 1, 1)
        ax.plot(x, y, linewidth=2.5 if name == "Ours Full" else 1.8, label=name)
        plotted += 1
    if plotted == 0:
        plt.close(fig)
        return
    ax.axvline(sla_deadline, linestyle="--", linewidth=2, label=f"{sla_deadline:.1f}s SLA")
    ax.set_xlabel("End-to-end delay (s)")
    ax.set_ylabel("Empirical CDF")
    ax.set_title("Delay distribution")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(Path(output_dir) / "delay_cdf.pdf")
    fig.savefig(Path(output_dir) / "delay_cdf.png", dpi=300)
    plt.close(fig)


def plot_raw_vs_effective(df, output_dir):
    base = df[df["domain"] == df["domain"].iloc[0]].copy()
    x = np.arange(len(base))
    width = 0.38
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.bar(x - width / 2, base["raw_mean"], width, edgecolor="black", label="Raw accuracy")
    ax.bar(x + width / 2, base["eff_mean"], width, edgecolor="black", label="Effective accuracy")
    ax.set_xticks(x)
    ax.set_xticklabels(base["algorithm"], rotation=25, ha="right")
    ax.set_ylabel("Accuracy")
    ax.set_title("Raw accuracy versus effective accuracy")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(Path(output_dir) / "raw_vs_effective.pdf")
    fig.savefig(Path(output_dir) / "raw_vs_effective.png", dpi=300)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-csv", default="results/evaluation_summary.csv")
    parser.add_argument("--plot-data-dir", default="plot_data")
    parser.add_argument("--output-dir", default="figures")
    parser.add_argument("--sla-deadline", type=float, default=0.8)
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.result_csv)
    plot_pareto(df, output_dir, args.sla_deadline)
    plot_delay_cdf(args.plot_data_dir, output_dir, args.sla_deadline)
    plot_raw_vs_effective(df, output_dir)
    print(f"Saved figures to {output_dir}")


if __name__ == "__main__":
    main()
