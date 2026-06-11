import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ORDER = ["Vanilla PPO", "Ours w/o ISSG", "Ours Full"]


def aggregate(df):
    domains = list(df["domain"].drop_duplicates())
    values = {name: [] for name in ORDER}
    for domain in domains:
        sub = df[df["domain"] == domain]
        for name in ORDER:
            row = sub[sub["algorithm"] == name]
            values[name].append(float(row["eff_mean"].iloc[0]) if len(row) else 0.0)
    return domains, values


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-csv", default="results/evaluation_summary.csv")
    parser.add_argument("--output-dir", default="figures")
    return parser.parse_args()


def main():
    args = parse_args()
    df = pd.read_csv(args.result_csv)
    domains, values = aggregate(df)
    x = np.arange(len(domains))
    width = 0.25
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    for idx, name in enumerate(ORDER):
        ax.bar(x + (idx - 1) * width, values[name], width, edgecolor="black", label=name)
    ax.set_xticks(x)
    ax.set_xticklabels(domains, rotation=15, ha="right")
    ax.set_ylabel("Effective accuracy")
    ax.set_title("Component progression")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "component_progression.pdf")
    fig.savefig(output_dir / "component_progression.png", dpi=300)
    plt.close(fig)
    print(f"Saved component progression figures to {output_dir}")


if __name__ == "__main__":
    main()
