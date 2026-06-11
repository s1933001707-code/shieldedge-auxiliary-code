import argparse
from pathlib import Path

import numpy as np


def generate_gilbert_elliott_channel(output_path, steps, seed, good_mean, good_std, bad_mean, bad_std, p_good_to_bad, p_bad_to_good, min_bw):
    rng = np.random.default_rng(seed)
    trace = []
    state = 1
    for _ in range(steps):
        if state == 1:
            bandwidth = rng.normal(good_mean, good_std)
            if rng.random() < p_good_to_bad:
                state = 0
        else:
            bandwidth = rng.normal(bad_mean, bad_std)
            if rng.random() < p_bad_to_good:
                state = 1
        trace.append(max(min_bw, bandwidth))
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(output, np.asarray(trace), fmt="%.2f")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-output", default="traces/train_net_trace.txt")
    parser.add_argument("--test-output", default="traces/test_net_trace.txt")
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--train-seed", type=int, default=100)
    parser.add_argument("--test-seed", type=int, default=999)
    parser.add_argument("--good-mean", type=float, default=350.0)
    parser.add_argument("--good-std", type=float, default=40.0)
    parser.add_argument("--bad-mean", type=float, default=150.0)
    parser.add_argument("--bad-std", type=float, default=20.0)
    parser.add_argument("--p-good-to-bad", type=float, default=0.05)
    parser.add_argument("--p-bad-to-good", type=float, default=0.20)
    parser.add_argument("--min-bw", type=float, default=40.0)
    return parser.parse_args()


def main():
    args = parse_args()
    kwargs = dict(
        steps=args.steps,
        good_mean=args.good_mean,
        good_std=args.good_std,
        bad_mean=args.bad_mean,
        bad_std=args.bad_std,
        p_good_to_bad=args.p_good_to_bad,
        p_bad_to_good=args.p_bad_to_good,
        min_bw=args.min_bw,
    )
    generate_gilbert_elliott_channel(args.train_output, seed=args.train_seed, **kwargs)
    generate_gilbert_elliott_channel(args.test_output, seed=args.test_seed, **kwargs)
    print(f"Saved traces to {args.train_output} and {args.test_output}")


if __name__ == "__main__":
    main()
