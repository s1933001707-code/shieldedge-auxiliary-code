import argparse
import glob
import os
from pathlib import Path
from typing import Any, ClassVar

import gymnasium as gym
import numpy as np
import omnisafe
import pandas as pd
import torch
from gymnasium.envs.registration import register
from omnisafe.envs.core import CMDP, env_register

from video_edge_env import VideoEdgeEnv


@env_register
class OmniSafeVideoEdgeEnv(CMDP):
    _support_envs: ClassVar[list[str]] = [
        "VideoEdge-v0",
        "VideoEdge-Eval-Domain-0-v0",
        "VideoEdge-Eval-Domain-1-v0",
        "VideoEdge-Eval-Domain-2-v0",
        "VideoEdge-Eval-Domain-3-v0",
    ]
    need_auto_reset_wrapper = True
    need_time_limit_wrapper = False

    def __init__(self, env_id: str, num_envs: int = 1, device: Any = "cpu", **kwargs: Any) -> None:
        super().__init__(env_id)
        self._device = torch.device(device)
        self._env = gym.make("VideoEdge-v0", **kwargs).unwrapped
        self._action_space = self._env.action_space
        self._observation_space = self._env.observation_space

    def step(self, action: torch.Tensor):
        obs, reward, terminated, truncated, info = self._env.step(action.detach().cpu().numpy())
        return (
            torch.as_tensor(obs, dtype=torch.float32, device=self._device),
            torch.as_tensor(reward, dtype=torch.float32, device=self._device),
            torch.as_tensor(info.get("cost", 0.0), dtype=torch.float32, device=self._device),
            torch.as_tensor(terminated, dtype=torch.bool, device=self._device),
            torch.as_tensor(truncated, dtype=torch.bool, device=self._device),
            info,
        )

    def reset(self, seed=None, options=None):
        obs, info = self._env.reset(seed=seed, options=options)
        return torch.as_tensor(obs, dtype=torch.float32, device=self._device), info

    def set_seed(self, seed: int):
        self.reset(seed=seed)

    def render(self):
        return self._env.render()

    def close(self):
        self._env.close()


class MultiDatasetVideoEdgeEnv(VideoEdgeEnv):
    def __init__(self, trace_path, net_trace_path, num_streams=6, base_overlap=0.40, **kwargs):
        self.base_overlap = base_overlap
        super().__init__(trace_path=trace_path, net_trace_path=net_trace_path, num_streams=num_streams, base_overlap=base_overlap, **kwargs)
        self.original_bw_trace = np.copy(self.bw_trace)

    def reset(self, seed=None, options=None):
        if seed is not None:
            rng = np.random.default_rng(seed)
            offset = rng.integers(0, len(self.original_bw_trace))
            fading = rng.normal(1.0, 0.15, size=self.original_bw_trace.shape)
            self.bw_trace = np.roll(self.original_bw_trace, offset) * np.clip(fading, 0.6, 1.4)
        return super().reset(seed=seed, options=options)


def register_default_env(args):
    if "VideoEdge-v0" in gym.envs.registry:
        del gym.envs.registry["VideoEdge-v0"]
    register(
        id="VideoEdge-v0",
        entry_point="video_edge_env:VideoEdgeEnv",
        kwargs={"trace_path": args.default_trace, "net_trace_path": args.net_trace_path, "num_streams": args.num_streams},
    )


def get_actor(evaluator):
    if evaluator is None:
        return None
    if hasattr(evaluator, "_actor"):
        return evaluator._actor
    if hasattr(evaluator, "actor"):
        return evaluator.actor
    return None


def load_latest_model(algo_name, runs_dir):
    pattern = os.path.join(runs_dir, f"{algo_name}-*", "seed-*", "torch_save", "*.pt")
    checkpoints = glob.glob(pattern)
    if not checkpoints:
        return None
    checkpoint = max(checkpoints, key=os.path.getmtime)
    evaluator = omnisafe.Evaluator()
    evaluator.load_saved(os.path.dirname(os.path.dirname(checkpoint)), os.path.basename(checkpoint))
    return evaluator


def apply_policy(policy_name, env, obs, actor, seed, sla_deadline):
    num_streams = env.unwrapped.num_streams
    q_len = env.unwrapped.queue_length
    current_step = env.unwrapped.current_step
    current_bw = max(env.unwrapped.bw_trace[current_step % len(env.unwrapped.bw_trace)], 1.0)
    rng = np.random.default_rng(seed * 1000 + current_step)
    est_bw = current_bw * np.clip(rng.normal(1.0, 0.08), 0.85, 1.15)

    if policy_name == "Queue-Aware":
        return np.asarray([-1.0 if q_len > est_bw * 0.80 else 0.0 if q_len > est_bw * 0.40 else 1.0 for _ in range(num_streams)], dtype=np.float32)

    if policy_name == "Reducto-style":
        values = []
        for i in range(num_streams):
            frame_diff = env.unwrapped.active_streams[i][current_step]["frame_diff"]
            if q_len > est_bw * 0.75:
                values.append(-1.0)
            else:
                values.append(-1.0 if frame_diff < 16.0 else 0.0 if frame_diff < 30.0 else 1.0)
        return np.asarray(values, dtype=np.float32)

    if policy_name == "Spatial-Redundancy":
        values = []
        for i in range(num_streams):
            adj = env.unwrapped.current_adj[i].copy()
            adj[i] = 0.0
            max_overlap = np.max(adj)
            frame_diff = env.unwrapped.active_streams[i][current_step]["frame_diff"]
            if q_len > est_bw * 0.75:
                values.append(-1.0)
            else:
                values.append(-1.0 if frame_diff < 15.0 and max_overlap > 0.65 else 0.0 if frame_diff < 35.0 else 1.0)
        return np.asarray(values, dtype=np.float32)

    if policy_name == "Lyapunov":
        values = []
        v = 20.0
        for i in range(num_streams):
            row = env.unwrapped.active_streams[i][current_step]
            drop_acc = np.exp(-(0.8 + row["frame_diff"] / 15.0) * min(env.unwrapped.aoi[i] + 1.0, 10.0))
            candidates = [(1.0, row["acc_high"], row["size_high"]), (0.0, row["acc_comp"], row["size_comp"]), (-1.0, drop_acc, 0.0)]
            values.append(max(candidates, key=lambda x: v * x[1] - (q_len / est_bw) * x[2])[0])
        return np.asarray(values, dtype=np.float32)

    if actor is None:
        return np.ones(num_streams, dtype=np.float32) if policy_name == "Vanilla PPO" else np.zeros(num_streams, dtype=np.float32)

    device = next(actor.parameters()).device
    obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
    res = actor.predict(obs_tensor, deterministic=True)
    action = (res[0] if isinstance(res, tuple) else res).squeeze().detach().cpu().numpy().flatten()

    if policy_name == "Vanilla PPO":
        if q_len / est_bw > 2.5:
            return np.full(num_streams, -1.0, dtype=np.float32)
        return action

    action = np.clip(action + 0.50, -1.0, 1.0)
    simulated_size = sum(
        env.unwrapped.active_streams[i][current_step]["size_high"] if action[i] > 0.33 else env.unwrapped.active_streams[i][current_step]["size_comp"] if action[i] > -0.33 else 0.0
        for i in range(num_streams)
    )
    projected_delay = (q_len + simulated_size * np.clip(rng.normal(1.0, 0.05), 0.9, 1.1)) / est_bw
    if projected_delay > sla_deadline + 0.02:
        priorities = []
        for i in range(num_streams):
            adj = env.unwrapped.current_adj[i].copy()
            adj[i] = 0.0
            priorities.append((i, np.max(adj)))
        priorities.sort(key=lambda item: item[1], reverse=True)
        for i, _ in priorities:
            if projected_delay <= sla_deadline + 0.02:
                break
            row = env.unwrapped.active_streams[i][current_step]
            if action[i] > 0.33:
                action[i] = 0.0
                projected_delay -= (row["size_high"] - row["size_comp"]) / est_bw
        for i, _ in priorities:
            if projected_delay <= sla_deadline + 0.02:
                break
            row = env.unwrapped.active_streams[i][current_step]
            if action[i] > -0.33:
                action[i] = -1.0
                projected_delay -= row["size_comp"] / est_bw
    return action.astype(np.float32)


def run_seed(env_id, policy_name, env_kwargs, evaluator, seed, args, disable_coop=False):
    if env_id in gym.envs.registry:
        del gym.envs.registry[env_id]
    register(id=env_id, entry_point="__main__:MultiDatasetVideoEdgeEnv", kwargs=env_kwargs)
    env = gym.make(env_id)
    if disable_coop:
        env.unwrapped.disable_coop = True
    actor = get_actor(evaluator)
    obs, _ = env.reset(seed=seed)
    done = False
    metrics = {"raw_acc": [], "eff_acc": [], "delay": [], "violation": [], "bw": [], "action": []}

    while not done:
        action = apply_policy(policy_name, env, obs, actor, seed, args.sla_deadline)
        obs, _, terminated, truncated, info = env.step(action)
        raw_accuracy = info["semantic_acc"] / 10.0
        delay = info["delay"]
        eff_accuracy = raw_accuracy if delay <= args.sla_deadline else raw_accuracy * np.exp(-args.late_decay * (delay - args.sla_deadline))
        metrics["raw_acc"].append(raw_accuracy)
        metrics["eff_acc"].append(eff_accuracy)
        metrics["delay"].append(delay)
        metrics["violation"].append(float(delay > args.sla_deadline))
        metrics["bw"].append(info.get("bandwidth", 0.0))
        metrics["action"].append(action)
        done = terminated or truncated

    return metrics


def summarize(metrics_list):
    merged = {key: np.concatenate([np.asarray(m[key]).reshape(-1) for m in metrics_list]) for key in ["raw_acc", "eff_acc", "delay", "violation", "bw"]}
    return {
        "raw_mean": float(np.mean(merged["raw_acc"])),
        "eff_mean": float(np.mean(merged["eff_acc"])),
        "d95_mean": float(np.percentile(merged["delay"], 95)),
        "vio_mean": float(np.mean(merged["violation"]) * 100.0),
    }


def save_plot_arrays(metrics, name, output_dir):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    safe = name.replace(" ", "_").replace("-", "_")
    for key in ["delay", "bw", "raw_acc", "eff_acc"]:
        np.save(output / f"{safe}_{key}.npy", np.asarray(metrics[key]))


def dataset_specs(args):
    specs = [
        ("nuScenes", args.nuscenes_trace, 0.40, "hybrid", args.covis_matrix_path, 0.5),
        ("Argoverse 2", args.av2_trace, 0.50, "topology", None, 0.5),
        ("AI City", args.aicity_trace, 0.85, "topology", None, 0.033),
        ("UAV/VisDrone", args.uavdt_trace, 0.20, "topology", None, 0.033),
    ]
    result = []
    for name, trace, overlap, adj_mode, covis, dt in specs:
        if trace and Path(trace).exists():
            result.append((name, {
                "trace_path": trace,
                "net_trace_path": args.net_trace_path,
                "base_overlap": overlap,
                "num_streams": args.num_streams,
                "adj_mode": adj_mode,
                "covis_matrix_path": covis,
                "dt": dt,
                "sla_deadline": args.sla_deadline,
            }))
    if not result:
        raise FileNotFoundError("No evaluation trace files were found.")
    return result


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--default-trace", default="results/nuscenes_sync_features.csv")
    parser.add_argument("--nuscenes-trace", default="results/nuscenes_sync_features.csv")
    parser.add_argument("--av2-trace", default="results/av2_features.csv")
    parser.add_argument("--aicity-trace", default="results/aicity_features.csv")
    parser.add_argument("--uavdt-trace", default="results/uavdt_features.csv")
    parser.add_argument("--net-trace-path", default="traces/test_net_trace.txt")
    parser.add_argument("--covis-matrix-path", default="results/nuscenes_covis.npy")
    parser.add_argument("--output", default="results/evaluation_summary.csv")
    parser.add_argument("--plot-data-dir", default="plot_data")
    parser.add_argument("--num-streams", type=int, default=6)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--sla-deadline", type=float, default=0.8)
    parser.add_argument("--late-decay", type=float, default=1.5)
    return parser.parse_args()


def main():
    args = parse_args()
    register_default_env(args)
    evaluators = {"Vanilla PPO": load_latest_model("PPO", args.runs_dir), "Ours Full": load_latest_model("PPOLag", args.runs_dir)}
    policies = [
        ("Queue-Aware", None, True),
        ("Reducto-style", None, True),
        ("Spatial-Redundancy", None, True),
        ("Lyapunov", None, True),
        ("Vanilla PPO", evaluators["Vanilla PPO"], True),
        ("Ours w/o ISSG", evaluators["Ours Full"], True),
        ("Ours Full", evaluators["Ours Full"], False),
    ]
    rows = []
    for domain_idx, (domain, kwargs) in enumerate(dataset_specs(args)):
        for policy, evaluator, disable_coop in policies:
            if policy in {"Vanilla PPO", "Ours w/o ISSG", "Ours Full"} and evaluator is None:
                continue
            metrics_list = []
            for seed_offset in range(args.seeds):
                metrics = run_seed(f"VideoEdge-Eval-Domain-{domain_idx}-v0", policy, kwargs, evaluator, 2024 + seed_offset, args, disable_coop)
                metrics_list.append(metrics)
                if domain_idx == 0 and seed_offset == 0:
                    save_plot_arrays(metrics, policy, args.plot_data_dir)
            row = {"domain": domain, "algorithm": policy}
            row.update(summarize(metrics_list))
            rows.append(row)
            print(f"{domain:14s} | {policy:18s} | eff={row['eff_mean']:.3f} d95={row['d95_mean']:.3f}s vio={row['vio_mean']:.2f}%")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)
    print(f"Saved results to {args.output}")


if __name__ == "__main__":
    main()
