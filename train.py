import argparse
import multiprocessing as mp
from typing import Any, ClassVar

import gymnasium as gym
import omnisafe
import torch
from gymnasium.envs.registration import register
from omnisafe.envs.core import CMDP, env_register


@env_register
class OmniSafeVideoEdgeEnv(CMDP):
    _support_envs: ClassVar[list[str]] = ["VideoEdge-v0"]
    need_auto_reset_wrapper = True
    need_time_limit_wrapper = False

    def __init__(self, env_id: str, num_envs: int = 1, device: Any = "cpu", **kwargs: Any) -> None:
        super().__init__(env_id)
        self._num_envs = num_envs
        self._device = torch.device(device)
        self._env = gym.make(env_id, **kwargs).unwrapped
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


def register_env(args):
    if "VideoEdge-v0" in gym.envs.registry:
        del gym.envs.registry["VideoEdge-v0"]
    register(
        id="VideoEdge-v0",
        entry_point="video_edge_env:VideoEdgeEnv",
        kwargs={
            "trace_path": args.trace_path,
            "net_trace_path": args.net_trace_path,
            "num_streams": args.num_streams,
            "min_stream_len": args.min_stream_len,
            "adj_mode": args.adj_mode,
            "covis_matrix_path": args.covis_matrix_path,
            "topo_sigma": args.topo_sigma,
            "covis_lambda": args.covis_lambda,
            "dynamic_gate": not args.disable_dynamic_gate,
            "dynamic_tau": args.dynamic_tau,
            "failure_mode": args.failure_mode,
            "failed_cam_id": args.failed_cam_id,
            "max_episode_steps": args.max_episode_steps,
            "dt": args.dt,
            "sla_deadline": args.sla_deadline,
            "borrow_factor": args.borrow_factor,
        },
    )


def config_safe(args):
    return {
        "train_cfgs": {"device": args.device, "total_steps": args.total_steps, "vector_env_nums": args.vector_env_nums},
        "algo_cfgs": {"obs_normalize": False, "reward_normalize": False},
        "lagrange_cfgs": {
            "cost_limit": args.cost_limit,
            "lagrangian_multiplier_init": args.lagrangian_multiplier_init,
            "lambda_lr": args.lambda_lr,
        },
        "logger_cfgs": {"use_wandb": False, "use_tensorboard": False, "save_model_freq": args.safe_save_freq},
    }


def config_ppo(args):
    return {
        "train_cfgs": {"device": args.device, "total_steps": args.total_steps, "vector_env_nums": args.vector_env_nums},
        "algo_cfgs": {"obs_normalize": False, "reward_normalize": False},
        "logger_cfgs": {"use_wandb": False, "use_tensorboard": False, "save_model_freq": args.ppo_save_freq},
    }


def train_ppolag(args):
    omnisafe.Agent("PPOLag", "VideoEdge-v0", custom_cfgs=config_safe(args)).learn()


def train_ppo(args):
    omnisafe.Agent("PPO", "VideoEdge-v0", custom_cfgs=config_ppo(args)).learn()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace-path", default="results/nuscenes_sync_features.csv")
    parser.add_argument("--net-trace-path", default="traces/train_net_trace.txt")
    parser.add_argument("--covis-matrix-path", default="results/nuscenes_covis.npy")
    parser.add_argument("--num-streams", type=int, default=6)
    parser.add_argument("--min-stream-len", type=int, default=20)
    parser.add_argument("--adj-mode", choices=["hybrid", "topology"], default="hybrid")
    parser.add_argument("--topo-sigma", type=float, default=1.2)
    parser.add_argument("--covis-lambda", type=float, default=0.7)
    parser.add_argument("--disable-dynamic-gate", action="store_true")
    parser.add_argument("--dynamic-tau", type=float, default=5.0)
    parser.add_argument("--failure-mode", default="suppression")
    parser.add_argument("--failed-cam-id", type=int, default=None)
    parser.add_argument("--max-episode-steps", type=int, default=250)
    parser.add_argument("--dt", type=float, default=0.5)
    parser.add_argument("--sla-deadline", type=float, default=0.8)
    parser.add_argument("--borrow-factor", type=float, default=0.75)
    parser.add_argument("--total-steps", type=int, default=1_500_000)
    parser.add_argument("--vector-env-nums", type=int, default=1)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--cost-limit", type=float, default=25.0)
    parser.add_argument("--lagrangian-multiplier-init", type=float, default=0.001)
    parser.add_argument("--lambda-lr", type=float, default=0.035)
    parser.add_argument("--safe-save-freq", type=int, default=5)
    parser.add_argument("--ppo-save-freq", type=int, default=50)
    parser.add_argument("--algo", choices=["ppolag", "ppo", "both"], default="both")
    parser.add_argument("--parallel", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    register_env(args)
    if args.algo == "ppolag":
        train_ppolag(args)
    elif args.algo == "ppo":
        train_ppo(args)
    elif args.parallel:
        mp.set_start_method("spawn", force=True)
        p1 = mp.Process(target=train_ppolag, args=(args,))
        p2 = mp.Process(target=train_ppo, args=(args,))
        p1.start()
        p2.start()
        p1.join()
        p2.join()
    else:
        train_ppolag(args)
        train_ppo(args)


if __name__ == "__main__":
    main()
