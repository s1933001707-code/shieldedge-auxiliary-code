import os
import random

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces


class VideoEdgeEnv(gym.Env):
    def __init__(
        self,
        trace_path="results/nuscenes_sync_features.csv",
        net_trace_path="traces/train_net_trace.txt",
        num_streams=6,
        min_stream_len=20,
        adj_mode="hybrid",
        covis_matrix_path="results/nuscenes_covis.npy",
        topo_sigma=1.2,
        covis_lambda=0.7,
        dynamic_gate=True,
        dynamic_tau=5.0,
        failure_mode="suppression",
        failed_cam_id=None,
        base_overlap=0.40,
        max_episode_steps=None,
        dt=0.5,
        sla_deadline=0.8,
        borrow_factor=0.75,
        **kwargs,
    ):
        super().__init__()
        if not os.path.exists(trace_path):
            raise FileNotFoundError(f"Trace file not found: {trace_path}")
        self.num_streams = int(num_streams)
        self.min_stream_len = int(min_stream_len)
        self.max_episode_steps = max_episode_steps
        self.adj_mode = adj_mode
        self.covis_matrix_path = covis_matrix_path
        self.topo_sigma = float(topo_sigma)
        self.covis_lambda = float(covis_lambda)
        self.dynamic_gate = bool(dynamic_gate)
        self.dynamic_tau = float(dynamic_tau)
        self.failure_mode = failure_mode
        self.failed_cam_id = failed_cam_id
        self.base_overlap = float(base_overlap)
        self.dt = float(dt)
        self.sla_deadline = float(sla_deadline)
        self.borrow_factor = float(borrow_factor)

        self.df = pd.read_csv(trace_path)
        self.df = self.df.groupby("stream_id").filter(lambda x: len(x) > self.min_stream_len)
        self.available_streams = self.df["stream_id"].unique().tolist()
        if not self.available_streams:
            raise ValueError("No valid streams after filtering. Lower min_stream_len or check the trace file.")
        self.bw_trace = np.loadtxt(net_trace_path) if os.path.exists(net_trace_path) else np.full(10000, 150.0)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(self.num_streams,), dtype=np.float32)
        self.obs_dim = self.num_streams * 3 + 2 + self.num_streams**2
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float32)
        self.stream_data = {sid: group.to_dict("records") for sid, group in self.df.groupby("stream_id")}
        self.static_adj = self._build_static_prior()

    def _build_static_prior(self):
        n = self.num_streams
        topo = np.zeros((n, n), dtype=np.float32)
        if n == 6:
            for i in range(n):
                for j in range(n):
                    ring_dist = min(abs(i - j), n - abs(i - j))
                    topo[i, j] = np.exp(-(ring_dist**2) / (2.0 * self.topo_sigma**2))
        else:
            drop_rate = 0.6 if self.base_overlap <= 0.2 else 0.1 if self.base_overlap >= 0.8 else 0.25
            for i in range(n):
                for j in range(n):
                    topo[i, j] = max(0.0, 1.0 - abs(i - j) * drop_rate)

        if self.adj_mode == "hybrid" and self.covis_matrix_path and os.path.exists(self.covis_matrix_path):
            covis = np.load(self.covis_matrix_path)
            static_adj = self.covis_lambda * topo + (1.0 - self.covis_lambda) * covis if covis.shape == topo.shape else topo
        else:
            static_adj = topo
        np.fill_diagonal(static_adj, 1.0)
        return static_adj.astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)

        self.aoi = np.zeros(self.num_streams, dtype=np.float32)
        self.queue_length = 0.0
        sorted_streams = sorted(self.available_streams)
        self.active_streams = [self.stream_data[sorted_streams[i % len(sorted_streams)]] for i in range(self.num_streams)]
        self.current_adj = np.copy(self.static_adj)
        trace_len = min(len(stream) for stream in self.active_streams) - 1

        if self.max_episode_steps is not None and trace_len > self.max_episode_steps:
            self.current_step = np.random.randint(0, trace_len - self.max_episode_steps)
            self.max_steps = self.current_step + self.max_episode_steps
        else:
            self.current_step = 0
            self.max_steps = trace_len
        return self._get_obs(), {}

    def _get_obs(self):
        f_diffs = np.array([self.active_streams[i][self.current_step]["frame_diff"] for i in range(self.num_streams)])
        obj_cnts = np.array([self.active_streams[i][self.current_step]["edge_obj_count"] for i in range(self.num_streams)])
        norm_diffs = np.clip(f_diffs / 50.0, 0.0, 1.0)
        norm_objs = np.clip(obj_cnts / 20.0, 0.0, 1.0)

        if self.dynamic_gate:
            feat_matrix = np.vstack((norm_diffs, norm_objs)).T
            dist_sq = np.sum((feat_matrix[:, None, :] - feat_matrix[None, :, :]) ** 2, axis=-1)
            dynamic_mask = np.exp(-dist_sq / self.dynamic_tau)
            self.current_adj = np.clip(self.static_adj * dynamic_mask, 0.0, 1.0)
        else:
            self.current_adj = np.copy(self.static_adj)
        np.fill_diagonal(self.current_adj, 1.0)

        obs = []
        for i in range(self.num_streams):
            obs.extend([norm_diffs[i], norm_objs[i], min(self.aoi[i], 10.0) / 10.0])
        current_bw = max(self.bw_trace[self.current_step % len(self.bw_trace)], 1.0)
        obs.extend([
            np.clip((self.queue_length / current_bw) / 3.0, 0.0, 1.0),
            np.clip(current_bw / 500.0, 0.0, 1.0),
        ])
        obs.extend(self.current_adj.flatten())
        return np.asarray(obs, dtype=np.float32)

    def step(self, action_array):
        actions = []
        for value in np.asarray(action_array).flatten():
            if value > 0.33:
                actions.append(2)
            elif value > -0.33:
                actions.append(1)
            else:
                actions.append(0)

        if self.failure_mode == "suppression" and self.failed_cam_id is not None and 0 <= self.failed_cam_id < self.num_streams:
            actions[self.failed_cam_id] = 0

        total_size = 0.0
        current_bw = max(self.bw_trace[self.current_step % len(self.bw_trace)], 1.0)
        base_acc = np.zeros(self.num_streams, dtype=np.float32)

        for i, action in enumerate(actions):
            row = self.active_streams[i][self.current_step]
            if action == 2:
                total_size += row["size_high"]
                base_acc[i] = row["acc_high"]
                self.aoi[i] = 0.0
            elif action == 1:
                total_size += row["size_comp"]
                base_acc[i] = row["acc_comp"]
                self.aoi[i] = 1.0
            else:
                self.aoi[i] = min(self.aoi[i] + 1.0, 10.0)
                base_acc[i] = np.exp(-(0.8 + row["frame_diff"] / 15.0) * self.aoi[i])

        final_acc = np.copy(base_acc)
        for i in range(self.num_streams):
            if actions[i] == 0:
                for j in range(self.num_streams):
                    if actions[j] > 0 and i != j and not getattr(self, "disable_coop", False):
                        final_acc[i] = max(final_acc[i], base_acc[j] * self.current_adj[i, j] * self.borrow_factor)

        total_weighted_acc = 0.0
        total_semantic_weight = 0.0
        for i in range(self.num_streams):
            weight = 1.0 + self.active_streams[i][self.current_step]["edge_obj_count"] * 0.5
            total_weighted_acc += final_acc[i] * weight
            total_semantic_weight += weight

        current_delay = (self.queue_length + total_size) / current_bw
        new_queue = self.queue_length + total_size - current_bw * self.dt
        self.queue_length = min(max(0.0, new_queue), current_bw * 3.0)
        redundancy_penalty = sum(
            self.current_adj[i, j] * 0.5
            for i in range(self.num_streams)
            for j in range(i + 1, self.num_streams)
            if actions[i] > 0 and actions[j] > 0
        )
        pure_accuracy = (total_weighted_acc / max(total_semantic_weight, 1e-5)) * 10.0
        reward = float((pure_accuracy * 5.0 - redundancy_penalty) / 10.0)
        cost = float(max(0.0, current_delay - self.sla_deadline))
        self.current_step += 1
        terminated = False
        truncated = bool(self.current_step >= self.max_steps)
        info = {
            "cost": cost,
            "semantic_acc": float(pure_accuracy),
            "delay": float(current_delay),
            "actions": actions,
            "bandwidth": float(current_bw),
        }
        return self._get_obs(), reward, terminated, truncated, info
