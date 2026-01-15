from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class SyntheticConfig:
    vocab_size: int = 128
    seq_len: int = 64
    num_sequences: int = 50_000

    # Controls structure of transitions
    num_clusters: int = 8
    p_stay_cluster: float = 0.90
    p_repeat_state: float = 0.05
    noise: float = 0.02

    seed: int = 1337


def _make_cluster_map(vocab_size: int, num_clusters: int) -> np.ndarray:
    if num_clusters <= 0:
        raise ValueError("num_clusters must be positive")
    cluster_ids = np.arange(vocab_size) % num_clusters
    return cluster_ids


def generate_synthetic_sequences(cfg: SyntheticConfig) -> np.ndarray:
    """Generate integer state sequences shaped (N, T).

    Intuition:
    - States are discrete IDs in [0, vocab_size).
    - There is a latent 'cluster' that usually persists.
    - Next state is often from the same cluster; sometimes switches.
    - Adds small noise so model must generalize.
    """

    rng = np.random.default_rng(cfg.seed)

    vocab_size = int(cfg.vocab_size)
    seq_len = int(cfg.seq_len)
    num_sequences = int(cfg.num_sequences)

    cluster_map = _make_cluster_map(vocab_size, cfg.num_clusters)

    # Precompute per-cluster member lists
    members = [np.where(cluster_map == c)[0] for c in range(cfg.num_clusters)]
    if any(len(m) == 0 for m in members):
        raise ValueError("Some clusters have no members; reduce num_clusters")

    sequences = np.zeros((num_sequences, seq_len), dtype=np.int64)

    # Initial states sampled uniformly
    sequences[:, 0] = rng.integers(0, vocab_size, size=(num_sequences,), endpoint=False)

    for t in range(1, seq_len):
        prev = sequences[:, t - 1]
        prev_cluster = cluster_map[prev]

        # Decide whether to repeat exact state
        repeat_mask = rng.random(num_sequences) < cfg.p_repeat_state

        # Decide whether to stay in cluster
        stay_mask = rng.random(num_sequences) < cfg.p_stay_cluster

        # Cluster choice
        next_cluster = prev_cluster.copy()
        switch_idx = np.where(~stay_mask)[0]
        if switch_idx.size:
            next_cluster[switch_idx] = rng.integers(0, cfg.num_clusters, size=switch_idx.size)

        # Sample next state from chosen cluster
        next_state = np.empty(num_sequences, dtype=np.int64)
        for c in range(cfg.num_clusters):
            idx = np.where(next_cluster == c)[0]
            if idx.size:
                next_state[idx] = rng.choice(members[c], size=idx.size)

        # Inject noise (uniform random state)
        noise_mask = rng.random(num_sequences) < cfg.noise
        if noise_mask.any():
            next_state[noise_mask] = rng.integers(0, vocab_size, size=int(noise_mask.sum()), endpoint=False)

        # Apply repeat
        next_state[repeat_mask] = prev[repeat_mask]

        sequences[:, t] = next_state

    return sequences


class NextStateDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Returns (x, y) where y is x shifted by 1.

    x: (T-1,) token ids
    y: (T-1,) next token ids
    """

    def __init__(self, sequences: np.ndarray):
        if sequences.ndim != 2:
            raise ValueError("sequences must be 2D (N, T)")
        if sequences.shape[1] < 2:
            raise ValueError("sequence length must be >= 2")

        self._x = torch.from_numpy(sequences[:, :-1].astype(np.int64))
        self._y = torch.from_numpy(sequences[:, 1:].astype(np.int64))

    def __len__(self) -> int:
        return int(self._x.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self._x[idx], self._y[idx]
