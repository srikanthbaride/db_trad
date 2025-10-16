from typing import List, Tuple
import numpy as np

def _random_polyline(center: np.ndarray, L: int, jitter: float, rng: np.random.Generator) -> np.ndarray:
    # Wiggly polyline around a center with Gaussian jitter per vertex.
    base = np.linspace(0, 1, L)[:, None]
    x = base
    y = 0.2 * np.sin(2 * np.pi * base)
    traj = np.hstack([x, y]) + center[None, :]
    traj += rng.normal(scale=jitter, size=traj.shape)
    return traj

def make_synthetic_subset(n_clusters: int = 5, cluster_size: int = 50, L: int = 16,
                          n_anomalies: int = 10, seed: int = 0) -> Tuple[List[np.ndarray], np.ndarray]:
    rng = np.random.default_rng(seed)
    centers = rng.uniform(low=-2.0, high=2.0, size=(n_clusters, 2))
    trajectories: List[np.ndarray] = []
    labels = []
    for c in centers:
        for _ in range(cluster_size):
            trajectories.append(_random_polyline(c, L=L, jitter=0.03, rng=rng))
            labels.append(0)
    for _ in range(n_anomalies):
        L_var = L + int(rng.integers(-3, 4))
        center = rng.uniform(low=-3.0, high=3.0, size=(2,))
        traj = _random_polyline(center, L=max(4, int(L_var)), jitter=0.25, rng=rng)
        trajectories.append(traj)
        labels.append(1)
    return trajectories, np.array(labels, dtype=int)

def make_synthetic_subsets(n_subsets: int = 10, seed: int = 0) -> List[Tuple[List[np.ndarray], np.ndarray]]:
    out = []
    for i in range(n_subsets):
        trajectories, labels = make_synthetic_subset(seed=seed + i)
        out.append((trajectories, labels))
    return out
