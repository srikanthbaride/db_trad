from typing import List
import numpy as np
from .distances import hausdorff_distance

def _neighbors(trajectories: List[np.ndarray], i: int, eps: float) -> np.ndarray:
    # Return indices of neighbors of trajectory i within Hausdorff radius eps (excluding i).
    ti = trajectories[i]
    neigh = []
    for j, tj in enumerate(trajectories):
        if i == j:
            continue
        d = hausdorff_distance(ti, tj)
        if d < eps:
            neigh.append(j)
    return np.array(neigh, dtype=int)

def db_trad_labels(trajectories: List[np.ndarray], eps: float, min_trs: int) -> np.ndarray:
    '''Compute anomaly labels: 1 = anomalous, 0 = normal (inlier or border).'''
    N = len(trajectories)
    labels = np.zeros(N, dtype=int)
    inliers = np.zeros(N, dtype=bool)
    neighbor_cache = {}
    for i in range(N):
        neigh = _neighbors(trajectories, i, eps)
        neighbor_cache[i] = neigh
        if len(neigh) >= min_trs:
            inliers[i] = True
    for i in range(N):
        if inliers[i]:
            labels[i] = 0
            continue
        is_border = False
        for k in range(N):
            if not inliers[k] or k == i:
                continue
            neigh_k = neighbor_cache.get(k)
            if neigh_k is None:
                neigh_k = _neighbors(trajectories, k, eps)
            if i in neigh_k:
                is_border = True
                break
        labels[i] = 0 if is_border else 1
    return labels
