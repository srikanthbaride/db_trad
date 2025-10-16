import numpy as np

def _pairwise_sq_dists(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    # Compute pairwise squared Euclidean distances between point sets A (m,2) and B (n,2).
    diff = A[:, None, :] - B[None, :, :]
    return np.sum(diff * diff, axis=2)

def directed_hausdorff(A: np.ndarray, B: np.ndarray) -> float:
    # Directed Hausdorff distance d(A->B) = max_{a in A} min_{b in B} ||a-b||_2.
    if A.ndim != 2 or B.ndim != 2 or A.shape[1] != 2 or B.shape[1] != 2:
        raise ValueError('A and B must be of shape (L, 2)')
    if len(A) == 0 or len(B) == 0:
        raise ValueError('A and B must be non-empty polylines')
    D2 = _pairwise_sq_dists(A, B)
    min_d2 = np.min(D2, axis=1)
    return float(np.sqrt(np.max(min_d2)))

def hausdorff_distance(A: np.ndarray, B: np.ndarray) -> float:
    # Symmetric Hausdorff distance H(A,B) = max(d(A->B), d(B->A)).
    return max(directed_hausdorff(A, B), directed_hausdorff(B, A))
