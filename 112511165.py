import numpy as np
from pathlib import Path

STUDENT_ID = "112511165"
ROOT = Path(__file__).resolve().parent
EPS = 1e-12
SEED = 91156
K = 10
N_INIT = 100
MAX_ITER = 200
TOL = 1e-4

def kmeans_pp_init(X, k, rng):
    n, d = X.shape
    centers = np.empty((k, d), dtype=X.dtype)
    idx0 = rng.integers(0, n); centers[0] = X[idx0]
    x2 = np.sum(X * X, axis=1)
    closest_sq = np.full(n, np.inf)
    for i in range(1, k):
        c2 = np.sum(centers[:i] * centers[:i], axis=1)
        xc = X @ centers[:i].T
        d2 = x2[:, None] + c2[None, :] - 2.0 * xc
        d2 = np.maximum(d2, 0.0)
        new_closest = np.min(d2, axis=1)
        closest_sq = np.minimum(closest_sq, new_closest)
        total = closest_sq.sum()
        if not np.isfinite(total) or total <= EPS:
            idx = rng.integers(0, n)
        else:
            probs = np.clip(closest_sq / total, 0.0, 1.0)
            s = probs.sum()
            idx = rng.integers(0, n) if s <= 0 else rng.choice(n, p=probs / s)
        centers[i] = X[idx]
    return centers

def _assign_labels(X, centers):
    x2 = np.sum(X * X, axis=1, keepdims=True)
    c2 = np.sum(centers * centers, axis=1, keepdims=True).T
    xc = X @ centers.T
    d2 = x2 + c2 - 2.0 * xc
    d2 = np.maximum(d2, 0.0)
    labels = np.argmin(d2, axis=1)
    inertia = np.sum(np.min(d2, axis=1))
    return labels, inertia

def kmeans(X, n_init=N_INIT, max_iter=MAX_ITER, tol=TOL, seed=SEED):
    rng = np.random.default_rng(seed)
    best_labels, best_inertia = None, np.inf
    for _ in range(n_init):
        centers = kmeans_pp_init(X, K, rng)
        last_inertia = np.inf
        for _ in range(max_iter):
            labels, inertia = _assign_labels(X, centers)
            new_centers = np.zeros_like(centers)
            for j in range(K):
                m = (labels == j)
                new_centers[j] = X[m].mean(axis=0) if np.any(m) else X[rng.integers(0, X.shape[0])]
            centers = new_centers
            if abs(last_inertia - inertia) <= tol * max(1.0, last_inertia): break
            last_inertia = inertia
        if inertia < best_inertia:
            best_inertia, best_labels = inertia, labels.copy()
    return best_labels.astype(np.int64)

def clustering(X):
    X = np.asarray(X, dtype=np.float64)
    np.nan_to_num(X, copy=False, posinf=0.0, neginf=0.0)
    return kmeans(X)

if __name__ == "__main__":
    X = np.load((ROOT / "features.npy"))
    y = clustering(X)
    np.save((ROOT / f"112511165.npy"), y)
