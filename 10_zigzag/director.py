"""State map (C1) for D1: hydride Mg (cn_h >= 4) -> local director from chain bonds to hydride Mg < 3.25 Å
(principal axis of sum b b^T, >= 2 bonds), n* = principal axis of the summed n n^T over the last 20 % of frames.
Saves cosines |n_i . n*| (nan if no director) to d1_dir.npz."""
import numpy as np
from scipy.spatial import cKDTree
z = np.load("d1_cache.npz"); P, C, CN = z["pos"], z["cell"], z["cn_h"]
F, n, _ = P.shape
N = np.full((F, n, 3), np.nan)
for t in range(F):
    L = C[t]; hyd = np.flatnonzero(CN[t] >= 4); p = np.mod(P[t][hyd], L); p[p >= L] = 0
    pr = cKDTree(p, boxsize=L).query_pairs(3.25, output_type="ndarray")
    T = np.zeros((len(hyd), 3, 3)); k = np.zeros(len(hyd), int)
    if len(pr):
        b = p[pr[:, 1]] - p[pr[:, 0]]; b -= L * np.round(b / L); b /= np.linalg.norm(b, axis=1)[:, None]
        bb = b[:, :, None] * b[:, None, :]
        for col in (0, 1):
            np.add.at(T, pr[:, col], bb); np.add.at(k, pr[:, col], 1)
    ok = k >= 2
    w, v = np.linalg.eigh(T[ok]); N[t, hyd[ok]] = v[:, :, -1]
last = N[int(0.8 * F):].reshape(-1, 3); last = last[~np.isnan(last[:, 0])]
w, v = np.linalg.eigh(last.T @ last); nstar = v[:, -1]
cos = np.abs(np.einsum("fij,j->fi", N, nstar))
S_last = 1.5 * w[-1] / len(last) - 0.5
h, e = np.histogram(np.degrees(np.arccos(np.clip(cos[int(0.8 * F):][~np.isnan(cos[int(0.8 * F):])], 0, 1))), bins=18, range=(0, 90))
print("n* =", nstar.round(3), " S(last 20%) =", round(S_last, 3)); print("angle histogram last 20% (5° bins):", h)
np.savez_compressed("d1_dir.npz", cos=cos, nstar=nstar, hist=h)
