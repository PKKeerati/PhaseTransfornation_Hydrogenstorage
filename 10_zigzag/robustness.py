"""r_P ± 0.2 Å and label-threshold checks for the two key onsets; pre-onset statistics."""
import numpy as np
from zigzag_h0 import zigzag, measure
z = np.load("d1_cache.npz"); P, C, CN, NT = z["pos"], z["cell"], z["cn_h"], z["n_trans"]
s = np.load("../09_soap_phase/a-h064-P1_repeat.npz"); X = s["pos"][:, :512]
cases = {}
for r in (3.9, 4.1, 4.3):
    cases[f"D1 B-oct2 r={r}"] = ((CN >= 4) & (NT >= 2), P, C, r)
    cases[f"cubic alpha r={r}"] = (s["lab"] == 2, X, s["cell"], r)
cases["D1 B-oct2 cn_H>=3"] = ((CN >= 3) & (NT >= 2), P, C, 4.1)
cases["D1 B-oct2 cn_H>=5"] = ((CN >= 5) & (NT >= 2), P, C, 4.1)
cases["D1 B-oct2 any cn_H"] = ((NT >= 2), P, C, 4.1)
for k, (M, Xx, L, r) in cases.items():
    iv, q = zigzag(M, Xx, L, r); m = measure(iv, M.shape[0] - 1)
    ln = iv[:, 1] - iv[:, 0]; pre = iv[(iv[:, 0] < (m["tstar_at"] if m["tstar_at"] == m["tstar_at"] else 1e9))]
    print(f"{k:24s} theta*={m['theta_star']} plateau={m['plateau']} beta0={m['beta_at']} t*={m['tstar_at']} "
          f"| pre-onset bars {len(pre)}, >=10 fr: {(pre[:,1]-pre[:,0]>=10).sum()}, longest {(pre[:,1]-pre[:,0]).max() if len(pre) else 0:g}")
