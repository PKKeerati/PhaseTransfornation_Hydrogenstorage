"""Proposal §7.8a: planted nucleus on a simple-cubic lattice (8x8x8, a = 3.2 Å, r_P = 4.1 Å -> 6 neighbours... and
face diagonals 4.53 excluded). Noise: each atom flips to P with probability p per frame (isolated flips).
A nucleus starts at frame t0 = 100 at the box centre and its radius grows 0.05 a/frame. Check t*(ϑ*) ≈ t0."""
import numpy as np
from zigzag_h0 import zigzag, measure
rng = np.random.default_rng(1)
a, n1, F, t0 = 3.2, 8, 300, 100
g = np.stack(np.meshgrid(*[np.arange(n1)] * 3, indexing="ij"), -1).reshape(-1, 3) * a
L = np.full(3, n1 * a); c = L / 2
d = np.linalg.norm(g - c, axis=1)
for p in (0.0, 0.02, 0.05, 0.10):
    M = rng.random((F, len(g))) < p
    for t in range(t0, F):
        M[t] |= d <= 0.6 * a + 0.05 * a * (t - t0)
    iv, q = zigzag(M, np.repeat(g[None], F, 0), np.repeat(L[None], F, 0), 4.1)
    m = measure(iv, F - 1)
    print(f"p={p:.2f}: {len(iv)} intervals, theta*={m['theta_star']} plateau={m['plateau']} beta0={m['beta_at']} "
          f"t*={m['tstar_at']} t_inf={m['t_inf']}  first Nmax>=10: {np.argmax(q['Nmax']>=10)}")
