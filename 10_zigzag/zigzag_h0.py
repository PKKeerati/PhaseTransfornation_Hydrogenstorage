"""H0 zigzag lineages of phase-labelled Mg complexes (Nalinpat's proposal, Nov 2026, §6–7, steps 4–7).

K_t   = Mg atoms with label P at frame t, edges Mg–Mg with minimum-image distance < r_P in the cell of frame t.
U_t   = K_t ∪ K_t+1 (vertex = atom index; edges of both frames, each with its own cell).
Zigzag K_0 → U_0 ← K_1 → U_1 ← ... ← K_T, H0 by incremental union-find with lineage tracking (proposal §7.6 step 2:
"sufficient for H0 ... cross-check"). Dionysus 2 did not build here (needs Boost), so this is NOT yet cross-checked
against the general zigzag algorithm.

Rules (positions: integer = K_t, half-integer = U_t):
  K_t → U_t   several K_t components in one U component: the oldest (smallest birth; tie: larger) survives, the
              others end at t (elder rule, proposal §6.3 death (b)). A U component with no K_t part is born at t+½.
  U_t ← K_t+1 a U component with no K_t+1 part ends at t+½ (dissolved, death (a)). A U component that splits into
              several K_t+1 components: the piece sharing most atoms with the lineage's previous atoms continues;
              the others are born at t+1.
Length = d − b in frames. Intervals still alive at T get d = T.

Measure (Def. 6.7): t*(ϑ) = min{b_k : d_k − b_k ≥ ϑ}, β0^ϑ = #{k : d_k − b_k ≥ ϑ}, t∞ = min{b_k : d_k = T}.
Plateau rule (§7.7): ϑ* = left end of the longest run of ϑ on which β0^ϑ is constant and > 0; it must span
>= 10 % of T, else no onset is reported.
"""
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def edges(pos, L, r):
    """Pairs (i, j), i < j, of rows of pos (orthorhombic cell L) closer than r."""
    if len(pos) < 2:
        return np.zeros((0, 2), int)
    p = np.mod(pos, L)
    p = np.where(p >= L, 0.0, p)
    return cKDTree(p, boxsize=L).query_pairs(r, output_type="ndarray")


def components(n, idx, pairs_local):
    """Component id (−1 outside) over n atoms; idx = atom indices of the vertices, pairs in local numbering."""
    lab = -np.ones(n, int)
    m = len(idx)
    if m == 0:
        return lab, 0
    if len(pairs_local):
        a = coo_matrix((np.ones(len(pairs_local)), (pairs_local[:, 0], pairs_local[:, 1])), shape=(m, m))
    else:
        a = coo_matrix((m, m))
    nc, c = connected_components(a, directed=False)
    lab[idx] = c
    return lab, nc


def frame_graph(mask, pos, L, r):
    idx = np.flatnonzero(mask)
    pl = edges(pos[idx], L, r)
    glob = idx[pl] if len(pl) else np.zeros((0, 2), int)
    return idx, glob


def zigzag(masks, positions, cells, r, track=False):
    """masks (F, n) bool, positions (F, n, 3), cells (F, 3). Returns intervals and per-frame quantities.
    track=True adds q["owner"] (F, n) int32: index of the interval each atom belongs to at each frame (-1 = not in P)."""
    F, n = masks.shape
    G = [frame_graph(masks[t], positions[t], cells[t], r) for t in range(F)]
    Kc = []
    for t in range(F):
        idx, ge = G[t]
        loc = -np.ones(n, int); loc[idx] = np.arange(len(idx))
        Kc.append(components(n, idx, loc[ge] if len(ge) else ge)[0])

    lin = []                                   # [birth, death, maxsize, size_at_birth]
    def new(b, s):
        lin.append([b, None, s, s]); return len(lin) - 1

    # frame 0
    cur = {}                                   # component id at K_t -> lineage
    prev_atoms = {}                            # lineage -> set of atoms in its K_t component
    owner = -np.ones((F, n), np.int32) if track else None
    for c in np.unique(Kc[0][Kc[0] >= 0]):
        at = np.flatnonzero(Kc[0] == c)
        k = new(0.0, len(at)); cur[c] = k; prev_atoms[k] = set(at)
        if track: owner[0, at] = k

    for t in range(F - 1):
        # union complex
        idx = np.flatnonzero(masks[t] | masks[t + 1])
        loc = -np.ones(n, int); loc[idx] = np.arange(len(idx))
        ge = np.vstack([G[t][1], G[t + 1][1]])
        Uc, _ = components(n, idx, loc[ge] if len(ge) else ge)
        # K_t -> U_t
        u_lin = {}
        for u in np.unique(Uc[idx]):
            ks = [c for c in np.unique(Kc[t][(Uc == u) & (Kc[t] >= 0)])]
            if not ks:
                u_lin[u] = new(t + 0.5, int(((Uc == u) & masks[t + 1]).sum()))
                prev_atoms[u_lin[u]] = set(np.flatnonzero((Uc == u) & masks[t + 1]))
                continue
            ls = sorted((cur[c] for c in ks), key=lambda k: (lin[k][0], -len(prev_atoms[k])))
            u_lin[u] = ls[0]
            for k in ls[1:]:
                lin[k][1] = float(t)           # merged into an elder lineage
        # U_t <- K_t+1
        nxt, nxt_atoms = {}, {}
        for u, k in u_lin.items():
            cs = [c for c in np.unique(Kc[t + 1][(Uc == u) & (Kc[t + 1] >= 0)])]
            if not cs:
                lin[k][1] = t + 0.5            # dissolved
                continue
            pa = prev_atoms.get(k, set())
            sets = {c: set(np.flatnonzero(Kc[t + 1] == c)) for c in cs}
            keep = max(cs, key=lambda c: (len(sets[c] & pa), len(sets[c])))
            for c in cs:
                kk = k if c == keep else new(float(t + 1), len(sets[c]))
                nxt[c] = kk; nxt_atoms[kk] = sets[c]
                lin[kk][2] = max(lin[kk][2], len(sets[c]))
        cur, prev_atoms = nxt, nxt_atoms
        if track:
            for c, k in cur.items():
                owner[t + 1, Kc[t + 1] == c] = k
    T = float(F - 1)
    for k in cur.values():
        lin[k][1] = T
    iv = np.array([[b, d, m, s0] for b, d, m, s0 in lin], float).reshape(-1, 4)

    fP = masks.mean(1)
    Nmax = np.array([np.bincount(c[c >= 0]).max() if (c >= 0).any() else 0 for c in Kc])
    b0 = np.array([len(np.unique(c[c >= 0])) for c in Kc])
    q = dict(fP=fP, Nmax=Nmax, beta0=b0)
    if track:
        q["owner"] = owner
    return iv, q


def measure(iv, T):
    """β0^ϑ and t*(ϑ) on ϑ = 0..T (frames), plateau ϑ*, t*(ϑ*), t∞."""
    length = iv[:, 1] - iv[:, 0]
    th = np.arange(0, int(T) + 1)
    cnt = np.array([(length >= x).sum() for x in th])
    tst = np.array([iv[length >= x, 0].min() if (length >= x).any() else np.nan for x in th])
    best, run_start, s = (0, 0), 0, 0
    for i in range(1, len(th) + 1):
        if i == len(th) or cnt[i] != cnt[s]:
            if cnt[s] > 0 and i - s > best[1] - best[0]:
                best = (s, i)
            s = i
    if best[1] - best[0] < 0.1 * T:            # §7.7: a plateau must span >= 10 % of T, otherwise no onset
        best = (0, 0)
    th_star = int(th[best[0]]) if best[1] > best[0] else None
    alive = iv[iv[:, 1] == T]
    t_inf = float(alive[:, 0].min()) if len(alive) else np.nan
    return dict(theta=th, count=cnt, tstar=tst, theta_star=th_star,
                plateau=(int(th[best[0]]), int(th[best[1] - 1])) if th_star is not None else None,
                tstar_at=float(tst[th_star]) if th_star is not None else np.nan,
                beta_at=int(cnt[th_star]) if th_star is not None else 0, t_inf=t_inf)
