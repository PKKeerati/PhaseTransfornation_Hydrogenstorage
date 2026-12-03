"""(θ0, r_P) stability map of t*(ϑ*) for state map (C1) on D1 (proposal §7.4 (ii), §7.8g). Writes stability_c1.csv."""
import numpy as np, csv
from zigzag_h0 import zigzag, measure
z = np.load("d1_cache.npz"); P, C, CN = z["pos"], z["cell"], z["cn_h"]
cos = np.nan_to_num(np.load("d1_dir.npz")["cos"])
TH, R = [15, 20, 25, 30, 35, 40], [3.25, 3.45, 3.6, 3.8, 4.1, 4.3]
with open("stability_c1.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["theta0_deg", "r_P", "tstar", "theta_star", "plateau_lo", "plateau_hi", "beta0", "n_intervals"])
    for th in TH:
        for r in R:
            iv, q = zigzag((CN >= 4) & (cos > np.cos(np.radians(th))), P, C, r); m = measure(iv, 671)
            pl = m["plateau"] or ("", "")
            w.writerow([th, r, m["tstar_at"], m["theta_star"], pl[0], pl[1], m["beta_at"], len(iv)]); print(th, r, m["tstar_at"], m["plateau"])
