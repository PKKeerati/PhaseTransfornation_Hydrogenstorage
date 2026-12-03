"""Run the H0 zigzag on D1 state maps (A, B-oct, B-SOAP, C1) and on the 09 α-MgH2 labels of the 8 pressure runs.
Writes intervals/<name>.csv, summary.csv, series/<name>.npz."""
import numpy as np, os, csv
from zigzag_h0 import zigzag, measure
HERE = os.path.dirname(os.path.abspath(__file__))


def build_jobs():
    """name -> (masks, positions, cells, r_P, note); also used by dashboard/build_zigzag.py."""
    cwd = os.getcwd(); os.chdir(HERE)
    z = np.load("d1_cache.npz"); P, C, CN, NT, PH = z["pos"], z["cell"], z["cn_h"], z["n_trans"], z["phase"]
    DH, DR = z["d_hcp"], z["d_rut"]
    from scipy.ndimage import uniform_filter1d
    DHs, DRs = uniform_filter1d(DH, 5, axis=0, mode="nearest"), uniform_filter1d(DR, 5, axis=0, mode="nearest")
    cos = np.load("d1_dir.npz")["cos"]
    hyd = CN >= 4
    jobs = {  # name: (masks, positions, cells, r_P, note)
        "D1_A_hydride":      (hyd, P, C, 4.1, "cn_H >= 4"),
        "D1_A_hydride_r3.9": (hyd, P, C, 3.9, "r_P - 0.2"),
        "D1_A_hydride_r4.3": (hyd, P, C, 4.3, "r_P + 0.2"),
        "D1_B_oct2":         (hyd & (NT >= 2), P, C, 4.1, "cn_H >= 4 and >= 2 H-Mg-H angles >= 160 (proposal)"),
        "D1_B_oct3":         (hyd & (NT >= 3), P, C, 4.1, "cn_H >= 4 and 3 trans pairs (full octahedron)"),
        "D1_B_soap_raw":     (hyd & (DR < 600) & (DR < DH), P, C, 4.1, "cn_H >= 4 and SOAP d_rut < 600, per frame (proposal, no averaging)"),
        "D1_B_soap_w5":      (hyd & (DRs < 600) & (DRs < DHs), P, C, 4.1, "same with the pipeline's 5-frame moving average"),
        "D1_soap_rut_only":  ((DRs < 600) & (DRs < DHs), P, C, 4.1, "SOAP 'rutile' alone, 5-frame average (01 pipeline)"),
    }
    for th in (20, 25, 30):
        jobs[f"D1_C1_{th}deg"] = (hyd & (np.nan_to_num(cos) > np.cos(np.radians(th))), P, C, 3.25,
                                  f"hydride, chain director within {th} deg of final n*")
    for th in (25, 30):
        jobs[f"D1_C1_{th}deg_r4.1"] = (hyd & (np.nan_to_num(cos) > np.cos(np.radians(th))), P, C, 4.1,
                                       f"hydride, chain director within {th} deg of final n*, r_P 4.1")
    for stem in ["a-h064-P1_repeat", "a-h064-P1_laamps", "a-h064-P100", "a-h064-P10000",
                 "d-h064-P1_repeat", "d-h064-P1_laamps", "d-h064-P100", "d-h064-P10000"]:
        s = np.load(f"../09_soap_phase/{stem}.npz"); nMg = int(s["nMg"])
        jobs[f"R_{stem}_alpha"] = (s["lab"] == 2, s["pos"][:, :nMg], s["cell"], 4.1, "SOAP alpha-MgH2, 700 K")
        if stem.endswith("repeat") or stem.endswith("laamps"):
            jobs[f"R_{stem}_cryst"] = (s["lab"] == 0, s["pos"][:, :nMg], s["cell"], 4.1, "SOAP crystalline Mg, 700 K")
    os.chdir(cwd)
    return jobs


def main():
    os.makedirs("intervals", exist_ok=True); os.makedirs("series", exist_ok=True)
    jobs = build_jobs()
    rows = []
    for name, (M, X, L, r, note) in jobs.items():
        iv, q = zigzag(M, X, L, r); T = M.shape[0] - 1; m = measure(iv, T)
        np.savetxt(f"intervals/{name}.csv", iv, delimiter=",", header="birth,death,max_size,size_at_birth", fmt="%.1f")
        np.savez_compressed(f"series/{name}.npz", theta=m["theta"], count=m["count"], tstar=m["tstar"], **q)
        L10 = iv[(iv[:, 1] - iv[:, 0]) >= 10]
        top = iv[np.argsort(-(iv[:, 1] - iv[:, 0]))[:3]]
        rows.append([name, note, r, T, len(iv), m["theta_star"], m["plateau"], m["beta_at"], m["tstar_at"], m["t_inf"],
                     int(np.argmax(q["Nmax"] >= 10)) if (q["Nmax"] >= 10).any() else "",
                     "; ".join(f"[{b:g},{d:g}] max {s:.0f}" for b, d, s, _ in top)])
        print(rows[-1])
    with open("summary.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["name", "state_map", "r_P", "T", "n_intervals", "theta_star", "plateau", "beta0_plateau",
                                       "tstar", "t_inf", "first_Nmax_ge_10", "three_longest"]); w.writerows(rows)


if __name__ == "__main__":
    os.chdir(HERE)
    main()
