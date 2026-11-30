#!/usr/bin/env python3
"""Survey the thinned MC-MD / MD trajectories in Hydrogen_Storage-/08_lanta_shared: per file, frames, atoms, Mg, H at the
first and last frame, max H, volume first/last. -> survey.csv.  Usage: python survey.py [MIRROR]"""
import csv, gzip, os, re, sys
import numpy as np
M = sys.argv[1] if len(sys.argv) > 1 else "/mnt/c/Users/Keerati/Documents/GitHub/Hydrogen_Storage-/08_lanta_shared"
rows = []
for root, _, files in os.walk(M):
    for fn in files:
        if not fn.endswith(".thin.extxyz.gz") or "09-melting" in root:
            continue
        p = os.path.join(root, fn)
        try:
            lines = gzip.open(p, "rt").read().splitlines()
        except Exception as e:          # partial download
            print("skip", p, e); continue
        i, fr = 0, []
        while i < len(lines):
            n = int(lines[i]); h = lines[i + 1]
            sp = [l.split(None, 1)[0] for l in lines[i + 2:i + 2 + n]]
            L = np.array(re.search(r'Lattice="([^"]+)"', h).group(1).split(), float).reshape(3, 3)
            e = re.search(r"energy=(\S+)", h)
            fr.append((sp.count("Mg"), sp.count("H"), abs(np.linalg.det(L)), float(e.group(1)) if e else np.nan))
            i += n + 2
        a = np.array(fr)
        rows.append([os.path.relpath(p, M), len(fr), int(a[0, 0] + a[0, 1]), int(a[0, 0]), int(a[0, 1]), int(a[-1, 1]),
                     int(a[:, 1].max()), round(a[0, 2], 1), round(a[-1, 2], 1)])
rows.sort()
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "survey.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["file", "frames", "n0", "nMg", "H0", "H_end", "H_max", "V0", "V_end"]); w.writerows(rows)
print(len(rows), "files")
