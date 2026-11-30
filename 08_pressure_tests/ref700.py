"""700 K references (09_manuscript_rk/22-md-only, last 10 ps, NPT 1 bar): mean +- sd of the 07 labels over every 10th frame."""
import glob, os, sys
import numpy as np
from ase.io import read
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "07_shared_runs"))
from analyse_structure import analyse
D = "/mnt/c/Users/Keerati/Documents/GitHub/Hydrogen_Storage-/09_manuscript_rk/22-md-only/results/2-attempt/01-rdf/processed_data/last10ps"
print("ref,nMg,hyd,oct,cryst,hcp,fcc,cn_mean")
for f in sorted(glob.glob(D + "/*.traj")):
    R = [analyse(a) for a in read(f, "::10")]
    k = ["hyd", "oct", "cryst", "hcp", "fcc", "cn_mean"]
    m = {c: np.mean([r[c] for r in R]) for c in k}; s = {c: np.std([r[c] for r in R]) for c in k}
    print(os.path.basename(f).split("-0700K")[0], R[0]["nMg"], *[f"{m[c]:.3f}±{s[c]:.3f}" for c in k], sep=",")
