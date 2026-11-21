#!/usr/bin/env python3
"""MACE (A3 gen-4) energy of every frame of the plain-MD size/H-loading runs (soap.{2,3}.md.*.diff.extxyz).

Usage:  python mace_energy_eval.py EXTXYZ [EXTXYZ ...] [--model A3g4_ft_MACE_mh_stagetwo.model]
                                   [--head Default] [--device cuda] [--dtype float64] [--out .]

One forward pass per frame (no forces), as in ../03_mace_descriptors/compute_mace_descriptors.py.
Stored per run -> <out>/<stem>.mace.npz:
  energy (F,) eV;  node_energy (F, n) eV;  volume (F,) A^3;  cell (F, 3, 3);  timestep (F,)
  phase_id (F, n) the SOAP diff score from the extxyz;  species (n,)
Checkpoints every 50 frames (<stem>.mace.partial.npz) and resumes.
Needs: mace-torch 0.3.15, torch, ase -> LANTA env /project/lt200205-energy/envs/03-umlips/05-mace.
"""
import argparse
import os
import time
import warnings

import numpy as np
import torch
from ase.io import iread

warnings.filterwarnings("ignore")
from mace.calculators import MACECalculator  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("extxyz", nargs="+")
    p.add_argument("--model", default="A3g4_ft_MACE_mh_stagetwo.model")
    p.add_argument("--head", default="Default")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="float64")
    p.add_argument("--out", default=".")
    return p.parse_args()


class Mace:
    def __init__(self, path, head, device, dtype):
        if device == "cpu":
            # the model was saved on GPU; e3nn's compiled sub-modules ignore map_location unless forced
            _jit_load = torch.jit.load
            torch.jit.load = lambda f, *a, **k: _jit_load(f, map_location="cpu")
        self.calc = MACECalculator(model_paths=path, device=device, default_dtype=dtype, head=head)
        self.model = self.calc.models[0]
        self.device = device

    def __call__(self, atoms):
        """-> node energies (n,), total energy."""
        b = self.calc._atoms_to_batch(atoms).to(self.device)
        with torch.no_grad():
            out = self.model(b.to_dict(), compute_force=False, compute_stress=False, training=False)
        return out["node_energy"].detach().cpu().numpy(), float(out["energy"])


def run(path, m, outdir):
    stem = os.path.basename(path).replace(".extxyz", "")
    out = os.path.join(outdir, f"{stem}.mace.npz")
    part = os.path.join(outdir, f"{stem}.mace.partial.npz")
    if os.path.exists(out):
        print("exists, skip", out)
        return
    frames = list(iread(path, index=":", format="extxyz"))
    F, n = len(frames), len(frames[0])
    res = dict(energy=np.full(F, np.nan), node_energy=np.full((F, n), np.nan, np.float32),
               volume=np.array([a.get_volume() for a in frames]),
               cell=np.array([a.cell.array for a in frames]),
               timestep=np.array([int(a.info["timestep"]) for a in frames]),
               phase_id=np.array([a.arrays["phase_id"] for a in frames], np.float32))
    start = 0
    if os.path.exists(part):
        old = np.load(part)
        start = int(old["done"])
        res["energy"][:start], res["node_energy"][:start] = old["energy"][:start], old["node_energy"][:start]
        print(f"resuming at frame {start}")
    print(f"{stem}: {F} frames x {n} atoms", flush=True)
    t0 = time.time()
    for j in range(start, F):
        at = frames[j]
        at.wrap()
        res["node_energy"][j], res["energy"][j] = m(at)
        if (j + 1) % 50 == 0 or j == F - 1:
            np.savez(part, done=j + 1, energy=res["energy"], node_energy=res["node_energy"])
            print(f"  frame {j + 1}/{F}  E/atom {res['energy'][j] / n:.4f} eV  "
                  f"{(time.time() - t0) / (j + 1 - start):.2f} s/frame", flush=True)
    np.savez_compressed(out, species=np.array(frames[0].get_chemical_symbols()), **res)
    os.remove(part)
    print("wrote", out, flush=True)


def main():
    a = parse_args()
    m = Mace(a.model, a.head, a.device, a.dtype)
    print(f"model {os.path.basename(a.model)}  head {a.head}  {a.device} {a.dtype}")
    os.makedirs(a.out, exist_ok=True)
    for p in a.extxyz:
        run(p, m, a.out)


if __name__ == "__main__":
    main()
