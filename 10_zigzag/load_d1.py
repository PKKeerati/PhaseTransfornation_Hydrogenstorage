"""Read D1 (06_d1_check/soap.2.md.064.diff.struct.extxyz) into d1_cache.npz: Mg positions, H positions, cells,
cn_h, n_trans, SOAP phase_id per Mg per frame."""
import numpy as np, re
f = open("../06_d1_check/soap.2.md.064.diff.struct.extxyz")
P, H, C, CN, NT, PH, DH, DR = [], [], [], [], [], [], [], []
while True:
    l = f.readline()
    if not l: break
    n = int(l); h = f.readline()
    lat = np.array(re.search(r'Lattice="([^"]+)"', h).group(1).split(), float).reshape(3, 3)
    rows = [f.readline().split() for _ in range(n)]
    sp = np.array([r[0] for r in rows]); x = np.array([r[1:4] for r in rows], float)
    mg = sp == "Mg"
    P.append(x[mg]); H.append(x[~mg]); C.append(np.diag(lat))
    CN.append([int(r[7]) for r, m in zip(rows, mg) if m]); NT.append([int(r[9]) for r, m in zip(rows, mg) if m])
    DH.append([float(r[4]) for r, m in zip(rows, mg) if m]); DR.append([float(r[5]) for r, m in zip(rows, mg) if m])
    PH.append([int(float(r[6])) for r, m in zip(rows, mg) if m])
np.savez_compressed("d1_cache.npz", pos=np.array(P), hpos=np.array(H), cell=np.array(C), cn_h=np.array(CN),
                    n_trans=np.array(NT), phase=np.array(PH), d_hcp=np.array(DH), d_rut=np.array(DR))
print(np.array(P).shape)
