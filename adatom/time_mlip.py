"""Time the MLIP on one slab (CPU or GPU) and estimate how long steps 5 and 7 will take.

  python time_mlip.py --slab 1
Run it from the project folder, in a short job on the hardware you want to compare (a few minutes).
"""
import argparse
import time

import numpy as np
from ase import Atoms
from ase.io import read

from adatom import pes_tools as pt
from adatom import project
from adatom.mlip import _device, d3_from_config, get_calc

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--slab", default="1", help="slab name or number (see 05_pes.py --list-slabs)")
a = ap.parse_args()

cfg = project.load_config()
meta = project.load_json("cases.json")["slabs"]
tags = project.slab_tags()
tag = tags[int(a.slab) - 1] if a.slab.isdigit() else a.slab
m = meta[tag]
prim = read(f"slabs/{tag}_1x1.extxyz")
slab = prim.repeat((*m["repeat"], 1))
top = slab.positions[:, 2].argmax()
at = slab + Atoms(slab[top].symbol, positions=[slab.positions[top] + [0.9, 0.5, 2.0]])

# number of map points step 5 will compute (same grid and symmetry rules)
m1, m2 = (int(2 * np.ceil(x / cfg["pes"]["grid_spacing"] / 2)) for x in prim.cell.lengths()[:2])
ops = pt.surface_ops(prim, symprec=1e-2)
n_points = m1 * m2
for g1, g2 in ((m1, m2), (6 * -(-max(m1, m2) // 6),) * 2, (12 * -(-max(m1, m2) // 12),) * 2):
    try:
        n_points = len(pt.irreducible_grid(g1, g2, ops, np.zeros(2))[0])
        break
    except ValueError:
        continue

device = _device()
t0 = time.time()
at.calc = get_calc(cfg["mlip"]["backend"], d3_from_config(cfg))
at.get_forces()
t_first = time.time() - t0
times = []
for _ in range(5):
    at.positions[-1, 2] += 0.02
    t0 = time.time()
    at.get_forces()
    times.append(time.time() - t0)
t = float(np.median(times))

steps = 100 if cfg["mlip"]["relax_substrate"] else 50    # typical BFGS steps per map point
h5 = (n_points * steps + 200) * t / 3600                  # + the clean-slab relaxation
h7 = (cfg["neb"]["n_images"] - 2) * 250 * t / 3600         # one NEB hop
print(f"slab {tag}: {len(at)} atoms, device {device}, backend {cfg['mlip']['backend']}")
print(f"first call (model loading) {t_first:.1f} s, then {t:.2f} s per force call")
print(f"step 5: {n_points} map points -> roughly {h5 / 2:.1f}-{h5 * 2:.1f} h per adatom species")
print(f"step 7: roughly {h7 / 2:.1f}-{h7 * 2:.1f} h per NEB hop (symmetric hops take minutes)")
