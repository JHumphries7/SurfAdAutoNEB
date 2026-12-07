"""Step 7: climbing-image NEB with the MLIP, one per hop of the route. Run on a GPU node.

Surface symmetry is used to save work: a hop equivalent to an earlier one is not repeated, and a hop
that symmetry maps onto itself (start <-> end) has its saddle at the middle of the path, so it gets a
relaxation there (adatom x, y fixed) instead of an NEB. Use --no-symmetry to run every NEB.

  python 07_neb.py --slab 2            (every case of slab 2; use $SLURM_ARRAY_TASK_ID in a job array)
  python 07_neb.py --all
A map minimum that slides more than 0.5 A when relaxed freely is dropped and its two hops are joined.
Writes neb/<case>_hop<h>_{IS,TS,FS,band}.extxyz, neb/<case>_hop<h>_route.npy and neb/<case>.json.
"""
import argparse
import glob
import os

import numpy as np
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixAtoms, FixCartesian
from ase.io import read, write
from ase.mep import NEB
from ase.optimize import BFGS

from adatom import pes_tools as pt
from adatom import project
from adatom.mlip import d3_from_config, get_calc

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("cases", nargs="*", help="case ids or numbers")
ap.add_argument("--all", action="store_true")
ap.add_argument("--slab", help="run every case of one slab (name or number from --list-slabs)")
ap.add_argument("--list-slabs", action="store_true", help="print the numbered slabs and stop")
ap.add_argument("--no-symmetry", action="store_true", help="run a full NEB for every hop")
a = ap.parse_args()
if a.list_slabs:
    for i, t in enumerate(project.slab_tags(), 1):
        print(i, t)
    raise SystemExit

cfg = project.load_config()
meta = project.load_json("cases.json")["slabs"]
backend, relax = cfg["mlip"]["backend"], cfg["mlip"]["relax_substrate"]
d3 = d3_from_config(cfg)
os.makedirs("neb", exist_ok=True)

for c in project.pick_cases(a.cases, a.all, a.slab):
    cid, tag, ads = c["id"], c["slab"], c["adatom"]
    m = meta[tag]
    d = np.load(f"pes/{tag}__{ads}.npz")
    a1, a2 = d["a1"], d["a2"]
    surf = pt.PeriodicSurface(d["E_rel"], a1, a2, d["origin"])
    surf_z = pt.PeriodicSurface(d["z_ads"], a1, a2, d["origin"])
    ideal = read(f"slabs/{tag}_1x1.extxyz").repeat((*m["repeat"], 1))
    clean = read(f"pes/{tag}_clean.extxyz")
    paths = [np.load(p) for p in sorted(glob.glob(f"pes/{cid}_hop*.npy"))]
    if not paths:
        raise SystemExit(f"no route for {cid}: run 06_path.py first")

    def relaxed_state(xy, fix_xy=False):
        """Slab + adatom at xy, relaxed (adatom free, or only its height if fix_xy)."""
        at = clean.copy() + Atoms(ads, positions=[[xy[0], xy[1], surf_z(xy)[0]]])
        fixed = at.positions[:, 2] < m["zcut"] if relax else np.arange(len(at)) < len(clean)
        cons = [FixAtoms(mask=fixed)]
        if fix_xy:
            cons.append(FixCartesian(len(at) - 1, mask=(True, True, False)))
        at.set_constraint(cons)
        at.calc = get_calc(backend, d3)
        BFGS(at, logfile=None).run(fmax=0.01, steps=1000)
        return at

    def single_points(images):
        """Give every image its own stored energy and forces."""
        calc = get_calc(backend, d3)
        for im in images:
            im.calc = calc
            e, f = im.get_potential_energy(), im.get_forces(apply_constraint=False)
            im.calc = SinglePointCalculator(im, energy=e, forces=f)
        return np.array([im.get_potential_energy() for im in images])

    for old in glob.glob(f"neb/{cid}_hop*"):
        os.remove(old)

    # end points: the minima along the route, then the periodic image of the first one
    states = [relaxed_state(p[0]) for p in paths]
    shift = c["shift"][0] * a1 + c["shift"][1] * a2
    states.append(pt.translate_state(states[0], ideal, shift))

    # A map minimum that slides more than 0.5 A when relaxed freely is not a real minimum (or it is the
    # same site as its neighbour): drop it and join the two hops on either side into one.
    keep, dropped = [0], []
    for h in range(1, len(paths)):
        p = states[h].positions[-1, :2]
        if np.linalg.norm(p - paths[h][0]) > 0.5 or np.linalg.norm(p - states[keep[-1]].positions[-1, :2]) < 0.3 \
                or np.linalg.norm(p - states[-1].positions[-1, :2]) < 0.3:
            dropped.append(h)
        else:
            keep.append(h)
    E_all = [s.get_potential_energy() for s in states[:-1]]
    if dropped:
        print(f"{cid}: map minima {dropped} slid away when relaxed freely; their hops are joined")
        if min(E_all) < E_all[0] - 0.02:
            print(f"   note: a dropped minimum relaxed {E_all[0] - min(E_all):.3f} eV below the start")
        b = keep + [len(paths)]
        paths = [np.vstack([paths[b[i]]] + [paths[k][1:] for k in range(b[i] + 1, b[i + 1])])
                 for i in range(len(keep))]
        states = [states[k] for k in keep] + [states[-1]]
    for h, p in enumerate(paths):
        np.save(f"neb/{cid}_hop{h}_route.npy", p)
    E_min = [s.get_potential_energy() for s in states[:-1]]
    ops = [] if a.no_symmetry else pt.surface_ops(read(f"slabs/{tag}_1x1.extxyz"), symprec=1e-2)
    xy = [s.positions[-1, :2] for s in states]          # adatom positions of the minima

    hops = []
    for h, path in enumerate(paths):
        IS, FS = states[h], states[h + 1]
        write(f"neb/{cid}_hop{h}_IS.extxyz", IS)
        info = {"hop": h, "start_same_as": next((k for k in range(h) if pt.related(ops, a1, a2, [(xy[h], xy[k])])), None)}
        same, flipped = None, False                    # an earlier hop that symmetry maps onto this one
        for k in range(h):
            if pt.related(ops, a1, a2, [(xy[h], xy[k]), (xy[h + 1], xy[k + 1])]):
                same = k
            elif pt.related(ops, a1, a2, [(xy[h], xy[k + 1]), (xy[h + 1], xy[k])]):
                same, flipped = k, True                # same hop, run backwards
            if same is not None:
                break
        if same is not None:                           # same saddle energy, nothing to compute
            prev = hops[same]
            info.update({k: prev[k] for k in ("converged", "saddle_is_interior", "E_saddle_minus_lowest_min")},
                        forward=prev["reverse" if flipped else "forward"],
                        reverse=prev["forward" if flipped else "reverse"],
                        same_as=same, method=f"same as hop {same}" + (" (reversed)" if flipped else ""))
            hops.append(info)
            print(f"{cid} hop {h}: equivalent to hop {same} by symmetry, skipped")
            continue

        path = path.copy()
        path[0], path[-1] = xy[h], xy[h + 1]
        dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        mid = np.array([np.interp(dist[-1] / 2, dist, path[:, k]) for k in range(2)])
        top = path[int(np.argmax(surf(path)))]          # highest point of the map along the path
        symmetric = pt.related(ops, a1, a2, [(xy[h], xy[h + 1]), (xy[h + 1], xy[h])]) \
            and np.linalg.norm(top - mid) < 0.2
        if symmetric:                                   # saddle fixed by symmetry: relax there, no NEB
            images = [IS.copy(), relaxed_state(mid, fix_xy=True), FS.copy()]
            E = single_points(images)
            converged, method = True, "symmetric hop: saddle at the midpoint"
            f_xy = np.linalg.norm(images[1].get_forces(apply_constraint=False)[-1, :2])
            if f_xy > 0.1:                              # the midpoint is not a stationary point after all
                print(f"{cid} hop {h}: {f_xy:.2f} eV/A on the adatom at the midpoint, running an NEB instead")
                symmetric = False
        if not symmetric:
            length = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
            n_img = min(max(cfg["neb"]["n_images"], int(round(length / 0.25)) + 1), 17)
            images = pt.neb_images_from_path(IS, FS, path, surf_z, n_images=n_img)
            calc = get_calc(backend, d3)
            for im in images:
                im.calc = calc
            neb = NEB(images, k=1.0, climb=False, method="improvedtangent", allow_shared_calculator=True)
            opt = BFGS(neb, logfile=f"neb/{cid}_hop{h}.log")
            opt.run(fmax=0.45, steps=200)                  # plain NEB first
            neb.climb = True
            converged = bool(opt.run(fmax=cfg["neb"]["fmax"], steps=500))
            E = single_points(images)
            method = "climbing-image NEB"
        ts = int(np.argmax(E))
        for name, im in (("TS", images[ts]), ("FS", images[-1])):
            write(f"neb/{cid}_hop{h}_{name}.extxyz", im)
        write(f"neb/{cid}_hop{h}_band.extxyz", images)
        info.update({"method": method, "same_as": None, "converged": converged,
                     "saddle_is_interior": 0 < ts < len(images) - 1,
                     "E_saddle_minus_lowest_min": float(E.max() - min(E_min)),
                     "forward": float(E.max() - E[0]), "reverse": float(E.max() - E[-1])})
        hops.append(info)
        print(f"{cid} hop {h}: forward {info['forward']:.3f} eV ({method}), converged = {converged}")

    E_m = max(x["E_saddle_minus_lowest_min"] for x in hops)
    project.save_json(f"neb/{cid}.json", {"E_m_mlip": E_m, "hops": hops})
    print(f"{cid}: MLIP migration barrier E_m = {E_m:.3f} eV")

print("next: python 08_dft_inputs.py")
