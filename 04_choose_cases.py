"""Step 4: choose facets, terminations, adatom species and migration directions.
Builds the slabs and writes the clean-slab QE relax inputs.

  python 04_choose_cases.py                      (interactive)
  python 04_choose_cases.py --list               (only show the options)
  python 04_choose_cases.py --facet 0 1 0 --terminations 1,3 --species Mo,C --directions all
  python 04_choose_cases.py --facet 1 1 1 --primitive --repeat 3 3   (a true 3x3 fcc(111) cell)
  python 04_choose_cases.py --transport a --terminations all --species all

--transport a|b|c is the shortcut for a transport (wire) axis along a conventional lattice vector, as in
Tyner et al.: it takes the two facets that contain that axis (for a: (0 1 0) and (0 0 1)) and, on each, the
in-plane direction along it. --facet and --directions still work and override those choices.

Facets are always given in the indices of the conventional cell (the one in config.yaml). By default the
slab's 1x1 cell is built from the conventional cell, so for fcc (111) it is already 2x2 in the usual
surface-science sense, and for fcc (100) it is c(2x2). --primitive builds from the primitive cell instead,
so 1x1 means one atom per plane for an fcc metal and --repeat N N gives the usual NxN cell.
"""
import argparse
import os
import sys

import numpy as np
from ase.io import read, write
from pymatgen.core import Structure
from pymatgen.core.surface import get_symmetrically_distinct_miller_indices

from adatom import project, qe, slabs

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--facet", type=int, nargs=3, action="append", metavar=("H", "K", "L"), help="repeat for more facets")
ap.add_argument("--max-index", type=int, default=1, help="largest Miller index in the facet list")
ap.add_argument("--terminations", help="e.g. 1,3 or all (numbers from the printed list)")
ap.add_argument("--species", help="e.g. Mo,C or all")
ap.add_argument("--directions", help="a1, a2 or all")
ap.add_argument("--transport", choices=["a", "b", "c"],
                help="wire axis: the two facets containing it, migration along it")
ap.add_argument("--planes", type=int, help="number of atomic planes in the slab")
ap.add_argument("--thickness", type=float, help="minimum slab thickness, Angstrom")
ap.add_argument("--repeat", type=int, nargs=2, metavar=("N1", "N2"), help="in-plane supercell")
ap.add_argument("--primitive", action="store_true", help="build slabs from the primitive cell (smallest surface cell)")
ap.add_argument("--list", action="store_true", help="show the options and stop")
ap.add_argument("--unrelaxed", action="store_true", help="build slabs from the unrelaxed cell (skip steps 2-3)")
a = ap.parse_args()

cfg = project.load_config()
if cfg["relax_bulk"] and not cfg.get("relaxed") and not a.unrelaxed:
    sys.exit("The host cell has not been relaxed yet: run steps 2-3 first (03_chempots.py saves the relaxed cell),\n"
             "or use --unrelaxed to build slabs from the unrelaxed cell.")
print(f"building slabs from {cfg['structure']}")
sl = cfg["slab"]
bulk = read(cfg["structure"])
elements = sorted(set(bulk.get_chemical_symbols()))

# --primitive: build from the primitive cell. M maps conventional to primitive (rows: primitive vectors in
# conventional ones), so Miller indices go h' = M h and directions go u = M^T u'.
build, M = bulk, np.eye(3)
if a.primitive:
    from pymatgen.io.ase import AseAtomsAdaptor
    build = AseAtomsAdaptor.get_atoms(AseAtomsAdaptor.get_structure(bulk).get_primitive_structure())
    M = build.cell[:] @ np.linalg.inv(bulk.cell[:])
    if not np.allclose(M * 6, np.round(M * 6), atol=1e-4):
        sys.exit("could not relate the primitive cell to the conventional one")
    print(f"building from the primitive cell ({len(build)} atoms instead of {len(bulk)})")


def integers(v):
    """Smallest integer vector along v."""
    v = np.asarray(v, float)
    for m in range(1, 25):
        w = v * m
        if np.allclose(w, np.round(w), atol=1e-4):
            w = np.round(w).astype(int)
            return tuple(int(x) for x in w // np.gcd.reduce(np.abs(w[w != 0])))
    sys.exit(f"could not convert {v} to integers")
n_planes = a.planes or sl["n_planes"]
thickness = a.thickness or sl["min_thickness"]

AXES = {"a": (1, 0, 0), "b": (0, 1, 0), "c": (0, 0, 1)}


def along(uvw, axis):
    """True if the direction label '[u v w]' is parallel to the axis vector."""
    if uvw == "[?]":
        return False
    return not np.any(np.cross(np.array(uvw.strip("[]").split(), float), axis))


# 1) facets
if a.facet:
    facets = [tuple(f) for f in a.facet]
elif a.transport:                          # the two principal planes that contain the axis
    facets = [AXES[x] for x in "abc" if x != a.transport]
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    ax = np.array(AXES[a.transport])
    h1, h2 = (np.array(f) for f in facets)
    for op in SpacegroupAnalyzer(Structure.from_file(cfg["structure"])).get_symmetry_operations():
        R = op.rotation_matrix                 # fractional coordinates
        g = np.linalg.inv(R).T @ h1            # how Miller indices transform
        if np.allclose(np.abs(R @ ax), ax) and (np.allclose(g, h2) or np.allclose(g, -h2)):
            print(f"({' '.join(map(str, h2))}) is equivalent to ({' '.join(map(str, h1))}) by symmetry: only the first is built")
            facets = facets[:1]
            break
    print(f"transport along {a.transport}: facets " + ", ".join(f"({h} {k} {l})" for h, k, l in facets))
else:
    options = get_symmetrically_distinct_miller_indices(Structure.from_file(cfg["structure"]), a.max_index)
    labels = ["(%d %d %d)" % tuple(f) for f in options]
    if a.list:
        facets = options
    else:
        facets = [options[i] for i in project.choose("Facets (symmetry-distinct, conventional cell):", labels)]

data = project.load_json("cases.json", default={"slabs": {}, "cases": []})
known = {c["id"] for c in data["cases"]}
species = None

for hkl in facets:
    name = slabs.hkl_name(hkl) + ("p" if a.primitive else "")
    hkl_b = integers(M @ np.array(hkl)) if a.primitive else tuple(hkl)
    try:
        terms = slabs.terminations(build, hkl_b, n_planes, thickness, sl["vacuum"], sl["plane_tol"])
    except ValueError as err:
        print(f"\nFacet ({hkl[0]} {hkl[1]} {hkl[2]}): skipped, {err}")
        if a.list:
            continue
        sys.exit(1)
    best = max(t["bonds_kept"] for t in terms)
    labels = [f"top: {t['top']:6s} on {t['below']:6s} gap {t['gap']:.2f} A | bonds kept: {t['bonds']:18s}"
              f"| {t['n_planes']} planes, {t['thickness']:.1f} A"
              + ("   <- fewest broken bonds" if t["bonds_kept"] == best else "") for t in terms]
    dirs = slabs.inplane_directions(build, hkl_b, terms[0]["prim"])
    if a.primitive:                       # directions in the conventional cell's indices
        for d in dirs:
            if d["uvw"] != "[?]":
                u = integers(M.T @ np.array(d["uvw"].strip("[]").split(), float))
                d["uvw"] = "[" + " ".join(map(str, u)) + "]"
    dir_labels = [f"{d['name']} = {d['uvw']}, {d['length']:.3f} A" for d in dirs]
    wire = None
    if a.transport:
        wire = [i for i, d in enumerate(dirs) if along(d["uvw"], AXES[a.transport])]
        if wire:
            dir_labels[wire[0]] += f"   <- along the transport axis {a.transport}"
        elif not a.directions and not a.list:
            sys.exit(f"({hkl[0]} {hkl[1]} {hkl[2]}) has no in-plane lattice vector along {a.transport}: "
                     "pick one with --directions (see --list)")

    if a.list:
        print(f"\nFacet ({hkl[0]} {hkl[1]} {hkl[2]})")
        for title, items in (("terminations", labels), ("adatom species", elements), ("directions", dir_labels)):
            print(f"  {title}:")
            for i, item in enumerate(items, 1):
                print(f"    [{i}] {item}")
        continue

    t_idx = project.choose(f"Terminations of ({hkl[0]} {hkl[1]} {hkl[2]}):", labels, a.terminations)
    if species is None:
        if a.species and a.species != "all" and not a.species[0].isdigit():
            species = [s.strip() for s in a.species.split(",")]
        else:
            species = [elements[i] for i in project.choose("Adatom species:", elements, a.species)]
    preset = a.directions.replace("a", "") if a.directions and a.directions != "all" else a.directions
    if preset is None and wire:
        preset = str(wire[0] + 1)
    d_idx = project.choose("Migration directions (in-plane lattice vectors):", dir_labels, preset)

    for ti in t_idx:
        t = terms[ti]
        tag = f"{name}_t{ti + 1}_{t['top']}"
        prim = t["prim"]
        rep = a.repeat or sl["repeat"] or slabs.auto_repeat(prim, sl["min_width"])
        slab = prim.repeat((rep[0], rep[1], 1))
        slab, zcut, n_fixed = slabs.fix_bottom(slab, sl["plane_tol"])
        emaxpos = slabs.vacuum_middle(slab)
        kpts = slabs.kpts_from_spacing(slab, cfg["qe"]["kspacing"], periodic=(True, True, False))
        slab.set_constraint()
        os.makedirs("slabs", exist_ok=True)
        write(f"slabs/{tag}_1x1.extxyz", prim)
        write(f"slabs/{tag}.extxyz", slab)
        qe.write_slab(f"dft/{tag}/{tag}_clean_relax.pwi", slab, cfg, kpts, zcut, emaxpos)
        data["slabs"][tag] = {"hkl": list(hkl), "termination": labels[ti].split("   <-")[0], "top": t["top"],
                              "repeat": list(rep), "n_planes": t["n_planes"], "n_fixed_planes": n_fixed,
                              "natoms": len(slab), "zcut": zcut, "emaxpos": emaxpos, "kpts": list(kpts)}
        print(f"\nslab {tag}: {len(slab)} atoms, {rep[0]}x{rep[1]} cell, {t['n_planes']} planes ({n_fixed} fixed), "
              f"k = {'x'.join(map(str, kpts))}\n  wrote slabs/{tag}.extxyz and dft/{tag}/{tag}_clean_relax.pwi")
        for sp in species:
            for di in d_idx:
                cid = f"{tag}__{sp}__{dirs[di]['name']}"
                if cid not in known:
                    known.add(cid)
                    data["cases"].append({"id": cid, "slab": tag, "adatom": sp, "direction": dirs[di]["name"],
                                          "uvw": dirs[di]["uvw"], "shift": [1, 0] if di == 0 else [0, 1]})

if not a.list:
    project.save_json("cases.json", data)
    print("\nCases:")
    for i, c in enumerate(data["cases"], 1):
        print(f"  [{i}] {c['id']}   ({c['adatom']} adatom along {c['uvw']})")
    print("\nRun each dft/<slab>/<slab>_clean_relax.pwi with pw.x (output: same name with .pwo).")
    print("next: python 05_pes.py   (on a GPU node)")
