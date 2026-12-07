"""Look at what the surface does at each energy-map point (needs 05_pes.py --save-structures).

For every saved point it compares the slab with the relaxed clean slab and sorts the point into:
  ok       no surface atom moved more than --tol (default 0.5 A)
  local    a few atoms moved: the adatom pushed, pulled or bonded to its neighbours
  sliding  the whole top plane shifted together, sideways (an artefact of holding the adatom's x, y)
and writes, in pes/inspect/:
  <slab>__<adatom>_overview.png   where on the surface each kind of point is, and how far atoms moved
  <slab>__<adatom>_point<k>.png   top and side views of the worst points, with displacement arrows
  <slab>__<adatom>_points.txt     the numbers for every point

  python inspect_pes.py 001_t1_C__Mo__a2        (case id or number, as for step 5)
  python inspect_pes.py --all --worst 6
"""
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ase.data import covalent_radii
from ase.data.colors import jmol_colors
from ase.geometry import find_mic
from ase.io import read

from adatom import pes_tools as pt
from adatom import project

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("cases", nargs="*", help="case ids or numbers")
ap.add_argument("--all", action="store_true")
ap.add_argument("--slab", help="every case of one slab (name or number)")
ap.add_argument("--tol", type=float, default=0.5, help="displacement counted as moved, Angstrom")
ap.add_argument("--worst", type=int, default=4, help="how many points to draw in detail")
a = ap.parse_args()

KIND_COL = {"ok": "#cfd8dc", "local": "#ff9800", "sliding": "#d81b60"}


def classify(frame, clean, top):
    """Displacements of the substrate relative to the clean slab, and the kind of point."""
    d, _ = find_mic(frame.positions[:len(clean)] - clean.positions, clean.cell, pbc=[True, True, False])
    mag = np.linalg.norm(d, axis=1)
    dxy = d[top, :2]
    mean_xy = dxy.mean(axis=0)
    # sliding: the top plane moved sideways as a block (shift large and nearly the same for every atom)
    uniform = np.linalg.norm(mean_xy) / max(np.linalg.norm(dxy, axis=1).mean(), 1e-9)
    if np.linalg.norm(mean_xy) > 0.6 * a.tol and uniform > 0.8:
        kind = "sliding"
    elif mag.max() > a.tol:
        kind = "local"
    else:
        kind = "ok"
    return d, mag, float(np.linalg.norm(mean_xy)), kind


def draw_atoms(ax, pos, numbers, scale=1.0, alpha=1.0, zorder=1, edge="k"):
    for p, z in zip(pos, numbers):
        ax.add_patch(plt.Circle(p, 0.55 * covalent_radii[z] * scale, fc=jmol_colors[z], ec=edge, lw=0.4,
                                alpha=alpha, zorder=zorder))


seen = set()
for c in project.pick_cases(a.cases, a.all, a.slab):
    tag, ads = c["slab"], c["adatom"]
    if (tag, ads) in seen:
        continue
    seen.add((tag, ads))
    stem = f"{tag}__{ads}"
    pts_file, clean_file = f"pes/{stem}_points.extxyz", f"pes/{tag}_clean.extxyz"
    if not os.path.exists(pts_file):
        print(f"{stem}: no saved points (re-run 05_pes.py for this case with --save-structures), skipping")
        continue
    frames = read(pts_file, ":")
    clean = read(clean_file)
    planes = pt.layers_by_z(clean, 0.3)
    top = planes[-1]
    os.makedirs("pes/inspect", exist_ok=True)

    rows = []
    for k, fr in enumerate(frames):
        d, mag, shift, kind = classify(fr, clean, top)
        rows.append(dict(k=k, i=fr.info.get("i"), j=fr.info.get("j"), E=fr.info.get("E"),
                         flag=fr.info.get("flag"), xy=fr.positions[-1, :2], max_disp=float(mag.max()),
                         top_shift=shift, kind=kind, d=d, mag=mag))
    E0 = min(r["E"] for r in rows)
    counts = {kk: sum(r["kind"] == kk for r in rows) for kk in KIND_COL}

    with open(f"pes/inspect/{stem}_points.txt", "w") as f:
        f.write("# k  i  j  E-Emin(eV)  flag  max_disp(A)  top_plane_shift(A)  kind\n")
        for r in rows:
            f.write(f"{r['k']:4d} {r['i']:3d} {r['j']:3d} {r['E'] - E0:9.3f} {r['flag']:3d} "
                    f"{r['max_disp']:8.2f} {r['top_shift']:8.2f}  {r['kind']}\n")

    # ---- overview: where each kind of point is, and how far atoms moved
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    xy = np.array([r["xy"] for r in rows])
    topxy = clean.positions[top, :2]
    for axx in ax:
        axx.scatter(topxy[:, 0], topxy[:, 1], s=60, c=[jmol_colors[z] for z in clean.numbers[top]],
                    edgecolors="k", linewidths=0.4, zorder=1)
        axx.set_aspect("equal")
        axx.set_xlabel("x (A)")
        axx.set_ylabel("y (A)")
    for kind, col in KIND_COL.items():
        sel = [r["kind"] == kind for r in rows]
        if any(sel):
            ax[0].scatter(xy[sel, 0], xy[sel, 1], s=28, c=col, edgecolors="k", linewidths=0.3, zorder=2,
                          label=f"{kind} ({sum(sel)})")
    ax[0].legend(loc="upper right", fontsize=8)
    ax[0].set_title("adatom position at each computed point")
    sc = ax[1].scatter(xy[:, 0], xy[:, 1], s=28, c=[r["max_disp"] for r in rows], cmap="magma_r",
                       edgecolors="k", linewidths=0.3, zorder=2)
    fig.colorbar(sc, ax=ax[1], label="largest substrate displacement (A)")
    ax[1].set_title("how far the surface moved")
    fig.suptitle(f"{ads} on {tag}: {counts['ok']} ok, {counts['local']} local, {counts['sliding']} sliding")
    fig.tight_layout()
    fig.savefig(f"pes/inspect/{stem}_overview.png", dpi=130)
    plt.close(fig)

    # ---- detail: top and side views of the worst points
    for r in sorted(rows, key=lambda r: -r["max_disp"])[:a.worst]:
        fr = frames[r["k"]]
        n = len(clean)
        moved = clean.positions + r["d"]
        fig, ax = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": [1, 1.25]})
        # top view: the top two planes, clean (faded) and relaxed, arrows = displacement x 3
        upper = np.concatenate(planes[-2:]) if len(planes) > 1 else top
        draw_atoms(ax[0], clean.positions[upper, :2], clean.numbers[upper], alpha=0.25, zorder=1, edge="none")
        draw_atoms(ax[0], moved[upper, :2], clean.numbers[upper], zorder=2)
        big = upper[r["mag"][upper] > 0.1]
        ax[0].quiver(clean.positions[big, 0], clean.positions[big, 1], 3 * r["d"][big, 0], 3 * r["d"][big, 1],
                     angles="xy", scale_units="xy", scale=1, color="#d81b60", width=0.006, zorder=4)
        draw_atoms(ax[0], fr.positions[-1:, :2], fr.numbers[-1:], zorder=5, edge="#d81b60")
        ax[0].set_title("top view, top two planes (arrows = displacement x 3)")
        # side view along y: every atom, clean faded and relaxed, adatom outlined
        draw_atoms(ax[1], clean.positions[:, [0, 2]], clean.numbers, alpha=0.25, zorder=1, edge="none")
        draw_atoms(ax[1], moved[:, [0, 2]], clean.numbers, zorder=2)
        draw_atoms(ax[1], fr.positions[-1:, [0, 2]], fr.numbers[-1:], zorder=5, edge="#d81b60")
        ax[1].set_title("side view (looking along y)")
        for axx, cols in ((ax[0], [0, 1]), (ax[1], [0, 2])):
            p = np.vstack([fr.positions[:, cols], clean.positions[:, cols]])
            axx.set_xlim(p[:, 0].min() - 1.5, p[:, 0].max() + 1.5)
            axx.set_ylim(p[:, 1].min() - 1.5, p[:, 1].max() + 1.5)
            axx.set_aspect("equal")
            axx.set_xlabel("x (A)")
            axx.set_ylabel("y (A)" if cols[1] == 1 else "z (A)")
        fig.suptitle(f"{ads} on {tag}, point {r['k']} (grid {r['i']},{r['j']}): E - Emin = {r['E'] - E0:.2f} eV, "
                     f"largest displacement {r['max_disp']:.2f} A, top-plane shift {r['top_shift']:.2f} A "
                     f"-> {r['kind']}")
        fig.tight_layout()
        fig.savefig(f"pes/inspect/{stem}_point{r['k']}.png", dpi=130)
        plt.close(fig)

    print(f"{stem}: {len(rows)} points -> {counts['ok']} ok, {counts['local']} local, "
          f"{counts['sliding']} sliding; pictures in pes/inspect/")
