"""Check the step-7 results before making DFT inputs (step 8).

For every case it reads neb/ and pes/ and tests:
  end points     each relaxed minimum stayed on the site the map picked, and the energies make sense
  convergence    the NEB converged and its highest image is inside the band, not at an end
  band shape     no image lower than the end points, no second barrier inside one hop
  saddle force   the force left on the saddle image (and for a symmetric-hop shortcut, on the adatom in x, y)
  map vs NEB     the NEB barrier is close to the barrier along the same route on the energy map
  surface        nothing slid, sank or popped out of the surface at the minima or the saddle
  --hessian      the adatom has exactly one downhill direction at the saddle (6 extra MLIP force calls a hop)
It prints a verdict per case and writes neb/check/<case>.png and neb/check/<case>.txt.

  python check_neb.py --all
  python check_neb.py 3 4 --hessian
"""
import argparse
import glob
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
ap.add_argument("--hessian", action="store_true", help="also test the saddle's curvature (loads the MLIP)")
a = ap.parse_args()

cfg = project.load_config()
meta = project.load_json("cases.json")["slabs"]
fmax = cfg["neb"]["fmax"]
relax = cfg["mlip"]["relax_substrate"]


def mic_xy(v, cell):
    return find_mic(np.atleast_2d(v), cell, pbc=[True, True, False])[0]


def surface_check(at, clean, top, label):
    """Warnings about the substrate of one structure compared with the clean slab."""
    out = []
    n = len(clean)
    d = mic_xy(at.positions[:n] - clean.positions, clean.cell)
    shift = d[top, :2].mean(axis=0)
    spread = np.linalg.norm(d[top, :2], axis=1).mean()
    if np.linalg.norm(shift) > 0.3 and np.linalg.norm(shift) > 0.8 * spread:
        out.append(f"{label}: the whole top plane slid {np.linalg.norm(shift):.2f} A")
    z_top = clean.positions[top, 2].mean()
    if at.positions[-1, 2] < z_top + 0.5:
        out.append(f"{label}: the adatom sank into the surface ({at.positions[-1, 2] - z_top:.2f} A above the top plane)")
    up = np.where(at.positions[:n, 2] > z_top + 1.0)[0]
    if len(up):
        out.append(f"{label}: surface atom(s) {up.tolist()} popped out above the top plane (exchange?)")
    return out, d


def adatom_hessian(at, calc, dx=0.01):
    """3x3 Hessian of the adatom alone (substrate frozen), by central differences."""
    at = at.copy()
    at.set_constraint()
    at.calc = calc
    H = np.zeros((3, 3))
    for k in range(3):
        f = []
        for s in (1, -1):
            at.positions[-1, k] += s * dx
            f.append(at.get_forces()[-1])
            at.positions[-1, k] -= s * dx
        H[k] = -(f[0] - f[1]) / (2 * dx)
    return 0.5 * (H + H.T)


def draw_atoms(ax, pos, numbers, alpha=1.0, zorder=1, edge="k"):
    for p, z in zip(pos, numbers):
        ax.add_patch(plt.Circle(p, 0.55 * covalent_radii[z], fc=jmol_colors[z], ec=edge, lw=0.4,
                                alpha=alpha, zorder=zorder))


calc = None
if a.hessian:
    from adatom.mlip import d3_from_config, get_calc
    calc = get_calc(cfg["mlip"]["backend"], d3_from_config(cfg))
os.makedirs("neb/check", exist_ok=True)

for c in project.pick_cases(a.cases, a.all, a.slab):
    cid, tag, ads = c["id"], c["slab"], c["adatom"]
    if not os.path.exists(f"neb/{cid}.json"):
        print(f"{cid}: no step-7 results yet, skipping")
        continue
    info = project.load_json(f"neb/{cid}.json")
    hops = info["hops"]
    d = np.load(f"pes/{tag}__{ads}.npz")
    surf = pt.PeriodicSurface(d["E_rel"], d["a1"], d["a2"], d["origin"])
    routes = [np.load(f"neb/{cid}_hop{h}_route.npy") if os.path.exists(f"neb/{cid}_hop{h}_route.npy")
              else np.load(f"pes/{cid}_hop{h}.npy") for h in range(len(hops))]
    clean = read(f"pes/{tag}_clean.extxyz")
    top = pt.layers_by_z(clean, 0.3)[-1]
    zcut = meta[tag]["zcut"]
    warn, lines = [], []

    # ---- end points: every relaxed minimum along the route
    IS = [read(f"neb/{cid}_hop{h}_IS.extxyz") for h in range(len(hops))]
    E_IS = np.array([s.get_potential_energy() for s in IS])
    lines.append("minima (relaxed with the MLIP):")
    for h, s in enumerate(IS):
        moved = np.linalg.norm(mic_xy(np.r_[s.positions[-1, :2] - routes[h][0], 0], clean.cell))
        e_map = float(surf(routes[h][0])[0])
        lines.append(f"  min {h}: E - lowest = {E_IS[h] - E_IS.min():.3f} eV (map {e_map:.3f} eV), "
                     f"moved {moved:.2f} A from the map's site")
        if moved > 0.5:
            warn.append(f"min {h}: the adatom left the map's site while relaxing ({moved:.2f} A)")
        if abs(E_IS[h] - E_IS.min() - e_map) > 0.3:
            warn.append(f"min {h}: relaxed freely it is {E_IS[h] - E_IS.min():.2f} eV above the lowest minimum, "
                        f"the map says {e_map:.2f} eV")
        w, _ = surface_check(s, clean, top, f"min {h}")
        warn += w
    if E_IS.argmin() != 0 and E_IS[0] - E_IS.min() > 0.02:
        warn.append(f"min {E_IS.argmin()} is {E_IS[0] - E_IS.min():.3f} eV lower than the start: "
                    "the route does not start at the lowest site")

    # ---- every hop that was computed
    bands, ts_worst = {}, None
    for h, hp in enumerate(hops):
        if hp["same_as"] is not None:
            lines.append(f"hop {h}: {hp['method']}")
            continue
        band = read(f"neb/{cid}_hop{h}_band.extxyz", ":")
        E = np.array([im.get_potential_energy() for im in band])
        ts = int(E.argmax())
        bands[h] = (band, E)
        sym = hp["method"].startswith("symmetric")
        lines.append(f"hop {h}: {hp['method']}, forward {hp['forward']:.3f} eV, reverse {hp['reverse']:.3f} eV")
        if not hp["converged"]:
            warn.append(f"hop {h}: the NEB did not converge (see neb/{cid}_hop{h}.log)")
        if not hp["saddle_is_interior"]:
            warn.append(f"hop {h}: the highest image is an end point, so there is no saddle in this band")
        if len(E) > 2 and E[1:-1].min() < min(E[0], E[-1]) - 0.02:
            warn.append(f"hop {h}: an image is {min(E[0], E[-1]) - E[1:-1].min():.3f} eV below the end points: "
                        "the band passes a lower site than the minima it joins")
        peaks = [k for k in range(1, len(E) - 1) if E[k] > E[k - 1] and E[k] > E[k + 1]]
        if len(peaks) > 1 and E[peaks[0]:peaks[-1] + 1].min() < min(E[peaks[0]], E[peaks[-1]]) - 0.02:
            warn.append(f"hop {h}: two barriers inside one band (an intermediate minimum the map missed)")

        # forces on the saddle image
        F = band[ts].get_forces(apply_constraint=False)
        free = np.r_[clean.positions[:, 2] > zcut, True] if relax else np.r_[np.zeros(len(clean), bool), True]
        if sym:
            f_xy = np.linalg.norm(F[-1, :2])
            f_rest = np.linalg.norm(F[free][:-1], axis=1).max() if free[:-1].any() else 0.0
            lines.append(f"  midpoint: in-plane force on the adatom {f_xy:.3f} eV/A, largest other force {f_rest:.3f} eV/A")
            if f_xy > 0.1:
                warn.append(f"hop {h}: {f_xy:.2f} eV/A pushes the adatom off the midpoint, so the symmetric "
                            "shortcut does not hold here: re-run 07_neb.py for this case with --no-symmetry")
        else:
            f_ts = np.linalg.norm(F[free], axis=1).max()
            lines.append(f"  saddle image {ts}: largest force {f_ts:.3f} eV/A (fmax {fmax})")
            if f_ts > 2 * fmax:
                warn.append(f"hop {h}: {f_ts:.2f} eV/A left on the saddle image")

        # NEB against the energy map along the same route
        e_ts, e_map = E[ts] - E_IS.min(), float(surf(routes[h]).max())
        lines.append(f"  saddle: {e_ts:.3f} eV above the lowest minimum, map's highest point on this hop {e_map:.3f} eV")
        if abs(e_ts - e_map) > 0.3:
            warn.append(f"hop {h}: saddle {e_ts:.2f} eV above the lowest minimum, the map says {e_map:.2f} eV")

        w, disp = surface_check(band[ts], clean, top, f"hop {h} saddle")
        warn += w
        if a.hessian:
            ev = np.linalg.eigvalsh(adatom_hessian(band[ts], calc))
            lines.append(f"  adatom curvature at the saddle: {np.round(ev, 2).tolist()} eV/A^2")
            n_neg = int((ev < -0.05).sum())
            if n_neg != 1:
                warn.append(f"hop {h}: {n_neg} downhill directions at the saddle (a true saddle has 1)"
                            + (": it is a hilltop, the real path goes around it" if n_neg > 1 else ""))
        if ts_worst is None or E[ts] - E_IS.min() > ts_worst[0]:
            ts_worst = (E[ts] - E_IS.min(), h, band[ts], disp)

    lines.append(f"MLIP migration barrier E_m = {info['E_m_mlip']:.3f} eV")
    verdict = "looks fine" if not warn else f"{len(warn)} warning(s)"
    with open(f"neb/check/{cid}.txt", "w") as f:
        f.write("\n".join(lines + ["", "warnings:"] + (warn or ["none"])) + "\n")

    # ---- picture: map with the bands, energy profiles, and the highest saddle
    fig, ax = plt.subplots(2, 2, figsize=(12, 10))
    allxy = np.vstack([np.vstack(routes)] + [np.array([im.positions[-1, :2] for im in b]) for b, _ in bands.values()])
    fr = (surf.Binv @ (allxy - surf.origin).T).T
    window = ((np.floor(fr[:, 0].min() - 0.3), np.ceil(fr[:, 0].max() + 0.3)),
              (np.floor(fr[:, 1].min() - 0.3), np.ceil(fr[:, 1].max() + 0.3)))
    prim = read(f"slabs/{tag}_1x1.extxyz")
    pt.plot_pes(surf, prim[pt.layers_by_z(prim, 0.3)[-1]], ax=ax[0, 0], window=window,
                path_xy=np.vstack(routes), vmax=1.5 * max(float(surf(np.vstack(routes)).max()), 0.05))
    for h, (b, E) in bands.items():
        xy = np.array([im.positions[-1, :2] for im in b])
        ax[0, 0].plot(xy[:, 0], xy[:, 1], "o-", color="w", mec="k", ms=5, lw=1, zorder=6)
        ax[0, 0].annotate(f"hop {h}", xy[len(xy) // 2], color="w", fontsize=9, zorder=7,
                          xytext=(5, 5), textcoords="offset points")
    for h, st in enumerate(IS):
        p, q = routes[h][0], st.positions[-1, :2]
        if np.linalg.norm(q - p) > 0.1:
            ax[0, 0].annotate("", q, p, arrowprops=dict(arrowstyle="->", color="gold", lw=1.5), zorder=7)
        ax[0, 0].plot(*q, "s", mfc="gold", mec="k", ms=7, zorder=7)
    ax[0, 0].set_title("map, route (red), NEB adatom positions (white),\nrelaxed minima (gold; arrow = moved from the map's site)", fontsize=9)

    # one profile along the whole route, every energy measured from the lowest relaxed minimum
    seg = [np.linalg.norm(np.diff(r, axis=0), axis=1).sum() for r in routes]
    s0 = np.r_[0, np.cumsum(seg)]
    full = np.vstack([routes[0]] + [r[1:] for r in routes[1:]])
    s_full = np.r_[0, np.cumsum(np.linalg.norm(np.diff(full, axis=0), axis=1))]
    ax[0, 1].plot(s_full, surf(full), "--", color="0.4", label="energy map along the route")
    for h, hp in enumerate(hops):
        k = h if hp["same_as"] is None else hp["same_as"]
        if k not in bands:
            continue
        b, E = bands[k]
        xy = np.array([im.positions[-1, :2] for im in b])
        frac = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        frac = frac / max(frac[-1], 1e-9)
        Ek = E - E_IS.min()
        if "reversed" in hp["method"]:
            frac, Ek = 1 - frac[::-1], Ek[::-1]
        copied = hp["same_as"] is not None
        ax[0, 1].plot(s0[h] + frac * seg[h], Ek, "o-", color="C1" if copied else "C0",
                      mfc="w" if copied else None, ms=5, zorder=3)
        ax[0, 1].axvline(s0[h], color="0.85", lw=0.8, zorder=0)
        ax[0, 1].text(s0[h] + seg[h] / 2, 1.02, f"hop {h}", transform=ax[0, 1].get_xaxis_transform(),
                      ha="center", fontsize=8)
    ax[0, 1].plot(s0[:-1], E_IS - E_IS.min(), "s", mfc="gold", mec="k", ms=8, zorder=4, label="relaxed minima")
    ax[0, 1].plot(s0[-1], 0, "s", mfc="gold", mec="k", ms=8, zorder=4)
    ax[0, 1].plot([], [], "o-", color="C0", label="NEB (computed)")
    ax[0, 1].plot([], [], "o-", color="C1", mfc="w", label="NEB (copied by symmetry)")
    ax[0, 1].set_xlabel("distance along the route (A)")
    ax[0, 1].set_ylabel("E - lowest minimum (eV)")
    ax[0, 1].legend(fontsize=8)
    ax[0, 1].set_title("whole route: NEB against the map", pad=16)

    if ts_worst is not None:
        _, h, at, disp = ts_worst
        n = len(clean)
        planes = pt.layers_by_z(clean, 0.3)
        upper = np.concatenate(planes[-2:])
        moved = clean.positions + disp
        p0 = at.positions[-1]
        near = upper[np.linalg.norm(mic_xy(clean.positions[upper] - p0, clean.cell)[:, :2], axis=1) < 8]
        draw_atoms(ax[1, 0], clean.positions[near, :2], clean.numbers[near], alpha=0.25, edge="none")
        draw_atoms(ax[1, 0], moved[near, :2], clean.numbers[near], zorder=2)
        big = near[np.linalg.norm(disp[near], axis=1) > 0.05]
        ax[1, 0].quiver(clean.positions[big, 0], clean.positions[big, 1], 3 * disp[big, 0], 3 * disp[big, 1],
                        angles="xy", scale_units="xy", scale=1, color="#d81b60", width=0.006, zorder=4)
        draw_atoms(ax[1, 0], [p0[:2]], [at.numbers[-1]], zorder=5, edge="#d81b60")
        ax[1, 0].set_xlim(p0[0] - 7, p0[0] + 7)
        ax[1, 0].set_ylim(p0[1] - 7, p0[1] + 7)
        ax[1, 0].set_title(f"hop {h} saddle, top two planes near the adatom (arrows = displacement x 3)", fontsize=9)
        draw_atoms(ax[1, 1], clean.positions[:, [0, 2]], clean.numbers, alpha=0.25, edge="none")
        draw_atoms(ax[1, 1], moved[:, [0, 2]], clean.numbers, zorder=2)
        draw_atoms(ax[1, 1], [p0[[0, 2]]], [at.numbers[-1]], zorder=5, edge="#d81b60")
        allp = np.vstack([moved[:, [0, 2]], p0[[0, 2]]])
        ax[1, 1].set_xlim(allp[:, 0].min() - 1.5, allp[:, 0].max() + 1.5)
        ax[1, 1].set_ylim(allp[:, 1].min() - 1.5, allp[:, 1].max() + 1.5)
        ax[1, 1].set_title(f"hop {h} saddle, side view (looking along y)", fontsize=9)
        for axx, yl in ((ax[1, 0], "y (A)"), (ax[1, 1], "z (A)")):
            axx.set_aspect("equal")
            axx.set_xlabel("x (A)")
            axx.set_ylabel(yl)
    fig.suptitle(f"{ads} on {tag}: E_m (MLIP) = {info['E_m_mlip']:.3f} eV, {verdict}")
    fig.tight_layout()
    fig.savefig(f"neb/check/{cid}.png", dpi=130)
    plt.close(fig)

    print(f"{cid}: E_m = {info['E_m_mlip']:.3f} eV, {verdict} -> neb/check/{cid}.png")
    for w in warn:
        print("   " + w)
