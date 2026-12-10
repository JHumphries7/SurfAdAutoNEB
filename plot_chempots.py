"""Draw the convex hull and the chemical-potential window of a binary host, from your own bulk
energies (steps 2-3). Writes chempots_diagram.png. Binary compounds only.

  python plot_chempots.py

Left: formation energy per atom of every bulk phase you computed, with the convex hull. Right: the
delta-mu plane. The host is stable only on its own line (n_A dmu_A + n_B dmu_B = its formation energy),
and only where no other phase would form, which cuts that line down to the window (thick segment).
Its two ends are the vertices in chempots.json; the reference one (used by step 9) is starred.
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pymatgen.analysis.phase_diagram import PDEntry

from adatom import chempots, project, qe

chem = project.load_json("chempots.json")
phases = [ph for ph in project.load_json("bulk/phases.json") if ph["prefix"] not in chem.get("skipped", [])]

entries, host = [], None
for ph in phases:
    out = ph.get("input", f"bulk/{ph['prefix']}_scf.pwi")[:-1] + "o"
    r = qe.parse_pw(out) if os.path.exists(out) else {"ok": False, "problems": ["missing"]}
    if not r["ok"]:
        sys.exit(f"{out}: {', '.join(r['problems'])} (run 03_chempots.py first, with the same --skip)")
    e = PDEntry(r["comp"], r["E"], name=ph["prefix"])
    entries.append(e)
    if ph["role"] == "host":
        host = e

els = sorted({el for e in entries for el in e.composition.elements}, key=lambda el: el.X)
if len(els) != 2:
    sys.exit(f"plot_chempots.py handles binary compounds only (this system has {', '.join(map(str, els))})")
A, B = els                                 # B is the more electronegative element
ref_of = lambda el: f" (vs {el.symbol}$_2$ molecule)" if el.symbol in chempots.GASES else ""

pd, pinned, e_hull, pd_raw = chempots.build_hull(entries, host)
verts = chempots.vertices(pd, pinned)
labels = [chempots.vertex_label(v, verts) for v in verts]
want = sorted(chem["vertices"][chem["reference"]]["neighbours"])
ref = next((i for i, v in enumerate(verts) if sorted(e.name for e in v["neighbours"]) == want), None)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

# ---- convex hull
xB = lambda e: e.composition.get_atomic_fraction(B)
stable = sorted(pd_raw.stable_entries, key=xB)
ax1.plot([xB(e) for e in stable], [pd_raw.get_form_energy_per_atom(e) for e in stable], "-", color="0.3", zorder=1)
lo = min(pd_raw.get_form_energy_per_atom(e) for e in entries)
top = max(0.4 * abs(lo), 0.05)             # phases far above the hull are drawn at the top edge
for e in entries:
    ef, on = pd_raw.get_form_energy_per_atom(e), e in pd_raw.stable_entries
    if ef > top:
        ax1.plot(xB(e), top, "^", ms=7, mfc="w", mec="0.4", zorder=3)
        ax1.annotate(f"{e.name}\n{ef:+.2f} (off scale)", (xB(e), top), xytext=(4, -20), textcoords="offset points",
                     fontsize=7, color="0.4")
        continue
    if e is host:
        ax1.plot(xB(e), ef, "*", ms=16, color="#d81b60", mec="k", zorder=4)
    else:
        ax1.plot(xB(e), ef, "o", ms=7, mfc="k" if on else "w", mec="k", zorder=3)
    if on or e is host:
        ax1.annotate(e.name, (xB(e), ef), xytext=(4, -12 if e is host else 6), textcoords="offset points", fontsize=8)
title = f"convex hull ({host.composition.reduced_formula} "
title += "on the hull)" if e_hull <= 0 else f"{1000 * e_hull:.1f} meV/atom above, pinned)"
ax1.set_title(title, fontsize=10)
ax1.set_xlabel(f"fraction of {B.symbol}")
ax1.set_ylabel("formation energy (eV/atom)")
ax1.set_xlim(-0.05, 1.05)
ax1.set_ylim(1.3 * lo - 0.02, 1.05 * top)

# ---- delta-mu window
nA, nB = pinned.composition[A], pinned.composition[B]
H = pd.get_form_energy(pinned)
x0, y0 = H / nA, H / nB                    # where the host line meets dmu_B = 0 and dmu_A = 0
pad = 0.08 * abs(x0)
xs = np.linspace(x0 - pad, pad, 200)
ax2.plot(xs, (H - nA * xs) / nB, "-", color="#d81b60", alpha=0.3, lw=1.5)
best = {}
for e in pd.all_entries:                   # lowest energy per formula, host excluded
    f = e.composition.reduced_formula
    if f != pinned.composition.reduced_formula and (f not in best or e.energy_per_atom < best[f].energy_per_atom):
        best[f] = e
for f, e in sorted(best.items()):
    a, b, h = e.composition[A], e.composition[B], pd.get_form_energy(e)
    if b == 0:
        ax2.axvline(h / a, color="0.5", ls="--", lw=1)
        ax2.text(h / a, y0 - 0.5 * pad, f" {e.name}", fontsize=8, color="0.3", rotation=90, va="bottom", clip_on=True)
    elif a == 0:
        ax2.axhline(h / b, color="0.5", ls="--", lw=1)
        ax2.text(x0 - 0.5 * pad, h / b, f"{e.name}", fontsize=8, color="0.3", va="bottom", clip_on=True)
    else:
        ys = (h - a * xs) / b
        ax2.plot(xs, ys, "--", color="0.5", lw=1)
        inside = np.where((ys > y0 - pad * abs(y0 / x0)) & (ys < 0))[0]
        if len(inside):                    # label the line where it crosses the plotted region
            k = inside[int(0.75 * (len(inside) - 1))]
            ax2.text(xs[k], ys[k], f" {e.name}", fontsize=8, color="0.3", va="bottom", clip_on=True)
P = np.array([[v["dmu"][A.symbol], v["dmu"][B.symbol]] for v in verts])
order = np.argsort(P[:, 0])
ax2.plot(P[order, 0], P[order, 1], "-", color="#d81b60", lw=4, solid_capstyle="round", label="stability window")
for i, (p, lab) in enumerate(zip(P, labels)):
    star = i == ref
    ax2.plot(*p, "*" if star else "o", ms=15 if star else 8, color="gold" if star else "#d81b60", mec="k", zorder=5)
    ax2.annotate(f"{lab}{' (reference)' if star else ''}\n" + ", ".join(f"Δμ$_{{{k}}}$ = {x:.3f}"
                 for k, x in verts[i]["dmu"].items()), p, xytext=(8, 8), textcoords="offset points", fontsize=8)
ax2.set_xlim(x0 - pad, pad)
ax2.set_ylim(y0 - pad * abs(y0 / x0), pad * abs(y0 / x0))
ax2.axhline(0, color="k", lw=0.5)
ax2.axvline(0, color="k", lw=0.5)
ax2.set_xlabel(f"Δμ$_{{{A.symbol}}}$ (eV){ref_of(A)}")
ax2.set_ylabel(f"Δμ$_{{{B.symbol}}}$ (eV){ref_of(B)}")
widths = ", ".join(f"Δμ$_{{{el.symbol}}}$ window {abs(P[:, j].max() - P[:, j].min()):.3f} eV" for j, el in enumerate((A, B)))
ax2.set_title(f"chemical potentials: {pinned.composition.reduced_formula} line, other phases dashed\n{widths}", fontsize=10)
ax2.legend(loc="lower left", fontsize=8)

fig.savefig("chempots_diagram.png", dpi=150, bbox_inches="tight")
print("wrote chempots_diagram.png")
