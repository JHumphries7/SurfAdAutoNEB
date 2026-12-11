"""Step 9: collect the DFT energies into E_f, E_m and E_A = E_f + E_m. Writes results.csv.

  python 09_results.py
  python 09_results.py --vertex 2    (use another chemical-potential vertex as the reference)

E_f and E_A depend on the chemical potentials, so they are given at every vertex of the host's stability
window (for a binary: the two ends, e.g. Mo-rich and C-rich). E_m does not depend on them.
"F_xy" is the in-plane force on the adatom at the DFT saddle (eV/A), read from the last force block of each
saddle output (the largest over the saddles). The energy error from a misplaced saddle is about
F^2 / (2k), so below ~0.1 eV/A the saddle energy is good to a few meV; above ~0.3 eV/A the saddle is in
the wrong place and the case needs a DFT NEB (10_nebx_input.py).
A case with E_f < 0 is flagged: that termination takes up adatoms by itself at those chemical potentials,
so it is not stable there and E_A = E_f + E_m does not apply. Every case on such a termination (all adatom
species) is left out of the lowest E_A.
"""
import argparse
import csv
import glob
import math
import os
import re

from adatom import chempots, project, qe

RY_BOHR = 25.7110                          # eV/A per Ry/Bohr

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--vertex", type=int, help="vertex number from 03_chempots.py")
ap.add_argument("--single-point", action="store_true", help="use the saddle single points (_scf) instead of _relax")
a = ap.parse_args()

chem = project.load_json("chempots.json")
verts = chem["vertices"]
ref = a.vertex - 1 if a.vertex else chem["reference"]
labels = [chempots.vertex_label(v, verts) for v in verts]
print("chemical potentials (eV/atom):")
for i, v in enumerate(verts):
    print(f"  [{i + 1}] {labels[i]:10s} host" + "".join(" + " + n for n in v["neighbours"])
          + "  " + "  ".join(f"mu_{k} = {x:.4f}" for k, x in v["mu"].items())
          + ("   <- reference" if i == ref else ""))


def energy(path):
    if not os.path.exists(path):
        return None, f"missing {path}"
    r = qe.parse_pw(path)
    return (r["E"], None) if r["ok"] else (None, f"{path}: {', '.join(r['problems'])}")


def adatom_force_xy(path):
    """In-plane force on the last atom (the adatom) in the last 'Forces acting on atoms' block, eV/A."""
    txt = open(path, errors="replace").read()
    i = txt.rfind("Forces acting on atoms")
    if i < 0:
        return None
    nat = int(re.search(r"number of atoms/cell\s+=\s+(\d+)", txt).group(1))
    f = re.findall(r"atom\s+\d+\s+type\s+\d+\s+force\s+=\s+(\S+)\s+(\S+)\s+(\S+)", txt[i:])
    if len(f) < nat:
        return None
    return RY_BOHR * math.hypot(float(f[nat - 1][0]), float(f[nat - 1][1]))


rows = []
for c in project.load_json("cases.json")["cases"]:
    cid, tag, ads = c["id"], c["slab"], c["adatom"]
    row = {"case": cid, "slab": tag, "adatom": ads, "direction": c["uvw"]}
    mlip = project.load_json(f"neb/{cid}.json", default={})
    row["E_m_mlip"] = mlip.get("E_m_mlip")
    kind = "scf" if a.single_point else "relax"
    mins = sorted(glob.glob(f"dft/{cid}/{cid}_min*_relax.pwi"))     # equivalent ones were never written
    tss = sorted(glob.glob(f"dft/{cid}/{cid}_ts*_{kind}.pwi"))
    files = [f"dft/{tag}/{tag}_clean_relax.pwo"] + [f[:-1] + "o" for f in mins + tss]
    values, problems = zip(*(energy(f) for f in files))
    problems = [p for p in problems if p]
    if not mins or not tss:
        problems = ["no DFT inputs yet (run steps 5-8)"]
    if problems or ads not in verts[ref]["mu"]:
        row["status"] = "; ".join(problems) or f"no chemical potential for {ads}"
        rows.append(row)
        continue
    n = len(mins)
    E_clean, E_min, E_ts = values[0], min(values[1:1 + n]), max(values[1 + n:])
    row["E_m"] = E_m = E_ts - E_min
    for i, v in enumerate(verts):
        row[f"E_f[{labels[i]}]"] = E_min - E_clean - v["mu"][ads]
        row[f"E_A[{labels[i]}]"] = row[f"E_f[{labels[i]}]"] + E_m
    row["E_f"], row["E_A"] = row[f"E_f[{labels[ref]}]"], row[f"E_A[{labels[ref]}]"]
    row["E_A_min"] = min(row[f"E_A[{x}]"] for x in labels)
    row["E_A_max"] = max(row[f"E_A[{x}]"] for x in labels)
    fxy = [adatom_force_xy(f[:-1] + "o") for f in tss]
    fxy = [x for x in fxy if x is not None]
    row["F_xy"] = max(fxy) if fxy else None

    notes = []
    neg = [x for x in labels if row[f"E_f[{x}]"] < 0]
    if labels[ref] in neg:
        notes.append("E_f < 0: termination unstable here")
    elif neg:
        notes.append("E_f < 0 at " + ", ".join(neg))
    if row["F_xy"] is not None and row["F_xy"] > 0.3:
        notes.append("saddle misplaced: run a DFT NEB")
    elif row["F_xy"] is not None and row["F_xy"] > 0.1:
        notes.append("check saddle position")
    row["status"] = "ok" + ("; " + "; ".join(notes) if notes else "")
    rows.append(row)

# a termination that takes up any adatom species by itself is unstable for every species on it
unstable = {}
for r in rows:
    if r["status"].startswith("ok") and r["E_f"] < 0:
        unstable.setdefault(r["slab"], []).append(r["adatom"])
for r in rows:
    if r["slab"] in unstable and r["status"].startswith("ok") and r["E_f"] >= 0:
        r["status"] += f"; termination takes up {', '.join(unstable[r['slab']])} (E_f < 0)"

cols = (["case", "slab", "adatom", "direction", "E_f", "E_m", "E_A", "E_A_min", "E_A_max"]
        + [f"{q}[{x}]" for x in labels for q in ("E_f", "E_A")] + ["F_xy", "E_m_mlip", "status"])
with open("results.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)

fmt = lambda x, w=8: f"{x:{w}.3f}" if isinstance(x, float) else f"{'-':>{w}s}"
rng = lambda r: f"{r['E_A_min']:6.2f} to {r['E_A_max']:5.2f}" if "E_A_min" in r else f"{'-':>15s}"
print(f"\nE_f and E_A at the reference ({labels[ref]}); window = E_A over the whole stability window")
print(f"{'case':32s}{'E_f':>8s}{'E_m':>8s}{'E_A':>8s}{'E_A window':>17s}{'F_xy':>7s}{'MLIP E_m':>9s}  status")
for r in rows:
    print(f"{r['case']:32s}{fmt(r.get('E_f'))}{fmt(r.get('E_m'))}{fmt(r.get('E_A'))}  {rng(r)}"
          f"{fmt(r.get('F_xy'), 7)}{fmt(r.get('E_m_mlip'), 9)}  {r['status']}")
done = [r for r in rows if r["status"].startswith("ok") and r["slab"] not in unstable]
if done:
    best = min(done, key=lambda r: r["E_A"])
    print(f"\nlowest E_A on stable terminations ({labels[ref]}): {best['E_A']:.3f} eV  ({best['case']}),"
          f" {best['E_A_min']:.3f} to {best['E_A_max']:.3f} eV over the window")
if unstable:
    print("left out, unstable at the reference (some adatom has E_f < 0): " + ", ".join(unstable))
print("wrote results.csv (energies in eV, F_xy in eV/A)")
