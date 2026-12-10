# SurfAdAutoNEB

Step-by-step scripts to estimate how easily surface atoms move on a crystalline compound:

- **E_f**: energy to create a surface adatom from the material itself
- **E_m**: barrier for that adatom to migrate along a chosen direction
- **E_A = E_f + E_m**: the activation energy to compare between materials

A machine-learned potential (MLIP) finds the adatom sites and the migration path.
Quantum ESPRESSO (QE) then gives the energies of the minima and the saddle point.
Each script either generates input files for you to run, or is itself the job to run.

## How it works

| Step | Script | What it does | What you run afterwards |
|---|---|---|---|
| 1 | `01_setup.py` | Gets the conventional cell, writes `config.yaml` | – |
| 2 | `02_bulk_phases.py` | Picks the bulk phases needed for the chemical potentials, writes their relaxation inputs | `pw.x` on `bulk/*.pwi` |
| 3 | `03_chempots.py` | Reads the bulk energies, writes `chempots.json`, saves the relaxed cell of your material | – |
| 4 | `04_choose_cases.py` | Lists facets, terminations, adatom species and directions; you choose; builds slabs and clean-slab inputs | `pw.x` on `dft/<slab>/*_clean_relax.pwi` |
| 5 | `05_pes.py` | Energy map of the adatom over the surface (MLIP) | this script, on a GPU node |
| 6 | `06_path.py` | Finds and plots the migration path on the map | – (look at the plot) |
| 7 | `07_neb.py` | Climbing-image NEB along the path (MLIP) | this script, on a GPU node |
| 8 | `08_dft_inputs.py` | Writes QE inputs for the minima and saddle points | `pw.x` on `dft/<case>/*.pwi` |
| 9 | `09_results.py` | Collects E_f, E_m, E_A (over the chemical-potential window) into a table and `results.csv` | – |
| 10 | `10_nebx_input.py` | Optional: `neb.x` input for a full DFT NEB check of one hop | `neb.x` |

Run the steps in order: the slabs in step 4 are cut from the cell relaxed in steps 2–3.

## Install

You need Python 3.10–3.12 and Quantum ESPRESSO (`pw.x`; `neb.x` only for step 10). The MLIP steps run on a
GPU or, more slowly, on CPU cores (see step 5).

```bash
git clone https://github.com/JHumphries7/SurfAdAutoNEB.git
conda create -n adatom python=3.11
conda activate adatom
pip install fairchem-core==1.10.0          # the default MLIP (eSEN-30M-OAM); pulls torch 2.4 and numpy < 2
pip install torch_scatter torch_sparse -f https://data.pyg.org/whl/torch-2.4.0+cu121.html   # compiled parts fairchem 1.10 needs
pip install -r SurfAdAutoNEB/requirements.txt
```

Without conda (e.g. on a cluster with a Python module):

```bash
module load python/3.12.10                 # or your cluster's Python 3.10-3.12 module
python -m venv ~/envs/adatom
source ~/envs/adatom/bin/activate
pip install fairchem-core==1.10.0
pip install torch_scatter torch_sparse -f https://data.pyg.org/whl/torch-2.4.0+cu121.html   # compiled parts fairchem 1.10 needs
pip install -r SurfAdAutoNEB/requirements.txt
```

`torch_scatter` and `torch_sparse` must match your torch build: check it with
`python -c "import torch; print(torch.__version__)"` and, if it is not `2.4.x+cu121`, use the matching index
from data.pyg.org (e.g. `torch-2.4.0+cpu.html` for a CPU-only torch). The same wheels run on GPU and CPU nodes.
To check the whole MLIP setup: `python -c "from fairchem.core import OCPCalculator; import torch_dftd; print('ok')"`.

With a venv, load the module and activate the environment in every new shell and job script.
`requirements.txt` also installs `torch-dftd` (D3 for the MLIP steps; it uses the torch that fairchem installed),
keeps NumPy below 2 (needed by fairchem 1.10) and pyarrow below 26 (pyarrow 26
requires NumPy 2 and would break the Materials Project client).

The default MLIP is **eSEN-30M-OAM** (`backend: esen_oam`). Its weights are on Hugging Face behind a
licence form, so do this once, on a login node:

1. Make a free account at [huggingface.co](https://huggingface.co).
2. Open [huggingface.co/facebook/OMAT24](https://huggingface.co/facebook/OMAT24), accept the licence and submit
   the access form. Once access is granted, the page shows the model files instead of the form.
3. Make a token: profile picture → **Settings** → **Access Tokens** → **Create new token**, type **Read**.
   Copy it right away; the full token is shown only once (if you lose it, use **Invalidate and refresh**).
4. Choose where Hugging Face keeps the token and the weights. The default is `~/.cache/huggingface`; if your
   home quota is small, put it in a project folder instead and set the same line in your GPU job scripts:

   ```bash
   echo 'export HF_HOME=/path/to/project/hf_cache' >> ~/.bashrc
   source ~/.bashrc
   ```

5. With the environment active, log in and paste the token (nothing shows while you paste):

   ```bash
   hf auth login        # answer n if asked to add the token as a git credential
   hf auth whoami       # prints your user name if it worked
   ```

6. Download the weights once (they are shared by every project):

   ```bash
   python -c "from huggingface_hub import hf_hub_download as d; print(d('facebook/OMAT24', 'esen_30m_oam.pt'))"
   ```

You only repeat the login if you change `HF_HOME`, delete the token on the website, or move to another machine.

Other MLIPs: set `backend` in `config.yaml` (or `--backend` in step 1) and install the matching package.
Only steps 5 and 7 load the MLIP, so a second environment is only needed for those two scripts.

| `backend` | Install | Notes |
|---|---|---|
| `esen_oam` (default) | `pip install fairchem-core==1.10.0` (Python <= 3.12, `numpy<2`, `torch~=2.4.0`) | eSEN-30M-OAM. Best overall in a 2026 surface benchmark of universal MLIPs. |
| `uma` | `pip install fairchem-core` (2.x) in a **separate** environment | Meta's UMA model; a good cross-check. Request access to `facebook/UMA` on Hugging Face. |
| `mace` | `pip install mace-torch` | MACE-OMAT. |
| `emt` | nothing | ASE toy potential for Cu, Al, Ni, Pd, Ag, Pt, Au. Use it for the self-test below. |
| `test` | nothing | Lennard-Jones. Only checks that the scripts run; the numbers mean nothing. |

To use another model, add a few lines to `adatom/mlip.py`.

You also need:

- **A Materials Project API key** (free): log in at materialsproject.org and copy it from your dashboard's API page.
- **Pseudopotentials** named `<Element>.upf` (for example `Mo.upf`, `C.upf`) in one folder. Use the same set for every calculation.

## Self-test (no GPU, no QE, 5 minutes)

This runs steps 1 and 4–8 on copper with the toy `emt` potential:

```bash
mkdir cu_test && cd cu_test
python -c "from ase.build import bulk; bulk('Cu', 'fcc', a=3.61, cubic=True).write('Cu.cif')"
python ../SurfAdAutoNEB/01_setup.py --cif Cu.cif --backend emt
python ../SurfAdAutoNEB/04_choose_cases.py --unrelaxed --facet 1 0 0 --terminations all --species all --directions a1
python ../SurfAdAutoNEB/05_pes.py --all
python ../SurfAdAutoNEB/06_path.py --all
python ../SurfAdAutoNEB/07_neb.py --all
python ../SurfAdAutoNEB/08_dft_inputs.py --all
```

Step 6 should report a barrier of about 0.42 eV, and `pes/*_route.png` should show the map and the path.

## Walkthrough

Make one folder per material and run every script from inside it. Below, `$AB` is the path to this repository.

### 1. Set up

```bash
mkdir MoC && cd MoC
python $AB/01_setup.py --mp-id mp-2305 --api-key YOUR_KEY --pseudo-dir /path/to/pseudos --outdir /scratch/$USER/qe
```

This downloads the PBE-relaxed structure as the conventional cell, saves it to `structure/`, and writes `config.yaml`.
The API key is saved to `mp_api_key.txt` so later steps find it (you can instead `export MP_API_KEY=...`).

To use your own structure file: `--cif my.cif --mp-id mp-2305`. It is converted to the conventional cell
unless you add `--keep-cell`.

**Materials that are not on Materials Project** (e.g. a new ternary): give only the structure,
`--cif NbMoN.cif`, with no `--mp-id`. Step 2 then cannot know which phases your material sits next to on
the hull, so it includes every phase within `--ehull` (default 50 meV/atom) of the hull of that chemical
system, plus the elements. Step 3 places your material on the hull built from your own energies, prints its
hull energy, and finds its vertices as usual. Expect more bulk calculations than for a material on Materials
Project (often 10–20 for a ternary); use `--ehull 0.025` to trim the list. If step 3 reports your material well
above its own hull (more than about 50 meV/atom), it would likely decompose, so treat its chemical potentials
with care.

**Open `config.yaml` and check it.** Every setting used later lives there:

| Section | Setting | Meaning |
|---|---|---|
| `qe` | `pseudo_dir`, `ecutwfc`, `ecutrho`, `smearing`, `degauss`, `nspin` | Written into every QE input |
| `qe` | `outdir` | QE scratch folder (wavefunctions, charge density). Each calculation gets its own subfolder: `<outdir>/<prefix>`, or `<outdir>/<name>/<prefix>` for an absolute path such as a scratch disk. A relative path is relative to the folder `pw.x` runs in. Projects sharing a scratch folder need different names (`01_setup.py --name`). |
| `qe` | `vdw_corr`, `dftd3_version` | Dispersion correction (default two-body D3 with Becke–Johnson damping; `null` turns it off). The MLIP steps add the same D3 automatically. |
| `qe` | `kspacing` | k-point spacing in 1/Å; sets the k-mesh of every bulk and slab |
| `qe` | `forc_conv_thr` | Force threshold for relaxations (Ry/Bohr; 3.9e-4 = 0.01 eV/Å) |
| `qe` | `press_conv_thr` | Pressure threshold for the bulk cell relaxations, kbar |
| `qe` | `nstep` | Maximum BFGS steps in every relaxation (QE's own default is 50) |
| `qe` | `electron_maxstep` | Maximum SCF iterations per step (QE's own default is 100) |
| `qe` | `mixing_beta`, `bulk_mixing_beta` | SCF mixing: slabs use `local-TF` mixing with `mixing_beta`; bulk cells and molecules use `plain` mixing with `bulk_mixing_beta` |
| – | `relax_bulk` | `true` (default): relax the bulk cells (`vc-relax`) and build slabs from the relaxed cell. `false`: single-point SCFs on the Materials Project cells. |
| `slab` | `min_thickness` or `n_planes` | Slab thickness in Å, or an exact number of atomic planes |
| `slab` | `vacuum` | Total vacuum, Å |
| `slab` | `min_width` or `repeat` | In-plane supercell: at least this wide in Å, or e.g. `[4, 4]` |
| `mlip` | `backend` | Which MLIP to use |
| `mlip` | `relax_substrate` | Relax the upper half of the slab in the MLIP steps (keep `true` for real runs) |
| `pes` | `grid_spacing` | Spacing of the energy-map grid, Å |
| `neb` | `n_images`, `fmax` | NEB images (including end points) and force threshold |

Anything not listed (mixing, convergence thresholds, …) you can edit directly in the generated QE inputs.

### 2. Bulk phases for the chemical potentials

```bash
python $AB/02_bulk_phases.py
```

This builds the Materials Project PBE convex hull around your material and picks the phases to compute:

- `host`: your material
- `vertex`: phases that coexist with it at the corners of its stability region
- `elem_ref` / `elem_alt`: the lowest-energy form of each element, plus close competitors
- `near_hull`: nearby compounds that could change the hull with your own energies

Gas elements (H, N, O, F, Cl) are computed as an isolated molecule in a box.
The script writes one structure and one input per phase in `bulk/`:

- solids: `*_vcrelax.pwi`, which relaxes atom positions and the cell. QE finishes a `vc-relax` with a fresh
  SCF at the final cell, and that energy is the one used, so no separate SCF is needed.
- molecules: `*_relax.pwi` (the bond length relaxes; the box stays fixed)

With `relax_bulk: false` in `config.yaml` you get `*_scf.pwi` single points on the Materials Project cells instead.
Run each one:

```bash
cd bulk
pw.x -in MoC_host_vcrelax.pwi > MoC_host_vcrelax.pwo
```

**Outputs must have the same name as the input, ending in `.pwo`,** and **run `pw.x` from the folder that holds
the input** (`bulk/`, `dft/<slab>/`, `dft/<case>/`). This holds for every QE run in this workflow: the scripts
read the `.pwo` files there, and a relative `outdir` is created there. Nothing is ever read back from `outdir`,
so it can be on a scratch disk and be cleaned once a run has finished.

### 3. Chemical potentials

```bash
python $AB/03_chempots.py
```

This rebuilds the hull from *your* energies and prints each vertex with its chemical potentials.
If your material is slightly above the hull, it is shifted onto it and the script says so.
The reference vertex is the metal-rich one (lowest chemical potential of the most electronegative element).
Use `--vertex N` to pick another. The result is saved in `chempots.json`.

It also saves the relaxed cell of your material to `structure/<name>_relaxed.cif` and points `config.yaml`
to it (the original is kept as `structure_unrelaxed`), so step 4 cuts the slabs from the relaxed cell.
It prints how much the lattice constants changed.

If a bulk phase will not converge, you can leave it out with `--skip <phase>` (the name as printed, e.g.
`--skip C_mp-2516584`). This is safe when another phase of the same formula is still there (another carbon
polymorph, say), and the script tells you so; it warns you if the formula is left with no phase at all.
The host can never be skipped. Skipped phases are recorded in `chempots.json`.

Check the printed pressures: after a `vc-relax` they should be close to zero (within a few kbar).
Without relaxation, a few tens of kbar is normal.

It also prints the window: the range of each Δμ over the vertices. For a binary compound you can draw the
hull and the window with

```bash
python $AB/plot_chempots.py      # writes chempots_diagram.png (binary compounds only)
```

Left panel: formation energy of every bulk phase you computed, with the hull. Right panel: the Δμ plane, with
your material's line, the other phases dashed, and the window as the thick segment between the two vertices
(the reference one starred).

### 4. Choose what to compute

```bash
python $AB/04_choose_cases.py --list     # show every option
python $AB/04_choose_cases.py            # choose interactively
```

The script walks through four numbered lists and asks you to pick from each (`1,3`, `2-4` or `all`):

1. **Facets**: symmetry-distinct Miller indices of the conventional cell (`--max-index 2` for more).
2. **Terminations** of each facet. Each line shows the top atomic plane, the plane below it, and how many
   bonds the surface atoms keep. The ones with the fewest broken bonds are marked; those are usually the stable cuts.
3. **Adatom species**.
4. **Migration directions**: the two in-plane lattice vectors of the slab, with their crystal directions.
   Pick the one along your transport direction.

Or give everything on the command line:

```bash
python $AB/04_choose_cases.py --facet 1 0 0 --terminations 2,3 --species Mo,C --directions a2
```

Each combination becomes a **case** with an id like `100_t2_Mo__C__a2`
(facet 100, termination 2 with Mo on top, C adatom, moving along a2). Later scripts take case ids,
case numbers, or `--all`. You can run this step again to add more cases.

The script writes the slabs to `slabs/` and a clean-slab relaxation to `dft/<slab>/`. Run those with `pw.x`.
The bottom half of each slab is fixed and a dipole correction is included.

Useful options: `--planes 12` (exact number of atomic planes), `--thickness 15`, `--repeat 4 4`.

For a wire along a conventional lattice vector (the transport directions in Tyner et al.), use the shortcut

```bash
python $AB/04_choose_cases.py --transport a --terminations all --species all
```

`--transport a` (or `b`, `c`) builds the two facets that contain that axis (for `a`: (0 1 0) and (0 0 1); one
of them is dropped if symmetry makes them equivalent) and picks, on each, the in-plane direction along the
axis. `--facet` and `--directions` still work and override those choices; `--list` marks the matching
direction with "<- along the transport axis".

Facets are always given in the conventional cell's indices, and by default the slab's 1x1 cell is built
from the conventional cell. For an fcc metal that makes the (111) "1x1" a 2x2 cell (4 atoms per plane) and
the (100) "1x1" a c(2x2) cell. To get the usual surface-science NxN cells, add `--primitive`, which builds
from the primitive cell: `--facet 1 1 1 --primitive --repeat 3 3` is the standard 3x3 fcc(111) cell
(9 atoms per plane). Slab names then end in `p`, e.g. `111p_t1_Cu`.
Step 4 refuses to run until step 3 has saved the relaxed cell; `--unrelaxed` skips that check
(as in the self-test).

### 5. Energy map (GPU)

```bash
python $AB/05_pes.py --list-slabs      # numbered slabs, e.g. 1 100_t3_C, 2 100_t4_Mo, ...
python $AB/05_pes.py --slab 1          # every case (adatom species) of slab 1
python $AB/05_pes.py --all             # everything, one after the other
```

For each slab and adatom species, the adatom is placed on a grid over the surface cell. At each point its
x and y are held fixed while its height and the slab relax. Symmetry is used to skip equivalent points.
The clean slab is first relaxed with the MLIP (`pes/<slab>_clean.extxyz`); it does not need the DFT
relaxations from step 4. Finished maps are skipped on a rerun (`--redo` forces them).

Run it as a GPU job from the project folder, one job per slab (the cases of a slab share its clean slab).
A Slurm job array does this without typing any case names; set the range to the number of slabs:

```bash
#SBATCH --array=1-4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00

cd "$SLURM_SUBMIT_DIR"          # the project folder: submit with sbatch from there
# load modules and activate the environment here, as on the login node
AB=/path/to/SurfAdAutoNEB
export HF_HOME=/path/to/project/hf_cache   # if you set one in step 6 of the install
python $AB/05_pes.py --slab $SLURM_ARRAY_TASK_ID
```

The MLIP steps also run without a GPU (slower). To see how long they would take on given hardware, run
`python $AB/time_mlip.py --slab 1` from the project folder in a short job on that hardware: it times the
MLIP on that slab and estimates steps 5 and 7. On a CPU node, give the job one task with many cores
(e.g. `--ntasks=1 --cpus-per-task=32`); the MLIP uses all of them.

Each point starts from the relaxed clean slab. `--warm-start` starts it from the previous point's relaxed
slab instead, which is a little faster but lets a surface that one point distorted carry over to the next
points. `--save-structures` keeps every point's relaxed structure in `pes/<slab>__<adatom>_points.extxyz`
(with `i`, `j`, `E` and `flag` in each frame) so flagged points can be inspected, e.g. in `ase gui` or OVITO.
Flags: 1 = the adatom was held up by the floor below it, 2 = the relaxation did not converge,
4 = a surface atom moved more than 0.5 A. Step 6 prints how many points have each flag.

To see what the surface does at the flagged points, run `python $AB/inspect_pes.py <case>` (or `--all`)
after a `--save-structures` run. It sorts every point into ok, local (a few atoms moved near the adatom)
or sliding (the whole top plane shifted sideways together, an artefact of holding the adatom's x, y), and
draws an overview plus top and side views of the worst points in `pes/inspect/`.

For shorter jobs (e.g. to fit a 4 h queue), run one case per job instead: `--array=1-<number of cases>` and
`python $AB/05_pes.py $SLURM_ARRAY_TASK_ID` (case numbers are the order in `cases.json`). Cases of the same
slab then each relax the clean slab once, which only takes a few minutes. A job that hits its time limit can
simply be resubmitted: it continues where it stopped (finished maps, the relaxed clean slab and every
finished point of an unfinished map are kept, in `pes/<slab>__<adatom>.partial.npz`).

### 6. Migration path

```bash
python $AB/06_path.py --all
```

This finds the lowest-barrier route from the best adatom site to the same site one lattice vector along the
chosen direction. It writes `pes/<case>_route.png`. **Look at it** before going on:

- top left: the energy map with surface atoms, minima (white dots), saddle points (red crosses) and the route
- top right: energy along the route
- bottom left: adatom height
- bottom right: problem points (should be empty)

If the route passes through intermediate minima, it is split into several hops.

### 7. NEB (GPU)

```bash
python $AB/07_neb.py --slab 1          # or --all, or case ids
```

This relaxes the minima, runs a climbing-image NEB for each hop, and saves the start, saddle and end
structures in `neb/`. It prints the MLIP barrier. The same job-array script as step 5 works, with
`07_neb.py` in place of `05_pes.py`.

Surface symmetry (the same operations step 5 uses) saves work here and in step 8:

- a hop that a symmetry operation maps onto an earlier hop (forwards or backwards) has the same saddle
  energy, so it is skipped;
- a hop that symmetry maps onto itself with start and end swapped (e.g. hollow → bridge → equivalent
  hollow) has its saddle at the middle of the path. It gets one relaxation there, adatom x and y fixed,
  instead of an NEB. This is used only if the energy map also peaks at the middle of the path.

Before the NEBs, every minimum on the route is relaxed freely. A map minimum that slides more than
0.5 Å away (it was a shallow dip on the map, not a real minimum) is dropped and its two hops are joined
into one NEB. A symmetric-hop shortcut whose midpoint still pushes the adatom sideways (> 0.1 eV/Å)
falls back to a full NEB.

What was done for each hop is recorded in `neb/<case>.json` (`method`, `same_as`, `start_same_as`).
`--no-symmetry` runs a full NEB for every hop.

Before step 8, check the results:

```bash
python $AB/check_neb.py --all              # seconds, login node is fine
python $AB/check_neb.py --all --hessian    # adds the saddle-curvature test (loads the MLIP: use a short job)
```

It prints "looks fine" or a list of warnings for each case, and writes `neb/check/<case>.png` (map with
the NEB path drawn on it, the energy along the whole route from the NEBs and from the map, all
measured from the lowest minimum, top and side views of the highest saddle)
and `neb/check/<case>.txt`. It warns when a minimum wandered off the map's site, the route doesn't start
at the lowest site, the NEB didn't converge or has its maximum at an end, the band dips below its end
points or has two barriers, force remains on the saddle, the NEB and map barriers differ by more than
0.25 eV, the surface slid, the adatom sank in or a surface atom popped out, or (with `--hessian`) the
saddle has more or fewer than one downhill direction.

### 8. DFT inputs for minima and saddles

```bash
python $AB/08_dft_inputs.py --all
```

For each hop this writes, in `dft/<case>/`:

- `*_min<h>_relax.pwi`: relaxation of the minimum the hop starts from
- `*_ts<h>_relax.pwi`: the saddle point, relaxed with only the adatom's x and y fixed

Minima and hops that step 7 found equivalent to an earlier one are not written, since their energies
are identical, so the numbers `<h>` can have gaps (e.g. `min0`, `min1`, `ts0` only). Step 9 reads
whatever files are there.

Run them all with `pw.x`. With `--single-point` it also writes `*_ts<h>_scf.pwi`, a cheaper single point at the
MLIP saddle geometry (less accurate; use `09_results.py --single-point` to read those instead).

### 9. Results

```bash
python $AB/09_results.py
```

For each case:

- E_f = E(slab + adatom, lowest minimum) − E(clean slab) − μ(adatom species)
- E_m = E(highest saddle on the route) − E(lowest minimum)
- E_A = E_f + E_m

E_f and E_A depend on the chemical potentials, so the table gives them at the reference vertex and, as
"E_A window", over the whole stability window (for a binary, the metal-rich and anion-rich ends).
`results.csv` has E_f and E_A at every vertex. E_m does not depend on the chemical potentials.

`F_xy` is the in-plane force on the adatom at the DFT saddle (eV/Å, the largest over the saddles), read from
the last force block of each saddle output. A saddle slightly off its true position has an energy error of
about F²/(2k), with k the curvature (1–3 eV/Å² for a typical adatom): below ~0.1 eV/Å the saddle energy is
good to a few meV. Above 0.1 eV/Å the status says "check saddle position"; above 0.3 eV/Å it says the
saddle is misplaced, and that case needs a DFT NEB (step 10).

A case with E_f < 0 is flagged: that termination takes up adatoms by itself at those chemical potentials,
so it is not the stable surface there and E_A = E_f + E_m does not apply. Every case on such a termination
(all adatom species) is left out of the lowest E_A, which is the material's value. The table also shows
the MLIP barrier and which runs are still missing. Results go to `results.csv` (eV).

### 10. Optional: full DFT NEB check

```bash
python $AB/10_nebx_input.py 100_t2_Mo__C__a2 --hop 0
neb.x -inp dft/100_t2_Mo__C__a2/100_t2_Mo__C__a2_hop0_neb.in
```

Run this once on the hop that sets the lowest E_A to check that the cheaper route agrees.

## If a relaxation stops before converging

If a `relax` or `vc-relax` hits the step limit (`The maximum number of steps has been reached`) or the job
runs out of time, continue it from where it stopped:

```bash
python $AB/restart_relax.py bulk/MoC_host_vcrelax.pwo
pw.x -in bulk/MoC_host_vcrelax.pwi > bulk/MoC_host_vcrelax.pwo
```

This copies the last geometry (and cell) into the input, keeps every other setting and fixed-atom flag, and
keeps the old files as `.pwi.1` / `.pwo.1`. It works for bulk, slab, minimum and saddle relaxations.
Sometimes BFGS stops on its own before reaching the thresholds (`bfgs history already reset`), typically on very
flat energy surfaces such as layered carbon. The scripts accept such a run if the remaining forces are below
1.2e-3 Ry/Bohr (about 0.03 eV/Å) and, for a cell relaxation, the pressure is within 5 kbar, and print a note;
otherwise they report it so you can restart it.

If a relaxation keeps stopping, look at the energies in the output: steady decrease means it just needs
more steps (raise `nstep`); jumping up and down usually means a soft or awkward geometry worth checking by eye.

## Files in a project folder

```
config.yaml        settings                      cases.json     chosen slabs and cases
structure/         conventional cell             chempots.json  chemical potentials
bulk/              bulk phases, inputs, outputs  results.csv    final table
slabs/             slab structures               pes/           energy maps, routes, plots
dft/<slab>/        clean-slab relaxation         neb/           MLIP NEB structures
dft/<case>/        minima and saddle inputs
```

## Things to know

- **Slab size drives the cost.** Check the atom count printed in step 4 before submitting DFT jobs.
- **The map misses exchange mechanisms**, where the adatom swaps places with a surface atom. If the plot in
  step 6 shows flagged points or the adatom height drops sharply, look at that case by hand.
- **Dispersion.** With `vdw_corr: dft-d3` (the default), the QE inputs and the MLIP steps both use two-body D3
  (QE: `dftd3_threebody = .false.`; MLIP: the `torch-dftd` package). The three-body term is left out because it is
  too expensive for the MLIP on large slabs. Set `vdw_corr: null` before step 2 for plain PBE everywhere.
- **Spin-orbit coupling is not included.** Inputs are collinear spin-polarized (`nspin: 2`) or non-magnetic (`nspin: 1`).
- **Facets with very closely spaced planes** may need a different `plane_tol` in `config.yaml`.
- **Do not mix settings.** Every energy in E_f comes from a different run, so cutoff, pseudopotentials,
  smearing and spin must be the same everywhere. Change them in `config.yaml` before step 2, not afterwards.
