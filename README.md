# fixmesh

Repair triangle surfaces that cross themselves or each other, without
losing their shape.

[Try the interactive viewer](https://dariadobrolinski.me/fixmesh/viewer/): drag between before and after.

Head models for simulation are made of several closed surfaces, one per
tissue (white matter, gray matter, CSF, bone, skin). Meshing tools such as
TetGen need these surfaces to be clean: no surface may cross itself, and no
two surfaces may cross each other. Surfaces made from scans or by smoothing
often break both rules. The usual repair deletes the crossing triangles and
patches the holes. In the brain this flattens the folds (sulci), because the
two walls of a fold are exactly what crosses.

fixmesh repairs crossings by **pushing the walls apart** instead of cutting
them. It works on one surface or on many at once, and it always finishes
with **0 crossings**: if the push can't clear everything, a fallback can,
and a final check raises an error rather than save a result that still
crosses.

This project builds on [Kenichi Maeda's fixmesh](https://github.com/kenichi-maeda/fixmesh).
His original cut repair is kept as a baseline for comparison.

## How it works

1. **Push apart.** Find the triangles that cross. Move their corners a small
   step back to their own side: inward for a self-crossing, and for two
   nested surfaces the inner one inward and the outer one outward. Nearby
   corners move a little too, so the surface bends smoothly instead of
   denting. Repeat.
2. **Smaller steps when it stalls.** When the crossing count stops dropping,
   go back to the best state so far and halve the step. A last stage with
   smoothing off clears the few thin overlaps that are left.
3. **Fallback.** Whatever the push can't separate within the movement limit
   (3 mm by default) is removed locally:
   - several surfaces: trim off just the part of the inner surface that still
     sticks out through the outer one, near the crossings only;
   - one surface: cut the leftover crossing triangles and patch the holes.
4. **Hard check.** Count crossings across every pair of surfaces. If any are
   left, raise an error and save the files with `.NOT_CLEAN` in their names.

The push neither adds nor removes triangles, so each surface keeps its own
mesh and the folds keep their depth. See
[docs/methods_comparison.md](docs/methods_comparison.md) for results and for
why cutting fills in the sulci.

## Methods

| Method | File | Use |
|---|---|---|
| `push_apart_multi_repair` | `fixmesh/methods/push_apart_multi.py` | Main method: one or more surfaces |
| `push_apart_repair` | `fixmesh/methods/push_apart.py` | Shortcut for a single surface |
| `trim_inner_surface` | `fixmesh/methods/trim.py` | Fallback for several surfaces |
| `cut_repair` | `fixmesh/methods/cut.py` | Fallback for one surface: cut leftovers, patch holes |
| `kenichi_cut_repair` | `fixmesh/methods/kenichi.py` | Baseline only: the original cut repair |

## Installation

PyMesh has no build on PyPI (the `pymesh` package there is unrelated), so it
has to be built from source. Follow
[PyMesh_Installation_Guide.md](PyMesh_Installation_Guide.md), then create the
conda environment and install fixmesh into it:

```bash
git clone https://github.com/dariadobrolinski/fixmesh.git
cd fixmesh
conda env create -f pymesh_env.yml
conda activate pymesh_env
pip install -e . --no-deps
```

`--no-deps` keeps pip from replacing the PyMesh you built.

## Command line

`pip install -e .` adds the `push_apart` command.

```bash
push_apart brain.stl                     # saves push_apart_brain.stl next to it
push_apart brain.stl -o results/         # saves results/push_apart_brain.stl
push_apart gm.stl wm.stl -o results/     # several surfaces: also fixes crossings between them
push_apart gm.stl wm.stl -f csf.stl -o results/   # csf.stl is checked but never moves
push_apart brain.stl -l 2 -s 0.1         # move at most 2 mm, 0.1 mm per step
push_apart brain.stl -g                  # one surface: leave a 0.25 mm gap between touching walls
push_apart -h                            # all options
```

Useful options:

| Option | What it does |
|---|---|
| `-o PATH` | Output folder (needed for several surfaces), or a file name for one surface |
| `-s MM`, `-l MM` | Step per round (default 0.2) and total movement limit (default 3) |
| `-e` | Measure `-s` and `-l` in triangle edge lengths instead of mm |
| `-f FILE` | Freeze a surface: it is checked but never moves, and isn't saved. Can repeat |
| `--guard-self` | Undo any push that makes a surface cross itself (always on for several surfaces) |
| `--no-push` | Skip the push and run only the fallback |
| `--no-trim`, `--no-cut` | Turn the fallback off (the result may then not be clean) |
| `-v` | Print every round |

The crossing counts at the start, after the push and at the end are saved as `push_apart_stats.json` next to the outputs.

## Python

```python
import pymesh
import fixmesh

# One surface
brain = pymesh.load_mesh("brain.stl")
fixed = fixmesh.push_apart_repair(brain, output_path="push_apart_brain.stl")

# Several surfaces; CSF is frozen
gm, wm, csf = (pymesh.load_mesh(p) for p in ("gm.stl", "wm.stl", "csf.stl"))
gm_fixed, wm_fixed, csf_same = fixmesh.push_apart_multi_repair(
    [gm, wm, csf], names=["gm", "wm", "csf"], fixed=[2])
gm_fixed.export("gm_fixed.stl")
wm_fixed.export("wm_fixed.stl")
```

Results are `trimesh.Trimesh` objects, one per input surface in the same
order; frozen surfaces come back unchanged.

## Tests

```bash
python -m pytest tests
```

The tests use small synthetic cases (nested and side-by-side spheres,
a sphere through a cube; see `tests/data/`) and check that every run ends at
0 crossings.

## Evaluation

Scripts in `eval/` (run with the `pymesh_env` Python):

| Script | What it does |
|---|---|
| `run_methods.py` | Run `kenichi`, `cut` and `push_apart` on a mesh, each into its own file |
| `compare_outputs.py` | Faces, components, crossings left, and how much of the surface (and of the deep sulci) was lost |
| `check_crossings.py` | Count crossings between every pair of saved surfaces, independent of the repair code |
| `run_paper_methods.py` | Run the baselines from the Maeda/Haehn/Rampersad comparison (PyMeshFix, PyMesh, MeshLib, SurfaceNets, LocalRemesh) |
| `crop_self_crossings.py`, `crop_pair_crossings.py` | Cut out just the crossing regions, before and after, for viewing |
| `make_scirun_network.py`, `make_scirun_compare.py` | Build SCIRun networks to view surfaces, or before/after versions side by side |
| `split_smesh.py` | Split a TetGen `.smesh` into one STL per surface |

## Interactive viewer

**Live: https://dariadobrolinski.me/fixmesh/viewer/**

`viewer/` is a static web page (three.js) that compares meshes before and
after repair. Drag the line to wipe between the two sides. It shows the whole
brain with each method, and gray + white matter sliced open. To run it
locally:

```bash
python3 -m http.server 8765 --directory viewer
```

Then open http://localhost:8765. The meshes in `viewer/data/` are made with
`eval/export_viewer_data.py` from the factor_0 results in `examples/outputs/`.

## Acknowledgement

Based on Kenichi Maeda's fixmesh. Parts of the code were written with help
from Claude (Anthropic).
