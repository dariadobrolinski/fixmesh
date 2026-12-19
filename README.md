# fixmesh

This is a tool where you can try different 3D mesh repair methods. It wraps multiple mesh processing libraries such as PyMesh, PyMeshFix, MeshLib, and more.


## Installation

See `PyMesh_Installation_Guide.md` for PyMesh installation. After creating a conda environment, install all requried libraries specified in `pymesh_env.yml`.

```bash
git clone https://github.com/yourusername/fixmesh.git
cd fixmesh
```

## Repair methods

```python
result = fixmesh.cut_repair(mesh)          # cut the crossing faces and patch the holes
result = fixmesh.push_apart_repair(mesh)   # push crossing walls apart instead of cutting
results = fixmesh.push_apart_multi_repair([gm, wm])  # several surfaces, ends at 0 crossings
```

See `docs/methods_comparison.md` for how the methods compare.

## Command line

Install the `push_apart` command into the conda environment once (with
`pymesh_env` active; `--no-deps` keeps pip from replacing the source-built
PyMesh):

```bash
pip install -e . --no-deps
```

Then:

```bash
push_apart brain.stl                    # saves push_apart_brain.stl next to it
push_apart brain.stl -o results/        # saves results/push_apart_brain.stl
push_apart brain.stl -o results/fixed.stl  # one surface only: saves exactly there
push_apart gm.stl wm.stl -o results/    # several surfaces: fixes crossings between them too
push_apart brain.stl -l 2 -s 0.1        # 2 mm limit, 0.1 mm step
push_apart brain.stl -g                 # also leave a 0.25 mm gap between touching walls
push_apart brain.stl --no-cut           # don't cut crossings that are left over
push_apart -h                           # all options
```

One command handles one surface or several. When the crossing count stalls,
the step is halved (down to `--min-step`) from the best state so far, then a
last smoothing-free stage clears what is left; `--no-step-down` turns this off.
`-g` and cutting leftovers work on a single surface only.

## Documentation
See https://kenichi-maeda.github.io/fixmesh/.

## Visualization
See https://kenichi-maeda.github.io/meshViewer/. (Merging Neighboring Meshes)<br>
See https://kenichi-maeda.github.io/meshViewer2/ (Detaching Enclosed Meshes)<br>
See https://kenichi-maeda.github.io/meshViewer3/ (Detaching Neighboring Meshes).

## Acknowledgement
I received assistance from ChatGPT for coding.
