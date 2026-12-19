# To do: add the paper's mesh quality metrics to our evaluation

The Maeda/Haehn/Rampersad paper (`../references/fixmesh.pdf`, Table 1)
compares repair methods with the metrics below. Our current evaluation
script, `eval/compare_outputs.py`, reports faces, components, watertight,
crossings, deviation and "% lost", but none of these quality metrics. We
want the same metrics as the paper, so push_apart results line up with its
tables.

## Metrics to add

All are reported as the **mean over the whole output mesh**, except intact
vertices.

| Metric | What it measures | Best value | Source |
|---|---|---|---|
| Aspect ratio | Longest edge divided by shortest | 1 | PyVista/VTK |
| Condition | Condition number of the weighted Jacobian | 1 | PyVista/VTK |
| Maximum angle | Largest angle in each triangle | 60° | PyVista/VTK |
| Minimum angle | Smallest angle in each triangle | 60° | PyVista/VTK |
| Angle deviation | How far the triangle angles are from 60° | 0° | computed by hand |
| Scaled Jacobian | How far each triangle is from the ideal shape | 1 | PyVista/VTK |
| Displacement | How far vertices moved from input to output | 0 | computed by hand |
| Intact vertices (%) | Share of vertices kept unchanged from the input | 100 | computed by hand |

The paper's tables also list: number of vertices, number of faces, number of
intersecting faces, volume and surface area. Add vertices, volume and area
(we already have faces and crossings).

## What already exists

Kenichi's old code in `eval/utils.py` already computes every one of these:

- `_evaluate_aspect_ratio`, `_evaluate_condition`, `_evaluate_max_angle`,
  `_evaluate_min_angle`, `_evaluate_scaled_jacobian`: each calls
  `pvmesh.compute_cell_quality(...)` and takes the mean
- `_evaluate_angle_deviation`
- `_evaluate_displacement`: nearest-vertex distance, both directions, mean
- `_evaluate_intact_vertices2`: vertices that match after rounding to 4 decimals
- `full_evaluation2`: builds the whole table for 5 methods

PyVista (0.44.2) is installed in `pymesh_env`, so nothing new needs installing.

## Steps

- [ ] **New module `eval/metrics.py`.** Copy the metric functions out of
  `eval/utils.py` rather than importing it. `utils.py` is 1,500 lines of
  old visualisation and repair code, and its imports pull in a lot.
- [ ] **One PyVista conversion per mesh.** Build the `pv.PolyData` once and
  reuse it for all five quality measures.
- [ ] **Vectorise angle deviation.** The old version loops over every face in
  Python. That's fine for the paper's ~2k-face spheres but very slow on our
  brain meshes, which have hundreds of thousands of faces. Compute all the
  angles with numpy at once. Bonus: max/min angle could come from the same
  arrays as a cross-check against VTK.
- [ ] **Decide on intact vertices.**
  - The old code rounds to 4 decimals. That makes sense in metres, but our
    meshes are in mm. Use a tolerance tied to the mesh instead, e.g. a KD-tree
    match within 1e-6 × median edge length.
  - The paper describes it as a share of the *output's* vertices, but the code
    divides by the *original's* vertex count. Pick one and say which in the
    output. Dividing by the original matches the code and the paper's numbers.
- [ ] **Decide on displacement.** The paper uses nearest vertex to nearest vertex,
  both directions, averaged. `compare_outputs.py` already reports a one-way
  "mean dev". Keep both, but label the paper's one "displacement" so the two
  aren't confused.
- [ ] **Add the columns to `eval/compare_outputs.py`.** Show vertices, volume,
  area and the eight metrics for the original as well as each output, like the
  paper's "Original" column. The table is getting wide, so consider a second
  table (quality) under the existing one (health/deviation), or a `--quality`
  flag.
- [ ] **Two-surface case.** For GM + WM runs, report the metrics per surface,
  not pooled, so a bad WM doesn't hide in the GM numbers.
- [ ] **Sanity test.** Add `tests/test_metrics.py`. On an equilateral triangle,
  aspect ratio, condition and scaled Jacobian should be 1, angles 60°,
  deviation 0. A mesh compared with itself should give 0 displacement and
  100% intact.
- [ ] **Run it.** Use `examples/both_factor_0.stl` and `both_factor_2.stl`.
  Write into new output folders and keep the old results for comparison.
- [ ] **Docs.** Add the quality table to `docs/methods_comparison.md`, and to
  the paper's results section if we use it there.

## Watch out for

- **VTK's "aspect ratio" for triangles isn't literally longest ÷ shortest
  edge.** VTK (Verdict) uses a formula based on the longest edge, the
  perimeter and the area, which is also 1 for an equilateral triangle. The
  paper's one-line description is a simplification. When writing it up, say
  "VTK triangle aspect ratio" or cite Verdict, so a reviewer doesn't recompute
  it the other way and get different numbers.
- **Means hide bad triangles.** For FEM the worst elements matter most. Report
  the max aspect ratio and the min angle (or the 1st/99th percentile) next to
  the means. This goes beyond the paper, but it's cheap and makes the case
  for push_apart stronger.
- **Volume on an open or multi-component mesh.** Use `abs(volume)` as the old
  `full_evaluation_before_after` does, and only trust it when the mesh is
  watertight. We already print watertight.
