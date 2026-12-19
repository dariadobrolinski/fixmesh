# Repair methods

Results are on `examples/both_factor_0.stl`.

| | Kenichi | Cut | Push apart |
|---|---|---|---|
| **File** | `methods/kenichi.py` (baseline) | `methods/cut.py` | `methods/push_apart.py` |
| **Crossing faces** | Deleted, once | Deleted, repeated until none are left | Not deleted: pushed back into their own gyrus, a little at a time |
| **Cut-off gyri** | Thrown away | Reattached if big enough | None (nothing is cut) |
| **Holes** | Filled by PyMeshFix | Filled by PyMeshFix, then subdivided and smoothed | None (only if a few crossings are left at the end, the cut method handles those) |
| **Touching walls** | Not handled | Not handled | Nudged apart until there's a small gap |
| **Crossings left** | 1,213 | 0 | 0 |

**Why the cut method fills the sulcus:** it reattaches cut-off gyri.
When a gyrus gets cut loose, PyMeshFix joins it back to the brain by
stretching a big skin of flat triangles from the gyrus to the edge of the
hole, and that skin covers the sulcus. Smoothing then rounds the skin off,
which is why it looks puffy. Kenichi's method throws cut-off gyri away, so
nothing gets stretched across. Tested by elimination: with smoothing off
and only one cut (like Kenichi's), the flat skin is still there; the only
thing left that differs from Kenichi's is the reattachment.

**Why push apart doesn't:** it never deletes the walls. It moves them apart
slightly, so the fold keeps its depth and just gets a little wider.

## How push apart works

When two walls of a sulcus cross, the cut method deletes them and patches
the hole, which flattens the sulcus. Push apart doesn't delete anything.

1. Find the triangles that cross each other.
2. Move them a tiny step back into their own gyrus, so both walls back away
   from each other.
3. Let the nearby surface move a little too, so it bends smoothly instead of
   denting.
4. Repeat until nothing crosses.
5. Keep nudging any walls that are touching until there's a small gap, so
   they don't look merged.
6. If a few crossings are still left, cut just those.

The fold keeps its depth and only gets a little wider.

## Several surfaces (gray matter and white matter)

`methods/push_apart_multi.py` runs push apart on several surfaces at once, so
the crossings between them (white matter poking through gray matter) are fixed
as well as each surface's own. Test case: `factor_0` gray matter with the
MNL017 white matter.

| Step | What happens | Crossings (factor_0, WM-only run) |
|---|---|---|
| Start | WM sticks out through GM in many places | 27,946 |
| Push apart | Both walls back away (WM inward, GM outward). Stalls when a wall has nowhere left to go | 4,695 |
| Trim (`methods/trim.py`) | Slice off only the part of the WM that still sticks out, inside boxes around the crossings | 6 |
| Nudge | Move the last few faces inward in tiny steps | 0 |

**Why the push stalls.** About 40% of what is left is two places at the back
of the head where the gray matter surface is about 3 mm short of the white
matter (a large area, not a thin sliver), and about 30% is one thin sheet along
the midline. Moving walls further does not help: the gray matter has no room
outward (the opposite wall is right there) and the white matter is too thin to
shrink without folding into itself.

**Why trim instead of cut.** `cut_repair` deletes the crossing faces and fills
the holes. White matter is joined across the two hemispheres, and cutting at
those joins tears it apart: in a test it lost 59% of its volume. Trimming
removes only the part that sticks out (2.8% of the volume here) and leaves
everything away from the crossings exactly as it was. The white matter
does end up as three pieces (two hemispheres and the brainstem), because the
joins between them pass through the gray matter surface; with two separate gray
matter hemispheres there is no way to keep them joined and have zero crossings.
