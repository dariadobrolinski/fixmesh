"""Cut out just the self-crossing regions of a surface, before and after a
repair, so a viewer can show the crossings and nothing else.

Writes three files to the output folder (which must be new):
    crossings_before.stl  the faces of BEFORE that cross the surface itself
    region_before.stl     BEFORE's faces within --radius of those faces
    region_after.stl      AFTER's faces within --radius of those same faces

The region is picked by position, not by face number, because a repair
may add or remove faces.

To run:
python eval/crop_self_crossings.py BEFORE.stl AFTER.stl OUT_DIR [--radius 2]
"""
import argparse
import os

import numpy as np
import pymesh
from scipy.spatial import cKDTree


def _load(path):
    mesh, _ = pymesh.remove_duplicated_vertices(pymesh.load_mesh(path))
    return np.asarray(mesh.vertices, dtype=float), np.asarray(mesh.faces)


def _save(path, vertices, faces):
    used = np.unique(faces)
    remap = np.full(len(vertices), -1)
    remap[used] = np.arange(len(used))
    pymesh.save_mesh(path, pymesh.form_mesh(vertices[used], remap[faces]))


def _near(vertices, faces, tree, radius):
    """Faces with any corner within `radius` of a point in `tree`."""
    distance, _ = tree.query(vertices, distance_upper_bound=radius)
    return np.isfinite(distance)[faces].any(axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("before")
    parser.add_argument("after")
    parser.add_argument("output")
    parser.add_argument("--radius", type=float, default=2.0,
                        help="how far around the crossings to keep (mesh units)")
    args = parser.parse_args()
    if os.path.exists(args.output):
        parser.error(f"{args.output} exists; pick a new folder")

    vb, fb = _load(args.before)
    va, fa = _load(args.after)
    pairs = np.asarray(pymesh.detect_self_intersection(pymesh.form_mesh(vb, fb)))
    crossing = np.unique(pairs)
    print(f"before: {len(pairs):,} crossing pairs on {len(crossing):,} faces")
    # Sample the crossing faces at corners and centroids.
    points = np.vstack([vb[np.unique(fb[crossing])], vb[fb[crossing]].mean(1)])
    tree = cKDTree(points)

    os.makedirs(args.output)
    _save(os.path.join(args.output, "crossings_before.stl"), vb, fb[crossing])
    keep_b = _near(vb, fb, tree, args.radius)
    keep_a = _near(va, fa, tree, args.radius)
    _save(os.path.join(args.output, "region_before.stl"), vb, fb[keep_b])
    _save(os.path.join(args.output, "region_after.stl"), va, fa[keep_a])
    left = len(pymesh.detect_self_intersection(pymesh.form_mesh(va, fa[keep_a])))
    print(f"region: {keep_b.sum():,} faces before, {keep_a.sum():,} after; "
          f"crossings left in the after region: {left:,}")


if __name__ == "__main__":
    main()
