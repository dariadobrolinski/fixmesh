"""Cut out just the regions where two surfaces cross each other, before and
after a repair, so a viewer can show the crossings and nothing else.

Writes to the output folder (which must be new):
    crossings_before_a.stl  faces of A_BEFORE that cross B_BEFORE
    crossings_before_b.stl  faces of B_BEFORE that cross A_BEFORE
    region_before_a.stl     A_BEFORE's faces within --radius of the crossings
    region_before_b.stl     the same for B_BEFORE
    region_after_a.stl      A_AFTER's faces within --radius of the same spots
    region_after_b.stl      the same for B_AFTER

Regions are picked by position, not face number, because a repair may add or
remove faces.

To run:
python eval/crop_pair_crossings.py A_BEFORE B_BEFORE A_AFTER B_AFTER OUT_DIR \
    [--radius 2]
"""
import argparse
import os

import numpy as np
import pymesh
from scipy.spatial import cKDTree

from crop_self_crossings import _load, _near, _save


def _between(a, b):
    """Face index pairs (in a, in b) where a and b cross each other."""
    (va, fa), (vb, fb) = a, b
    both = pymesh.form_mesh(np.vstack([va, vb]), np.vstack([fa, fb + len(va)]))
    pairs = np.sort(np.asarray(pymesh.detect_self_intersection(both)), axis=1)
    pairs = pairs[(pairs[:, 0] < len(fa)) & (pairs[:, 1] >= len(fa))]
    return pairs[:, 0], pairs[:, 1] - len(fa)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for name in ("a_before", "b_before", "a_after", "b_after", "output"):
        parser.add_argument(name)
    parser.add_argument("--radius", type=float, default=2.0,
                        help="how far around the crossings to keep (mesh units)")
    args = parser.parse_args()
    if os.path.exists(args.output):
        parser.error(f"{args.output} exists; pick a new folder")

    ab, bb = _load(args.a_before), _load(args.b_before)
    aa, ba = _load(args.a_after), _load(args.b_after)
    in_a, in_b = _between(ab, bb)
    print(f"before: {len(in_a):,} crossing pairs")
    ca, cb = np.unique(in_a), np.unique(in_b)
    points = np.vstack([ab[0][ab[1][ca]].mean(1), bb[0][bb[1][cb]].mean(1),
                        ab[0][np.unique(ab[1][ca])], bb[0][np.unique(bb[1][cb])]])
    tree = cKDTree(points)

    os.makedirs(args.output)
    out = lambda name: os.path.join(args.output, name)
    _save(out("crossings_before_a.stl"), ab[0], ab[1][ca])
    _save(out("crossings_before_b.stl"), bb[0], bb[1][cb])
    for tag, (v, f) in (("before_a", ab), ("before_b", bb),
                        ("after_a", aa), ("after_b", ba)):
        keep = _near(v, f, tree, args.radius)
        _save(out(f"region_{tag}.stl"), v, f[keep])
        print(f"region_{tag}: {keep.sum():,} faces")
    print(f"after: {len(_between(aa, ba)[0]):,} crossing pairs (whole surfaces)")


if __name__ == "__main__":
    main()
