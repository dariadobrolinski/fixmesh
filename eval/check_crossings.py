"""Count crossings between every pair of surfaces, and of each with itself,
straight from the saved files. Independent of the repair code's own count.

To run:
python eval/check_crossings.py a.stl b.stl c.stl ...
"""
import argparse
import itertools
import os

import numpy as np
import pymesh


def _load(path):
    mesh, _ = pymesh.remove_duplicated_vertices(pymesh.load_mesh(path))
    return np.asarray(mesh.vertices, dtype=float), np.asarray(mesh.faces)


def _count(surfaces):
    vertices = np.vstack([v for v, _ in surfaces])
    offsets = np.cumsum([0] + [len(v) for v, _ in surfaces])
    faces = np.vstack([f + o for (_, f), o in zip(surfaces, offsets)])
    return len(pymesh.detect_self_intersection(
        pymesh.form_mesh(vertices, faces)))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="+")
    args = parser.parse_args()
    names = [os.path.basename(path) for path in args.paths]
    surfaces = [_load(path) for path in args.paths]
    own = [_count([surface]) for surface in surfaces]
    total = 0
    for name, count in zip(names, own):
        print(f"{name} itself: {count:,}")
        total += count
    for i, j in itertools.combinations(range(len(surfaces)), 2):
        count = _count([surfaces[i], surfaces[j]]) - own[i] - own[j]
        print(f"{names[i]} / {names[j]}: {count:,}")
        total += count
    print(f"Total: {total:,}")


if __name__ == "__main__":
    main()
