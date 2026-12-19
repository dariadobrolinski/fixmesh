"""Split a TetGen .smesh (all surfaces in one file, one boundary marker per
surface) into one STL per marker.

To run:
python eval/split_smesh.py <surfaces.smesh> <output folder>
"""
import os
import sys

import numpy as np
import trimesh


def main():
    path, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    with open(path) as handle:
        lines = [line.split() for line in handle
                 if line.strip() and not line.lstrip().startswith("#")]
    count = int(lines[0][0])
    nodes = np.array([[float(x) for x in row[1:4]]
                      for row in lines[1:count + 1]])
    first = int(lines[1][0])               # 0- or 1-based numbering
    facets = int(lines[count + 1][0])
    rows = lines[count + 2:count + 2 + facets]
    faces = np.array([[int(x) - first for x in row[1:4]] for row in rows])
    markers = np.array([int(row[4]) if len(row) > 4 else 0 for row in rows])
    if any(int(row[0]) != 3 for row in rows):
        raise SystemExit("only triangle facets are supported")
    for marker in np.unique(markers):
        mesh = trimesh.Trimesh(nodes, faces[markers == marker])
        mesh.remove_unreferenced_vertices()
        name = os.path.join(out, f"surface_{marker}.stl")
        mesh.export(name)
        print(f"marker {marker}: {len(mesh.faces):,} faces, closed "
              f"{mesh.is_watertight}, volume {abs(mesh.volume):,.0f}, "
              f"bounds {np.round(mesh.bounds, 1).tolist()} -> {name}")


if __name__ == "__main__":
    main()
