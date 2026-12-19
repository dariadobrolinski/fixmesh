"""
Run the five repair methods from the Maeda/Haehn/Rampersad comparison paper
(PyMeshFix, PyMesh, MeshLib, SurfaceNets, LocalRemesh) on one mesh, each in
its own process so one crash or out-of-memory doesn't stop the rest.

Writes <output_dir>/<method>.stl and <method>.log, plus summary.md with
faces, components, crossings left and run time for each method.

Voxel size for MeshLib and SurfaceNets is 1/4 of the median edge length,
as in the paper.

To run:
python eval/run_paper_methods.py <input.stl> --output-dir <new folder>
    [--methods pymeshfix pymesh meshlib surfacenets localremesh]
    [--timeout SECONDS]   per method, default 7200
"""

import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METHODS = ["pymeshfix", "pymesh", "meshlib", "surfacenets", "localremesh"]


def _median_edge_length(mesh):
    import numpy as np
    faces, verts = mesh.faces, mesh.vertices
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    return float(np.median(np.linalg.norm(
        verts[edges[:, 0]] - verts[edges[:, 1]], axis=1)))


def _polydata_to_pymesh(poly):
    import pymesh
    poly = poly.triangulate()
    faces = poly.faces.reshape(-1, 4)[:, 1:]
    return pymesh.form_mesh(poly.points, faces)


def run_one(method, input_path, out_path):
    """Run a single method and save its result (called in a subprocess)."""
    sys.path.insert(0, ROOT)
    import pymesh
    from fixmesh import self_intersections as si

    mesh = pymesh.load_mesh(input_path)
    mesh, _ = pymesh.remove_duplicated_vertices(mesh)
    voxel = _median_edge_length(mesh) / 4
    print(f"input: {mesh.num_vertices:,} vertices, {mesh.num_faces:,} faces, "
          f"voxel size {voxel:.4f}", flush=True)

    start = time.time()
    if method == "pymeshfix":
        result = si.fix_with_pymeshfix(mesh)
    elif method == "pymesh":
        result = si.fix_with_pymesh(mesh)
    elif method == "meshlib":
        result = si.fix_with_meshlib(input_path, voxel_size=voxel)
    elif method == "surfacenets":
        result = _polydata_to_pymesh(si.fix_with_surfaceNet(mesh, voxel_size=voxel))
    elif method == "localremesh":
        # 2.4e-2 is the value the paper's code (eval/utils.py remesh) used;
        # the wrapper's default of 2.4 would make the target edge longer
        # than the whole region.
        result = si.fix_with_localRemesh(mesh, detail=2.4e-2)
    else:
        raise ValueError(method)
    print(f"repair took {time.time() - start:.1f}s", flush=True)
    pymesh.save_mesh(out_path, result)
    print(f"saved {out_path}", flush=True)


def _summary_row(method, out_path, seconds, status):
    if status != "ok":
        return f"| {method} | - | - | - | - | {seconds:.0f} | {status} |"
    import pymesh
    mesh = pymesh.load_mesh(out_path)
    mesh, _ = pymesh.remove_duplicated_vertices(mesh)
    crossings = len(pymesh.detect_self_intersection(mesh))
    return (f"| {method} | {mesh.num_vertices:,} | {mesh.num_faces:,} | "
            f"{mesh.num_surface_components} | {crossings:,} | {seconds:.0f} | ok |")


def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("input")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--timeout", type=float, default=7200)
    parser.add_argument("--only", choices=METHODS, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.only:  # child process
        run_one(args.only, args.input, os.path.join(args.output_dir, f"{args.only}.stl"))
        return

    if os.path.exists(args.output_dir) and os.listdir(args.output_dir):
        parser.error(f"{args.output_dir} is not empty; pick a new folder")
    os.makedirs(args.output_dir, exist_ok=True)

    rows = []
    for method in args.methods:
        out_path = os.path.join(args.output_dir, f"{method}.stl")
        log_path = os.path.join(args.output_dir, f"{method}.log")
        print(f"== {method} ...", flush=True)
        start = time.time()
        with open(log_path, "w") as log:
            try:
                proc = subprocess.run(
                    [sys.executable, os.path.abspath(__file__), args.input,
                     "--output-dir", args.output_dir, "--only", method],
                    stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout)
                status = "ok" if proc.returncode == 0 and os.path.exists(out_path) \
                    else f"failed (exit {proc.returncode}, see log)"
            except subprocess.TimeoutExpired:
                status = f"timed out after {args.timeout:.0f}s"
        seconds = time.time() - start
        print(f"== {method}: {status} in {seconds:.0f}s", flush=True)
        rows.append(_summary_row(method, out_path, seconds, status))

    import pymesh
    original = pymesh.load_mesh(args.input)
    original, _ = pymesh.remove_duplicated_vertices(original)
    lines = [f"# Paper methods on `{args.input}`", "",
             "| method | vertices | faces | components | crossing pairs | seconds | status |",
             "|---|---|---|---|---|---|---|",
             f"| original | {original.num_vertices:,} | {original.num_faces:,} | "
             f"{original.num_surface_components} | "
             f"{len(pymesh.detect_self_intersection(original)):,} | - | - |"] + rows
    with open(os.path.join(args.output_dir, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
