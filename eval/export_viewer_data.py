"""Export the meshes the web viewer (viewer/) shows, as small binary files.

Whole surfaces are decimated so the files stay small; the crossing
triangles are kept at full resolution. Crossing triangles are found again
here (pymesh), not taken from the repair logs, and saved as a separate mesh
so the viewer can draw them in red.

Each mesh is written as <name>.bin:
    uint32 vertex count, uint32 face count,
    float32 x,y,z per vertex, uint32 a,b,c per face
and viewer/data/scenes.json lists the scenes, their meshes and stats.

To run (paths are the factor_0 results in examples/outputs):
python eval/export_viewer_data.py --out viewer/data
"""
import argparse
import json
import os

import numpy as np
import pymesh
import trimesh

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EX = os.path.join(ROOT, "examples")
OUT = os.path.join(EX, "outputs")

# Cool grays for tissue, so the red crossings stand out.
GRAY_MATTER, WHITE_MATTER, RED = "#93a9c4", "#f2f2ee", "#ff3b3b"
WIDEN_RINGS = 2  # crossing marks are drawn this many triangle rings wider


def load(path):
    m = trimesh.load(path, process=False, force="mesh")
    m.merge_vertices()
    return m


def crossing_faces(meshes):
    """Indices of the crossing faces in each mesh, counting crossings of each
    mesh with itself and with every other one."""
    verts, faces, labels, offset = [], [], [], 0
    for k, m in enumerate(meshes):
        verts.append(m.vertices)
        faces.append(m.faces + offset)
        labels.append(np.full(len(m.faces), k))
        offset += len(m.vertices)
    labels = np.concatenate(labels)
    merged = pymesh.form_mesh(np.vstack(verts), np.vstack(faces))
    pairs = pymesh.detect_self_intersection(merged)
    hit = np.unique(pairs.ravel()) if len(pairs) else np.array([], int)
    starts = np.cumsum([0] + [len(m.faces) for m in meshes])
    return [hit[(hit >= starts[k]) & (hit < starts[k + 1])] - starts[k]
            for k in range(len(meshes))], len(pairs)


def widen(mesh, bad, rings=WIDEN_RINGS):
    """The crossing faces plus `rings` rings of faces around them. Crossings
    are thin slivers along a line, too thin to see on a whole brain."""
    hit = np.zeros(len(mesh.faces), bool)
    hit[bad] = True
    for _ in range(rings):
        near = np.zeros(len(mesh.vertices), bool)
        near[mesh.faces[hit].ravel()] = True
        hit = near[mesh.faces].any(axis=1)
    return np.nonzero(hit)[0]


def split(mesh, bad):
    """(mesh without the bad faces, mesh of just the bad faces)."""
    keep = np.ones(len(mesh.faces), bool)
    keep[bad] = False
    sub = lambda mask: mesh.submesh([np.nonzero(mask)[0]], append=True,
                                    repair=False) if mask.any() else None
    return sub(keep), sub(~keep)


def write(mesh, path):
    v = np.asarray(mesh.vertices, np.float32)
    f = np.asarray(mesh.faces, np.uint32)
    with open(path, "wb") as out:
        out.write(np.array([len(v), len(f)], np.uint32).tobytes())
        out.write(v.tobytes())
        out.write(f.tobytes())
    return os.path.basename(path)


class Scene:
    def __init__(self, out, key, title, center):
        self.out, self.key, self.title = out, key, title
        self.center = np.asarray(center, float)
        self.views = []

    slice = None
    view = None  # direction the camera starts from

    def json(self):
        return {"key": self.key, "title": self.title, "slice": self.slice, "view": self.view,
                "center": self.center.round(3).tolist(), "views": self.views}


def whole(scene, name, surfaces, note, stats, faces=120_000):
    """A view of whole surfaces: each one decimated for the web, with its
    crossing faces (found at full resolution) widened, in red."""
    bad, _ = crossing_faces([m for _, m, _ in surfaces])
    layers = []
    for k, (label, mesh, color) in enumerate(surfaces):
        clean, red = split(mesh, widen(mesh, bad[k]) if len(bad[k]) else bad[k])
        stem = f"{scene.key}_{name}_{k}"
        layers.append({"label": label, "color": color,
                       "file": write(decimate(clean, faces), os.path.join(scene.out, stem + ".bin"))})
        if red is not None:
            layers.append({"label": label + " crossings", "color": RED, "crossing": True,
                           "file": write(red, os.path.join(scene.out, stem + "_x.bin"))})
    n_red = int(sum(len(b) for b in bad))
    print(f"  {scene.key}/{name}: {n_red} crossing faces")
    scene.views.append({"name": name, "note": note, "layers": layers,
                        "crossing_faces_in_view": n_red, "stats": stats})


def overview(out):
    """The single brain surface: input, the two cut methods, and push_apart."""
    runs = os.path.join(OUT, "self_x_v2", "factor_0")
    meshes = {"before": load(os.path.join(EX, "push_apart", "original", "both_factor_0.stl")),
              "kenichi": load(os.path.join(runs, "kenichi.stl")),
              "cut": load(os.path.join(runs, "cut.stl")),
              "push_apart": load(os.path.join(runs, "push_apart.stl"))}
    # Numbers from compare_outputs.py on the whole brain (self_x_v2/factor_0/compare.md).
    table = {"before": ("49,851", "0%"), "kenichi": ("1,213", "6.78%"),
             "cut": ("0", "7.19%"), "push_apart": ("0", "0.65%")}
    notes = {
        "before": "Every red triangle passes through another part of the same "
                  "surface, mostly where the two walls of a fold meet.",
        "kenichi": "Kenichi's cut deletes the crossing triangles once and fills "
                   "the holes. Some crossings are left, and filled folds lose depth.",
        "cut": "Cutting until clean leaves no crossings, but the patches stretch "
               "across the folds and fill them in.",
        "push_apart": "push_apart moves the walls apart instead of cutting them: "
                      "no crossings, and the folds keep their depth.",
    }
    o = Scene(out, "overview", "Whole brain", meshes["before"].vertices.mean(0))
    for name, mesh in meshes.items():
        x, lost = table[name]
        whole(o, name, [("brain", mesh, GRAY_MATTER)], notes[name],
              {"Crossings": x, "Deep folds lost": lost})
    return o


def decimate(mesh, faces):
    import pyvista as pv
    poly = pv.PolyData(mesh.vertices, np.hstack(
        [np.full((len(mesh.faces), 1), 3), mesh.faces]).ravel())
    poly = poly.decimate_pro(1 - faces / len(mesh.faces), preserve_topology=True)
    f = poly.faces.reshape(-1, 4)[:, 1:]
    return trimesh.Trimesh(poly.points, f, process=False)


def layers_two(out):
    """Gray and white matter, whole, opened already sliced down the middle so
    the white matter shows inside the gray matter."""
    gm_in = os.path.join(EX, "push_apart", "after", "aligned_tm", "push_apart_both_factor_0_aligned.stl")
    wm_in = os.path.join(os.path.dirname(ROOT),  # ../spharm-pvc, next to this repo
                         "spharm-pvc", "brains", "MNL017", "surfaces", "wm.stl")
    run = os.path.join(OUT, "full_head_local_v1", "factor_0")
    gm_b, wm_b = load(gm_in), load(wm_in)
    gm_a = load(os.path.join(run, "push_apart_push_apart_both_factor_0_aligned.stl"))
    wm_a = load(os.path.join(run, "push_apart_wm.stl"))
    s = Scene(out, "layers", "Gray + white matter", gm_b.vertices.mean(0))
    # Slice across the longest axis of the head (front to back), so the cut
    # shows gray matter wrapped around white matter.
    extent = gm_b.vertices.max(0) - gm_b.vertices.min(0)
    axis = [0, 0, 0]
    axis[int(np.argmax(extent))] = 1
    s.slice = {"axis": axis, "at": 0.5}
    gm, wm = GRAY_MATTER, WHITE_MATTER
    print("finding gray/white matter crossings...")
    whole(s, "before", [("gray matter", gm_b, gm), ("white matter", wm_b, wm)],
          "White matter (light) should sit inside gray matter, but pokes out "
          "through it in many places (red).",
          {"GM–WM crossings": "27,946"}, faces=150_000)
    whole(s, "push_apart", [("gray matter", gm_a, gm), ("white matter", wm_a, wm)],
          "push_apart moves white matter in and gray matter out; the little it "
          "can't push apart is trimmed. 86% of crossings are cleared by the push "
          "alone. Two small white matter self-crossings are left (red).",
          {"GM–WM crossings": "0", "WM self-crossings": "2"}, faces=150_000)
    return s


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default=os.path.join(ROOT, "viewer", "data"))
    out = p.parse_args().out
    os.makedirs(out, exist_ok=True)
    scenes = [overview(out), layers_two(out)]
    with open(os.path.join(out, "scenes.json"), "w") as f:
        json.dump([s.json() for s in scenes], f, indent=1)
    total = sum(os.path.getsize(os.path.join(out, n)) for n in os.listdir(out))
    print(f"wrote {len(os.listdir(out))} files, {total / 1e6:.1f} MB, to {out}")


if __name__ == "__main__":
    main()
