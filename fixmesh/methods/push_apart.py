"""Repair self-intersections by pushing crossing walls apart, not cutting.

In a tight sulcus the two walls cross because the fold is thinner than the
mesh can represent. Cutting deletes those walls and caps the hole, which is
where the sulcal depth goes. Here no faces are deleted: every vertex on a
crossing face is nudged a small step back into its own gyrus (against its
outward normal), the movement is spread smoothly over a few rings of
neighbors so the surface keeps its shape, and this repeats until nothing
crosses. The fold keeps its depth and only gets slightly wider.

Walls that no longer cross can still rest right against each other, which
looks merged in a viewer. An optional second phase (off by default) keeps
nudging facing walls apart until there is at least `clearance` between them.

(The push loop itself now lives in push_apart_multi, which handles one
surface or several; this module keeps the helpers it uses.)

Whatever can't be separated within the movement limit is handed to
cut_repair, so it only has to cut a small remainder. Its patches are left
as PyMeshFix makes them unless smooth_patches is on.

The last step fixes squashed triangles (three corners almost in a line).
PyMesh doesn't mind them, but TetGen takes them for crossings and stops.
Each one is flipped: it and its healthy neighbor share an edge, and drawing
the other diagonal of that four-sided shape gives two normal triangles. No
point moves. A flip that makes a face cross another is put back.
"""
import argparse
import contextlib
import io
import os
import time

import numpy as np
import open3d as o3d
import pymesh
import trimesh
from scipy import sparse
from scipy.sparse import csgraph

from .cut import _compute_median_edge_length, cut_repair


# Builds a table of which points are joined by an edge, so we know each
# point's neighbors.
def _vertex_adjacency(faces, num_vertices):
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = np.vstack([edges, edges[:, ::-1]])
    adjacency = sparse.csr_matrix(
        (np.ones(len(edges)), (edges[:, 0], edges[:, 1])),
        shape=(num_vertices, num_vertices))
    adjacency.data[:] = 1.0
    return adjacency


# Makes every triangle face the same way, and that way out. Different programs
# save triangles with different corner orders (clockwise or counter-
# clockwise), and some exports mix both within one surface. The corner order
# is what decides which way a triangle's normal points, so a mixed surface has
# normals that disagree: at a point where they cancel, the push has no
# direction, and the winding numbers trim.py uses come out wrong.
#
# Two neighboring triangles agree when they run along their shared edge in
# opposite directions. Starting from one triangle per piece, each neighbor is
# flipped if needed to agree with the one it was reached from. Then each piece
# whose enclosed volume comes out negative is inside-out and is flipped whole.
def _orient_outward(vertices, faces):
    """Reorder triangle corners so every connected piece is wound
    consistently with its normals pointing out.

    Only the corner order changes; no point moves and no face is added or
    removed. Edges shared by more than two faces are not used to decide.

    Returns:
        (faces, stats): the reoriented faces, and a dict with the number of
        triangles whose corner order was reversed (`flipped`), how many
        pieces had been saved mostly inside-out (`inverted_pieces`), and
        edges that still disagree because the surface can't be oriented
        there (`conflicts`).
    """
    faces = np.asarray(faces, dtype=np.int64)
    num_faces = len(faces)
    stats = {"flipped": 0, "inverted_pieces": 0, "conflicts": 0}
    if num_faces == 0:
        return faces.copy(), stats

    # Every edge of every face, with the direction the face walks it.
    a = faces.ravel()
    b = faces[:, [1, 2, 0]].ravel()
    owner = np.repeat(np.arange(num_faces), 3)
    forward = a < b
    key = np.minimum(a, b) * (faces.max() + 1) + np.maximum(a, b)
    order = np.argsort(key, kind="stable")
    key, owner, forward = key[order], owner[order], forward[order]
    _, first, count = np.unique(key, return_index=True, return_counts=True)
    shared = first[count == 2]
    face_a, face_b = owner[shared], owner[shared + 1]
    # 1 when the two faces walk the edge the same way, so one must flip.
    must_differ = (forward[shared] == forward[shared + 1]).astype(np.int8)
    keep = face_a != face_b
    face_a, face_b, must_differ = face_a[keep], face_b[keep], must_differ[keep]

    graph = sparse.coo_matrix(
        (np.ones(len(face_a)), (face_a, face_b)),
        shape=(num_faces, num_faces)).tocsr()
    pieces, piece = csgraph.connected_components(graph, directed=False)
    # Look-up of must_differ for a pair of faces (stored as 1 or 2 so a 0
    # isn't dropped from the sparse matrix).
    relation = sparse.coo_matrix(
        (np.concatenate([must_differ, must_differ]) + 1,
         (np.concatenate([face_a, face_b]), np.concatenate([face_b, face_a]))),
        shape=(num_faces, num_faces)).tocsr()

    flip = np.zeros(num_faces, dtype=bool)
    roots = np.unique(piece, return_index=True)[1]
    for root in roots:
        visit, parent = csgraph.breadth_first_order(
            graph, root, directed=False, return_predecessors=True)
        children = visit[1:]
        step = np.asarray(relation[parent[children], children]).ravel() == 2
        # A face flips if its parent did, toggled when the two must differ.
        # The visit order puts every parent before its children.
        for node, toggle in zip(children.tolist(), step.tolist()):
            flip[node] = flip[parent[node]] ^ toggle

    # Whole pieces wound inside-out (negative volume) flip back.
    oriented = np.where(flip[:, None], faces[:, [0, 2, 1]], faces)
    v0, v1, v2 = (vertices[oriented[:, k]] for k in range(3))
    volume = np.bincount(piece, weights=np.einsum(
        "ij,ij->i", v0, np.cross(v1, v2)), minlength=pieces)
    flip ^= (volume < 0)[piece]
    stats["flipped"] = int(flip.sum())
    # Pieces where most triangles had to turn were saved inside-out.
    reversed_share = np.bincount(piece, weights=flip, minlength=pieces) \
        / np.bincount(piece, minlength=pieces)
    stats["inverted_pieces"] = int((reversed_share > 0.5).sum())
    oriented = np.where(flip[:, None], faces[:, [0, 2, 1]], faces)

    # Edges that still disagree: the surface can't be oriented there (for
    # example a Mobius-like fold), so no choice of flips fixes them.
    agree = flip[face_a] ^ flip[face_b]
    stats["conflicts"] = int((agree != must_differ.astype(bool)).sum())
    return oriented, stats


# Works out which way is "out" of the brain for each piece of the mesh, so
# pushes always go back into the gyrus even if a piece was saved inside-out.
def _outward_sign(vertices, faces):
    """+1 or -1 per vertex, so that sign * normal points out of the brain
    even if a component's faces are wound inside-out."""
    labels = trimesh.graph.connected_component_labels(
        trimesh.Trimesh(vertices, faces, process=False).face_adjacency,
        node_count=len(faces))
    v0, v1, v2 = (vertices[faces[:, k]] for k in range(3))
    signed = np.einsum("ij,ij->i", v0, np.cross(v1, v2))
    volume = np.bincount(labels, weights=signed)
    face_sign = np.where(volume[labels] >= 0, 1.0, -1.0)
    sign = np.ones(len(vertices))
    sign[faces.ravel()] = np.repeat(face_sign, 3)
    return sign


# Finds the direction pointing straight out of the surface at each point.
# We push against this direction, back into the gyrus.
def _vertex_normals(vertices, faces):
    face_normals = np.cross(vertices[faces[:, 1]] - vertices[faces[:, 0]],
                            vertices[faces[:, 2]] - vertices[faces[:, 0]])
    normals = np.zeros_like(vertices)
    for k in range(3):
        np.add.at(normals, faces[:, k], face_normals)
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    return normals / np.maximum(length, 1e-12)


# Shares a push with the surrounding rows of points, so the crossing spot
# moves the most and the movement fades out around it. Keeps the wall
# bending smoothly instead of getting dents.
def _spread(displacement, moving, adjacency, degree, rings, iterations):
    """Share the movement of `moving` vertices with `rings` rings of
    neighbors, so the surface bends smoothly instead of denting."""
    region = moving.copy()
    for _ in range(rings):
        region |= (adjacency @ region.astype(float)) > 0
    for _ in range(iterations):
        averaged = (adjacency @ displacement) / degree[:, None]
        displacement[region] = 0.5 * (displacement[region] + averaged[region])
    return displacement


# Picks out crossings that appeared somewhere new, i.e. a wall ran into a
# different wall. Old crossings, and ones that just slid over by one
# triangle as the wall moved, don't count. Used for the "new" count in the
# log.
def _new_crossings(pairs, faces, ever_crossing, adjacency):
    """Crossing pairs where at least one of the two faces isn't on or next to
    a vertex that has ever been on a crossing face. A crossing that only
    slid onto the next triangle as a wall moved doesn't count; a wall
    running into a different wall (e.g. both sides of a thin gyrus) does."""
    if len(pairs) == 0:
        return np.zeros((0, 2), dtype=np.int64)
    pairs = np.asarray(pairs)
    near = ever_crossing | ((adjacency @ ever_crossing.astype(float)) > 0)
    near_face = near[faces].any(axis=1)
    return pairs[~(near_face[pairs[:, 0]] & near_face[pairs[:, 1]])]


# Puts the points around some crossings (plus a small margin) back to where
# they were before the last push. Used by the gap step.
def _undo_around(pairs, faces, adjacency, rings, candidate, safe):
    """Put the vertices of `pairs`, plus a margin of rings, back to `safe`.
    Returns the mask of vertices that were put back."""
    undo = np.zeros(len(candidate), dtype=bool)
    undo[np.unique(faces[np.asarray(pairs).ravel()])] = True
    for _ in range(rings + 1):
        undo |= (adjacency @ undo.astype(float)) > 0
    candidate[undo] = safe[undo]
    return undo


# Counts triangles that are folded over their neighbors (facing the opposite
# way from the triangles around them) and triangles squashed thin (smallest
# angle under 10 degrees). Only used to report on mesh quality.
def _triangle_check(vertices, faces, face_adjacency, min_angle=10.0):
    """Count triangles folded over their neighbors (facing the opposite way
    from the triangles around them) and triangles squashed below
    `min_angle` degrees."""
    normals = np.cross(vertices[faces[:, 1]] - vertices[faces[:, 0]],
                       vertices[faces[:, 2]] - vertices[faces[:, 0]])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-15)
    around = np.zeros_like(normals)
    np.add.at(around, face_adjacency[:, 0], normals[face_adjacency[:, 1]])
    np.add.at(around, face_adjacency[:, 1], normals[face_adjacency[:, 0]])
    folded = np.einsum("ij,ij->i", normals, around) < 0
    corners = vertices[faces]
    angles = []
    for k in range(3):
        a = corners[:, (k + 1) % 3] - corners[:, k]
        b = corners[:, (k + 2) % 3] - corners[:, k]
        cos = np.einsum("ij,ij->i", a, b) / np.maximum(
            np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-12)
        angles.append(np.degrees(np.arccos(np.clip(cos, -1, 1))))
    squashed = np.min(angles, axis=0) < min_angle
    return int(folded.sum()), int(squashed.sum())


# Prints the folded and squashed triangle counts before and after, for the
# log.
def _report_triangles(label, before, after, faces):
    face_adjacency = trimesh.Trimesh(before, faces, process=False).face_adjacency
    folded_before, squashed_before = _triangle_check(before, faces, face_adjacency)
    folded_after, squashed_after = _triangle_check(after, faces, face_adjacency)
    print(f"{label}: {folded_after:,} triangles folded over their neighbors "
          f"(was {folded_before:,}), {squashed_after:,} squashed below 10 "
          f"degrees (was {squashed_before:,})", flush=True)


# Smallest corner of each triangle, in degrees.
def _min_angles(vertices, faces):
    corners = vertices[faces]
    angles = []
    for k in range(3):
        a = corners[:, (k + 1) % 3] - corners[:, k]
        b = corners[:, (k + 2) % 3] - corners[:, k]
        cos = np.einsum("ij,ij->i", a, b) / np.maximum(
            np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-15)
        angles.append(np.degrees(np.arccos(np.clip(cos, -1, 1))))
    return np.min(angles, axis=0)


def _tri_min_angle(vertices, tri):
    return _min_angles(vertices, np.array([tri]))[0]


def _tri_normal(vertices, tri):
    p = vertices[list(tri)]
    return np.cross(p[1] - p[0], p[2] - p[0])


# Which triangles touch each point, so we can find the neighbor across an
# edge.
def _vertex_faces(faces):
    table = {}
    for fi, f in enumerate(faces.tolist()):
        for v in f:
            table.setdefault(v, set()).add(fi)
    return table


# Flips the edges of squashed triangles. A triangle and its neighbor make a
# four-sided shape; the edge between them is one of its two diagonals, and
# flipping draws the other one. The same four points are used, so nothing
# moves. Only done when both new triangles come out rounder and neither
# folds over. Every flip is logged so it can be undone.
def _flip_pass(vertices, faces, table, candidates, below, log, min_gain=1.0):
    flips = 0
    for fi in candidates:
        if _tri_min_angle(vertices, faces[fi]) >= below:
            continue
        f = faces[fi].tolist()
        lengths = [np.linalg.norm(vertices[f[(k + 1) % 3]] - vertices[f[k]])
                   for k in range(3)]
        for k in np.argsort(lengths)[::-1]:
            u, v, a = f[k], f[(k + 1) % 3], f[(k + 2) % 3]
            shared = (table[u] & table[v]) - {fi}
            if len(shared) != 1:
                continue
            fj = next(iter(shared))
            d = next(x for x in faces[fj] if x != u and x != v)
            if d == a or table[a] & table[d]:
                continue
            new_i, new_j = (u, d, a), (d, v, a)
            old_i = _tri_normal(vertices, (u, v, a))
            old_j = _tri_normal(vertices, (v, u, d))
            n_i, n_j = _tri_normal(vertices, new_i), _tri_normal(vertices, new_j)
            if min(np.dot(n_i, old_i), np.dot(n_i, old_j),
                   np.dot(n_j, old_i), np.dot(n_j, old_j)) <= 0:
                continue
            before = min(_tri_min_angle(vertices, (u, v, a)),
                         _tri_min_angle(vertices, (v, u, d)))
            after = min(_tri_min_angle(vertices, new_i),
                        _tri_min_angle(vertices, new_j))
            if after < before + min_gain:
                continue
            for g in (fi, fj):
                for x in faces[g]:
                    table[x].discard(g)
            log.append((fi, fj, faces[fi].copy(), faces[fj].copy()))
            faces[fi], faces[fj] = new_i, new_j
            for g in (fi, fj):
                for x in faces[g]:
                    table[x].add(g)
            flips += 1
            break
    return flips


# A flip can occasionally turn a triangle so it crosses a neighbor. Looks
# for crossings and puts back the flips whose new triangles are involved,
# newest first.
def _undo_crossing_flips(vertices, faces, table, log, max_rounds=5):
    undone = 0
    for _ in range(max_rounds):
        pairs = pymesh.detect_self_intersection(
            pymesh.form_mesh(vertices, faces))
        if len(pairs) == 0:
            break
        bad = set(np.unique(pairs).tolist())
        reverted = False
        for k in range(len(log) - 1, -1, -1):
            fi, fj, old_i, old_j = log[k]
            if fi in bad or fj in bad:
                for g in (fi, fj):
                    for x in faces[g]:
                        table[x].discard(g)
                faces[fi], faces[fj] = old_i, old_j
                for g in (fi, fj):
                    for x in faces[g]:
                        table[x].add(g)
                del log[k]
                undone += 1
                reverted = True
        if not reverted:
            break
    return undone


# Flips the squashed triangles (a corner under `min_angle` degrees) of
# `faces` in place, then undoes any flip that made faces cross.
def _flip_squashed(vertices, faces, min_angle, rounds=5):
    table = _vertex_faces(faces)
    log = []
    for _ in range(rounds):
        candidates = np.where(_min_angles(vertices, faces) < min_angle)[0]
        if _flip_pass(vertices, faces, table, candidates, min_angle, log) == 0:
            break
    undone = _undo_crossing_flips(vertices, faces, table, log)
    return len(log), undone


# Pulls back any point that has moved further than the limit (3 mm), so it
# sits exactly at the limit.
def _cap(displacement, limit):
    length = np.linalg.norm(displacement, axis=1)
    too_far = length > limit
    displacement[too_far] *= (limit / length[too_far])[:, None]
    return displacement


# Measures the distance from each point straight across the fold to the
# opposite wall. Only used by the gap step.
def _gap_to_facing_wall(vertices, faces, outward_normals, edge):
    """Distance from each vertex, straight out along its normal, to the
    first wall it hits (inf if none)."""
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(vertices.astype(np.float32)),
                        o3d.core.Tensor(faces.astype(np.uint32)))
    origins = vertices + outward_normals * 1e-4 * edge
    rays = np.hstack([origins, outward_normals]).astype(np.float32)
    return scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()


# The gap step (off by default): nudges walls that are touching until there
# is a small space between them, without ever making them cross.
def _open_gaps(vertices, faces, clearance, step, rings, smoothing_iterations,
               limit, max_iters, patience, verbose=False):
    """Push facing walls apart until they are at least `clearance` apart,
    without ever creating a crossing. Each wall closes half the shortfall."""
    original = vertices
    adjacency = _vertex_adjacency(faces, len(original))
    degree = np.maximum(np.asarray(adjacency.sum(axis=1)).ravel(), 1)
    sign = _outward_sign(original, faces)
    displacement = np.zeros_like(original)
    best, best_displacement, stale = None, displacement.copy(), 0
    for iteration in range(1, max_iters + 1):
        current = original + displacement
        normals = _vertex_normals(current, faces) * sign[:, None]
        gap = _gap_to_facing_wall(current, faces, normals, 1.0)
        tight = gap < clearance
        if best is None or tight.sum() < best:
            best, best_displacement, stale = int(tight.sum()), displacement.copy(), 0
        else:
            stale += 1
        if verbose:
            print(f"Gap {iteration}: {int(tight.sum()):,} vertices closer than "
                  f"{clearance:.3f} to the facing wall", flush=True)
        if not tight.any() or stale >= patience:
            break

        shortfall = np.minimum((clearance - gap[tight]) / 2, step)
        candidate = displacement.copy()
        candidate[tight] -= shortfall[:, None] * normals[tight]
        candidate = _spread(candidate, tight, adjacency, degree, rings,
                            smoothing_iterations)
        candidate = _cap(candidate, limit)
        # Where the step would make walls cross, undo it just around those
        # spots (plus a margin) and keep it everywhere else.
        for _ in range(5):
            pairs = pymesh.detect_self_intersection(
                pymesh.form_mesh(original + candidate, faces))
            if len(pairs) == 0:
                break
            _undo_around(pairs, faces, adjacency, rings, candidate, displacement)
        else:
            print("  Could not find a safe step; keeping the last safe one.",
                  flush=True)
            break
        displacement = candidate
    if verbose:
        _report_triangles("Gap check", original, original + best_displacement,
                          faces)
    return original + best_displacement


# The main function. The push itself lives in push_apart_multi (one surface is
# just the case of a single input there); this keeps the old single-mesh call.
def push_apart_repair(mesh, step=0.2, rings=3, smoothing_iterations=3,
                      max_displacement=3.0, max_iters=300, patience=15,
                      clearance=0, cut_leftovers=True, smooth_patches=False,
                      flip_squashed=True, squashed_angle=2.0,
                      units="mm", verbose=False, output_path=None,
                      **options):
    """Push crossing walls apart until the mesh no longer self-intersects.

    Takes the same settings as push_apart_multi_repair (see there for what
    each one does), including the step-down when the crossing count stalls;
    extra keyword arguments such as `step_decay` are passed on to it.

    Args:
        mesh (pymesh.Mesh): Mesh to repair.
        clearance (float): Smallest gap left between facing walls once they
            no longer cross. 0 (the default) skips this phase.
        cut_leftovers (bool): Run cut_repair on any crossings left after
            pushing.
        output_path (str): If given, the result is also saved there.

    Returns:
        trimesh.Trimesh: The repaired mesh.
    """
    from .push_apart_multi import push_apart_multi_repair
    return push_apart_multi_repair(
        [mesh], step=step, rings=rings, smoothing_iterations=smoothing_iterations,
        max_displacement=max_displacement, max_iters=max_iters,
        patience=patience, clearance=clearance, cut_leftovers=cut_leftovers,
        smooth_patches=smooth_patches, flip_squashed=flip_squashed,
        squashed_angle=squashed_angle, units=units, verbose=verbose,
        output_paths=[output_path] if output_path else None, **options)[0]


def _output_path(input_path, output):
    """Where to save: next to the input as push_apart_<name> if no output is
    given, inside `output` if it is a folder, otherwise `output` itself."""
    default_name = "push_apart_" + os.path.basename(input_path)
    if output is None:
        return os.path.join(os.path.dirname(input_path), default_name)
    if os.path.isdir(output) or output.endswith(os.sep):
        os.makedirs(output, exist_ok=True)
        return os.path.join(output, default_name)
    folder = os.path.dirname(output)
    if folder:
        os.makedirs(folder, exist_ok=True)
    return output


# The `push_apart` terminal command is the unified one in push_apart_multi:
# it takes one surface or several. Run `push_apart -h` to see all options.
def main(argv=None):
    from .push_apart_multi import main as unified_main
    return unified_main(argv)


if __name__ == '__main__':
    main()
