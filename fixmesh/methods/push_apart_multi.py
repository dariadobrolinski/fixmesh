"""Repair crossings in one or several surfaces by pushing them apart.

This is the one push_apart implementation. Give it a single surface and it
fixes the places where that surface crosses itself; give it several and it
also fixes where they cross each other. Head models are several surfaces
(white matter, gray matter, CSF...) that cross each other, and they have to
stay separate files because each one is a different tissue.

The surfaces are stacked into one mesh only so one crossing check covers
every pair; no edge joins them, so a push never spreads from one to another.
The push is the same as in push_apart, except for its direction. A wall
normally retreats into its own surface, but that is wrong for the outer of
two nested surfaces: if gray matter pokes through CSF, pulling the CSF in
makes it worse. So which surface sits inside which is worked out first, and:

    self crossing, or surfaces side by side: both walls retreat inward
    one surface inside the other: inner goes inward, outer goes outward

That rule is about the surfaces as a whole, and a crossing can disagree with
it: the outer surface can have a fold that dips into the inner one, and
pushing that fold outward drives it deeper in. So each crossing point is also
pushed straight off the other surface, toward its own side (_side_pushes).
Before the push, walls that overlap along a whole stretch (one sunk a little
way into the other, not just poking through at spots) are moved straight
back to their own side in one go (_settle_walls); only the rim of such an
overlap crosses, and pushing the rim alone never clears it.

When the crossing count stops improving, the push is not given up: it goes back
to the best state and carries on with a smaller step (by default half of
the last one, down to `min_step`). Near the end the overlaps are far thinner
than a step, so a big step clears some crossings and re-creates others, and
the count seesaws; smaller steps let it settle.

Smaller steps eventually stop helping, because the smoothing that keeps the
surface from denting also pulls the accumulated movement back: it can never
grow past about three steps, so a tiny step can't clear an overlap deeper than
that. So the last stage switches the smoothing off. Only the vertices on the
few crossings that are left move, and they keep moving until they have cleared
the overlap.

Some surfaces can be frozen (`fixed`): they take part in the crossing check
but never move, so only the others give way. Use this when one surface is the
reference (an official scan) and must come out exactly as it went in. Frozen
surfaces are not saved, since they are unchanged. Crossings between two frozen
surfaces can't be repaired and are only reported.

A push can also break a surface that was clean, by squeezing a thin fold into
its neighbour. With `guard_self` on, any self-crossing that wasn't in the input
is undone around the spot (and the push is tried again with the next, smaller
step), so the surfaces that move stay free of self-crossings. Crossings the
guard blocks stay between the surfaces and show up in the final count.

Before anything else, every surface is reoriented so all its triangles face
out (_orient_outward in push_apart.py). Programs disagree on the corner order
of a triangle, and some files mix both, which would point the push the wrong
way; only the corner order changes, so the saved surfaces face out
consistently but are otherwise the same.

Pushing removes and adds no faces, so every surface keeps its own triangles.
Crossings that can't be separated within the movement limit are left over.
With several surfaces they are trimmed away at the end (trim_leftovers, see
trim.py): where the inner surface of a nested pair still sticks out through
the outer one, just that part is sliced off, near the crossings only. Cutting
and patching (cut_repair) is not used for several surfaces, because it tears
a surface that is joined across the hemispheres (white matter) in two. With
one surface only, the leftovers can instead be handed to cut_repair
(cut_leftovers), and walls that rest right against each other can be opened
up a little (clearance). Whatever is still left is reported.
"""
import argparse
import contextlib
import json
import io
import os
import time

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
import pymesh
import trimesh

from .cut import _compute_median_edge_length, cut_repair
from .trim import (_crossings, cover_inner_surface, trim_inner_surface,
                   trim_neighbor)
from .push_apart import (_cap, _flip_squashed, _min_angles, _open_gaps,
                         _orient_outward, _output_path, _outward_sign,
                         _report_triangles,
                         _spread, _undo_around, _vertex_adjacency,
                         _vertex_normals)


# Works out which surface sits inside which. A surface counts as inside
# another when most of its points are, so a brainstem sticking out of the
# bottom of the gray matter doesn't stop white matter counting as inside it.
# Decides which surface sits inside which by volume: the share of surface i's
# inside that is also inside surface j. Counting i's surface points instead
# can be badly wrong: a surface that fills a gap in another, with its walls
# sunk a little way into the other's walls, has nearly all of its surface
# points inside the other but most of its volume outside (it sits beside it,
# not in it). Surfaces too thin to sample by volume fall back to counting
# their surface points.
def _nesting(surfaces, samples=200000, min_inside=2000, seed=0):
    """Boolean table: entry [i, j] is True if surface i sits inside j."""
    rng = np.random.default_rng(seed)
    scenes = []
    for vertices, faces in surfaces:
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.core.Tensor(vertices.astype(np.float32)),
                            o3d.core.Tensor(faces.astype(np.uint32)))
        scenes.append(scene)

    def occupied(j, points):
        return scenes[j].compute_occupancy(o3d.core.Tensor(
            points.astype(np.float32))).numpy() > 0.5

    fraction = np.zeros((len(surfaces), len(surfaces)))
    for i, (points, _) in enumerate(surfaces):
        box = rng.uniform(points.min(axis=0), points.max(axis=0),
                          size=(samples, 3))
        filling = box[occupied(i, box)]
        probe = filling if len(filling) >= min_inside else points
        for j in range(len(surfaces)):
            if i != j:
                fraction[i, j] = occupied(j, probe).mean()
    return (fraction > 0.5) & (fraction > fraction.T)


# Stacks the surfaces into one mesh. Each face remembers which surface it came
# from, and `starts` says where each surface's points begin.
def _stack(surfaces):
    sizes = [len(vertices) for vertices, _ in surfaces]
    starts = np.concatenate([[0], np.cumsum(sizes)])
    vertices = np.vstack([v for v, _ in surfaces])
    faces = np.vstack([f + start for (_, f), start in zip(surfaces, starts)])
    labels = np.repeat(np.arange(len(surfaces)),
                       [len(f) for _, f in surfaces])
    return vertices, faces, labels, starts


# Sorts the points on crossing faces into those that should move inward and
# those that should move outward. A point on crossings that want opposite
# directions ends up in both, and the two pushes cancel out.
def _push_directions(pairs, faces, labels, inside):
    inward = np.zeros(faces.max() + 1, dtype=bool)
    outward = np.zeros(faces.max() + 1, dtype=bool)
    for own_column, other_column in ((0, 1), (1, 0)):
        own, other = pairs[:, own_column], pairs[:, other_column]
        is_outer = inside[labels[other], labels[own]]
        outward[faces[own[is_outer]].ravel()] = True
        inward[faces[own[~is_outer]].ravel()] = True
    return inward, outward


# Builds a ray-casting scene for one surface of the stack, with its outward
# face normals, for the side tests and closest-point lookups below.
def _surface_scene(vertices, faces, labels, starts, sign, surface):
    own = faces[labels == surface]
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(
        o3d.core.Tensor(vertices[starts[surface]:starts[surface + 1]]
                        .astype(np.float32)),
        o3d.core.Tensor((own - starts[surface]).astype(np.uint32)))
    normals = np.cross(vertices[own[:, 1]] - vertices[own[:, 0]],
                       vertices[own[:, 2]] - vertices[own[:, 0]])
    normals *= sign[own[:, 0]][:, None]
    normals /= np.maximum(np.linalg.norm(normals, axis=1), 1e-12)[:, None]
    return scene, normals


# Replaces the per-pair rule above point by point. Which surface sits inside
# which is true of the surfaces as a whole, but not always at a crossing: the
# outer surface can have a fold that dips into the inner one, and pushing that
# fold "outward" drives it deeper in. A point's own normal is also a poor
# guide where the two walls face each other. So each crossing point is pushed
# straight off the other surface instead: along that surface's normal at the
# nearest spot on it, outward if the point belongs outside it and inward if
# it belongs inside. Self crossings keep the per-pair rule.
def _side_pushes(vertices, faces, labels, starts, pairs, inside, sign):
    """Unit push directions for the vertices on crossings between different
    surfaces, and a mask of which vertices got one. A vertex pushed off
    several surfaces gets the sum of its pushes, normalized."""
    push = np.zeros((len(vertices), 3))
    if len(pairs) == 0:
        return push, np.zeros(len(vertices), dtype=bool)
    scenes = {}
    for own_column, other_column in ((0, 1), (1, 0)):
        own, other = pairs[:, own_column], pairs[:, other_column]
        between = labels[own] != labels[other]
        for s, t in {(int(a), int(b)) for a, b in
                     zip(labels[own[between]], labels[other[between]])}:
            if t not in scenes:
                scenes[t] = _surface_scene(vertices, faces, labels, starts,
                                           sign, t)
            scene, normals = scenes[t]
            chosen = between & (labels[own] == s) & (labels[other] == t)
            points = np.unique(faces[own[chosen]].ravel())
            hit = scene.compute_closest_points(
                o3d.core.Tensor(vertices[points].astype(np.float32)))
            away = -1.0 if inside[s, t] else 1.0
            np.add.at(push, points, away * normals[
                hit["primitive_ids"].numpy().astype(np.int64)])
    length = np.linalg.norm(push, axis=1)
    mask = length > 1e-9
    push[mask] /= length[mask][:, None]
    return push, mask


# Edge case, sunk walls: two surfaces can overlap along a whole stretch of
# wall rather than at a few spots, for example a structure whose wall sits a
# little way inside its neighbour's wall where the two should just touch.
# Only the rim of that overlap shows up as crossings, so pushing the crossing
# points a little each round only drags the rim around. This step runs once
# before the push. It finds every point of a surface that is on the wrong side
# of another and connected (through other wrong-side points) to a crossing,
# and moves it straight back across: to the nearest spot on the other surface,
# plus a small `clearance`. Where both walls are sunk into each other, each
# goes half the way, so they meet in the middle instead of swapping places.
# Points deeper than `reach` can't be brought back within the movement limit
# and are left for the push and the fallback. The points around the moved
# area are then eased in so the wall bends instead of stepping.
def _settle_walls(vertices, faces, labels, starts, pairs, inside, sign,
                  adjacency, movable, reach, clearance, rings):
    """Displacement that moves the sunk part of each overlapping wall back to
    its own side, and the number of points moved per (surface, other)."""
    move = np.zeros_like(vertices)
    counts = {}
    if len(pairs) == 0:
        return move, counts
    n_surfaces = len(starts) - 1
    scenes = [None] * n_surfaces

    def scene_of(t):
        if scenes[t] is None:
            scenes[t] = _surface_scene(vertices, faces, labels, starts, sign,
                                       t)
        return scenes[t]

    def wrong_side(t, points, want_inside):
        query = o3d.core.Tensor(vertices[points].astype(np.float32))
        occupied = scene_of(t)[0].compute_occupancy(query).numpy() > 0.5
        near = scene_of(t)[0].compute_distance(query).numpy() <= reach
        return (occupied != want_inside) & near

    sunk = {}
    between = pairs[labels[pairs[:, 0]] != labels[pairs[:, 1]]]
    for own_column in (0, 1):
        own, other = between[:, own_column], between[:, 1 - own_column]
        for s, t in {(int(a), int(b)) for a, b in
                     zip(labels[own], labels[other])}:
            if not movable[starts[s]]:
                continue
            chosen = (labels[own] == s) & (labels[other] == t)
            seeds = np.unique(faces[own[chosen]].ravel())
            want_inside = bool(inside[s, t])
            visited = np.zeros(len(vertices), dtype=bool)
            visited[seeds] = True
            frontier = seeds[wrong_side(t, seeds, want_inside)]
            found = [frontier]
            while len(frontier):
                near = np.unique(adjacency[frontier].indices)
                near = near[~visited[near]]
                visited[near] = True
                frontier = near[wrong_side(t, near, want_inside)]
                found.append(frontier)
            points = np.concatenate(found)
            if len(points):
                sunk[(s, t)] = points
    for (s, t), points in sunk.items():
        scene, normals = scene_of(t)
        hit = scene.compute_closest_points(
            o3d.core.Tensor(vertices[points].astype(np.float32)))
        target = hit["points"].numpy().astype(np.float64)
        away = (-1.0 if inside[s, t] else 1.0) * normals[
            hit["primitive_ids"].numpy().astype(np.int64)]
        share = 0.5 if ((t, s) in sunk and movable[starts[t]]) else 1.0
        target = target + away * clearance
        move[points] += share * (target - vertices[points])
        counts[(s, t)] = len(points)
    # A point sunk into two surfaces gets both moves; keep it within reach.
    length = np.linalg.norm(move, axis=1)
    too_far = length > reach
    move[too_far] *= (reach / length[too_far])[:, None]
    # Ease the rings around the moved points in, keeping the moved ones fixed.
    moved = length > 0
    region = moved.copy()
    for _ in range(rings):
        region |= (adjacency @ region.astype(float)) > 0
    ease = region & ~moved & movable[:len(region)]
    degree = np.maximum(np.asarray(adjacency.sum(axis=1)).ravel(), 1)
    for _ in range(3 * rings):
        averaged = (adjacency @ move) / degree[:, None]
        move[ease] = averaged[ease]
    return move, counts


# Counts crossings per pair of surfaces, for the log.
def _count_by_pair(pairs, labels, names):
    if len(pairs) == 0:
        return {}
    found, counts = np.unique(np.sort(labels[pairs], axis=1), axis=0,
                              return_counts=True)
    return {(f"{names[a]} itself" if a == b else f"{names[a]} / {names[b]}"):
            int(count) for (a, b), count in zip(found, counts)}


def _detect(vertices, faces):
    return np.asarray(pymesh.detect_self_intersection(
        pymesh.form_mesh(vertices, faces))).reshape(-1, 2)


# Takes out the crossings between two frozen surfaces: nothing can move to
# clear them. Returns the rest and how many were taken out.
def _split_frozen(pairs, labels, is_fixed):
    if len(pairs) == 0 or not is_fixed.any():
        return pairs, 0
    both = is_fixed[labels[pairs[:, 0]]] & is_fixed[labels[pairs[:, 1]]]
    return pairs[~both], int(both.sum())


# Self-crossings of surfaces that can move, other than those already there in
# the input (`allowed`: points on or next to the input's own crossings).
def _new_self_pairs(pairs, faces, labels, is_fixed, allowed):
    mine = ((labels[pairs[:, 0]] == labels[pairs[:, 1]])
            & ~is_fixed[labels[pairs[:, 0]]])
    pairs = pairs[mine]
    if len(pairs) == 0:
        return pairs
    near_face = allowed[faces].any(axis=1)
    return pairs[~(near_face[pairs[:, 0]] & near_face[pairs[:, 1]])]


# Clears the self-crossings of one surface. First the crossings are cut out
# and the holes patched (cut_repair), which is local and keeps the surface a
# clean closed shell, so the trims after it still work. Only if that leaves
# some is the surface rebuilt as the outside of what it encloses
# (_rebuild_outside).
def _fix_self(vertices, faces):
    with contextlib.redirect_stdout(io.StringIO()):
        cut = cut_repair(pymesh.form_mesh(vertices, faces), fairing="none")
    vertices = np.asarray(cut.vertices, dtype=float)
    faces = np.asarray(cut.faces, dtype=np.int64)
    if len(_detect(vertices, faces)):
        vertices, faces = _rebuild_outside(vertices, faces)
    return vertices, faces


# Rebuilds a surface that crosses itself as the outside of what it
# encloses: where walls cross, the parts that end up inside are dropped.
# Exact (CGAL), so it always ends with no self-crossings; it is the last
# resort, after pushing and cutting, because where walls touch it can leave
# edges shared by more than two faces, which the trims can't work with.
def _rebuild_outside(vertices, faces):
    mesh = pymesh.form_mesh(vertices, faces)
    hull = pymesh.compute_outer_hull(pymesh.resolve_self_intersection(mesh))
    hull, _ = pymesh.remove_duplicated_vertices(hull)
    return (np.asarray(hull.vertices, dtype=float),
            np.asarray(hull.faces, dtype=np.int64))


# The fallback for several surfaces, after the push. Each round:
#   1. a moving surface that crosses itself is fixed (_fix_self);
#   2. every pair that still crosses is cleared with trim.py, outermost
#      nested pairs first (so the white matter is trimmed against the gray
#      matter as it ends up, not as it was):
#        nested, inner can move:  trim the inner one where it sticks out
#        nested, inner frozen:    grow the outer one over it (cover)
#        side by side:            trim the smaller one where it lies inside
#                                 the other (the bigger one if the smaller
#                                 is frozen)
# Whatever is left goes into the next round with boxes 1.5 times bigger and
# a gap ten times wider (0.005, 0.05, 0.5 mm).
def _clear_leftovers(pieces, names, inside, is_fixed, scale, pad,
                     max_tries=3):
    volumes = [abs(trimesh.Trimesh(*piece, process=False).volume)
               for piece in pieces]
    depth = inside.sum(axis=1)      # how many surfaces each one sits inside
    options = dict(link=3.0 * scale, gap=0.005 * scale, punch=0.5 * scale,
                   min_fragment_volume=200.0 * scale ** 3, verbose=True)
    for attempt in range(max_tries):
        vertices, faces, labels, _ = _stack(pieces)
        pairs, _ = _split_frozen(_detect(vertices, faces), labels, is_fixed)
        if len(pairs) == 0:
            return pieces
        crossing = {tuple(pair) for pair in np.unique(
            np.sort(labels[pairs], axis=1), axis=0).tolist()}
        print(f"  Round {attempt + 1}: {len(pairs):,} crossings "
              f"{_count_by_pair(pairs, labels, names)}", flush=True)
        for k in sorted(a for a, b in crossing if a == b):
            if not is_fixed[k]:
                print(f"  Fixing {names[k]} where it crosses itself",
                      flush=True)
                pieces[k] = _fix_self(*pieces[k])
        between = [(a, b) for a, b in crossing if a != b]
        # Outermost first: the pair whose inner surface sits inside the
        # fewest others.
        between.sort(key=lambda pair: depth[list(pair)].min())
        options["pad"] = pad * scale * 1.5 ** attempt
        # A hair of a gap gets lost to rounding where walls are thin (the
        # midline), so each round leaves ten times more room.
        options["gap"] = 0.005 * scale * 10 ** attempt
        for a, b in between:
            if inside[a, b] or inside[b, a]:
                inner, outer = (a, b) if inside[a, b] else (b, a)
                if not is_fixed[inner]:
                    job = (inner, outer, trim_inner_surface, "trim")
                else:
                    job = (outer, inner, cover_inner_surface, "cover")
            else:
                small, big = (a, b) if volumes[a] <= volumes[b] else (b, a)
                if is_fixed[small]:
                    small, big = big, small
                job = (small, big, trim_neighbor, "trim")
            changed, other, method, verb = job
            before = (pieces[changed], pieces[other])
            count = _crossings(pieces[changed], pieces[other])[1]
            print(f"  {verb.capitalize()} {names[changed]} against "
                  f"{names[other]}", flush=True)
            best = (count, before)
            try:
                trimmed, left = method(pieces[changed], pieces[other],
                                       **options)
                if left < best[0]:
                    best = (left, (trimmed, pieces[other]))
            except (RuntimeError, ValueError) as error:
                print(f"    Could not {verb}: {error}", flush=True)
            # Trimming the inner one needs the outer one shrunk a hair, which
            # fails where the outer one is folded or creased. Growing the
            # (often cleaner) inner one and covering it with the outer one
            # doesn't, so try that too. It covers the whole inner surface in
            # one box: it only adds where the grown inner one sticks out, and
            # a box edge across a long protrusion would leave crossings.
            if (best[0] != 0 and method is trim_inner_surface
                    and not is_fixed[other]):
                print(f"  Cover {names[changed]} with {names[other]} "
                      f"instead", flush=True)
                whole = np.ptp(before[0][0], axis=0).max() + options["pad"]
                try:
                    covered, left = cover_inner_surface(
                        before[1], before[0], **{**options, "pad": whole})
                    if left < best[0]:
                        best = (left, (before[0], covered))
                except (RuntimeError, ValueError) as error:
                    print(f"    Could not cover: {error}", flush=True)
            # Keep whichever left the fewest crossings, never more than before.
            pieces[changed], pieces[other] = best[1]
    return pieces


# Frozen surfaces that nothing moving can reach: no vertex of theirs is
# within the movement limit (plus the longest edge on each side, since faces
# can cross while their corners are further apart) of a moving surface.
def _far_frozen(surfaces, is_fixed, max_displacement, units):
    def longest_edge(surface):
        vertices, faces = surface
        corners = vertices[faces]
        return np.linalg.norm(corners - np.roll(corners, 1, axis=1),
                              axis=2).max()

    moving = [k for k in range(len(surfaces)) if not is_fixed[k]]
    points = np.vstack([surfaces[k][0] for k in moving])
    edge = max(longest_edge(surfaces[k]) for k in moving)
    far = np.zeros(len(surfaces), dtype=bool)
    for k in np.nonzero(is_fixed)[0]:
        if units == "edge":
            continue            # limit in edge lengths: don't guess
        reach = max_displacement + edge + longest_edge(surfaces[k]) + 1.0
        distance, _ = cKDTree(surfaces[k][0]).query(
            points, distance_upper_bound=reach)
        far[k] = np.isinf(distance).all()
    return far


# Prints how many crossings the push cleared and how many the fallback did.
def _report_stats(stats):
    start = sum(stats.get("start", {}).values())
    pushed = sum(stats.get("after_push", {}).values())
    left = sum(stats.get("final", {}).values())
    if start:
        by_push = 100 * (start - pushed) / start
        print(f"Cleared by the push: {start - pushed:,} of {start:,} "
              f"({by_push:.1f}%); by the fallback: {pushed - left:,} "
              f"({100 * (pushed - left) / start:.1f}%); left: {left:,}",
              flush=True)
        stats["cleared_by_push_percent"] = round(by_push, 3)


# The main function: sets things up, pushes crossing walls apart round by
# round until nothing crosses (or it gets stuck), and returns the surfaces.
def push_apart_multi_repair(meshes, names=None, step=0.2, rings=3,
                            smoothing_iterations=3, max_displacement=3.0,
                            max_iters=300, patience=15, flip_squashed=True,
                            squashed_angle=2.0, units="mm", verbose=False,
                            output_paths=None, step_decay=0.5,
                            min_step=0.005, polish=True, polish_step=0.01,
                            polish_patience=60, cut_leftovers=True,
                            smooth_patches=False, clearance=0, fixed=None,
                            guard_self=None, local_directions=True,
                            settle_walls=True, settle_clearance=0.05,
                            trim_leftovers=True,
                            trim_pad=4.0, trim_tries=3, require_clean=True,
                            stats=None, _whole=True):
    """Push surfaces apart until they no longer cross each other or themselves.

    Args:
        meshes (list of pymesh.Mesh): One or more surfaces to repair, in any
            order.
        names (list of str): Names for the log. Default: surface 0, 1, ...
        step (float): How far crossing vertices move per iteration, in mm
            (or median edge lengths, see `units`).
        rings (int): How many rings of neighbors share the movement, so the
            surface bends smoothly instead of denting.
        smoothing_iterations (int): How evenly the movement is spread over
            those rings each iteration.
        max_displacement (float): Furthest any vertex may move in total, in
            mm (or median edge lengths). Both walls move, so two surfaces can
            separate by up to twice this.
        max_iters (int): Maximum push iterations.
        patience (int): After this many iterations without a new lowest
            crossing count, go back to the best state and use a smaller step
            (see `step_decay`); stop if the step can't get any smaller.
        step_decay (float): What the step is multiplied by each time the count
            stalls. 1 turns this off, so the push simply stops after
            `patience` stalled iterations.
        min_step (float): The step never goes below this, in the same units
            as `step`.
        polish (bool): When the steps can't get any smaller and crossings
            remain, run a last stage with the smoothing switched off (see the
            module description).
        polish_step (float): Step of that last stage, in the same units as
            `step` (never larger than the step it follows).
        polish_patience (int): Iterations without a new lowest count that end
            the last stage. Longer than `patience`, because with no smoothing
            the movement grows steadily but a crossing only clears once it
            has grown as deep as the overlap.
        flip_squashed (bool): Last step: flip the edges of squashed
            triangles so TetGen accepts the surfaces. Nothing moves; a flip
            that makes faces cross is undone.
        squashed_angle (float): A triangle with a corner smaller than this
            many degrees counts as squashed.
        units (str): "mm" (the default) measures `step` and
            `max_displacement` in the mesh's own units, which is mm for brain
            surfaces; "edge" measures them in median edge lengths, for meshes
            in other units.
        verbose (bool): Also print a line for every push round.
        output_paths (list of str): If given, one path per surface to save to.
        cut_leftovers (bool): One surface only: run cut_repair on any
            crossings left after pushing. Ignored for several surfaces.
        smooth_patches (bool): Make cut_repair's patches finer and smooth them
            into the surrounding surface (see push_apart_repair).
        clearance (float): One surface only: smallest gap left between facing
            walls once they no longer cross, in `units`. 0 skips this phase.
        fixed (list of int): Indices (into `meshes`) of surfaces to freeze:
            they never move, and are returned as they came in.
        guard_self (bool): Undo any push that makes a moving surface cross
            itself where the input didn't (see the module description).
            Default: on for several surfaces, off for one.
        local_directions (bool): Push each point on a crossing between two
            surfaces straight off the other surface, toward its own side,
            instead of only going by which surface sits inside which (see
            _side_pushes). False gives the old per-pair rule.
        settle_walls (bool): Several surfaces: before the push, move the
            parts of a wall that are sunk into another surface straight back
            to their own side in one go (see _settle_walls). For surfaces
            that overlap along a whole stretch of wall, not just at spots.
        settle_clearance (float): How far past the other surface the
            settled points end up, in the same units as `step`.
        trim_leftovers (bool): Several surfaces: at the end, slice off the
            part of an inner surface that still sticks out through the
            surface around it (see trim.py). Frozen surfaces are never
            trimmed.
        trim_pad (float): How far past the crossings the trim reaches, in
            `units`. It has to be deeper than the part that sticks out.
        trim_tries (int): How many rounds of trimming to try; each round
            only works on what the last one left, with a pad 1.5 times
            bigger.
        require_clean (bool): If crossings are still left after the
            fallback (trim, or cut for one surface), raise a RuntimeError
            instead of returning. Files are then saved with .NOT_CLEAN in
            their names so they can be looked at.
        stats (dict): If given, filled with the crossing counts at the
            start, after the push and at the end (also saved next to the
            outputs as push_apart_stats.json), to show how much the push
            cleared and how much the fallback did.

    Returns:
        list of trimesh.Trimesh: The repaired surfaces, in the input order.
    """
    settings = dict(locals())
    if units not in ("edge", "mm"):
        raise ValueError(f'units must be "edge" or "mm", not {units!r}')
    if len(meshes) < 1:
        raise ValueError("Expected at least one surface.")
    if len(meshes) > 1 and clearance > 0:
        raise ValueError("clearance works on a single surface only.")
    is_fixed = np.zeros(len(meshes), dtype=bool)
    if fixed is not None and len(fixed):
        is_fixed[list(fixed)] = True
    if is_fixed.all():
        raise ValueError("All surfaces are frozen, so nothing can move.")
    names = names or [f"surface {k}" for k in range(len(meshes))]
    if guard_self is None:
        guard_self = len(meshes) > 1
    stats = {} if stats is None else stats
    cleaned = [pymesh.remove_duplicated_vertices(mesh)[0] for mesh in meshes]
    surfaces = [(np.asarray(mesh.vertices, dtype=float),
                 np.asarray(mesh.faces, dtype=np.int64)) for mesh in cleaned]
    # Programs disagree on which corner order faces out, and some mix both in
    # one file. Everything below (push directions, nesting, trimming, the
    # winding numbers) needs every triangle facing out, so fix that first.
    orientation = {}
    for k, (vertices, faces) in enumerate(surfaces):
        faces, fixed_now = _orient_outward(vertices, faces)
        surfaces[k] = (vertices, faces)
        orientation[names[k]] = fixed_now
        if fixed_now["flipped"] or fixed_now["conflicts"]:
            print(f"{names[k]}: turned {fixed_now['flipped']:,} triangles to "
                  f"face out ({fixed_now['inverted_pieces']} pieces were "
                  f"inside-out); {fixed_now['conflicts']:,} edges can't be "
                  f"oriented", flush=True)
    stats.setdefault("orientation", orientation)

    if _whole and is_fixed.any() and len(surfaces) > 1:
        # Frozen surfaces too far away for anything that moves to ever reach
        # are left out of the (slow) work, and only come back for the final
        # check.
        far = _far_frozen(surfaces, is_fixed, max_displacement, units)
        if far.any():
            print("Too far from anything that moves, so only checked at the "
                  "end: " + ", ".join(np.asarray(names)[far]), flush=True)
            near = np.nonzero(~far)[0]
            settings.update(
                meshes=[meshes[k] for k in near],
                names=[names[k] for k in near],
                fixed=[i for i, k in enumerate(near) if is_fixed[k]],
                output_paths=None, require_clean=False, stats=stats,
                guard_self=guard_self, _whole=False)
            moved = push_apart_multi_repair(**settings)
            results = [trimesh.Trimesh(*surface, process=False)
                       for surface in surfaces]
            for k, result in zip(near, moved):
                results[k] = result
            pieces = [(np.asarray(r.vertices, dtype=float),
                       np.asarray(r.faces, dtype=np.int64)) for r in results]
            repaired, faces, labels, starts = _stack(pieces)
            final, _ = _split_frozen(_detect(repaired, faces), labels,
                                     is_fixed)
            remaining = _count_by_pair(final, labels, names)
            print(f"Crossings left, all surfaces: {remaining or 'none'}",
                  flush=True)
            stats["final"] = remaining
            fallback_on = trim_leftovers
            return _finish(results, stats, output_paths, remaining,
                           fallback_on, require_clean)

    inside = _nesting(surfaces)
    for i, j in zip(*np.nonzero(inside)):
        print(f"{names[i]} is inside {names[j]}", flush=True)

    original, faces, labels, starts = _stack(surfaces)
    movable = ~is_fixed[np.repeat(np.arange(len(surfaces)), np.diff(starts))]
    for k in np.nonzero(is_fixed)[0]:
        print(f"{names[k]} is frozen", flush=True)
    edge = _compute_median_edge_length(pymesh.form_mesh(original, faces))
    scale = edge if units == "edge" else 1.0
    adjacency = _vertex_adjacency(faces, len(original))
    degree = np.maximum(np.asarray(adjacency.sum(axis=1)).ravel(), 1)
    sign = _outward_sign(original, faces)
    limit = max_displacement * scale
    print("Starting push...", flush=True)
    start = time.time()

    # `base` is the movement already banked (the best state when the step was
    # last made smaller); `displacement` is the movement since then. The
    # smoothing below acts on `displacement` only, so after a step-down it
    # works on small new pushes, not on the whole accumulated movement.
    base = np.zeros_like(original)
    if settle_walls and len(surfaces) > 1 and max_iters > 0:
        pairs, _ = _split_frozen(_detect(original, faces), labels, is_fixed)
        move, settled = _settle_walls(
            original, faces, labels, starts, pairs, inside, sign, adjacency,
            movable, limit, settle_clearance * scale, rings)
        if settled:
            after, _ = _split_frozen(_detect(original + move, faces), labels,
                                     is_fixed)
            stats["start"] = _count_by_pair(pairs, labels, names)
            for (s, t), count in sorted(settled.items()):
                print(f"Sunk wall: {count:,} points of {names[s]} on the "
                      f"wrong side of {names[t]}", flush=True)
            if len(after) < len(pairs):
                base = move
                print(f"Moved them back: {len(pairs):,} -> {len(after):,} "
                      f"crossings", flush=True)
            else:
                print(f"Moving them back would leave {len(after):,} "
                      f"crossings (from {len(pairs):,}); not used",
                      flush=True)
            stats["settled"] = {f"{names[s]} in {names[t]}": c
                                for (s, t), c in settled.items()}
    displacement = np.zeros_like(original)
    best, best_displacement, stale = None, base.copy(), 0
    current_step, steps_used = step, [step]
    smoothing_now, polished = smoothing_iterations, False
    last_total, allowed, guarded = np.zeros_like(original), None, 0
    redirected = 0
    iteration = 0
    if max_iters == 0:
        # No push (for example to go straight to the fallback with surfaces
        # pushed in an earlier run): just count what is there.
        pairs, _ = _split_frozen(_detect(original, faces), labels, is_fixed)
        best = len(pairs)
        stats["start"] = _count_by_pair(pairs, labels, names)
        print(f"No push. Crossings: {stats['start'] or 'none'}", flush=True)
    for iteration in range(1, max_iters + 1):
        vertices = original + (base + displacement)
        pairs, frozen_count = _split_frozen(_detect(vertices, faces), labels,
                                            is_fixed)
        if guard_self:
            if allowed is None:
                # The input's own self-crossings (if any) are not ours to
                # block; everything else that appears is.
                allowed = np.zeros(len(original), dtype=bool)
                own = pairs[labels[pairs[:, 0]] == labels[pairs[:, 1]]]
                allowed[faces[own.ravel()].ravel()] = True
                allowed |= (adjacency @ allowed.astype(float)) > 0
            for _ in range(5):
                new = _new_self_pairs(pairs, faces, labels, is_fixed, allowed)
                if len(new) == 0:
                    break
                total = base + displacement
                _undo_around(new, faces, adjacency, rings, total, last_total)
                displacement = total - base
                guarded += len(new)
                vertices = original + (base + displacement)
                pairs, frozen_count = _split_frozen(
                    _detect(vertices, faces), labels, is_fixed)
        if best is None or len(pairs) < best:
            best, best_displacement, stale = (
                len(pairs), base + displacement, 0)
        else:
            stale += 1
        if iteration == 1:
            initial = _count_by_pair(pairs, labels, names)
            stats.setdefault("start", initial)
            print(f"Crossings at the start: {initial or 'none'}", flush=True)
            if frozen_count:
                print(f"  ({frozen_count:,} more are between frozen surfaces "
                      f"and are left as they are)", flush=True)
        if verbose:
            moved = np.linalg.norm(base + displacement, axis=1)
            print(f"Push {iteration}: {len(pairs):,} crossings "
                  f"{_count_by_pair(pairs, labels, names)}, max move "
                  f"{moved.max():.3f}", flush=True)
        if len(pairs) == 0:
            break
        if stale >= (polish_patience if polished else patience):
            if (not polished and step_decay < 1.0
                    and current_step * step_decay >= min_step):
                # Stalled: bank the best state and take smaller steps from it.
                current_step *= step_decay
                steps_used.append(current_step)
                base = best_displacement.copy()
                last_total = best_displacement.copy()
                displacement = np.zeros_like(original)
                stale = -1  # the best state is counted again next round
                print(f"Stalled at {best:,} crossings after round "
                      f"{iteration}; back to the best state, step now "
                      f"{current_step:g}", flush=True)
                continue
            if polish and not polished:
                # Last stage: no smoothing, so the movement on the vertices
                # of the few crossings left can grow until they have cleared.
                polished, smoothing_now = True, 0
                current_step = min(polish_step, current_step)
                steps_used.append(current_step)
                base = best_displacement.copy()
                last_total = best_displacement.copy()
                displacement = np.zeros_like(original)
                stale = -1
                print(f"Stalled at {best:,} crossings after round "
                      f"{iteration}; last stage: smoothing off, step "
                      f"{current_step:g}", flush=True)
                continue
            break

        normals = _vertex_normals(vertices, faces) * sign[:, None]
        inward, outward = _push_directions(pairs, faces, labels, inside)
        if local_directions and len(surfaces) > 1:
            push, pushed = _side_pushes(vertices, faces, labels, starts,
                                        pairs, inside, sign)
            pushed = pushed[:len(inward)] & movable[:len(inward)]
            redirected += int(pushed.sum())
            inward &= ~pushed
            outward &= ~pushed
        else:
            pushed = np.zeros(len(inward), dtype=bool)
        inward &= movable[:len(inward)]    # frozen surfaces never move
        outward &= movable[:len(outward)]
        last_total = base + displacement
        displacement[inward] -= current_step * scale * normals[inward]
        displacement[outward] += current_step * scale * normals[outward]
        if pushed.any():
            displacement[:len(pushed)][pushed] += (
                current_step * scale * push[:len(pushed)][pushed])
        # Re-spreads the running movement, as in push_apart_repair.
        displacement = _spread(displacement, inward | outward | pushed,
                               adjacency,
                               degree, rings, smoothing_now)
        # The limit is on the total movement from the original surface.
        displacement = _cap(base + displacement, limit) - base

    repaired = original + best_displacement
    moved = np.linalg.norm(best_displacement, axis=1)
    if moved[~movable].any():
        raise RuntimeError("A frozen surface moved; this is a bug.")
    if local_directions and len(surfaces) > 1:
        print(f"Local directions: {redirected:,} point pushes straight off "
              f"the other surface (summed over rounds).", flush=True)
        stats["redirected"] = redirected
    if guard_self:
        print(f"Self-crossing guard: {guarded:,} new self-crossings undone.",
              flush=True)
    print(f"Pushing done in {time.time() - start:.1f}s ({iteration} rounds).",
          flush=True)
    if len(steps_used) > 1:
        print("  Steps used: " + " -> ".join(f"{s:g}" for s in steps_used)
              + " (smaller each time the count stalled"
              + ("; the last stage had no smoothing)" if polished else ")"),
              flush=True)
    for k, name in enumerate(names):
        mine = moved[starts[k]:starts[k + 1]]
        shifted = mine[mine > 1e-9]
        print(f"  {name}{' (frozen)' if is_fixed[k] else ''}: "
              f"{len(shifted):,} of {len(mine):,} vertices moved, "
              f"mean {shifted.mean() if len(shifted) else 0:.3f}, "
              f"max {mine.max():.3f}", flush=True)
    if verbose:
        _report_triangles("Push check", original, repaired, faces)

    stats["after_push"] = _count_by_pair(
        _split_frozen(_detect(repaired, faces), labels, is_fixed)[0], labels,
        names)
    if len(surfaces) > 1 and best and trim_leftovers:
        # Several surfaces: trim (or, for a frozen inner surface, cover) what
        # still crosses, near the crossings only. Surfaces change, so
        # `faces`, `labels` and `starts` are rebuilt.
        print("Trimming remaining crossings...", flush=True)
        pieces = [(repaired[starts[k]:starts[k + 1]],
                   faces[labels == k] - starts[k])
                  for k in range(len(surfaces))]
        pieces = _clear_leftovers(pieces, names, inside, is_fixed, scale,
                                  trim_pad, max_tries=trim_tries)
        repaired, faces, labels, starts = _stack(pieces)
    if len(surfaces) == 1:
        # Single surface: whatever is left can be cut, and walls can be
        # opened up. Both change the mesh, so `labels` and `starts` follow.
        if best and cut_leftovers:
            print("Cutting remaining intersections...", flush=True)
            cut_options = (dict(fairing="smoothing", refine_patches=True)
                           if smooth_patches else dict(fairing="none"))
            current = pymesh.form_mesh(repaired, faces)
            if verbose:
                cut = cut_repair(current, **cut_options)
            else:
                with contextlib.redirect_stdout(io.StringIO()) as cut_log:
                    cut = cut_repair(current, **cut_options)
                if "Reached max_passes" in cut_log.getvalue():
                    print("  Warning: cut_repair ran out of passes with "
                          "crossings remaining.", flush=True)
            repaired = np.asarray(cut.vertices, dtype=float)
            faces = np.asarray(cut.faces, dtype=np.int64)
            if len(_detect(repaired, faces)):
                print("Rebuilding the crossings cutting left...", flush=True)
                repaired, faces = _rebuild_outside(repaired, faces)
        if clearance > 0:
            print("Opening gaps...", flush=True)
            repaired = _open_gaps(repaired, faces, clearance * scale,
                                  step * scale, rings, smoothing_iterations,
                                  limit, max_iters, patience, verbose)
        labels = np.zeros(len(faces), dtype=np.int64)
        starts = np.array([0, len(repaired)])

    if flip_squashed:
        faces = faces.copy()
        before = faces.copy()
        mine = ~is_fixed[labels]
        squashed = int((_min_angles(repaired, faces)[mine]
                        < squashed_angle).sum())
        flipped, undone = _flip_squashed(repaired, faces, squashed_angle)
        faces[~mine] = before[~mine]   # frozen surfaces keep their triangles
        left = int((_min_angles(repaired, faces)[mine]
                    < squashed_angle).sum())
        print(f"Flipped {flipped:,} edges ({undone} put back because faces "
              f"crossed): {squashed:,} -> {left:,} triangles with a corner "
              f"under {squashed_angle:g} degrees.", flush=True)

    final, frozen_left = _split_frozen(_detect(repaired, faces), labels,
                                       is_fixed)
    remaining = _count_by_pair(final, labels, names)
    print(f"Crossings left: {remaining or 'none'}", flush=True)
    if frozen_left:
        print(f"  (plus {frozen_left:,} between frozen surfaces, unchanged)",
              flush=True)

    stats["final"] = remaining
    stats["volume_change_percent"] = {}
    for k in range(len(surfaces)):
        before = trimesh.Trimesh(*surfaces[k], process=False).volume
        after = trimesh.Trimesh(repaired[starts[k]:starts[k + 1]],
                                faces[labels == k] - starts[k],
                                process=False).volume
        stats["volume_change_percent"][names[k]] = (
            round(100 * (abs(after) - abs(before)) / abs(before), 3)
            if before else None)
    _report_stats(stats)
    fallback_on = (trim_leftovers if len(surfaces) > 1 else cut_leftovers)

    results = []
    for k in range(len(surfaces)):
        results.append(trimesh.Trimesh(repaired[starts[k]:starts[k + 1]],
                                       faces[labels == k] - starts[k],
                                       process=False))
    return _finish(results, stats, output_paths, remaining, fallback_on,
                   require_clean)


# Saves the results (marked .NOT_CLEAN if crossings are left after the
# fallback) and the stats, and refuses to return an unclean result.
def _finish(results, stats, output_paths, remaining, fallback_on,
            require_clean):
    clean = not remaining
    if output_paths:
        for result, path in zip(results, output_paths):
            if not clean and fallback_on:
                root, extension = os.path.splitext(path)
                path = root + ".NOT_CLEAN" + extension
            result.export(path)
        folder = os.path.dirname(os.path.abspath(output_paths[0]))
        with open(os.path.join(folder, "push_apart_stats.json"), "w") as handle:
            json.dump(stats, handle, indent=2)
    if not clean and fallback_on and require_clean:
        raise RuntimeError(f"Crossings are still left after every fallback: "
                           f"{remaining}. Nothing was saved under the normal "
                           f"names (look for .NOT_CLEAN files).")
    return results


# The `push_apart_multi` terminal command: reads the surfaces, repairs them
# and saves each one to its own file. Run `push_apart_multi -h` for options.
def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="push_apart",
        description="Fix crossings in one surface, or between several "
                    "surfaces, by pushing them apart.")
    parser.add_argument("inputs", nargs="+",
                        help="One or more surfaces (.stl, .ply, .obj, ...), "
                             "in any order.")
    parser.add_argument("-o", "--output", "--output-dir", dest="output",
                        help="Where to save, as push_apart_<input name>: a "
                             "folder (needed for several surfaces), or for "
                             "one surface also a file name. Default: next "
                             "to each input.")
    parser.add_argument("-s", "--step", type=float, default=0.2,
                        help="How far crossing points move per round, in mm "
                             "(default 0.2).")
    parser.add_argument("--no-push", action="store_true",
                        help="Skip the push and go straight to the fallback "
                             "(for surfaces pushed in an earlier run).")
    parser.add_argument("-l", "--limit", type=float, default=3.0,
                        help="Furthest any point may move in total, in mm "
                             "(default 3).")
    parser.add_argument("-e", "--edge-units", action="store_true",
                        help="Measure --step and --limit in triangle sides "
                             "instead of mm (for meshes not in mm).")
    parser.add_argument("-g", "--gaps", type=float, nargs="?", const=0.25,
                        default=0, metavar="MM",
                        help="One surface only: leave at least MM between "
                             "walls that touch (default 0.25 if no number).")
    parser.add_argument("--no-cut", action="store_true",
                        help="One surface only: don't cut the crossings left "
                             "after pushing.")
    parser.add_argument("--no-trim", action="store_true",
                        help="Several surfaces: don't trim off what still "
                             "sticks out through the outer surface at the "
                             "end.")
    parser.add_argument("--smooth", action="store_true",
                        help="Make the cut patches finer and smooth them "
                             "into the surrounding surface.")
    parser.add_argument("-f", "--fixed", action="append", default=[],
                        metavar="FILE",
                        help="A surface to freeze: it is checked but never "
                             "moves, and isn't saved (it is unchanged). Can "
                             "be given several times.")
    parser.add_argument("--guard-self", action="store_true",
                        help="Undo any push that makes a moving surface "
                             "cross itself where the input didn't (always "
                             "on for several surfaces).")
    parser.add_argument("--no-guard-self", action="store_true",
                        help="Turn the self-crossing guard off, even for "
                             "several surfaces.")
    parser.add_argument("--no-settle", action="store_true",
                        help="Several surfaces: skip moving sunk walls back "
                             "before the push.")
    parser.add_argument("--pair-directions", action="store_true",
                        help="Push by which surface is inside which only, "
                             "without checking each crossing point's side "
                             "(the old behaviour, for comparisons).")
    parser.add_argument("--no-flip", action="store_true",
                        help="Don't flip the edges of squashed triangles at "
                             "the end.")
    parser.add_argument("--squashed-angle", type=float, default=2.0,
                        metavar="DEG",
                        help="Triangles with a corner under DEG degrees get "
                             "flipped (default 2).")
    parser.add_argument("--no-step-down", action="store_true",
                        help="Don't switch to a smaller step when the "
                             "crossing count stalls; just stop.")
    parser.add_argument("--step-decay", type=float, default=0.5,
                        metavar="FACTOR",
                        help="What the step is multiplied by each time the "
                             "count stalls (default 0.5).")
    parser.add_argument("--min-step", type=float, default=0.005,
                        help="The step never goes below this, in the same "
                             "units as --step (default 0.005).")
    parser.add_argument("--no-polish", action="store_true",
                        help="Skip the last stage (smoothing off) that "
                             "clears the few crossings left once the steps "
                             "can't get smaller.")
    parser.add_argument("--polish-step", type=float, default=0.01,
                        help="Step of that last stage, in the same units as "
                             "--step (default 0.01).")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="Print a line for every round, not just the "
                             "summaries.")
    args = parser.parse_args(argv)

    every = args.inputs + args.fixed
    for path in every:
        if not os.path.isfile(path):
            parser.error(f"input file not found: {path}")
    base_names = [os.path.basename(path) for path in every]
    if len(set(base_names)) < len(base_names):
        parser.error("inputs need different file names, or they would "
                     "overwrite each other in the output folder")
    movable_names = base_names[:len(args.inputs)]
    if len(every) == 1:
        output_paths = [_output_path(args.inputs[0], args.output)]
    elif args.output is None:
        output_paths = [os.path.join(os.path.dirname(path),
                                     "push_apart_" + os.path.basename(path))
                        for path in args.inputs]
    else:
        os.makedirs(args.output, exist_ok=True)
        output_paths = [os.path.join(args.output, "push_apart_" + name)
                        for name in movable_names]
    push_apart_multi_repair(
        [pymesh.load_mesh(path) for path in every],
        fixed=list(range(len(args.inputs), len(every))),
        guard_self=(False if args.no_guard_self
                    else True if args.guard_self else None),
        local_directions=not args.pair_directions,
        settle_walls=not args.no_settle,
        names=[os.path.splitext(name)[0] for name in base_names],
        step=args.step, max_displacement=args.limit,
        max_iters=0 if args.no_push else 300,
        step_decay=1.0 if args.no_step_down else args.step_decay,
        min_step=args.min_step, polish=not args.no_polish,
        polish_step=args.polish_step,
        flip_squashed=not args.no_flip, squashed_angle=args.squashed_angle,
        units="edge" if args.edge_units else "mm", verbose=args.verbose,
        cut_leftovers=not args.no_cut, smooth_patches=args.smooth,
        trim_leftovers=not args.no_trim,
        clearance=args.gaps, output_paths=output_paths)
    for path in output_paths:
        print(f"Saved {path}")
    print("Finished!")


if __name__ == '__main__':
    main()
