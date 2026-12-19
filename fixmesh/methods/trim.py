"""Clear the last crossings between two nested surfaces by trimming the inner one.

push_apart moves walls apart, which works until a wall has nowhere left to go.
What is left is a few small spots where the inner surface (white matter)
still sticks out through the outer one (gray matter), for example where the
gray matter surface is simply too small for the white matter underneath it.

Cutting those faces out and patching the holes (cut_repair) is the wrong tool
here. White matter is one surface joined across the hemispheres, and cutting
at those joins tears it apart and loses a large part of it. So this does the
smallest thing that clears the crossing: it slices off only the part of the
inner surface that sticks out, and only close to the crossings.

1. Find the faces of the inner surface that cross the outer surface.
2. Put a box around every cluster of crossings (the boxes are the only places
   anything is changed; the rest of the inner surface stays exactly as it is).
3. Inside the boxes, remove the part of the inner surface that lies outside
   the outer one. The outer surface is shrunk by a hair first (`gap`), so the
   trimmed edge ends up just inside it instead of touching it.
4. Drop any small floating fragment the trim leaves behind.
5. Rounding leaves a few tiny crossings, so slice again around those (up to
   three times). Whatever still crosses is nudged inward a little at a time,
   as long as that keeps lowering the number of crossings.

The outer surface is never changed. Both surfaces must be closed (no holes).
"""
import numpy as np
import pymesh
import trimesh
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

# Boolean engine. libigl's works from winding numbers, so surfaces that touch
# themselves or have an edge shared by more than two faces are fine; CGAL's
# refuses those, and crashed on some brain surfaces.
ENGINE = "igl"


# Gives the surface with its triangles facing outward (a closed surface that
# is inside out has negative volume), which the boolean operations need.
def _outward(vertices, faces):
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    if mesh.volume < 0:
        mesh.invert()
    return np.asarray(mesh.vertices, dtype=float), np.asarray(
        mesh.faces, dtype=np.int64)


# Crossings of the inner surface: the faces of it that cross the outer
# surface, how many crossings that is, and how many times it crosses itself.
def _crossings(inner, outer):
    outer_count = len(outer[1])
    vertices = np.vstack([outer[0], inner[0]])
    faces = np.vstack([outer[1], inner[1] + len(outer[0])])
    pairs = np.asarray(pymesh.detect_self_intersection(
        pymesh.form_mesh(vertices, faces))).reshape(-1, 2)
    in_outer = pairs < outer_count
    between = in_outer[:, 0] != in_outer[:, 1]
    own = ~in_outer[:, 0] & ~in_outer[:, 1]
    pairs = pairs[between]
    inner_side = np.where(pairs[:, 0] >= outer_count, pairs[:, 0], pairs[:, 1])
    return np.unique(inner_side - outer_count), len(pairs), int(own.sum())


# One padded box around every cluster of nearby points, joined into one
# closed shape. Points closer than `link` to each other share a cluster.
def _boxes_around(points, link, pad):
    near = cKDTree(points).query_pairs(link, output_type="ndarray")
    graph = sparse.coo_matrix((np.ones(len(near)), (near[:, 0], near[:, 1])),
                              shape=(len(points), len(points)))
    _, cluster = connected_components(graph, directed=False)
    region = None
    for label in np.unique(cluster):
        spot = points[cluster == label]
        low, high = spot.min(axis=0) - pad, spot.max(axis=0) + pad
        box = trimesh.creation.box(extents=high - low)
        box.apply_translation((low + high) / 2)
        box = pymesh.form_mesh(box.vertices, box.faces)
        region = box if region is None else pymesh.boolean(
            region, box, "union", engine=ENGINE)
    return region


# The surface moved along its normals by `gap`: inward (shrunk) for a
# negative gap, outward (grown) for a positive one. Where that makes it cross
# itself (walls resting right against each other, which cross at any gap),
# those spots and their neighbors are left where they were, a ring wider
# each time, until nothing crosses. The surface as given doesn't cross
# itself, so this always ends. Returns the moved surface and the points that
# were held.
def _offset(surface, gap, max_rings=20):
    mesh = trimesh.Trimesh(surface[0], surface[1], process=False)
    faces = np.asarray(mesh.faces)
    step = gap * np.asarray(mesh.vertex_normals)
    held = np.zeros(len(mesh.vertices), dtype=bool)
    for _ in range(max_rings):
        moved = pymesh.form_mesh(mesh.vertices + step * ~held[:, None], faces)
        pairs = np.asarray(pymesh.detect_self_intersection(moved))
        if len(pairs) == 0:
            return moved, np.asarray(mesh.vertices)[held]
        held[faces[pairs.ravel()].ravel()] = True
        held[faces[held[faces].any(axis=1)].ravel()] = True
    raise RuntimeError("the surface crosses itself when offset")


def _shrunk(outer, gap):
    return _offset(outer, -gap)[0]


# Keeps only the pieces of a surface bigger than `min_volume`.
def _drop_fragments(vertices, faces, min_volume):
    pieces = trimesh.Trimesh(vertices, faces, process=False).split(
        only_watertight=False)
    kept = [piece for piece in pieces if abs(piece.volume) >= min_volume]
    if len(kept) in (0, len(pieces)):
        return vertices, faces, 0
    joined = trimesh.util.concatenate(kept)
    return (np.asarray(joined.vertices, dtype=float),
            np.asarray(joined.faces, dtype=np.int64), len(pieces) - len(kept))


# Changes `surface` inside boxes around its faces that cross `other`:
#   "nested":   removes what lies outside `other` shrunk by `gap`
#               (surface is the inner one and sticks out through other)
#   "neighbor": removes what lies inside `other` grown by `gap`
#               (the two sit side by side)
#   "cover":    adds what of `other` grown by `gap` lies outside it
#               (surface is the outer one; other pokes through it and can't
#               move, so the outer one grows over it)
#
# Where `other` couldn't be offset (its walls rest against each other, see
# _offset), the trimmed edge would end exactly on `other` and still touch it.
# So when removing, everything within `punch` of those spots is removed too:
# there is no room for the surface there anyway.
def _slice_off(surface, other, found, pad, link, gap, mode="nested",
               punch=0.5):
    centres = surface[0][surface[1][found]].mean(axis=1)
    boxes = _boxes_around(centres, link, pad)
    moved, held = _offset(other, -gap if mode == "nested" else gap)
    if mode == "nested":
        cutter = pymesh.boolean(boxes, moved, "difference", engine=ENGINE)
    else:
        cutter = pymesh.boolean(boxes, moved, "intersection", engine=ENGINE)
    if mode != "cover" and len(held):
        near, _ = cKDTree(centres).query(held, distance_upper_bound=pad)
        held = held[np.isfinite(near)]
        if len(held):
            cutter = pymesh.boolean(cutter,
                                    _boxes_around(held, punch, punch),
                                    "union", engine=ENGINE)
    operation = "union" if mode == "cover" else "difference"
    result = pymesh.boolean(pymesh.form_mesh(*surface), cutter, operation,
                            engine=ENGINE)
    return (np.asarray(result.vertices, dtype=float),
            np.asarray(result.faces, dtype=np.int64))


# Moves the faces that still cross inward a little at a time (the faces and
# their neighbors, along their outward normals; a negative step moves them
# outward). A nudge that folds
# a thin part into itself shows up as new self-crossings, so the best state
# seen is kept, and it stops once nudging has stopped helping.
def _nudge_inward(inner, outer, step, max_nudges, patience=5):
    vertices, faces = inner[0], inner[1]
    found, between, own = _crossings(inner, outer)
    best, best_vertices, stale = (between + own, between), vertices, 0
    for _ in range(max_nudges):
        if between == 0 or stale >= patience:
            break
        touched = np.zeros(len(vertices), dtype=bool)
        touched[faces[found].ravel()] = True
        touched[faces[touched[faces].any(axis=1)].ravel()] = True
        normals = trimesh.Trimesh(vertices, faces,
                                  process=False).vertex_normals
        vertices = vertices.copy()
        vertices[touched] -= step * normals[touched]
        found, between, own = _crossings((vertices, faces), outer)
        if between + own < best[0]:
            best, best_vertices, stale = (between + own, between), vertices, 0
        else:
            stale += 1
    return best_vertices, best[1]


# Pulls the corners of the faces that still cross onto the right side of
# `other`: each one that is on the wrong side (outside `other` when nested,
# inside it otherwise) goes to the nearest point of `other` and then `gap`
# past it. The corners of faces next to them follow by half as much, so the
# pull doesn't make a spike. Repeats while that lowers the count, and keeps
# the best state seen (a pull that folds the surface into itself shows up as
# new self-crossings).
def _pull_across(surface, other, gap, mode, rounds=10):
    vertices, faces = surface
    other_mesh = pymesh.form_mesh(*other)
    adjacency = sparse.coo_matrix(
        (np.ones(faces.size), (np.repeat(np.arange(len(faces)), 3),
                               faces.ravel())),
        shape=(len(faces), len(vertices))).tocsr()
    found, between, own = _crossings((vertices, faces), other)
    best, best_vertices = (between + own, between), vertices
    for _ in range(rounds):
        if between == 0:
            break
        corners = np.unique(faces[found].ravel())
        _, nearest_face, nearest = pymesh.distance_to_mesh(
            other_mesh, vertices[corners])
        winding = pymesh.compute_winding_number(other_mesh,
                                                vertices[corners])
        normals = trimesh.Trimesh(*other, process=False).face_normals[
            nearest_face]
        if mode == "nested":
            # Inside is against the outward normal.
            target = nearest - gap * normals
            wrong = winding < 0.5
        else:
            target = nearest + gap * normals
            wrong = winding > 0.5
        # Corners right at the surface count as wrong too: they are what
        # makes faces touch.
        close = np.linalg.norm(vertices[corners] - nearest, axis=1) < gap
        move = corners[wrong | close]
        if len(move) == 0:
            break
        shift = np.zeros_like(vertices)
        shift[move] = (target - vertices[corners])[wrong | close]
        vertices = vertices + shift
        # Neighbors (sharing a face with a moved corner) follow by half the
        # mean shift of the moved corners they touch.
        shares = (adjacency[:, move].T @ adjacency).tocsr()   # move x all
        shares.data[:] = 1
        totals = np.asarray(shares.sum(axis=0)).ravel()
        around = np.setdiff1d(np.nonzero(totals)[0], move)
        follow = (shares.T @ shift[move])[around] / totals[around, None]
        vertices[around] += 0.5 * follow
        found, between, own = _crossings((vertices, faces), other)
        if between + own < best[0]:
            best, best_vertices = (between + own, between), vertices
    return best_vertices, best[1]


def trim_inner_surface(inner, outer, pad=4.0, link=3.0, gap=0.005,
                       min_fragment_volume=200.0, nudge_step=0.02,
                       max_nudges=40, max_rounds=3, max_loss=0.5,
                       verbose=False, mode="nested", punch=0.5):
    """Slice off the part of `inner` that sticks out through `outer`.

    `mode` picks the case (see also trim_neighbor and cover_inner_surface):
    "nested" (the default) trims the inner surface where it sticks out;
    "neighbor" trims a surface where it lies inside one beside it; "cover"
    grows the outer surface (passed as `inner`) over the inner one (passed
    as `outer`) where it pokes through, for when the inner one can't change.

    Args:
        inner (tuple): (vertices, faces) of the surface to trim. Closed.
        outer (tuple): (vertices, faces) of the surface it should sit inside.
            Closed, and never changed.
        pad (float): How far each box extends past its crossings. It has to
            reach past the deepest part that sticks out. Default 4 (mm).
        link (float): Crossings closer than this share a box. Default 3 (mm).
        gap (float): How far inside the outer surface the trimmed edge ends.
            Default 0.005 (mm).
        min_fragment_volume (float): Floating fragments smaller than this
            are dropped. Default 200 (cubic mm).
        nudge_step (float): Size of each last inward nudge. Default 0.02 (mm).
        max_nudges (int): How many nudges to try at most.
        max_rounds (int): How many times to slice, each time around the
            crossings the last slice left. Default 3.
        max_loss (float): Largest share of the inner surface's volume the
            trim may remove. More than this means something went wrong (for
            example boxes big enough to swallow the whole outer surface), and
            a RuntimeError is raised instead of returning a ruined surface.
        punch (float): Where the outer surface's walls rest against each
            other, everything of the inner surface within this distance is
            removed too (see _slice_off). Default 0.5 (mm).
        verbose (bool): Print what each step did.

    Returns:
        tuple: ((vertices, faces) of the trimmed surface, number of crossings
        between the two surfaces left). Everything is in the input's units.
    """
    inner, outer = _outward(*inner), _outward(*outer)
    found, start, _ = _crossings(inner, outer)
    if start == 0:
        return inner, 0
    before = trimesh.Trimesh(*inner, process=False).volume
    vertices, faces = inner
    # Each slice leaves a few tiny crossings from rounding; slicing again
    # around what is left can clear them. But slicing a surface that just
    # came out of a slice can leave slivers that cross each other, so a
    # slice that makes the surface cross itself more is thrown away.
    _, _, own = _crossings((vertices, faces), outer)
    rounds = 0
    for attempt in range(1, max_rounds + 1):
        new_vertices, new_faces = _slice_off((vertices, faces), outer, found,
                                             pad, link, gap, mode, punch)
        new_found, new_between, new_own = _crossings(
            (new_vertices, new_faces), outer)
        if attempt > 1 and new_own > own:
            break
        vertices, faces, found, between, own = (
            new_vertices, new_faces, new_found, new_between, new_own)
        rounds = attempt
        if between == 0:
            break
    vertices, faces, dropped = _drop_fragments(vertices, faces,
                                               min_fragment_volume)
    vertices, left = _pull_across((vertices, faces), outer, 2 * gap, mode)
    if left:
        step = -nudge_step if mode == "cover" else nudge_step
        vertices, left = _nudge_inward((vertices, faces), outer, step,
                                       max_nudges)
    after = (trimesh.Trimesh(vertices, faces, process=False).volume
             if len(faces) else 0.0)
    if abs(before - after) > max_loss * before:
        raise RuntimeError(f"the trim would change the volume by "
                           f"{100 * (after - before) / before:+.0f}%; is "
                           f"`pad` too large for this mesh?")
    if verbose:
        print(f"  Trim: {start:,} crossings -> {left:,} left after "
              f"{rounds} slice(s); {dropped} fragments dropped.", flush=True)
    return (vertices, faces), left


def trim_neighbor(surface, other, **options):
    """Slice off the part of `surface` that lies inside `other`, for two
    surfaces side by side (neither inside the other). `other` is not
    changed, and the trimmed edge ends `gap` outside it. Takes the same
    options as trim_inner_surface and returns the same."""
    return trim_inner_surface(surface, other, mode="neighbor", **options)


def cover_inner_surface(outer, inner, **options):
    """Grow `outer` over the parts of `inner` that poke through it, for when
    `inner` can't change (it is frozen). `inner` is not changed, and the
    grown part ends `gap` outside it. Takes the same options as
    trim_inner_surface and returns (outer's new (vertices, faces),
    crossings left)."""
    return trim_inner_surface(outer, inner, mode="cover", **options)
