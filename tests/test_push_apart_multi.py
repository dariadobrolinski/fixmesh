from pathlib import Path
import sys
import tempfile
import unittest
import unittest.mock

import numpy as np
import open3d as o3d
import pymesh
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fixmesh.methods import push_apart_multi as PM  # noqa: E402


def _sphere(radius, center=(0, 0, 0), subdivisions=4):
    sphere = trimesh.creation.icosphere(subdivisions=subdivisions,
                                        radius=radius)
    return pymesh.form_mesh(sphere.vertices + np.array(center, dtype=float),
                            sphere.faces)


def _crossings(results):
    surfaces = [(np.asarray(r.vertices), np.asarray(r.faces)) for r in results]
    vertices, faces, _, _ = PM._stack(surfaces)
    return len(PM._detect(vertices, faces))


def _as_surface(mesh):
    return np.asarray(mesh.vertices), np.asarray(mesh.faces, dtype=np.int64)


class NestingTests(unittest.TestCase):
    def test_small_sphere_is_inside_big_one(self):
        inside = PM._nesting([_as_surface(_sphere(1)), _as_surface(_sphere(2))])
        self.assertTrue(inside[0, 1])
        self.assertFalse(inside[1, 0])

    def test_side_by_side_spheres_are_not_nested(self):
        inside = PM._nesting([_as_surface(_sphere(1)),
                              _as_surface(_sphere(1, (1.5, 0, 0)))])
        self.assertFalse(inside.any())


class PushDirectionTests(unittest.TestCase):
    def setUp(self):
        # Surface 0 has faces 0-1, surface 1 has faces 2-3.
        self.faces = np.array([[0, 1, 2], [1, 2, 3], [4, 5, 6], [5, 6, 7]])
        self.labels = np.array([0, 0, 1, 1])

    def directions(self, pairs, inside):
        return PM._push_directions(np.array(pairs), self.faces, self.labels,
                                   np.array(inside))

    def test_nested_inner_goes_in_and_outer_goes_out(self):
        inward, outward = self.directions(
            [[0, 2]], [[False, True], [False, False]])
        self.assertEqual(np.nonzero(inward)[0].tolist(), [0, 1, 2])
        self.assertEqual(np.nonzero(outward)[0].tolist(), [4, 5, 6])

    def test_side_by_side_both_go_in(self):
        inward, outward = self.directions(
            [[0, 2]], [[False, False], [False, False]])
        self.assertEqual(np.nonzero(inward)[0].tolist(), [0, 1, 2, 4, 5, 6])
        self.assertFalse(outward.any())

    def test_self_crossing_goes_in_even_when_nested(self):
        inward, outward = self.directions(
            [[2, 3]], [[False, True], [False, False]])
        self.assertEqual(np.nonzero(inward)[0].tolist(), [4, 5, 6, 7])
        self.assertFalse(outward.any())


class RepairTests(unittest.TestCase):
    def test_nested_surfaces_separate_with_inner_inside(self):
        inner, outer = _sphere(1.0, (0.15, 0, 0)), _sphere(1.1)
        results = PM.push_apart_multi_repair([inner, outer], step=0.02,
                                             max_displacement=0.3)
        self.assertEqual(_crossings(results), 0)
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(
            o3d.core.Tensor(results[1].vertices.astype(np.float32)),
            o3d.core.Tensor(results[1].faces.astype(np.uint32)))
        occupancy = scene.compute_occupancy(o3d.core.Tensor(
            results[0].vertices.astype(np.float32))).numpy()
        self.assertTrue(occupancy.all())

    def test_side_by_side_surfaces_separate(self):
        results = PM.push_apart_multi_repair(
            [_sphere(1.0), _sphere(1.0, (1.9, 0, 0))], step=0.02,
            max_displacement=0.3)
        self.assertEqual(_crossings(results), 0)

    def test_faces_are_kept_when_nothing_gets_flipped(self):
        meshes = [_sphere(1.0), _sphere(1.0, (1.9, 0, 0))]
        results = PM.push_apart_multi_repair(meshes, step=0.02,
                                             max_displacement=0.3,
                                             flip_squashed=False)
        for mesh, result in zip(meshes, results):
            self.assertTrue(np.array_equal(mesh.faces, result.faces))

    def test_surfaces_that_dont_cross_are_left_alone(self):
        meshes = [_sphere(1.0), _sphere(2.0)]
        results = PM.push_apart_multi_repair(meshes)
        for mesh, result in zip(meshes, results):
            self.assertTrue(np.allclose(mesh.vertices, result.vertices))

    def test_too_far_to_separate_stays_within_limit(self):
        meshes = [_sphere(1.0), _sphere(1.0, (1.0, 0, 0))]
        results = PM.push_apart_multi_repair(meshes, step=0.02,
                                             max_displacement=0.1,
                                             trim_leftovers=False)
        for mesh, result in zip(meshes, results):
            moved = np.linalg.norm(result.vertices - mesh.vertices, axis=1)
            self.assertLessEqual(moved.max(), 0.1 + 1e-9)

    def test_no_surfaces_is_refused(self):
        with self.assertRaises(ValueError):
            PM.push_apart_multi_repair([])

    def test_clearance_needs_one_surface(self):
        with self.assertRaises(ValueError):
            PM.push_apart_multi_repair([_sphere(1.0), _sphere(2.0)],
                                       clearance=0.1)

    def test_one_surface_works_and_keeps_its_faces(self):
        mesh = _sphere(1.0)
        (result,) = PM.push_apart_multi_repair([mesh], cut_leftovers=False)
        self.assertTrue(np.array_equal(mesh.faces, result.faces))
        self.assertEqual(len(PM._detect(np.asarray(result.vertices),
                                        np.asarray(result.faces))), 0)

    def test_single_command_saves_next_to_input(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "a.ply"
            pymesh.save_mesh(str(path), _sphere(1.0))
            PM.main([str(path)])
            self.assertTrue((Path(folder) / "push_apart_a.ply").exists())

    def test_command_saves_one_file_per_surface(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            for name, mesh in (("a.ply", _sphere(1.0)),
                               ("b.ply", _sphere(1.0, (1.9, 0, 0)))):
                pymesh.save_mesh(str(folder / name), mesh)
            PM.main([str(folder / "a.ply"), str(folder / "b.ply"),
                     "-o", str(folder / "out"), "-s", "0.02", "-l", "0.3"])
            self.assertEqual(
                sorted(p.name for p in (folder / "out").iterdir()),
                ["push_apart_a.ply", "push_apart_b.ply",
                 "push_apart_stats.json"])


class FrozenSurfaceTests(unittest.TestCase):
    def test_frozen_surface_comes_back_unchanged(self):
        moving, frozen = _sphere(1.0), _sphere(1.0, (1.9, 0, 0))
        results = PM.push_apart_multi_repair(
            [moving, frozen], fixed=[1], step=0.02, max_displacement=0.3,
            flip_squashed=False)
        np.testing.assert_array_equal(results[1].vertices, frozen.vertices)
        np.testing.assert_array_equal(results[1].faces, frozen.faces)
        self.assertFalse(np.allclose(results[0].vertices, moving.vertices))
        self.assertEqual(_crossings(results), 0)

    def test_frozen_side_does_not_depend_on_input_order(self):
        moving, frozen = _sphere(1.0), _sphere(1.0, (1.9, 0, 0))
        results = PM.push_apart_multi_repair(
            [frozen, moving], fixed=[0], step=0.02, max_displacement=0.3,
            flip_squashed=False)
        np.testing.assert_array_equal(results[0].vertices, frozen.vertices)
        self.assertEqual(_crossings(results), 0)

    def test_all_frozen_is_refused(self):
        with self.assertRaises(ValueError):
            PM.push_apart_multi_repair([_sphere(1.0), _sphere(2.0)],
                                       fixed=[0, 1])

    def test_crossings_between_frozen_surfaces_are_ignored(self):
        # The two frozen spheres overlap each other and nothing can fix that;
        # the loop must still finish, with the free sphere left alone.
        frozen = [_sphere(1.0), _sphere(1.0, (1.5, 0, 0))]
        free = _sphere(0.2, (10, 0, 0))
        results = PM.push_apart_multi_repair(frozen + [free], fixed=[0, 1],
                                             flip_squashed=False)
        np.testing.assert_array_equal(results[2].vertices, free.vertices)

    def test_command_saves_only_the_moving_surfaces(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            for name, mesh in (("a.ply", _sphere(1.0)),
                               ("ref.ply", _sphere(1.0, (1.9, 0, 0)))):
                pymesh.save_mesh(str(folder / name), mesh)
            PM.main([str(folder / "a.ply"), "--fixed", str(folder / "ref.ply"),
                     "-o", str(folder / "out"), "-s", "0.02", "-l", "0.3"])
            self.assertEqual(
                sorted(p.name for p in (folder / "out").iterdir()),
                ["push_apart_a.ply", "push_apart_stats.json"])


class TrimLeftoversTests(unittest.TestCase):
    # The push is held to a fraction of an edge, far less than the overlap,
    # so only the trim at the end can clear these. The spheres are tiny, so
    # sizes are in edge lengths, not mm.
    SETTINGS = dict(units="edge", step=0.25, max_displacement=0.25,
                    flip_squashed=False, trim_pad=10)

    def repair(self, **options):
        inner, outer = _sphere(1.0, (0.3, 0, 0)), _sphere(1.1)
        return PM.push_apart_multi_repair([inner, outer],
                                          **{**self.SETTINGS, **options})

    def test_crossings_remain_without_trimming(self):
        self.assertGreater(_crossings(self.repair(trim_leftovers=False)), 0)

    def test_trim_clears_crossings_and_keeps_one_shell(self):
        results = self.repair()
        self.assertEqual(_crossings(results), 0)
        self.assertEqual(len(results[0].split(only_watertight=False)), 1)

    def test_trim_only_changes_the_inner_surface(self):
        outer = _sphere(1.1)
        results = self.repair()
        self.assertEqual(len(results[1].faces), len(outer.faces))

    def test_oversized_boxes_still_only_trim_what_sticks_out(self):
        # A box that swallows both spheres: the inner one is still only cut
        # where it lies outside the outer one, so most of it is kept.
        inner = _sphere(1.0, (0.3, 0, 0))
        results = self.repair(trim_pad=1000)
        self.assertEqual(_crossings(results), 0)
        before = trimesh.Trimesh(inner.vertices, inner.faces).volume
        self.assertGreater(results[0].volume, 0.8 * before)

    def test_outer_covers_when_trimming_the_inner_leaves_crossings(self):
        # Trimming can fail where the outer surface is folded (it can't be
        # shrunk cleanly there); the outer one then grows over the inner.
        inner = _sphere(1.0, (0.3, 0, 0))
        failed = lambda surface, other, **options: (surface, 5)
        with unittest.mock.patch.object(PM, "trim_inner_surface", failed):
            results = self.repair()
        self.assertEqual(_crossings(results), 0)
        # The outer one grew (it is no longer the pushed sphere), the inner
        # one kept every face.
        self.assertNotEqual(len(results[1].faces), len(_sphere(1.1).faces))
        self.assertEqual(len(results[0].faces), len(inner.faces))

    def test_frozen_inner_surface_is_covered_not_trimmed(self):
        # The inner surface can't change, so the outer one grows over it.
        inner = _sphere(1.0, (0.3, 0, 0))
        results = self.repair(fixed=[0])
        self.assertEqual(_crossings(results), 0)
        self.assertTrue(np.array_equal(results[0].vertices, inner.vertices))

    def test_side_by_side_leftovers_are_trimmed(self):
        meshes = [_sphere(1.0), _sphere(1.0, (1.2, 0, 0))]
        results = PM.push_apart_multi_repair(meshes, **self.SETTINGS)
        self.assertEqual(_crossings(results), 0)

    def test_stats_split_push_and_fallback(self):
        stats = {}
        self.repair(stats=stats)
        self.assertGreater(sum(stats["start"].values()), 0)
        self.assertGreater(sum(stats["after_push"].values()), 0)
        self.assertEqual(stats["final"], {})


class FarFrozenTests(unittest.TestCase):
    def test_far_frozen_surface_is_left_out_but_returned(self):
        meshes = [_sphere(1.0), _sphere(1.0, (1.9, 0, 0)),
                  _sphere(1.0, (50, 0, 0))]
        far = PM._far_frozen([_as_surface(m) for m in meshes],
                             np.array([False, False, True]), 0.3, "mm")
        self.assertTrue(far[2])
        stats = {}
        results = PM.push_apart_multi_repair(meshes, step=0.02,
                                             max_displacement=0.3, fixed=[2],
                                             stats=stats)
        self.assertEqual(_crossings(results), 0)
        self.assertTrue(np.array_equal(results[2].vertices,
                                       meshes[2].vertices))
        self.assertEqual(stats["final"], {})

    def test_near_frozen_surface_is_kept(self):
        meshes = [_sphere(1.0), _sphere(1.0, (2.2, 0, 0))]
        far = PM._far_frozen([_as_surface(m) for m in meshes],
                             np.array([False, True]), 0.3, "mm")
        self.assertFalse(far[1])


class GiveUpTests(unittest.TestCase):
    def test_raises_and_marks_files_when_not_clean(self):
        # One trim round with a pad far too small can't clear the overlap.
        meshes = [_sphere(1.0, (0.3, 0, 0)), _sphere(1.1)]
        with tempfile.TemporaryDirectory() as folder:
            paths = [str(Path(folder) / "a.ply"), str(Path(folder) / "b.ply")]
            with unittest.mock.patch.object(
                    PM, "_clear_leftovers", lambda pieces, *a, **k: pieces):
                with self.assertRaises(RuntimeError):
                    PM.push_apart_multi_repair(
                        meshes, units="edge", step=0.25,
                        max_displacement=0.25, output_paths=paths)
            names = sorted(p.name for p in Path(folder).iterdir())
            self.assertEqual(names, ["a.NOT_CLEAN.ply", "b.NOT_CLEAN.ply",
                                     "push_apart_stats.json"])


class KenichiSpheresTests(unittest.TestCase):
    """Kenichi's test meshes: overlapping spheres (and a sphere and a cube)
    side by side, each one file holding several surfaces."""

    def check(self, name, **options):
        mesh = trimesh.load(str(ROOT / "tests" / "data" / f"{name}.ply"),
                            process=False)
        parts = [pymesh.form_mesh(p.vertices, p.faces)
                 for p in mesh.split(only_watertight=False)]
        results = PM.push_apart_multi_repair(parts, units="edge", **options)
        self.assertEqual(_crossings(results), 0)

    def test_two_spheres(self):
        self.check("two_spheres")

    def test_three_spheres(self):
        self.check("three_spheres")

    def test_sphere_and_cube(self):
        self.check("sphere_cube")

    def test_two_spheres_with_too_little_room_to_push(self):
        self.check("two_spheres", max_displacement=0.05, trim_pad=10)

    def test_sphere_and_cube_with_too_little_room_to_push(self):
        self.check("sphere_cube", max_displacement=0.05, trim_pad=10)


class GuardSelfTests(unittest.TestCase):
    def test_guard_keeps_a_clean_surface_clean(self):
        meshes = [_sphere(1.0), _sphere(1.0, (1.9, 0, 0))]
        results = PM.push_apart_multi_repair(
            meshes, step=0.02, max_displacement=0.3, flip_squashed=False,
            guard_self=True)
        self.assertEqual(_crossings(results), 0)
        for result in results:
            self.assertEqual(len(PM._detect(np.asarray(result.vertices),
                                            np.asarray(result.faces))), 0)

    def test_guard_undo_path_runs(self):
        # Make the guard see a "new" self-crossing in the first rounds, so
        # the undo branch really runs (it never does on healthy spheres).
        from unittest import mock
        calls = {"n": 0}

        def fake(pairs, faces, labels, is_fixed, allowed):
            calls["n"] += 1
            return (np.array([[0, 1]]) if calls["n"] in (2, 4)
                    else np.zeros((0, 2), dtype=np.int64))

        meshes = [_sphere(1.0), _sphere(1.0, (1.9, 0, 0))]
        with mock.patch.object(PM, "_new_self_pairs", side_effect=fake):
            results = PM.push_apart_multi_repair(
                meshes, step=0.02, max_displacement=0.3, flip_squashed=False,
                guard_self=True, max_iters=8, settle_walls=False)
        self.assertEqual(len(results), 2)
        self.assertGreaterEqual(calls["n"], 4)

    def test_guard_leaves_input_self_crossings_alone(self):
        # A surface that already crosses itself isn't the guard's business.
        cube = trimesh.creation.box(extents=(1, 1, 1))
        moved = cube.copy()
        moved.apply_translation((0.5, 0.5, 0.5))
        both = trimesh.util.concatenate([cube, moved])
        mesh = pymesh.form_mesh(both.vertices, both.faces)
        PM.push_apart_multi_repair([mesh], guard_self=True, cut_leftovers=False,
                                   flip_squashed=False, max_iters=3)


class StepDownTests(unittest.TestCase):
    # Too little room, so the count stalls and the step-down kicks in.
    MESHES = staticmethod(lambda: [_sphere(1.0), _sphere(1.0, (1.0, 0, 0))])

    def run_with(self, **settings):
        return PM.push_apart_multi_repair(
            self.MESHES(), step=0.05, max_displacement=0.2, patience=3,
            trim_leftovers=False, **settings)

    def test_stepping_down_never_ends_with_more_crossings(self):
        # Both runs follow the same path until the first stall, and the
        # stepping-down one then keeps the best state and only improves.
        # (The last stage is switched off so the two runs share a path.)
        stopped = _crossings(self.run_with(step_decay=1.0, polish=False))
        stepped = _crossings(self.run_with(step_decay=0.25, min_step=0.001,
                                           polish=False))
        self.assertLessEqual(stepped, stopped)

    def test_step_decay_of_one_matches_a_step_that_cannot_shrink(self):
        off = self.run_with(step_decay=1.0)
        floor = self.run_with(step_decay=0.25, min_step=0.05)
        for a, b in zip(off, floor):
            self.assertTrue(np.allclose(a.vertices, b.vertices))

    def test_limit_still_holds_while_stepping_down(self):
        meshes = self.MESHES()
        results = self.run_with(step_decay=0.25, min_step=0.001)
        for mesh, result in zip(meshes, results):
            moved = np.linalg.norm(result.vertices - mesh.vertices, axis=1)
            self.assertLessEqual(moved.max(), 0.2 + 1e-9)

    def test_last_stage_never_ends_with_more_crossings(self):
        # The last stage starts from the best state, so it can only improve.
        without = _crossings(self.run_with(step_decay=0.25, min_step=0.05,
                                           polish=False))
        with_it = _crossings(self.run_with(step_decay=0.25, min_step=0.05,
                                           polish=True, polish_step=0.01))
        self.assertLessEqual(with_it, without)

    def test_last_stage_keeps_the_movement_limit(self):
        meshes = self.MESHES()
        results = self.run_with(step_decay=0.25, min_step=0.05, polish=True,
                                polish_step=0.01)
        for mesh, result in zip(meshes, results):
            moved = np.linalg.norm(result.vertices - mesh.vertices, axis=1)
            self.assertLessEqual(moved.max(), 0.2 + 1e-9)

    def test_command_accepts_the_step_down_options(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            for name, mesh in (("a.ply", _sphere(1.0)),
                               ("b.ply", _sphere(1.0, (1.9, 0, 0)))):
                pymesh.save_mesh(str(folder / name), mesh)
            for extra in (["--no-step-down"], ["--no-polish"],
                          ["--polish-step", "0.005"],
                          ["--step-decay", "0.5", "--min-step", "0.001"]):
                PM.main([str(folder / "a.ply"), str(folder / "b.ply"),
                         "-o", str(folder / "out"), "-s", "0.02", "-l", "0.3"]
                        + extra)
            self.assertEqual(len(list((folder / "out").iterdir())), 3)



class OffsetTests(unittest.TestCase):
    def test_offset_holds_back_walls_resting_together(self):
        # Two boxes a hair apart: grown by more than the gap they would
        # cross, so the facing walls are held where they are.
        from fixmesh.methods import trim
        a = trimesh.creation.box(extents=(1, 1, 1))
        a = a.subdivide().subdivide()
        b = a.copy()
        b.apply_translation((1.001, 0, 0))
        both = trimesh.util.concatenate([a, b])
        grown, held = trim._offset((both.vertices, both.faces), 0.01)
        self.assertEqual(len(pymesh.detect_self_intersection(grown)), 0)
        self.assertGreater(len(held), 0)


class NoPushTests(unittest.TestCase):
    def test_no_push_goes_straight_to_the_trim(self):
        inner, outer = _sphere(1.0, (0.3, 0, 0)), _sphere(1.1)
        stats = {}
        results = PM.push_apart_multi_repair([inner, outer], units="edge",
                                             max_iters=0, trim_pad=10,
                                             flip_squashed=False, stats=stats)
        self.assertEqual(_crossings(results), 0)
        self.assertEqual(stats["start"], stats["after_push"])
        self.assertTrue(np.array_equal(results[1].vertices, outer.vertices))


def _scramble(mesh, share=0.3, seed=0, invert=False):
    """The same sphere with a random share of its triangles saved in the
    other corner order, as some programs do; `invert` flips all of them
    first, as a program with the opposite convention would."""
    faces = np.asarray(mesh.faces, dtype=np.int64).copy()
    if invert:
        faces = faces[:, [0, 2, 1]]
    flip = np.random.default_rng(seed).random(len(faces)) < share
    faces[flip] = faces[flip][:, [0, 2, 1]]
    return pymesh.form_mesh(np.asarray(mesh.vertices), faces)


class OrientationTests(unittest.TestCase):
    def assert_faces_out(self, vertices, faces):
        result = trimesh.Trimesh(vertices, faces, process=False)
        self.assertTrue(result.is_winding_consistent)
        self.assertGreater(result.volume, 0)

    def test_mixed_triangles_are_turned_to_face_out(self):
        sphere = _sphere(1.0)
        scrambled = _scramble(sphere)
        faces, stats = PM._orient_outward(*_as_surface(scrambled))
        self.assert_faces_out(np.asarray(sphere.vertices), faces)
        self.assertTrue(np.array_equal(faces, sphere.faces))
        flipped = (np.asarray(scrambled.faces) != sphere.faces).any(axis=1)
        self.assertEqual(stats["flipped"], flipped.sum())
        self.assertEqual(stats["conflicts"], 0)

    def test_inside_out_surface_is_turned_round(self):
        sphere = _sphere(1.0)
        faces, stats = PM._orient_outward(
            *_as_surface(_scramble(sphere, share=0, invert=True)))
        self.assertTrue(np.array_equal(faces, sphere.faces))
        self.assertEqual(stats["inverted_pieces"], 1)

    def test_mostly_inside_out_and_mixed(self):
        sphere = _sphere(1.0)
        faces, _ = PM._orient_outward(
            *_as_surface(_scramble(sphere, share=0.2, invert=True)))
        self.assertTrue(np.array_equal(faces, sphere.faces))

    def test_each_piece_is_oriented_on_its_own(self):
        a, b = _sphere(1.0), _sphere(1.0, (3, 0, 0))
        vertices, faces, _, _ = PM._stack(
            [_as_surface(_scramble(a, seed=1)),
             _as_surface(_scramble(b, invert=True, seed=2))])
        oriented, _ = PM._orient_outward(vertices, faces)
        expected = PM._stack([_as_surface(a), _as_surface(b)])[1]
        self.assertTrue(np.array_equal(oriented, expected))

    def test_clean_surface_is_untouched(self):
        sphere = _sphere(1.0)
        faces, stats = PM._orient_outward(*_as_surface(sphere))
        self.assertTrue(np.array_equal(faces, sphere.faces))
        self.assertEqual(stats, {"flipped": 0, "inverted_pieces": 0,
                                 "conflicts": 0})

    def test_nested_repair_works_whatever_the_corner_order(self):
        inner, outer = _sphere(1.0, (0.15, 0, 0)), _sphere(1.1)
        stats = {}
        results = PM.push_apart_multi_repair(
            [_scramble(inner, seed=3), _scramble(outer, invert=True, seed=4)],
            step=0.02, max_displacement=0.3, stats=stats)
        self.assertEqual(_crossings(results), 0)
        for result in results:
            self.assert_faces_out(result.vertices, result.faces)
        self.assertGreater(stats["orientation"]["surface 0"]["flipped"], 0)
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(
            o3d.core.Tensor(results[1].vertices.astype(np.float32)),
            o3d.core.Tensor(results[1].faces.astype(np.uint32)))
        self.assertTrue(scene.compute_occupancy(o3d.core.Tensor(
            results[0].vertices.astype(np.float32))).numpy().all())

    def test_trim_fallback_works_with_inside_out_input(self):
        # Too little room to push, so the trim (winding numbers) does the work.
        inner, outer = _sphere(1.0, (0.4, 0, 0)), _sphere(1.1)
        results = PM.push_apart_multi_repair(
            [_scramble(inner, invert=True), _scramble(outer, seed=5)],
            step=0.02, max_displacement=0.05, trim_pad=10)
        self.assertEqual(_crossings(results), 0)



class SidePushTests(unittest.TestCase):
    """Each point on a crossing between two surfaces is pushed straight off
    the other surface, toward its own side, instead of along its own normal
    by the per-pair rule."""

    def nested(self):
        return [_sphere(1.0, (0.15, 0, 0)), _sphere(1.1)]

    def test_inner_goes_in_outer_goes_out(self):
        surfaces = [_as_surface(m) for m in self.nested()]
        vertices, faces, labels, starts = PM._stack(surfaces)
        pairs = PM._detect(vertices, faces)
        sign = PM._outward_sign(vertices, faces)
        inside = np.array([[True, True], [False, True]]) & ~np.eye(2, dtype=bool)
        push, mask = PM._side_pushes(vertices, faces, labels, starts, pairs,
                                     inside, sign)
        points = np.unique(faces[pairs.ravel()].ravel())
        self.assertTrue(mask[points].all())
        # Both spheres' crossing points are near the outer sphere's wall on
        # the +x side: inner ones must head toward the middle, outer ones away.
        radial = np.einsum("ij,ij->i", push[points], vertices[points])
        inner = points < starts[1]
        self.assertTrue((radial[inner] < 0).all())
        self.assertTrue((radial[~inner] > 0).all())

    def test_push_clears_nested_crossings(self):
        stats = {}
        results = PM.push_apart_multi_repair(
            self.nested(), step=0.02, max_displacement=0.3, stats=stats,
            settle_walls=False, trim_leftovers=False, require_clean=False)
        self.assertEqual(_crossings(results), 0)
        self.assertGreater(stats["redirected"], 0)


class SettleWallTests(unittest.TestCase):
    """Walls sunk into each other along a stretch are moved back in one go
    before the push."""

    def test_settle_alone_clears_overlapping_spheres(self):
        stats = {}
        meshes = [_sphere(1.0), _sphere(1.0, (1.9, 0, 0))]
        results = PM.push_apart_multi_repair(
            meshes, step=0.02, max_displacement=0.3, stats=stats,
            max_iters=1, trim_leftovers=False, require_clean=False)
        self.assertEqual(_crossings(results), 0)
        self.assertIn("settled", stats)

    def test_settle_is_skipped_when_it_makes_things_worse(self):
        real = PM._settle_walls

        def harmful(vertices, *args, **kwargs):
            move, counts = real(vertices, *args, **kwargs)
            return move * 40.0, counts   # overshoot wildly

        stats = {}
        meshes = [_sphere(1.0), _sphere(1.0, (1.9, 0, 0))]
        with unittest.mock.patch.object(PM, "_settle_walls", harmful):
            PM.push_apart_multi_repair(
                meshes, step=0.02, max_displacement=3.0, stats=stats,
                max_iters=1, trim_leftovers=False, require_clean=False)
        # Not used: the push started from the original surfaces.
        self.assertEqual(sum(stats["start"].values()),
                         sum(stats["after_push"].values()))


class VolumeNestingTests(unittest.TestCase):
    def test_nesting_goes_by_volume_not_surface_points(self):
        # A box poking well out of a sphere, its end inside the sphere
        # finely divided: most of its surface points are inside the sphere
        # but most of its volume is not.
        sphere = _as_surface(_sphere(1.0))
        box = trimesh.creation.box(extents=(1.6, 0.6, 0.6))
        box.apply_translation((1.2, 0, 0))
        for _ in range(6):
            end = np.nonzero(box.vertices[box.faces][:, :, 0].max(axis=1)
                             < 0.41)[0]
            box = box.subdivide(face_index=end)
        surface = (np.asarray(box.vertices), np.asarray(box.faces))
        occupancy = PM._nesting([surface, sphere])
        self.assertFalse(occupancy[0, 1])


if __name__ == "__main__":
    unittest.main()
