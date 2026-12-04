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

    def test_oversized_boxes_are_refused_not_ruinous(self):
        # A pad that swallows the whole toy sphere would wipe the surface,
        # so every trim is refused and the run stops instead of returning.
        with self.assertRaises(RuntimeError):
            self.repair(trim_pad=1000)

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
                guard_self=True, max_iters=8)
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


if __name__ == "__main__":
    unittest.main()
