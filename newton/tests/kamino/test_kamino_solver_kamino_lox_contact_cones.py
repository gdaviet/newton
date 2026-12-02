# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tests for the normal-cone filter of the LOX deformable contacts.

The scenes run Newton's collision pipeline with full-surface rigid-soft contacts and one LOX
step, then check which rows LOX keeps and their normal directions.
"""

import math
import unittest

import numpy as np
import warp as wp

import newton
from newton._src.geometry.soft_contacts_mesh import _MESH_FEATURE_DEGENERATE_OFFSET
from newton._src.solvers.kamino._src.solvers.lox.deformable.contact_filter import (
    CONTACT_CONE_CONCAVE,
    CONTACT_CONE_INSIDE,
    CONTACT_CONE_OUTSIDE,
    classify_surface_contact,
)
from newton._src.solvers.kamino._src.solvers.lox.types import ParticleContactStatus
from newton._src.utils.mesh import MeshAdjacency, MeshAdjacencyData
from newton.solvers import SolverKamino
from newton.tests.kamino import setup_tests, test_context
from newton.tests.kamino.test_kamino_solver_kamino_lox_deformables import _lox, _make_lox_config

###
# Helpers
###


@wp.kernel
def _classify_feature_directions(
    particles: wp.vec3i,
    weights: wp.vec3,
    positions: wp.array[wp.vec3],
    triangles: wp.array2d[wp.int32],
    edges: wp.array2d[wp.int32],
    adjacency: MeshAdjacencyData,
    sides: wp.array[wp.float32],
    directions: wp.array[wp.vec3],
    verdicts: wp.array[wp.int32],
):
    tid = wp.tid()
    verdict, _normal = classify_surface_contact(
        particles, weights, directions[tid], positions, triangles, edges, adjacency, sides
    )
    verdicts[tid] = verdict


def _grid(cells: int, half: float, height) -> tuple[list[tuple[float, float, float]], list[int]]:
    """Triangulate a square cloth patch with the given height field."""
    vertices = []
    for j in range(cells + 1):
        for i in range(cells + 1):
            x = -half + 2.0 * half * i / cells
            y = -half + 2.0 * half * j / cells
            vertices.append((x, y, height(x, y)))
    indices = []
    for j in range(cells):
        for i in range(cells):
            v00 = j * (cells + 1) + i
            indices += [v00, v00 + 1, v00 + cells + 2, v00, v00 + cells + 2, v00 + cells + 1]
    return vertices, indices


def _convex_mesh(vertices: list[tuple[float, float, float]], faces: list[tuple[int, int, int]]) -> newton.Mesh:
    """Build a collider mesh of a convex solid with outward faces."""
    points = np.asarray(vertices, dtype=np.float32)
    center = points.mean(axis=0)
    oriented = []
    for a, b, c in faces:
        normal = np.cross(points[b] - points[a], points[c] - points[a])
        oriented.append((a, b, c) if normal @ (points[[a, b, c]].mean(axis=0) - center) > 0.0 else (a, c, b))
    return newton.Mesh(points, np.asarray(oriented, dtype=np.int32).reshape(-1))


def _downward_pyramid(apex: tuple[float, float, float]) -> newton.Mesh:
    """Square pyramid whose apex points down."""
    ax, ay, az = apex
    vertices = [apex] + [(ax + sx * 0.05, ay + sy * 0.05, az + 0.08) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    return _convex_mesh(vertices, [(0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 4, 1), (1, 3, 2), (1, 4, 3)])


def _valley_block() -> newton.Mesh:
    """Closed prism whose top is a floor (z=0, x<0) meeting a 60 deg wall (x>0) at a concave crease along y."""
    rise = 0.2 * math.tan(math.radians(60.0))
    # Counter-clockwise section in (x, z); vertices 0..5 at y = -0.2 and 6..11 at y = +0.2
    section = [(-0.3, -0.1), (0.3, -0.1), (0.3, rise), (0.2, rise), (0.0, 0.0), (-0.3, 0.0)]
    vertices = [(x, y, z) for y in (-0.2, 0.2) for x, z in section]
    faces = []
    for a, b, c in ((0, 1, 4), (1, 2, 3), (1, 3, 4), (0, 4, 5)):
        faces += [(a, b, c), (6 + a, 6 + c, 6 + b)]
    for k in range(6):
        a, b = k, (k + 1) % 6
        faces += [(a, 6 + b, b), (a, 6 + a, 6 + b)]
    return newton.Mesh(np.asarray(vertices, dtype=np.float32), np.asarray(faces, dtype=np.int32).reshape(-1))


def _run_scene(
    device,
    cloths,
    collider: newton.Mesh | None,
    self_contact: bool = False,
    gap: float = 0.03,
    soft: dict | None = None,
    self_contact_gap: float = 0.03,
    particle_radius: float = 0.004,
    self_cone_min_distance: float = 1.0e-4,
    analytic_shape: tuple[newton.GeoType, tuple[float, float, float]] | None = None,
):
    """Collide the cloth patches and an optional soft grid with a static collider and run one filtered LOX step.

    Returns:
        The model, the Newton contacts, and the LOX deformable problem.
    """
    builder = newton.ModelBuilder()
    builder.begin_world()
    if soft is not None:
        builder.add_soft_grid(
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0),
            density=100.0,
            k_mu=1.0e3,
            k_lambda=1.0e3,
            k_damp=0.0,
            particle_radius=0.001,
            **soft,
        )
    for vertices, indices in cloths:
        builder.add_cloth_mesh(
            pos=wp.vec3(0.0),
            rot=wp.quat_identity(),
            scale=1.0,
            vel=wp.vec3(0.0),
            vertices=[wp.vec3(*v) for v in vertices],
            indices=indices,
            density=1.0,
            tri_ke=1.0e3,
            tri_ka=1.0e3,
            tri_kd=0.0,
            edge_ke=0.0,
            edge_kd=0.0,
            particle_radius=particle_radius,
        )
    if collider is not None:
        builder.add_shape_mesh(-1, mesh=collider)
    if analytic_shape is not None:
        shape_type, scale = analytic_shape
        builder.add_shape(body=-1, type=shape_type, scale=scale, is_static=True)
    builder.end_world()
    model = builder.finalize(device=device)
    model.set_gravity((0.0, 0.0, 0.0))
    pipeline = newton.CollisionPipeline(
        model, broad_phase="nxn", soft_contact_gap=gap, enable_rigid_soft_full_surface_contact=True
    )
    contacts = pipeline.contacts()
    state_in, state_out = model.state(), model.state()
    pipeline.collide(state_in, contacts)
    solver = SolverKamino(
        model,
        config=_make_lox_config(
            max_iterations=1,
            deformable_enable_self_contact=self_contact,
            deformable_enable_normal_cone_filtering=True,
            deformable_normal_cone_filtering_min_distance=self_cone_min_distance,
            deformable_self_contact_margin=0.005,
            deformable_self_contact_gap=self_contact_gap,
        ),
    )
    solver.step(state_in, state_out, None, contacts, 0.01)
    return model, contacts, _lox(solver).deformables


def _rigid_records(contacts, rows, particle: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the status, row normal, rigid point, and detected normal of one particle's vertex records."""
    count = min(int(contacts.soft_contact_count.numpy()[0]), contacts.soft_contact_max)
    indices = contacts.soft_contact_indices.numpy()[:count]
    vertex_records = np.nonzero((indices[:, 0] == particle) & (indices[:, 1] < 0))[0]
    status = rows.status.numpy()[vertex_records]
    normals = rows.frame.numpy()[vertex_records][:, :, 2]
    points = contacts.soft_contact_body_pos.numpy()[vertex_records]
    detected_normals = contacts.soft_contact_normal.numpy()[vertex_records]
    return status, normals, points, detected_normals


def _angle(a: np.ndarray, b: np.ndarray) -> float:
    return math.degrees(math.acos(np.clip(abs(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)), -1.0, 1.0)))


###
# Tests
###


class TestSolverKaminoLOXContactCones(unittest.TestCase):
    """Filter the deformable contacts with the normal cones of both primitives."""

    def setUp(self):
        if not test_context.setup_done:
            setup_tests(clear_cache=False)
        self.default_device = wp.get_device(test_context.device)

    def test_cloth_pit_keeps_detected_normal(self):
        """Preserve the detected normal of a concave cloth vertex contact."""
        pit = 12
        cloth = _grid(4, 0.1, lambda x, y: -0.02 if abs(x) < 1e-9 and abs(y) < 1e-9 else 0.0)
        _model, contacts, deformables = _run_scene(self.default_device, [cloth], _downward_pyramid((0.0, 0.0, -0.008)))

        status, normals, _points, detected_normals = _rigid_records(contacts, deformables.contact_rows, pit)
        self.assertGreater(len(status), 0)
        self.assertTrue(np.all(status == ParticleContactStatus.ACTIVE))
        np.testing.assert_allclose(normals, detected_normals, atol=1.0e-6)

    def test_concave_collider_crease_keeps_detected_normal(self):
        """Preserve the detected normal of a cloth boundary contact at a concave collider crease."""
        cloth = _grid(2, 0.05, lambda x, y: 0.012)
        # Shift the patch so its boundary column ends 40 mm short of the crease
        vertices = [(x - 0.09, y, z) for x, y, z in cloth[0]]
        _model, contacts, deformables = _run_scene(
            self.default_device, [(vertices, cloth[1])], _valley_block(), gap=0.05
        )
        rows = deformables.contact_rows

        crease_rows = 0
        for particle in (2, 5, 8):  # boundary column at x = -0.04
            status, normals, points, detected_normals = _rigid_records(contacts, rows, particle)
            on_crease = np.abs(points[:, 0]) + np.abs(points[:, 2]) < 1.0e-5
            self.assertTrue(np.all(status[on_crease] == ParticleContactStatus.ACTIVE))
            np.testing.assert_allclose(normals[on_crease], detected_normals[on_crease], atol=1.0e-6)
            crease_rows += int(on_crease.sum())
        self.assertGreater(crease_rows, 0)

    def test_box_side_rejects_separated_cloth_contact(self):
        """Reject an edge contact whose detected normal lies outside the box side's face cone."""
        vertices_mm = [
            (-9.1755, -11.4240, -3.3691),
            (3.8744, -11.4239, -3.3236),
            (-9.1757, 1.5360, -3.3418),
            (3.8842, 1.5460, -3.2963),
        ]
        vertices = np.asarray(vertices_mm) * 0.001
        cloth = (vertices, [0, 1, 2, 1, 3, 2])
        box = newton.Mesh.create_box(0.008, 0.026, 0.00125, duplicate_vertices=False)
        _model, contacts, deformables = _run_scene(self.default_device, [cloth], box, gap=0.01, particle_radius=0.002)
        count = int(contacts.soft_contact_count.numpy()[0])
        indices = contacts.soft_contact_indices.numpy()[:count]
        points = contacts.soft_contact_body_pos.numpy()[:count]
        normals = contacts.soft_contact_normal.numpy()[:count]
        side_rows = np.flatnonzero(
            (indices[:, 1] >= 0)
            & (indices[:, 2] < 0)
            & np.isclose(points[:, 0], -0.008)
            & (np.abs(points[:, 2]) < 0.001)
            & (normals[:, 0] > 0.02)
            & (normals[:, 2] < -0.95)
        )
        self.assertGreater(len(side_rows), 0)
        np.testing.assert_array_equal(deformables.contact_rows.status.numpy()[side_rows], ParticleContactStatus.UNUSED)

    def test_rigid_mesh_keeps_contained_cloth_vertex(self):
        """Check the rigid face's raw cone and skip the contained cloth vertex's cone."""
        vertices = [(-0.02, -0.02, 0.02), (0.03, -0.02, -0.005), (-0.02, 0.03, -0.005)]
        box = newton.Mesh.create_box(0.1, 0.1, 0.03, duplicate_vertices=False)
        _model, contacts, deformables = _run_scene(self.default_device, [(vertices, [0, 1, 2])], box, gap=0.025)
        status, normals, points, detected_normals = _rigid_records(contacts, deformables.contact_rows, 0)
        above = np.isclose(points[:, 2], 0.03)
        self.assertTrue(np.any(above))
        np.testing.assert_array_equal(status[above], ParticleContactStatus.ACTIVE)
        np.testing.assert_allclose(normals[above], detected_normals[above], atol=1e-6)
        np.testing.assert_allclose(normals[above, 2], 1.0, atol=1e-6)

    def test_analytic_primitives_use_geometric_sign_for_cloth_cone(self):
        """Use each primitive's signed surface distance to decide whether to test the cloth cone."""
        # Each probe is on the Z axis, with the other cloth vertices pointing into the shape.
        shapes = (
            (newton.GeoType.BOX, (0.1, 0.1, 0.05), 0.05, 1.0),
            (newton.GeoType.SPHERE, (0.05, 0.0, 0.0), 0.05, 1.0),
            (newton.GeoType.CAPSULE, (0.05, 0.025, 0.0), 0.075, 1.0),
            (newton.GeoType.CYLINDER, (0.05, 0.05, 0.0), 0.05, 1.0),
            (newton.GeoType.CONE, (0.05, 0.05, 0.0), -0.05, -1.0),
            (newton.GeoType.ELLIPSOID, (0.06, 0.07, 0.05), 0.05, 1.0),
            (newton.GeoType.PLANE, (0.0, 0.0, 0.0), 0.0, 1.0),
        )
        for shape_type, scale, surface_z, outward_z in shapes:
            for offset in (-0.007, 0.001):
                with self.subTest(shape=shape_type.name, offset=offset):
                    inside = offset < 0.0
                    z = surface_z + offset * outward_z
                    inner_z = z - 0.005 * outward_z
                    vertices = [(0.0, 0.0, z), (0.02, 0.0, inner_z), (0.0, 0.02, inner_z)]
                    _model, contacts, deformables = _run_scene(
                        self.default_device,
                        [(vertices, [0, 1, 2])],
                        None,
                        gap=0.025,
                        analytic_shape=(shape_type, scale),
                    )
                    rows = deformables.contact_rows
                    status, normals, points, detected_normals = _rigid_records(contacts, rows, 0)
                    self.assertEqual(len(status), 1)
                    np.testing.assert_allclose(points[0, 2], surface_z, atol=1e-6)
                    np.testing.assert_allclose(detected_normals[0], (0.0, 0.0, outward_z), atol=1e-6)
                    # The outside vertex is still within the particle radius and would have a negative row gap.
                    expected = ParticleContactStatus.ACTIVE if inside else ParticleContactStatus.UNUSED
                    self.assertEqual(status[0], expected)
                    if inside:
                        np.testing.assert_allclose(normals, detected_normals, atol=1e-6)
                        count = int(contacts.soft_contact_count.numpy()[0])
                        indices = contacts.soft_contact_indices.numpy()[:count]
                        edge_or_face = indices[:, 1] >= 0
                        self.assertTrue(np.any(edge_or_face & (indices[:, 2] < 0)))
                        self.assertTrue(np.any(indices[:, 2] >= 0))
                        np.testing.assert_array_equal(
                            rows.status.numpy()[:count][edge_or_face], ParticleContactStatus.ACTIVE
                        )

    def test_rigid_mesh_prunes_farther_opposing_exits(self):
        """Keep the nearer exit for each cloth vertex within a thin slab."""
        box = newton.Mesh.create_box(0.1, 0.1, 0.015, duplicate_vertices=False)
        for height in (0.004, -0.004):
            with self.subTest(height=height):
                cloth = ([(-0.03, -0.02, height), (0.03, -0.019, height), (0.01, 0.03, height)], [0, 1, 2])
                _model, contacts, deformables = _run_scene(self.default_device, [cloth], box, gap=0.025)
                for vertex in range(3):
                    status, normals, points, detected_normals = _rigid_records(
                        contacts, deformables.contact_rows, vertex
                    )
                    near = np.isclose(points[:, 2], math.copysign(0.015, height))
                    far = np.isclose(points[:, 2], -math.copysign(0.015, height))
                    self.assertTrue(np.any(near))
                    self.assertTrue(np.any(far))
                    np.testing.assert_array_equal(status[far], ParticleContactStatus.UNUSED)
                    kept = near & (status == ParticleContactStatus.ACTIVE)
                    self.assertTrue(np.any(kept))
                    np.testing.assert_allclose(normals[kept], detected_normals[kept], atol=1e-6)

    def test_degenerate_rigid_offset_bypasses_the_cloth_cone(self):
        """Only bypass cone membership when the detector marks the offset degenerate."""
        box = newton.Mesh.create_box(0.05, 0.05, 0.01, duplicate_vertices=False)
        flat, indices = _grid(2, 0.008, lambda x, y: 0.01 + 0.5 * x)
        for distance, degenerate in ((2.5e-7, True), (5.0e-6, False)):
            with self.subTest(distance=distance):
                vertices = [(x + 0.01, y, z + distance) for x, y, z in flat]
                _model, contacts, deformables = _run_scene(self.default_device, [(vertices, indices)], box, gap=0.002)
                center_vertex = 4
                rows = deformables.contact_rows
                status, normals, points, detected_normals = _rigid_records(contacts, rows, center_vertex)
                on_face = np.linalg.norm(points - vertices[center_vertex], axis=1) < 1.0e-5
                self.assertTrue(np.any(on_face))
                expected_status = ParticleContactStatus.ACTIVE if degenerate else ParticleContactStatus.UNUSED
                np.testing.assert_array_equal(status[on_face], expected_status)
                if degenerate:
                    np.testing.assert_allclose(normals[on_face], detected_normals[on_face], atol=1.0e-6)

    def test_degenerate_cube_corner_keeps_the_detector_normal(self):
        """Retain the only contact of a box corner with a nearly coincident cloth face."""
        box = newton.Mesh.create_box(0.05, 0.05, 0.05, duplicate_vertices=False)
        box = newton.Mesh(np.asarray(box.vertices) - np.float32(0.05), box.indices)
        face_normal = np.asarray((4.0, 1.0, 1.0)) / np.sqrt(18.0)
        tangent = np.asarray((1.0, -4.0, 0.0)) / np.sqrt(17.0)
        bitangent = np.cross(face_normal, tangent)
        vertices = [
            2.5e-7 * face_normal + 0.01 * offset
            for offset in (tangent, -0.5 * tangent + 0.75 * bitangent, -0.5 * tangent - 0.75 * bitangent)
        ]
        _model, contacts, deformables = _run_scene(
            self.default_device, [(vertices, [0, 1, 2])], box, gap=1.0e-4, particle_radius=1.0e-5
        )
        self.assertEqual(int(contacts.soft_contact_count.numpy()[0]), 1)
        self.assertTrue(int(contacts._soft_contact_mesh_features.numpy()[0, 0]) & _MESH_FEATURE_DEGENERATE_OFFSET)
        rows = deformables.contact_rows
        self.assertEqual(int(rows.status.numpy()[0]), ParticleContactStatus.ACTIVE)
        detected_normal = contacts.soft_contact_normal.numpy()[0]
        np.testing.assert_allclose(detected_normal, np.full(3, 1.0 / np.sqrt(3.0)), atol=1.0e-6)
        np.testing.assert_allclose(rows.frame.numpy()[0, :, 2], detected_normal, atol=1.0e-6)

    def test_separated_floor_contact_keeps_the_outward_axis(self):
        """Keep the floor's upward normal when a nearby tetrahedron lies entirely above it."""
        builder = newton.ModelBuilder(gravity=wp.vec3(0.0))
        builder.begin_world()
        builder.add_ground_plane()
        builder.add_soft_mesh(
            pos=wp.vec3(0.0),
            rot=wp.quat_identity(),
            scale=1.0,
            vel=wp.vec3(0.0),
            vertices=[
                wp.vec3(-0.002, -0.002, 0.008),
                wp.vec3(0.002, -0.002, 0.008),
                wp.vec3(0.0, 0.002, 0.008),
                wp.vec3(0.0, 0.0, 0.01),
            ],
            indices=[0, 1, 2, 3],
            density=1000.0,
            k_mu=1.0e4,
            k_lambda=1.0e4,
            k_damp=0.0,
            particle_radius=1.0e-4,
        )
        builder.end_world()
        model = builder.finalize(device=self.default_device)
        pipeline = newton.CollisionPipeline(model, soft_contact_gap=0.02, enable_rigid_soft_full_surface_contact=True)
        state, state_out = model.state(), model.state()
        contacts = pipeline.contacts()
        pipeline.collide(state, contacts)
        solver = SolverKamino(model, config=_make_lox_config(max_iterations=1))
        solver.step(state, state_out, None, contacts, 0.001)
        count = int(contacts.soft_contact_count.numpy()[0])
        apex = np.flatnonzero(contacts.soft_contact_indices.numpy()[:count, 0] == 3)
        self.assertGreater(apex.size, 0)
        rows = _lox(solver).deformables.contact_rows
        kept = apex[rows.status.numpy()[apex] == ParticleContactStatus.ACTIVE]
        self.assertGreater(kept.size, 0)
        np.testing.assert_allclose(
            rows.frame.numpy()[kept, :, 2], contacts.soft_contact_normal.numpy()[kept], atol=1e-6
        )
        self.assertTrue(np.all(rows.gap.numpy()[kept] > 0.0))

    def test_saddle_vertex_with_rising_ridge_is_dropped(self):
        """Drop the vertex contact of a saddle point whose rising edges are ridges, and keep the ridge records."""
        saddle = 12
        cloth = _grid(4, 0.1, lambda x, y: 4.0 * (x * x - y * y))
        _model, contacts, deformables = _run_scene(self.default_device, [cloth], _downward_pyramid((0.0, 0.0, 0.012)))
        rows = deformables.contact_rows

        status, _normals, _points, _detected_normals = _rigid_records(contacts, rows, saddle)
        self.assertGreater(len(status), 0)
        self.assertTrue(np.all(status == ParticleContactStatus.UNUSED))
        count = min(int(contacts.soft_contact_count.numpy()[0]), contacts.soft_contact_max)
        indices = contacts.soft_contact_indices.numpy()[:count]
        near_saddle = np.nonzero((indices == saddle).any(axis=1) & (indices[:, 1] >= 0))[0]
        self.assertTrue(np.any(rows.status.numpy()[near_saddle] == ParticleContactStatus.ACTIVE))

    def test_sharp_two_sided_fold_accepts_its_edge_normal_cone(self):
        """Check a direction 45 degrees from the fold axis, inside its 60-degree half-angle."""
        extent = 0.03
        fold = [
            (0.0, 0.0, -extent),
            (0.0, 0.0, extent),
            (0.5 * math.sqrt(3.0) * extent, 0.5 * extent, 0.0),
            (0.5 * math.sqrt(3.0) * extent, -0.5 * extent, 0.0),
        ]
        direction = np.array((-1.0, 1.0, 0.0)) / np.sqrt(2.0)
        point = 0.007 * direction
        offsets = np.array([(0.0, 0.0, 0.0), (0.01, 0.01, 0.0), (0.0, 0.0, 0.01)])
        vertex_patch = (point + offsets, [0, 1, 2])
        for fold_indices in ([0, 1, 2, 1, 0, 3], [1, 0, 2, 0, 1, 3]):
            with self.subTest(fold_indices=fold_indices):
                cloths = [(fold, fold_indices), vertex_patch]
                _model, _contacts, deformables = _run_scene(self.default_device, cloths, None, self_contact=True)
                records = deformables.self_contacts.detector.vertex_colliding_triangles.numpy().reshape(-1, 2)
                pairs = np.flatnonzero((records[:, 0] == 4) & (records[:, 1] >= 0) & (records[:, 1] < 2))
                self.assertGreater(pairs.size, 0)
                rows = deformables.contact_rows
                candidate_rows = rows.rigid_capacity + pairs
                np.testing.assert_array_equal(rows.status.numpy()[candidate_rows], ParticleContactStatus.ACTIVE)
                expected_normals = np.broadcast_to(direction, (pairs.size, 3))
                np.testing.assert_allclose(rows.frame.numpy()[candidate_rows, :, 2], expected_normals, atol=1e-6)

    def test_fold_cone_ignores_winding_and_along_edge_vertex_shifts(self):
        """Check the fold's side, departing directions, and angular slack."""
        device = self.default_device
        within_slack = math.radians(0.5)
        beyond_slack = math.radians(1.5)
        directions = wp.array(
            [
                (0.0, 1.0, 0.0),
                (1.0, 0.0, 0.0),
                (-math.sqrt(0.5), math.sqrt(0.5), 0.0),
                (-math.cos(within_slack), 0.0, math.sin(within_slack)),
                (-math.cos(beyond_slack), 0.0, math.sin(beyond_slack)),
                (math.cos(beyond_slack), 0.0, math.sin(beyond_slack)),
                (math.cos(math.radians(119.5)), math.sin(math.radians(119.5)), 0.0),
                (math.cos(math.radians(118.5)), math.sin(math.radians(118.5)), 0.0),
            ],
            dtype=wp.vec3,
            device=device,
        )
        sides = wp.zeros(2, dtype=wp.float32, device=device)
        verdicts = wp.empty(len(directions), dtype=wp.int32, device=device)
        expected = [
            CONTACT_CONE_OUTSIDE,
            CONTACT_CONE_CONCAVE,
            CONTACT_CONE_INSIDE,
            CONTACT_CONE_INSIDE,
            CONTACT_CONE_OUTSIDE,
            CONTACT_CONE_OUTSIDE,
            CONTACT_CONE_INSIDE,
            CONTACT_CONE_OUTSIDE,
        ]
        for indices in ([[0, 1, 2], [1, 0, 3]], [[1, 0, 2], [0, 1, 3]]):
            topology = MeshAdjacency(indices).init_vertex_adjacency(4)
            adjacency = topology.to(device)
            triangles = wp.array(indices, dtype=wp.int32, device=device)
            edges = wp.array(topology.edge_indices, dtype=wp.int32, device=device)
            for along_edge in (0.0, 20.0):
                with self.subTest(indices=indices, along_edge=along_edge):
                    positions = wp.array(
                        [
                            (0.0, 0.0, -1.0),
                            (0.0, 0.0, 1.0),
                            (math.sqrt(3.0) / 2.0, 0.5, along_edge),
                            (math.sqrt(3.0) / 2.0, -0.5, along_edge),
                        ],
                        dtype=wp.vec3,
                        device=device,
                    )
                    wp.launch(
                        _classify_feature_directions,
                        dim=len(directions),
                        inputs=[
                            wp.vec3i(0, 1, -1),
                            wp.vec3(0.5, 0.5, 0.0),
                            positions,
                            triangles,
                            edges,
                            adjacency,
                            sides,
                            directions,
                        ],
                        outputs=[verdicts],
                        device=device,
                    )
                    np.testing.assert_array_equal(verdicts.numpy(), expected)

    def test_boundary_edge_cone_uses_only_the_incident_triangle(self):
        """Check the boundary fan, sidedness, and angular slack on the departing directions."""
        device = self.default_device
        indices = [[0, 1, 2], [0, 3, 4]]
        topology = MeshAdjacency(indices).init_vertex_adjacency(5)
        positions = wp.array(
            [(0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (3.0, 1.0, 0.0), (0.0, -1.0, 0.0), (0.0, -1.0, 1.0)],
            dtype=wp.vec3,
            device=device,
        )
        triangles = wp.array(indices, dtype=wp.int32, device=device)
        edges = wp.array(topology.edge_indices, dtype=wp.int32, device=device)
        adjacency = topology.to(device)
        within_slack = math.radians(0.5)
        beyond_slack = math.radians(1.5)
        directions = wp.array(
            [
                (0.0, -1.0, 0.0),
                (0.0, 1.0, 0.0),
                (-1.0, 0.0, 0.0),
                (1.0, 0.0, 0.0),
                (0.0, 0.0, 1.0),
                (0.0, 0.0, -1.0),
                (math.sin(within_slack), 0.0, math.cos(within_slack)),
                (math.sin(beyond_slack), 0.0, math.cos(beyond_slack)),
                (0.0, math.sin(within_slack), math.cos(within_slack)),
                (0.0, math.sin(beyond_slack), math.cos(beyond_slack)),
            ],
            dtype=wp.vec3,
            device=device,
        )
        verdicts = wp.empty(len(directions), dtype=wp.int32, device=device)
        for side in (0.0, 1.0, -1.0):
            with self.subTest(side=side):
                sides = wp.array([side, 0.0], dtype=wp.float32, device=device)
                wp.launch(
                    _classify_feature_directions,
                    dim=len(directions),
                    inputs=[
                        wp.vec3i(0, 1, -1),
                        wp.vec3(0.5, 0.5, 0.0),
                        positions,
                        triangles,
                        edges,
                        adjacency,
                        sides,
                        directions,
                    ],
                    outputs=[verdicts],
                    device=device,
                )
                np.testing.assert_array_equal(
                    verdicts.numpy(),
                    [
                        CONTACT_CONE_INSIDE,
                        CONTACT_CONE_OUTSIDE,
                        CONTACT_CONE_OUTSIDE,
                        CONTACT_CONE_OUTSIDE,
                        CONTACT_CONE_OUTSIDE if side < 0.0 else CONTACT_CONE_INSIDE,
                        CONTACT_CONE_OUTSIDE if side > 0.0 else CONTACT_CONE_INSIDE,
                        CONTACT_CONE_OUTSIDE if side < 0.0 else CONTACT_CONE_INSIDE,
                        CONTACT_CONE_OUTSIDE,
                        CONTACT_CONE_OUTSIDE if side < 0.0 else CONTACT_CONE_INSIDE,
                        CONTACT_CONE_OUTSIDE,
                    ],
                )

    def test_flat_one_sided_vertex_matches_the_face_sidedness(self):
        """A vertex inserted into a flat one-sided patch still admits only the outward normal."""
        device = self.default_device
        indices = [[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1]]
        topology = MeshAdjacency(indices).init_vertex_adjacency(5)
        positions = wp.array(
            [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (-1.0, 0.0, 0.0), (0.0, -1.0, 0.0)],
            dtype=wp.vec3,
            device=device,
        )
        triangles = wp.array(indices, dtype=wp.int32, device=device)
        edges = wp.array(topology.edge_indices, dtype=wp.int32, device=device)
        adjacency = topology.to(device)
        sides = wp.ones(4, dtype=wp.float32, device=device)
        directions = wp.array([(0.0, 0.0, 1.0), (0.0, 0.0, -1.0)], dtype=wp.vec3, device=device)
        verdicts = wp.empty(len(directions), dtype=wp.int32, device=device)
        wp.launch(
            _classify_feature_directions,
            dim=len(directions),
            inputs=[
                wp.vec3i(0, -1, -1),
                wp.vec3(1.0, 0.0, 0.0),
                positions,
                triangles,
                edges,
                adjacency,
                sides,
                directions,
            ],
            outputs=[verdicts],
            device=device,
        )
        np.testing.assert_array_equal(verdicts.numpy(), [CONTACT_CONE_INSIDE, CONTACT_CONE_OUTSIDE])

    def test_concave_self_contact_checks_the_replacement_against_the_opposing_cone(self):
        """Use a crease face normal only when it also fits the opposing cloth feature."""
        slope = 0.15
        # The shallower face has the normal closest to the vertical detector axis.
        lower = _grid(4, 0.1, lambda x, y: max(-slope * x, 0.25 * x))
        # The upper edge crosses 12 mm above the crease at a shallow angle, so the
        # tilted face normal is perpendicular to the upper edge within the cone tolerance.
        upper_vertices = [(-0.0015, -0.005, 0.012), (0.0015, 0.055, 0.012), (0.03, 0.025, 0.012)]
        for flat_interior in (False, True):
            with self.subTest(flat_interior=flat_interior):
                if flat_interior:
                    upper = ([*upper_vertices, (-0.03, 0.025, 0.012)], [0, 1, 2, 1, 0, 3])
                else:
                    upper = (upper_vertices, [0, 1, 2])
                model, _contacts, deformables = _run_scene(self.default_device, [lower, upper], None, self_contact=True)
                rows = deformables.contact_rows
                upper_edge = {25, 26}
                packed_to_newton = deformables.topology.packed_to_newton.numpy()
                row_particles = rows.particle.numpy()
                particle = np.where(row_particles >= 0, packed_to_newton[row_particles], -1)
                coefficient = rows.coefficient.numpy()
                status = rows.status.numpy()
                normals = rows.frame.numpy()[:, :, 2]
                q = model.particle_q.numpy()
                crease_rows = 0
                expected_angle = 0.0 if flat_interior else math.degrees(math.atan(slope))
                for row in range(rows.rigid_capacity, rows.rigid_capacity + rows.self_capacity):
                    if status[row] != ParticleContactStatus.ACTIVE:
                        continue
                    members = {
                        int(p) for p, c in zip(particle[row], coefficient[row], strict=True) if p >= 0 and abs(c) > 1e-6
                    }
                    if not upper_edge <= members:
                        continue
                    others = members - upper_edge
                    if len(others) == 2 and all(abs(q[p][0]) < 1.0e-9 for p in others):
                        self.assertAlmostEqual(
                            _angle(normals[row], np.array([0.0, 0.0, 1.0])), expected_angle, delta=0.1
                        )
                        crease_rows += 1
                self.assertGreater(crease_rows, 0)

    def test_collider_inside_soft_body_keeps_cone_valid_recovery(self):
        """Keep the cone-valid recovery contact for an embedded collider apex."""
        apex = np.array([0.0125, 0.006, 0.048])
        soft = {"pos": wp.vec3(-0.05, -0.05, 0.0), "dim_x": 4, "dim_y": 4, "dim_z": 2, "cell_x": 0.025,
                "cell_y": 0.025, "cell_z": 0.025}  # fmt: skip
        _model, contacts, deformables = _run_scene(self.default_device, [], _downward_pyramid(tuple(apex)), soft=soft)
        rows = deformables.contact_rows

        count = min(int(contacts.soft_contact_count.numpy()[0]), contacts.soft_contact_max)
        indices = contacts.soft_contact_indices.numpy()[:count]
        points = contacts.soft_contact_body_pos.numpy()[:count]
        # Face records of the soft top surface against the apex, which sits 2 mm under it
        apex_records = np.nonzero((np.linalg.norm(points - apex, axis=1) < 1.0e-5) & (indices[:, 2] >= 0))[0]
        self.assertGreater(len(apex_records), 0)
        status = rows.status.numpy()[apex_records]
        normals = rows.frame.numpy()[apex_records][:, :, 2]
        detected_normals = contacts.soft_contact_normal.numpy()[apex_records]
        gaps = rows.gap.numpy()[apex_records]
        # The apex projects into one face. The other candidates use edges or vertices
        # of neighboring triangles and point out of the flat surface's cone.
        face_interior = np.all(contacts.soft_contact_barycentric.numpy()[apex_records] > 0.005, axis=1)
        self.assertEqual(int(face_interior.sum()), 1)
        np.testing.assert_array_equal(status[face_interior], ParticleContactStatus.ACTIVE)
        np.testing.assert_array_equal(status[~face_interior], ParticleContactStatus.UNUSED)
        np.testing.assert_allclose(normals[face_interior], detected_normals[face_interior], atol=1.0e-6)
        self.assertTrue(np.all(normals[face_interior, 2] < 0.0))
        self.assertTrue(np.all(gaps[face_interior] < 0.0))

    def test_soft_body_interior_pairs_are_not_contacts(self):
        """Exclude direct interior pairs even when their separation bypasses the cones."""
        thickness = 0.02
        soft = {"pos": wp.vec3(-0.04, -0.04, 0.0), "dim_x": 4, "dim_y": 4, "dim_z": 1, "cell_x": 0.02,
                "cell_y": 0.02, "cell_z": thickness}  # fmt: skip
        model, _contacts, deformables = _run_scene(
            self.default_device,
            [],
            None,
            self_contact=True,
            soft=soft,
            self_contact_gap=0.02,
            self_cone_min_distance=0.03,
        )
        rows = deformables.contact_rows
        self_contacts = deformables.self_contacts

        positions = model.particle_q.numpy()
        levels = np.round(positions[:, 2] / thickness).astype(int)
        tri_indices = model.tri_indices.numpy()
        records = self_contacts.detector.vertex_colliding_triangles.numpy().reshape(-1, 2)
        status = rows.status.numpy()[rows.rigid_capacity : rows.rigid_capacity + self_contacts.vertex_capacity]
        across = 0
        for candidate, (vertex, triangle) in enumerate(records):
            if vertex < 0 or triangle < 0:
                continue
            vertices = tri_indices[triangle]
            triangle_levels = set(levels[vertices].tolist())
            xy = positions[vertex, :2]
            directly_opposite = np.any(np.all(np.isclose(positions[vertices, :2], xy), axis=1))
            if np.all(np.abs(xy) < 0.04) and directly_opposite and levels[vertex] not in triangle_levels:
                across += 1
                self.assertNotEqual(int(status[candidate]), ParticleContactStatus.ACTIVE)
        self.assertGreater(across, 0)


if __name__ == "__main__":
    setup_tests()
    unittest.main(verbosity=2)
