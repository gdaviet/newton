# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Kernels of the particle contacts and attachments of the LOX deformable bodies.

The loading kernel converts the soft contacts that Newton's collision pipeline
detects between particle features and collider shapes into particle contact rows:
the packed particles and interpolation coefficients of the feature, the contact
frame, the Jacobian of the collider body, the velocity bias, and the mixed
friction coefficient. The attachment kernel converts the particle-body attachments
of the model into bilateral particle rows. The finishing kernel counts the rows that
touch each particle and body, which split their inverse weights between the rows of a
Jacobi sweep and select the bodies and particles that receive splitting weights.
"""

import warp as wp

from .......geometry.kernels import triangle_closest_point
from .......geometry.soft_contacts_mesh import (
    _MESH_FEATURE_DEGENERATE_OFFSET,
    _MESH_FEATURE_INSIDE,
    _MESH_FEATURE_SIGN_UNKNOWN,
    CONTACT_NORMAL_DEGENERATE_EPS,
)
from .......geometry.soft_contacts_sdf import _is_analytic
from .......utils.mesh import MeshAdjacencyData
from ....core.materials import MaterialMixMode
from ....core.types import mat36f, vec6f
from ....geometry.contacts import make_contact_frame_znorm
from ..contact import compute_contact_velocity_target
from ..projection_kernels import PARTICLE_COEFFICIENT_TOLERANCE
from ..system_kernels import compute_structural_correction
from ..types import PARTICLE_ROW_BILATERAL, ParticleContactStatus
from .contact_filter import (
    _CONE_SINE,
    _FEATURE_EPSILON,
    CONTACT_CONE_INSIDE,
    CONTACT_CONE_OUTSIDE,
    classify_surface_contact,
    surface_contact_side,
)

###
# Module interface
###

__all__ = [
    "_activate_rechecked_rows",
    "_finish_particle_contacts",
    "_load_particle_attachments",
    "_load_particle_contacts",
    "_predict_particle_positions",
    "_prune_particle_contact_exits",
    "mix_contact_material",
]

###
# Module configs
###

wp.set_module_options({"enable_backward": False})


###
# Constants
###


_PARTICLE_FLAG_ACTIVE = wp.constant(1)
"""Newton particle flag of the simulated particles."""


_COEFFICIENT_SUM_TOLERANCE = 1.0e-5
"""Tolerance on the unit sum of the interpolation coefficients of a contact feature."""


_NORMAL_EPSILON = 1.0e-12
"""Length below which a contact normal is degenerate."""


###
# Types
###


@wp.struct
class _SoftContactFeature:
    """Packed particles, interpolated state, and world of the particle feature of one soft contact."""

    status: wp.int32
    world: wp.int32
    particle: wp.vec3i
    coefficient: wp.vec3f
    position: wp.vec3f
    velocity: wp.vec3f
    prescribed_velocity: wp.vec3f
    radius: wp.float32


@wp.struct
class _SoftContactCollider:
    """Contact point, velocity, and body of the collider shape of one soft contact."""

    status: wp.int32
    body: wp.int32
    position: wp.vec3f
    velocity: wp.vec3f
    surface_velocity: wp.vec3f
    center_of_mass: wp.vec3f


@wp.struct
class _ColliderContactFeature:
    verdict: wp.int32
    side: wp.int32
    face: wp.int32
    local_direction: wp.vec3f
    local_point: wp.vec3f


@wp.struct
class _ContactExit:
    support: wp.vec3i
    face: wp.int32
    point: wp.vec3f
    direction: wp.vec3f
    signed_distance: wp.float32


@wp.struct
class _ContactExitLists:
    heads: wp.array[wp.int32]
    next: wp.array[wp.int32]
    exits: wp.array[_ContactExit]


###
# Functions
###


@wp.func
def mix_contact_material(value_a: wp.float32, value_b: wp.float32, mix_mode: wp.int32) -> wp.float32:
    """Mix two material coefficients with a :class:`MaterialMixMode`."""
    if mix_mode == MaterialMixMode.MULTIPLY:
        return value_a * value_b
    if mix_mode == MaterialMixMode.MAX:
        return wp.max(value_a, value_b)
    if mix_mode == MaterialMixMode.MIN:
        return wp.min(value_a, value_b)
    if mix_mode == MaterialMixMode.GEOMETRIC_AVERAGE:
        return wp.sqrt(value_a * value_b)
    return 0.5 * (value_a + value_b)


@wp.func
def _prepare_soft_contact_feature(
    source_particles: wp.vec3i,
    source_coefficients: wp.vec3f,
    particle_q: wp.array[wp.vec3f],
    particle_qd: wp.array[wp.vec3f],
    particle_radius: wp.array[wp.float32],
    particle_flags: wp.array[wp.int32],
    newton_to_packed: wp.array[wp.int32],
    particle_world: wp.array[wp.int32],
    particle_inverse_weight: wp.array[wp.float32],
) -> _SoftContactFeature:
    """Validate the particle feature of one soft contact and map it to packed particles.

    The velocity of the prescribed particles, which have zero inverse weight, enters the
    feature velocity through :attr:`_SoftContactFeature.prescribed_velocity`.
    """
    result = _SoftContactFeature()
    result.status = ParticleContactStatus.ACTIVE
    result.world = -1
    result.particle = wp.vec3i(-1)
    result.coefficient = wp.vec3f(0.0)
    result.position = wp.vec3f(0.0)
    result.velocity = wp.vec3f(0.0)
    result.prescribed_velocity = wp.vec3f(0.0)
    result.radius = 0.0

    slot_count = int(0)
    coefficient_sum = float(0.0)
    found_padding = False
    malformed = False
    for slot in range(3):
        source_particle = source_particles[slot]
        coefficient = source_coefficients[slot]
        if source_particle < 0:
            found_padding = True
            malformed = malformed or source_particle != -1 or wp.abs(coefficient) > PARTICLE_COEFFICIENT_TOLERANCE
        else:
            malformed = (
                malformed
                or found_padding
                or source_particle >= newton_to_packed.shape[0]
                or not wp.isfinite(coefficient)
                or coefficient < -PARTICLE_COEFFICIENT_TOLERANCE
            )
            for previous_slot in range(slot):
                malformed = malformed or source_particles[previous_slot] == source_particle
            if not malformed:
                pid = newton_to_packed[source_particle]
                wid = particle_world[pid]
                if result.world < 0:
                    result.world = wid
                elif wid != result.world:
                    result.status = ParticleContactStatus.CROSS_WORLD
                    return result
                result.particle[slot] = pid
                result.coefficient[slot] = coefficient
                result.position += coefficient * particle_q[source_particle]
                if (particle_flags[source_particle] & _PARTICLE_FLAG_ACTIVE) != 0:
                    result.velocity += coefficient * particle_qd[source_particle]
                    if particle_inverse_weight[pid] <= 0.0:
                        result.prescribed_velocity += coefficient * particle_qd[source_particle]
                result.radius = wp.max(result.radius, particle_radius[source_particle])
                coefficient_sum += coefficient
                slot_count += 1

    if (
        malformed
        or slot_count == 0
        or result.world < 0
        or wp.abs(coefficient_sum - 1.0) > _COEFFICIENT_SUM_TOLERANCE
        or not wp.isfinite(result.position)
        or not wp.isfinite(result.velocity)
        or not wp.isfinite(result.radius)
        or result.radius < 0.0
    ):
        result.status = ParticleContactStatus.MALFORMED
    return result


@wp.func
def _prepare_soft_contact_collider(
    cid: wp.int32,
    shape: wp.int32,
    wid: wp.int32,
    contacts_body_pos: wp.array[wp.vec3f],
    contacts_body_vel: wp.array[wp.vec3f],
    shape_body: wp.array[wp.int32],
    model_bodies_wid: wp.array[wp.int32],
    body_com: wp.array[wp.vec3f],
    data_bodies_q_i: wp.array[wp.transformf],
    data_bodies_u_i: wp.array[vec6f],
) -> _SoftContactCollider:
    """Return the world contact point and velocity of the collider shape of one soft contact.

    The contact point and surface velocity of a body shape are given in the body origin
    frame; the body pose and twist are Kamino's, about the center of mass.
    """
    result = _SoftContactCollider()
    result.status = ParticleContactStatus.ACTIVE
    result.body = -1
    result.position = contacts_body_pos[cid]
    result.velocity = contacts_body_vel[cid]
    result.surface_velocity = result.velocity
    result.center_of_mass = wp.vec3f(0.0)

    bid = shape_body[shape]
    if bid < 0:
        return result
    if bid >= data_bodies_q_i.shape[0]:
        result.status = ParticleContactStatus.MALFORMED
        return result
    if model_bodies_wid[bid] != wid:
        result.status = ParticleContactStatus.CROSS_WORLD
        return result

    pose = data_bodies_q_i[bid]
    rotation = wp.transform_get_rotation(pose)
    result.center_of_mass = wp.transform_get_translation(pose)
    result.position = result.center_of_mass + wp.quat_rotate(rotation, contacts_body_pos[cid] - body_com[bid])
    result.surface_velocity = wp.quat_rotate(rotation, contacts_body_vel[cid])
    twist = data_bodies_u_i[bid]
    linear_velocity = wp.vec3f(twist[0], twist[1], twist[2])
    angular_velocity = wp.vec3f(twist[3], twist[4], twist[5])
    result.velocity = (
        linear_velocity + wp.cross(angular_velocity, result.position - result.center_of_mass) + result.surface_velocity
    )
    result.body = bid
    return result


@wp.func
def _classify_collider_contact(
    shape: wp.int32,
    body: wp.int32,
    body_point: wp.vec3f,
    direction: wp.vec3f,
    geometric_only: bool,
    check_side: bool,
    data_bodies_q_i: wp.array[wp.transformf],
    shape_transform: wp.array[wp.transformf],
    shape_scale: wp.array[wp.vec3f],
    shape_source_ptr: wp.array[wp.uint64],
    shape_tri_offset: wp.array[wp.int32],
    collider_position: wp.array[wp.vec3f],
    collider_tri_indices: wp.array2d[wp.int32],
    collider_edge_indices: wp.array2d[wp.int32],
    collider_adjacency: MeshAdjacencyData,
    collider_face_side: wp.array[wp.float32],
):
    """Classify a contact direction against its collider mesh feature.

    The collider point is located on its mesh in the scaled shape frame. Shapes without a collider
    mesh admit every direction.
    """
    result = _ColliderContactFeature()
    result.verdict = CONTACT_CONE_INSIDE
    result.face = -1
    tri_offset = shape_tri_offset[shape]
    if tri_offset < 0:
        return result
    X_bs = shape_transform[shape]
    rotation = wp.transform_get_rotation(X_bs)
    if body >= 0:
        rotation = wp.transform_get_rotation(data_bodies_q_i[body]) * rotation
    local_point = wp.transform_point(wp.transform_inverse(X_bs), body_point)
    query = wp.mesh_query_point_no_sign(shape_source_ptr[shape], wp.cw_div(local_point, shape_scale[shape]), 1.0e6)
    if not query.result:
        return result
    face = tri_offset + query.face
    vertices = wp.vec3i(collider_tri_indices[face, 0], collider_tri_indices[face, 1], collider_tri_indices[face, 2])
    weights = wp.vec3(query.u, query.v, 1.0 - query.u - query.v)
    result.face = face
    result.local_direction = wp.quat_rotate_inv(rotation, direction)
    result.local_point = local_point
    verdict, _face_normal = classify_surface_contact(
        vertices,
        weights,
        result.local_direction,
        collider_position,
        collider_tri_indices,
        collider_edge_indices,
        collider_adjacency,
        collider_face_side,
        geometric_only,
    )
    result.verdict = verdict
    if check_side and verdict != CONTACT_CONE_OUTSIDE:
        result.side = surface_contact_side(
            vertices,
            weights,
            result.local_direction,
            collider_position,
            collider_tri_indices,
            collider_edge_indices,
            collider_adjacency,
            collider_face_side,
        )
    return result


@wp.func
def _insert_contact_exit(
    exits: _ContactExitLists,
    row: int,
    particles: wp.vec3i,
    weights: wp.vec3f,
    collider: _ColliderContactFeature,
    distance: float,
    inside: bool,
):
    support = wp.vec3i(-1)
    count = int(0)
    for slot in range(3):
        particle = particles[slot]
        if particle >= 0 and weights[slot] > _FEATURE_EPSILON:
            i = count
            while i > 0 and support[i - 1] > particle:
                support[i] = support[i - 1]
                i -= 1
            support[i] = particle
            count += 1
    if count == 0:
        return
    candidate = _ContactExit()
    candidate.support = support
    candidate.face = collider.face
    candidate.point = collider.local_point + distance * collider.local_direction
    candidate.direction = -collider.local_direction if inside else collider.local_direction
    candidate.signed_distance = -distance if inside else distance
    exits.exits[row] = candidate
    exits.next[row] = wp.atomic_exch(exits.heads, support[0], row)


@wp.func
def _contact_has_dynamic_endpoint(
    particles: wp.array2d[wp.int32],
    coefficients: wp.array2d[wp.float32],
    particle_inverse_weight: wp.array[wp.float32],
    body_vector_index: wp.array[wp.int32],
    row: int,
    body: int,
) -> bool:
    if body >= 0 and body_vector_index[body] >= 0:
        return True
    for slot in range(4):
        particle = particles[row, slot]
        if (
            particle >= 0
            and wp.abs(coefficients[row, slot]) > PARTICLE_COEFFICIENT_TOLERANCE
            and particle_inverse_weight[particle] > 0.0
        ):
            return True
    return False


@wp.func
def _point_on_triangle(point: wp.vec3f, a: wp.vec3f, b: wp.vec3f, c: wp.vec3f) -> bool:
    closest, _weights, _feature = triangle_closest_point(a, b, c, point)
    return wp.length_sq(closest - point) <= CONTACT_NORMAL_DEGENERATE_EPS * CONTACT_NORMAL_DEGENERATE_EPS


@wp.func
def _exits_compete(
    candidate: _ContactExit,
    nearer: _ContactExit,
    distance: float,
    position: wp.array[wp.vec3f],
    triangles: wp.array2d[wp.int32],
    adjacency: MeshAdjacencyData,
    face_side: wp.array[wp.float32],
) -> bool:
    if wp.length_sq(candidate.point - nearer.point) <= CONTACT_NORMAL_DEGENERATE_EPS * CONTACT_NORMAL_DEGENERATE_EPS:
        return True
    if (
        candidate.support[1] < 0
        or candidate.support[2] >= 0
        or candidate.signed_distance >= 0.0
        or nearer.signed_distance >= 0.0
    ):
        return False

    # Edge queries can slide on the same cloth edge. At the farther witness,
    # require a shorter opposing projection onto the nearer row's actual face.
    face = nearer.face
    a = position[triangles[face, 0]]
    b = position[triangles[face, 1]]
    c = position[triangles[face, 2]]
    outward = face_side[face] * wp.normalize(wp.cross(b - a, c - a))
    depth = wp.dot(outward, a - candidate.point)
    if (
        depth <= CONTACT_NORMAL_DEGENERATE_EPS
        or depth + CONTACT_NORMAL_DEGENERATE_EPS >= distance
        or wp.dot(outward, candidate.direction) >= -_CONE_SINE
        or wp.dot(outward, nearer.direction) <= 0.0
    ):
        return False
    projection = candidate.point + depth * outward
    if _point_on_triangle(projection, a, b, c):
        return True

    # A triangulation seam need not separate the two points on a planar face.
    for slot in range(3):
        edge = adjacency.tri_edge_indices[face, slot]
        if edge < 0:
            continue
        neighbor = adjacency.edge_tri_indices[edge, 0]
        if neighbor == face:
            neighbor = adjacency.edge_tri_indices[edge, 1]
        if neighbor < 0:
            continue
        u = position[triangles[neighbor, 0]]
        v = position[triangles[neighbor, 1]]
        w = position[triangles[neighbor, 2]]
        if (
            wp.abs(wp.dot(outward, u - a)) <= CONTACT_NORMAL_DEGENERATE_EPS
            and wp.abs(wp.dot(outward, v - a)) <= CONTACT_NORMAL_DEGENERATE_EPS
            and wp.abs(wp.dot(outward, w - a)) <= CONTACT_NORMAL_DEGENERATE_EPS
            and _point_on_triangle(projection, u, v, w)
        ):
            return True
    return False


###
# Kernels
###


@wp.kernel
def _load_particle_contacts(
    # Inputs:
    contacts_soft_contact_count: wp.array[wp.int32],
    contacts_soft_contact_indices: wp.array[wp.vec3i],
    contacts_soft_contact_barycentric: wp.array[wp.vec3f],
    contacts_soft_contact_shape: wp.array[wp.int32],
    contacts_soft_contact_body_pos: wp.array[wp.vec3f],
    contacts_soft_contact_body_vel: wp.array[wp.vec3f],
    contacts_soft_contact_normal: wp.array[wp.vec3f],
    contacts_soft_contact_mesh_feature: wp.array[wp.vec3i],
    tri_indices: wp.array2d[wp.int32],
    edge_indices: wp.array2d[wp.int32],
    adjacency: MeshAdjacencyData,
    face_side: wp.array[wp.float32],
    collider_position: wp.array[wp.vec3f],
    collider_tri_indices: wp.array2d[wp.int32],
    collider_edge_indices: wp.array2d[wp.int32],
    collider_adjacency: MeshAdjacencyData,
    collider_face_side: wp.array[wp.float32],
    shape_tri_offset: wp.array[wp.int32],
    shape_source_ptr: wp.array[wp.uint64],
    shape_transform: wp.array[wp.transformf],
    shape_scale: wp.array[wp.vec3f],
    filter_surface_contacts: wp.bool,
    has_soft_solids: wp.bool,
    contact_exits: _ContactExitLists,
    particle_q: wp.array[wp.vec3f],
    particle_qd: wp.array[wp.vec3f],
    filter_q: wp.array[wp.vec3f],
    filter_time_scale: wp.float32,
    particle_radius: wp.array[wp.float32],
    particle_flags: wp.array[wp.int32],
    newton_to_packed: wp.array[wp.int32],
    particle_world: wp.array[wp.int32],
    particle_inverse_weight: wp.array[wp.float32],
    body_vector_index: wp.array[wp.int32],
    shape_type: wp.array[wp.int32],
    shape_body: wp.array[wp.int32],
    shape_world: wp.array[wp.int32],
    shape_margin: wp.array[wp.float32],
    shape_material_mu: wp.array[wp.float32],
    shape_material_restitution: wp.array[wp.float32],
    model_bodies_wid: wp.array[wp.int32],
    body_com: wp.array[wp.vec3f],
    data_bodies_q_i: wp.array[wp.transformf],
    data_bodies_u_i: wp.array[vec6f],
    model_time_dt: wp.array[wp.float32],
    stabilization_fraction: wp.float32,
    dead_zone: wp.float32,
    soft_friction: wp.float32,
    soft_restitution: wp.float32,
    friction_mix_mode: wp.int32,
    restitution_mix_mode: wp.int32,
    # Outputs:
    row_world: wp.array[wp.int32],
    row_status: wp.array[wp.int32],
    row_particle: wp.array2d[wp.int32],
    row_coefficient: wp.array2d[wp.float32],
    row_body: wp.array[wp.int32],
    row_shape: wp.array[wp.int32],
    row_frame: wp.array[wp.mat33f],
    row_body_jacobian: wp.array[mat36f],
    row_gap: wp.array[wp.float32],
    row_bias: wp.array[wp.vec3f],
    row_friction: wp.array[wp.float32],
    row_reaction: wp.array[wp.vec3f],
):
    """Load each soft contact detected by Newton into its particle contact row.

    Malformed records leave their row unused; a contact between worlds fails its world
    when the projection blocks are prepared. With ``filter_surface_contacts``, contacts must
    satisfy the applicable feature cones. Degenerate closest-point offsets bypass the cones,
    and cloth contained in a mesh or analytic primitive skips its own cone. Rows use the detector's
    signed normal.
    """
    cid = wp.tid()
    row_world[cid] = -1
    row_status[cid] = ParticleContactStatus.UNUSED
    # The consumers read the rows with an active status only, so the slots past the records keep
    # their other fields
    if cid >= wp.min(contacts_soft_contact_count[0], contacts_soft_contact_indices.shape[0]):
        return
    for slot in range(4):
        row_particle[cid, slot] = -1
        row_coefficient[cid, slot] = 0.0
    row_shape[cid] = -1
    row_body[cid] = -1
    row_frame[cid] = wp.mat33f(0.0)
    row_body_jacobian[cid] = mat36f(0.0)
    row_gap[cid] = 0.0
    row_bias[cid] = wp.vec3f(0.0)
    row_friction[cid] = 0.0
    row_reaction[cid] = wp.vec3f(0.0)

    # Full-surface mesh records with an unresolved inside/outside sign or without an active
    # particle serve penetration prevention only, so their rows stay unused
    mesh_feature = int(-1)
    degenerate_offset = bool(False)
    if cid < contacts_soft_contact_mesh_feature.shape[0]:
        mesh_feature = contacts_soft_contact_mesh_feature[cid][0]
        if mesh_feature >= 0:
            if (mesh_feature & _MESH_FEATURE_SIGN_UNKNOWN) != 0:
                return
            active = int(0)
            for slot in range(3):
                source_particle = contacts_soft_contact_indices[cid][slot]
                if source_particle >= 0 and source_particle < particle_flags.shape[0]:
                    active |= particle_flags[source_particle] & _PARTICLE_FLAG_ACTIVE
            if active == 0:
                return
            degenerate_offset = (mesh_feature & _MESH_FEATURE_DEGENERATE_OFFSET) != 0

    shape = contacts_soft_contact_shape[cid]
    if (
        shape < 0
        or shape >= shape_body.shape[0]
        or not wp.isfinite(contacts_soft_contact_body_pos[cid])
        or not wp.isfinite(contacts_soft_contact_body_vel[cid])
        or not wp.isfinite(contacts_soft_contact_normal[cid])
    ):
        row_status[cid] = ParticleContactStatus.MALFORMED
        return

    source_particles = contacts_soft_contact_indices[cid]
    source_coefficients = contacts_soft_contact_barycentric[cid]
    feature = _prepare_soft_contact_feature(
        source_particles,
        source_coefficients,
        particle_q,
        particle_qd,
        particle_radius,
        particle_flags,
        newton_to_packed,
        particle_world,
        particle_inverse_weight,
    )
    for slot in range(3):
        row_particle[cid, slot] = feature.particle[slot]
        row_coefficient[cid, slot] = feature.coefficient[slot]
    row_world[cid] = feature.world
    if feature.status != ParticleContactStatus.ACTIVE:
        row_status[cid] = feature.status
        return

    normal_length = wp.length(contacts_soft_contact_normal[cid])
    if not wp.isfinite(normal_length) or normal_length <= _NORMAL_EPSILON:
        row_status[cid] = ParticleContactStatus.MALFORMED
        return
    normal = contacts_soft_contact_normal[cid] / normal_length
    collider_world = shape_world[shape]
    if collider_world >= 0 and collider_world != feature.world:
        row_status[cid] = ParticleContactStatus.CROSS_WORLD
        return

    collider = _prepare_soft_contact_collider(
        cid,
        shape,
        feature.world,
        contacts_soft_contact_body_pos,
        contacts_soft_contact_body_vel,
        shape_body,
        model_bodies_wid,
        body_com,
        data_bodies_q_i,
        data_bodies_u_i,
    )
    margin = shape_margin[shape]
    friction = mix_contact_material(soft_friction, shape_material_mu[shape], friction_mix_mode)
    restitution = mix_contact_material(soft_restitution, shape_material_restitution[shape], restitution_mix_mode)
    if collider.status != ParticleContactStatus.ACTIVE:
        row_status[cid] = collider.status
        return
    if (
        not wp.isfinite(collider.position)
        or not wp.isfinite(collider.velocity)
        or not wp.isfinite(margin)
        or margin < 0.0
        or not wp.isfinite(friction)
        or friction < 0.0
        or not wp.isfinite(restitution)
        or restitution < 0.0
    ):
        row_status[cid] = ParticleContactStatus.MALFORMED
        return

    separation = feature.position - collider.position
    signed_distance = wp.dot(normal, separation)
    # The cone tests read the particle positions of filter_q, and the collider point advanced by
    # filter_time_scale time steps
    filter_separation = separation
    if filter_time_scale > 0.0:
        for slot in range(3):
            source_particle = source_particles[slot]
            if source_particle >= 0:
                filter_separation += source_coefficients[slot] * (
                    filter_q[source_particle] - particle_q[source_particle]
                )
        filter_separation -= filter_time_scale * model_time_dt[feature.world] * collider.velocity
    mesh_rule = bool(False)
    inside = bool(False)
    distance = float(0.0)
    rigid_feature = _ColliderContactFeature()
    rigid_feature.face = -1
    if filter_surface_contacts and not degenerate_offset:
        direction = normal
        mesh_rule = mesh_feature >= 0 and shape_tri_offset[shape] >= 0
        # Analytic contacts encode the geometric SDF sign in the surface projection along the
        # detector normal. The row gap also includes thickness and does not determine containment.
        inside = wp.dot(normal, filter_separation) < 0.0 and _is_analytic(shape_type[shape])
        if (mesh_rule or inside) and has_soft_solids:
            two_sided = (
                surface_contact_side(
                    source_particles,
                    source_coefficients,
                    -normal,
                    filter_q,
                    tri_indices,
                    edge_indices,
                    adjacency,
                    face_side,
                )
                == 0
            )
            mesh_rule = mesh_rule and two_sided
            inside = inside and two_sided
        if mesh_rule:
            distance = wp.length(filter_separation)
            if distance > _NORMAL_EPSILON:
                direction = filter_separation / distance
                inside = (mesh_feature & _MESH_FEATURE_INSIDE) != 0
            else:
                # The detector provides the axis when the two points coincide.
                degenerate_offset = True
        if not degenerate_offset and not inside:
            particle_verdict, _particle_face_normal = classify_surface_contact(
                source_particles,
                source_coefficients,
                -direction,
                filter_q,
                tri_indices,
                edge_indices,
                adjacency,
                face_side,
            )
            if particle_verdict == CONTACT_CONE_OUTSIDE:
                return
        if not degenerate_offset:
            rigid_feature = _classify_collider_contact(
                shape,
                collider.body,
                contacts_soft_contact_body_pos[cid],
                direction,
                inside,
                mesh_rule,
                data_bodies_q_i,
                shape_transform,
                shape_scale,
                shape_source_ptr,
                shape_tri_offset,
                collider_position,
                collider_tri_indices,
                collider_edge_indices,
                collider_adjacency,
                collider_face_side,
            )
            if rigid_feature.verdict == CONTACT_CONE_OUTSIDE:
                return
            if mesh_rule and rigid_feature.side != 0 and ((rigid_feature.side < 0) != inside):
                return

    dt = model_time_dt[feature.world]
    gap = signed_distance - feature.radius - margin
    previous_normal_velocity = wp.dot(normal, feature.velocity - collider.velocity)
    velocity_target = compute_contact_velocity_target(
        gap, previous_normal_velocity, restitution, dt, stabilization_fraction, dead_zone
    )
    frame = make_contact_frame_znorm(normal)
    frame_transpose = wp.transpose(frame)
    # The collider body enters through its Jacobian, and its surface velocity through the bias
    body_jacobian = mat36f(0.0)
    collider_velocity = collider.velocity
    if collider.body >= 0:
        collider_velocity = collider.surface_velocity
        angular_jacobian = frame_transpose @ wp.skew(collider.position - collider.center_of_mass)
        for row in range(3):
            for col in range(3):
                body_jacobian[row, col] = -frame_transpose[row, col]
                body_jacobian[row, 3 + col] = angular_jacobian[row, col]
    bias = frame_transpose @ (feature.prescribed_velocity - collider_velocity - velocity_target * normal)
    if not wp.isfinite(gap) or not wp.isfinite(bias):
        row_status[cid] = ParticleContactStatus.MALFORMED
        return

    row_shape[cid] = shape
    row_body[cid] = collider.body
    row_frame[cid] = frame
    row_body_jacobian[cid] = body_jacobian
    row_gap[cid] = gap
    row_bias[cid] = bias
    row_friction[cid] = friction
    row_status[cid] = ParticleContactStatus.ACTIVE
    if (
        mesh_rule
        and rigid_feature.face >= 0
        and contact_exits.heads
        and _contact_has_dynamic_endpoint(
            row_particle, row_coefficient, particle_inverse_weight, body_vector_index, cid, collider.body
        )
    ):
        _insert_contact_exit(contact_exits, cid, source_particles, source_coefficients, rigid_feature, distance, inside)


@wp.kernel
def _predict_particle_positions(
    # Inputs:
    particle_q: wp.array[wp.vec3f],
    particle_qd: wp.array[wp.vec3f],
    newton_to_packed: wp.array[wp.int32],
    packed_world: wp.array[wp.int32],
    packed_velocity: wp.array[wp.vec3f],
    model_time_dt: wp.array[wp.float32],
    # Outputs:
    predicted_q: wp.array[wp.vec3f],
):
    """Advance each particle by one time step at its projected velocity, or at its begin-step velocity
    without a packed particle."""
    particle = wp.tid()
    packed = newton_to_packed[particle]
    if packed < 0:
        predicted_q[particle] = particle_q[particle]
        return
    predicted_q[particle] = particle_q[particle] + model_time_dt[packed_world[packed]] * packed_velocity[packed]


@wp.kernel
def _activate_rechecked_rows(
    # Inputs:
    candidate_status: wp.array[wp.int32],
    candidate_world: wp.array[wp.int32],
    candidate_particle: wp.array2d[wp.int32],
    candidate_coefficient: wp.array2d[wp.float32],
    candidate_body: wp.array[wp.int32],
    candidate_shape: wp.array[wp.int32],
    candidate_frame: wp.array[wp.mat33f],
    candidate_body_jacobian: wp.array[mat36f],
    candidate_gap: wp.array[wp.float32],
    candidate_bias: wp.array[wp.vec3f],
    candidate_friction: wp.array[wp.float32],
    world_active: wp.array[wp.bool],
    body_vector_index: wp.array[wp.int32],
    particle_inverse_weight: wp.array[wp.float32],
    # Outputs:
    row_status: wp.array[wp.int32],
    row_world: wp.array[wp.int32],
    row_particle: wp.array2d[wp.int32],
    row_coefficient: wp.array2d[wp.float32],
    row_body: wp.array[wp.int32],
    row_shape: wp.array[wp.int32],
    row_frame: wp.array[wp.mat33f],
    row_body_jacobian: wp.array[mat36f],
    row_gap: wp.array[wp.float32],
    row_bias: wp.array[wp.vec3f],
    row_friction: wp.array[wp.float32],
    row_reaction: wp.array[wp.vec3f],
    world_row_count: wp.array[wp.int32],
    body_incidence: wp.array2d[wp.int32],
    particle_incidence: wp.array2d[wp.int32],
    particle_weight_sum: wp.array2d[wp.float32],
    momentum_trial: wp.array[wp.vec3f],
    momentum_previous: wp.array[wp.vec3f],
    activated: wp.array[wp.int32],
):
    """Activate the rows that pass the rerun cone tests, from a zero reaction, and count their incidences."""
    row = wp.tid()
    status = candidate_status[row]
    if status == ParticleContactStatus.UNUSED:
        return
    # The reruns write the kept candidates only, so the consumed statuses are cleared
    candidate_status[row] = ParticleContactStatus.UNUSED
    if row_status[row] == ParticleContactStatus.ACTIVE or status != ParticleContactStatus.ACTIVE:
        return
    wid = candidate_world[row]
    if not world_active[wid]:
        return
    bid = candidate_body[row]
    if not _contact_has_dynamic_endpoint(
        candidate_particle, candidate_coefficient, particle_inverse_weight, body_vector_index, row, bid
    ):
        return
    row_world[row] = wid
    for slot in range(4):
        row_particle[row, slot] = candidate_particle[row, slot]
        row_coefficient[row, slot] = candidate_coefficient[row, slot]
    row_body[row] = bid
    row_shape[row] = candidate_shape[row]
    row_frame[row] = candidate_frame[row]
    row_body_jacobian[row] = candidate_body_jacobian[row]
    row_gap[row] = candidate_gap[row]
    row_bias[row] = candidate_bias[row]
    row_friction[row] = candidate_friction[row]
    row_reaction[row] = wp.vec3f(0.0)
    if momentum_trial:
        momentum_trial[row] = wp.vec3f(0.0)
        momentum_previous[row] = wp.vec3f(0.0)
    row_status[row] = ParticleContactStatus.ACTIVE
    activated[0] = 1
    wp.atomic_add(world_row_count, wid, 1)
    if bid >= 0:
        wp.atomic_add(body_incidence, bid, 0, 1)
    for slot in range(4):
        pid = candidate_particle[row, slot]
        unique = pid >= 0
        for previous in range(slot):
            unique = unique and candidate_particle[row, previous] != pid
        if unique:
            wp.atomic_add(particle_incidence, pid, 0, 1)
        weight = wp.abs(candidate_coefficient[row, slot])
        if pid >= 0 and weight > PARTICLE_COEFFICIENT_TOLERANCE:
            wp.atomic_add(particle_weight_sum, pid, 0, weight)


@wp.kernel
def _prune_particle_contact_exits(
    exits: _ContactExitLists,
    row_shape: wp.array[wp.int32],
    position: wp.array[wp.vec3f],
    triangles: wp.array2d[wp.int32],
    adjacency: MeshAdjacencyData,
    face_side: wp.array[wp.float32],
    row_status: wp.array[wp.int32],
):
    """Keep the nearer opposing exits before contact rows contribute to solve incidence."""
    head = exits.heads[wp.tid()]
    if head < 0 or exits.next[head] < 0:
        return
    has_inside = bool(False)
    row = head
    while row >= 0:
        if exits.exits[row].signed_distance < 0.0:
            has_inside = True
            break
        row = exits.next[row]
    if not has_inside:
        return

    # One thread owns each list. Sorting by distance lets a row compete only
    # with nearer rows that survived, independent of the order of the appends.
    ordered = int(-1)
    while head >= 0:
        row = head
        head = exits.next[row]
        distance = wp.abs(exits.exits[row].signed_distance)
        previous = int(-1)
        current = ordered
        while current >= 0 and wp.abs(exits.exits[current].signed_distance) < distance:
            previous = current
            current = exits.next[current]
        exits.next[row] = current
        if previous < 0:
            ordered = row
        else:
            exits.next[previous] = row

    row = ordered
    while row >= 0:
        candidate = exits.exits[row]
        distance = wp.abs(candidate.signed_distance)
        nearer = ordered
        while nearer != row:
            other = exits.exits[nearer]
            if wp.abs(other.signed_distance) + CONTACT_NORMAL_DEGENERATE_EPS >= distance:
                break
            if (
                row_status[nearer] == ParticleContactStatus.ACTIVE
                and row_shape[nearer] == row_shape[row]
                and other.support == candidate.support
                and (other.signed_distance < 0.0 or candidate.signed_distance < 0.0)
                and wp.dot(other.direction, candidate.direction) < -_CONE_SINE
                and _exits_compete(candidate, other, distance, position, triangles, adjacency, face_side)
            ):
                row_status[row] = ParticleContactStatus.UNUSED
                break
            nearer = exits.next[nearer]
        row = exits.next[row]


@wp.kernel
def _load_particle_attachments(
    # Inputs:
    row_offset: wp.int32,
    attachment_body: wp.array[wp.int32],
    attachment_particle: wp.array[wp.int32],
    attachment_body_point: wp.array[wp.vec3f],
    attachment_stiffness: wp.array[wp.float32],
    attachment_damping: wp.array[wp.float32],
    attachment_enabled: wp.array[wp.bool],
    particle_q: wp.array[wp.vec3f],
    particle_qd: wp.array[wp.vec3f],
    particle_flags: wp.array[wp.int32],
    newton_to_packed: wp.array[wp.int32],
    particle_world: wp.array[wp.int32],
    particle_inverse_weight: wp.array[wp.float32],
    model_bodies_wid: wp.array[wp.int32],
    body_com: wp.array[wp.vec3f],
    data_bodies_q_i: wp.array[wp.transformf],
    model_time_dt: wp.array[wp.float32],
    hard_dead_zone: wp.float32,
    hard_max_correction: wp.float32,
    # Outputs:
    row_world: wp.array[wp.int32],
    row_status: wp.array[wp.int32],
    row_particle: wp.array2d[wp.int32],
    row_coefficient: wp.array2d[wp.float32],
    row_body: wp.array[wp.int32],
    row_shape: wp.array[wp.int32],
    row_frame: wp.array[wp.mat33f],
    row_body_jacobian: wp.array[mat36f],
    row_gap: wp.array[wp.float32],
    row_bias: wp.array[wp.vec3f],
    row_friction: wp.array[wp.float32],
    row_compliance: wp.array[wp.float32],
    row_reaction: wp.array[wp.vec3f],
):
    """Load each particle-body attachment of the model into its bilateral particle row.

    The row velocity ``u = p - v_b - w_b x r`` is the velocity of the particle relative to the body
    anchor, in the world frame. A finite attachment of stiffness ``k`` and damping ``d`` is the implicit
    spring-damper ``u + C lambda + k e / (k dt + d) = 0`` of the begin-step offset ``e`` of the particle
    from the anchor, with the compliance ``C = 1 / (dt (k dt + d))``. A hard attachment corrects the part
    of each offset component beyond ``hard_dead_zone``, by at most ``hard_max_correction``, as the
    positional rows of a joint. Disabled attachments, and attachments without stiffness and damping,
    leave their row unused.
    """
    aid = wp.tid()
    row = row_offset + aid
    row_world[row] = -1
    row_status[row] = ParticleContactStatus.UNUSED
    for slot in range(4):
        row_particle[row, slot] = -1
        row_coefficient[row, slot] = 0.0
    row_shape[row] = -1
    row_body[row] = -1
    row_frame[row] = wp.identity(3, dtype=wp.float32)
    row_body_jacobian[row] = mat36f(0.0)
    row_gap[row] = 0.0
    row_bias[row] = wp.vec3f(0.0)
    row_friction[row] = PARTICLE_ROW_BILATERAL
    row_compliance[row] = 0.0
    row_reaction[row] = wp.vec3f(0.0)
    if not attachment_enabled[aid]:
        return
    stiffness = attachment_stiffness[aid]
    damping = attachment_damping[aid]
    hard = wp.isinf(stiffness) and stiffness > 0.0
    if not hard and stiffness <= 0.0 and damping <= 0.0:
        return

    source_particle = attachment_particle[aid]
    bid = attachment_body[aid]
    if (
        source_particle < 0
        or source_particle >= newton_to_packed.shape[0]
        or bid < 0
        or bid >= data_bodies_q_i.shape[0]
        or wp.isnan(stiffness)
        or stiffness < 0.0
        or not wp.isfinite(damping)
        or damping < 0.0
    ):
        row_status[row] = ParticleContactStatus.MALFORMED
        return
    pid = newton_to_packed[source_particle]
    if pid < 0:
        row_status[row] = ParticleContactStatus.MALFORMED
        return
    wid = particle_world[pid]
    row_world[row] = wid
    if model_bodies_wid[bid] != wid:
        row_status[row] = ParticleContactStatus.CROSS_WORLD
        return

    # The velocity of a prescribed particle enters through the bias, as for the contact features
    prescribed_velocity = wp.vec3f(0.0)
    if (particle_flags[source_particle] & _PARTICLE_FLAG_ACTIVE) != 0 and particle_inverse_weight[pid] <= 0.0:
        prescribed_velocity = particle_qd[source_particle]
    pose = data_bodies_q_i[bid]
    center_of_mass = wp.transform_get_translation(pose)
    lever = wp.quat_rotate(wp.transform_get_rotation(pose), attachment_body_point[aid] - body_com[bid])
    offset = particle_q[source_particle] - (center_of_mass + lever)

    dt = model_time_dt[wid]
    compliance = wp.float32(0.0)
    correction = wp.vec3f(0.0)
    if hard:
        for axis in range(3):
            correction[axis] = compute_structural_correction(offset[axis], hard_dead_zone, hard_max_correction)
    else:
        response = stiffness * dt + damping
        compliance = 1.0 / (dt * response)
        correction = (stiffness * dt / response) * offset
    bias = prescribed_velocity + correction / dt
    if not wp.isfinite(bias) or not wp.isfinite(lever) or not wp.isfinite(compliance) or not (dt > 0.0):
        row_status[row] = ParticleContactStatus.MALFORMED
        return

    # The anchor velocity is v_b + w_b x r = v_b - [r]x w_b, which the row subtracts
    body_jacobian = mat36f(0.0)
    lever_skew = wp.skew(lever)
    for axis in range(3):
        body_jacobian[axis, axis] = -1.0
        for col in range(3):
            body_jacobian[axis, 3 + col] = lever_skew[axis, col]
    row_particle[row, 0] = pid
    row_coefficient[row, 0] = 1.0
    row_body[row] = bid
    row_body_jacobian[row] = body_jacobian
    row_bias[row] = bias
    row_compliance[row] = compliance
    row_status[row] = ParticleContactStatus.ACTIVE


@wp.kernel
def _finish_particle_contacts(
    # Inputs:
    row_world: wp.array[wp.int32],
    row_particle: wp.array2d[wp.int32],
    row_coefficient: wp.array2d[wp.float32],
    row_body: wp.array[wp.int32],
    body_vector_index: wp.array[wp.int32],
    particle_inverse_weight: wp.array[wp.float32],
    # Outputs:
    row_status: wp.array[wp.int32],
    world_row_count: wp.array[wp.int32],
    body_incidence: wp.array2d[wp.int32],
    particle_incidence: wp.array2d[wp.int32],
    particle_weight_sum: wp.array2d[wp.float32],
    particle_unilateral_count: wp.array[wp.int32],
):
    """Retire the rows between prescribed endpoints and count the active rows touching each body and particle.

    The particle incidence counts every particle of a row, which receives its corrections. The sums
    of the absolute coefficients of each particle split its inverse weight between the rows of a
    Jacobi sweep, and the unilateral count of the dynamic particles with a significant coefficient
    enables their consensus weight.
    """
    row = wp.tid()
    if row_status[row] != ParticleContactStatus.ACTIVE:
        return
    bid = row_body[row]
    if not _contact_has_dynamic_endpoint(
        row_particle, row_coefficient, particle_inverse_weight, body_vector_index, row, bid
    ):
        row_status[row] = ParticleContactStatus.PRESCRIBED
        return
    wp.atomic_add(world_row_count, row_world[row], 1)
    if bid >= 0:
        wp.atomic_add(body_incidence, bid, 0, 1)
    for slot in range(4):
        pid = row_particle[row, slot]
        unique = pid >= 0
        for previous in range(slot):
            unique = unique and row_particle[row, previous] != pid
        if unique:
            wp.atomic_add(particle_incidence, pid, 0, 1)
        weight = wp.abs(row_coefficient[row, slot])
        if pid >= 0 and weight > PARTICLE_COEFFICIENT_TOLERANCE:
            wp.atomic_add(particle_weight_sum, pid, 0, weight)
            if particle_inverse_weight[pid] > 0.0:
                wp.atomic_add(particle_unilateral_count, pid, 1)
