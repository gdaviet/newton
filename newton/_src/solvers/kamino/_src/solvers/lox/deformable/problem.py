# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Deformable bodies of a LOX problem.

:class:`DeformableProblem` owns the smooth finite-element system of the particles of the
deformable bodies and their contact rows, the particle counterparts of the body system and
the unilateral rows of :class:`..problem.LOXProblem`. The LOX solver drives both through the
phases of each time step: the frozen linearization and the contacts at its beginning, the
consensus weights with the body weights, and the candidate solves and the proximal
updates of the splitting iterations.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import warp as wp

from ....core.materials import MaterialMixMode
from ..types import ParticleContactRows
from .contact import ColliderMeshTopology, DeformableContacts
from .contact_filter import surface_face_sides
from .contact_kernels import _activate_rechecked_rows, _predict_particle_positions
from .penetration import DeformablePenetrationLimiter
from .self_contact import DeformableSelfContacts
from .system import DeformableSystem

if TYPE_CHECKING:
    from .......sim import Contacts, Model, State
    from .....config import LOXSolverConfig, MaterialManagerConfig
    from ....core.data import DataKamino
    from ....core.model import ModelKamino
    from ....core.types import vec6f
    from ..types import LOXProblemData
    from .types import DeformableSystemData, DeformableTopology

###
# Module interface
###

__all__ = ["DeformableProblem"]

###
# Module configs
###

wp.set_module_options({"enable_backward": False})


###
# Interfaces
###


class DeformableProblem:
    """Own the smooth system and the contact and attachment rows of the particles of the deformable bodies.

    The rigid-soft contact rows are sized by the capacity of the Newton contacts of the first
    time step, see :meth:`ensure_contact_capacity`.

    Args:
        model: Newton model of the deformable bodies.
        kamino_model: Kamino model of the rigid bodies.
        kamino_data: Kamino data of the rigid bodies.
        config: LOX solver configuration.
        materials: Material mixing configuration of the contacts, or ``None`` for the defaults.
    """

    def __init__(
        self,
        model: Model,
        kamino_model: ModelKamino,
        kamino_data: DataKamino,
        config: LOXSolverConfig,
        materials: MaterialManagerConfig | None = None,
    ):
        self.model = model
        self.kamino_model = kamino_model
        self.kamino_data = kamino_data
        self.device = wp.get_device(model.device)
        self.num_worlds = kamino_model.info.num_worlds
        self.system = DeformableSystem(
            model,
            cr_iterations=config.deformable_cr_iterations,
            preconditioner=config.deformable_preconditioner,
            preconditioner_regularization=config.deformable_hessian_regularization,
            direct_max_particles=config.deformable_direct_max_particles,
            linear_solver=config.deformable_linear_solver,
            proximal_iterations=config.deformable_proximal_iterations,
            proximal_relaxation=config.deformable_proximal_relaxation,
            recycle_cr=config.deformable_recycle_cr,
            coarse_initial_guess=config.deformable_coarse_initial_guess,
            consensus_fraction=config.deformable_consensus_fraction,
            weight_beta=config.deformable_weight_beta or 0.0,
            weight_sigma=config.weight_sigma,
        )
        """Smooth finite-element system of the particles."""
        self.system.selective_consensus = config.selective_weights
        self.num_particles = self.system.particle_count
        """Number of packed particles."""
        self._friction_mix_mode = MaterialMixMode.AVERAGE
        self._restitution_mix_mode = MaterialMixMode.MIN
        if materials is not None:
            self._friction_mix_mode = MaterialMixMode.from_string(materials.friction_mix_mode)
            self._restitution_mix_mode = MaterialMixMode.from_string(materials.restitution_mix_mode)
        self._rigid_normal_cone_filtering = config.deformable_enable_rigid_contact_normal_cone_filtering
        # The collider meshes are gathered once on the host, outside any graph capture of the contact rows
        self._collider_topology = ColliderMeshTopology(model, include_shapes=self._rigid_normal_cone_filtering)
        # Cloth triangles are two-sided; the boundary triangles of the soft bodies face outwards
        self._face_side: wp.array[wp.float32] | None = None
        if model.tri_count > 0:
            sides = surface_face_sides(
                model.tri_indices.numpy(),
                model.tet_indices.numpy() if model.tet_count > 0 else None,
                model.particle_q.numpy(),
            )
            self._face_side = wp.array(sides, dtype=wp.float32, device=self.device)
        self.particle_unilateral_count = wp.zeros(self.num_particles, dtype=wp.int32, device=self.device)
        """Number of rows that couple each dynamic particle with a significant coefficient."""
        self.self_contacts: DeformableSelfContacts | None = None
        """Detector of the self-contact candidates of the deformable surfaces, with self-contacts or
        penetration-free contacts."""
        self._load_self_contacts = config.deformable_enable_self_contact
        self._recheck_contacts = config.deformable_contact_recheck_interval > 0
        self._candidate_rows: ParticleContactRows | None = None
        self._predicted_q: wp.array[wp.vec3f] | None = None
        if self._load_self_contacts and model.tri_count < 1:
            raise ValueError("LOX deformable self-contacts require a triangulated surface.")
        if model.tri_count > 0 and (
            config.deformable_enable_self_contact or config.deformable_enable_penetration_free_contact
        ):
            self.self_contacts = DeformableSelfContacts(
                model,
                margin=config.deformable_self_contact_margin,
                gap=config.deformable_self_contact_gap,
                vertex_buffer_size=config.deformable_self_contact_vertex_buffer_size,
                edge_buffer_size=config.deformable_self_contact_edge_buffer_size,
                topological_filter_threshold=config.deformable_self_contact_topological_filter_threshold,
                edge_parallel_epsilon=config.deformable_self_contact_edge_parallel_epsilon,
                stabilization_fraction=config.deformable_self_contact_stabilization,
                max_separation_velocity=config.deformable_self_contact_max_separation_velocity,
                normal_cone_filtering=config.deformable_enable_normal_cone_filtering,
                normal_cone_filtering_min_distance=config.deformable_normal_cone_filtering_min_distance,
                # The penetration-free fallback bound reads the smallest vertex distance of each triangle
                record_triangle_distances=config.deformable_enable_penetration_free_contact,
                face_side=self._face_side,
            )
        self.penetration_limiter: DeformablePenetrationLimiter | None = None
        """Step limiter of the penetration-free contacts, or ``None``."""
        if config.deformable_enable_penetration_free_contact and self.self_contacts is not None:
            # The limiter can truncate every dynamic particle, beyond the particles of the contact rows
            self.system.selective_consensus = False
            self.penetration_limiter = DeformablePenetrationLimiter(
                self.self_contacts,
                self.system.topology,
                self.system.data.inverse_weight,
                config.deformable_penetration_free_contact_relaxation,
                kamino_data.bodies.q_i,
            )
        self.contacts: DeformableContacts | None = None
        """Loader of the particle contact rows."""
        self._allocate_contacts(0)

    ###
    # Properties
    ###

    @property
    def topology(self) -> DeformableTopology:
        """Returns the packed particle layout."""
        return self.system.topology

    @property
    def system_data(self) -> DeformableSystemData:
        """Returns the arrays of the smooth system."""
        return self.system.data

    @property
    def contact_rows(self) -> ParticleContactRows:
        """Returns the particle contact rows."""
        return self.contacts.data

    @property
    def particle_world(self) -> wp.array[wp.int32]:
        """Returns the world of each packed particle."""
        return self.system.topology.packed_solve_world

    @property
    def preconditioner_status(self) -> wp.array[wp.int32] | None:
        """Returns the :class:`.types.DeformablePreconditionerStatus` of each world, or ``None`` without a
        factorized preconditioner."""
        return getattr(self.system.preconditioner, "world_status", None)

    ###
    # Public API
    ###

    def ensure_contact_capacity(self, contacts: Contacts | None) -> bool:
        """Size the rigid-soft contact rows for the soft contact capacity of the Newton contacts.

        Returns:
            Whether the rows were reallocated, which invalidates the projection schedule.
        """
        rigid_capacity = contacts.soft_contact_max if contacts is not None else 0
        if rigid_capacity == self.contact_rows.rigid_capacity:
            return False
        if self.device.is_cuda and self.device.is_capturing and not self.device.is_mempool_enabled:
            raise RuntimeError(
                "LOX particle contact rows cannot be allocated during CUDA graph capture without a stream-ordered "
                "memory pool. Enable the Warp memory pool or run one step before the capture."
            )
        self._allocate_contacts(rigid_capacity)
        if self.penetration_limiter is not None:
            self.penetration_limiter.set_rigid_capacity(rigid_capacity)
        return True

    def begin_time_step(self, state: State, time_step: wp.array[wp.float32]) -> None:
        """Assemble the frozen smooth system of the time step at the begin-step particle state, and detect
        the self-contact candidates."""
        self.system.assemble(state, time_step, finalize_consensus=False)
        if self.self_contacts is not None:
            self.self_contacts.detect(state.particle_q)
        if self.penetration_limiter is not None:
            self.penetration_limiter.begin_time_step(state.particle_q, state.particle_qd, time_step)

    def load_contacts(
        self,
        contacts: Contacts | None,
        state: State,
        time_step: wp.array[wp.float32],
        stabilization_fraction: float,
        dead_zone: float,
        problem_data: LOXProblemData,
        body_vector_index: wp.array[wp.int32],
        attachment_dead_zone: float = 0.0,
        attachment_max_correction: float = float("inf"),
    ) -> None:
        """Load the particle contact and attachment rows of the time step and count their incidences.

        Args:
            contacts: Newton contacts of the time step, or ``None``.
            state: Begin-step Newton state.
            time_step: Time step of each world [s].
            stabilization_fraction: Fraction of the rigid-soft contact penetration corrected in one step.
            dead_zone: Symmetric contact distance dead zone of the stabilization [m].
            problem_data: Rows and body data of the LOX problem, whose body incidence the rows extend.
            body_vector_index: First entry of each body in the packed body system vectors, or ``-1``.
            attachment_dead_zone: Offset component of a hard attachment left uncorrected [m].
            attachment_max_correction: Largest offset component of a hard attachment corrected in one step [m].
        """
        full_inverse_weight = self.system.data.full_inverse_weight
        self._loaded = (contacts, state.particle_q, state.particle_qd, time_step, stabilization_fraction, dead_zone)
        if self._recheck_contacts:
            # The conditional splitting loop cannot allocate, so the candidate rows of the reruns are sized here
            rows = self.contact_rows
            if (
                self._candidate_rows is None
                or self._candidate_rows.capacity != rows.rigid_capacity + rows.self_capacity
            ):
                self._candidate_rows = ParticleContactRows(
                    rows.rigid_capacity, rows.self_capacity, self.num_worlds, self.device
                )
            if self._predicted_q is None or self._predicted_q.shape != state.particle_q.shape:
                self._predicted_q = wp.empty_like(state.particle_q)
        if self.penetration_limiter is not None:
            self.penetration_limiter.bind_rigid_contacts(contacts)
        self.contacts.load(
            contacts,
            state.particle_q,
            state.particle_qd,
            full_inverse_weight,
            body_vector_index,
            time_step,
            stabilization_fraction,
            dead_zone,
        )
        if self._load_self_contacts:
            topology = self.system.topology
            self.self_contacts.load(
                self.contact_rows,
                state.particle_q,
                state.particle_qd,
                topology.newton_to_packed,
                topology.packed_solve_world,
                full_inverse_weight,
                time_step,
                dead_zone,
                record_rejected=self._recheck_contacts,
            )
        self.contacts.load_attachments(
            state.particle_q,
            state.particle_qd,
            full_inverse_weight,
            time_step,
            attachment_dead_zone,
            attachment_max_correction,
        )
        self.contacts.finish(problem_data, body_vector_index, full_inverse_weight, self.particle_unilateral_count)

    def recheck_contacts(
        self,
        projected_velocity: wp.array[wp.vec3f],
        world_active: wp.array[wp.bool],
        problem_data: LOXProblemData,
        body_vector_index: wp.array[wp.int32],
        momentum_trial: wp.array[wp.vec3f] | None,
        momentum_previous: wp.array[wp.vec3f] | None,
        activated: wp.array[wp.int32],
    ) -> None:
        """Rerun the normal cone tests of the contact candidates at the positions that the projected velocities
        predict at the end of the step, and activate the rows that pass them.

        The activated rows keep the begin-step gap and bias, start from a zero reaction, and add to the
        incidence counts; ``activated`` is set when any row activates.
        """
        contacts, particle_q, particle_qd, time_step, stabilization_fraction, dead_zone = self._loaded
        rows = self.contact_rows
        candidate_capacity = rows.rigid_capacity + rows.self_capacity
        if candidate_capacity == 0:
            return
        candidates = self._candidate_rows
        topology = self.system.topology
        wp.launch(
            _predict_particle_positions,
            dim=particle_q.shape[0],
            inputs=[
                particle_q,
                particle_qd,
                topology.newton_to_packed,
                topology.packed_solve_world,
                projected_velocity,
                time_step,
            ],
            outputs=[self._predicted_q],
            device=self.device,
        )
        full_inverse_weight = self.system.data.full_inverse_weight
        self.contacts.load(
            contacts,
            particle_q,
            particle_qd,
            full_inverse_weight,
            body_vector_index,
            time_step,
            stabilization_fraction,
            dead_zone,
            filter_q=self._predicted_q,
            rows=candidates,
        )
        if self._load_self_contacts:
            self.self_contacts.load(
                candidates,
                particle_q,
                particle_qd,
                topology.newton_to_packed,
                topology.packed_solve_world,
                full_inverse_weight,
                time_step,
                dead_zone,
                filter_q=self._predicted_q,
            )
        wp.launch(
            _activate_rechecked_rows,
            dim=candidate_capacity,
            inputs=[
                candidates.status,
                candidates.world,
                candidates.particle,
                candidates.coefficient,
                candidates.body,
                candidates.shape,
                candidates.frame,
                candidates.body_jacobian,
                candidates.gap,
                candidates.bias,
                candidates.friction,
                world_active,
                body_vector_index,
                full_inverse_weight,
            ],
            outputs=[
                rows.status,
                rows.world,
                rows.particle,
                rows.coefficient,
                rows.body,
                rows.shape,
                rows.frame,
                rows.body_jacobian,
                rows.gap,
                rows.bias,
                rows.friction,
                rows.reaction,
                rows.world_count,
                problem_data.body_incidence,
                problem_data.particle_incidence,
                problem_data.particle_weight_sum,
                momentum_trial,
                momentum_previous,
                activated,
            ],
            device=self.device,
        )

    def build_consensus_weights(self) -> None:
        """Select the consensus weights of the particles touched by contact rows and factorize the candidate
        matrix ``A + alpha W``."""
        self.system.set_unilateral_incidence(self.particle_unilateral_count)

    def solve_candidate(
        self,
        consensus_center: wp.array[wp.vec3f],
        world_active: wp.array[wp.bool],
        use_cudss: bool | None = None,
    ) -> None:
        """Solve the smooth system for the candidate particle velocities of one iteration."""
        self.system.solve_candidate(consensus_center, world_active=world_active, use_cudss=use_cudss)

    def update_proximal(self, time_step: wp.array[wp.float32]) -> None:
        """Update the nonlinear element corrections of the next candidate solve."""
        self.system.update_proximal(time_step)

    def limit_penetration(
        self,
        projected_velocity: wp.array[wp.vec3f],
        world_active: wp.array[wp.bool],
        time_step: wp.array[wp.float32],
        projected_twist: wp.array[vec6f],
        global_twist: wp.array[vec6f],
        projected_twist_fraction: float,
    ) -> None:
        """Truncate the projected particle velocities within the penetration-free step bounds, if enabled.

        The accepted body twist, which blends the projected and smooth twists with the projected
        twist fraction, moves the rigid side of the rigid-soft bounds.
        """
        if self.penetration_limiter is not None:
            self.penetration_limiter.truncate(
                projected_velocity, world_active, time_step, projected_twist, global_twist, projected_twist_fraction
            )

    ###
    # Internals
    ###

    def _allocate_contacts(self, rigid_capacity: int) -> None:
        self_capacity = self.self_contacts.capacity if self._load_self_contacts else 0
        rows = ParticleContactRows(
            rigid_capacity,
            self_capacity,
            self.num_worlds,
            self.device,
            attachment_capacity=int(self.model.attachment_particle_body_count),
        )
        self.contacts = DeformableContacts(
            self.model,
            self.kamino_model,
            self.kamino_data,
            rows,
            self.system.topology.newton_to_packed,
            self.system.topology.packed_solve_world,
            friction_mix_mode=self._friction_mix_mode,
            restitution_mix_mode=self._restitution_mix_mode,
            rigid_normal_cone_filtering=self._rigid_normal_cone_filtering,
            collider_topology=self._collider_topology,
            face_side=self._face_side,
        )
