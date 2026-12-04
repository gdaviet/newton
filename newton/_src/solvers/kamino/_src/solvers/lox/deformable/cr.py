# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Fixed-count preconditioned conjugate residual (CR) solve of the LOX deformable system.

The recurrence follows https://en.wikipedia.org/wiki/Conjugate_residual_method with
``z = M r`` and ``y = M A p``, and runs independently on each structural component: every
inner product is reduced per component, and a component whose residual vanishes keeps its
iterate. The reductions are deterministic: each tile of a component is summed in a fixed
order, then the tile sums of each component are added in tile order.

All buffers are preallocated and every step is a kernel launch or an array copy, so a solve
may be captured in a CUDA graph.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import warp as wp
from warp.optim.linear import LinearOperator

###
# Module interface
###

__all__ = ["DeformableCR"]

###
# Module configs
###

wp.set_module_options({"enable_backward": False})


###
# Constants
###


_TILE_SIZE = 256
"""Entries summed by one tile of a component reduction on CUDA devices."""

_RESIDUAL_FLOOR_SQ = float(np.finfo(np.float32).eps ** (9.0 / 2.0))
"""Squared residual norm at or below which a component stops updating."""


###
# Kernels
###


@wp.func
def _ratio_if_active(
    numerator: wp.float32, denominator: wp.float32, residual_norm_sq: wp.float32, floor_sq: wp.float32
) -> wp.float32:
    """Return ``numerator / denominator`` while the component iterates, and zero otherwise."""
    if residual_norm_sq > floor_sq and denominator > 0.0:
        return numerator / denominator
    return 0.0


@wp.kernel
def _sum_component_tiles(
    # Inputs:
    tile_offsets: wp.array[wp.int32],
    tile_sums: wp.array[wp.vec2f],
    # Outputs:
    first: wp.array[wp.float32],
    second: wp.array[wp.float32],
):
    """Add the tile sums of each component in tile order and write its two inner products."""
    component = wp.tid()
    total = wp.vec2f(0.0)
    for tile in range(tile_offsets[component], tile_offsets[component + 1]):
        total += tile_sums[tile]
    first[component] = total[0]
    second[component] = total[1]


@wp.kernel
def _update_solution(
    # Inputs:
    entry_component: wp.array[wp.int32],
    residual_norm_sq: wp.array[wp.float32],
    z_az_old: wp.array[wp.float32],
    y_ap: wp.array[wp.float32],
    p: wp.array[wp.vec3],
    ap: wp.array[wp.vec3],
    y: wp.array[wp.vec3],
    floor_sq: wp.float32,
    # Outputs:
    x: wp.array[wp.vec3],
    r: wp.array[wp.vec3],
    z: wp.array[wp.vec3],
):
    """Advance the iterate, residual, and preconditioned residual along ``p``."""
    i = wp.tid()
    c = entry_component[i]
    alpha = _ratio_if_active(z_az_old[c], y_ap[c], residual_norm_sq[c], floor_sq)
    x[i] = x[i] + alpha * p[i]
    r[i] = r[i] - alpha * ap[i]
    z[i] = z[i] - alpha * y[i]


@wp.kernel
def _update_direction(
    # Inputs:
    entry_component: wp.array[wp.int32],
    residual_norm_sq: wp.array[wp.float32],
    z_az_old: wp.array[wp.float32],
    z_az_new: wp.array[wp.float32],
    z: wp.array[wp.vec3],
    az: wp.array[wp.vec3],
    floor_sq: wp.float32,
    # Outputs:
    p: wp.array[wp.vec3],
    ap: wp.array[wp.vec3],
):
    """Make the next search direction ``A``-conjugate to the previous ones."""
    i = wp.tid()
    c = entry_component[i]
    beta = _ratio_if_active(z_az_new[c], z_az_old[c], residual_norm_sq[c], floor_sq)
    p[i] = z[i] + beta * p[i]
    ap[i] = az[i] + beta * ap[i]


def _create_tile_dot_kernel(tile_size: int):
    """Create the kernel that sums two inner products over each tile of each component."""

    @wp.kernel(module="unique")
    def _dot_component_tiles(
        # Inputs:
        tile_component: wp.array[wp.int32],
        tile_start: wp.array[wp.int32],
        component_entry_offsets: wp.array[wp.int32],
        a0: wp.array[wp.vec3],
        b0: wp.array[wp.vec3],
        a1: wp.array[wp.vec3],
        b1: wp.array[wp.vec3],
        single_tile: wp.bool,
        # Outputs:
        tile_sums: wp.array[wp.vec2f],
        first: wp.array[wp.float32],
        second: wp.array[wp.float32],
    ):
        tile, lane = wp.tid()
        i = tile_start[tile] + lane
        v0 = wp.float32(0.0)
        v1 = wp.float32(0.0)
        if i < component_entry_offsets[tile_component[tile] + 1]:
            v0 = wp.dot(a0[i], b0[i])
            v1 = wp.dot(a1[i], b1[i])
        s0 = wp.tile_sum(wp.tile(v0))
        s1 = wp.tile_sum(wp.tile(v1))
        if lane == 0:
            if single_tile:
                # The tile is the whole component
                component = tile_component[tile]
                first[component] = s0[0]
                second[component] = s1[0]
            else:
                tile_sums[tile] = wp.vec2f(s0[0], s1[0])

    return _dot_component_tiles


###
# Interfaces
###


class DeformableCR:
    """Fixed-count preconditioned conjugate residual solve, batched over structural components.

    Each call runs ``iterations`` CR iterations on ``A x = b`` from the current ``x``,
    independently on each component. The residual ``b - A x`` of the final iterate is
    left in :attr:`residual`.

    Args:
        A: Square operator on ``vec3`` arrays of the packed particles.
        b: Right-hand side.
        x: Initial guess, overwritten with the solution.
        iterations: Number of CR iterations per solve.
        component_dof_offsets: First scalar degree of freedom of each component, followed by
            the total; the components partition the packed particles contiguously.
        entry_component: Component of each packed particle.
        initial_projection: Optional ``f(x, r)`` called once the initial residual ``r = b - A x``
            is built and before the recurrence starts; it may update ``x`` and ``r`` consistently.
    """

    def __init__(
        self,
        A: LinearOperator,
        b: wp.array[wp.vec3],
        x: wp.array[wp.vec3],
        iterations: int,
        component_dof_offsets: np.ndarray,
        entry_component: wp.array[wp.int32],
        initial_projection: Callable[[wp.array, wp.array], None] | None = None,
    ):
        self._A = A
        self._b = b
        self._x = x
        self._iterations = iterations
        self._entry_component = entry_component
        self._initial_projection = initial_projection
        self._device = x.device

        device = self._device
        n = x.shape[0]
        entry_offsets = np.asarray(component_dof_offsets, dtype=np.int64) // 3
        component_count = len(entry_offsets) - 1
        if entry_offsets[-1] != n:
            raise ValueError(f"LOX deformable CR components cover {entry_offsets[-1]} particles, expected {n}.")

        # One tile per TILE_SIZE entries of each component; one entry per tile on the CPU.
        tile_size = _TILE_SIZE if device.is_cuda else 1
        lengths = np.diff(entry_offsets)
        tiles_per_component = (lengths + tile_size - 1) // tile_size
        tile_offsets = np.concatenate(([0], np.cumsum(tiles_per_component)))
        tile_component = np.repeat(np.arange(component_count), tiles_per_component)
        tile_start = entry_offsets[tile_component] + tile_size * (
            np.arange(tile_offsets[-1]) - tile_offsets[tile_component]
        )
        self._tile_size = tile_size
        self._tile_count = int(tile_offsets[-1])
        self._single_tile = bool(np.all(tiles_per_component == 1))
        self._component_count = component_count
        self._tile_offsets = wp.array(tile_offsets, dtype=wp.int32, device=device)
        self._tile_component = wp.array(tile_component, dtype=wp.int32, device=device)
        self._tile_start = wp.array(tile_start, dtype=wp.int32, device=device)
        self._component_entry_offsets = wp.array(entry_offsets, dtype=wp.int32, device=device)
        self._tile_dot = _create_tile_dot_kernel(tile_size)

        self.residual = wp.zeros(n, dtype=wp.vec3, device=device)
        """Residual ``b - A x`` of the final iterate."""
        self._z = wp.zeros_like(self.residual)
        self._az = wp.zeros_like(self.residual)
        self._p = wp.zeros_like(self.residual)
        self._ap = wp.zeros_like(self.residual)
        self._y = wp.zeros_like(self.residual)
        self._tile_sums = wp.zeros(max(self._tile_count, 1), dtype=wp.vec2f, device=device)
        self._residual_norm_sq = wp.zeros(max(component_count, 1), dtype=wp.float32, device=device)
        self._z_az_new = wp.zeros_like(self._residual_norm_sq)
        self._z_az_old = wp.zeros_like(self._residual_norm_sq)
        self._y_ap = wp.zeros_like(self._residual_norm_sq)
        self._unused_product = wp.zeros_like(self._residual_norm_sq)

    def solve(self, M: LinearOperator) -> None:
        """Run the fixed-count CR iterations with preconditioner ``M``."""
        A, b, x = self._A, self._b, self._x
        r, z, az, p, ap, y = self.residual, self._z, self._az, self._p, self._ap, self._y
        # The products of consecutive iterations alternate between two buffers
        z_az_old, z_az_new = self._z_az_old, self._z_az_new

        A.matvec(x, b, r, -1.0, 1.0)
        if self._initial_projection is not None:
            self._initial_projection(x, r)
        z.zero_()
        y.zero_()
        M.matvec(r, z, z, 1.0, 0.0)
        A.matvec(z, az, az, 1.0, 0.0)
        self._dot(r, r, z, az, self._residual_norm_sq, z_az_new)
        p.assign(z)
        ap.assign(az)

        for iteration in range(self._iterations):
            z_az_old, z_az_new = z_az_new, z_az_old
            M.matvec(ap, y, y, 1.0, 0.0)
            # The first product only fills the shared two-product reduction.
            self._dot(ap, y, ap, y, self._unused_product, self._y_ap)
            wp.launch(
                _update_solution,
                dim=x.shape[0],
                inputs=[
                    self._entry_component,
                    self._residual_norm_sq,
                    z_az_old,
                    self._y_ap,
                    p,
                    ap,
                    y,
                    _RESIDUAL_FLOOR_SQ,
                ],
                outputs=[x, r, z],
                device=self._device,
            )
            if iteration + 1 < self._iterations:
                A.matvec(z, az, az, 1.0, 0.0)
                self._dot(r, r, z, az, self._residual_norm_sq, z_az_new)
                wp.launch(
                    _update_direction,
                    dim=x.shape[0],
                    inputs=[
                        self._entry_component,
                        self._residual_norm_sq,
                        z_az_old,
                        z_az_new,
                        z,
                        az,
                        _RESIDUAL_FLOOR_SQ,
                    ],
                    outputs=[p, ap],
                    device=self._device,
                )

    def _dot(
        self,
        a0: wp.array[wp.vec3],
        b0: wp.array[wp.vec3],
        a1: wp.array[wp.vec3],
        b1: wp.array[wp.vec3],
        first: wp.array[wp.float32],
        second: wp.array[wp.float32],
    ) -> None:
        """Write ``a0 . b0`` and ``a1 . b1`` of each component to ``first`` and ``second``."""
        if self._component_count == 0:
            return
        if self._tile_count > 0:
            wp.launch_tiled(
                self._tile_dot,
                dim=[self._tile_count],
                inputs=[
                    self._tile_component,
                    self._tile_start,
                    self._component_entry_offsets,
                    a0,
                    b0,
                    a1,
                    b1,
                    self._single_tile,
                ],
                outputs=[self._tile_sums, first, second],
                block_dim=self._tile_size,
                device=self._device,
            )
        if self._single_tile:
            return
        wp.launch(
            _sum_component_tiles,
            dim=self._component_count,
            inputs=[self._tile_offsets, self._tile_sums],
            outputs=[first, second],
            device=self._device,
        )
