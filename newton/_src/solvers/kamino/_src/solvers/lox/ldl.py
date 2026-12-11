# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Level-scheduled block-sparse LDL^T of the multi-body blocks of LOX, and the choice between it and the
RCM-ordered tile LLT."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import warp as wp

from ...linalg import DenseLinearOperatorData, LDLBlockSparseSolver
from ...linalg.factorize.ldl_sparse import _make_solve_kernel, _symbolic

###
# Module interface
###

__all__ = [
    "LDLLevelSolver",
    "RigidFactorStatistics",
    "rigid_factor_statistics",
]

###
# Module configs
###

_LDL_TILES_PER_LEVEL = 6.0
"""Nonzero LLT tiles of the factor per LDL elimination level above which the LDL factorizes and solves faster.

Each LDL level costs a fixed number of launches per step and each nonzero LLT tile a fixed amount of sequential
tile work. Measured steps put the crossover between 4.3 tiles per level, where the LLT runs 1.4x faster, and
7.1, where the LDL runs 1.8x faster.
"""

_MAX_ESTIMATED_TILES = 4096
"""Tile rows of a block above which the LLT tile count is not estimated, and the LDL factorizes the block."""


###
# Selection
###


@dataclass(frozen=True)
class RigidFactorStatistics:
    """Structural statistics of the factorization of one multi-body block."""

    levels: int
    """Elimination levels of the RCM-ordered block LDL, which bound its sequential launches."""
    llt_tiles: int
    """Nonzero lower tiles of the RCM-ordered tile LLT after fill, or ``-1`` above the estimate limit."""

    @property
    def prefers_ldl(self) -> bool:
        """Whether the LDL factorizes and solves the block faster than the tile LLT."""
        return self.llt_tiles < 0 or self.llt_tiles > _LDL_TILES_PER_LEVEL * self.levels


def rigid_factor_statistics(body_count: int, edges: Sequence[tuple[int, int]], tile_size: int) -> RigidFactorStatistics:
    """Return the structural statistics of a block of ``body_count`` bodies with local body ``edges``.

    Both factorizations take the block Reverse Cuthill-McKee order of the body graph. The LLT count is the
    symbolic tile Cholesky fill of the block pattern in that order, with ``tile_size`` scalar rows per tile.
    """
    groups = [tuple(range(6 * body, 6 * body + 6)) for body in range(body_count)]
    _, columns = _symbolic(groups, [(int(a), int(b)) for a, b in edges], "rcm")
    level = np.zeros(body_count, dtype=np.int64)
    for pivot, column in enumerate(columns):
        if column:
            level[column] = np.maximum(level[column], level[pivot] + 1)
    levels = int(level.max(initial=0)) + 1

    tile_count = (6 * body_count + tile_size - 1) // tile_size
    if tile_count > _MAX_ESTIMATED_TILES:
        return RigidFactorStatistics(levels, -1)
    pattern = np.eye(tile_count, dtype=bool)
    for pivot, column in enumerate(columns):
        first_col, last_col = 6 * pivot // tile_size, (6 * pivot + 5) // tile_size
        for row_block in (pivot, *column):
            first_row, last_row = 6 * row_block // tile_size, (6 * row_block + 5) // tile_size
            pattern[first_row : last_row + 1, first_col : last_col + 1] = True
    pattern |= pattern.T
    for pivot in range(tile_count):
        below = np.flatnonzero(pattern[pivot + 1 :, pivot]) + pivot + 1
        if below.size > 1:
            pattern[np.ix_(below, below)] = True
    return RigidFactorStatistics(levels, int(np.count_nonzero(np.tril(pattern))))


###
# Interfaces
###


class LDLLevelSolver(LDLBlockSparseSolver):
    """RCM-ordered block-sparse LDL^T of the multi-body blocks, with level-scheduled triangular solves.

    Each body is one six-row pivot group and each body edge one off-diagonal block. The triangular
    solves run one launch per elimination level for every batch size, which keeps large components
    parallel within their levels. :class:`.system.LOXSystem` assembles directly into :attr:`values`,
    whose slots :meth:`entry_offsets` locates.
    """

    def __init__(
        self,
        operator: DenseLinearOperatorData,
        block_body_counts: Sequence[int],
        block_edges: Sequence[Sequence[tuple[int, int]]],
        device: wp.DeviceLike,
    ):
        super().__init__(
            operator=operator,
            block_rows=[[list(range(6 * body, 6 * body + 6)) for body in range(count)] for count in block_body_counts],
            block_edges=block_edges,
            ordering="rcm",
            dtype=wp.float32,
            device=device,
        )

    def factorize_sparse(self) -> None:
        """Factorize the blocks that the assembly wrote into :attr:`values`."""
        self.factorize_values()

    def solve_triangular(
        self,
        b: wp.array,
        x: wp.array,
        *,
        forward: bool,
        offsets: wp.array[wp.int32],
        strides: wp.array[wp.int32],
        columns: wp.array[wp.int32],
        max_columns: int,
        active_dim: wp.array[wp.int32] | None = None,
    ) -> None:
        """Solve with unit-lower L or L^T, one launch per elimination level."""
        self._check_has_factorization()
        starts, neighbors, slots = (
            (self._row_ptr, self._col_idx, self._row_slots)
            if forward
            else (self._col_ptr, self._row_idx, self._col_slots)
        )
        for offset, count in self._levels if forward else reversed(self._levels):
            wp.launch(
                _make_solve_kernel(forward, False, b.ndim == 2),
                dim=(int(count), max_columns),
                inputs=[
                    self._pivots,
                    int(offset),
                    self._world_ptr,
                    self.worlds,
                    self.rows,
                    starts,
                    neighbors,
                    slots,
                    self.factors,
                    self.operator.info.dim if active_dim is None else active_dim,
                    offsets,
                    strides,
                    columns,
                    b,
                    x,
                ],
                device=self.device,
            )
