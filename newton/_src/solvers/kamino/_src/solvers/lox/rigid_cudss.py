# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""cuDSS sparse direct solve of the multi-body blocks of LOX."""

from __future__ import annotations

import numpy as np
import warp as wp

from .deformable.cudss import _load_cudss_bindings

###
# Module interface
###

__all__ = ["RigidCuDSS"]

###
# Module configs
###

wp.set_module_options({"enable_backward": False})


###
# Kernels
###


@wp.kernel
def _gather_csr_values(
    # Inputs:
    block_values: wp.array[wp.float32],
    source: wp.array[wp.int32],
    # Outputs:
    csr_values: wp.array[wp.float32],
):
    """Copy each lower scalar entry of the block-sparse storage to its CSR position."""
    entry = wp.tid()
    csr_values[entry] = block_values[source[entry]]


###
# Interfaces
###


class RigidCuDSS:
    """cuDSS factorization of the multi-body blocks, from the block-sparse storage of :class:`.system.LOXSystem`.

    Each slot of ``values`` holds ``36`` row-major entries. Slot ``k`` sits at packed rows ``slot_rows[k]``
    and columns ``slot_cols[k]`` of the system; a diagonal slot has equal rows and columns and contributes
    its lower triangle, and every other slot lies below the diagonal. The scalar lower CSR pattern and the
    cuDSS analysis are fixed at construction; each factorization gathers the values and refactorizes.
    The factorization and the solves run on the current stream and capture into CUDA graphs with a
    stream-ordered memory pool; the analysis runs eagerly here.
    """

    def __init__(
        self,
        values: wp.array[wp.float32],
        dimension: int,
        slot_rows: np.ndarray,
        slot_cols: np.ndarray,
        device: wp.DeviceLike,
    ):
        self.device = wp.get_device(device)
        if not self.device.is_cuda:
            raise ValueError("rigid_linear_solver='cudss' requires a CUDA device.")
        self._nvmath, self._cudss, self._get_device_memory_resource = _load_cudss_bindings()
        self._handle = self._config = self._data = 0
        self._matrix = self._solution = self._right_hand_side = 0
        self._workspace_pool = None
        self._async_workspace_allocator = False
        self.values = values
        self.dimension = dimension

        slot_rows = np.asarray(slot_rows, dtype=np.int64)
        slot_cols = np.asarray(slot_cols, dtype=np.int64)
        local_row, local_col = np.divmod(np.arange(36, dtype=np.int64), 6)
        rows = (slot_rows[:, None] + local_row[None, :]).reshape(-1)
        cols = (slot_cols[:, None] + local_col[None, :]).reshape(-1)
        source = np.arange(36 * slot_rows.size, dtype=np.int64)
        lower = rows >= cols
        rows, cols, source = rows[lower], cols[lower], source[lower]
        order = np.lexsort((cols, rows))
        rows, cols, source = rows[order], cols[order], source[order]
        offsets = np.zeros(dimension + 1, dtype=np.int64)
        np.cumsum(np.bincount(rows, minlength=dimension), out=offsets[1:])

        def ints(array: np.ndarray) -> wp.array[wp.int32]:
            return wp.array(array.astype(np.int32), dtype=wp.int32, device=self.device)

        self._source = ints(source)
        self._csr_offsets = ints(offsets)
        self._csr_columns = ints(cols)
        # The analysis reads the pattern; unit diagonal values keep the matrix it sees positive definite
        self._csr_values = wp.array((rows == cols).astype(np.float32), dtype=wp.float32, device=self.device)
        self._solution_buffer = wp.zeros(dimension, dtype=wp.float32, device=self.device)
        self._create_descriptors()
        self._execute(self._cudss.Phase.ANALYSIS)

    def factorize_sparse(self) -> None:
        """Gather the current block values and refactorize."""
        wp.launch(
            _gather_csr_values,
            dim=self._source.shape[0],
            inputs=[self.values, self._source],
            outputs=[self._csr_values],
            device=self.device,
        )
        self._execute(self._cudss.Phase.FACTORIZATION)

    def solve(self, rhs: wp.array[wp.float32], output: wp.array[wp.float32]) -> None:
        """Solve the leading ``dimension`` packed entries of ``rhs`` into ``output``."""
        with wp.ScopedDevice(self.device):
            self._cudss.matrix_set_values(self._right_hand_side, rhs.ptr)
            self._cudss.matrix_set_values(self._solution, output.ptr)
        self._execute(self._cudss.Phase.SOLVE)

    def reset(self) -> None:
        """Keep the analysis; the next factorization reads fresh values."""

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def close(self) -> None:
        """Release the cuDSS descriptors owned by this solver."""
        cudss = getattr(self, "_cudss", None)
        if cudss is None:
            return
        with wp.ScopedDevice(self.device):
            for name in ("_right_hand_side", "_solution", "_matrix"):
                descriptor = getattr(self, name, 0)
                if descriptor:
                    cudss.matrix_destroy(descriptor)
                    setattr(self, name, 0)
            if self._data:
                cudss.data_destroy(self._handle, self._data)
                self._data = 0
            if self._config:
                cudss.config_destroy(self._config)
                self._config = 0
            if self._handle:
                cudss.destroy(self._handle)
                self._handle = 0
            self._workspace_pool = None

    ###
    # Internals
    ###

    def _create_descriptors(self) -> None:
        """Create the cuDSS handle, configuration, data, and matrix descriptors."""
        cudss = self._cudss
        value_type = self._nvmath.CudaDataType.CUDA_R_32F
        index_type = self._nvmath.CudaDataType.CUDA_R_32I
        dimension = self.dimension
        with wp.ScopedDevice(self.device):
            self._handle = cudss.create()
            if self.device.is_mempool_supported:
                self._workspace_pool = self._get_device_memory_resource(self.device.ordinal)
                self._async_workspace_allocator = cudss.set_async_workspace_allocator(
                    self._handle,
                    int(self._workspace_pool.handle),
                )
            self._config = cudss.config_create()
            self._data = cudss.data_create(self._handle)
            self._matrix = cudss.matrix_create_csr(
                dimension,
                dimension,
                self._csr_values.shape[0],
                self._csr_offsets.ptr,
                0,
                self._csr_columns.ptr,
                self._csr_values.ptr,
                index_type,
                index_type,
                value_type,
                cudss.MatrixType.SPD,
                cudss.MatrixViewType.LOWER,
                cudss.IndexBase.ZERO,
            )
            for name in ("_solution", "_right_hand_side"):
                setattr(
                    self,
                    name,
                    cudss.matrix_create_dn(
                        dimension,
                        1,
                        dimension,
                        self._solution_buffer.ptr,
                        value_type,
                        cudss.Layout.COL_MAJOR,
                    ),
                )

    def _execute(self, phase) -> None:
        """Execute one cuDSS phase on the current stream of the device."""
        if self.device.is_capturing:
            if phase == self._cudss.Phase.ANALYSIS:
                raise RuntimeError("LOX rigid cuDSS analysis cannot execute during CUDA graph capture.")
            if not self._async_workspace_allocator:
                raise RuntimeError("LOX rigid cuDSS factorization and solve capture require CUDA memory-pool support.")
        with wp.ScopedDevice(self.device):
            self._cudss.set_stream(self._handle, self.device.stream.cuda_stream or 0)
            self._cudss.execute(
                self._handle,
                phase,
                self._config,
                self._data,
                self._matrix,
                self._solution,
                self._right_hand_side,
            )
