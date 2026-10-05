# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Example Box Pyramid

Builds pyramids of box-shaped cubes with a wrecking ball on a ramp
to stress-test narrow-phase contact generation.

Success criteria:
- Box pyramids and a large sphere on a ramp appear; pyramid count and height match the selected
  options.
- The sphere rolls down the ramp and knocks boxes from the stacks.
- Boxes respond through contact without explosive motion.

Runs:
- `python -m newton.examples pyramid`
- `python -m newton.examples pyramid --broad-phase nxn`
- `python -m newton.examples pyramid --broad-phase sap --num-pyramids 5 --pyramid-size 40`
- `python -m newton.examples pyramid --broad-phase explicit --num-pyramids 40 --pyramid-size 5`
- `python -m newton.examples pyramid --solver kamino`
- `python -m newton.examples pyramid --solver style3d`
- `python -m newton.examples pyramid --solver lox --num-pyramids 1 --pyramid-size 5`
"""

import logging

import numpy as np
import warp as wp

import newton
import newton.examples

logger = logging.getLogger(__name__)

DEFAULT_NUM_PYRAMIDS = 20
DEFAULT_PYRAMID_SIZE = 20
CUBE_HALF = 0.4
CUBE_SPACING = 2.1 * CUBE_HALF
PYRAMID_SPACING = 2.0 * CUBE_SPACING
Y_STACK = 15.0

WRECKING_BALL_RADIUS = 2.0
WRECKING_BALL_DENSITY_MULT = 100.0
RAMP_LENGTH = 20.0
RAMP_WIDTH = 5.0
RAMP_THICKNESS = 0.5

XPBD_ITERATIONS = 2
XPBD_CONTACT_RELAXATION = 0.8

SUBSTEPS = {
    "xpbd": 10,
    "kamino": 40,
    "lox": 10,
    "style3d": 2,
}


def add_pyramid(
    builder: newton.ModelBuilder,
    pyramid_size: int,
    *,
    xform: wp.transformf | None = None,
    cube_half: float = CUBE_HALF,
    cube_spacing: float | None = None,
    color: wp.vec3f | None = None,
    shape_cfg: newton.ModelBuilder.ShapeConfig | None = None,
) -> tuple[list[int], list[int]]:
    """Add one pyramid of dynamic cubes.

    Args:
        builder: Model builder that receives the cube bodies and shapes.
        pyramid_size: Number of rows in the pyramid base.
        xform: World transform of the pyramid's bottom-center frame.
        cube_half: Cube half-extent [m].
        cube_spacing: Center spacing between adjacent cubes [m]. Defaults to
            ``2.1 * cube_half``.
        color: Optional display color shared by the cubes.
        shape_cfg: Optional physical properties shared by the cubes.

    Returns:
        A pair containing all cube body indices and the top-row body indices.
    """
    if xform is None:
        xform = wp.transform_identity()
    if cube_spacing is None:
        cube_spacing = 2.1 * cube_half

    body_indices = []
    top_body_indices = []
    for level in range(pyramid_size):
        num_cubes_in_row = pyramid_size - level
        row_width = (num_cubes_in_row - 1) * cube_spacing
        for i in range(num_cubes_in_row):
            local_xform = wp.transform(
                p=wp.vec3(-row_width / 2 + i * cube_spacing, 0.0, level * cube_spacing + cube_half),
                q=wp.quat_identity(),
            )
            body = builder.add_body(xform=wp.transform_multiply(xform, local_xform))
            builder.add_shape_box(
                body,
                hx=cube_half,
                hy=cube_half,
                hz=cube_half,
                color=color,
                cfg=shape_cfg,
            )
            body_indices.append(body)
            if level == pyramid_size - 1:
                top_body_indices.append(body)

    return body_indices, top_body_indices


class Example:
    def __init__(self, viewer, args):
        self.viewer = viewer
        self.test_mode = args.test
        self.world_count = args.world_count
        self.solver_type = args.solver

        self.fps = 100
        self.frame_dt = 1.0 / self.fps
        self.sim_time = 0.0
        # Resolve the heavy-ball impact before deep ground penetration develops.
        self.sim_substeps = SUBSTEPS[self.solver_type]
        self.sim_dt = self.frame_dt / self.sim_substeps

        num_pyramids = args.num_pyramids
        if num_pyramids is None:
            num_pyramids = 1 if self.solver_type in ("kamino", "lox") else DEFAULT_NUM_PYRAMIDS
        pyramid_size = args.pyramid_size
        if pyramid_size is None:
            pyramid_size = DEFAULT_PYRAMID_SIZE
        self.pyramid_size = pyramid_size

        builder = newton.ModelBuilder()
        if self.solver_type == "style3d":
            builder.default_shape_cfg.ke = 2.0e8
        if self.solver_type in ("kamino", "lox"):
            newton.solvers.SolverKamino.register_custom_attributes(builder)
        builder.add_shape_plane(xform=wp.transform_identity(), width=0.0, length=0.0)

        box_body_indices = []
        top_body_indices = []
        pyramid_height = pyramid_size * CUBE_SPACING

        for pyramid in range(num_pyramids):
            y_offset = pyramid * PYRAMID_SPACING
            pyramid_bodies, pyramid_top_bodies = add_pyramid(
                builder,
                pyramid_size,
                xform=wp.transform(p=wp.vec3(0.0, Y_STACK - y_offset, 0.0), q=wp.quat_identity()),
            )
            box_body_indices.extend(pyramid_bodies)
            top_body_indices.extend(pyramid_top_bodies)

        self.box_count = len(box_body_indices)
        self.top_body_indices = top_body_indices
        logger.info("Built %d pyramids x %d rows = %d boxes", num_pyramids, pyramid_size, self.box_count)

        if not self.test_mode:
            # Wrecking ball
            ramp_height = 8.4
            ramp_angle = float(np.arctan2(ramp_height, RAMP_LENGTH))
            ball_x = 0.0
            ball_y = Y_STACK + RAMP_LENGTH * 0.9
            ball_z = ramp_height + WRECKING_BALL_RADIUS + 0.1

            body_ball = builder.add_body(
                xform=wp.transform(p=wp.vec3(ball_x, ball_y, ball_z), q=wp.quat_identity()),
            )
            ball_cfg = newton.ModelBuilder.ShapeConfig()
            ball_cfg.density = builder.default_shape_cfg.density * WRECKING_BALL_DENSITY_MULT
            if self.solver_type == "style3d":
                ball_cfg.ke = 1e10
            builder.add_shape_sphere(body_ball, radius=WRECKING_BALL_RADIUS, cfg=ball_cfg)

            # Ramp (static)
            ramp_quat = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), float(ramp_angle))
            builder.add_shape_box(
                body=-1,
                xform=wp.transform(
                    p=wp.vec3(ball_x, Y_STACK + RAMP_LENGTH / 2, ramp_height / 2),
                    q=ramp_quat,
                ),
                hx=RAMP_WIDTH / 2,
                hy=RAMP_LENGTH / 2,
                hz=RAMP_THICKNESS / 2,
            )

        if self.world_count > 1:
            main_builder = newton.ModelBuilder()
            main_builder.replicate(builder, copy_count=self.world_count)
            self.model = main_builder.finalize()
        else:
            self.model = builder.finalize()

        if self.solver_type == "kamino":
            solver_config = newton.solvers.SolverKamino.Config.from_model(
                self.model,
                dynamics_solver="scc",
                sparse_dynamics=True,
                sparse_jacobian=True,
            )
            solver_config.integrator = "moreau"
            # Resolve coupled ball/ground contacts at the roughly 6500:1 mass ratio.
            solver_config.scc.max_alternating_iterations = 8
            solver_config.constraints.gamma = 0.5
            self.solver = newton.solvers.SolverKamino(
                self.model,
                config=solver_config,
                collision_pipeline=newton.CollisionPipeline(self.model, broad_phase=args.broad_phase),
            )
            self.collision_pipeline = None
            self.contacts = self.solver.contacts
        elif self.solver_type == "lox":
            solver_config = newton.solvers.SolverKamino.Config.from_model(
                self.model,
                dynamics_solver="lox",
            )
            solver_config.lox.max_iterations = args.lox_iterations
            self.solver = newton.solvers.SolverKamino(self.model, config=solver_config)
            self.collision_pipeline = newton.CollisionPipeline(
                self.model,
                broad_phase=args.broad_phase,
            )
            self.contacts = self.collision_pipeline.contacts()
        else:
            self.collision_pipeline = newton.CollisionPipeline(
                self.model,
                broad_phase=args.broad_phase,
            )
            if self.solver_type == "xpbd":
                self.solver = newton.solvers.SolverXPBD(
                    self.model,
                    iterations=XPBD_ITERATIONS,
                    rigid_contact_relaxation=XPBD_CONTACT_RELAXATION,
                )
            elif self.solver_type == "style3d":
                self.solver = newton.solvers.SolverStyle3D(
                    self.model, dynamics=newton.solvers.SolverStyle3D.Dynamics.AFFINE_BODY
                )
            self.contacts = self.collision_pipeline.contacts()

        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()

        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state_0)

        self.top_initial_positions = self.state_0.body_q.numpy()[:, :3].copy()

        self.viewer.set_model(self.model)

        cam_dist = max(pyramid_height, num_pyramids * PYRAMID_SPACING * 0.3)
        self.viewer.set_camera(
            pos=wp.vec3(cam_dist, -cam_dist, cam_dist * 0.4),
            pitch=-15.0,
            yaw=135.0,
        )

        self.capture()

    def capture(self):
        if wp.get_device().is_cuda and not wp.config.verify_cuda:
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph
        else:
            self.graph = None

    def simulate(self):
        contacts = None if self.collision_pipeline is None else self.contacts
        for substep in range(self.sim_substeps):
            self.state_0.clear_forces()
            if self.collision_pipeline is not None:
                self.collision_pipeline.collide(self.state_0, self.contacts)
            self.viewer.apply_forces(self.state_0)
            self.solver.step(self.state_0, self.state_1, self.control, contacts, self.sim_dt)
            if self.sim_substeps % 2 == 1 and substep == self.sim_substeps - 1:
                self.state_0.assign(self.state_1)
            else:
                self.state_0, self.state_1 = self.state_1, self.state_0

    def step(self):
        if self.graph:
            wp.capture_launch(self.graph)
        else:
            self.simulate()

        self.sim_time += self.frame_dt

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        # The contacts are expressed in the pre-step poses, held by state_1 after the swap.
        self.viewer.log_contacts(self.contacts, self.state_1)
        self.viewer.end_frame()

    def test_final(self):
        """Verify pyramid top cubes settle without moving laterally.

        In test mode the wrecking ball is omitted so the pyramids should
        settle under gravity without toppling. Vertical gaps between rows
        are expected to close.
        """
        body_q = self.state_0.body_q.numpy()
        max_lateral_displacement = 0.5  # [m]
        initial_row_gap = CUBE_SPACING - 2.0 * CUBE_HALF
        max_vertical_settlement = (self.pyramid_size - 1) * initial_row_gap + 0.1
        for idx in self.top_body_indices:
            current_pos = body_q[idx, :3]
            initial_pos = self.top_initial_positions[idx]
            lateral_displacement = np.linalg.norm(current_pos[:2] - initial_pos[:2])
            vertical_settlement = initial_pos[2] - current_pos[2]
            assert lateral_displacement < max_lateral_displacement, (
                f"Top cube body {idx}: moved laterally {lateral_displacement:.4f} m "
                f"(max allowed {max_lateral_displacement:.4f} m)"
            )
            assert vertical_settlement < max_vertical_settlement, (
                f"Top cube body {idx}: settled {vertical_settlement:.4f} m vertically "
                f"(max allowed {max_vertical_settlement:.4f} m)"
            )

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        newton.examples.add_world_count_arg(parser)
        parser.set_defaults(world_count=1)
        newton.examples.add_broad_phase_arg(parser)
        parser.set_defaults(broad_phase="sap")
        parser.add_argument(
            "--solver",
            choices=["xpbd", "kamino", "lox", "style3d"],
            default="xpbd",
            help="Solver backend to use.",
        )
        parser.add_argument(
            "--lox-iterations",
            type=int,
            default=25,
            help="Maximum LOX splitting iterations per simulation substep.",
        )
        parser.add_argument(
            "--num-pyramids",
            type=int,
            default=None,
            help=f"Number of pyramids to build (default: 1 for Kamino and LOX, {DEFAULT_NUM_PYRAMIDS} otherwise).",
        )
        parser.add_argument(
            "--pyramid-size",
            type=int,
            default=None,
            help=f"Number of rows in each pyramid base (default: {DEFAULT_PYRAMID_SIZE}).",
        )
        return parser


if __name__ == "__main__":
    parser = Example.create_parser()
    viewer, args = newton.examples.init(parser)
    newton.examples.run(Example(viewer, args), args)
