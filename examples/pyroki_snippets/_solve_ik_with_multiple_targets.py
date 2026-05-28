"""
Solves the basic IK problem.
"""

from typing import Sequence

import jax
import jax.numpy as jnp
import jax_dataclasses as jdc
import jaxlie
import jaxls
import numpy as onp
import pyroki as pk
from pyroki.collision import CollGeom, RobotCollision, Sphere, colldist_from_sdf
from pyroki.esdf import ESDFGrid, esdf_collision_cost


def solve_ik_with_multiple_targets(
    robot: pk.Robot,
    target_link_names: Sequence[str],
    target_wxyzs: onp.ndarray,
    target_positions: onp.ndarray,
    initial_cfg: onp.ndarray | None = None,
    rest_pose: onp.ndarray | None = None,
    rest_weight: onp.ndarray | float | None = None,
    *,
    # Collision (soft costs).
    robot_coll: RobotCollision | None = None,
    world_geoms: Sequence[CollGeom] | None = None,
    self_margin: float = 0.02,
    self_weight: float = 0.0,
    self_cap: float = 0.05,
    world_margin: float = 0.05,
    world_weight: float = 0.0,
    world_cap: float = 0.05,
    pos_weight: float = 50.0,
    ori_weight: float = 10.0,
    # Point-cloud obstacle field (batched Sphere with fixed max_obstacles shape).
    pointcloud_geom: Sphere | None = None,
    pc_margin: float = 0.05,
    pc_weight: float = 0.0,
    pc_cap: float = 0.05,
    # ESDF obstacle field (e.g. built from evoxels grid + pointcloud).
    esdf_grid: ESDFGrid | None = None,
    esdf_margin: float = 0.05,
    esdf_weight: float = 0.0,
    # Optional subset collision model for world / point cloud / ESDF (self always uses ``robot_coll``).
    robot_coll_env: RobotCollision | None = None,
    # Nonlinear least-squares iterations (jaxls). Higher → better quality / slower per solve.
    max_iterations: int = 100,
) -> onp.ndarray:
    """Solve the IK problem for a robot with multiple end-effector targets.

    Args:
        robot: PyRoKi Robot.
        target_link_names: List of link names to be controlled.
        target_wxyzs: Shape (num_targets, 4). Target orientations (wxyz).
        target_positions: Shape (num_targets, 3). Target positions.
        initial_cfg: Optional warm-start joint configuration.
        rest_pose: Optional nominal/rest configuration for regularisation.
        rest_weight: Per-joint (or scalar) weight on the rest-pose cost.
        robot_coll: RobotCollision model; required when any collision weight > 0.
        world_geoms: Sequence of primitive world obstacles (Sphere, HalfSpace, …).
        self_margin / self_weight / self_cap: Self-collision soft cost params.
        world_margin / world_weight / world_cap: World-collision soft cost params.
        pos_weight / ori_weight: End-effector tracking weights. For collision avoidance to
            dominate (a "hard constraint" in a soft least-squares sense), keep
            self_weight / world_weight / pc_weight / esdf_weight well above pos_weight /
            ori_weight in typical tuning, and use margins for clearance.
        pointcloud_geom: Batched ``Sphere`` geometry with fixed shape
            ``(max_obstacles,)`` from a ``PointCloudObstacleField``.  Inactive
            slots should be at sentinel positions far from the robot.  When
            provided and ``pc_weight > 0``, a dedicated point-cloud collision
            cost is added.  Because the array *shape* is fixed, JIT traces are
            reused across planning ticks — only the *values* (point positions)
            change.
        pc_margin / pc_weight / pc_cap: Point-cloud collision soft cost params.
        max_iterations: Max Gauss-Newton / LM steps per IK solve (``jaxls.TerminationConfig``).

    Returns:
        cfg: Shape (robot.joints.num_actuated_joints,).
    """
    num_targets = len(target_link_names)
    assert target_positions.shape == (num_targets, 3)
    assert target_wxyzs.shape == (num_targets, 4)
    target_link_indices = [robot.links.names.index(name) for name in target_link_names]
    if initial_cfg is None:
        initial_cfg = onp.asarray(robot.joint_var_cls.default_factory(), dtype=onp.float32)
    else:
        initial_cfg = onp.asarray(initial_cfg, dtype=onp.float32)
    if rest_pose is None:
        rest_pose = onp.asarray(robot.joint_var_cls.default_factory(), dtype=onp.float32)
    else:
        rest_pose = onp.asarray(rest_pose, dtype=onp.float32)
    if rest_weight is None:
        rest_weight = 1.0
    rest_weight = onp.asarray(rest_weight, dtype=onp.float32)

    world_geoms_t: tuple[CollGeom, ...] = tuple(world_geoms) if world_geoms is not None else tuple()

    mi = int(max(1, min(int(max_iterations), 500)))

    enable_pc = (pointcloud_geom is not None) and (float(pc_weight) > 0.0)
    enable_esdf = (esdf_grid is not None) and (float(esdf_weight) > 0.0)
    if enable_pc and robot_coll is None:
        raise ValueError("robot_coll must be provided when pc_weight > 0.")
    if enable_esdf and robot_coll is None:
        raise ValueError("robot_coll must be provided when esdf_weight > 0.")

    # If collision is enabled, require a collision model.
    if (self_weight > 0.0 or world_weight > 0.0) and (robot_coll is None):
        raise ValueError("robot_coll must be provided when collision weights are > 0.")

    enable_self = float(self_weight) > 0.0
    enable_world = float(world_weight) > 0.0 and len(world_geoms_t) > 0

    # JIT gating happens here (Python), so we don't pay collision compute when disabled,
    # and we avoid `if` on tracers inside JIT.
    if (not enable_self) and (not enable_world) and (not enable_pc) and (not enable_esdf):
        cfg = _solve_ik_jax_base(
            robot,
            jnp.array(target_wxyzs),
            jnp.array(target_positions),
            jnp.array(target_link_indices),
            jnp.array(initial_cfg),
            jnp.array(rest_pose),
            jnp.array(rest_weight),
            jnp.array(pos_weight, dtype=jnp.float32),
            jnp.array(ori_weight, dtype=jnp.float32),
            mi,
        )
    elif enable_self and (not enable_world) and (not enable_pc) and (not enable_esdf):
        cfg = _solve_ik_jax_self(
            robot,
            robot_coll,
            jnp.array(target_wxyzs),
            jnp.array(target_positions),
            jnp.array(target_link_indices),
            jnp.array(initial_cfg),
            jnp.array(rest_pose),
            jnp.array(rest_weight),
            float(self_margin),
            jnp.array(self_weight, dtype=jnp.float32),
            float(self_cap),
            jnp.array(pos_weight, dtype=jnp.float32),
            jnp.array(ori_weight, dtype=jnp.float32),
            mi,
        )
    elif (not enable_self) and enable_world and (not enable_pc) and (not enable_esdf):
        cfg = _solve_ik_jax_world(
            robot,
            robot_coll,
            world_geoms_t,
            jnp.array(target_wxyzs),
            jnp.array(target_positions),
            jnp.array(target_link_indices),
            jnp.array(initial_cfg),
            jnp.array(rest_pose),
            jnp.array(rest_weight),
            float(world_margin),
            jnp.array(world_weight, dtype=jnp.float32),
            float(world_cap),
            jnp.array(pos_weight, dtype=jnp.float32),
            jnp.array(ori_weight, dtype=jnp.float32),
            mi,
        )
    elif enable_self and enable_world and (not enable_pc) and (not enable_esdf):
        cfg = _solve_ik_jax_both(
            robot,
            robot_coll,
            world_geoms_t,
            jnp.array(target_wxyzs),
            jnp.array(target_positions),
            jnp.array(target_link_indices),
            jnp.array(initial_cfg),
            jnp.array(rest_pose),
            jnp.array(rest_weight),
            float(self_margin),
            jnp.array(self_weight, dtype=jnp.float32),
            float(self_cap),
            float(world_margin),
            jnp.array(world_weight, dtype=jnp.float32),
            float(world_cap),
            jnp.array(pos_weight, dtype=jnp.float32),
            jnp.array(ori_weight, dtype=jnp.float32),
            mi,
        )
    else:
        # Environment path: any combination of (self/world/pointcloud/esdf).
        # For disabled components, we pass cheap dummy placeholders; static flags
        # ensure XLA removes the unused branches.
        if pointcloud_geom is None:
            dummy_pc = Sphere.from_center_and_radius(
                center=jnp.zeros((1, 3), dtype=jnp.float32),
                radius=jnp.zeros((1,), dtype=jnp.float32),
            )
            pointcloud_geom_t = dummy_pc
        else:
            pointcloud_geom_t = pointcloud_geom
        if esdf_grid is None:
            esdf_grid_t = ESDFGrid(
                origin=jnp.zeros((3,), dtype=jnp.float32),
                voxel_size=1.0,
                data=jnp.zeros((2, 2, 2), dtype=jnp.float32),
            )
        else:
            esdf_grid_t = esdf_grid

        coll_env = robot_coll_env if robot_coll_env is not None else robot_coll

        cfg = _solve_ik_jax_with_env(
            robot,
            robot_coll,
            coll_env,
            world_geoms_t,
            pointcloud_geom_t,
            esdf_grid_t,
            jnp.array(target_wxyzs),
            jnp.array(target_positions),
            jnp.array(target_link_indices),
            jnp.array(initial_cfg),
            jnp.array(rest_pose),
            jnp.array(rest_weight),
            float(self_margin),
            jnp.array(self_weight, dtype=jnp.float32),
            float(self_cap),
            float(world_margin),
            jnp.array(world_weight, dtype=jnp.float32),
            float(world_cap),
            float(pc_margin),
            jnp.array(pc_weight, dtype=jnp.float32),
            float(pc_cap),
            float(esdf_margin),
            jnp.array(esdf_weight, dtype=jnp.float32),
            jnp.array(pos_weight, dtype=jnp.float32),
            jnp.array(ori_weight, dtype=jnp.float32),
            mi,
            enable_self=enable_self,
            enable_world=enable_world,
            enable_pc=enable_pc,
            enable_esdf=enable_esdf,
        )

    assert cfg.shape == (robot.joints.num_actuated_joints,)

    return onp.array(cfg)


def _base_costs(
    *,
    robot: pk.Robot,
    target_wxyz: jax.Array,
    target_position: jax.Array,
    target_joint_indices: jax.Array,
    rest_pose: jax.Array,
    rest_weight: jax.Array,
    pos_weight: jax.Array,
    ori_weight: jax.Array,
):
    JointVar = robot.joint_var_cls
    target_pose = jaxlie.SE3.from_rotation_and_translation(
        jaxlie.SO3(target_wxyz), target_position
    )
    batch_axes = target_pose.get_batch_axes()
    costs = [
        pk.costs.pose_cost_analytic_jac(
            jax.tree.map(lambda x: x[None], robot),
            JointVar(jnp.full(batch_axes, 0)),
            target_pose,
            target_joint_indices,
            pos_weight=pos_weight,
            ori_weight=ori_weight,
        ),
        pk.costs.rest_cost(
            JointVar(0),
            rest_pose=rest_pose,
            weight=rest_weight,
        ),
        pk.costs.limit_constraint(
            robot,
            JointVar(0),
        ),
    ]
    return costs, JointVar


def _self_collision_capped_residual(
    vals: jaxls.VarValues,
    robot: pk.Robot,
    robot_coll: RobotCollision,
    joint_var: jaxls.Var[jax.Array],
    margin: float,
    weight: jax.Array | float = 1.0,
    cap: float = 0.05,
) -> jax.Array:
    cfg = vals[joint_var]
    active_distances = robot_coll.compute_self_collision_distance(robot, cfg)
    base = -colldist_from_sdf(active_distances, margin).flatten()
    # Avoid Python `if` on tracers. If cap <= 0, treat as "no cap" by using a huge clip bound.
    cap_arr = jnp.asarray(cap, dtype=base.dtype)
    cap_bound = jnp.where(cap_arr > 0.0, cap_arr, jnp.asarray(1e9, dtype=base.dtype))
    base = jnp.clip(base, -cap_bound, cap_bound)
    return (base * weight).flatten()


def _world_collision_fused_capped_residual(
    vals: jaxls.VarValues,
    robot: pk.Robot,
    robot_coll: RobotCollision,
    joint_var: jaxls.Var[jax.Array],
    world_geoms: tuple[CollGeom, ...],
    margin: float,
    weight: jax.Array | float = 1.0,
    cap: float = 0.05,
) -> jax.Array:
    """One :meth:`RobotCollision.at_config` for all world primitives (plane + sphere, etc.)."""
    cfg = vals[joint_var]
    coll = robot_coll.at_config(robot, cfg)
    parts: list[jax.Array] = []
    for wg in world_geoms:
        dist_matrix = robot_coll.compute_world_collision_distance_from_robot_coll(
            coll, wg
        )
        base = -colldist_from_sdf(dist_matrix, margin).flatten()
        cap_arr = jnp.asarray(cap, dtype=base.dtype)
        cap_bound = jnp.where(cap_arr > 0.0, cap_arr, jnp.asarray(1e9, dtype=base.dtype))
        base = jnp.clip(base, -cap_bound, cap_bound)
        parts.append((base * weight).flatten())
    return jnp.concatenate(parts, axis=0)


_self_collision_capped_cost = jaxls.Cost.factory(_self_collision_capped_residual)
_world_collision_fused_capped_cost = jaxls.Cost.factory(
    _world_collision_fused_capped_residual
)


@jdc.jit
def _solve_ik_jax_base(
    robot: pk.Robot,
    target_wxyz: jax.Array,
    target_position: jax.Array,
    target_joint_indices: jax.Array,
    initial_cfg: jax.Array,
    rest_pose: jax.Array,
    rest_weight: jax.Array,
    pos_weight: jax.Array,
    ori_weight: jax.Array,
    max_iterations: jdc.Static[int] = 100,
) -> jax.Array:
    costs, JointVar = _base_costs(
        robot=robot,
        target_wxyz=target_wxyz,
        target_position=target_position,
        target_joint_indices=target_joint_indices,
        rest_pose=rest_pose,
        rest_weight=rest_weight,
        pos_weight=pos_weight,
        ori_weight=ori_weight,
    )
    sol = (
        jaxls.LeastSquaresProblem(costs=costs, variables=[JointVar(0)])
        .analyze()
        .solve(
            initial_vals=jaxls.VarValues.make([JointVar(0).with_value(initial_cfg)]),
            verbose=False,
            linear_solver="dense_cholesky",
            trust_region=jaxls.TrustRegionConfig(lambda_initial=10.0),
            termination=jaxls.TerminationConfig(
                max_iterations=max_iterations,
                cost_tolerance=2e-4,
                gradient_tolerance=5e-4,
            ),
        )
    )
    return sol[JointVar(0)]


@jdc.jit
def _solve_ik_jax_self(
    robot: pk.Robot,
    robot_coll: RobotCollision | None,
    target_wxyz: jax.Array,
    target_position: jax.Array,
    target_joint_indices: jax.Array,
    initial_cfg: jax.Array,
    rest_pose: jax.Array,
    rest_weight: jax.Array,
    self_margin: float,
    self_weight: jax.Array,
    self_cap: float,
    pos_weight: jax.Array,
    ori_weight: jax.Array,
    max_iterations: jdc.Static[int] = 100,
) -> jax.Array:
    costs, JointVar = _base_costs(
        robot=robot,
        target_wxyz=target_wxyz,
        target_position=target_position,
        target_joint_indices=target_joint_indices,
        rest_pose=rest_pose,
        rest_weight=rest_weight,
        pos_weight=pos_weight,
        ori_weight=ori_weight,
    )
    # Fixed costs: no `if` inside JIT.
    costs.append(
        _self_collision_capped_cost(
            robot,
            robot_coll=robot_coll,
            joint_var=JointVar(0),
            margin=self_margin,
            weight=self_weight,
            cap=self_cap,
        )
    )
    sol = (
        jaxls.LeastSquaresProblem(costs=costs, variables=[JointVar(0)])
        .analyze()
        .solve(
            initial_vals=jaxls.VarValues.make([JointVar(0).with_value(initial_cfg)]),
            verbose=False,
            linear_solver="dense_cholesky",
            trust_region=jaxls.TrustRegionConfig(lambda_initial=10.0),
            termination=jaxls.TerminationConfig(
                max_iterations=max_iterations,
                cost_tolerance=2e-4,
                gradient_tolerance=5e-4,
            ),
        )
    )
    return sol[JointVar(0)]


@jdc.jit
def _solve_ik_jax_world(
    robot: pk.Robot,
    robot_coll: RobotCollision | None,
    world_geoms: tuple[CollGeom, ...],
    target_wxyz: jax.Array,
    target_position: jax.Array,
    target_joint_indices: jax.Array,
    initial_cfg: jax.Array,
    rest_pose: jax.Array,
    rest_weight: jax.Array,
    world_margin: float,
    world_weight: jax.Array,
    world_cap: float,
    pos_weight: jax.Array,
    ori_weight: jax.Array,
    max_iterations: jdc.Static[int] = 100,
) -> jax.Array:
    costs, JointVar = _base_costs(
        robot=robot,
        target_wxyz=target_wxyz,
        target_position=target_position,
        target_joint_indices=target_joint_indices,
        rest_pose=rest_pose,
        rest_weight=rest_weight,
        pos_weight=pos_weight,
        ori_weight=ori_weight,
    )
    if len(world_geoms) > 0:
        costs.append(
            _world_collision_fused_capped_cost(
                robot,
                robot_coll=robot_coll,
                joint_var=JointVar(0),
                world_geoms=world_geoms,
                margin=world_margin,
                weight=world_weight,
                cap=world_cap,
            )
        )
    sol = (
        jaxls.LeastSquaresProblem(costs=costs, variables=[JointVar(0)])
        .analyze()
        .solve(
            initial_vals=jaxls.VarValues.make([JointVar(0).with_value(initial_cfg)]),
            verbose=False,
            linear_solver="dense_cholesky",
            trust_region=jaxls.TrustRegionConfig(lambda_initial=10.0),
            termination=jaxls.TerminationConfig(
                max_iterations=max_iterations,
                cost_tolerance=2e-4,
                gradient_tolerance=5e-4,
            ),
        )
    )
    return sol[JointVar(0)]


@jdc.jit
def _solve_ik_jax_both(
    robot: pk.Robot,
    robot_coll: RobotCollision | None,
    world_geoms: tuple[CollGeom, ...],
    target_wxyz: jax.Array,
    target_position: jax.Array,
    target_joint_indices: jax.Array,
    initial_cfg: jax.Array,
    rest_pose: jax.Array,
    rest_weight: jax.Array,
    self_margin: float,
    self_weight: jax.Array,
    self_cap: float,
    world_margin: float,
    world_weight: jax.Array,
    world_cap: float,
    pos_weight: jax.Array,
    ori_weight: jax.Array,
    max_iterations: jdc.Static[int] = 100,
) -> jax.Array:
    costs, JointVar = _base_costs(
        robot=robot,
        target_wxyz=target_wxyz,
        target_position=target_position,
        target_joint_indices=target_joint_indices,
        rest_pose=rest_pose,
        rest_weight=rest_weight,
        pos_weight=pos_weight,
        ori_weight=ori_weight,
    )
    costs.append(
        _self_collision_capped_cost(
            robot,
            robot_coll=robot_coll,
            joint_var=JointVar(0),
            margin=self_margin,
            weight=self_weight,
            cap=self_cap,
        )
    )
    if len(world_geoms) > 0:
        costs.append(
            _world_collision_fused_capped_cost(
                robot,
                robot_coll=robot_coll,
                joint_var=JointVar(0),
                world_geoms=world_geoms,
                margin=world_margin,
                weight=world_weight,
                cap=world_cap,
            )
        )
    sol = (
        jaxls.LeastSquaresProblem(costs=costs, variables=[JointVar(0)])
        .analyze()
        .solve(
            initial_vals=jaxls.VarValues.make([JointVar(0).with_value(initial_cfg)]),
            verbose=False,
            linear_solver="dense_cholesky",
            trust_region=jaxls.TrustRegionConfig(lambda_initial=10.0),
            termination=jaxls.TerminationConfig(
                max_iterations=max_iterations,
                cost_tolerance=2e-4,
                gradient_tolerance=5e-4,
            ),
        )
    )
    return sol[JointVar(0)]


# ---------------------------------------------------------------------------
# Point-cloud collision residual
# ---------------------------------------------------------------------------

def _pointcloud_collision_capped_residual(
    vals: jaxls.VarValues,
    robot: pk.Robot,
    robot_coll: RobotCollision,
    joint_var: jaxls.Var[jax.Array],
    pc_geom: Sphere,
    margin: float,
    weight: jax.Array | float = 1.0,
    cap: float = 0.05,
) -> jax.Array:
    """Residual penalising proximity of any robot geometry to the point cloud.

    The ``pc_geom`` is a batched ``Sphere`` of shape ``(max_obstacles,)``.
    Inactive/sentinel spheres are at a very large distance, so their
    contribution is negligible.  ``compute_world_collision_distance`` handles
    the batched sphere efficiently via a single vmapped call.
    """
    cfg = vals[joint_var]
    # dist_matrix shape: (num_robot_geoms, max_obstacles)
    dist_matrix = robot_coll.compute_world_collision_distance(robot, cfg, pc_geom)
    # Take the minimum distance to any obstacle point per robot geometry.
    min_dist = jnp.min(dist_matrix, axis=-1)  # (num_robot_geoms,)
    base = -colldist_from_sdf(min_dist, margin)
    cap_arr = jnp.asarray(cap, dtype=base.dtype)
    cap_bound = jnp.where(cap_arr > 0.0, cap_arr, jnp.asarray(1e9, dtype=base.dtype))
    base = jnp.clip(base, -cap_bound, cap_bound)
    return (base * weight).flatten()


_pointcloud_collision_capped_cost = jaxls.Cost.factory(
    _pointcloud_collision_capped_residual
)


@jdc.jit
def _solve_ik_jax_with_pc(
    robot: pk.Robot,
    robot_coll: RobotCollision | None,
    world_geoms: tuple[CollGeom, ...],
    pc_geom: Sphere,
    target_wxyz: jax.Array,
    target_position: jax.Array,
    target_joint_indices: jax.Array,
    initial_cfg: jax.Array,
    rest_pose: jax.Array,
    rest_weight: jax.Array,
    self_margin: float,
    self_weight: jax.Array,
    self_cap: float,
    world_margin: float,
    world_weight: jax.Array,
    world_cap: float,
    pc_margin: float,
    pc_weight: jax.Array,
    pc_cap: float,
    pos_weight: jax.Array,
    ori_weight: jax.Array,
    max_iterations: jdc.Static[int] = 100,
    *,
    enable_self: jdc.Static[bool],
    enable_world: jdc.Static[bool],
) -> jax.Array:
    """Full IK solver including the point-cloud obstacle collision cost.

    ``enable_self`` and ``enable_world`` are static booleans that gate the
    corresponding costs at trace time, so unused collision branches are fully
    eliminated by XLA.
    """
    costs, JointVar = _base_costs(
        robot=robot,
        target_wxyz=target_wxyz,
        target_position=target_position,
        target_joint_indices=target_joint_indices,
        rest_pose=rest_pose,
        rest_weight=rest_weight,
        pos_weight=pos_weight,
        ori_weight=ori_weight,
    )

    if enable_self:
        costs.append(
            _self_collision_capped_cost(
                robot,
                robot_coll=robot_coll,
                joint_var=JointVar(0),
                margin=self_margin,
                weight=self_weight,
                cap=self_cap,
            )
        )

    if enable_world and len(world_geoms) > 0:
        costs.append(
            _world_collision_fused_capped_cost(
                robot,
                robot_coll=robot_coll,
                joint_var=JointVar(0),
                world_geoms=world_geoms,
                margin=world_margin,
                weight=world_weight,
                cap=world_cap,
            )
        )

    # Point-cloud cost always added in this path (pc_weight > 0 gated outside).
    costs.append(
        _pointcloud_collision_capped_cost(
            robot,
            robot_coll=robot_coll,
            joint_var=JointVar(0),
            pc_geom=pc_geom,
            margin=pc_margin,
            weight=pc_weight,
            cap=pc_cap,
        )
    )

    sol = (
        jaxls.LeastSquaresProblem(costs=costs, variables=[JointVar(0)])
        .analyze()
        .solve(
            initial_vals=jaxls.VarValues.make([JointVar(0).with_value(initial_cfg)]),
            verbose=False,
            linear_solver="dense_cholesky",
            trust_region=jaxls.TrustRegionConfig(lambda_initial=10.0),
            termination=jaxls.TerminationConfig(
                max_iterations=max_iterations,
                cost_tolerance=2e-4,
                gradient_tolerance=5e-4,
            ),
        )
    )
    return sol[JointVar(0)]


@jdc.jit
def _solve_ik_jax_with_env(
    robot: pk.Robot,
    robot_coll: RobotCollision | None,
    robot_coll_env: RobotCollision | None,
    world_geoms: tuple[CollGeom, ...],
    pc_geom: Sphere,
    esdf_grid: ESDFGrid,
    target_wxyz: jax.Array,
    target_position: jax.Array,
    target_joint_indices: jax.Array,
    initial_cfg: jax.Array,
    rest_pose: jax.Array,
    rest_weight: jax.Array,
    self_margin: float,
    self_weight: jax.Array,
    self_cap: float,
    world_margin: float,
    world_weight: jax.Array,
    world_cap: float,
    pc_margin: float,
    pc_weight: jax.Array,
    pc_cap: float,
    esdf_margin: float,
    esdf_weight: jax.Array,
    pos_weight: jax.Array,
    ori_weight: jax.Array,
    max_iterations: jdc.Static[int] = 100,
    *,
    enable_self: jdc.Static[bool],
    enable_world: jdc.Static[bool],
    enable_pc: jdc.Static[bool],
    enable_esdf: jdc.Static[bool],
) -> jax.Array:
    """Unified IK solver with any combination of environment collision costs."""
    costs, JointVar = _base_costs(
        robot=robot,
        target_wxyz=target_wxyz,
        target_position=target_position,
        target_joint_indices=target_joint_indices,
        rest_pose=rest_pose,
        rest_weight=rest_weight,
        pos_weight=pos_weight,
        ori_weight=ori_weight,
    )

    if enable_self:
        costs.append(
            _self_collision_capped_cost(
                robot,
                robot_coll=robot_coll,
                joint_var=JointVar(0),
                margin=self_margin,
                weight=self_weight,
                cap=self_cap,
            )
        )

    if enable_world and len(world_geoms) > 0:
        costs.append(
            _world_collision_fused_capped_cost(
                robot,
                robot_coll=robot_coll_env,
                joint_var=JointVar(0),
                world_geoms=world_geoms,
                margin=world_margin,
                weight=world_weight,
                cap=world_cap,
            )
        )

    if enable_pc:
        costs.append(
            _pointcloud_collision_capped_cost(
                robot,
                robot_coll=robot_coll_env,
                joint_var=JointVar(0),
                pc_geom=pc_geom,
                margin=pc_margin,
                weight=pc_weight,
                cap=pc_cap,
            )
        )

    if enable_esdf:
        costs.append(
            esdf_collision_cost(
                robot,
                robot_coll=robot_coll_env,
                joint_var=JointVar(0),
                esdf_grid=esdf_grid,
                margin=esdf_margin,
                weight=esdf_weight,
            )
        )

    sol = (
        jaxls.LeastSquaresProblem(costs=costs, variables=[JointVar(0)])
        .analyze()
        .solve(
            initial_vals=jaxls.VarValues.make([JointVar(0).with_value(initial_cfg)]),
            verbose=False,
            linear_solver="dense_cholesky",
            trust_region=jaxls.TrustRegionConfig(lambda_initial=10.0),
            termination=jaxls.TerminationConfig(
                max_iterations=max_iterations,
                cost_tolerance=2e-4,
                gradient_tolerance=5e-4,
            ),
        )
    )
    return sol[JointVar(0)]
