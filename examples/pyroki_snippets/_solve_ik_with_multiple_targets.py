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
from pyroki.collision import CollGeom, RobotCollision, colldist_from_sdf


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
) -> onp.ndarray:
    """
    Solves the basic IK problem for a robot.

    Args:
        robot: PyRoKi Robot.
        target_link_names: Sequence[str]. List of link names to be controlled.
        target_wxyzs: onp.ndarray. Shape: (num_targets, 4). Target orientations.
        target_positions: onp.ndarray. Shape: (num_targets, 3). Target positions.

    Returns:
        cfg: onp.ndarray. Shape: (robot.joint.actuated_count,).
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
    # If collision is enabled, require a collision model.
    if (self_weight > 0.0 or world_weight > 0.0) and (robot_coll is None):
        raise ValueError("robot_coll must be provided when collision weights are > 0.")

    enable_self = float(self_weight) > 0.0
    enable_world = float(world_weight) > 0.0 and len(world_geoms_t) > 0

    # JIT gating happens here (Python), so we don't pay collision compute when disabled,
    # and we avoid `if` on tracers inside JIT.
    if (not enable_self) and (not enable_world):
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
        )
    elif enable_self and (not enable_world):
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
        )
    elif (not enable_self) and enable_world:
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
        )
    else:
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


def _world_collision_capped_residual(
    vals: jaxls.VarValues,
    robot: pk.Robot,
    robot_coll: RobotCollision,
    joint_var: jaxls.Var[jax.Array],
    world_geom: CollGeom,
    margin: float,
    weight: jax.Array | float = 1.0,
    cap: float = 0.05,
) -> jax.Array:
    cfg = vals[joint_var]
    dist_matrix = robot_coll.compute_world_collision_distance(robot, cfg, world_geom)
    base = -colldist_from_sdf(dist_matrix, margin).flatten()
    cap_arr = jnp.asarray(cap, dtype=base.dtype)
    cap_bound = jnp.where(cap_arr > 0.0, cap_arr, jnp.asarray(1e9, dtype=base.dtype))
    base = jnp.clip(base, -cap_bound, cap_bound)
    return (base * weight).flatten()


_self_collision_capped_cost = jaxls.Cost.factory(_self_collision_capped_residual)
_world_collision_capped_cost = jaxls.Cost.factory(_world_collision_capped_residual)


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
    for wg in world_geoms:
        costs.append(
            _world_collision_capped_cost(
                robot,
                robot_coll=robot_coll,
                joint_var=JointVar(0),
                world_geom=wg,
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
    for wg in world_geoms:
        costs.append(
            _world_collision_capped_cost(
                robot,
                robot_coll=robot_coll,
                joint_var=JointVar(0),
                world_geom=wg,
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
        )
    )
    return sol[JointVar(0)]
