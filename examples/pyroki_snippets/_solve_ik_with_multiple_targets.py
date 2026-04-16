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


def solve_ik_with_multiple_targets(
    robot: pk.Robot,
    target_link_names: Sequence[str],
    target_wxyzs: onp.ndarray,
    target_positions: onp.ndarray,
    initial_cfg: onp.ndarray | None = None,
    rest_pose: onp.ndarray | None = None,
    rest_weight: onp.ndarray | float | None = None,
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

    cfg = _solve_ik_jax(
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
    assert cfg.shape == (robot.joints.num_actuated_joints,)

    return onp.array(cfg)


@jdc.jit
def _solve_ik_jax(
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
    JointVar = robot.joint_var_cls

    # Get the batch axes for the variable through the target pose.
    # Batch axes for the variables and cost terms (e.g., target pose) should be broadcastable!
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
    ]
    costs.append(
        pk.costs.limit_constraint(
            robot,
            JointVar(0),
        ),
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
