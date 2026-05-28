from functools import partial
from typing import Any, Sequence

import jax
import jax.numpy as jnp
import jax_dataclasses as jdc
import jaxlie
import jaxls
import numpy as onp
import pyroki as pk
from pyroki._residuals import manipulability_residual, world_collision_residual
from pyroki._residuals._residuals import _compute_manip_yoshikawa
from pyroki.collision import Sphere, colldist_from_sdf
from pyroki.esdf import ESDFGrid, esdf_collision_flat_from_cfg


def traj_pointcloud_collision_capped_flat_from_cfg(
    robot: pk.Robot,
    robot_coll: pk.collision.RobotCollision,
    cfg: jnp.ndarray,
    pc_geom: Sphere,
    margin: float,
    weight: jax.Array | float,
    cap: float,
) -> jnp.ndarray:
    """Point-cloud capped collision residual for one configuration ``cfg`` (no ``VarValues``)."""
    dist_matrix = robot_coll.compute_world_collision_distance(robot, cfg, pc_geom)
    min_dist = jnp.min(dist_matrix, axis=-1)
    base = -colldist_from_sdf(min_dist, margin)
    cap_arr = jnp.asarray(cap, dtype=base.dtype)
    cap_bound = jnp.where(cap_arr > 0.0, cap_arr, jnp.asarray(1e9, dtype=base.dtype))
    base = jnp.clip(base, -cap_bound, cap_bound)
    return (base * weight).flatten()


def traj_pointcloud_collision_capped_residual(
    vals: jaxls.VarValues,
    robot: pk.Robot,
    robot_coll: pk.collision.RobotCollision,
    joint_var: jaxls.Var[jax.Array],
    pc_geom: Sphere,
    margin: float,
    weight: jax.Array | float,
    cap: float,
) -> jax.Array:
    """Point cloud avoidance for a single joint variable (IK path)."""
    return traj_pointcloud_collision_capped_flat_from_cfg(
        robot, robot_coll, vals[joint_var], pc_geom, margin, weight, cap
    )


traj_pointcloud_collision_capped_cost = jaxls.Cost.factory(
    traj_pointcloud_collision_capped_residual
)


def manipulability_residual_with_group_sep(
    vals: jaxls.VarValues,
    robot: pk.Robot,
    joint_var: jaxls.Var[jax.Array],
    target_link_indices: jnp.ndarray,
    weight: jnp.ndarray | float,
    _group_sep: jnp.ndarray,
) -> jax.Array:
    del _group_sep
    return manipulability_residual(
        vals, robot, joint_var, target_link_indices, weight
    )


manipulability_step_cost = jaxls.Cost.factory(manipulability_residual_with_group_sep)


def world_collision_residual_with_group_sep(
    vals: jaxls.VarValues,
    robot: pk.Robot,
    robot_coll: pk.collision.RobotCollision,
    joint_var: jaxls.Var[jax.Array],
    world_geom: pk.collision.CollGeom,
    margin: float,
    weight: jnp.ndarray | float,
    _group_sep: jnp.ndarray,
) -> jax.Array:
    del _group_sep
    return world_collision_residual(
        vals, robot, robot_coll, joint_var, world_geom, margin, weight
    )


world_collision_step_cost = jaxls.Cost.factory(world_collision_residual_with_group_sep)


def solve_online_planning_multi_targets(
    robot: pk.Robot,
    robot_coll: pk.collision.RobotCollision,
    world_coll: Sequence[pk.collision.CollGeom],
    target_link_names: Sequence[str],
    target_positions: onp.ndarray,
    target_wxyzs: onp.ndarray,
    timesteps: int,
    dt: float,
    start_cfg: onp.ndarray,
    prev_sols: onp.ndarray,
    *,
    max_iterations: int = 20,
    pointcloud_geom: Sphere | None = None,
    pc_margin: float = 0.05,
    pc_weight: float = 0.0,
    pc_cap: float = 0.05,
    esdf_grid: ESDFGrid | None = None,
    esdf_margin: float = 0.05,
    esdf_weight: float = 0.0,
    robot_coll_env: pk.collision.RobotCollision | None = None,
    rest_cfg: onp.ndarray | None = None,
    rest_weight: onp.ndarray | None = None,
    early_termination: bool = True,
    smooth_weight: float = 10.0,
    acceleration_weight: float = 0.0,
    self_margin: float = 0.02,
    self_weight: float = 10.0,
    world_margin: float = 0.1,
    world_weight: float = 20.0,
    track_pos_weight: float = 50.0,
    track_ori_weight: float = 20.0,
    receding_joint_pose_match_weight: float = 100.0,
    receding_start_pin_weight: float = 100.0,
) -> tuple[onp.ndarray, onp.ndarray, onp.ndarray]:
    """Receding-horizon joint + SE3 trajectory least-squares (``_online_planning`` style).

    Optimizes a sequence of joint vectors ``q_0..q_{T-1}`` together with auxiliary
    batched SE3 variables per timestep, with smoothness / velocity / limits / self
    and world collision costs along the horizon. Optional **point cloud** (batched
    spheres) and **ESDF** penalties apply at **every** horizon sample, same spirit as
    ``solve_ik_with_multiple_targets`` but over the full ``traj_var``.

    ``rest_cfg`` (optional): joint vector used by ``pk.costs.rest_cost`` at every
    horizon step. When ``None``, falls back to ``robot.joint_var_cls.default_factory()``
    (URDF-style zeros). Pass the same **nominal / home** configuration as IK
    (e.g. ``rest_cfg_anchor``) so receding posture tracks your tuned rest pose.

    ``rest_weight`` (optional): length-``dof`` per-joint multipliers on the rest residual
    (same role as ``rest_weight`` in ``solve_ik_with_multiple_targets``). When ``None``,
    every joint uses ``0.01`` (legacy). Pass GUI-derived nominal weights so **Nominal
    posture** sliders affect receding LSQ, not only IK.

    ``early_termination``: forwarded to ``jaxls.TerminationConfig``. If ``False``,
    tolerance-based early exit is disabled so the solver keeps iterating up to
    ``max_iterations``, which often helps stiff collision+tracking problems that
    otherwise plateau while residuals remain large.

    ``robot_coll`` is used for **self-collision**. ``robot_coll_env`` (when not
    ``None``) is used for **world / point-cloud / ESDF** distances so you can restrict
    environment queries to a subset of links (e.g. torso + arms via
    :meth:`pyroki.collision.RobotCollision.with_links_for_env_collision`).

    Receding LSQ hyperparameters (defaults match the historical hard-coded behaviour):
    ``smooth_weight`` for joint smoothness (velocity-level); ``acceleration_weight`` for
    ``five_point_acceleration_cost`` when ``timesteps >= 5`` (needs ``horizon >= 4`` knots);
    ``self_margin`` / ``self_weight`` and
    ``world_margin`` / ``world_weight`` for soft collision; ``track_pos_weight`` /
    ``track_ori_weight`` scale the SE(3) auxiliary pose match (3 trans + 3 rot);
    ``receding_joint_pose_match_weight`` couples joint ``q`` to the internal pose
    variables; ``receding_start_pin_weight`` pins ``q_0`` to ``start_cfg``.
    """
    k = len(tuple(target_link_names))
    assert target_positions.shape == (k, 3), target_positions.shape
    assert target_wxyzs.shape == (k, 4), target_wxyzs.shape
    target_link_indices = [robot.links.names.index(str(n)) for n in target_link_names]
    target_poses = jaxlie.SE3(
        jnp.concatenate(
            [jnp.asarray(target_wxyzs), jnp.asarray(target_positions)], axis=-1
        )
    )
    target_links = jnp.asarray(target_link_indices, dtype=jnp.int32)

    timesteps_i = int(timesteps) + 1
    mi = int(max(1, min(int(max_iterations), 500)))

    enable_pc = (pointcloud_geom is not None) and (float(pc_weight) > 0.0)
    enable_esdf = (esdf_grid is not None) and (float(esdf_weight) > 0.0)

    if pointcloud_geom is None:
        pc_t = Sphere.from_center_and_radius(
            center=jnp.zeros((1, 3), dtype=jnp.float32),
            radius=jnp.zeros((1,), dtype=jnp.float32),
        )
    else:
        pc_t = pointcloud_geom
    if esdf_grid is None:
        esdf_t = ESDFGrid(
            origin=jnp.zeros((3,), dtype=jnp.float32),
            voxel_size=1.0,
            data=jnp.zeros((2, 2, 2), dtype=jnp.float32),
        )
    else:
        esdf_t = esdf_grid

    coll_env = robot_coll_env if robot_coll_env is not None else robot_coll

    start_j = jnp.asarray(start_cfg, dtype=jnp.float32).reshape(-1)
    if rest_cfg is None:
        rest_ref = jnp.asarray(robot.joint_var_cls.default_factory(), dtype=jnp.float32).reshape(
            -1
        )
    else:
        rest_ref = jnp.asarray(rest_cfg, dtype=jnp.float32).reshape(-1)
        if rest_ref.shape != start_j.shape:
            raise ValueError(
                f"rest_cfg must have shape {tuple(start_j.shape)}; got {tuple(rest_ref.shape)}"
            )

    if rest_weight is None:
        rest_wt = jnp.full_like(rest_ref, 0.01, dtype=jnp.float32)
    else:
        rest_wt = jnp.asarray(rest_weight, dtype=jnp.float32).reshape(-1)
        if rest_wt.shape != rest_ref.shape:
            raise ValueError(
                f"rest_weight must have shape {tuple(rest_ref.shape)}; got {tuple(rest_wt.shape)}"
            )

    sw = jnp.asarray(float(smooth_weight), dtype=jnp.float32)
    aw = float(acceleration_weight)
    enable_acc = bool(aw > 0.0 and timesteps_i >= 5)
    acc_w = jnp.asarray(aw if enable_acc else 0.0, dtype=jnp.float32)
    if aw > 0.0 and not enable_acc:
        import warnings

        warnings.warn(
            f"acceleration_weight={aw} ignored: need horizon>=4 (timesteps>=5), got "
            f"timesteps={timesteps_i}",
            stacklevel=2,
        )
    sm = jnp.asarray(float(self_margin), dtype=jnp.float32)
    ssw = jnp.asarray(float(self_weight), dtype=jnp.float32)
    wm = jnp.asarray(float(world_margin), dtype=jnp.float32)
    ww = jnp.asarray(float(world_weight), dtype=jnp.float32)
    wtp = jnp.asarray(float(track_pos_weight), dtype=jnp.float32)
    wto = jnp.asarray(float(track_ori_weight), dtype=jnp.float32)
    jpm = jnp.asarray(float(receding_joint_pose_match_weight), dtype=jnp.float32)
    spw = jnp.asarray(float(receding_start_pin_weight), dtype=jnp.float32)

    sol_traj, sol_pos, sol_wxyz = _solve_online_planning_jax(
        robot,
        robot_coll,
        coll_env,
        world_coll,
        target_poses,
        target_links,
        timesteps_i,
        float(dt),
        start_j,
        jnp.concatenate(
            [
                jnp.asarray(prev_sols[: int(timesteps)], dtype=jnp.float32),
                jnp.asarray(prev_sols[int(timesteps) - 1 : int(timesteps)], dtype=jnp.float32),
            ],
            axis=0,
        ),
        int(k),
        int(mi),
        pc_t,
        float(pc_margin),
        jnp.asarray(pc_weight, dtype=jnp.float32),
        float(pc_cap),
        esdf_t,
        float(esdf_margin),
        jnp.asarray(esdf_weight, dtype=jnp.float32),
        bool(enable_pc),
        bool(enable_esdf),
        rest_ref,
        rest_wt,
        bool(early_termination),
        sw,
        sm,
        ssw,
        wm,
        ww,
        wtp,
        wto,
        jpm,
        spw,
        acc_w,
        bool(enable_acc),
    )
    sol_traj = sol_traj[1:]
    sol_pos = sol_pos[1:]
    sol_wxyz = sol_wxyz[1:]
    return onp.array(sol_traj), onp.array(sol_pos), onp.array(sol_wxyz)


def solve_online_planning(
    robot: pk.Robot,
    robot_coll: pk.collision.RobotCollision,
    world_coll: Sequence[pk.collision.CollGeom],
    target_link_name: str,
    target_position: onp.ndarray,
    target_wxyz: onp.ndarray,
    timesteps: int,
    dt: float,
    start_cfg: onp.ndarray,
    prev_sols: onp.ndarray,
    *,
    max_iterations: int = 20,
) -> tuple[onp.ndarray, onp.ndarray, onp.ndarray]:
    """Solve online planning with collision (single end-effector)."""

    traj, pos, wxyz = solve_online_planning_multi_targets(
        robot,
        robot_coll,
        world_coll,
        (str(target_link_name),),
        onp.asarray(target_position, dtype=onp.float64).reshape(1, 3),
        onp.asarray(target_wxyz, dtype=onp.float64).reshape(1, 4),
        timesteps,
        dt,
        start_cfg,
        prev_sols,
        max_iterations=max_iterations,
    )
    if pos.ndim == 3 and pos.shape[1] == 1:
        pos = pos[:, 0, :]
        wxyz = wxyz[:, 0, :]
    return traj, pos, wxyz


@jdc.jit
def _solve_online_planning_jax(
    robot: pk.Robot,
    robot_coll: pk.collision.RobotCollision,
    robot_coll_env: pk.collision.RobotCollision,
    world_coll: Sequence[pk.collision.CollGeom],
    target_poses: jaxlie.SE3,
    target_links: jnp.ndarray,
    timesteps: jdc.Static[int],
    dt: jdc.Static[float],
    start_cfg: jnp.ndarray,
    prev_sols: jnp.ndarray,
    num_targets: jdc.Static[int],
    max_iterations: jdc.Static[int],
    pc_geom: Sphere,
    pc_margin: jdc.Static[float],
    pc_weight: jnp.ndarray,
    pc_cap: jdc.Static[float],
    esdf_grid: ESDFGrid,
    esdf_margin: jdc.Static[float],
    esdf_weight: jnp.ndarray,
    enable_pc: jdc.Static[bool],
    enable_esdf: jdc.Static[bool],
    rest_cfg_ref: jnp.ndarray,
    rest_weight_per_dof: jnp.ndarray,
    early_termination: jdc.Static[bool],
    smooth_w: jnp.ndarray,
    self_margin_v: jnp.ndarray,
    self_weight_v: jnp.ndarray,
    world_margin_v: jnp.ndarray,
    world_weight_v: jnp.ndarray,
    w_track_pos: jnp.ndarray,
    w_track_ori: jnp.ndarray,
    joint_pose_match_w: jnp.ndarray,
    start_pin_w: jnp.ndarray,
    acc_w: jnp.ndarray,
    enable_acc: jdc.Static[bool],
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    nt = int(num_targets)
    T = int(timesteps)

    def batched_rplus(
        pose: jaxlie.SE3,
        delta: jax.Array,
    ) -> jaxlie.SE3:
        return jax.vmap(jaxlie.manifold.rplus)(pose, delta.reshape(nt, -1))

    # Custom SE3 variable to batch across multiple joint targets.
    # This is not to be confused with SE3Vars with ids, which we use here for timesteps.
    class BatchedSE3Var(  # pylint: disable=missing-class-docstring
        jaxls.Var[jaxlie.SE3],
        default_factory=lambda: jaxlie.SE3.identity((nt,)),
        retract_fn=batched_rplus,
        tangent_dim=jaxlie.SE3.tangent_dim * nt,
    ): ...

    # --- Define Variables ---
    traj_var = robot.joint_var_cls(jnp.arange(0, timesteps))
    traj_var_prev = robot.joint_var_cls(jnp.arange(0, timesteps - 1))
    traj_var_next = robot.joint_var_cls(jnp.arange(1, timesteps))
    pose_var = BatchedSE3Var(jnp.arange(0, timesteps))
    pose_var_prev = BatchedSE3Var(jnp.arange(0, timesteps - 1))
    pose_var_next = BatchedSE3Var(jnp.arange(1, timesteps))

    init_pose_vals = jaxlie.SE3(
        robot.forward_kinematics(prev_sols)[..., target_links, :]
    )

    # --- Define Costs ---
    factors: list[jaxls.Cost] = []  # Changed type hint to jaxls.Cost

    @jaxls.Cost.factory(name="SE3PoseMatchJointCost")
    def match_joint_to_pose_cost(
        vals: jaxls.VarValues,
        joint_var: jaxls.Var[jnp.ndarray],
        pose_var: BatchedSE3Var,
    ):
        joint_cfg = vals[joint_var]
        target_pose = vals[pose_var]
        Ts_joint_world = robot.forward_kinematics(joint_cfg)
        residual = (
            (jaxlie.SE3(Ts_joint_world[..., target_links, :])).inverse() @ (target_pose)
        ).log()
        return residual.flatten() * joint_pose_match_w

    @jaxls.Cost.factory(name="SE3SmoothnessCost")
    def pose_smoothness_cost(
        vals: jaxls.VarValues,
        pose_var: BatchedSE3Var,
        pose_var_prev: BatchedSE3Var,
    ):
        return (vals[pose_var].inverse() @ vals[pose_var_prev]).log().flatten() * 1.0

    @jaxls.Cost.factory(name="SE3PoseMatchCost")
    def pose_match_cost(
        vals: jaxls.VarValues,
        pose_var: BatchedSE3Var,
    ):
        logv = (vals[pose_var].inverse() @ target_poses).log()
        flat = jnp.reshape(logv, (-1,))
        one_block = jnp.stack(
            [
                w_track_pos,
                w_track_pos,
                w_track_pos,
                w_track_ori,
                w_track_ori,
                w_track_ori,
            ],
            axis=0,
        ).astype(flat.dtype)
        w_full = jnp.tile(one_block, (int(nt),))
        return (flat * w_full).flatten()

    @jaxls.Cost.factory(name="MatchStartPoseCost")
    def match_start_pose_cost(
        vals: jaxls.VarValues,
        joint_var: jaxls.Var[jnp.ndarray],
    ):
        return (vals[joint_var] - start_cfg).flatten() * start_pin_w

    # Add pose costs.
    factors.extend(
        [
            pose_match_cost(
                BatchedSE3Var(timesteps - 1),
            ),
            pose_smoothness_cost(
                pose_var_next,
                pose_var_prev,
            ),
        ]
    )

    # Need to constrain the start joint cfg.
    factors.append(match_start_pose_cost(robot.joint_var_cls(0)))

    # Add joint costs.
    # Technically we should add this as a constraint, but the augmented lagrangian formulation
    # requires us to perform multiple outer loop iterations to converge, which is slow. :(
    factors.extend(
        [
            match_joint_to_pose_cost(
                traj_var,
                pose_var,
            ),
            pk.costs.smoothness_cost(
                traj_var_prev,
                traj_var_next,
                weight=smooth_w,
            ),
            pk.costs.limit_velocity_cost(
                jax.tree.map(lambda x: x[None], robot),
                traj_var_prev,
                traj_var_next,
                weight=1.0,
                dt=dt,
            ),
            pk.costs.limit_cost(
                jax.tree.map(lambda x: x[None], robot),
                traj_var,
                weight=100.0,
            ),
            pk.costs.rest_cost(
                traj_var,
                rest_cfg_ref[None],
                weight=jnp.reshape(rest_weight_per_dof, (1, -1)),
            ),
            pk.costs.self_collision_cost(
                jax.tree.map(lambda x: x[None], robot),
                jax.tree.map(lambda x: x[None], robot_coll),
                traj_var,
                self_margin_v.reshape(()),
                self_weight_v.reshape(()),
            ),
        ]
    )
    if enable_acc and T >= 5:
        factors.append(
            pk.costs.five_point_acceleration_cost(
                robot.joint_var_cls(jnp.arange(2, T - 2)),
                robot.joint_var_cls(jnp.arange(4, T)),
                robot.joint_var_cls(jnp.arange(3, T - 1)),
                robot.joint_var_cls(jnp.arange(1, T - 3)),
                robot.joint_var_cls(jnp.arange(0, T - 4)),
                float(dt),
                acc_w.reshape(1),
            )
        )
    # One manipulability term per end-effector link.  Structurally identical costs are
    # merged in jaxls (see horizon PC/ESDF costs: ``traj_pointcloud_collision_horizon_residual``);
    # use ``manipulability_step_cost`` + unique ``_group_sep`` so two EEs are not stacked
    # into one cost (that would concatenate ``traj_var`` ids and break analyze / Jacobians).
    for i in range(nt):
        factors.append(
            manipulability_step_cost(
                jax.tree.map(lambda x: x[None], robot),
                traj_var,
                jnp.asarray([target_links[i]], dtype=jnp.int32),
                0.01,
                jnp.zeros((1, i + 1), dtype=jnp.float32),
            )
        )
    for oi, obs in enumerate(world_coll):
        factors.append(
            world_collision_step_cost(
                jax.tree.map(lambda x: x[None], robot),
                jax.tree.map(lambda x: x[None], robot_coll_env),
                traj_var,
                jax.tree.map(lambda x: x[None], obs),
                world_margin_v.reshape(()),
                world_weight_v.reshape(()),
                jnp.zeros((1, oi + 1), dtype=jnp.float32),
            )
        )

    if enable_pc:
        # Only ``traj_var`` in the Cost pytree; close over robot / ``pc_geom`` (see ESDF block).
        # When ``traj_var`` is batched over the horizon, jaxls ``vmap``s this residual once per
        # timestep, each time passing ``vals[joint_traj_var]`` of shape ``(dof,)`` — do not
        # index ``[t]`` along time here (that would slice the joint vector itself).
        @jaxls.Cost.factory(name="TrajPointcloudHorizonCost")
        def traj_pc_horizon_cost(
            vals: jaxls.VarValues,
            joint_traj_var: jaxls.Var[jax.Array],
        ):
            q = vals[joint_traj_var]
            return traj_pointcloud_collision_capped_flat_from_cfg(
                robot,
                robot_coll_env,
                q,
                pc_geom,
                float(pc_margin),
                pc_weight,
                float(pc_cap),
            )

        factors.append(traj_pc_horizon_cost(traj_var))
    if enable_esdf:
        @jaxls.Cost.factory(name="TrajEsdfHorizonCost")
        def traj_esdf_horizon_cost(
            vals: jaxls.VarValues,
            joint_traj_var: jaxls.Var[jax.Array],
        ):
            q = vals[joint_traj_var]
            return esdf_collision_flat_from_cfg(
                robot,
                robot_coll_env,
                q,
                esdf_grid,
                float(esdf_margin),
                esdf_weight,
            )

        factors.append(traj_esdf_horizon_cost(traj_var))

    solution = (
        jaxls.LeastSquaresProblem(factors, [traj_var, pose_var])
        .analyze()
        .solve(
            verbose=False,
            initial_vals=jaxls.VarValues.make(
                (traj_var.with_value(prev_sols), pose_var.with_value(init_pose_vals))
            ),
            termination=jaxls.TerminationConfig(
                max_iterations=int(max_iterations),
                early_termination=bool(early_termination),
            ),
        )
    )
    pose_traj = solution[pose_var]
    return (
        solution[traj_var],
        pose_traj.translation(),
        pose_traj.rotation().wxyz,
    )


# --- Diagnostics: RMS of each residual family along the solved joint trajectory ---
# Column order must stay stable for CSV / Viser tables.
RECDING_COST_BREAKDOWN_KEYS: tuple[str, ...] = (
    "smooth",  # joint smoothness; weight from eval kwargs (solver smooth_w)
    "vel_limit",  # limit_velocity, weight 1
    "limit",  # joint limits, weight 100
    "rest",  # per-joint (q - rest_cfg) * rest_weight; weights from GUI when passed
    "self_coll",  # margin/weight from eval kwargs (solver self_margin_v / self_weight_v)
    "world_0",  # margin/weight from eval kwargs
    "world_1",  # second world geom (if missing, zeros)
    "pointcloud",  # RMS of weighted capped PC residual (same as LSQ); not meters
    "esdf",  # ESDF residual RMS (disabled → 0)
    "manip_L",  # left EE manipulability residual, weight 0.01
    "manip_R",  # right EE
    "fk_pose_log",  # ||log(T_ee^{-1} T_target)|| RMS (unweighted se(3) log)
)


def _rms_vec(r: jnp.ndarray) -> jnp.ndarray:
    return jnp.sqrt(jnp.mean(r * r) + jnp.asarray(1e-12, dtype=r.dtype))


def _world_coll_rms(
    robot: pk.Robot,
    robot_coll: pk.collision.RobotCollision,
    q: jnp.ndarray,
    world_geom: pk.collision.CollGeom,
    margin: float,
    weight: float,
) -> jnp.ndarray:
    dist = robot_coll.compute_world_collision_distance(robot, q, world_geom)
    r = -(colldist_from_sdf(dist, margin) * weight).flatten()
    return _rms_vec(r)


@partial(
    jax.jit,
    static_argnames=(
        "dt",
        "pc_margin",
        "pc_cap",
        "esdf_margin",
        "enable_pc",
        "enable_esdf",
        "have_world_1",
    ),
)
def _receding_cost_breakdown_one_step(
    robot: pk.Robot,
    robot_coll: pk.collision.RobotCollision,
    robot_coll_env: pk.collision.RobotCollision,
    q_prev: jnp.ndarray,
    q: jnp.ndarray,
    dt: float,
    rest_pose: jnp.ndarray,
    rest_weight: jnp.ndarray,
    target_poses: jaxlie.SE3,
    target_links: jnp.ndarray,
    world0: pk.collision.CollGeom,
    world1: pk.collision.CollGeom,
    pc_geom: Sphere,
    pc_margin: float,
    pc_weight: jnp.ndarray,
    pc_cap: float,
    esdf_grid: ESDFGrid,
    esdf_margin: float,
    esdf_weight: jnp.ndarray,
    enable_pc: bool,
    enable_esdf: bool,
    have_world_1: bool,
    smooth_weight: float,
    self_margin: float,
    self_weight: float,
    world_margin: float,
    world_weight: float,
) -> jnp.ndarray:
    """Return shape ``(len(RECDING_COST_BREAKDOWN_KEYS),)`` RMS scalars for one edge (q_prev→q)."""
    sm = (q - q_prev) * jnp.asarray(smooth_weight, dtype=q.dtype)
    smooth_r = _rms_vec(sm)

    jv = (q - q_prev) / jnp.asarray(dt, dtype=q.dtype)
    vel_v = jnp.maximum(0.0, jnp.abs(jv) - robot.joints.velocity_limits)
    vel_r = _rms_vec(vel_v * 1.0)

    qeff = robot.joints.get_full_config(q)
    up = jnp.maximum(0.0, qeff - robot.joints.upper_limits_all)
    lo = jnp.maximum(0.0, robot.joints.lower_limits_all - qeff)
    lim_r = _rms_vec(jnp.concatenate([up, lo]) * 100.0)

    rest_r = _rms_vec((q - rest_pose) * rest_weight)

    sd = robot_coll.compute_self_collision_distance(robot, q)
    self_r = _rms_vec(-(colldist_from_sdf(sd, self_margin) * self_weight).flatten())

    w0 = _world_coll_rms(robot, robot_coll_env, q, world0, world_margin, world_weight)
    w1 = jnp.where(
        have_world_1,
        _world_coll_rms(robot, robot_coll_env, q, world1, world_margin, world_weight),
        jnp.asarray(0.0, dtype=q.dtype),
    )

    def _pc() -> jnp.ndarray:
        r = traj_pointcloud_collision_capped_flat_from_cfg(
            robot, robot_coll_env, q, pc_geom, pc_margin, pc_weight, pc_cap
        )
        return _rms_vec(r)

    pc_r = jax.lax.cond(enable_pc, _pc, lambda: jnp.asarray(0.0, dtype=q.dtype))

    def _esdf() -> jnp.ndarray:
        r = esdf_collision_flat_from_cfg(
            robot, robot_coll_env, q, esdf_grid, esdf_margin, esdf_weight
        )
        return _rms_vec(r)

    es_r = jax.lax.cond(enable_esdf, _esdf, lambda: jnp.asarray(0.0, dtype=q.dtype))

    m0 = (1.0 / (_compute_manip_yoshikawa(q, robot, target_links[0]) + 1e-6)) * 0.01
    m1 = (1.0 / (_compute_manip_yoshikawa(q, robot, target_links[1]) + 1e-6)) * 0.01

    Ts = jaxlie.SE3(robot.forward_kinematics(q)[..., target_links, :])
    logv = (Ts.inverse() @ target_poses).log().flatten()
    fk_r = _rms_vec(logv)

    return jnp.stack(
        [smooth_r, vel_r, lim_r, rest_r, self_r, w0, w1, pc_r, es_r, m0, m1, fk_r],
        axis=0,
    )


_CLEAR_SENTINEL = 1.0e3


def _min_esdf_clearance_query(
    robot: pk.Robot,
    robot_coll: pk.collision.RobotCollision,
    q: jnp.ndarray,
    esdf_grid: ESDFGrid,
) -> jnp.ndarray:
    """Minimum raw SDF sample (negative ⇒ inside obstacle in grid sense)."""
    from pyroki.collision._geometry import Capsule

    coll = robot_coll.at_config(robot, q)
    if isinstance(coll, Capsule):
        n_seg = 5
        spheres = coll.decompose_to_spheres(n_seg)
        ctr = spheres.pose.translation()
        batch_axes = spheres.get_batch_axes()
        flat = ctr.reshape(-1, 3)
        d_flat = esdf_grid.query(flat)
        d_shaped = d_flat.reshape(batch_axes)
        dists = jnp.min(d_shaped, axis=0)
    else:
        centers = coll.pose.translation()
        dists = esdf_grid.query(centers)
    return jnp.min(dists.reshape(-1))


@partial(
    jax.jit,
    static_argnames=("enable_pc", "enable_esdf", "have_world_1"),
)
def _receding_clearance_one_step(
    robot: pk.Robot,
    robot_coll: pk.collision.RobotCollision,
    robot_coll_env: pk.collision.RobotCollision,
    q: jnp.ndarray,
    world0: pk.collision.CollGeom,
    world1: pk.collision.CollGeom,
    pc_geom: Sphere,
    esdf_grid: ESDFGrid,
    enable_pc: bool,
    enable_esdf: bool,
    have_world_1: bool,
) -> jnp.ndarray:
    """Per configuration: ``[min_self, min_w0, min_w1, min_pc, min_esdf]`` signed clearances.

    Positive = separated; negative = geometric penetration. Disabled PC/ESDF/world1
    channels return ``_CLEAR_SENTINEL`` so they do not trigger false positives.
    """
    sd = robot_coll.compute_self_collision_distance(robot, q)
    m_self = jnp.min(sd)
    d0 = robot_coll_env.compute_world_collision_distance(robot, q, world0)
    m_w0 = jnp.min(d0)
    m_w1 = jnp.where(
        have_world_1,
        jnp.min(robot_coll_env.compute_world_collision_distance(robot, q, world1)),
        jnp.asarray(_CLEAR_SENTINEL, dtype=q.dtype),
    )
    m_pc = jax.lax.cond(
        enable_pc,
        lambda: jnp.min(robot_coll_env.compute_world_collision_distance(robot, q, pc_geom)),
        lambda: jnp.asarray(_CLEAR_SENTINEL, dtype=q.dtype),
    )
    m_es = jax.lax.cond(
        enable_esdf,
        lambda: _min_esdf_clearance_query(robot, robot_coll_env, q, esdf_grid),
        lambda: jnp.asarray(_CLEAR_SENTINEL, dtype=q.dtype),
    )
    return jnp.stack([m_self, m_w0, m_w1, m_pc, m_es], axis=0)


RECDING_CLEARANCE_KEYS: tuple[str, ...] = (
    "self_pairs",
    "world_0",
    "world_1",
    "pointcloud",
    "esdf",
)


def eval_receding_horizon_cost_breakdown(
    robot: pk.Robot,
    robot_coll: pk.collision.RobotCollision,
    world_coll: Sequence[pk.collision.CollGeom],
    q_traj: onp.ndarray,
    q_edge_start: onp.ndarray,
    dt: float,
    target_positions: onp.ndarray,
    target_wxyzs: onp.ndarray,
    target_link_names: Sequence[str],
    *,
    pointcloud_geom: Sphere | None,
    pc_margin: float,
    pc_weight: float,
    pc_cap: float,
    esdf_grid: ESDFGrid | None,
    esdf_margin: float,
    esdf_weight: float,
    robot_coll_env: pk.collision.RobotCollision | None = None,
    rest_cfg: onp.ndarray | None = None,
    rest_weight: onp.ndarray | None = None,
    smooth_weight: float = 10.0,
    self_margin: float = 0.02,
    self_weight: float = 10.0,
    world_margin: float = 0.1,
    world_weight: float = 20.0,
) -> tuple[dict[str, onp.ndarray], dict[str, float], dict[str, float | bool]]:
    """Evaluate **RMS residual magnitude** per cost family at each horizon step.

    Mirrors the **same scalar weights** inside ``_solve_online_planning_jax`` for smoothness,
    velocity (1), limits (100), self / world soft collision, manipulability (0.01 per EE),
    point cloud / ESDF from arguments. Pass ``smooth_weight``, ``self_margin`` /
    ``self_weight``, ``world_margin``, ``world_weight`` to match the solver hyperparameters
    used for that rollout. The **rest** row uses the same per-joint ``rest_weight`` as the
    solver when passed; otherwise uniform ``0.01``.

    ``rest_cfg`` / ``rest_weight`` (optional): same semantics as
    ``solve_online_planning_multi_targets`` for the **rest** row; when ``rest_weight`` is
    ``None``, uses uniform ``0.01`` per joint in the diagnostic.

    ``q_traj`` is the **post-solve** slice returned by ``solve_online_planning_multi_targets``
    (first waypoint dropped). ``q_edge_start`` must be the ``start_cfg`` passed into the
    solver (pinned start), used for the first smooth / velocity pair with ``q_traj[0]``.

    ``robot_coll_env`` (keyword-only): optional subset model for world / point cloud /
    ESDF residual diagnostics; defaults to ``robot_coll``.

    Returns
    -------
    per_step
        Mapping name → ``(H,)`` array (one RMS scalar per horizon index).
    agg
        ``mean_*`` and ``max_*`` summaries per name for quick tables.
    collision
        For each clearance channel: ``horizon_min_clear_<name>`` (worst signed distance
        over the horizon; **negative means geometric penetration**) and
        ``any_penetration_<name>``. Plus ``any_penetration_enabled`` if any *active*
        channel penetrates. Disabled PC/ESDF (or missing second world) use a sentinel
        clearance and report **no** penetration for that channel.
    """
    q_tr = onp.asarray(q_traj, dtype=onp.float32)
    q0 = onp.asarray(q_edge_start, dtype=onp.float32)
    if q_tr.ndim != 2:
        raise ValueError(f"q_traj must be (H, dof), got {q_tr.shape}")
    h = int(q_tr.shape[0])
    if h == 0:
        empty = {k: onp.zeros((0,), dtype=onp.float32) for k in RECDING_COST_BREAKDOWN_KEYS}
        return empty, {}, {}

    t_idx = [robot.links.names.index(str(n)) for n in target_link_names]
    target_poses = jaxlie.SE3(
        jnp.concatenate(
            [jnp.asarray(target_wxyzs), jnp.asarray(target_positions)],
            axis=-1,
        )
    )
    tl = jnp.asarray(t_idx, dtype=jnp.int32)

    dof = int(q_tr.shape[1])
    if rest_cfg is None:
        rest_pose = jnp.asarray(robot.joint_var_cls.default_factory(), dtype=jnp.float32).reshape(
            -1
        )
    else:
        rest_pose = jnp.asarray(rest_cfg, dtype=jnp.float32).reshape(-1)
        if rest_pose.shape != (dof,):
            raise ValueError(f"rest_cfg must have shape ({dof},); got {tuple(rest_pose.shape)}")

    if rest_weight is None:
        rest_w_diag = jnp.full((dof,), 0.01, dtype=jnp.float32)
    else:
        rest_w_diag = jnp.asarray(rest_weight, dtype=jnp.float32).reshape(-1)
        if rest_w_diag.shape != (dof,):
            raise ValueError(
                f"rest_weight must have shape ({dof},); got {tuple(rest_w_diag.shape)}"
            )

    w0 = world_coll[0]
    have_w1 = len(world_coll) > 1
    w1 = world_coll[1] if have_w1 else world_coll[0]

    if pointcloud_geom is None:
        pc_g = Sphere.from_center_and_radius(
            center=jnp.zeros((1, 3), dtype=jnp.float32),
            radius=jnp.zeros((1,), dtype=jnp.float32),
        )
    else:
        pc_g = pointcloud_geom
    if esdf_grid is None:
        esdf_t = ESDFGrid(
            origin=jnp.zeros((3,), dtype=jnp.float32),
            voxel_size=1.0,
            data=jnp.zeros((2, 2, 2), dtype=jnp.float32),
        )
    else:
        esdf_t = esdf_grid

    en_pc = bool(pointcloud_geom is not None and float(pc_weight) > 0.0)
    en_es = bool(esdf_grid is not None and float(esdf_weight) > 0.0)

    coll_env = robot_coll_env if robot_coll_env is not None else robot_coll

    q_prevs = onp.concatenate([q0[None, :], q_tr[:-1, :]], axis=0)

    rows = jax.vmap(
        lambda qp, qc: _receding_cost_breakdown_one_step(
            robot,
            robot_coll,
            coll_env,
            qp,
            qc,
            float(dt),
            rest_pose,
            rest_w_diag,
            target_poses,
            tl,
            w0,
            w1,
            pc_g,
            float(pc_margin),
            jnp.asarray(pc_weight, dtype=jnp.float32),
            float(pc_cap),
            esdf_t,
            float(esdf_margin),
            jnp.asarray(esdf_weight, dtype=jnp.float32),
            en_pc,
            en_es,
            bool(have_w1),
            float(smooth_weight),
            float(self_margin),
            float(self_weight),
            float(world_margin),
            float(world_weight),
        ),
        in_axes=(0, 0),
    )(jnp.asarray(q_prevs), jnp.asarray(q_tr))
    rows_np = onp.array(rows)

    clear_rows = jax.vmap(
        lambda qc: _receding_clearance_one_step(
            robot,
            robot_coll,
            coll_env,
            qc,
            w0,
            w1,
            pc_g,
            esdf_t,
            en_pc,
            en_es,
            bool(have_w1),
        )
    )(jnp.asarray(q_tr))
    clear_np = onp.array(clear_rows)

    per_step: dict[str, onp.ndarray] = {
        k: rows_np[:, i] for i, k in enumerate(RECDING_COST_BREAKDOWN_KEYS)
    }
    agg: dict[str, float] = {}
    for i, k in enumerate(RECDING_COST_BREAKDOWN_KEYS):
        col = rows_np[:, i]
        agg[f"mean_{k}"] = float(onp.mean(col))
        agg[f"max_{k}"] = float(onp.max(col))

    collision: dict[str, float | bool] = {}
    any_enabled = False
    for i, ck in enumerate(RECDING_CLEARANCE_KEYS):
        col = clear_np[:, i]
        worst = float(onp.min(col))
        penetr = bool(onp.any(col < 0.0))
        collision[f"horizon_min_clear_{ck}"] = worst
        collision[f"any_penetration_{ck}"] = penetr
        active = (
            (ck == "self_pairs")
            or (ck == "world_0")
            or (ck == "world_1" and have_w1)
            or (ck == "pointcloud" and en_pc)
            or (ck == "esdf" and en_es)
        )
        if active and penetr:
            any_enabled = True
    collision["any_penetration_enabled"] = any_enabled

    return per_step, agg, collision
