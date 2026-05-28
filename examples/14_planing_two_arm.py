"""Dual-arm WBC-style example: Viser GUI, SHM I/O, optional point cloud / RViz, MPC or IK.

Setup (YAML, URDF, ROS joint map, point-cloud stack) lives in ``two_arm_14_setup.py``.
The main loop below handles SHM state, planner ticks, command rate limiting, and Viser.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any
import math
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from types import SimpleNamespace

_EXAMPLES_DIR = Path(__file__).resolve().parent
# Always prefer this script's examples/ dir (even if PYTHONPATH already lists it elsewhere).
_examples_dir_s = str(_EXAMPLES_DIR)
while _examples_dir_s in sys.path:
    sys.path.remove(_examples_dir_s)
sys.path.insert(0, _examples_dir_s)

import jax
import jax.numpy as jnp
import numpy as np

import pyroki as pk
from pyroki.collision import HalfSpace, Sphere
import pyroki_snippets as pks
import two_arm_viser_gui as _two_arm_viser_gui
from two_arm_viser_gui import create_two_arm_viser_gui
from two_arm_joint_plot import JointTimeseriesPlotGui
from pointcloud_obstacle import PointCloudObstacleField

import os
from shm_joint_cmd import (
    ShmJointCmdWriter,
    ShmJointStateReader,
    DEFAULT_SHM_NAME,
    DEFAULT_SHM_STATE_NAME,
)

from two_arm_async_planner import build_planner_snapshot, run_planner_snapshot
from two_arm_14_setup import (
    build_mpc_preset,
    build_pc_cfg,
    build_robot_collision,
    cfg_get,
    load_config,
    load_fa_w2_urdf_and_robot,
    parse_ros_joint_layout,
    parse_self_collision_pairs,
    resolve_robot_collision_for_env,
    setup_pointcloud_stack,
)

_FK_CACHE: dict = {}

DT_DEFAULT = 0.1
HORIZON_DEFAULT = 3
PRINT_TRACKING_DEFAULT = True
PRINT_EVERY_DEFAULT = 20


def _maybe_block_until_ready(x):
    try:
        return jax.block_until_ready(x)
    except Exception:
        return x


def _smoothstep01(x: float) -> float:
    """Hermite ease 0→1 (zero derivative at endpoints)."""
    t = float(np.clip(x, 0.0, 1.0))
    return t * t * (3.0 - 2.0 * t)


def _traj_knot_velocity(traj: np.ndarray, idx: int, dt_seg: float) -> np.ndarray:
    """Central difference joint velocity (rad/s) at knot ``idx``."""
    t = np.asarray(traj, dtype=np.float64)
    h = int(t.shape[0])
    ii = int(np.clip(idx, 0, h - 1))
    dt = float(max(1e-9, dt_seg))
    if h < 2:
        return np.zeros_like(t[0], dtype=np.float64)
    if ii <= 0:
        return (t[1] - t[0]) / dt
    if ii >= h - 1:
        return (t[h - 1] - t[h - 2]) / dt
    return (t[ii + 1] - t[ii - 1]) / (2.0 * dt)


def _hermite_interp_segment(
    q0: np.ndarray,
    q1: np.ndarray,
    v0: np.ndarray,
    v1: np.ndarray,
    alpha: float,
    dt_seg: float,
) -> np.ndarray:
    """Cubic Hermite between two joint knots (C¹ at endpoints when v0/v1 consistent)."""
    s = float(np.clip(alpha, 0.0, 1.0))
    T = float(max(1e-9, dt_seg))
    h00 = 2.0 * s**3 - 3.0 * s**2 + 1.0
    h10 = s**3 - 2.0 * s**2 + s
    h01 = -2.0 * s**3 + 3.0 * s**2
    h11 = s**3 - s**2
    q0 = np.asarray(q0, dtype=np.float64)
    q1 = np.asarray(q1, dtype=np.float64)
    v0 = np.asarray(v0, dtype=np.float64)
    v1 = np.asarray(v1, dtype=np.float64)
    return (h00 * q0 + h10 * v0 * T + h01 * q1 + h11 * v1 * T).astype(np.float64, copy=False)


def _rate_limit_step(q_curr: np.ndarray, q_target: np.ndarray, max_step: np.ndarray) -> np.ndarray:
    """Per-joint step limiter: q_next = q_curr + clip(q_target-q_curr, -max_step, +max_step)."""
    q_curr = np.asarray(q_curr, dtype=np.float64)
    q_target = np.asarray(q_target, dtype=np.float64)
    ms = np.asarray(max_step, dtype=np.float64)
    dq = q_target - q_curr
    dq = np.clip(dq, -ms, ms)
    return q_curr + dq


def fk_pose7_cached(robot: pk.Robot, q_np: np.ndarray, link_idx: int) -> np.ndarray:
    """JIT + cache FK: return pose7 [wxyz, xyz] for one link."""
    key = (id(robot), int(link_idx))
    fn = _FK_CACHE.get(key)
    if fn is None:

        @jax.jit
        def _pose7(q):
            T = robot.forward_kinematics(q[None, :])[0]
            return T[link_idx, :]

        fn = _pose7
        _FK_CACHE[key] = fn
    return np.array(_maybe_block_until_ready(fn(jnp.asarray(q_np))))


def _quat_angle_deg(wxyz_a: np.ndarray, wxyz_b: np.ndarray) -> float:
    """Small helper for orientation error magnitude in degrees."""
    a = np.asarray(wxyz_a, dtype=np.float64).reshape(4)
    b = np.asarray(wxyz_b, dtype=np.float64).reshape(4)
    # Normalize (robust to drift).
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na > 1e-12:
        a = a / na
    if nb > 1e-12:
        b = b / nb
    dot = float(abs(np.dot(a, b)))
    dot = float(np.clip(dot, -1.0, 1.0))
    ang = 2.0 * math.acos(dot)
    return float(ang * 180.0 / math.pi)


def _assign_ik_targets_from_pose7(
    gui: Any, left_pose7: np.ndarray, right_pose7: np.ndarray
) -> None:
    try:
        gui.ik_target_left.position = tuple(map(float, left_pose7[4:7]))
        gui.ik_target_left.wxyz = tuple(map(float, left_pose7[0:4]))
        gui.ik_target_right.position = tuple(map(float, right_pose7[4:7]))
        gui.ik_target_right.wxyz = tuple(map(float, right_pose7[0:4]))
    except Exception:
        pass


def _snap_ik_targets_to_cfg(
    gui: Any,
    robot: pk.Robot,
    q: np.ndarray,
    left_eef_idx: int,
    right_eef_idx: int,
) -> None:
    _assign_ik_targets_from_pose7(
        gui,
        fk_pose7_cached(robot, q, left_eef_idx),
        fk_pose7_cached(robot, q, right_eef_idx),
    )


def _q_from_joint_sliders(robot: pk.Robot, gui: Any) -> np.ndarray:
    q = np.asarray(robot.joint_var_cls.default_factory(), dtype=np.float64).copy()
    for name, slider in gui.all_joint_sliders.items():
        q[gui.full_name_to_idx[name]] = float(slider.value)
    return q


def _viz_pc_obstacles(gui: Any, pc_field: PointCloudObstacleField) -> None:
    """Render active point-cloud obstacle markers in the viser scene.

    Point size is ``2 * obstacle_radius * viser_pc_point_scale`` (see YAML); collision
    still uses ``obstacle_radius`` only.
    """
    # Drawing a point cloud every viz tick can be expensive. We throttle updates:
    # - only redraw when the pointcloud snapshot changes
    # - and at most ~5 Hz (configurable via env)
    hz = float(os.environ.get("PYROKI_PC_VIZ_HZ", "5.0"))
    hz = float(np.clip(hz, 0.5, 60.0))
    min_dt = 1.0 / hz
    now = time.perf_counter()

    last_t = float(getattr(gui, "_pc_viz_last_t", 0.0))
    last_uc = int(getattr(gui, "_pc_viz_last_update_count", -1))
    if (now - last_t) < min_dt and pc_field.update_count == last_uc:
        return
    setattr(gui, "_pc_viz_last_t", now)
    setattr(gui, "_pc_viz_last_update_count", int(pc_field.update_count))

    n = pc_field.n_active
    if n == 0:
        try:
            gui.server.scene.remove_by_name("/pc_obstacles")
        except Exception:
            pass
        return
    with pc_field._lock:
        centers = pc_field._centers[:n].copy()
    r = float(pc_field.obstacle_radius)
    scale = float(getattr(gui, "_pc_viz_point_scale", 0.40))
    scale = float(np.clip(scale, 0.05, 2.0))
    point_size = float(np.clip(r * 2.0 * scale, 0.002, 0.25))
    try:
        # Cache colors to avoid reallocating every redraw.
        col = getattr(gui, "_pc_viz_color_cache", None)
        if (col is None) or (getattr(col, "shape", None) != (n, 3)):
            col = np.tile(np.array([255, 80, 0], dtype=np.uint8), (n, 1))
            setattr(gui, "_pc_viz_color_cache", col)
        gui.server.scene.add_point_cloud(
            "/pc_obstacles",
            points=centers,
            colors=col,
            point_size=point_size,
        )
    except Exception:
        pass


def main():
    # Optional: force JAX backend (helps avoid GPU Triton/XLA stalls on some setups).
    # Must be set before the first compiled computation runs.
    try:
        forced = os.environ.get("PYROKI_JAX_PLATFORM", "").strip().lower()
        if forced in ("cpu", "gpu"):
            jax.config.update("jax_platform_name", forced)
            print(f"[pyroki] JAX platform forced via PYROKI_JAX_PLATFORM={forced!r}")
    except Exception:
        pass
    # jaxls logs one INFO line per analyze(); silence unless PYROKI_JAXLS_LOG=1.
    if os.environ.get("PYROKI_JAXLS_LOG", "").strip() != "1":
        try:
            from loguru import logger as _loguru_logger

            for _pat in ("jaxls", "jaxls._problem", "jaxls._py310._problem"):
                _loguru_logger.disable(_pat)
        except Exception:
            pass
    try:
        print(f"[pyroki] using two_arm_viser_gui from: {_two_arm_viser_gui.__file__}")
    except Exception:
        pass
    cfg = load_config()

    try:
        gpu_devices = jax.devices("gpu")
        if gpu_devices:
            jax.config.update("jax_default_device", gpu_devices[0])
    except RuntimeError:
        pass
    if os.environ.get("PYROKI_QUIET", "").strip() != "1":
        print("JAX backend:", jax.default_backend(), "| devices:", [str(d) for d in jax.devices()])
        try:
            port = os.environ.get("PYROKI_VISER_PORT", "").strip() or "8080"
            print(f"[pyroki] viser port (PYROKI_VISER_PORT) = {port}")
        except Exception:
            pass

    # ----- Robot (URDF + collision + ROS joint map); see two_arm_14_setup -----
    urdf_base, robot, _workspace_root = load_fa_w2_urdf_and_robot()
    robot_coll_full = build_robot_collision(
        urdf_base,
        parse_self_collision_pairs(cfg),
        cfg=cfg,
        workspace_root=_workspace_root,
    )
    robot_coll_env = resolve_robot_collision_for_env(
        robot_coll_full, cfg_get(cfg, ("collision", "world_query_link_patterns"), None)
    )
    _dbg_self_pairs = bool(cfg_get(cfg, ("collision", "debug_self_collision_pairs"), False))
    _dbg_self_pairs_top_k = int(cfg_get(cfg, ("collision", "debug_self_collision_pairs_top_k"), 30))
    _dbg_self_pairs_cost_only = bool(
        cfg_get(cfg, ("collision", "debug_self_collision_pairs_cost_only"), False)
    )

    actuated_names = list(robot.joints.actuated_names)
    full_name_to_idx = {n: i for i, n in enumerate(actuated_names)}

    rjl = parse_ros_joint_layout(cfg, full_name_to_idx)
    ROS_JOINT_NAMES = list(rjl.ros_joint_names)
    ros_idx_arr = rjl.ros_idx_arr
    ros_k = rjl.ros_k
    ros_valid = rjl.ros_valid
    ros_body_names = list(rjl.ros_body_names)
    ros_left_names = list(rjl.ros_left_names)
    ros_right_names = list(rjl.ros_right_names)
    ros_body_indices = list(rjl.ros_body_indices)
    ros_left_indices = list(rjl.ros_left_indices)
    ros_right_indices = list(rjl.ros_right_indices)

    # ----- MPC preset + point-cloud / RViz stack -----
    MPC_PRESET = build_mpc_preset(cfg, dt_default=DT_DEFAULT, horizon_default=HORIZON_DEFAULT)
    PC_CFG = build_pc_cfg(cfg)
    pc_rt = setup_pointcloud_stack(PC_CFG)
    pc_field = pc_rt.pc_field
    esdf_field = pc_rt.esdf_field
    _pc_zmq_receiver = pc_rt.zmq_receiver
    _pc_sim_injector = pc_rt.sim_injector
    _rviz_pc_pub = pc_rt.rviz_pc_pub

    MAX_HORIZON, dt = int(MPC_PRESET["horizon"]), float(MPC_PRESET["dt"])
    mpc_solver_is_ik = str(MPC_PRESET.get("solver", "ik")).strip().lower() == "ik"
    left_eef_idx_full = robot.links.names.index("left_eef")
    right_eef_idx_full = robot.links.names.index("right_eef")

    upright_link_name = None
    for cand in ("body_link4", "body_link3", "body_link2", "body_link1", "body_base", "base_link"):
        if cand in robot.links.names:
            upright_link_name = cand
            break

    # ----- SHM: optional block until first joint_state for q0_full -----
    shm_state_reader = None
    shm_state_name = os.environ.get(
        "PYROKI_SHM_STATE_NAME",
        str(cfg_get(cfg, ("shm", "state_name"), DEFAULT_SHM_STATE_NAME)),
    )
    shm_state_want_read = bool(cfg_get(cfg, ("shm", "state_read_enable"), True)) or (
        os.environ.get("PYROKI_SHM_STATE_READ", "").strip() == "1"
    )
    if shm_state_want_read:
        print(f"[pyroki] SHM state reader requested: name={shm_state_name!r} (will block until first frame)")
        next_retry = time.perf_counter()
        while True:
            if shm_state_reader is None and time.perf_counter() >= next_retry:
                next_retry = time.perf_counter() + 0.5
                try:
                    shm_state_reader = ShmJointStateReader(name=shm_state_name)
                except Exception:
                    shm_state_reader = None
            if shm_state_reader is not None:
                out = shm_state_reader.read()
                if out is not None:
                    _seq0, _t_ns0, payload = out
                    q_meas = np.asarray(payload, dtype=np.float64, order="C")
                    if q_meas.shape[0] >= ros_k.shape[0]:
                        q0_full = np.asarray(robot.joint_var_cls.default_factory(), dtype=np.float64)
                        ok = ros_valid & np.isfinite(q_meas[: ros_k.shape[0]])
                        if bool(np.any(ok)):
                            q0_full[ros_idx_arr[ok]] = q_meas[ros_k[ok]]
                            print("[pyroki] got first SHM state frame; initial pose synchronized.")
                            break
            time.sleep(0.01)
    else:
        q0_full = np.asarray(robot.joint_var_cls.default_factory(), dtype=np.float64)

    init_left_pose7 = fk_pose7_cached(robot, q0_full, left_eef_idx_full)
    init_right_pose7 = fk_pose7_cached(robot, q0_full, right_eef_idx_full)

    plane_coll = HalfSpace.from_point_and_normal(
        np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])
    )

    # ----- Viser -----
    gui = create_two_arm_viser_gui(
        urdf_base=urdf_base,
        robot=robot,
        full_joint_names=actuated_names,
        full_name_to_idx=full_name_to_idx,
        len_traj=MAX_HORIZON,
        init_left_pos=tuple(init_left_pose7[4:7]),
        init_left_wxyz=tuple(init_left_pose7[0:4]),
        init_right_pos=tuple(init_right_pose7[4:7]),
        init_right_wxyz=tuple(init_right_pose7[0:4]),
        dt=dt,
        print_tracking_default=PRINT_TRACKING_DEFAULT,
        print_every_default=PRINT_EVERY_DEFAULT,
        track_pos_weight_initial=float(MPC_PRESET["track_pos_weight"]),
        track_ori_weight_initial=float(MPC_PRESET["track_ori_weight"]),
        smooth_weight_initial=float(MPC_PRESET["smooth_weight"]),
        acceleration_weight_initial=float(MPC_PRESET.get("acceleration_weight", 0.0)),
        self_margin_initial=float(MPC_PRESET["self_margin"]),
        self_weight_initial=float(MPC_PRESET["self_weight"]),
        self_cap_initial=float(MPC_PRESET["self_cap"]),
        world_margin_initial=float(MPC_PRESET["world_margin"]),
        world_weight_initial=float(MPC_PRESET["world_weight"]),
        world_cap_initial=float(MPC_PRESET["world_cap"]),
        pyroki_capsule_viz_initial=str(
            cfg_get(cfg, ("collision", "viser_pyroki_capsules"), "Off")
        ),
        playback_speed_initial=float(cfg_get(cfg, ("rates", "playback_speed"), 1.0)),
        cmd_qd_scale_initial=float(cfg_get(cfg, ("rates", "qd_scale"), 0.32)),
        servo_tau_initial=float(cfg_get(cfg, ("planner", "servo_tau_s"), 0.10)),
    )
    setattr(gui, "_pc_viz_point_scale", float(PC_CFG.get("viser_pc_point_scale", 0.40)))
    setattr(gui, "_pyroki_capsule_robot", robot)
    setattr(gui, "_pyroki_capsule_coll_full", robot_coll_full)
    setattr(gui, "_pyroki_capsule_coll_env", robot_coll_env)
    try:
        gui.planner_run_handle.value = False
    except Exception:
        pass

    _plot_joint_names = cfg_get(cfg, ("debug", "plot_joint_names"), ["left_joint4"])
    if isinstance(_plot_joint_names, str):
        _plot_joint_names = [_plot_joint_names]
    joint_timeseries_plot = JointTimeseriesPlotGui.attach(
        gui.server,
        full_name_to_idx,
        joint_names=list(_plot_joint_names),
        enabled=bool(cfg_get(cfg, ("debug", "joint_timeseries"), True)),
        history_s=float(cfg_get(cfg, ("debug", "joint_history_s"), 30.0)),
        uplot_aspect=float(cfg_get(cfg, ("debug", "plot_uplot_aspect"), 1.0)),
        matplotlib_figscale=float(cfg_get(cfg, ("debug", "plot_matplotlib_figscale"), 1.55)),
    )

    # SHM cmd writer:
    # - Do NOT create the SHM segment unless planner is enabled (otherwise the C++ bridge
    #   will publish stale cmds at 100Hz and it looks like we're "sending" even when idle).
    # - When planner is disabled, close+unlink by default so the bridge has nothing to read.
    shm_writer = None
    shm_cmd_enable = bool(cfg_get(cfg, ("shm", "cmd_enable"), True))
    shm_cmd_name = str(cfg_get(cfg, ("shm", "cmd_name"), DEFAULT_SHM_NAME))
    shm_cmd_name_effective = os.environ.get("PYROKI_SHM_NAME", shm_cmd_name)
    shm_cmd_unlink_on_stop = os.environ.get("PYROKI_SHM_CMD_UNLINK_ON_STOP", "1").strip() != "0"
    if shm_cmd_enable:
        print(
            f"[pyroki] SHM cmd configured: name={shm_cmd_name_effective!r} (will create when planner enabled)"
        )
        # If a previous run left the SHM segment around, the C++ bridge will keep
        # publishing stale commands even when planner is disabled. Clean it up on startup.
        if shm_cmd_unlink_on_stop:
            try:
                _tmp = ShmJointCmdWriter(name=str(shm_cmd_name_effective), create=False)
                _tmp.close()
                _tmp.unlink()
                print(f"[pyroki] cleaned stale SHM cmd segment: {str(shm_cmd_name_effective)!r}")
            except FileNotFoundError:
                pass
            except Exception:
                # Best-effort: don't prevent startup.
                pass

    # SHM state reader is created above (if enabled). Main loop reconnects if needed.
    shm_state_next_retry_t = time.perf_counter()
    shm_state_last_connect_err: str | None = None

    # GUI I/O status state.
    last_meas_t = 0.0
    last_cmd_t = 0.0
    last_meas_seq: int | None = None
    last_meas_seq_ok: bool = True
    last_meas_src = "shm" if shm_state_want_read else "none"
    last_cmd_sink = "shm" if shm_writer is not None else "none"

    meas_warn_stale_s = 0.25
    shm_state_start_t = time.perf_counter()
    shm_state_startup_grace_s = float(os.environ.get("PYROKI_SHM_STATE_STARTUP_GRACE_S", "5.0"))
    shm_state_max_stale_s = float(os.environ.get("PYROKI_SHM_STATE_MAX_STALE_S", "0.5"))

    q_state_prev = np.asarray(q0_full, dtype=np.float64).copy()

    # Home presets are required in YAML.
    def _load_home_table(key: str) -> dict[int, np.ndarray]:
        out: dict[int, np.ndarray] = {}
        raw = cfg_get(cfg, ("home", key), {})
        if not isinstance(raw, dict):
            return out
        for k, v in raw.items():
            try:
                out[int(k)] = np.asarray(v, dtype=np.float64).copy()
            except Exception:
                continue
        return out

    HOME_ARMS = _load_home_table("arms")
    HOME_BODY = _load_home_table("body")
    if (not HOME_ARMS) or (not HOME_BODY):
        raise RuntimeError("Home presets missing in YAML. Expected `home.arms` and `home.body`.")

    left_arm_names = ros_left_names
    right_arm_names = ros_right_names
    body_names = ros_body_names

    def _home_cfg_from_preset(preset: int, q_base: np.ndarray) -> np.ndarray:
        preset_i = int(np.clip(int(preset), 1, 4))
        q = np.asarray(q_base, dtype=np.float64).copy()
        a = HOME_ARMS[preset_i]
        b = HOME_BODY[preset_i]
        if len(left_arm_names) >= 7:
            for i, n in enumerate(left_arm_names[:7]):
                q[full_name_to_idx[n]] = float(a[i])
        if len(right_arm_names) >= 7:
            for i, n in enumerate(right_arm_names[:7]):
                q[full_name_to_idx[n]] = float(a[7 + i])
        for i, n in enumerate(body_names[:4]):
            q[full_name_to_idx[n]] = float(b[i])
        return q

    # Home controls are disabled in the GUI (keep internal state inert).

    sol_traj_prev = np.array(robot.joint_var_cls.default_factory()[None].repeat(MAX_HORIZON, axis=0))
    q_cmd_prev = np.asarray(q0_full, dtype=np.float64).copy()

    home_active = False
    prev_home_active = False

    # Nominal posture anchor should start from the measured state (q_state sync),
    # not from a home preset.
    rest_cfg_anchor = np.asarray(q_cmd_prev, dtype=np.float64).copy()

    def reset_tracking_targets() -> None:
        for attr in ("_last_raw_lp", "_last_raw_lq", "_last_raw_rp", "_last_raw_rq"):
            if hasattr(gui, attr):
                delattr(gui, attr)

    sol_pos_left = np.zeros((MAX_HORIZON, 3), dtype=float)
    sol_wxyz_left = np.zeros((MAX_HORIZON, 4), dtype=float)
    sol_pos_right = np.zeros((MAX_HORIZON, 3), dtype=float)
    sol_wxyz_right = np.zeros((MAX_HORIZON, 4), dtype=float)

    control_hz = float(os.environ.get("PYROKI_CONTROL_HZ", cfg_get(cfg, ("rates", "control_hz"), 100.0)))
    _cmd_hz_env = os.environ.get("PYROKI_CMD_HZ", "").strip()
    if _cmd_hz_env:
        try:
            cmd_hz = float(np.clip(float(_cmd_hz_env), 1.0, 1000.0))
        except ValueError:
            cmd_hz = float(control_hz)
    else:
        _cfg_cmd_hz = cfg_get(cfg, ("rates", "cmd_hz"), None)
        cmd_hz = (
            float(control_hz)
            if _cfg_cmd_hz is None
            else float(np.clip(float(_cfg_cmd_hz), 1.0, 1000.0))
        )
    planner_hz = float(os.environ.get("PYROKI_PLANNER_HZ", cfg_get(cfg, ("rates", "planner_hz"), 25.0)))
    viz_hz = float(os.environ.get("PYROKI_VIZ_HZ", cfg_get(cfg, ("rates", "viz_hz"), 30.0)))
    _cde = os.environ.get("PYROKI_COST_DEBUG_EVERY_N", "").strip()
    if _cde:
        try:
            cost_debug_every_n = int(np.clip(int(_cde), 1, 500))
        except ValueError:
            cost_debug_every_n = int(
                np.clip(int(cfg_get(cfg, ("rates", "cost_debug_every_n"), 1)), 1, 500)
            )
    else:
        cost_debug_every_n = int(
            np.clip(int(cfg_get(cfg, ("rates", "cost_debug_every_n"), 1)), 1, 500)
        )
    control_dt = 1.0 / max(1.0, control_hz)
    planner_dt = 1.0 / max(1.0, planner_hz)
    viz_dt = 1.0 / max(1.0, viz_hz)
    next_control_t = time.perf_counter()
    next_planner_t = next_control_t
    next_viz_t = next_control_t
    _dpc_env = os.environ.get("PYROKI_CMD_DIRECT_WITH_PLANNER", "").strip().lower()
    _dpc_cfg = str(cfg_get(cfg, ("rates", "cmd_direct_with_planner"), "auto")).strip().lower()
    _dpc_mode = _dpc_env if _dpc_env else _dpc_cfg
    if _dpc_mode in ("1", "true", "yes", "on"):
        use_direct_planner_cmd = True
    elif _dpc_mode in ("0", "false", "no", "off"):
        use_direct_planner_cmd = False
    else:
        use_direct_planner_cmd = abs(cmd_hz - planner_hz) < 0.5
    if use_direct_planner_cmd and os.environ.get("PYROKI_QUIET", "").strip() != "1":
        print(
            f"[pyroki][rates] planner-direct: planner_hz={planner_hz:.0f}, "
            f"SHM on solve; ROS2 {cfg_get(cfg, ('ros2_bridge', 'hz'), 100.0)}Hz via ./run_pyroki_cpp.sh"
        )
    elif abs(cmd_hz - control_hz) > 0.5 and os.environ.get("PYROKI_QUIET", "").strip() != "1":
        print(
            f"[pyroki][rates] control_hz={control_hz:.0f} (interp/rate-limit), "
            f"cmd_hz={cmd_hz:.0f} (SHM joint_cmd)"
        )
    _bridge_hz_cfg = float(cfg_get(cfg, ("ros2_bridge", "hz"), 100.0))
    if (
        abs(_bridge_hz_cfg - control_hz) > 0.5
        and os.environ.get("PYROKI_QUIET", "").strip() != "1"
    ):
        print(
            f"[pyroki][rates] WARNING: control_hz={control_hz:.0f} but "
            f"ros2_bridge.hz={_bridge_hz_cfg:.0f} — match both in two_arm_config.yaml "
            f"and restart ./run_pyroki_cpp.sh (or PYROKI_BRIDGE_HZ={control_hz:.0f})"
        )
    last_plan_time = None
    # Active rollout policy: frozen while a background solve runs; swapped only when it completes.
    active_policy_t0: float | None = None
    active_policy_traj: np.ndarray | None = None
    last_control_pf = next_control_t
    # Planner: two backends (see also examples/06_online_planning.py).
    #
    # - mpc.solver=receding_lsq — rolling horizon (dual EE): each tick calls
    #   solve_online_planning_multi_targets; point-cloud / ESDF on every horizon q_t.
    #
    # - mpc.solver=ik — one posture per tick, copied across the horizon.

    # Low-pass on IK joint output (reduces jitter when obstacles / costs change quickly).
    ik_output_smooth_beta = float(
        np.clip(float(cfg_get(cfg, ("planner", "ik_output_smooth_beta"), 0.42)), 0.0, 1.0)
    )
    q_ik_ema: np.ndarray | None = None
    # 100Hz playback EMA for IK (horizon knots are identical; interp alone cannot smooth 10Hz steps).
    ik_playback_ema: np.ndarray | None = None
    # EMA on receding_lsq horizon before 100Hz playback (0=off). Uses previous smoothed traj.
    _rtb_env = os.environ.get("PYROKI_RECEDING_TRAJ_SMOOTH_BETA", "").strip()
    if _rtb_env:
        try:
            receding_traj_smooth_beta = float(np.clip(float(_rtb_env), 0.0, 1.0))
        except ValueError:
            receding_traj_smooth_beta = float(
                np.clip(float(cfg_get(cfg, ("planner", "receding_traj_smooth_beta"), 0.4)), 0.0, 1.0)
            )
    else:
        receding_traj_smooth_beta = float(
            np.clip(float(cfg_get(cfg, ("planner", "receding_traj_smooth_beta"), 0.4)), 0.0, 1.0)
        )
    policy_cmd_smooth_beta = float(
        np.clip(float(cfg_get(cfg, ("planner", "policy_cmd_smooth_beta"), 0.35)), 0.0, 1.0)
    )
    policy_cmd_ema: np.ndarray | None = None

    # Output smoothing parameters (base limits; actual step uses measured dt).
    qd_limits = np.asarray(getattr(robot.joints, "velocity_limits", np.ones_like(q0_full)), dtype=np.float64)
    qd_limits = np.where(np.isfinite(qd_limits) & (qd_limits > 0.0), qd_limits, 1.0)
    qd_scale = float(os.environ.get("PYROKI_QD_SCALE", cfg_get(cfg, ("rates", "qd_scale"), 1.0)))
    qd_scale = float(np.clip(qd_scale, 0.05, 5.0))
    playback_speed_default = float(
        np.clip(float(cfg_get(cfg, ("rates", "playback_speed"), 1.0)), 0.1, 3.0)
    )
    _pbs_env = os.environ.get("PYROKI_PLAYBACK_SPEED", "").strip()
    if _pbs_env:
        try:
            playback_speed_default = float(np.clip(float(_pbs_env), 0.1, 3.0))
        except ValueError:
            pass

    def _playback_speed() -> float:
        try:
            return float(np.clip(float(gui.playback_speed_handle.value), 0.1, 3.0))
        except Exception:
            return float(playback_speed_default)

    def _cmd_qd_scale_runtime() -> float:
        try:
            return float(np.clip(float(gui.cmd_qd_scale_handle.value), 0.05, 2.0))
        except Exception:
            return float(qd_scale)
    qd_scale_replan = float(
        os.environ.get(
            "PYROKI_QD_SCALE_REPLAN",
            cfg_get(cfg, ("rates", "qd_scale_replan"), qd_scale * 0.55),
        )
    )
    qd_scale_replan = float(np.clip(qd_scale_replan, 0.05, 5.0))
    cmd_lpf_tau_s = float(os.environ.get("PYROKI_CMD_LPF_TAU_S", cfg_get(cfg, ("rates", "cmd_lpf_tau_s"), 0.0)))
    cmd_lpf_tau_s = float(max(0.0, cmd_lpf_tau_s))
    cmd_lpf_tau_replan_s = float(
        os.environ.get(
            "PYROKI_CMD_LPF_TAU_REPLAN_S",
            cfg_get(cfg, ("rates", "cmd_lpf_tau_replan_s"), max(cmd_lpf_tau_s, 0.12)),
        )
    )
    cmd_lpf_tau_replan_s = float(max(0.0, cmd_lpf_tau_replan_s))
    cmd_lpf_state: np.ndarray | None = None
    replan_blend_s = float(
        os.environ.get(
            "PYROKI_REPLAN_BLEND_S",
            cfg_get(cfg, ("planner", "replan_blend_s"), 0.0),
        )
    )
    replan_blend_s = float(np.clip(replan_blend_s, 0.0, 1.0))
    _rpb_env = os.environ.get("PYROKI_RECEDING_PLAYBACK_SMOOTH_BETA", "").strip()
    if _rpb_env:
        try:
            receding_playback_smooth_beta = float(np.clip(float(_rpb_env), 0.0, 1.0))
        except ValueError:
            receding_playback_smooth_beta = float(
                np.clip(
                    float(cfg_get(cfg, ("planner", "receding_playback_smooth_beta"), 0.0)),
                    0.0,
                    1.0,
                )
            )
    else:
        receding_playback_smooth_beta = float(
            np.clip(
                float(cfg_get(cfg, ("planner", "receding_playback_smooth_beta"), 0.0)),
                0.0,
                1.0,
            )
        )
    receding_playback_ema: np.ndarray | None = None
    _pbc_env = os.environ.get("PYROKI_POLICY_PLAYBACK_CUBIC", "").strip().lower()
    if _pbc_env in ("0", "false", "no", "off"):
        policy_playback_cubic = False
    elif _pbc_env in ("1", "true", "yes", "on"):
        policy_playback_cubic = True
    else:
        policy_playback_cubic = bool(
            cfg_get(cfg, ("planner", "policy_playback_cubic"), True)
        )
    if receding_traj_smooth_beta > 0.0 and os.environ.get("PYROKI_QUIET", "").strip() != "1":
        print(
            f"[pyroki][planner] receding_traj_smooth_beta={receding_traj_smooth_beta:.2f} "
            f"(lower=smoother vs prev horizon; cubic_playback={policy_playback_cubic})"
        )
    # Frozen at each planner apply; used for replan_blend (must not track moving q_cmd_prev).
    q_replan_blend_anchor: np.ndarray | None = None

    # Waist/body joints often have unrealistically high velocity limits in URDF.
    # Clamp them more aggressively to avoid visible "jumping" at 100Hz control.
    waist_scale = float(os.environ.get("PYROKI_WAIST_QD_SCALE", cfg_get(cfg, ("rates", "waist_qd_scale"), 0.25)))
    waist_scale = float(np.clip(waist_scale, 0.01, 2.0))
    waist_indices: list[int] = []
    for cand in ("body_joint4", "waist_joint", "torso_joint", "body_yaw", "torso_yaw"):
        if cand in full_name_to_idx:
            waist_indices.append(int(full_name_to_idx[cand]))
    arm_scale = float(os.environ.get("PYROKI_ARM_QD_SCALE", cfg_get(cfg, ("rates", "arm_qd_scale"), 1.0)))
    arm_scale = float(np.clip(arm_scale, 0.01, 2.0))
    arm_indices: list[int] = []
    for jn in list(cfg_get(cfg, ("joints", "left_joint_names"), []) or []) + list(
        cfg_get(cfg, ("joints", "right_joint_names"), []) or []
    ):
        if jn in full_name_to_idx:
            arm_indices.append(int(full_name_to_idx[jn]))

    use_float32_solve = bool(MPC_PRESET.get("use_float32", True))

    jax_device = None
    try:
        jax_device = jax.devices("gpu")[0]
    except Exception:
        jax_device = None

    def _to_jax_f32_on_device(x: np.ndarray) -> Any:
        """Fast path into JAX: float32 + contiguous + explicit device_put (when GPU exists)."""
        x32 = np.asarray(x, dtype=np.float32, order="C")
        if jax_device is None:
            return jnp.asarray(x32, dtype=jnp.float32)
        return jax.device_put(x32, jax_device)

    def _read_measured_state() -> tuple[np.ndarray | None, np.ndarray | None]:
        nonlocal shm_state_reader, shm_state_next_retry_t, last_meas_t, last_meas_seq, last_meas_seq_ok, shm_state_last_connect_err
        if shm_state_want_read and (shm_state_reader is None):
            now_try = time.perf_counter()
            if now_try >= shm_state_next_retry_t:
                shm_state_next_retry_t = now_try + 0.5
                try:
                    shm_state_reader = ShmJointStateReader(name=shm_state_name)
                    print(f"[pyroki] SHM state reader connected: name={shm_state_name!r}")
                    shm_state_last_connect_err = None
                except Exception:
                    shm_state_reader = None
                    try:
                        shm_state_last_connect_err = f"{type(sys.exc_info()[1]).__name__}: {sys.exc_info()[1]}"
                    except Exception:
                        shm_state_last_connect_err = "unknown error"

        if shm_state_reader is None:
            return None, None

        # We want to avoid "dropping" joint_state updates from the consumer perspective:
        # - If we read the same seq again, it just means producer hasn't published a newer frame yet.
        # - So we wait briefly for a *new* seq, but keep CPU overhead low.
        #
        # Budget (seconds) can be tuned via env; default 2ms is enough for 100Hz producers.
        wait_new_budget_s = float(os.environ.get("PYROKI_SHM_WAIT_NEW_FRAME_S", "0.002"))
        wait_new_budget_s = float(np.clip(wait_new_budget_s, 0.0, 0.02))
        deadline = time.perf_counter() + wait_new_budget_s
        out = None
        prev_seq_local = None if last_meas_seq is None else int(last_meas_seq)
        while time.perf_counter() < deadline:
            out = shm_state_reader.read()
            if out is None:
                # seqlock mid-write; yield a tiny bit to reduce busy-wait.
                time.sleep(0.0)
                continue
            _seq_try, _t_ns_try, _payload_try = out
            if prev_seq_local is None:
                break
            if int(_seq_try) != int(prev_seq_local):
                break
            # Same frame; yield and try again (very cheap).
            time.sleep(0.0)
        if out is None:
            return None, None
        _seq, _t_ns, payload = out
        last_meas_t = time.perf_counter()
        new_seq = int(_seq)
        if last_meas_seq is None:
            last_meas_seq_ok = True
        else:
            prev = int(last_meas_seq)
            # Note: it's normal to read the same frame multiple times if the producer
            # hasn't published a newer frame yet. Only treat it as a "drop" when seq advances
            # but skips values (expected +2 for even-only seqs in this seqlock layout).
            if new_seq == prev:
                last_meas_seq_ok = True
            else:
                expected = prev + 2
                last_meas_seq_ok = (new_seq == expected)
        last_meas_seq = new_seq
        # SHM payload is float64; keep it contiguous for downstream numpy ops.
        q_meas = np.asarray(payload, dtype=np.float64, order="C")
        seen_mask = np.isfinite(q_meas)
        return q_meas, seen_mask

    # ----------------------------------------------------------------------------------
    # Optional background SHM reader thread.
    # Rationale: the main loop can be stalled by planning/JAX/visualization; if we read SHM
    # only inside that loop, we will inevitably "drop" intermediate frames in a single-slot
    # seqlock layout. A dedicated reader thread keeps consuming frames continuously with
    # minimal overhead, while the main loop consumes the latest cached frame.
    # ----------------------------------------------------------------------------------
    use_bg_reader = os.environ.get("PYROKI_SHM_BG_READER", "1").strip() != "0"
    _bg_lock = threading.Lock()
    _bg_last = {
        "seq": None,  # int | None
        "t_pf": 0.0,  # perf_counter timestamp
        "q": None,  # np.ndarray | None
        "seen": None,  # np.ndarray | None
        "connect_err": None,  # str | None
    }
    _bg_stop = threading.Event()

    def _bg_reader_loop() -> None:
        nonlocal shm_state_reader, shm_state_next_retry_t
        local_reader = None
        next_retry = time.perf_counter()
        while not _bg_stop.is_set():
            # Connect / reconnect.
            if shm_state_want_read and (local_reader is None):
                now_pf = time.perf_counter()
                if now_pf >= next_retry:
                    next_retry = now_pf + 0.5
                    try:
                        local_reader = ShmJointStateReader(name=shm_state_name)
                        with _bg_lock:
                            _bg_last["connect_err"] = None
                    except Exception as e:
                        local_reader = None
                        with _bg_lock:
                            _bg_last["connect_err"] = f"{type(e).__name__}: {e}"
            if local_reader is None:
                time.sleep(0.01)
                continue

            out = local_reader.read()
            if out is None:
                # seqlock mid-write; yield.
                time.sleep(0.0)
                continue
            _seq, _t_ns, payload = out
            q_meas = np.asarray(payload, dtype=np.float64, order="C")
            seen = np.isfinite(q_meas)
            with _bg_lock:
                _bg_last["seq"] = int(_seq)
                _bg_last["t_pf"] = time.perf_counter()
                _bg_last["q"] = q_meas
                _bg_last["seen"] = seen
            # Avoid spinning too hard when producer is slow.
            time.sleep(0.0)

    bg_thread = None
    if use_bg_reader and shm_state_want_read:
        bg_thread = threading.Thread(target=_bg_reader_loop, name="pyroki_shm_state_reader", daemon=True)
        bg_thread.start()

    def _read_measured_state_cached() -> tuple[np.ndarray | None, np.ndarray | None]:
        """Read the latest cached SHM frame produced by the background reader."""
        nonlocal last_meas_t, last_meas_seq, last_meas_seq_ok, shm_state_last_connect_err, shm_state_reader
        with _bg_lock:
            seq = _bg_last["seq"]
            q = _bg_last["q"]
            seen = _bg_last["seen"]
            t_pf = float(_bg_last["t_pf"])
            conn_err = _bg_last["connect_err"]
        if conn_err is not None:
            shm_state_last_connect_err = str(conn_err)
        if seq is None or q is None or seen is None:
            return None, None
        # Update "connected" status hint (used by startup hard-fail).
        if shm_state_reader is None:
            shm_state_reader = "bg"  # type: ignore[assignment]

        new_seq = int(seq)
        last_meas_t = float(t_pf)
        if last_meas_seq is None:
            last_meas_seq_ok = True
        else:
            prev = int(last_meas_seq)
            if new_seq == prev:
                last_meas_seq_ok = True
            else:
                expected = prev + 2
                last_meas_seq_ok = (new_seq == expected)
        last_meas_seq = new_seq
        return np.asarray(q, dtype=np.float64, order="C"), np.asarray(seen, dtype=bool)

    def _compose_q_state(q_base: np.ndarray, q_meas: np.ndarray, seen: np.ndarray | None) -> np.ndarray:
        q_state_local = np.asarray(q_base, dtype=np.float64, order="C").copy()
        q_meas_np = np.asarray(q_meas, dtype=np.float64, order="C")
        if seen is None:
            m = np.isfinite(q_meas_np)
        else:
            m = np.asarray(seen, dtype=bool) & np.isfinite(q_meas_np)
        if m.shape[0] < ros_k.shape[0]:
            return q_state_local
        m20 = m[: ros_k.shape[0]]
        ok = ros_valid & m20
        if not bool(np.any(ok)):
            return q_state_local
        q_state_local[ros_idx_arr[ok]] = q_meas_np[ros_k[ok]]
        return q_state_local

    def _align_on_first_measurement(q_state_local: np.ndarray, q_meas: np.ndarray | None, seen: np.ndarray | None) -> None:
        nonlocal q_cmd_prev, sol_traj_prev
        if (q_meas is None) or hasattr(gui, "_ros_state_aligned"):
            return
        setattr(gui, "_ros_state_aligned", True)
        q_cmd_prev = np.asarray(q_state_local, dtype=np.float64).copy()
        sol_traj_prev[:] = q_cmd_prev
        _snap_ik_targets_to_cfg(gui, robot, q_cmd_prev, left_eef_idx_full, right_eef_idx_full)
        reset_tracking_targets()
        seen_n = int(np.sum(seen)) if seen is not None else 0
        print(f"[pyroki] aligned initial state from shm joint_state (matched {seen_n}/{len(ROS_JOINT_NAMES)} joints)")

    def _step_home_state_machine() -> tuple[bool, bool]:
        return False, False

    def _advance_wall_clock_deadline(deadline: float, dt: float, now_pf: float) -> float:
        slipped = max(0.0, float(now_pf) - float(deadline))
        skip = int(math.floor(slipped / max(1e-9, float(dt))))
        return float(deadline) + (skip + 1) * float(dt)

    closed_loop_start_cfg = bool(cfg_get(cfg, ("planner", "closed_loop_start_cfg"), True))
    hold_last_cmd_on_stale = bool(cfg_get(cfg, ("planner", "hold_last_cmd_on_stale"), True))

    # ----------------------------------------------------------------------------------
    # Rollout-chained planning: q_start from active-policy rollout between sync ticks.
    # prev_sols stays from the last solve (do not override — mismatched warm-start
    # made the solver unstable). max_dq clamps back to measured when drift is large.
    # ----------------------------------------------------------------------------------
    _rws_env = os.environ.get("PYROKI_ROLLOUT_WARMSTART", "").strip().lower()
    if _rws_env in ("1", "true", "yes", "on"):
        rollout_warmstart_enable = True
    elif _rws_env in ("0", "false", "no", "off"):
        rollout_warmstart_enable = False
    else:
        rollout_warmstart_enable = bool(
            cfg_get(cfg, ("planner", "rollout_warmstart_enable"), False)
        )

    _rwsn_env = os.environ.get("PYROKI_ROLLOUT_WARMSTART_SYNC_EVERY_N", "").strip()
    if _rwsn_env:
        try:
            rollout_warmstart_sync_every_n = int(max(1, int(_rwsn_env)))
        except ValueError:
            rollout_warmstart_sync_every_n = int(
                max(
                    1, int(cfg_get(cfg, ("planner", "rollout_warmstart_sync_every_n"), 1))
                )
            )
    else:
        rollout_warmstart_sync_every_n = int(
            max(1, int(cfg_get(cfg, ("planner", "rollout_warmstart_sync_every_n"), 1)))
        )
    rollout_warmstart_pin_measured = bool(
        cfg_get(cfg, ("planner", "rollout_warmstart_pin_measured"), False)
    )
    # 1st-order lag servo model: tau * qdot + q = q_cmd
    # Used to predict the next state from measured feedback + current commanded joints.
    servo_tau_s = float(cfg_get(cfg, ("planner", "servo_tau_s"), 0.10))
    servo_tau_s = float(max(0.0, servo_tau_s))
    _stau_env = os.environ.get("PYROKI_SERVO_TAU_S", "").strip()
    if _stau_env:
        try:
            servo_tau_s = float(max(0.0, float(_stau_env)))
        except ValueError:
            pass
    _sct_env = os.environ.get("PYROKI_SERVO_CMD_TRACK", "").strip().lower()
    if _sct_env in ("0", "false", "no", "off"):
        servo_cmd_track_enable = False
    elif _sct_env in ("1", "true", "yes", "on"):
        servo_cmd_track_enable = True
    else:
        servo_cmd_track_enable = bool(cfg_get(cfg, ("planner", "servo_cmd_track_enable"), True))

    def _servo_tau_runtime() -> float:
        try:
            return float(np.clip(float(gui.servo_tau_handle.value), 0.01, 0.5))
        except Exception:
            return float(servo_tau_s)

    def _servo_alpha(dt_step: float, tau_s: float | None = None) -> float:
        tau = float(servo_tau_s if tau_s is None else tau_s)
        if tau <= 1e-9:
            return 1.0
        return float(np.clip(float(dt_step) / (tau + float(dt_step)), 0.0, 1.0))

    def _servo_step(q_curr: np.ndarray, q_tgt: np.ndarray, *, alpha: float) -> np.ndarray:
        qc = np.asarray(q_curr, dtype=np.float64)
        qt = np.asarray(q_tgt, dtype=np.float64)
        a = float(np.clip(alpha, 0.0, 1.0))
        return (qc + a * (qt - qc)).astype(np.float64, copy=False)
    rollout_warmstart_max_dq = float(
        cfg_get(cfg, ("planner", "rollout_warmstart_max_dq"), 0.18)
    )
    _rwsmd_env = os.environ.get("PYROKI_ROLLOUT_WARMSTART_MAX_DQ", "").strip()
    if _rwsmd_env:
        try:
            rollout_warmstart_max_dq = float(max(0.0, float(_rwsmd_env)))
        except ValueError:
            pass
    rollout_warmstart_q_meas_blend = float(
        np.clip(
            float(cfg_get(cfg, ("planner", "rollout_warmstart_q_meas_blend"), 0.0)),
            0.0,
            1.0,
        )
    )
    _rwqmb_env = os.environ.get("PYROKI_ROLLOUT_WARMSTART_Q_MEAS_BLEND", "").strip()
    if _rwqmb_env:
        try:
            rollout_warmstart_q_meas_blend = float(
                np.clip(float(_rwqmb_env), 0.0, 1.0)
            )
        except ValueError:
            pass
    _rwspm_env = os.environ.get("PYROKI_ROLLOUT_WARMSTART_PIN_MEASURED", "").strip().lower()
    if _rwspm_env in ("0", "false", "no", "off"):
        rollout_warmstart_pin_measured = False
    elif _rwspm_env in ("1", "true", "yes", "on"):
        rollout_warmstart_pin_measured = True
    planner_cycle_i = 0

    _planner_max_cmd_age_s = 1.25 * float(planner_dt)
    _planner_budget_ms = 1000.0 / max(1e-6, float(planner_hz))
    _warn_planner_over_budget = bool(cfg_get(cfg, ("planner", "warn_on_over_budget"), True))
    _planner_over_budget_warn_ts = 0.0
    _shm_cmd_live = False

    def _write_shm_cmd(q_new: np.ndarray | None = None, *, enabled: bool = True) -> None:
        """Write joint_cmd SHM. enabled=False only when explicitly stopping the bridge."""
        nonlocal q_cmd_prev, last_cmd_t, last_cmd_sink, _shm_cmd_live
        if q_new is not None:
            q_cmd_prev = np.asarray(q_new, dtype=np.float64).copy()
        if shm_writer is None:
            return
        try:
            shm_writer.write(
                body=[float(q_cmd_prev[i]) for i in ros_body_indices if int(i) >= 0],
                left=[float(q_cmd_prev[i]) for i in ros_left_indices if int(i) >= 0],
                right=[float(q_cmd_prev[i]) for i in ros_right_indices if int(i) >= 0],
                enabled=bool(enabled),
            )
            last_cmd_t = time.perf_counter()
            _shm_cmd_live = bool(enabled)
            last_cmd_sink = "shm" if enabled else "shm (disabled)"
        except Exception:
            pass

    def _plan_is_fresh(now_pf: float | None = None) -> bool:
        if last_plan_time is None:
            return False
        t_now = float(time.perf_counter() if now_pf is None else now_pf)
        return (t_now - float(last_plan_time)) <= float(_planner_max_cmd_age_s)

    def _policy_exec_knot_index(seg: int, horizon: int) -> int:
        """Which horizon knot to send to the controller.

        With ``closed_loop_start_cfg``, knot[0] is pinned to measured q (warm-start only),
        not the MPC action — executing it would command "stay here".
        """
        h = int(np.clip(int(horizon), 1, MAX_HORIZON))
        s = int(max(0, seg))
        if closed_loop_start_cfg and h > 1:
            s += 1
        return int(np.clip(s, 0, h - 1))

    def _active_policy_snapshot() -> tuple[float | None, np.ndarray | None]:
        """Thread-safe copy of the policy currently used for 100Hz rollout."""
        with _plan_lock:
            t0 = active_policy_t0
            traj = (
                None
                if active_policy_traj is None
                else np.asarray(active_policy_traj, dtype=np.float64).copy()
            )
        return t0, traj

    def _planner_solve_in_flight() -> bool:
        return _plan_future is not None and not _plan_future.done()

    def _max_rollout_seg(horizon: int) -> int:
        """Last segment index with distinct knot endpoints (for extrapolation past horizon)."""
        h = int(np.clip(int(horizon), 1, MAX_HORIZON))
        max_seg = 0
        for s in range(max(1, h * 2)):
            i0 = _policy_exec_knot_index(s, h)
            i1 = _policy_exec_knot_index(s + 1, h)
            if i0 != i1:
                max_seg = s
        return int(max_seg)

    def _interp_last_policy_q(
        now_pf: float,
        *,
        q_hold: np.ndarray | None = None,
        policy_traj: np.ndarray | None = None,
        plan_time: float | None = None,
    ) -> np.ndarray | None:
        """Rollout along the last solved horizon since ``last_plan_time``.

        Uses ``_policy_exec_knot_index`` so ``closed_loop_start_cfg`` skips knot[0]
        (warm-start only) and executes from the first MPC action knot onward.

        If ``replan_blend_s > 0`` and ``q_hold`` is set, ramp from the previous cmd into
        the new policy over the first ``replan_blend_s`` seconds after each solve.
        """
        t_plan = plan_time if plan_time is not None else active_policy_t0
        if t_plan is None:
            return None
        traj = (
            policy_traj
            if policy_traj is not None
            else (
                np.asarray(active_policy_traj, dtype=np.float64)
                if active_policy_traj is not None
                else np.asarray(sol_traj_prev, dtype=np.float64)
            )
        )
        horizon = int(np.clip(int(MPC_PRESET["horizon"]), 1, MAX_HORIZON))
        elapsed = max(0.0, float(now_pf) - float(t_plan)) * float(_playback_speed())
        seg_f = (elapsed / planner_dt) if planner_dt > 1e-9 else 0.0
        seg_i = int(seg_f)
        alpha = float(np.clip(seg_f - float(seg_i), 0.0, 1.0))
        max_seg = _max_rollout_seg(horizon)
        if seg_i > max_seg:
            # Hold last executable knot (linear extrapolation amplifies high-freq cmd burrs).
            ia = _policy_exec_knot_index(max_seg, horizon)
            q_out = np.asarray(traj[ia], dtype=np.float64).copy()
        else:
            i0 = _policy_exec_knot_index(seg_i, horizon)
            i1 = _policy_exec_knot_index(seg_i + 1, horizon)
            q0 = np.asarray(traj[i0], dtype=np.float64)
            if i1 == i0:
                q_out = q0.copy()
            else:
                q1 = np.asarray(traj[i1], dtype=np.float64)
                if policy_playback_cubic:
                    v0 = _traj_knot_velocity(traj, i0, planner_dt)
                    v1 = _traj_knot_velocity(traj, i1, planner_dt)
                    q_out = _hermite_interp_segment(q0, q1, v0, v1, alpha, planner_dt)
                else:
                    q_out = ((1.0 - alpha) * q0 + alpha * q1).astype(np.float64, copy=False)
        if (
            q_hold is not None
            and replan_blend_s > 1e-9
            and elapsed < replan_blend_s
        ):
            w = _smoothstep01(elapsed / replan_blend_s)
            qh = np.asarray(q_hold, dtype=np.float64)
            q_out = ((1.0 - w) * qh + w * q_out).astype(np.float64, copy=False)
        return q_out

    def _rollout_active_policy_q(
        now_pf: float, *, q_hold: np.ndarray | None = None
    ) -> np.ndarray | None:
        """Rollout the frozen active policy (unchanged while a background solve runs)."""
        t0, traj = _active_policy_snapshot()
        if t0 is None or traj is None:
            return None
        return _interp_last_policy_q(
            now_pf, q_hold=q_hold, policy_traj=traj, plan_time=t0
        )

    def _output_shaping_scales(now_pf: float | None = None) -> tuple[float, float]:
        """(qd_scale, cmd_lpf_tau_s): full speed except briefly after each replan."""
        t_now = float(time.perf_counter() if now_pf is None else now_pf)
        if (
            active_policy_t0 is not None
            and replan_blend_s > 1e-9
            and (t_now - float(active_policy_t0)) < replan_blend_s
        ):
            w = _smoothstep01((t_now - float(active_policy_t0)) / replan_blend_s)
            qd_base = float(_cmd_qd_scale_runtime())
            qd_eff = (1.0 - w) * qd_scale_replan + w * qd_base
            tau_eff = (1.0 - w) * cmd_lpf_tau_replan_s + w * cmd_lpf_tau_s
            return float(qd_eff), float(tau_eff)
        return float(_cmd_qd_scale_runtime()), float(cmd_lpf_tau_s)

    def _apply_cmd_output_lpf(
        q_cmd: np.ndarray, *, dt_step: float, tau_s: float | None = None
    ) -> np.ndarray:
        """Optional 1st-order LPF on joints written to SHM (``rates.cmd_lpf_tau_s``)."""
        nonlocal cmd_lpf_state
        q_out = np.asarray(q_cmd, dtype=np.float64)
        tau_use = float(cmd_lpf_tau_s if tau_s is None else tau_s)
        if tau_use <= 1e-9:
            cmd_lpf_state = None
            return q_out
        alpha = float(dt_step) / float(tau_use + max(1e-9, dt_step))
        alpha = float(np.clip(alpha, 0.0, 1.0))
        if cmd_lpf_state is None:
            cmd_lpf_state = q_out.copy()
        else:
            cmd_lpf_state = ((1.0 - alpha) * cmd_lpf_state + alpha * q_out).astype(
                np.float64, copy=False
            )
        return np.asarray(cmd_lpf_state, dtype=np.float64).copy()

    def _q_from_last_policy(now_pf: float) -> np.ndarray | None:
        """Online exec: interpolate along the last solved horizon (avoids 10Hz knot steps)."""
        return _interp_last_policy_q(now_pf)

    def _shape_cmd_toward_policy(q_policy_tgt: np.ndarray, *, dt_step: float) -> np.ndarray:
        """1st-order lag toward policy target (replaces hard rate-limit chase when enabled)."""
        q_tgt = np.asarray(q_policy_tgt, dtype=np.float64)
        qd_eff, tau_eff = _output_shaping_scales()
        max_step = qd_limits * float(max(1e-4, dt_step)) * qd_eff
        if (not home_active) and waist_indices and waist_scale != 1.0:
            for wi in waist_indices:
                if 0 <= int(wi) < int(max_step.shape[0]):
                    max_step[int(wi)] = float(max_step[int(wi)]) * float(waist_scale)
        if (not home_active) and arm_indices and arm_scale != 1.0:
            for ai in arm_indices:
                if 0 <= int(ai) < int(max_step.shape[0]):
                    max_step[int(ai)] = float(max_step[int(ai)]) * float(arm_scale)
        if servo_cmd_track_enable:
            alpha = _servo_alpha(float(dt_step), _servo_tau_runtime())
            q_out = _servo_step(q_cmd_prev, q_tgt, alpha=alpha)
            # Safety cap: never exceed per-joint velocity limits in one tick.
            q_out = _rate_limit_step(q_cmd_prev, q_out, max_step)
        else:
            q_out = _rate_limit_step(q_cmd_prev, q_tgt, max_step)
        return _apply_cmd_output_lpf(q_out, dt_step=float(dt_step), tau_s=tau_eff)

    def _publish_policy_cmd(q_target: np.ndarray, *, dt_step: float) -> None:
        """Servo-track (or rate-limit) + optional EMA before SHM (planner-direct path)."""
        nonlocal policy_cmd_ema
        q_t = np.asarray(q_target, dtype=np.float64)
        if policy_cmd_smooth_beta > 0.0:
            if policy_cmd_ema is None:
                policy_cmd_ema = q_t.copy()
            else:
                policy_cmd_ema = (
                    policy_cmd_smooth_beta * q_t
                    + (1.0 - policy_cmd_smooth_beta) * policy_cmd_ema
                )
            q_t = np.asarray(policy_cmd_ema, dtype=np.float64)
        _write_shm_cmd(_shape_cmd_toward_policy(q_t, dt_step=float(dt_step)), enabled=True)

    def _check_planner_solve_time(solve_ms: float, solver_label: str) -> None:
        """Warn when wall-clock solve exceeds 1/planner_hz (online budget missed)."""
        nonlocal _planner_over_budget_warn_ts
        if not _warn_planner_over_budget:
            return
        if float(solve_ms) <= float(_planner_budget_ms):
            return
        if os.environ.get("PYROKI_QUIET", "").strip() == "1":
            return
        noww = time.perf_counter()
        if (noww - float(_planner_over_budget_warn_ts)) < 2.0:
            return
        _planner_over_budget_warn_ts = noww
        over_ms = float(solve_ms) - float(_planner_budget_ms)
        try:
            print(
                f"[pyroki][planner] WARNING: Elapsed {float(solve_ms):.0f}ms > budget "
                f"{_planner_budget_ms:.0f}ms (1/{planner_hz:.1f}Hz, +{over_ms:.0f}ms, "
                f"solver={solver_label}) — may miss next online tick"
            )
        except Exception:
            pass

    _async_cfg = cfg_get(cfg, ("planner", "async_planner"), True)
    _async_env = os.environ.get("PYROKI_ASYNC_PLANNER", "").strip().lower()
    if _async_env in ("0", "false", "no", "off"):
        use_async_planner = False
    elif _async_env in ("1", "true", "yes", "on"):
        use_async_planner = True
    else:
        use_async_planner = bool(_async_cfg)
    _plan_lock = threading.Lock()
    _plan_executor: ThreadPoolExecutor | None = (
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="pyroki_planner")
        if use_async_planner
        else None
    )
    _plan_future: Future | None = None
    _planner_ctx = SimpleNamespace(
        robot=robot,
        robot_coll_full=robot_coll_full,
        robot_coll_env=robot_coll_env,
        plane_coll=plane_coll,
        pc_field=pc_field,
        esdf_field=esdf_field,
        pc_cfg=PC_CFG,
        mpc_preset=MPC_PRESET,
        dt=float(dt),
        closed_loop_start_cfg=bool(closed_loop_start_cfg),
        left_eef_idx=int(left_eef_idx_full),
        right_eef_idx=int(right_eef_idx_full),
    )
    if use_async_planner and os.environ.get("PYROKI_QUIET", "").strip() != "1":
        print(
            "[pyroki][planner] async: JAX solve in background thread; "
            f"main loop {control_hz:.0f}Hz rollout only (PYROKI_ASYNC_PLANNER=0 for sync)"
        )

    def _update_urdf_pose_quick(q_vis: np.ndarray) -> None:
        """Cheap URDF pose update (every control tick); full viz stays on viz_hz."""
        try:
            qv = np.asarray(q_vis, dtype=np.float64)
            cfg_dict = {n: float(qv[full_name_to_idx[n]]) for n in full_name_to_idx}
            gui.urdf_vis.update_cfg(cfg_dict)
        except Exception:
            pass

    def _build_planner_snap_from_state(q_state_local: np.ndarray) -> dict:
        horizon = int(np.clip(int(MPC_PRESET["horizon"]), 1, MAX_HORIZON))
        rest_w = np.zeros((int(robot.joints.num_actuated_joints),), dtype=np.float64)
        nominal_scale = float(gui.nominal_posture_scale_handle.value)
        nominal_arm_w = float(gui.nominal_rest_arm_handle.value)
        nominal_body4_w = float(gui.nominal_rest_body4_handle.value)
        nominal_head_w = float(gui.nominal_rest_head_handle.value)
        nominal_body123_enable = bool(gui.nominal_rest_body123_enable_handle.value)
        nominal_body123_w = (
            float(gui.nominal_rest_body123_handle.value) if nominal_body123_enable else 0.0
        )
        for jn, jidx in full_name_to_idx.items():
            wj = 0.0
            if jn.startswith("left_") or jn.startswith("right_"):
                wj = nominal_arm_w
            elif jn.startswith("head_"):
                wj = nominal_head_w
            elif jn == "body_joint4":
                wj = nominal_body4_w
            elif jn.startswith("body_joint"):
                wj = nominal_body123_w
            rest_w[int(jidx)] = float(nominal_scale) * float(wj)
        with _plan_lock:
            prev = np.asarray(sol_traj_prev[:horizon], dtype=np.float64).copy()
            q_ik_in = None if q_ik_ema is None else np.asarray(q_ik_ema, dtype=np.float64).copy()
            lt_in = last_plan_time
        return build_planner_snapshot(
            q_start=np.asarray(q_state_local, dtype=np.float64),
            left_pos=np.asarray(gui.ik_target_left.position, dtype=float),
            left_wxyz=np.asarray(gui.ik_target_left.wxyz, dtype=float),
            right_pos=np.asarray(gui.ik_target_right.position, dtype=float),
            right_wxyz=np.asarray(gui.ik_target_right.wxyz, dtype=float),
            rest_cfg_anchor=np.asarray(rest_cfg_anchor, dtype=np.float64),
            rest_w=rest_w,
            prev_sols_traj=prev,
            w_track_pos=float(gui.track_pos_weight_handle.value),
            w_track_ori=float(gui.track_ori_weight_handle.value),
            w_smooth=float(gui.smooth_weight_handle.value),
            w_accel=float(gui.acceleration_weight_handle.value),
            m_self=float(gui.self_margin_handle.value),
            w_self=float(gui.self_weight_handle.value),
            cap_self=float(gui.self_cap_handle.value),
            m_world=float(gui.world_margin_handle.value),
            w_world=float(gui.world_weight_handle.value),
            cap_world=float(gui.world_cap_handle.value),
            horizon=horizon,
            q_ik_ema_in=q_ik_in,
            ik_output_smooth_beta=float(ik_output_smooth_beta),
            receding_traj_smooth_beta=float(receding_traj_smooth_beta),
            last_plan_time_in=lt_in,
        )

    def _replan_blend_anchor_q() -> np.ndarray:
        if q_replan_blend_anchor is not None:
            return np.asarray(q_replan_blend_anchor, dtype=np.float64)
        return np.asarray(q_cmd_prev, dtype=np.float64)

    _rws_dbg_env = os.environ.get("PYROKI_ROLLOUT_WARMSTART_DEBUG", "").strip().lower()
    rollout_warmstart_debug = _rws_dbg_env in ("1", "true", "yes", "on")

    def _planner_q_start_for_next_solve(q_measured: np.ndarray, *, now_pf: float) -> np.ndarray:
        """q_start for next solve: measured (default/sync) or servo-predicted from q_cmd."""
        nonlocal planner_cycle_i
        q_measured = np.asarray(q_measured, dtype=np.float64)
        if not rollout_warmstart_enable:
            return q_measured

        if rollout_warmstart_sync_every_n <= 1:
            force_sync = True
        else:
            force_sync = (int(planner_cycle_i) % int(rollout_warmstart_sync_every_n)) == 0
        if force_sync or rollout_warmstart_pin_measured:
            if rollout_warmstart_debug and rollout_warmstart_enable:
                why = "sync" if force_sync else "pin_measured"
                print(f"[pyroki][planner][rws] q_start=measured ({why})")
            return q_measured

        # Predict next state at the next planner tick using a 1st-order lag model.
        # Discrete: q_{k+1} = q_k + alpha (q_cmd - q_k), alpha = dt/(tau+dt)
        q_cmd = np.asarray(q_cmd_prev, dtype=np.float64)
        dt_pred = float(max(1e-4, planner_dt))
        tau = float(servo_tau_s)
        alpha = 1.0 if tau <= 1e-9 else float(dt_pred / (tau + dt_pred))
        alpha = float(np.clip(alpha, 0.0, 1.0))
        q_pred = (q_measured + alpha * (q_cmd - q_measured)).astype(np.float64, copy=False)
        dq = float(np.linalg.norm(q_pred - q_measured))
        if rollout_warmstart_max_dq > 1e-9 and dq > float(rollout_warmstart_max_dq):
            if rollout_warmstart_debug:
                print(
                    f"[pyroki][planner][rws] q_start=measured (||dq||={dq:.4f} > "
                    f"max={rollout_warmstart_max_dq:.4f}; tau={tau:.3f}s)"
                )
            return q_measured

        w_meas = float(rollout_warmstart_q_meas_blend)
        if w_meas > 1e-9:
            q_pred = ((1.0 - w_meas) * q_pred + w_meas * q_measured).astype(
                np.float64, copy=False
            )
        if rollout_warmstart_debug:
            print(
                f"[pyroki][planner][rws] q_start=servo_pred | ||dq||={dq:.4f} "
                f"(tau={tau:.3f}s, alpha={alpha:.3f}, meas_blend={w_meas:.2f})"
            )
        return q_pred

    def _apply_planner_result(res: dict) -> None:
        nonlocal last_plan_time, next_planner_t, q_ik_ema, _planner_err_key
        nonlocal q_replan_blend_anchor, active_policy_t0, active_policy_traj
        horizon = int(np.clip(int(MPC_PRESET["horizon"]), 1, MAX_HORIZON))
        t_done = time.perf_counter()
        q_replan_blend_anchor = np.asarray(q_cmd_prev, dtype=np.float64).copy()
        new_traj = np.asarray(res["sol_traj"], dtype=np.float64)
        # Avoid a step in SHM when the new horizon replaces the old one mid-playback.
        if (not use_direct_planner_cmd) and replan_blend_s > 1e-9:
            old_t0, old_traj = _active_policy_snapshot()
            if old_t0 is not None and old_traj is not None and np.all(np.isfinite(old_traj)):
                q_play = _interp_last_policy_q(
                    t_done,
                    q_hold=q_replan_blend_anchor,
                    policy_traj=old_traj,
                    plan_time=old_t0,
                )
                if q_play is not None and new_traj.shape[0] >= 1:
                    k0 = _policy_exec_knot_index(0, horizon)
                    w = float(np.clip(0.45 + 0.45 * receding_traj_smooth_beta, 0.25, 0.8))
                    new_traj = np.asarray(new_traj, dtype=np.float64).copy()
                    new_traj[k0] = ((1.0 - w) * q_play + w * new_traj[k0]).astype(
                        np.float64, copy=False
                    )
        with _plan_lock:
            sol_traj_prev[:horizon] = new_traj
            active_policy_traj = np.asarray(new_traj, dtype=np.float64).copy()
            active_policy_t0 = float(t_done)
            sol_wxyz_left[:horizon] = np.asarray(res["sol_wxyz_left"], dtype=float)
            sol_pos_left[:horizon] = np.asarray(res["sol_pos_left"], dtype=float)
            sol_wxyz_right[:horizon] = np.asarray(res["sol_wxyz_right"], dtype=float)
            sol_pos_right[:horizon] = np.asarray(res["sol_pos_right"], dtype=float)
            if res.get("q_ik_ema") is not None:
                q_ik_ema = np.asarray(res["q_ik_ema"], dtype=np.float64)
            last_plan_time = float(t_done)
        try:
            if hasattr(gui, "timing_handle"):
                gui.timing_handle.value = float(res["solve_ms"])
        except Exception:
            pass
        _check_planner_solve_time(float(res["solve_ms"]), str(res["solver_label"]))
        next_planner_t = _advance_wall_clock_deadline(next_planner_t, planner_dt, t_done)
        _planner_err_key = None

    def _handle_planner_exception(e: Exception, *, now_pf: float) -> None:
        nonlocal next_planner_t, _planner_err_key, _planner_err_ts
        next_planner_t = _advance_wall_clock_deadline(next_planner_t, planner_dt, now_pf)
        try:
            err_key = f"{type(e).__name__}: {str(e)}"
        except Exception:
            err_key = type(e).__name__
        if err_key != _planner_err_key or (now_pf - float(_planner_err_ts)) >= 3.0:
            try:
                print(f"[pyroki][planner] step failed: {err_key}")
                if isinstance(e, AssertionError) and not str(e):
                    print(
                        "[pyroki][planner] hint: set PYROKI_PLANNER_TRACEBACK=1 for full traceback"
                    )
                if os.environ.get("PYROKI_PLANNER_TRACEBACK", "").strip().lower() in (
                    "1",
                    "true",
                    "yes",
                    "on",
                ):
                    import traceback

                    traceback.print_exc()
            except Exception:
                pass
            _planner_err_key = err_key
            _planner_err_ts = now_pf
        if shm_writer is not None and _shm_cmd_live:
            if hold_last_cmd_on_stale:
                q_hold = _rollout_active_policy_q(
                    now_pf, q_hold=_replan_blend_anchor_q()
                )
                if q_hold is not None:
                    _publish_policy_cmd(q_hold, dt_step=actual_dt)
                else:
                    _write_shm_cmd(enabled=True)
            else:
                _write_shm_cmd(enabled=False)
            try:
                last_cmd_sink = f"shm (planner err: {type(e).__name__}: {str(e)[:60]})"
            except Exception:
                pass

    def _drain_planner_future() -> None:
        nonlocal _plan_future
        if _plan_future is None or not _plan_future.done():
            return
        try:
            res = _plan_future.result()
            if bool(res.get("ok")):
                _apply_planner_result(res)
        except Exception as ex:
            _handle_planner_exception(ex, now_pf=time.perf_counter())
        finally:
            _plan_future = None

    def _submit_planner_job(q_state_local: np.ndarray) -> bool:
        nonlocal _plan_future
        if use_async_planner and _plan_executor is not None:
            # Solve still running: keep rolling out frozen active_policy_traj (do not swap).
            if _planner_solve_in_flight():
                return False
            snap = _build_planner_snap_from_state(q_state_local)
            _plan_future = _plan_executor.submit(run_planner_snapshot, snap, _planner_ctx)
            return True
        try:
            snap = _build_planner_snap_from_state(q_state_local)
            res = run_planner_snapshot(snap, _planner_ctx)
            if bool(res.get("ok")):
                _apply_planner_result(res)
        except Exception as ex:
            _handle_planner_exception(ex, now_pf=time.perf_counter())
            return True
        return True

    prev_planner_enabled = False
    prev_manual_mode = False
    _ui_last_q_state: np.ndarray | None = None
    _planner_err_ts = 0.0
    _planner_err_key: str | None = None
    _cost_debug_solve_i = 0

    # ----- Main loop: SHM state, IK / receding_lsq, rate-limited cmd, Viser -----
    while True:
        if use_async_planner:
            _drain_planner_future()
        now = time.perf_counter()
        if now < next_control_t:
            time.sleep(min(0.002, max(0.0, next_control_t - now)))
            continue

        # Measured control period (helps keep rate limiting smooth under scheduling jitter).
        actual_dt = float(max(1e-4, min(0.05, now - float(last_control_pf))))
        last_control_pf = now

        slipped = max(0.0, now - next_control_t)
        skip = int(math.floor(slipped / control_dt))
        next_control_t = next_control_t + (skip + 1) * control_dt

        if use_bg_reader and shm_state_want_read:
            q_meas, seen_mask = _read_measured_state_cached()
        else:
            q_meas, seen_mask = _read_measured_state()
        if shm_state_reader is not None and q_meas is None:
            if (time.perf_counter() - float(last_meas_t)) > meas_warn_stale_s and (not hasattr(gui, "_ros_wait_logged")):
                setattr(gui, "_ros_wait_logged", True)
                print("[pyroki] waiting for shm joint_state ...")
        elif shm_state_reader is not None and q_meas is not None:
            if hasattr(gui, "_ros_wait_logged"):
                delattr(gui, "_ros_wait_logged")

        if shm_state_want_read:
            now_pf = time.perf_counter()
            if last_meas_t <= 0.0:
                if (now_pf - float(shm_state_start_t)) > float(shm_state_startup_grace_s):
                    # Provide actionable diagnostics (common failure is state_to_shm not running or name mismatch).
                    shm_exists_hint = ""
                    try:
                        # Use our reader wrapper so Python doesn't accidentally unlink
                        # the SHM segment via multiprocessing.resource_tracker.
                        _t = ShmJointStateReader(name=shm_state_name)
                        _t.close()
                        shm_exists_hint = " shm_exists=yes"
                    except FileNotFoundError:
                        shm_exists_hint = " shm_exists=no"
                    except Exception as _e:
                        shm_exists_hint = f" shm_exists=unknown({type(_e).__name__})"

                    conn_err = (
                        f" last_connect_err={shm_state_last_connect_err!r}"
                        if shm_state_last_connect_err
                        else ""
                    )
                    raise RuntimeError(
                        f"SHM joint_state required but no frames received within {shm_state_startup_grace_s:.2f}s. "
                        f"name={shm_state_name!r}.{shm_exists_hint}{conn_err} "
                        f"(start C++ `pyroki_state_to_shm` and ensure names match)"
                    )
            else:
                if (now_pf - float(last_meas_t)) > float(shm_state_max_stale_s):
                    age_ms = (now_pf - float(last_meas_t)) * 1000.0
                    raise RuntimeError(
                        f"SHM joint_state became stale (age={age_ms:.0f}ms > {shm_state_max_stale_s*1000.0:.0f}ms). "
                        f"name={shm_state_name!r} seq={last_meas_seq}"
                    )

        q_state = None
        if q_meas is not None:
            q_state = _compose_q_state(q_state_prev, q_meas, seen_mask)
            q_state_prev = np.asarray(q_state, dtype=np.float64).copy()
            _ui_last_q_state = np.asarray(q_state, dtype=np.float64).copy()
            _align_on_first_measurement(q_state, q_meas, seen_mask)

        has_meas_frame = q_state is not None
        manual_mode = bool(gui.manual_joint_control_handle.value)
        planner_enabled = bool(gui.planner_run_handle.value)
        planner_just_enabled = planner_enabled and (not prev_planner_enabled)
        planner_just_disabled = (not planner_enabled) and bool(prev_planner_enabled)

        if planner_just_enabled:
            try:
                print("[pyroki][planner] enabled")
            except Exception:
                pass
            q_ik_ema = None
            ik_playback_ema = None
            receding_playback_ema = None
            policy_cmd_ema = None
            cmd_lpf_state = None
            q_replan_blend_anchor = None
            active_policy_t0 = None
            active_policy_traj = None
            planner_cycle_i = 0
            _t_en = time.perf_counter()
            next_planner_t = _t_en
            last_plan_time = None
            # Run the first IK on this same tick (otherwise if next_planner_t is in the
            # future, we can sit with last_plan_time=None and q_display stuck at q_cmd_prev).
            next_planner_t = time.perf_counter()
        if planner_just_disabled:
            try:
                print("[pyroki][planner] disabled")
            except Exception:
                pass
            last_plan_time = None
            q_replan_blend_anchor = None
            active_policy_t0 = None
            active_policy_traj = None
            receding_playback_ema = None

        # Create / destroy SHM cmd segment based on planner state.
        if shm_cmd_enable and planner_just_enabled and (not manual_mode) and (shm_writer is None):
            try:
                shm_writer = ShmJointCmdWriter(name=str(shm_cmd_name_effective), create=True)
                last_cmd_sink = "shm"
                print(f"[pyroki] SHM cmd enabled: name={str(shm_cmd_name_effective)!r}")
                # Avoid C++ seeing enabled=0 on a fresh segment (connect/disconnect loop).
                _write_shm_cmd(q_cmd_prev, enabled=True)
            except Exception as e:
                print(f"[pyroki] SHM cmd unavailable: {e}")
                shm_writer = None
        if (shm_writer is not None) and (planner_just_disabled or manual_mode):
            try:
                # Write one final "disabled" frame so the bridge stops publishing immediately,
                # even if it already has an mmap of the SHM segment.
                try:
                    shm_writer.write(
                        body=[float(q_cmd_prev[i]) for i in ros_body_indices if int(i) >= 0],
                        left=[float(q_cmd_prev[i]) for i in ros_left_indices if int(i) >= 0],
                        right=[float(q_cmd_prev[i]) for i in ros_right_indices if int(i) >= 0],
                        enabled=False,
                    )
                except Exception:
                    pass
                shm_writer.close()
            except Exception:
                pass
            if shm_cmd_unlink_on_stop:
                try:
                    shm_writer.unlink()
                except Exception:
                    pass
            shm_writer = None

        # Go-home functionality is disabled; keep home inactive.
        home_active = False
        home_forced_planner_off = False
        if prev_home_active and has_meas_frame:
            pass
        prev_home_active = False

        if has_meas_frame and manual_mode and (not prev_manual_mode):
            try:
                for name, slider in gui.all_joint_sliders.items():
                    idx = gui.full_name_to_idx[name]
                    slider.value = float(q_state[idx])  # type: ignore[index]
            except Exception:
                pass

        if (not manual_mode) and prev_manual_mode:
            _snap_ik_targets_to_cfg(gui, robot, q_cmd_prev, left_eef_idx_full, right_eef_idx_full)
            reset_tracking_targets()

        if has_meas_frame and planner_enabled and (not prev_planner_enabled):
            q_cmd_prev = np.asarray(q_state, dtype=np.float64).copy()  # type: ignore[arg-type]
            _snap_ik_targets_to_cfg(gui, robot, q_state, left_eef_idx_full, right_eef_idx_full)  # type: ignore[arg-type]
            reset_tracking_targets()
            rest_cfg_anchor = np.asarray(q_state, dtype=np.float64).copy()  # type: ignore[arg-type]
            sol_traj_prev[:] = np.asarray(q_cmd_prev, dtype=np.float64)
            if shm_writer is not None:
                _write_shm_cmd(q_cmd_prev, enabled=True)

        planner_do_solve = False
        if planner_enabled and (not manual_mode) and has_meas_frame:
            if time.perf_counter() >= next_planner_t:
                planner_do_solve = True

        # Planner tick: submit only when idle; while solving, rollout keeps using active policy.
        if planner_enabled and (not manual_mode) and has_meas_frame and planner_do_solve and (q_state is not None):
            q_start_for_solve = _planner_q_start_for_next_solve(
                np.asarray(q_state, dtype=np.float64), now_pf=now
            )
            did_submit = _submit_planner_job(np.asarray(q_start_for_solve, dtype=np.float64))
            if did_submit:
                planner_cycle_i += 1

        prev_planner_enabled = planner_enabled

        # Keep Viser URDF responsive even between slow viz_hz redraws / long JAX solves.
        if planner_enabled and (not manual_mode):
            _qv = (
                np.asarray(q_state, dtype=np.float64)
                if q_state is not None
                else (
                    np.asarray(_ui_last_q_state, dtype=np.float64)
                    if _ui_last_q_state is not None
                    else None
                )
            )
            if _qv is not None:
                _update_urdf_pose_quick(_qv)

        if manual_mode:
            q_slider = _q_from_joint_sliders(robot, gui)
            sol_traj_prev[:] = q_slider
            q_display = q_slider.copy()
        elif (not home_active):
            if use_direct_planner_cmd:
                q_display = q_cmd_prev.copy()
            elif planner_enabled and (active_policy_t0 is not None):
                q_blend_anchor = _replan_blend_anchor_q()
                if mpc_solver_is_ik:
                    horizon = int(np.clip(int(MPC_PRESET["horizon"]), 1, MAX_HORIZON))
                    _, policy_traj = _active_policy_snapshot()
                    if policy_traj is None:
                        q_display = q_cmd_prev.copy()
                    else:
                        k0 = _policy_exec_knot_index(0, horizon)
                        q_tgt = np.asarray(policy_traj[k0], dtype=np.float64)
                        if ik_playback_ema is None:
                            ik_playback_ema = q_tgt.copy()
                        elif ik_output_smooth_beta > 0.0:
                            beta_f = float(
                                np.clip(
                                    ik_output_smooth_beta
                                    * (actual_dt / max(planner_dt, 1e-9)),
                                    0.02,
                                    1.0,
                                )
                            )
                            ik_playback_ema = (
                                beta_f * q_tgt + (1.0 - beta_f) * ik_playback_ema
                            ).astype(np.float64, copy=False)
                        else:
                            ik_playback_ema = q_tgt.copy()
                        q_roll = np.asarray(ik_playback_ema, dtype=np.float64)
                        if replan_blend_s > 1e-9 and active_policy_t0 is not None:
                            el = time.perf_counter() - float(active_policy_t0)
                            if el < replan_blend_s:
                                w = _smoothstep01(el / replan_blend_s)
                                q_roll = ((1.0 - w) * q_blend_anchor + w * q_roll).astype(
                                    np.float64, copy=False
                                )
                        q_display = q_roll.copy()
                else:
                    q_roll = _rollout_active_policy_q(
                        time.perf_counter(), q_hold=q_blend_anchor
                    )
                    if q_roll is not None and receding_playback_smooth_beta > 0.0:
                        q_r = np.asarray(q_roll, dtype=np.float64)
                        if receding_playback_ema is None:
                            receding_playback_ema = q_r.copy()
                        else:
                            beta_pb = float(
                                np.clip(
                                    receding_playback_smooth_beta
                                    * (actual_dt / max(control_dt, 1e-9)),
                                    0.02,
                                    0.4,
                                )
                            )
                            receding_playback_ema = (
                                beta_pb * q_r
                                + (1.0 - beta_pb) * receding_playback_ema
                            ).astype(np.float64, copy=False)
                        q_roll = np.asarray(receding_playback_ema, dtype=np.float64)
                    q_display = (
                        np.asarray(q_roll, dtype=np.float64).copy()
                        if q_roll is not None
                        else q_blend_anchor.copy()
                    )
            elif q_state is not None:
                # No policy yet (first solve / failed solve): follow measured state in UI.
                q_display = np.asarray(q_state, dtype=np.float64).copy()
            else:
                q_display = q_cmd_prev.copy()

        # Output shaping: 1st-order servo toward policy (+ safety rate cap + LPF).
        # Skipped in planner-direct mode (handled in _publish_policy_cmd).
        if not use_direct_planner_cmd:
            q_cmd_prev = _shape_cmd_toward_policy(
                np.asarray(q_display, dtype=np.float64), dt_step=actual_dt
            )

        # Stream SHM: always rollout active policy at control_hz; swap policy only when solve completes.
        should_send_cmd = bool(planner_enabled) and (not bool(manual_mode))
        if should_send_cmd and (shm_writer is not None):
            if use_direct_planner_cmd:
                if hold_last_cmd_on_stale:
                    q_pol = _rollout_active_policy_q(
                        now, q_hold=_replan_blend_anchor_q()
                    )
                    if q_pol is not None:
                        _publish_policy_cmd(q_pol, dt_step=actual_dt)
            elif active_policy_t0 is not None or (hold_last_cmd_on_stale and _shm_cmd_live):
                _write_shm_cmd(q_cmd_prev, enabled=True)

        if time.perf_counter() >= next_viz_t:
            next_viz_t = time.perf_counter() + viz_dt
            try:
                age_ms = (time.perf_counter() - float(last_meas_t)) * 1000.0 if last_meas_t > 0 else float("inf")
                ok = (age_ms < 200.0) and (last_meas_seq is not None) and bool(last_meas_seq_ok)
                src_text = f"{last_meas_src}"
                state_text = f"**State:** {src_text} | age={age_ms:.0f}ms" if ok else (
                    f"**State:** {src_text} | (dropped frames)"
                    if (last_meas_seq is not None) and (age_ms < 200.0) and (not bool(last_meas_seq_ok))
                    else f"**State:** {src_text} | (no fresh frame)"
                )
                # Always show a few joint values in the same line (robust across viser GUI widget quirks).
                try:
                    q_dbg = _ui_last_q_state
                    if q_dbg is not None:
                        b1 = float(q_dbg[full_name_to_idx["body_joint1"]])
                        b2 = float(q_dbg[full_name_to_idx["body_joint2"]])
                        b3 = float(q_dbg[full_name_to_idx["body_joint3"]])
                        b4 = float(q_dbg[full_name_to_idx["body_joint4"]])
                        state_text = state_text + f" | body1-4=({b1:.3f},{b2:.3f},{b3:.3f},{b4:.3f})"
                    else:
                        state_text = state_text + " | body1-4=(na)"
                    import os as _os
                    state_text = state_text + f" | pid={_os.getpid()}"
                except Exception:
                    state_text = state_text + " | body1-4=(err)"
                if hasattr(gui.io_state_handle, "value"):
                    gui.io_state_handle.value = state_text
                elif hasattr(gui.io_state_handle, "content"):
                    gui.io_state_handle.content = state_text
            except Exception:
                pass
            try:
                age_ms = (time.perf_counter() - float(last_cmd_t)) * 1000.0 if last_cmd_t > 0 else float("inf")
                ok = (shm_writer is not None) and (age_ms < 200.0)
                cmd_text = (
                    f"**Cmd:** {last_cmd_sink} | age={age_ms:.0f}ms"
                    if ok
                    else f"**Cmd:** {last_cmd_sink} | (not writing)"
                )
                try:
                    if q_state is not None and "left_joint4" in full_name_to_idx:
                        _i4 = int(full_name_to_idx["left_joint4"])
                        _d4 = float(q_cmd_prev[_i4]) - float(q_state[_i4])
                        cmd_text += f" | Δleft_j4={_d4:+.4f}rad"
                except Exception:
                    pass
                if hasattr(gui.io_cmd_handle, "value"):
                    gui.io_cmd_handle.value = cmd_text
                elif hasattr(gui.io_cmd_handle, "content"):
                    gui.io_cmd_handle.content = cmd_text
            except Exception:
                pass

            # Visual state for Viser (URDF pose):
            # Default: show the same *measured* composite q as planning uses for warm-start
            # (``q_state`` when SHM returns a frame this tick; else last good ``_ui_last_q_state``).
            # Do **not** gate on a short "freshness" window here — during long JAX solves wall-clock
            # age can exceed 200ms even though ``q_state`` is still the right robot pose; switching
            # to ``q_cmd_prev`` then made Viser jitter while ROS stayed smooth.
            # Optional: ``PYROKI_VISER_Q_SOURCE=cmd`` shows streamed commands (smooth preview, may
            # diverge slightly from feedback).
            _vq = os.environ.get("PYROKI_VISER_Q_SOURCE", "").strip().lower()
            if _vq in ("cmd", "command", "commanded"):
                q_vis = np.asarray(q_cmd_prev, dtype=np.float64)
            elif q_state is not None:
                q_vis = np.asarray(q_state, dtype=np.float64)
            elif _ui_last_q_state is not None:
                q_vis = np.asarray(_ui_last_q_state, dtype=np.float64)
            else:
                q_vis = np.asarray(q_cmd_prev, dtype=np.float64)

            # Update tracking error numbers (right-top panel) against the displayed config.
            try:
                l_pose7 = fk_pose7_cached(robot, q_vis, left_eef_idx_full)
                r_pose7 = fk_pose7_cached(robot, q_vis, right_eef_idx_full)
                l_pos_err = float(np.linalg.norm(np.asarray(gui.ik_target_left.position, dtype=float) - l_pose7[4:7]))
                r_pos_err = float(np.linalg.norm(np.asarray(gui.ik_target_right.position, dtype=float) - r_pose7[4:7]))
                l_ang_err = _quat_angle_deg(np.asarray(gui.ik_target_left.wxyz, dtype=float), l_pose7[0:4])
                r_ang_err = _quat_angle_deg(np.asarray(gui.ik_target_right.wxyz, dtype=float), r_pose7[0:4])
                gui.pos_err_left_handle.value = l_pos_err
                gui.pos_err_right_handle.value = r_pos_err
                gui.ang_err_left_handle.value = l_ang_err
                gui.ang_err_right_handle.value = r_ang_err
            except Exception:
                pass

            try:
                gui.update_visuals(
                    q0_full=np.ascontiguousarray(q_vis),
                    sol_pos_left=sol_pos_left,
                    sol_wxyz_left=sol_wxyz_left,
                    sol_pos_right=sol_pos_right,
                    sol_wxyz_right=sol_wxyz_right,
                )
            except Exception:
                pass

            if joint_timeseries_plot is not None:
                try:
                    _q_st_plot = (
                        np.asarray(q_state, dtype=np.float64)
                        if q_state is not None
                        else (
                            np.asarray(_ui_last_q_state, dtype=np.float64)
                            if _ui_last_q_state is not None
                            else np.asarray(q_cmd_prev, dtype=np.float64)
                        )
                    )
                    joint_timeseries_plot.append(_q_st_plot, np.asarray(q_cmd_prev, dtype=np.float64))
                    joint_timeseries_plot.refresh()
                except Exception:
                    pass

            # Visualise active point-cloud obstacles in viser.
            if pc_field is not None:
                try:
                    _viz_pc_obstacles(gui, pc_field)
                except Exception:
                    pass
                if _rviz_pc_pub is not None:
                    try:
                        _rviz_pc_pub.tick(pc_field)
                    except Exception:
                        pass

        prev_manual_mode = manual_mode


if __name__ == "__main__":
    main()

