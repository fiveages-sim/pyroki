from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any
import math
import threading

_EXAMPLES_DIR = Path(__file__).resolve().parent
if str(_EXAMPLES_DIR) not in sys.path:
    sys.path.insert(0, str(_EXAMPLES_DIR))

try:
    import yaml  # type: ignore
except Exception:  # pragma: no cover
    yaml = None

import jax
import jax.numpy as jnp
import numpy as np

import pyroki as pk
from pyroki.collision import HalfSpace, RobotCollision, Sphere
import pyroki_snippets as pks
import yourdfpy
import two_arm_viser_gui as _two_arm_viser_gui
from two_arm_viser_gui import create_two_arm_viser_gui

import os
from shm_joint_cmd import (
    ShmJointCmdWriter,
    ShmJointStateReader,
    DEFAULT_SHM_NAME,
    DEFAULT_SHM_STATE_NAME,
)

_FK_CACHE: dict = {}

DT_DEFAULT = 0.1
HORIZON_DEFAULT = 3
PRINT_TRACKING_DEFAULT = True
PRINT_EVERY_DEFAULT = 20

DEFAULT_CONFIG_YAML = _EXAMPLES_DIR / "two_arm_config.yaml"


def _load_config() -> dict:
    """Load YAML config (required)."""
    cfg_path_s = (
        os.environ.get("PYROKI_CONFIG_PATH", "").strip()
        or os.environ.get("PYROKI_CONFIG_YAML", "").strip()
    )
    cfg_path = Path(cfg_path_s) if cfg_path_s else DEFAULT_CONFIG_YAML

    if yaml is None:
        raise RuntimeError(
            "PyYAML is required. Install `pyyaml` or run in an env that provides it."
        )
    if not cfg_path.exists():
        raise RuntimeError(
            f"Config YAML not found: {cfg_path}. Set `PYROKI_CONFIG_YAML` or `PYROKI_CONFIG_PATH`."
        )
    try:
        data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise RuntimeError(f"Config YAML root must be a mapping/dict: {cfg_path}")
        return data
    except Exception as e:
        raise RuntimeError(f"Failed to parse YAML config: {cfg_path}: {e}") from e


def _cfg_get(cfg: dict, path: tuple[str, ...], default):
    """Read nested dict with path; fallback to default."""
    cur = cfg
    for k in path:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def _maybe_block_until_ready(x):
    try:
        return jax.block_until_ready(x)
    except Exception:
        return x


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
    try:
        print(f"[pyroki] using two_arm_viser_gui from: {_two_arm_viser_gui.__file__}")
    except Exception:
        pass
    cfg = _load_config()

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

    workspace_root = Path(__file__).resolve().parent.parent.parent
    urdf_path = workspace_root / "fa-w2-description" / "urdf" / "fiveages_w2.urdf"
    fa_w2_root = urdf_path.parent.parent

    def filename_handler(fname: str) -> str:
        if fname.startswith("package://fiveages_w2_description/"):
            resolved = fa_w2_root / fname.replace("package://fiveages_w2_description/", "")
            if resolved.exists():
                return str(resolved)
        if fname.startswith("package://m6_ccs_description/"):
            rel = fname.replace("package://m6_ccs_description/", "")
            resolved = fa_w2_root / rel
            if resolved.exists():
                return str(resolved)
            if rel == "meshes/base.glb":
                alt = fa_w2_root / "meshes" / "body" / "base.glb"
                if alt.exists():
                    return str(alt)
        if fname.startswith("package://sensor_models/"):
            alt = fa_w2_root / "meshes" / "linkhou_s2" / "camera.glb"
            if alt.exists():
                return str(alt)
        if fname.startswith("package://"):
            try:
                pkg_and_path = fname[len("package://") :]
                pkg, rel = pkg_and_path.split("/", 1)
            except ValueError:
                pkg, rel = pkg_and_path, ""
            try:
                from ament_index_python.packages import get_package_share_directory  # type: ignore

                pkg_share = Path(get_package_share_directory(pkg))
                candidate = pkg_share / rel
                if candidate.exists():
                    return str(candidate)
            except Exception:
                pass
        return yourdfpy.filename_handler_magic(fname, dir=urdf_path.parent)

    urdf_base = yourdfpy.URDF.load(
        urdf_path,
        filename_handler=filename_handler,
        build_scene_graph=True,
        load_meshes=True,
        load_collision_meshes=True,
        build_collision_scene_graph=True,
    )
    robot = pk.Robot.from_urdf(urdf_base)

    _only_pairs_raw = _cfg_get(cfg, ("collision", "self_collision_only_pairs"), None)
    only_link_pairs: tuple[tuple[str, str], ...] | None = None
    if isinstance(_only_pairs_raw, list) and _only_pairs_raw:
        _parsed: list[tuple[str, str]] = []
        for row in _only_pairs_raw:
            if isinstance(row, (list, tuple)) and len(row) == 2:
                _parsed.append((str(row[0]), str(row[1])))
        if _parsed:
            only_link_pairs = tuple(_parsed)

    robot_coll_full = RobotCollision.from_urdf(
        urdf_base,
        ignore_immediate_adjacents=True,
        ignore_k_hop_adjacents=1,
        only_link_pairs=only_link_pairs,
    )

    actuated_names = list(robot.joints.actuated_names)
    full_name_to_idx = {n: i for i, n in enumerate(actuated_names)}

    ROS_JOINT_NAMES = _cfg_get(cfg, ("joints", "ros_joint_names"), None)
    if not isinstance(ROS_JOINT_NAMES, list) or not ROS_JOINT_NAMES:
        raise RuntimeError("Missing required YAML field: joints.ros_joint_names")
    ROS_JOINT_NAMES = [str(x) for x in ROS_JOINT_NAMES]
    ros_full_indices = [int(full_name_to_idx.get(n, -1)) for n in ROS_JOINT_NAMES]
    ros_body_names = _cfg_get(cfg, ("joints", "body_joint_names"), None)
    ros_left_names = _cfg_get(cfg, ("joints", "left_joint_names"), None)
    ros_right_names = _cfg_get(cfg, ("joints", "right_joint_names"), None)
    if not isinstance(ros_body_names, list) or not isinstance(ros_left_names, list) or not isinstance(ros_right_names, list):
        raise RuntimeError(
            "Missing required YAML fields: joints.body_joint_names / joints.left_joint_names / joints.right_joint_names"
        )
    ros_body_names = [str(x) for x in ros_body_names]
    ros_left_names = [str(x) for x in ros_left_names]
    ros_right_names = [str(x) for x in ros_right_names]
    ros_body_indices = [int(full_name_to_idx.get(n, -1)) for n in ros_body_names]
    ros_left_indices = [int(full_name_to_idx.get(n, -1)) for n in ros_left_names]
    ros_right_indices = [int(full_name_to_idx.get(n, -1)) for n in ros_right_names]
    missing_ros_names = [n for n in ROS_JOINT_NAMES if n not in full_name_to_idx]
    if missing_ros_names:
        raise RuntimeError(
            "ROS joint names missing from URDF actuated joints: "
            + ", ".join(missing_ros_names)
        )

    # Vectorized SHM->full-q mapping (hot path).
    ros_idx_arr = np.asarray(ros_full_indices, dtype=np.int32)
    ros_k = np.arange(ros_idx_arr.shape[0], dtype=np.int32)
    ros_valid = ros_idx_arr >= 0

    MPC_PRESET = {
        "dt": float(_cfg_get(cfg, ("mpc", "dt"), DT_DEFAULT)),
        "horizon": int(_cfg_get(cfg, ("mpc", "horizon"), HORIZON_DEFAULT)),
        "track_pos_weight": float(_cfg_get(cfg, ("mpc", "track_pos_weight"), 280.0)),
        "track_ori_weight": float(_cfg_get(cfg, ("mpc", "track_ori_weight"), 110.0)),
        "smooth_weight": float(_cfg_get(cfg, ("mpc", "smooth_weight"), 7.0)),
        "self_margin": float(_cfg_get(cfg, ("mpc", "self_margin"), 0.02)),
        "self_weight": float(_cfg_get(cfg, ("mpc", "self_weight"), 10.0)),
        "self_cap": float(_cfg_get(cfg, ("mpc", "self_cap"), 0.05)),
        "world_margin": float(_cfg_get(cfg, ("mpc", "world_margin"), 0.05)),
        "world_weight": float(_cfg_get(cfg, ("mpc", "world_weight"), 20.0)),
        "world_cap": float(_cfg_get(cfg, ("mpc", "world_cap"), 0.05)),
        "max_iterations": int(_cfg_get(cfg, ("mpc", "max_iterations"), 25)),
        "use_float32": bool(_cfg_get(cfg, ("mpc", "use_float32"), True)),
    }

    MAX_HORIZON, dt = int(MPC_PRESET["horizon"]), float(MPC_PRESET["dt"])
    left_eef_idx_full = robot.links.names.index("left_eef")
    right_eef_idx_full = robot.links.names.index("right_eef")

    upright_link_name = None
    for cand in ("body_link4", "body_link3", "body_link2", "body_link1", "body_base", "base_link"):
        if cand in robot.links.names:
            upright_link_name = cand
            break

    # -------------------------------------------------------------------------
    # Startup state sync:
    # - If SHM measured state is enabled, BLOCK until the first frame arrives and
    #   use it as the initial configuration (no URDF default startup).
    # -------------------------------------------------------------------------
    shm_state_reader = None
    shm_state_name = os.environ.get(
        "PYROKI_SHM_STATE_NAME",
        str(_cfg_get(cfg, ("shm", "state_name"), DEFAULT_SHM_STATE_NAME)),
    )
    shm_state_want_read = bool(_cfg_get(cfg, ("shm", "state_read_enable"), True)) or (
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

    sphere_coll = Sphere.from_center_and_radius(np.array([0.0, 0.0, 0.0]), 0.05)
    plane_coll = HalfSpace.from_point_and_normal(
        np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])
    )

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
        sphere_coll=sphere_coll,
        dt=dt,
        print_tracking_default=PRINT_TRACKING_DEFAULT,
        print_every_default=PRINT_EVERY_DEFAULT,
    )

    _snap_ik_targets_to_cfg(gui, robot, q0_full, left_eef_idx_full, right_eef_idx_full)
    try:
        gui.planner_run_handle.value = False
    except Exception:
        pass

    # SHM cmd writer:
    # - Do NOT create the SHM segment unless planner is enabled (otherwise the C++ bridge
    #   will publish stale cmds at 100Hz and it looks like we're "sending" even when idle).
    # - When planner is disabled, close+unlink by default so the bridge has nothing to read.
    shm_writer = None
    shm_cmd_enable = bool(_cfg_get(cfg, ("shm", "cmd_enable"), True))
    shm_cmd_name = str(_cfg_get(cfg, ("shm", "cmd_name"), DEFAULT_SHM_NAME))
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
        raw = _cfg_get(cfg, ("home", key), {})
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

    control_hz = float(os.environ.get("PYROKI_CONTROL_HZ", _cfg_get(cfg, ("rates", "control_hz"), 100.0)))
    planner_hz = float(os.environ.get("PYROKI_PLANNER_HZ", _cfg_get(cfg, ("rates", "planner_hz"), 25.0)))
    viz_hz = float(os.environ.get("PYROKI_VIZ_HZ", _cfg_get(cfg, ("rates", "viz_hz"), 30.0)))
    control_dt = 1.0 / max(1.0, control_hz)
    planner_dt = 1.0 / max(1.0, planner_hz)
    viz_dt = 1.0 / max(1.0, viz_hz)
    next_control_t = time.perf_counter()
    next_planner_t = next_control_t
    next_viz_t = next_control_t
    last_plan_time = None
    last_control_pf = next_control_t
    # Planner is synchronous (06_online_planning.py style): at each planner tick, solve once.

    # Output smoothing parameters (base limits; actual step uses measured dt).
    qd_limits = np.asarray(getattr(robot.joints, "velocity_limits", np.ones_like(q0_full)), dtype=np.float64)
    qd_limits = np.where(np.isfinite(qd_limits) & (qd_limits > 0.0), qd_limits, 1.0)
    qd_scale = float(os.environ.get("PYROKI_QD_SCALE", _cfg_get(cfg, ("rates", "qd_scale"), 1.0)))
    qd_scale = float(np.clip(qd_scale, 0.05, 5.0))
    # No LPF: keep output responsive and predictable.

    # Waist/body joints often have unrealistically high velocity limits in URDF.
    # Clamp them more aggressively to avoid visible "jumping" at 100Hz control.
    waist_scale = float(os.environ.get("PYROKI_WAIST_QD_SCALE", _cfg_get(cfg, ("rates", "waist_qd_scale"), 0.25)))
    waist_scale = float(np.clip(waist_scale, 0.01, 2.0))
    waist_indices: list[int] = []
    for cand in ("body_joint4", "waist_joint", "torso_joint", "body_yaw", "torso_yaw"):
        if cand in full_name_to_idx:
            waist_indices.append(int(full_name_to_idx[cand]))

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

    prev_planner_enabled = False
    prev_manual_mode = False
    _ui_last_q_state: np.ndarray | None = None

    while True:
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
        if planner_just_disabled:
            try:
                print("[pyroki][planner] disabled")
            except Exception:
                pass

        # Create / destroy SHM cmd segment based on planner state.
        if shm_cmd_enable and planner_just_enabled and (not manual_mode) and (shm_writer is None):
            try:
                shm_writer = ShmJointCmdWriter(name=str(shm_cmd_name_effective), create=True)
                last_cmd_sink = "shm"
                print(f"[pyroki] SHM cmd enabled: name={str(shm_cmd_name_effective)!r}")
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

        if planner_enabled and (not manual_mode):
            if time.perf_counter() < next_planner_t:
                planner_do_solve = False
            else:
                planner_do_solve = True
                next_planner_t = time.perf_counter() + planner_dt
        else:
            planner_do_solve = False

        # Synchronous planner step (06_online_planning.py style).
        if planner_enabled and (not manual_mode) and has_meas_frame and planner_do_solve:
            try:
                horizon = int(np.clip(int(MPC_PRESET["horizon"]), 1, MAX_HORIZON))
                w_track_pos = float(gui.track_pos_weight_handle.value)
                w_track_ori = float(gui.track_ori_weight_handle.value)
                w_smooth = float(gui.smooth_weight_handle.value)
                w_upright = float(gui.upright_weight_handle.value)
                m_self = float(gui.self_margin_handle.value)
                w_self = float(gui.self_weight_handle.value)
                cap_self = float(gui.self_cap_handle.value)
                m_world = float(gui.world_margin_handle.value)
                w_world = float(gui.world_weight_handle.value)
                cap_world = float(gui.world_cap_handle.value)

                left_pos = np.asarray(gui.ik_target_left.position, dtype=float)
                left_wxyz = np.asarray(gui.ik_target_left.wxyz, dtype=float)
                right_pos = np.asarray(gui.ik_target_right.position, dtype=float)
                right_wxyz = np.asarray(gui.ik_target_right.wxyz, dtype=float)

                sphere_coll_world_current = sphere_coll.transform_from_wxyz_position(
                    wxyz=np.asarray(gui.sphere_handle.wxyz, dtype=float),
                    position=np.asarray(gui.sphere_handle.position, dtype=float),
                )
                world_coll = [plane_coll, sphere_coll_world_current]

                q_start = np.asarray(q_state, dtype=float) if q_state is not None else np.asarray(q_cmd_prev, dtype=float)

                t0 = time.perf_counter()
                # Git-version pyroki_snippets does not provide `solve_online_planning_multi`.
                # Use multi-target IK for tracking, and let the 100Hz rate-limit handle smooth motion.
                # Nominal posture (rest) cost:
                # - Anchor defaults to the synchronized measured pose (rest_cfg_anchor).
                # - Per-group weights come from the GUI, scaled by nominal_posture_scale.
                rest_pose = np.asarray(rest_cfg_anchor, dtype=np.float32)
                rest_w = np.zeros((int(robot.joints.num_actuated_joints),), dtype=np.float32)
                nominal_scale = float(gui.nominal_posture_scale_handle.value)
                nominal_arm_w = float(gui.nominal_rest_arm_handle.value)
                nominal_body4_w = float(gui.nominal_rest_body4_handle.value)
                nominal_head_w = float(gui.nominal_rest_head_handle.value)
                nominal_body123_enable = bool(gui.nominal_rest_body123_enable_handle.value)
                nominal_body123_w = float(gui.nominal_rest_body123_handle.value) if nominal_body123_enable else 0.0

                for jn, jidx in full_name_to_idx.items():
                    wj = 0.0
                    if jn.startswith("left_") or jn.startswith("right_"):
                        wj = nominal_arm_w
                    elif jn.startswith("head_"):
                        wj = nominal_head_w
                    elif jn == "body_joint4":
                        wj = nominal_body4_w
                    elif jn.startswith("body_joint"):
                        # body_joint1..3
                        wj = nominal_body123_w
                    rest_w[int(jidx)] = float(nominal_scale) * float(wj)
                q_ik = pks.solve_ik_with_multiple_targets(
                    robot=robot,
                    target_link_names=("left_eef", "right_eef"),
                    target_positions=np.stack([left_pos, right_pos], axis=0),
                    target_wxyzs=np.stack([left_wxyz, right_wxyz], axis=0),
                    initial_cfg=np.asarray(q_start, dtype=np.float32),
                    rest_pose=rest_pose,
                    rest_weight=rest_w,
                    robot_coll=robot_coll_full,
                    world_geoms=world_coll,
                    self_margin=float(m_self),
                    self_weight=float(w_self),
                    self_cap=float(cap_self),
                    world_margin=float(m_world),
                    world_weight=float(w_world),
                    world_cap=float(cap_world),
                    pos_weight=float(w_track_pos),
                    ori_weight=float(w_track_ori),
                )
                # Fill the horizon with the same target config.
                sol_traj = np.asarray(q_ik, dtype=np.float64)[None, :].repeat(horizon, axis=0)
                sol_pos_plan = None
                sol_wxyz_plan = None
                solve_ms = (time.perf_counter() - t0) * 1000.0
                try:
                    if hasattr(gui, "timing_handle"):
                        gui.timing_handle.value = float(solve_ms)
                except Exception:
                    pass

                sol_traj_prev[:horizon] = np.asarray(sol_traj, dtype=np.float64)
                # For visualization, compute FK for the two EEFs along the constant horizon.
                Ts = np.asarray(jax.block_until_ready(robot.forward_kinematics(jnp.asarray(sol_traj_prev[:horizon]))))
                l_pose7 = Ts[:, left_eef_idx_full, :]
                r_pose7 = Ts[:, right_eef_idx_full, :]
                sol_wxyz_left[:horizon] = np.asarray(l_pose7[:, 0:4], dtype=float)
                sol_pos_left[:horizon] = np.asarray(l_pose7[:, 4:7], dtype=float)
                sol_wxyz_right[:horizon] = np.asarray(r_pose7[:, 0:4], dtype=float)
                sol_pos_right[:horizon] = np.asarray(r_pose7[:, 4:7], dtype=float)
                last_plan_time = time.perf_counter()
            except Exception as e:
                try:
                    last_cmd_sink = f"shm (planner err: {type(e).__name__}: {str(e)[:60]})"
                except Exception:
                    pass

        prev_planner_enabled = planner_enabled

        if manual_mode:
            q_slider = _q_from_joint_sliders(robot, gui)
            sol_traj_prev[:] = q_slider
            q_display = q_slider.copy()
        elif (not home_active):
            if planner_enabled and (not planner_just_enabled) and (last_plan_time is not None):
                horizon = int(np.clip(int(MPC_PRESET["horizon"]), 1, MAX_HORIZON))
                elapsed = max(0.0, time.perf_counter() - float(last_plan_time))
                seg = int(elapsed / planner_dt) if planner_dt > 1e-9 else 0
                alpha = (elapsed - float(seg) * planner_dt) / planner_dt if planner_dt > 1e-9 else 0.0
                alpha = float(np.clip(alpha, 0.0, 1.0))
                i0 = int(np.clip(seg, 0, horizon - 1))
                i1 = int(np.clip(seg + 1, 0, horizon - 1))
                q0 = np.asarray(sol_traj_prev[i0], dtype=np.float64)
                q1 = np.asarray(sol_traj_prev[i1], dtype=np.float64)
                q_display = ((1.0 - alpha) * q0 + alpha * q1).copy()
            else:
                q_display = q_cmd_prev.copy()

        # Output smoothing: rate-limit only (no LPF).
        max_step = qd_limits * actual_dt * qd_scale
        # Apply extra waist clamping only during normal tracking.
        # During Go Home, we want the waist to move smoothly without "stair-stepping".
        if (not home_active) and waist_indices and waist_scale != 1.0:
            for wi in waist_indices:
                if 0 <= int(wi) < int(max_step.shape[0]):
                    max_step[int(wi)] = float(max_step[int(wi)]) * float(waist_scale)
        q_cmd_target = _rate_limit_step(q_cmd_prev, np.asarray(q_display, dtype=np.float64), max_step)
        q_cmd_prev = q_cmd_target

        # Only send joint_cmd when planner is enabled or during Go Home.
        should_send_cmd = bool(planner_enabled) and (not bool(manual_mode))
        if should_send_cmd and (shm_writer is not None):
            try:
                shm_writer.write(
                    body=[float(q_cmd_prev[i]) for i in ros_body_indices if int(i) >= 0],
                    left=[float(q_cmd_prev[i]) for i in ros_left_indices if int(i) >= 0],
                    right=[float(q_cmd_prev[i]) for i in ros_right_indices if int(i) >= 0],
                    enabled=True,
                )
                last_cmd_t = time.perf_counter()
            except Exception:
                pass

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
                cmd_text = f"**Cmd:** {last_cmd_sink} | age={age_ms:.0f}ms" if ok else f"**Cmd:** {last_cmd_sink} | (not writing)"
                if hasattr(gui.io_cmd_handle, "value"):
                    gui.io_cmd_handle.value = cmd_text
                elif hasattr(gui.io_cmd_handle, "content"):
                    gui.io_cmd_handle.content = cmd_text
            except Exception:
                pass

            if has_meas_frame:
                q_vis = np.asarray(q_state, dtype=np.float64)  # type: ignore[arg-type]
                # Update tracking error numbers (right-top panel).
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
                gui.update_visuals(
                    q0_full=np.ascontiguousarray(q_vis),
                    sol_pos_left=sol_pos_left,
                    sol_wxyz_left=sol_wxyz_left,
                    sol_pos_right=sol_pos_right,
                    sol_wxyz_right=sol_wxyz_right,
                )

        prev_manual_mode = manual_mode


if __name__ == "__main__":
    main()

