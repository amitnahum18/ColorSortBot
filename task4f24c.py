"""Task 4F.24C: shared-controller dual-arm physical pick/place pilot.

The same 44-value teacher policy and fixed-1.5 Cartesian step scale drive both
arms. Every action is converted through arm-specific IK, joint limits, sampled
shared-world collision checks and independent safety governors. No RL is used.
"""
from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

import task3 as t3
import task4f24b as dual
import colorsortbot

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/task3/4f24/4f24c"
SCENE = OUT / "scene_4f24c_pair.xml"
COLORS = ("blue", "green", "red")
RGBA = {"blue": (.05, .4, 1., 1.), "green": (.05, .82, .18, 1.),
        "red": (.9, .05, .04, 1.)}
RGB = {k: np.asarray(v[:3], float) for k, v in RGBA.items()}
QPOS_NAMES = {"arm_a": [f"joint{i}" for i in range(1, 8)],
              "arm_b": [f"arm_b__joint{i}" for i in range(1, 8)]}
BALL_IDS = {"arm_a": "ball_0", "arm_b": "ball_1"}
BIN_SITE = {"arm_a": {"blue": "box_target", "green": "green_box_target", "red": "red_box_target"},
            "arm_b": {"blue": "arm_b_blue_box_target", "green": "arm_b_green_box_target",
                      "red": "arm_b_red_box_target"}}
BIN_BODY = {"arm_a": {"blue": "target_box", "green": "target_box_green", "red": "target_box_red"},
            "arm_b": {"blue": "arm_b_target_box", "green": "arm_b_target_box_green",
                      "red": "arm_b_target_box_red"}}
BIN_COLOR = {"target_box": "blue", "target_box_green": "green", "target_box_red": "red",
             "arm_b_target_box": "blue", "arm_b_target_box_green": "green",
             "arm_b_target_box_red": "red"}
ACTION_DELTA = .003 * 1.5
DECISION_STEPS = 25
PLACEMENT_CONFIRM_S = .5
MAX_EPISODE_S = 28.0


def build_pair_scene(path: Path = SCENE) -> Path:
    """Keep exactly two free balls in a separate 24C scene; preserve ball physics."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    base = dual.build_dual_scene()
    tree = ET.parse(base); root = tree.getroot(); world = root.find("worldbody")
    for idx in (1, 2, 3):
        body = world.find(f"body[@name='ball_{idx}']")
        if body is not None:
            world.remove(body)
    ball_b = world.find("body[@name='ball_4']")
    if ball_b is None:
        raise RuntimeError("dual scene has no second staged ball")
    ball_b.set("name", "ball_1")
    ball_b.set("pos", ".90 -.08 .122")
    for node in ball_b.iter():
        if node.get("name") == "ball_joint_4": node.set("name", "ball_joint_1")
        elif node.get("name") == "ball_geom_4": node.set("name", "ball_geom_1")
    ball_a = world.find("body[@name='ball_0']")
    ball_a.set("pos", ".34 -.08 .122")
    mesh_dir = os.path.relpath(ROOT / "vendor/franka_emika_panda/assets", path.parent).replace("\\", "/")
    root.find("compiler").set("meshdir", mesh_dir)
    ET.indent(tree, space="  "); tree.write(path, encoding="utf-8", xml_declaration=True)
    return path


def _body_velocity(sim: dual.DualArmSimulation, body_name: str) -> np.ndarray:
    v = np.zeros(6)
    mujoco.mj_objectVelocity(sim.model, sim.data, mujoco.mjtObj.mjOBJ_BODY,
                             sim.model.body(body_name).id, v, 0)
    return v[3:].copy()


def _site_velocity(sim: dual.DualArmSimulation, arm_id: str) -> np.ndarray:
    arm = sim.arms[arm_id]
    jp = np.zeros((3, sim.model.nv)); jr = np.zeros_like(jp)
    mujoco.mj_jacSite(sim.model, sim.data, jp, jr, arm["grip_id"])
    return jp @ sim.data.qvel


def _base_frame(sim: dual.DualArmSimulation, arm_id: str) -> tuple[np.ndarray, np.ndarray]:
    """Return the arm base world pose used by local-frame observations/actions."""
    body_name = sim.arms[arm_id]["prefix"] + "link0"
    body = sim.data.body(body_name)
    return body.xpos.copy(), body.xmat.reshape(3, 3).copy()


def _observation_in_local_frame(sim: dual.DualArmSimulation, arm_id: str,
                                obs: np.ndarray) -> np.ndarray:
    """Rotate/translationally re-express the 44-value observation at arm base.

    Positions are base-relative; linear velocities and relative offsets are
    rotated only. The transform includes full base orientation, so no special
    case is coded for arm B or for a particular workspace.
    """
    obs = np.asarray(obs, dtype=np.float32).copy()
    base_pos, base_rot = _base_frame(sim, arm_id)
    inv = base_rot.T
    # Absolute positions (ball and gripper) become coordinates relative to base.
    for sl in (slice(3, 6), slice(9, 12)):
        world_pos = obs[sl].astype(float) * .5
        obs[sl] = (inv @ (world_pos - base_pos) / .5).astype(np.float32)
    # Relative position, velocities and ball-to-box displacement are vectors.
    for sl, scale in ((slice(0, 3), .4), (slice(6, 9), 1.),
                      (slice(12, 15), .5), (slice(15, 18), 1.),
                      (slice(37, 40), .5)):
        obs[sl] = (inv @ (obs[sl].astype(float) * scale) / scale).astype(np.float32)
    return obs


def _finger_contacts(sim: dual.DualArmSimulation, arm_id: str, ball_id: str) -> set[str]:
    p = sim.arms[arm_id]["prefix"]
    wanted = {p + "left_finger", p + "right_finger"}
    result = set()
    for i in range(sim.data.ncon):
        c = sim.data.contact[i]
        a = sim.model.body(int(sim.model.geom(int(c.geom1)).bodyid[0])).name or ""
        b = sim.model.body(int(sim.model.geom(int(c.geom2)).bodyid[0])).name or ""
        if a == ball_id and b in wanted: result.add(b)
        if b == ball_id and a in wanted: result.add(a)
    return result


def _observation(sim: dual.DualArmSimulation, arm_id: str, ball_id: str,
                 color: str, phase: int, last_grip: float) -> np.ndarray:
    prefix = sim.arms[arm_id]["prefix"]
    ball = sim.data.body(ball_id).xpos.copy()
    grip = sim.grip_position(arm_id)
    bv, gv = _body_velocity(sim, ball_id), _site_velocity(sim, arm_id)
    box = sim.data.site(BIN_SITE[arm_id][color]).xpos.copy()
    q = sim.data.qpos[sim.arms[arm_id]["qadr"]].copy()
    qv = sim.data.qvel[sim.arms[arm_id]["vadr"]].copy()
    opening = sum(float(sim.data.joint(prefix + f"finger_joint{i}").qpos[0]) for i in (1, 2))
    fingers = _finger_contacts(sim, arm_id, ball_id)
    phase_oh = np.eye(4, dtype=float)[min(phase, 3)]
    obs = np.concatenate([
        (ball-grip)/.4, ball/.5, bv, grip/.5, gv, bv-gv,
        q/np.pi, qv/4., [opening/.08, last_grip],
        [float(prefix+"left_finger" in fingers), float(prefix+"right_finger" in fingers)],
        [.08/.2], (box-grip)/.5, phase_oh,
    ]).astype(np.float32)
    if obs.shape != (44,) or not np.isfinite(obs).all():
        raise RuntimeError(f"{arm_id} invalid observation shape/data: {obs.shape}")
    return obs


def _inside_target(sim: dual.DualArmSimulation, ball_id: str, arm_id: str,
                   color: str) -> tuple[bool, bool, float]:
    ball = sim.data.body(ball_id).xpos
    box = sim.data.site(BIN_SITE[arm_id][color]).xpos
    body_name = BIN_BODY[arm_id][color]
    inside = (abs(ball[0]-box[0]) < .054 and abs(ball[1]-box[1]) < .054 and
              .119 <= ball[2] <= .22)
    floor_contact = False
    box_body = sim.model.body(body_name)
    first_geom = int(box_body.geomadr[0])
    end_geom = first_geom + int(box_body.geomnum[0])
    floor_geoms = {gid for gid in range(first_geom, end_geom)
                   if "floor" in sim.model.geom(gid).name}
    gid = sim.model.geom("ball_geom_" + ball_id.split("_")[-1]).id
    for i in range(sim.data.ncon):
        c = sim.data.contact[i]
        a_id, b_id = int(c.geom1), int(c.geom2)
        if (a_id == gid and b_id in floor_geoms) or (b_id == gid and a_id in floor_geoms):
            floor_contact = True
    speed = float(np.linalg.norm(_body_velocity(sim, ball_id)))
    return bool(inside), bool(floor_contact), speed


def _reset_pair(sim: dual.DualArmSimulation, colors: dict[str, str],
                positions: dict[str, np.ndarray]) -> None:
    mujoco.mj_resetData(sim.model, sim.data)
    for arm_id, arm in sim.arms.items():
        sim.data.qpos[arm["qadr"]] = dual.HOME
        prefix = arm["prefix"]
        sim.data.joint(prefix+"finger_joint1").qpos[0] = .04
        sim.data.joint(prefix+"finger_joint2").qpos[0] = .04
        sim.data.ctrl[arm["gripper_actuator"]] = 255.
        arm["target"] = dual.HOME.copy()
        arm["governor"] = dual.JointReferenceGovernor(
            sim.data.qpos[arm["qadr"]], sim.data.qvel[arm["vadr"]], arm["limits"], sim.dt)
        arm["qvel_block"].clear(); arm["previous_mean_qvel"] = None
        arm["max_measured_qvel"] = 0.; arm["max_measured_accel"] = 0.
        arm["violation"] = None; arm["gripper_command"] = 255.
        ball_id = BALL_IDS[arm_id]
        ball_joint = "ball_joint_" + ball_id.split("_")[-1]
        sim.data.joint(ball_joint).qpos[:] = [*positions[arm_id], 1., 0., 0., 0.]
        sim.data.joint(ball_joint).qvel[:] = 0.
        sim.model.geom("ball_geom_" + ball_id.split("_")[-1]).rgba[:] = RGBA[colors[arm_id]]
        sim.permit_object_contact(arm_id, ball_id)
    sim.data.ctrl[sim.model.actuator("conveyor_drive").id] = 0.
    mujoco.mj_forward(sim.model, sim.data)


def _phase_event(events: list[dict], arm_id: str, old: int, new: int,
                 sim: dual.DualArmSimulation, reason: str) -> None:
    events.append({"time_s": float(sim.data.time), "arm_id": arm_id,
                   "from_phase": old, "to_phase": new, "reason": reason})


def run_pair_episode(*args, **kwargs) -> dict:
    episode = pair_episode_steps(*args, **kwargs)
    try:
        next(episode)
    except StopIteration as end:
        return end.value
    episode.close()
    raise ValueError("use pair_episode_steps for interactive control")


def pair_episode_steps(seed: int, colors: tuple[str, str], parallel: bool = True,
                     scene: Path = SCENE, trace_physics: bool = False,
                     active_arms: tuple[str, ...] = ("arm_a", "arm_b"),
                     frame_callback=None,
                     initial_positions: dict[str, np.ndarray] | None = None,
                     controller_frame: str = "world",
                     manager_workspace_overrides: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
                     result_dir: Path | None = None,
                     trace_contact_points: bool = True,
                     track_inter_arm_separation: bool = False,
                     s1_tuning: dict[str, dict[str, float]] | None = None,
                     s1_dynamic_pace: dict[str, dict[str, float]] | None = None,
                     grasp_close_distance_m: dict[str, float] | None = None,
                     grasp_close_on_bilateral_contact: dict[str, bool] | None = None,
                     vertical_lift_ik: dict[str, bool] | None = None,
                     phase_pace_scales: dict[str, dict[int, float]] | None = None,
                     withdraw_during_settle: bool = False,
                     profile_timing: bool = False,
                     trace_grasp: bool = False,
                     decision_steps: int = DECISION_STEPS,
                     decision_steps_by_arm: dict[str, int] | None = None,
                     conveyor_speed_m_s: float = 0.0,
                     residual_policy=None, interactive: bool = False,
                     stop_after_phase: int | None = None, physics_frame=None,
                     initial_roll_s: float = 0., live_sim=None,
                     live_ball_ids: dict[str, str] | None = None,
                     retreat_offsets_m: dict[str, tuple[float, float, float]] | None = None,
                     live_drop_slots: dict[str, tuple[float, float]] | None = None,
                     report_ball_outcomes: bool = False,
                     clearance_planner=None):
    """Yield optional decision boundaries while running the shared controller."""
    if len(colors) != 2 or any(c not in COLORS for c in colors):
        raise ValueError("provide exactly two colors from blue/green/red")
    if not active_arms or any(a not in BALL_IDS for a in active_arms):
        raise ValueError("active_arms must contain arm_a and/or arm_b")
    if controller_frame not in ("world", "local"):
        raise ValueError("controller_frame must be 'world' or 'local'")
    if not isinstance(withdraw_during_settle, (bool, np.bool_)):
        raise ValueError("withdraw_during_settle must be boolean")
    if clearance_planner is not None and not callable(clearance_planner):
        raise ValueError("clearance_planner must be callable")
    decision_steps = int(decision_steps)
    if decision_steps < 1 or decision_steps > DECISION_STEPS:
        raise ValueError(f"decision_steps must be between 1 and {DECISION_STEPS}")
    decision_steps_by_arm = decision_steps_by_arm or {}
    decision_intervals = {a: int(decision_steps_by_arm.get(a, decision_steps)) for a in active_arms}
    if any(v < 1 or v > DECISION_STEPS for v in decision_intervals.values()):
        raise ValueError(f"per-arm decision intervals must be between 1 and {DECISION_STEPS}")
    simulation_step_steps = int(np.gcd.reduce(list(decision_intervals.values())))
    if not np.isfinite(conveyor_speed_m_s) or abs(conveyor_speed_m_s) > .02:
        raise ValueError("conveyor_speed_m_s must be finite and within ±0.02 m/s")
    retreat_offsets_m = retreat_offsets_m or {}
    retreat = {}
    for aid, offset in retreat_offsets_m.items():
        xyz = np.asarray(offset, dtype=float)
        if (aid not in active_arms or xyz.shape != (3,) or not np.isfinite(xyz).all() or
                np.linalg.norm(xyz[:2]) > .14 or not .10 <= xyz[2] <= .20):
            raise ValueError("invalid post-release clearance offset")
        retreat[aid] = xyz
    slots = {}
    for aid, offset in (live_drop_slots or {}).items():
        xy = np.asarray(offset, dtype=float)
        if live_sim is None or aid not in active_arms or xy.shape != (2,) or not np.isfinite(xy).all() or np.any(np.abs(xy) > .048):
            raise ValueError("drop slots require a live feed and must lie within the usable bin")
        slots[aid] = np.r_[xy, 0.]
    # Optional Task 4F.25A controls. Omission preserves 4F.24C.3 behavior.
    s1_tuning = s1_tuning or {}
    s1_dynamic_pace = s1_dynamic_pace or {}
    grasp_close_distance_m = grasp_close_distance_m or {}
    grasp_close_on_bilateral_contact = grasp_close_on_bilateral_contact or {}
    vertical_lift_ik = vertical_lift_ik or {}
    phase_pace_scales = phase_pace_scales or {}
    s1_defaults = {"start_delay_s": 0.0, "pace_scale": 1.0,
                   "approach_height_offset_m": 0.0, "action_smoothing": 0.0}
    # Pace scale only changes the Cartesian command increment. The joint
    # velocity/acceleration governors and collision filter remain unchanged.
    s1_limits = {"start_delay_s": (0.0, 0.15), "pace_scale": (0.90, 1.50),
                 "approach_height_offset_m": (-0.002, 0.002),
                 "action_smoothing": (0.0, 0.30)}
    normalized_s1: dict[str, dict[str, float]] = {}
    for candidate, values in s1_tuning.items():
        if candidate not in BALL_IDS:
            raise ValueError(f"unknown arm in S1 tuning: {candidate}")
        normalized_s1[candidate] = s1_defaults.copy()
        for key, value in values.items():
            if key not in s1_limits or not np.isfinite(value):
                raise ValueError(f"invalid S1 parameter {key}={value!r}")
            low, high = s1_limits[key]
            if not low <= float(value) <= high:
                raise ValueError(f"S1 parameter {key} outside [{low}, {high}]")
            normalized_s1[candidate][key] = float(value)
    normalized_dynamic: dict[str, dict[str, float]] = {}
    for candidate, values in s1_dynamic_pace.items():
        if candidate not in BALL_IDS:
            raise ValueError(f"unknown arm in dynamic S1 pace: {candidate}")
        profile = {"distance_threshold_m": .08, "far_scale": 1.30, "near_scale": 1.0}
        for key, value in values.items():
            bounds = {"distance_threshold_m": (.03, .16), "far_scale": (.90, 1.50),
                      "near_scale": (.90, 1.50)}
            if key not in bounds or not np.isfinite(value):
                raise ValueError(f"invalid dynamic pace parameter {key}={value!r}")
            low, high = bounds[key]
            if not low <= float(value) <= high:
                raise ValueError(f"dynamic pace parameter {key} outside [{low}, {high}]")
            profile[key] = float(value)
        normalized_dynamic[candidate] = profile
    normalized_close_distance: dict[str, float] = {}
    for candidate, value in grasp_close_distance_m.items():
        if candidate not in BALL_IDS or not np.isfinite(value) or not .015 <= float(value) <= .060:
            raise ValueError(f"grasp close trigger for {candidate} must be within 0.015–0.060 m")
        normalized_close_distance[candidate] = float(value)
    normalized_contact_close: dict[str, bool] = {}
    for candidate, value in grasp_close_on_bilateral_contact.items():
        if candidate not in BALL_IDS or not isinstance(value, (bool, np.bool_)):
            raise ValueError(f"bilateral close trigger for {candidate} must be boolean")
        normalized_contact_close[candidate] = bool(value)
    normalized_vertical_lift: dict[str, bool] = {}
    for candidate, value in vertical_lift_ik.items():
        if candidate not in BALL_IDS or not isinstance(value, (bool, np.bool_)):
            raise ValueError(f"vertical lift mode for {candidate} must be boolean")
        normalized_vertical_lift[candidate] = bool(value)
    normalized_phase_pace: dict[str, dict[int, float]] = {}
    for candidate, values in phase_pace_scales.items():
        if candidate not in BALL_IDS:
            raise ValueError(f"unknown arm in phase pace scales: {candidate}")
        for phase, value in values.items():
            if int(phase) not in (1, 2, 3) or not np.isfinite(value) or not 0.90 <= float(value) <= 2.00:
                raise ValueError(f"phase pace must be 0.90–2.00 for phases 1–3, got {phase}={value!r}")
        normalized_phase_pace[candidate] = {int(k): float(v) for k, v in values.items()}
    active_arms = tuple(dict.fromkeys(active_arms))
    rng = np.random.default_rng(int(seed))
    positions = {"arm_a": np.array([rng.uniform(.33,.35), rng.uniform(-.086,-.074), .122]),
                 "arm_b": np.array([rng.uniform(.89,.91), rng.uniform(-.086,-.074), .122])}
    if initial_positions is not None:
        for arm_id in ("arm_a", "arm_b"):
            if arm_id in initial_positions:
                p = np.asarray(initial_positions[arm_id], dtype=float)
                if p.shape != (3,) or not np.isfinite(p).all():
                    raise ValueError(f"initial position for {arm_id} must be a finite XYZ vector")
                positions[arm_id] = p.copy()
    sim = dual.DualArmSimulation(scene) if live_sim is None else live_sim
    color_by_arm = {"arm_a": colors[0], "arm_b": colors[1]}
    ball_by_arm = BALL_IDS.copy()
    if live_sim is None:
        _reset_pair(sim, color_by_arm, positions)
    else:
        if live_ball_ids is None or set(live_ball_ids) != set(active_arms):
            raise ValueError("live_ball_ids must identify one fed body for each active arm")
        ball_by_arm.update(live_ball_ids)
    sim.data.ctrl[sim.model.actuator("conveyor_drive").id] = float(conveyor_speed_m_s)
    if initial_roll_s:
        for aid in active_arms:
            sim.permitted_surfaces[aid] = {"conveyor"}
        sim.step(round(initial_roll_s / sim.dt))
    manager = dual.default_task_manager()
    # Single-arm diagnostic trials may place a robot's ball in the other
    # robot's world-frame zone to create identical local conditions. In that
    # mode, constrain ownership to the explicitly selected arm and use the
    # shared tabletop envelope; normal paired/parallel runs retain the
    # original non-overlapping workspace assignments above.
    if len(active_arms) == 1:
        for candidate, record in manager.arms.items():
            record.available = candidate in active_arms
            if candidate in active_arms:
                record.workspace = (np.array([-.35, -.62, .08]),
                                    np.array([1.25, .82, .42]))
    if manager_workspace_overrides:
        for candidate, bounds in manager_workspace_overrides.items():
            if candidate not in manager.arms or len(bounds) != 2:
                raise ValueError(f"invalid workspace override for {candidate}")
            low, high = (np.asarray(v, float) for v in bounds)
            if low.shape != (3,) or high.shape != (3,) or np.any(low >= high):
                raise ValueError(f"workspace override for {candidate} must be ordered XYZ bounds")
            manager.arms[candidate].workspace = (low.copy(), high.copy())
    for arm_id in active_arms:
        manager.upsert_ball(dual.BallTrack(ball_by_arm[arm_id], color_by_arm[arm_id],
            positions[arm_id].copy(), np.zeros(3), color_by_arm[arm_id], float("inf")))
    assignment_wall = {}
    for arm_id in active_arms:
        assign_t0 = time.perf_counter()
        owner = manager.assign(ball_by_arm[arm_id], float(sim.data.time), {arm_id: .5}, {arm_id: 9.},
                               {arm_id: set(COLORS)})
        assignment_wall[arm_id] = (assign_t0, time.perf_counter())
        if owner != arm_id:
            raise RuntimeError(f"manager failed to assign {ball_by_arm[arm_id]} to {arm_id}")

    def new_state(a):
        return {"phase": 0, "active": a in active_arms, "contact_s": 0., "place_s": 0., "last_grip": -1.,
                  "command_xyz": sim.grip_position(a), "ready": False, "sorted": False,
                  "failed": False, "failure": None, "release_block_reported": False,
                  "first_command_latency_wall_s": None,
                  "release_commanded": False,
                  "return_stage": 0, "return_clear_q": None,
                  "early_withdraw_q": None, "early_withdraw_started_s": None,
                  "early_withdraw_attempted": False,
                  "grasp_close_distance_m": normalized_close_distance.get(a),
                  "grasp_close_on_bilateral_contact": normalized_contact_close.get(a, False),
                  "vertical_lift_ik": normalized_vertical_lift.get(a, False),
                  "grasp_close_latched": False, "grasp_close_source": None,
                  "last_grip_command": False,
                  "grasp_timing": {"close_command_s": None, "first_contact_control_s": None,
                      "bilateral_contact_start_s": None, "stable_grasp_s": None,
                      "lift_command_start_s": None},
                  "phase_times": {"start": 0.},
                  "phase_motion_s": {str(i): 0. for i in range(5)},
                  "phase_wait_s": {str(i): 0. for i in range(5)},
                  "phase_planning_wall_s": {str(i): 0. for i in range(5)},
                  "phase_physics_wall_s": {str(i): 0. for i in range(5)},
                  "s1_tuning": normalized_s1.get(a, s1_defaults).copy(),
                  "phase_pace_scales": normalized_phase_pace.get(a, {}).copy(),
                  "s1_dynamic_pace": normalized_dynamic.get(a),
                  "s1_previous_action": np.zeros(3),
                  "max_relative_ball_distance_m": 0., "residual_ticks": 0,
                  "residual_magnitude": 0., "residual_rejections": 0}
    states = {a: new_state(a) for a in sim.arms}
    for arm_id in sim.arms:
        if arm_id not in active_arms:
            states[arm_id]["ready"] = True
            continue
        manager.transition(arm_id, dual.ArmMode.APPROACHING)
    events: list[dict] = []
    physics_trace: list[dict] = []
    separation_stats = {"method": "minimum distance between robot link-body origins; not surface clearance",
                        "minimum_m": float("inf"), "time_s": None, "physics_samples": 0}
    arm_body_names = {a: [sim.model.body(int(i)).name for i in sorted(sim.robot_body_ids[a])]
                      for a in sim.arms}
    trace_previous_qvel = {a: sim.data.qvel[sim.arms[a]["vadr"]].copy() for a in sim.arms}
    trace_previous_pose = {a: None for a in sim.arms}
    for state in states.values():
        state["phase_times"]["start"] = float(sim.data.time)
    start_sim = float(sim.data.time); wall0 = time.perf_counter(); cpu0 = time.process_time()
    serial_order = ("arm_a", "arm_b")
    serial_cursor = 0
    safety_stop = None
    max_steps = int(MAX_EPISODE_S / sim.dt)
    control_index = 0
    while sim.data.time - start_sim < MAX_EPISODE_S and control_index < max_steps // simulation_step_steps:
        if all(s["ready"] or s["failed"] for s in states.values()): break
        residuals = (yield (sim, states)) if interactive else {}
        tick = control_index * simulation_step_steps
        decision_phase = {a: states[a]["phase"] for a in states}
        planning_t0 = time.perf_counter() if profile_timing else 0.0
        if parallel:
            active = [a for a in sim.arms if not states[a]["ready"] and not states[a]["failed"]]
        else:
            while serial_cursor < len(serial_order) and (states[serial_order[serial_cursor]]["ready"] or
                                                          states[serial_order[serial_cursor]]["failed"]):
                serial_cursor += 1
            active = [] if serial_cursor >= len(serial_order) else [serial_order[serial_cursor]]
        targets = {a: sim.arms[a]["target"].copy() for a in sim.arms}
        new_commands = {}
        for arm_id in active:
            state = states[arm_id]
            if tick % decision_intervals[arm_id] != 0:
                continue
            if (state["phase"] == 0 and
                    sim.data.time - start_sim < state["s1_tuning"]["start_delay_s"]):
                continue
            if state["phase"] == 4:
                targets[arm_id] = (state["return_clear_q"].copy()
                                   if state["return_stage"] == 0 else dual.HOME.copy())
                continue
            if state["phase"] == 3 and state["early_withdraw_q"] is not None:
                targets[arm_id] = state["early_withdraw_q"].copy()
                continue
            ball_id, color = ball_by_arm[arm_id], color_by_arm[arm_id]
            obs = _observation(sim, arm_id, ball_id, color, state["phase"], state["last_grip"])
            slot = slots.get(arm_id)
            target_offset = slot
            if slot is not None and state["phase"] == 3 and not state["release_commanded"]:
                # Aim with the ball center while it is still physically grasped.
                relative = sim.data.body(ball_id).xpos - sim.grip_position(arm_id)
                target_offset = slot - np.r_[np.clip(relative[:2], -.025, .025), 0.]
            if target_offset is not None and state["phase"] in (2, 3):
                obs[37:40] += target_offset/.5
            controller_obs = (_observation_in_local_frame(sim, arm_id, obs)
                              if controller_frame == "local" else obs)
            old_delta = t3.ACTION_DELTA_M
            try:
                t3.ACTION_DELTA_M = ACTION_DELTA
                action = np.asarray(t3.teacher_action(controller_obs), float)
            finally:
                t3.ACTION_DELTA_M = old_delta
            residual = None
            if state["phase"] <= 2:
                residual = (residual_policy(sim, arm_id, ball_id, color, state)
                            if residual_policy is not None else (residuals or {}).get(arm_id))
            if residual is not None:
                residual = np.asarray(residual, dtype=float)
                if residual.shape != (12,) or not np.isfinite(residual).all():
                    raise ValueError("expected a finite 12-component grasp action")
                residual = np.clip(residual, -1., 1.)
                state["residual_ticks"] += 1
                state["residual_magnitude"] += float(np.linalg.norm(residual))
                state["last_residual"] = residual
            if state["phase"] == 0:
                smoothing = state["s1_tuning"]["action_smoothing"]
                action[:3] = ((1.0 - smoothing) * action[:3] +
                              smoothing * state["s1_previous_action"])
                state["s1_previous_action"] = action[:3].copy()
            state["last_grip"] = 1. if action[3] > 0 else -1.
            state["last_controller_action_xyz"] = action[:3].copy()
            if controller_frame == "local":
                _, base_rot = _base_frame(sim, arm_id)
                action_world = action.copy()
                action_world[:3] = base_rot @ action[:3]
            else:
                action_world = action
            # Optional, arm-invariant S2 control candidate. During the
            # confirmed-grasp lift only, suppress lateral policy motion
            # and retain its upward command. The default (unset) preserves
            # the previously validated controller exactly.
            if state["phase"] == 1 and normalized_vertical_lift.get(arm_id, False):
                action_world = action_world.copy()
                action_world[0:2] = 0.0
                action_world[2] = max(0.0, float(action_world[2]))
            state["last_action_xyz"] = action_world[:3].copy()
            grip = sim.grip_position(arm_id)
            pace = state["s1_tuning"]["pace_scale"]
            if state["phase"] == 0 and state["s1_dynamic_pace"] is not None:
                distance = float(np.linalg.norm((sim.data.body(ball_id).xpos-grip)[:2]))
                profile = state["s1_dynamic_pace"]
                pace = (profile["far_scale"] if distance > profile["distance_threshold_m"]
                        else profile["near_scale"])
            phase_scale = (pace if state["phase"] == 0 else
                           state["phase_pace_scales"].get(state["phase"], 1.0))
            # Keep the Cartesian command rate unchanged when changing
            # decision cadence. Physics and safety still execute every tick.
            step_delta = ACTION_DELTA * phase_scale * decision_intervals[arm_id] / DECISION_STEPS
            proposed = state["command_xyz"] + action_world[:3] * step_delta
            bounded = np.clip(proposed, [.20, -.58, .095], [1.08, .74, .72])
            # Keep the original incremental-command interface, but prevent
            # accumulated servo lag from carrying the target past the
            # current phase waypoint.
            if state["phase"] == 0:
                ball_now = sim.data.body(ball_id).xpos.copy()
                horiz = float(np.linalg.norm((ball_now-grip)[:2]))
                approach_z = (.09 + state["s1_tuning"]["approach_height_offset_m"]
                              if horiz > .012 else .001)
                phase_goal = ball_now + np.array([0., 0., approach_z])
            elif state["phase"] == 1:
                phase_goal = sim.data.body(ball_id).xpos.copy() + np.array([0., 0., .125])
            else:
                phase_goal = sim.data.site(BIN_SITE[arm_id][color]).xpos.copy() + np.array([0., 0., .12])
                if target_offset is not None:
                    phase_goal += target_offset
            old_error = phase_goal - state["command_xyz"]
            new_error = phase_goal - bounded
            if (np.linalg.norm(new_error) > np.linalg.norm(old_error) - 5e-5 and
                    np.linalg.norm(old_error) > 1e-9):
                bounded = state["command_xyz"] + old_error / np.linalg.norm(old_error) * min(
                    step_delta, float(np.linalg.norm(old_error)))
            previous_command = state["command_xyz"]
            phase = state["phase"]
            state["contact_required_s"] = .25
            state["lift_required_m"] = .10
            nominal_bounded = bounded
            if residual is not None:
                _, rot = _base_frame(sim, arm_id)
                rel = sim.data.body(ball_id).xpos - grip
                # Residuals fade into the validated carry route.
                local_weight = (float(np.clip(1. - np.linalg.norm(grip-state["carry_start"])/.12, 0., 1.))
                                if phase == 2 else 1.)
                scale = float(np.clip(1. + .30*residual[9], .70,
                                      1. if phase == 2 else (1.5 if phase == 0 else 2.)/phase_scale))
                prior_scale = state.get("residual_pace", 1.)
                ramp = .12 + .08*residual[10]
                scale = float(np.clip(scale, prior_scale-ramp, prior_scale+ramp))
                state["residual_pace"] = scale
                near = float(np.clip(1. - np.linalg.norm(rel)/.14, 0., 1.))
                correction = rot @ residual[:3] * (.002 * near)
                if phase == 0:
                    correction += _body_velocity(sim, ball_id)*(.08*residual[8]*near)
                    state["contact_required_s"] = .25 - .10*residual[11]
                elif phase == 1:
                    state["lift_required_m"] = .10 + .010*max(0., residual[11])
                bounded = np.clip(previous_command + (nominal_bounded-previous_command) *
                                  (1. + local_weight*(scale-1.)) + correction*local_weight,
                                  [.20, -.58, .095], [1.08, .74, .72])
                arm = sim.arms[arm_id]
                ori = arm["orientation"] if arm["orientation"] is not None else colorsortbot.ORIENTATION
                shifted_ori = Rotation.from_rotvec(rot @ residual[3:6] *
                                                    (.14*near*local_weight)).as_matrix() @ ori
                q, candidate_ik = sim.inverse_kinematics(arm_id, bounded, orientation=shifted_ori)
                if not candidate_ik["reachable"]:
                    state["residual_rejections"] += 1
                    bounded = nominal_bounded
                    residual = None
            if residual is None:
                q, ik = sim.inverse_kinematics(arm_id, bounded)
            else:
                ik = candidate_ik
            state["command_xyz"] = bounded
            state["last_command_xyz"] = bounded.copy()
            if not ik["reachable"]:
                nominal_ik = dict(ik)
                q, ik = sim.inverse_kinematics_recovery(arm_id, bounded,
                    seed_q=sim.arms[arm_id]["target"], baseline=nominal_ik)
                if ik.get("recovery_method"):
                    events.append({"time_s": float(sim.data.time), "arm_id": arm_id,
                        "event": "ik_recovered", "method": ik["recovery_method"],
                        "attempts": ik["recovery_attempts"],
                        "iterations": ik["iterations"],
                        "nominal_position_error_m": nominal_ik["position_error_m"],
                        "recovered_position_error_m": ik["position_error_m"],
                        "recovered_orientation_error_rad": ik["orientation_error_rad"],
                        "recovery_wall_s": ik["recovery_wall_s"]})
                else:
                    state["failed"] = True; state["failure"] = "ik_unreachable"
                    manager.release_failed_assignment(ball_id, "ik", float(sim.data.time))
                    events.append({"time_s": float(sim.data.time), "arm_id": arm_id,
                                   "event": "safe_stop", "reason": "ik_unreachable",
                                   "position_error_m": nominal_ik["position_error_m"],
                                   "recovery_attempts": ik.get("recovery_attempts", 0),
                                   "recovery_wall_s": ik.get("recovery_wall_s", 0.0)})
                    continue
            targets[arm_id] = q
            close_command = bool(action_world[3] > 0)
            close_trigger = state["grasp_close_distance_m"]
            if state["phase"] == 0 and close_trigger is not None:
                rel = sim.data.body(ball_id).xpos - sim.grip_position(arm_id)
                if float(np.linalg.norm(rel)) <= close_trigger:
                    state["grasp_close_latched"] = True
                    state["grasp_close_source"] = "distance_trigger"
            if (state["phase"] == 0 and state["grasp_close_on_bilateral_contact"] and
                    _finger_contacts(sim, arm_id, ball_id) == {
                        sim.arms[arm_id]["prefix"]+"left_finger",
                        sim.arms[arm_id]["prefix"]+"right_finger"}):
                state["grasp_close_latched"] = True
                state["grasp_close_source"] = "bilateral_contact_trigger"
            if residual is not None and phase == 0:
                distance = float(np.linalg.norm(rel - np.array([0., 0., -.001])))
                if residual[6] != 0.:
                    close_command = distance < .012 + .010*residual[6]
                if state["last_grip_command"] and distance < .045:
                    close_command = True
            state["grip_ramp_action"] = None if residual is None else float(residual[7])
            if state["grasp_close_latched"]:
                close_command = True
            state["last_grip"] = 1. if close_command else -1.
            new_commands[arm_id] = close_command
            if state["first_command_latency_wall_s"] is None:
                t0, assigned_wall = assignment_wall[arm_id]
                first_wall = time.perf_counter()
                state["first_command_latency_wall_s"] = first_wall - assigned_wall
                events.append({"time_s": float(sim.data.time), "arm_id": arm_id,
                               "event": "first_motion_command_issued",
                               "assignment_to_first_command_sim_s": float(sim.data.time - start_sim),
                               "manager_assignment_wall_s": float(assigned_wall - t0),
                               "post_assignment_command_wall_s": float(first_wall - assigned_wall)})

        # Permit the assigned ball through manipulation and placement,
        # including physical release and settling. Once the arm leaves
        # placement, contact is an obstacle again. Keep this permission
        # after an IK failure so the intended hold contact cannot
        # overwrite the primary failure with a secondary path stop.
        permitted = {a: ({ball_by_arm[a]} if (live_sim is None or states[a]["active"]) and states[a]["phase"] <= 3 else set())
                     for a in sim.arms}
        bins_permitted = {a: ({BIN_BODY[a][color_by_arm[a]]}
                               if states[a]["phase"] == 3 and
                               states[a]["early_withdraw_q"] is None else set())
                          for a in sim.arms}
        surfaces_permitted = {a: ({"conveyor"} if states[a]["phase"] == 0 and
                                   not states[a]["failed"] else set()) for a in sim.arms}
        path = sim.check_joint_paths(targets, permitted_balls=permitted,
                                     permitted_bins=bins_permitted,
                                     permitted_surfaces=surfaces_permitted)
        if profile_timing:
            elapsed = time.perf_counter() - planning_t0
            profiled = [a for a in active if not states[a]["failed"]]
            if profiled:
                for a in profiled:
                    states[a]["phase_planning_wall_s"][str(decision_phase[a])] += elapsed / len(profiled)
        if not path["safe"]:
            safety_stop = path
            for arm_id in active:
                if not states[arm_id]["failed"]:
                    states[arm_id]["failed"] = True
                    states[arm_id]["failure"] = "predicted_path_collision"
                    manager.release_failed_assignment(ball_by_arm[arm_id], "safety", float(sim.data.time))
                else:
                    events.append({"time_s": float(sim.data.time), "arm_id": arm_id,
                                   "event": "path_stop_after_prior_failure",
                                   "primary_failure": states[arm_id]["failure"]})
            events.append({"time_s": float(sim.data.time), "event": "shared_path_stop",
                           "reason": path["reason"], "contacts": path["collisions"]})
            break
        for arm_id, q in targets.items():
            sim.set_joint_target(arm_id, q)
        for arm_id, close in new_commands.items():
            state = states[arm_id]
            phase = state["phase"]
            valid_release = False
            if phase == 3:
                # Do not reuse the `grip` variable from the last arm in
                # the preceding action loop; release checks are per-arm.
                grip = sim.grip_position(arm_id)
                ball = sim.data.body(ball_by_arm[arm_id]).xpos
                box = sim.data.site(BIN_SITE[arm_id][color_by_arm[arm_id]]).xpos
                fingers = _finger_contacts(sim, arm_id, ball_by_arm[arm_id])
                release_checks = {
                    "bilateral": fingers == {sim.arms[arm_id]["prefix"]+"left_finger",
                                             sim.arms[arm_id]["prefix"]+"right_finger"},
                    "lift_ok": ball[2]-positions[arm_id][2] >= .10,
                    "ball_grip_ok": np.linalg.norm(ball-grip) < .05,
                    "box_xy_ok": np.linalg.norm(grip[:2]-box[:2]) < .025,
                    "height_ok": grip[2] > .215,
                }
                if arm_id in slots:
                    slot = box[:2] + slots[arm_id][:2]
                    release_checks["box_xy_ok"] = (
                        np.all(np.abs(grip[:2]-box[:2]) < .072) and
                        np.linalg.norm(grip[:2]-slot) < .032 and
                        np.linalg.norm(ball[:2]-slot) < .0055)
                    if not state["release_commanded"]:
                        release_checks["ball_xy_settled"] = (
                            np.linalg.norm(_body_velocity(sim, ball_by_arm[arm_id])[:2]) < .025)
                valid_release = all(release_checks.values())
                if not state["release_block_reported"]:
                    events.append({"time_s": float(sim.data.time), "arm_id": arm_id,
                                   "event": "release_interlock_evaluated", "checks": release_checks,
                                   "release_allowed": bool(valid_release),
                                   "finger_contacts": sorted(fingers),
                                   "lift_m": float(ball[2]-positions[arm_id][2]),
                                   "ball_grip_distance_m": float(np.linalg.norm(ball-grip)),
                                   "grip_box_xy_distance_m": float(np.linalg.norm(grip[:2]-box[:2])),
                                   "grip_xyz": grip.tolist(), "box_xyz": box.tolist()})
                    state["release_block_reported"] = True
                close = not (valid_release or (arm_id in slots and state["release_commanded"]))
                if valid_release and not state["release_commanded"]:
                    state["release_commanded"] = True
                    events.append({"time_s": float(sim.data.time), "arm_id": arm_id,
                                   "event": "release_commanded", "ball_id": ball_by_arm[arm_id],
                                   "grip_xyz": grip.tolist(), "box_xyz": box.tolist()})
            if phase >= 1 and phase != 3: close = True
            desired_grip_state = bool(close)
            if desired_grip_state != state["last_grip_command"]:
                if desired_grip_state and phase in (0, 1):
                    state["grasp_timing"]["close_command_s"] = float(sim.data.time)
                    events.append({"time_s": float(sim.data.time), "arm_id": arm_id,
                                   "event": "gripper_close_command", "phase": phase,
                                   "source": (state["grasp_close_source"] if state["grasp_close_latched"] else
                                              "residual_policy" if state.get("grip_ramp_action") is not None
                                              else "teacher_policy"),
                                   "trigger_distance_m": state["grasp_close_distance_m"]})
                elif not desired_grip_state:
                    events.append({"time_s": float(sim.data.time), "arm_id": arm_id,
                                   "event": "gripper_open_command", "phase": phase})
                state["last_grip_command"] = desired_grip_state
            sim.set_gripper(arm_id, close)
            ramp_action = state.get("grip_ramp_action")
            if phase == 0 and close and ramp_action is not None:
                cap = max(0., -ramp_action)
                old_command = state.get("ramped_grip", 255.)
                state["ramped_grip"] = max(0., old_command - (255. - 205.*cap))
                sim.arms[arm_id]["gripper_command"] = state["ramped_grip"]
            else:
                state["ramped_grip"] = 0. if close else 255.
            state["last_grip"] = 1. if close else -1.
        sim.permitted_balls = permitted
        sim.permitted_bins = bins_permitted
        sim.permitted_surfaces = surfaces_permitted

        def capture_physics_tick(world: dual.DualArmSimulation) -> None:
            if physics_frame is not None:
                physics_frame(world, states)
            if track_inter_arm_separation:
                pa = np.asarray([world.data.body(n).xpos.copy() for n in arm_body_names["arm_a"]])
                pb = np.asarray([world.data.body(n).xpos.copy() for n in arm_body_names["arm_b"]])
                distances = np.linalg.norm(pa[:, None, :] - pb[None, :, :], axis=2)
                closest = float(np.min(distances))
                separation_stats["physics_samples"] += 1
                if closest < separation_stats["minimum_m"]:
                    separation_stats["minimum_m"] = closest
                    separation_stats["time_s"] = float(world.data.time)
            if not trace_physics and not trace_grasp:
                return
            for trace_arm in active_arms:
                trace_state = states[trace_arm]
                # Force/slip diagnostics requested by 4F.24C.2 are only
                # needed during carry; retaining 1 kHz data elsewhere
                # adds large I/O/runtime overhead without grip evidence.
                if not ((trace_physics and trace_state["phase"] == 2) or
                        (trace_grasp and trace_state["phase"] in (0, 1))):
                    continue
                ball_name = ball_by_arm[trace_arm]
                grip_now = world.grip_position(trace_arm)
                ball_now = world.data.body(ball_name).xpos.copy()
                trace_prefix = world.arms[trace_arm]["prefix"]
                if trace_contact_points:
                    finger_set = _finger_contacts(world, trace_arm, ball_name)
                    bv = _body_velocity(world, ball_name)
                    gv = _site_velocity(world, trace_arm)
                else:
                    prev = trace_previous_pose[trace_arm]
                    if prev is None:
                        bv = _body_velocity(world, ball_name)
                        gv = _site_velocity(world, trace_arm)
                    else:
                        bv = (ball_now - prev["ball"]) / world.dt
                        gv = (grip_now - prev["grip"]) / world.dt
                    trace_previous_pose[trace_arm] = {"ball": ball_now.copy(), "grip": grip_now.copy()}
                    finger_set = set()
                forces = {"left": 0.0, "right": 0.0}
                normal_forces = {"left": 0.0, "right": 0.0}
                tangential_forces = {"left": 0.0, "right": 0.0}
                contact_points = {"left": [], "right": []} if trace_contact_points else None
                for ci in range(world.data.ncon):
                    contact = world.data.contact[ci]
                    g1 = world.model.geom(int(contact.geom1))
                    g2 = world.model.geom(int(contact.geom2))
                    body1 = world.model.body(int(g1.bodyid[0])).name or ""
                    body2 = world.model.body(int(g2.bodyid[0])).name or ""
                    if body1 != ball_name and body2 != ball_name:
                        continue
                    other = body2 if body1 == ball_name else body1
                    if other not in {trace_prefix+"left_finger", trace_prefix+"right_finger"}:
                        continue
                    finger_set.add(other)
                    wrench = np.zeros(6)
                    mujoco.mj_contactForce(world.model, world.data, ci, wrench)
                    which = "left" if other.endswith("left_finger") else "right"
                    forces[which] += float(np.linalg.norm(wrench[:3]))
                    # MuJoCo contact-frame force uses component 0 for
                    # normal force and components 1:3 for tangential
                    # friction. Keep this measurement-only instrumentation
                    # separate from the controller and safety decisions.
                    normal_forces[which] += abs(float(wrench[0]))
                    tangential_forces[which] += float(np.linalg.norm(wrench[1:3]))
                    if contact_points is not None:
                        contact_points[which].append(np.asarray(contact.pos, float).tolist())
                arm_data = world.arms[trace_arm]
                q_now = world.data.qpos[arm_data["qadr"]].copy()
                qd_now = world.data.qvel[arm_data["vadr"]].copy()
                qdd_now = (qd_now - trace_previous_qvel[trace_arm]) / world.dt
                trace_previous_qvel[trace_arm] = qd_now.copy()
                grip_rotation = world.data.site(arm_data["grip_id"]).xmat.reshape(3, 3).copy()
                desired_rotation = arm_data["orientation"]
                orientation_error = Rotation.from_matrix(desired_rotation @ grip_rotation.T).as_rotvec()
                trace_state_action = trace_state.get("last_action_xyz", np.zeros(3))
                trace_target = trace_state.get("last_command_xyz", grip_now)
                trace_row = {
                    "time_s": float(world.data.time), "arm_id": trace_arm,
                    "controller_frame": controller_frame,
                    "phase": int(trace_state["phase"]),
                    "gripper_command": float(world.arms[trace_arm]["gripper_command"]),
                    "finger_width_left_m": float(world.data.joint(trace_prefix+"finger_joint1").qpos[0]),
                    "finger_width_right_m": float(world.data.joint(trace_prefix+"finger_joint2").qpos[0]),
                    "left_contact": trace_prefix+"left_finger" in finger_set,
                    "right_contact": trace_prefix+"right_finger" in finger_set,
                    "left_contact_force_norm_N": forces["left"],
                    "right_contact_force_norm_N": forces["right"],
                    "left_normal_force_N": normal_forces["left"],
                    "right_normal_force_N": normal_forces["right"],
                    "left_tangential_force_N": tangential_forces["left"],
                    "right_tangential_force_N": tangential_forces["right"],
                    "grip_x_m": float(grip_now[0]), "grip_y_m": float(grip_now[1]),
                    "grip_z_m": float(grip_now[2]),
                    "ball_x_m": float(ball_now[0]), "ball_y_m": float(ball_now[1]),
                    "ball_z_m": float(ball_now[2]),
                    "relative_x_m": float(ball_now[0]-grip_now[0]),
                    "relative_y_m": float(ball_now[1]-grip_now[1]),
                    "relative_z_m": float(ball_now[2]-grip_now[2]),
                    "relative_distance_m": float(np.linalg.norm(ball_now-grip_now)),
                    "relative_velocity_xyz_m_s": (bv - gv).tolist(),
                    "relative_speed_m_s": float(np.linalg.norm(bv - gv)),
                    "controller_action_xyz": trace_state.get("last_controller_action_xyz", np.zeros(3)).tolist(),
                    "world_action_xyz": trace_state.get("last_action_xyz", np.zeros(3)).tolist(),
                    "ball_speed_m_s": float(np.linalg.norm(bv)),
                    "grip_velocity_xyz_m_s": gv.tolist(),
                    "grip_speed_m_s": float(np.linalg.norm(gv)),
                    "grip_orientation_matrix": grip_rotation.reshape(-1).tolist(),
                    "orientation_error_rad": float(np.linalg.norm(orientation_error)),
                    "teacher_action_xyz": np.asarray(trace_state_action, float).tolist(),
                    "command_target_xyz_m": np.asarray(trace_target, float).tolist(),
                    "joint_positions_rad": q_now.tolist(),
                    "joint_velocities_rad_s": qd_now.tolist(),
                    "joint_accelerations_rad_s2": qdd_now.tolist(),
                    "joint_speed_max_rad_s": float(np.max(np.abs(qd_now))),
                    "joint_acceleration_max_rad_s2": float(np.max(np.abs(qdd_now))),
                }
                if trace_contact_points:
                    trace_row["joint_target_rad"] = np.asarray(arm_data["target"], float).tolist()
                    trace_row["joint_motor_controls"] = np.asarray(world.data.ctrl[arm_data["aids"]], float).tolist()
                physics_trace.append(trace_row)
                if contact_points is not None:
                    physics_trace[-1]["left_contact_points_xyz_m"] = contact_points["left"]
                    physics_trace[-1]["right_contact_points_xyz_m"] = contact_points["right"]

        physics_t0 = time.perf_counter() if profile_timing else 0.0
        sim.step(simulation_step_steps, after_step=capture_physics_tick
                 if (trace_physics or trace_grasp or track_inter_arm_separation or physics_frame) else None)
        if profile_timing:
            for a in active:
                state = states[a]
                if (not state["ready"] and not state["failed"] and
                        (tick + simulation_step_steps) % decision_intervals[a] == 0):
                    key = str(decision_phase[a])
                    speed = float(np.max(np.abs(sim.data.qvel[sim.arms[a]["vadr"]])))
                    target_counter = "phase_motion_s" if speed > .02 else "phase_wait_s"
                    state[target_counter][key] += decision_intervals[a] * sim.dt
        if profile_timing:
            elapsed = time.perf_counter() - physics_t0
            profiled = [a for a in active if not states[a]["failed"]]
            if profiled:
                for a in profiled:
                    states[a]["phase_physics_wall_s"][str(decision_phase[a])] += elapsed / len(profiled)
        faults = {aid: info["violation"] for aid, info in sim.safety_summary()["arms"].items()
                  if info["violation"]}
        if faults:
            for aid in active_arms:
                if states[aid]["ready"] or states[aid]["failed"]:
                    continue
                states[aid]["failed"] = True
                states[aid]["failure"] = faults.get(aid, "shared_world_safety_stop")
                manager.release_failed_assignment(ball_by_arm[aid], "safety", float(sim.data.time))
            for aid, fault in faults.items():
                events.append({"time_s": float(sim.data.time), "arm_id": aid,
                               "event": "safety_stop", "reason": fault,
                               "contacts": sim.last_collision_violations})
            break
        for arm_id in active:
            state = states[arm_id]
            if (tick + simulation_step_steps) % decision_intervals[arm_id] != 0:
                continue
            if state["failed"] or state["ready"]: continue
            phase = state["phase"]
            ball_id, color = ball_by_arm[arm_id], color_by_arm[arm_id]
            grip = sim.grip_position(arm_id); ball = sim.data.body(ball_id).xpos.copy()
            state["max_relative_ball_distance_m"] = max(
                state["max_relative_ball_distance_m"], float(np.linalg.norm(ball-grip)))
            fingers = _finger_contacts(sim, arm_id, ball_id)
            both = fingers == {sim.arms[arm_id]["prefix"]+"left_finger",
                               sim.arms[arm_id]["prefix"]+"right_finger"}
            if phase == 0:
                # S1 ends at the valid pre-grasp waypoint.  Physical
                # contact and the bilateral grasp confirmation remain S2.
                pregrasp = ball + np.array([0.0, 0.0, .09])
                if ("s1_arrival" not in state["phase_times"] and not fingers and
                        np.linalg.norm(grip - pregrasp) <= .015):
                    state["phase_times"]["s1_arrival"] = float(sim.data.time)
                    events.append({"time_s": float(sim.data.time), "arm_id": arm_id,
                                   "event": "s1_valid_grasp_waypoint_reached",
                                   "ball_id": ball_id, "grip_xyz": grip.tolist(),
                                   "ball_xyz": ball.tolist()})
                if fingers and manager.arms[arm_id].mode == dual.ArmMode.APPROACHING:
                    if state["grasp_timing"]["first_contact_control_s"] is None:
                        state["grasp_timing"]["first_contact_control_s"] = float(sim.data.time)
                    manager.transition(arm_id, dual.ArmMode.GRASPING)
                    events.append({"time_s": float(sim.data.time), "arm_id": arm_id,
                                   "event": "first_contact", "fingers": sorted(fingers)})
                if both and state["grasp_timing"]["bilateral_contact_start_s"] is None:
                    state["grasp_timing"]["bilateral_contact_start_s"] = float(sim.data.time)
                if not both:
                    state["grasp_timing"]["bilateral_contact_start_s"] = None
                state["contact_s"] = state["contact_s"] + decision_intervals[arm_id]*sim.dt if both else 0.
                if state["contact_s"] >= state.get("contact_required_s", .25):
                    old = state["phase"]; state["phase"] = 1
                    state["phase_times"]["grasp"] = float(sim.data.time)
                    state["grasp_timing"]["stable_grasp_s"] = float(sim.data.time)
                    manager.transition(arm_id, dual.ArmMode.LIFTING)
                    required_s = state.get("contact_required_s", .25)
                    _phase_event(events, arm_id, old, 1, sim,
                                 f"bilateral_contact_{required_s*1000:.0f}ms")
                    events[-1]["required_contact_s"] = required_s
            elif phase == 1:
                if state["grasp_timing"]["lift_command_start_s"] is None:
                    state["grasp_timing"]["lift_command_start_s"] = float(sim.data.time)
                    events.append({"time_s": float(sim.data.time), "arm_id": arm_id,
                                   "event": "lift_command_started"})
                if not both:
                    state["failed"] = True; state["failure"] = "lost_grasp_during_lift"
                    manager.release_failed_assignment(ball_id, "grasp_lost", float(sim.data.time))
                    events.append({"time_s": float(sim.data.time), "arm_id": arm_id,
                                   "event": "grasp_lost", "phase": phase,
                                   "ball_xyz": ball.tolist(), "grip_xyz": grip.tolist()})
                    continue
                stable = both and ball[2]-positions[arm_id][2] >= state.get("lift_required_m", .10) and np.linalg.norm(ball-grip) < .05
                if stable:
                    old = state["phase"]; state["phase"] = 2
                    state["phase_times"]["lift"] = float(sim.data.time)
                    state["carry_start"] = grip.copy()
                    manager.transition(arm_id, dual.ArmMode.CARRYING)
                    _phase_event(events, arm_id, old, 2, sim, "ball_lifted_10cm_with_bilateral_grasp")
            elif phase == 2:
                if not both:
                    state["failed"] = True; state["failure"] = "lost_grasp_during_carry"
                    manager.release_failed_assignment(ball_id, "grasp_lost", float(sim.data.time))
                    events.append({"time_s": float(sim.data.time), "arm_id": arm_id,
                                   "event": "grasp_lost", "phase": phase,
                                   "ball_xyz": ball.tolist(), "grip_xyz": grip.tolist()})
                    continue
                box = sim.data.site(BIN_SITE[arm_id][color]).xpos
                waypoint = box + np.array([0., 0., .12])
                if arm_id in slots:
                    waypoint += slots[arm_id]
                if both and np.linalg.norm(grip-waypoint) < .018:
                    old = state["phase"]; state["phase"] = 3
                    state["phase_times"]["carry"] = float(sim.data.time)
                    manager.transition(arm_id, dual.ArmMode.PLACING)
                    _phase_event(events, arm_id, old, 3, sim, "release_zone_reached_with_grasp")
            elif phase == 3:
                inside, on_floor, speed = _inside_target(sim, ball_id, arm_id, color)
                no_fingers = not _finger_contacts(sim, arm_id, ball_id)
                physically_released = (state["release_commanded"] and inside and
                                       on_floor and no_fingers)
                if state["release_commanded"] and inside and on_floor and no_fingers and speed < .025:
                    state["place_s"] += decision_intervals[arm_id] * sim.dt
                else:
                    state["place_s"] = 0.
                if (withdraw_during_settle and physically_released and
                        not state["early_withdraw_attempted"]):
                    state["early_withdraw_attempted"] = True
                    default_offset = retreat.get(arm_id, np.array([0., 0., .16]))
                    plan = (clearance_planner(sim, arm_id, ball_id, color, grip.copy(),
                                              default_offset.copy(), "early_withdraw")
                            if clearance_planner is not None else None)
                    if plan is not None:
                        clear_q, clear_ik, clear_path = plan["q"], plan["ik"], plan["path"]
                        clear_xyz = plan["xyz"]
                    else:
                        clear_xyz = grip + default_offset
                        clear_q, clear_ik = sim.inverse_kinematics(arm_id, clear_xyz)
                        clear_path = (sim.check_joint_path(
                            arm_id, clear_q, permitted_balls=set(), permitted_bins=set(),
                            permitted_surfaces=set()) if clear_ik["reachable"] else
                            {"safe": False, "reason": "clearance_waypoint_ik_unreachable",
                             "samples": 0, "collisions": []})
                    if clear_path["safe"]:
                        state["early_withdraw_q"] = clear_q.copy()
                        state["early_withdraw_started_s"] = float(sim.data.time)
                        state["return_clear_q"] = clear_q.copy()
                        sim.set_joint_target(arm_id, clear_q)
                        if plan is not None:
                            events.append({"time_s": float(sim.data.time), "arm_id": arm_id,
                                           "event": "adaptive_return_waypoint_selected",
                                           "stage": "early_withdraw", "ball_id": ball_id,
                                           "clearance_xyz": np.asarray(clear_xyz).tolist(),
                                           "fallback": plan["fallback"],
                                           "attempts": plan["attempts"]})
                        events.append({"time_s": float(sim.data.time), "arm_id": arm_id,
                                       "event": "early_withdraw_during_settle_started",
                                       "ball_id": ball_id, "clearance_xyz": clear_xyz.tolist(),
                                       "path_samples": clear_path["samples"]})
                    else:
                        events.append({"time_s": float(sim.data.time), "arm_id": arm_id,
                                       "event": "early_withdraw_during_settle_rejected",
                                       "ball_id": ball_id, "reason": clear_path["reason"],
                                       "collisions": clear_path["collisions"]})
                if state["place_s"] >= PLACEMENT_CONFIRM_S:
                    old = state["phase"]; state["phase"] = 4
                    state["phase_times"]["placed"] = float(sim.data.time)
                    manager.transition(arm_id, dual.ArmMode.RETURNING)
                    events.append({"time_s": float(sim.data.time), "arm_id": arm_id,
                                   "ball_id": ball_id, "event": "placement_confirmed",
                                   "color": color, "box_body": BIN_BODY[arm_id][color],
                                   "ball_xyz": ball.tolist(), "settled_s": state["place_s"]})
                    _phase_event(events, arm_id, old, 4, sim, "released_inside_correct_bin_stable_500ms")
                    state["command_xyz"] = grip.copy()
                    # First withdraw vertically from the bin, then return
                    # to HOME. A direct joint-space chord can cut through
                    # the box even when both endpoints are valid.
                    if state["return_clear_q"] is not None:
                        clear_q = state["return_clear_q"]
                        clear_ik = {"reachable": True, "reused_early_withdraw": True}
                        clear_path = {"safe": True, "reason": None, "samples": 0,
                                      "collisions": []}
                    else:
                        default_offset = retreat.get(arm_id, np.array([0., 0., .16]))
                        plan = (clearance_planner(sim, arm_id, ball_id, color, grip.copy(),
                                                  default_offset.copy(), "return")
                                if clearance_planner is not None else None)
                        if plan is not None:
                            clear_q, clear_ik, clear_path = plan["q"], plan["ik"], plan["path"]
                            events.append({"time_s": float(sim.data.time), "arm_id": arm_id,
                                           "event": "adaptive_return_waypoint_selected",
                                           "stage": "return", "ball_id": ball_id,
                                           "clearance_xyz": np.asarray(plan["xyz"]).tolist(),
                                           "fallback": plan["fallback"],
                                           "attempts": plan["attempts"]})
                        else:
                            clear_q, clear_ik = sim.inverse_kinematics(arm_id, grip + default_offset)
                            clear_path = (sim.check_joint_path(arm_id, clear_q)
                                          if clear_ik["reachable"] else {"safe": False,
                                          "reason": "clearance_waypoint_ik_unreachable"})
                    if not clear_path["safe"]:
                        state["failed"] = True; state["failure"] = "unsafe_return_clearance_path"
                        manager.release_failed_assignment(ball_id, "safety", float(sim.data.time))
                        events.append({"time_s": float(sim.data.time), "arm_id": arm_id,
                                       "event": "return_path_rejected", "stage": "vertical_clearance",
                                       "ik": clear_ik, "path": clear_path})
                    else:
                        state["return_clear_q"] = clear_q.copy()
                        state["return_stage"] = 0
                        sim.set_joint_target(arm_id, clear_q)
            elif phase == 4:
                qvel = float(np.max(np.abs(sim.data.qvel[sim.arms[arm_id]["vadr"]])))
                return_target = (state["return_clear_q"] if state["return_stage"] == 0
                                 else dual.HOME)
                qerr = float(np.max(np.abs(sim.joint_positions(arm_id)-return_target)))
                if qerr < .015 and qvel < .08 and state["return_stage"] == 0:
                    home_path = sim.check_joint_path(arm_id, dual.HOME)
                    if not home_path["safe"]:
                        state["failed"] = True; state["failure"] = "unsafe_return_home_path"
                        manager.release_failed_assignment(ball_id, "safety", float(sim.data.time))
                        events.append({"time_s": float(sim.data.time), "arm_id": arm_id,
                                       "event": "return_path_rejected", "stage": "home",
                                       "path": home_path})
                    else:
                        state["return_stage"] = 1
                        sim.set_joint_target(arm_id, dual.HOME)
                        events.append({"time_s": float(sim.data.time), "arm_id": arm_id,
                                       "event": "return_clearance_reached"})
                elif qerr < .015 and qvel < .08 and state["return_stage"] == 1:
                    state["ready"] = True; state["sorted"] = True
                    state["phase_times"]["ready"] = float(sim.data.time)
                    manager.mark_completed(ball_id, float(sim.data.time))
                    events.append({"time_s": float(sim.data.time), "arm_id": arm_id,
                                   "ball_id": ball_id, "event": "ready_again"})
        if frame_callback is not None:
            frame_callback(sim, states)
        if stop_after_phase is not None and all(
                states[a]["failed"] or states[a]["phase"] >= abs(stop_after_phase) or
                (stop_after_phase == -3 and states[a]["phase"] == 2 and
                 np.linalg.norm(sim.grip_position(a)-states[a]["carry_start"]) >= .10)
                for a in active_arms):
            for a in active_arms:
                if not states[a]["failed"]:
                    states[a]["ready"] = states[a]["sorted"] = True
                    states[a]["phase_times"]["ready"] = float(sim.data.time)
            break
        control_index += 1
    for arm_id, state in states.items():
        if not state["ready"] and not state["failed"]:
            state["failed"] = True; state["failure"] = "episode_timeout"
            manager.release_failed_assignment(ball_by_arm[arm_id], "timeout", float(sim.data.time))
    safety = sim.safety_summary()
    arms_result = {}
    for arm_id, state in states.items():
        p_start, p_grasp, p_lift = state["phase_times"].get("start", 0.), state["phase_times"].get("grasp"), state["phase_times"].get("lift")
        p_carry, p_place, p_ready = (state["phase_times"].get(k) for k in ("carry", "placed", "ready"))
        arms_result[arm_id] = {"ball_id": ball_by_arm[arm_id], "color": color_by_arm[arm_id],
            "success": (None if not state["active"] else bool(state["sorted"] and state["ready"])),
            "not_run": not state["active"], "failure": state["failure"],
            "residual_ticks": state["residual_ticks"],
            "residual_magnitude": state["residual_magnitude"],
            "residual_rejections": state["residual_rejections"],
            "s1_tuning": state["s1_tuning"],
            "s1_dynamic_pace": state["s1_dynamic_pace"],
            "grasp_close_distance_m": state["grasp_close_distance_m"],
            "grasp_close_on_bilateral_contact": state["grasp_close_on_bilateral_contact"],
            "vertical_lift_ik": state["vertical_lift_ik"],
            "grasp_timing": state["grasp_timing"],
            "position_start_xyz": positions[arm_id].tolist(),
            "phase_times_s": {"s1_approach": (None if state["phase_times"].get("s1_arrival") is None
                                                 else state["phase_times"]["s1_arrival"]-p_start),
                "s2_grasp": (None if p_grasp is None else p_grasp-
                             state["phase_times"].get("s1_arrival", p_start)),
                "grasp": None if p_grasp is None else p_grasp-p_start,
                "lift": None if p_lift is None or p_grasp is None else p_lift-p_grasp,
                "carry": None if p_carry is None or p_lift is None else p_carry-p_lift,
                "place_and_settle": None if p_place is None or p_carry is None else p_place-p_carry,
                "return_ready": None if p_ready is None or p_place is None else p_ready-p_place,
                "cycle": None if p_ready is None else p_ready-p_start},
            "phase_motion_s": state["phase_motion_s"] if profile_timing else None,
            "phase_wait_s": state["phase_wait_s"] if profile_timing else None,
            "phase_planning_wall_s": state["phase_planning_wall_s"] if profile_timing else None,
            "phase_physics_wall_s": state["phase_physics_wall_s"] if profile_timing else None,
            "phase_pace_scales": state["phase_pace_scales"],
            "first_command_latency_wall_s": state["first_command_latency_wall_s"],
        "withdraw_during_settle": bool(withdraw_during_settle),
        "early_withdraw_started_s": state["early_withdraw_started_s"],
            "relative_ball_distance_peak_m": state["max_relative_ball_distance_m"],
            "placement_confirmed": p_place is not None,
            "safety": safety["arms"][arm_id]}
    completed_times = [v["phase_times_s"]["cycle"] for v in arms_result.values()
                       if v["phase_times_s"]["cycle"] is not None]
    success = all(arms_result[a]["success"] for a in active_arms)
    end_time = float(sim.data.time-start_sim)
    trace_path = None
    if (trace_physics or trace_grasp) and physics_trace:
        output_dir = Path(result_dir) if result_dir is not None else OUT
        suffix = "grasp" if trace_grasp and not trace_physics else "physics"
        trace_path = output_dir / "traces" / f"pair_{int(seed)}_{suffix}_1khz.csv"
        _write_rows(trace_path, physics_trace)
    if report_ball_outcomes:
        for aid in active_arms:
            bid = ball_by_arm[aid]
            locations = []
            for owner in sim.arms:
                for color in COLORS:
                    inside, floor, speed = _inside_target(sim, bid, owner, color)
                    if inside and floor and speed < .025:
                        locations.append((owner, color))
            arms_result[aid]["settled_locations"] = locations
    return {"seed": int(seed), "colors": color_by_arm, "parallel": bool(parallel),
            "controller_frame": controller_frame,
            "active_arms": list(active_arms),
            "success": success, "sorted_count": sum(v["placement_confirmed"] for v in arms_result.values()),
            "ready_count": sum(bool(arms_result[a]["success"]) for a in active_arms),
            "sim_duration_s": end_time,
            "throughput_balls_per_sim_min": 120./end_time if success and end_time > 0 else 0.,
            "wall_s": time.perf_counter()-wall0, "cpu_s": time.process_time()-cpu0,
            "inter_arm_separation": (separation_stats if track_inter_arm_separation else None),
            "arms": arms_result, "events": events, "manager_log": manager.assignment_log,
            "physics_trace_path": str(trace_path.relative_to(ROOT)) if trace_path else None,
            "safety_events": [v for v in safety["arms"].values() if v["violation"]],
            "collision_events": sim.last_collision_violations,
            "predicted_path_stop": safety_stop, "max_joint_speed_rad_s": max(
                v["max_measured_speed_rad_s"] for v in safety["arms"].values()),
            "max_joint_accel_20ms_rad_s2": max(
                v["max_measured_acceleration_20ms_rad_s2"] for v in safety["arms"].values()),
            "safety_limits": {"qvel_rad_s": dual.QVEL_LIMIT, "accel20_rad_s2": dual.ACCEL_LIMIT}}


def _write_rows(path: Path, rows: list[dict]) -> None:
    if not rows: return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
                             for k, v in row.items()})


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    scene = build_pair_scene()
    smoke = run_pair_episode(42430001, ("blue", "blue"), parallel=True, scene=scene)
    (OUT / "pilot_smoke.json").write_text(json.dumps(smoke, indent=2, ensure_ascii=False,
        default=lambda value: value.item() if isinstance(value, np.generic) else str(value)), encoding="utf-8")
    print(json.dumps({"scene": str(scene.relative_to(ROOT)), "success": smoke["success"],
                      "sorted_count": smoke["sorted_count"], "duration_s": smoke["sim_duration_s"],
                      "arms": {k: {"success": v["success"], "failure": v["failure"]}
                               for k, v in smoke["arms"].items()},
                      "safety_events": smoke["safety_events"],
                      "collision_events": smoke["collision_events"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

