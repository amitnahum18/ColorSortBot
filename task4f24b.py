"""Task 4F.24B/C: isolated dual-Panda prototype and deterministic task manager.

The frozen 4F.21 scene is an input only. This module builds a new namespaced
two-arm scene and exposes independent arm controllers over one shared MjData.
It does not train or change any earlier controller/checkpoint.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
import copy
import json
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

import colorsortbot

ROOT = Path(__file__).resolve().parent
BASE_SCENE = ROOT / "results/task3/4f21/scene_4f21_staged.xml"
OUT = ROOT / "results/task3/4f24"
DUAL_SCENE = OUT / "scene_4f24_dual.xml"
HOME = colorsortbot.HOME.copy()
QVEL_LIMIT = 2.20
ACCEL_LIMIT = 45.0
# Keep reference commands slightly inside the monitored physical limits.
QVEL_REFERENCE_LIMIT = 2.15
ACCEL_REFERENCE_LIMIT = 42.75


def _rename_robot_subtree(root_body: ET.Element, prefix: str) -> None:
    """Namespace MuJoCo object names while preserving shared mesh/material refs."""
    named_tags = {"body", "joint", "freejoint", "geom", "site", "camera", "light"}
    for node in root_body.iter():
        if node.tag in named_tags and node.get("name"):
            node.set("name", prefix + node.get("name"))


def _make_box(parent: ET.Element, name: str, pos: tuple[float, float, float],
              color: str, rgba: str, site_name: str | None = None) -> None:
    box = ET.SubElement(parent, "body", name=name, pos=" ".join(map(str, pos)), mocap="true")
    ET.SubElement(box, "site", name=site_name or f"{name}_target", pos="0 0 .046", size=".006",
                  rgba="0 0 0 0", group="4")
    ET.SubElement(box, "geom", name=f"{name}_floor", type="box", pos="0 0 .012",
                  size=".088 .088 .012", rgba=rgba, friction=".8 .005 .0001")
    for suffix, xyz, size in [
        ("wall_xn", "-.082 0 .057", ".006 .088 .045"),
        ("wall_xp", ".082 0 .057", ".006 .088 .045"),
        ("wall_yn", "0 -.082 .057", ".076 .006 .045"),
        ("wall_yp", "0 .082 .057", ".076 .006 .045"),
    ]:
        ET.SubElement(box, "geom", name=f"{name}_{suffix}", type="box", pos=xyz,
                      size=size, rgba=rgba, friction=".8 .005 .0001")


def build_dual_scene(path: Path = DUAL_SCENE) -> Path:
    """Create a new scene by duplicating the Panda articulation and controls."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tree = ET.parse(BASE_SCENE)
    root = tree.getroot()
    root.set("model", "ColorSortBot_Task4F24_Dual")
    world = root.find("worldbody")
    source = world.find("body[@name='link0']")
    if source is None:
        raise RuntimeError("source scene has no Panda link0")

    # The secondary base is on the far side of the table and faces inward.
    second = copy.deepcopy(source)
    _rename_robot_subtree(second, "arm_b__")
    second.set("pos", ".98 .34 .08")
    # MuJoCo quaternion order is w,x,y,z; this is a 180-degree yaw.
    second.set("quat", "0 0 0 1")
    world.append(second)

    # The 4F.21 staged scene has five balls spread beyond the shared belt and
    # one overlaps Panda's base. This new multi-arm test layout keeps the same
    # ball physics but places all five on the supported belt segment.
    staged_x = (.34, .48, .62, .76, .90)
    for idx, x in enumerate(staged_x):
        body = world.find(f"body[@name='ball_{idx}']")
        if body is not None:
            body.set("pos", f"{x} -.08 .122")

    # Duplicate gripper tendon, finger equality, and seven joint + gripper actuators.
    tendon = root.find("tendon")
    split = tendon.find("fixed[@name='split']")
    split_b = copy.deepcopy(split)
    split_b.set("name", "arm_b__split")
    for joint in split_b.findall("joint"):
        joint.set("joint", "arm_b__" + joint.get("joint"))
    tendon.append(split_b)
    eq = root.find("equality")
    finger_eq = eq.find("joint[@joint1='finger_joint1']")
    eq_b = copy.deepcopy(finger_eq)
    eq_b.set("joint1", "arm_b__finger_joint1")
    eq_b.set("joint2", "arm_b__finger_joint2")
    eq.append(eq_b)
    actuators = root.find("actuator")
    for actuator in list(actuators):
        if actuator.tag != "general" or actuator.get("name") == "conveyor_drive":
            continue
        cloned = copy.deepcopy(actuator)
        cloned.set("name", "arm_b__" + actuator.get("name"))
        if cloned.get("joint"):
            cloned.set("joint", "arm_b__" + cloned.get("joint"))
        if cloned.get("tendon"):
            cloned.set("tendon", "arm_b__" + cloned.get("tendon"))
        actuators.append(cloned)

    contact = root.find("contact")
    ET.SubElement(contact, "exclude", body1="arm_b__link0", body2="arm_b__link1")
    # Two independently addressable bin sets; shared conveyor and balls remain.
    _make_box(world, "arm_b_target_box", (.40, .48, .08), "blue", ".04 .18 .85 1",
              "arm_b_blue_box_target")
    _make_box(world, "arm_b_target_box_green", (.62, .48, .08), "green", ".05 .65 .12 1",
              "arm_b_green_box_target")
    _make_box(world, "arm_b_target_box_red", (.40, .68, .08), "red", ".85 .08 .06 1",
              "arm_b_red_box_target")

    # Keep asset paths valid from results/task3/4f24/.
    root.find("compiler").set("meshdir", "../../../vendor/franka_emika_panda/assets")
    ET.indent(tree, space="  ")
    tree.write(path, encoding="utf-8", xml_declaration=True)
    return path


class ArmMode(str, Enum):
    IDLE = "IDLE"
    TRACKING = "TRACKING"
    APPROACHING = "APPROACHING"
    GRASPING = "GRASPING"
    LIFTING = "LIFTING"
    CARRYING = "CARRYING"
    PLACING = "PLACING"
    RETURNING = "RETURNING"
    ERROR = "ERROR"


@dataclass
class BallTrack:
    ball_id: str
    color: str
    position: np.ndarray
    velocity: np.ndarray
    target_bin: str
    time_to_exit_s: float
    status: str = "WAITING"
    arm_id: str | None = None


@dataclass
class ArmRecord:
    arm_id: str
    mode: ArmMode = ArmMode.IDLE
    available: bool = True
    ball_id: str | None = None
    estimated_finish_s: float = 0.0
    workspace: tuple[np.ndarray, np.ndarray] = field(default_factory=lambda: (
        np.array([-.2, -.7, .10]), np.array([1.2, .8, 1.2])))


class TaskManager:
    """Deterministic, one-owner-per-ball dispatcher; policy can be swapped later."""
    def __init__(self, arms: list[ArmRecord]):
        self.arms = {a.arm_id: a for a in arms}
        self.balls: dict[str, BallTrack] = {}
        self.assignment_log: list[dict] = []
        self.allowed_transitions = {
            ArmMode.IDLE: {ArmMode.TRACKING, ArmMode.ERROR},
            ArmMode.TRACKING: {ArmMode.APPROACHING, ArmMode.IDLE, ArmMode.ERROR},
            ArmMode.APPROACHING: {ArmMode.GRASPING, ArmMode.IDLE, ArmMode.ERROR},
            ArmMode.GRASPING: {ArmMode.LIFTING, ArmMode.IDLE, ArmMode.ERROR},
            ArmMode.LIFTING: {ArmMode.CARRYING, ArmMode.ERROR},
            ArmMode.CARRYING: {ArmMode.PLACING, ArmMode.ERROR},
            ArmMode.PLACING: {ArmMode.RETURNING, ArmMode.ERROR},
            ArmMode.RETURNING: {ArmMode.IDLE, ArmMode.ERROR},
            ArmMode.ERROR: {ArmMode.IDLE},
        }

    def transition(self, arm_id: str, mode: ArmMode) -> None:
        arm = self.arms[arm_id]
        mode = ArmMode(mode)
        if mode not in self.allowed_transitions[arm.mode]:
            raise RuntimeError(f"invalid arm transition {arm.mode.value}->{mode.value}")
        if mode in (ArmMode.APPROACHING, ArmMode.GRASPING, ArmMode.LIFTING,
                    ArmMode.CARRYING, ArmMode.PLACING, ArmMode.RETURNING) and arm.ball_id is None:
            raise RuntimeError(f"{arm_id} cannot enter {mode.value} without an owned ball")
        arm.mode = mode
        if mode == ArmMode.IDLE:
            arm.available = True
        elif mode != ArmMode.TRACKING:
            arm.available = False

    def upsert_ball(self, ball: BallTrack) -> None:
        self.balls[ball.ball_id] = ball

    def assign(self, ball_id: str, now_s: float, reach_time: dict[str, float],
               completion_time: dict[str, float], bin_access: dict[str, set[str]]) -> str | None:
        ball = self.balls[ball_id]
        if ball.status != "WAITING" or ball.arm_id is not None:
            return ball.arm_id
        options = []
        for arm_id, arm in self.arms.items():
            if not arm.available or arm.mode not in (ArmMode.IDLE, ArmMode.TRACKING):
                continue
            low, high = arm.workspace
            if np.any(ball.position < low) or np.any(ball.position > high):
                continue
            if ball.target_bin not in bin_access.get(arm_id, set()):
                continue
            reach = float(reach_time.get(arm_id, float("inf")))
            finish = float(completion_time.get(arm_id, float("inf")))
            # Hard deadline feasibility, then earliest completion, then stable arm ID.
            if reach <= ball.time_to_exit_s and finish < float("inf"):
                options.append((finish, reach, arm_id))
        if not options:
            self.assignment_log.append({"time_s": now_s, "ball_id": ball_id,
                                        "result": "NO_SAFE_FEASIBLE_ARM"})
            return None
        _, reach, arm_id = min(options)
        ball.arm_id, ball.status = arm_id, "ASSIGNED"
        arm = self.arms[arm_id]
        arm.ball_id, arm.available, arm.mode = ball_id, False, ArmMode.TRACKING
        self.assignment_log.append({"time_s": now_s, "ball_id": ball_id,
                                    "arm_id": arm_id, "reach_time_s": reach,
                                    "result": "ASSIGNED"})
        return arm_id

    def release_failed_assignment(self, ball_id: str, reason: str, now_s: float) -> None:
        ball = self.balls[ball_id]
        arm_id = ball.arm_id
        if arm_id is not None:
            arm = self.arms[arm_id]
            arm.ball_id = None
            arm.available = True
            arm.mode = ArmMode.ERROR if reason == "safety" else ArmMode.IDLE
            ball.arm_id = None
        ball.status = "WAITING"
        self.assignment_log.append({"time_s": now_s, "ball_id": ball_id,
                                    "former_arm_id": arm_id, "result": "RELEASED",
                                    "reason": reason})

    def mark_completed(self, ball_id: str, now_s: float) -> None:
        ball = self.balls[ball_id]
        arm_id = ball.arm_id
        if ball.status != "ASSIGNED" or arm_id is None:
            raise RuntimeError("cannot complete an unassigned ball")
        ball.status = "SORTED"
        ball.arm_id = None
        arm = self.arms[arm_id]
        arm.ball_id = None
        arm.mode = ArmMode.IDLE
        arm.available = True
        self.assignment_log.append({"time_s": now_s, "ball_id": ball_id,
                                    "arm_id": arm_id, "result": "COMPLETED"})


def default_task_manager() -> TaskManager:
    """Initial non-overlapping conveyor assignment zones and dedicated bin sets."""
    arm_a = ArmRecord("arm_a", workspace=(np.array([.14, -.24, .08]),
                                           np.array([.54, .10, .40])))
    arm_b = ArmRecord("arm_b", workspace=(np.array([.60, -.24, .08]),
                                           np.array([1.04, .10, .40])))
    return TaskManager([arm_a, arm_b])


class JointReferenceGovernor:
    """Independent per-arm q-reference limiter, based on the 4F.23B governor."""
    def __init__(self, q: np.ndarray, qd: np.ndarray, limits: np.ndarray, dt: float):
        self.q = q.copy(); self.qd = qd.copy(); self.limits = limits.copy(); self.dt = dt
        self.interventions = 0
        self.max_qvel = float(np.max(np.abs(qd)))
        self.max_accel = 0.0
        self.violation: str | None = None

    def filter(self, request: np.ndarray) -> np.ndarray:
        request = np.clip(request, self.limits[:, 0], self.limits[:, 1])
        err = request - self.q
        stop_d = self.qd * self.qd / (2 * ACCEL_REFERENCE_LIMIT) + np.abs(self.qd) * self.dt
        braking = ((err * self.qd > 0) & (np.abs(err) <= stop_d)) | (
            (np.abs(err) <= 1e-12) & (np.abs(self.qd) > 1e-12))
        acc = np.where(braking, -np.sign(self.qd) * ACCEL_REFERENCE_LIMIT,
                       np.sign(err) * ACCEL_REFERENCE_LIMIT)
        qd = np.clip(self.qd + acc * self.dt,
                     -QVEL_REFERENCE_LIMIT, QVEL_REFERENCE_LIMIT)
        qnext = np.clip(self.q + qd * self.dt, self.limits[:, 0], self.limits[:, 1])
        self.interventions += int(np.linalg.norm(request - qnext) > 1e-10)
        self.max_qvel = max(self.max_qvel, float(np.max(np.abs(qd))))
        self.max_accel = max(self.max_accel, float(np.max(np.abs(qd - self.qd) / self.dt)))
        if self.max_qvel > QVEL_LIMIT + 1e-9:
            self.violation = "joint_velocity_reference_limit"
        if self.max_accel > ACCEL_LIMIT + 1e-6:
            self.violation = "joint_acceleration_reference_limit"
        self.q, self.qd = qnext, qd
        return qnext


class DualArmSimulation:
    """Two separately controlled Pandas sharing a single MuJoCo physics world."""
    def __init__(self, scene: Path = DUAL_SCENE):
        self.model = mujoco.MjModel.from_xml_path(str(scene))
        self.data = mujoco.MjData(self.model)
        self.dt = float(self.model.opt.timestep)
        self.arms: dict[str, dict] = {}
        for arm_id, prefix in (("arm_a", ""), ("arm_b", "arm_b__")):
            joint_names = [prefix + f"joint{i}" for i in range(1, 8)]
            actuator_names = [prefix + f"actuator{i}" for i in range(1, 8)]
            qadr = np.array([self.model.joint(n).qposadr[0] for n in joint_names])
            vadr = np.array([self.model.joint(n).dofadr[0] for n in joint_names])
            limits = np.array([self.model.joint(n).range.copy() for n in joint_names])
            aids = np.array([self.model.actuator(n).id for n in actuator_names])
            grip_id = self.model.site(prefix + "grip").id
            self.arms[arm_id] = {"prefix": prefix, "qadr": qadr, "vadr": vadr,
                                 "limits": limits, "aids": aids, "grip_id": grip_id,
                                 "orientation": None}
        # Mirrored base placement: these paired yaw targets preserve the
        # shared HOME joint posture while orienting each gripper into its zone.
        self.arms["arm_a"]["orientation"] = (
            Rotation.from_euler("z", -90, degrees=True).as_matrix() @ colorsortbot.ORIENTATION)
        self.arms["arm_b"]["orientation"] = (
            Rotation.from_euler("z", 90, degrees=True).as_matrix() @ colorsortbot.ORIENTATION)
        mujoco.mj_resetData(self.model, self.data)
        for arm in self.arms.values():
            self.data.qpos[arm["qadr"]] = HOME
            prefix = arm["prefix"]
            self.data.joint(prefix + "finger_joint1").qpos[0] = .04
            self.data.joint(prefix + "finger_joint2").qpos[0] = .04
        mujoco.mj_forward(self.model, self.data)
        for arm in self.arms.values():
            arm["governor"] = JointReferenceGovernor(
                self.data.qpos[arm["qadr"]], self.data.qvel[arm["vadr"]],
                arm["limits"], self.dt)
            arm["target"] = self.data.qpos[arm["qadr"]].copy()
            arm["gripper_actuator"] = self.model.actuator(arm["prefix"] + "actuator8").id
            arm["qvel_block"] = []
            arm["previous_mean_qvel"] = None
            arm["max_measured_qvel"] = 0.0
            arm["max_measured_accel"] = 0.0
            arm["violation"] = None
            arm["gripper_command"] = 255.0
            self.data.ctrl[arm["gripper_actuator"]] = 255.0
        self.robot_body_ids = {}
        self.last_collision_violations = []
        self.permitted_balls: dict[str, set[str]] = {k: set() for k in self.arms}
        self.permitted_bins: dict[str, set[str]] = {k: set() for k in self.arms}
        self.permitted_surfaces: dict[str, set[str]] = {k: set() for k in self.arms}
        for arm_id, arm in self.arms.items():
            prefix = arm["prefix"]
            ids = set()
            for body_id in range(self.model.nbody):
                name = self.model.body(body_id).name or ""
                belongs = name.startswith(prefix) if prefix else not name.startswith("arm_b__")
                if not belongs:
                    continue
                bare = name[len(prefix):] if prefix and name.startswith(prefix) else name
                if bare == "link0" or bare.startswith("link") or bare in ("hand", "left_finger", "right_finger"):
                    ids.add(body_id)
            self.robot_body_ids[arm_id] = ids
        self._geom_bodies = tuple(int(b) for b in self.model.geom_bodyid)
        self._body_labels = tuple(self.model.body(i).name for i in range(self.model.nbody))
        self._geom_labels = tuple(self.model.geom(i).name for i in range(self.model.ngeom))
        self._body_owners = {i: aid for aid, ids in self.robot_body_ids.items() for i in ids}
        self._base_bodies = {aid: self.model.body(arm["prefix"]+"link0").id
                             for aid, arm in self.arms.items()}
        self._finger_bodies = {aid: {self.model.body(arm["prefix"]+name).id
                                    for name in ("left_finger","right_finger")}
                               for aid, arm in self.arms.items()}

    def grip_position(self, arm_id: str) -> np.ndarray:
        return self.data.site(self.arms[arm_id]["grip_id"]).xpos.copy()

    def joint_positions(self, arm_id: str) -> np.ndarray:
        arm = self.arms[arm_id]
        return self.data.qpos[arm["qadr"]].copy()

    def inverse_kinematics(self, arm_id: str, target: np.ndarray, max_iter: int = 180,
                           seed_q: np.ndarray | None = None,
                           rotation_weight: float = .3,
                           position_tolerance_m: float = .003,
                           orientation: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
        arm = self.arms[arm_id]
        scratch = mujoco.MjData(self.model)
        scratch.qpos[:] = self.data.qpos
        scratch.qvel[:] = self.data.qvel
        scratch.mocap_pos[:] = self.data.mocap_pos
        scratch.mocap_quat[:] = self.data.mocap_quat
        scratch.time = self.data.time
        q = (scratch.qpos[arm["qadr"]].copy() if seed_q is None
             else np.asarray(seed_q, dtype=float).copy())
        if q.shape != (7,) or not np.isfinite(q).all():
            raise ValueError("IK seed_q must be a finite 7-vector")
        limits = arm["limits"]
        jp = np.zeros((3, self.model.nv)); jr = np.zeros_like(jp)
        ori = arm["orientation"] if arm["orientation"] is not None else colorsortbot.ORIENTATION
        if orientation is not None:
            ori = orientation
        error_norm = float("inf")
        for _ in range(max_iter):
            scratch.qpos[arm["qadr"]] = q
            mujoco.mj_forward(self.model, scratch)
            p = scratch.site(arm["grip_id"]).xpos.copy()
            mat = scratch.site(arm["grip_id"]).xmat.reshape(3, 3)
            ep = target - p
            er = Rotation.from_matrix(ori @ mat.T).as_rotvec() * rotation_weight
            e = np.r_[ep, er]
            error_norm = float(np.linalg.norm(e))
            if np.linalg.norm(ep) < float(position_tolerance_m) and np.linalg.norm(er) < .04:
                break
            mujoco.mj_jacSite(self.model, scratch, jp, jr, arm["grip_id"])
            jac = np.vstack((jp[:, arm["vadr"]], rotation_weight * jr[:, arm["vadr"]]))
            dq = jac.T @ np.linalg.solve(jac @ jac.T + np.eye(6) * .025**2, e)
            q = np.clip(q + dq, limits[:, 0] + 1e-5, limits[:, 1] - 1e-5)
        scratch.qpos[arm["qadr"]] = q
        mujoco.mj_forward(self.model, scratch)
        final_error = float(np.linalg.norm(target - scratch.site(arm["grip_id"]).xpos))
        final_orientation_error = float(Rotation.from_matrix(
            ori @ scratch.site(arm["grip_id"]).xmat.reshape(3, 3).T).magnitude())
        reachable = final_error < .006 and np.all(q >= limits[:, 0]) and np.all(q <= limits[:, 1])
        return q, {"reachable": bool(reachable), "position_error_m": final_error,
                   "orientation_error_rad": final_orientation_error,
                   "iterations": _ + 1, "joint_limits_ok": bool(np.all(q >= limits[:, 0]) and np.all(q <= limits[:, 1]))}

    def inverse_kinematics_recovery(self, arm_id: str, target: np.ndarray,
                                    seed_q: np.ndarray | None = None,
                                    baseline: dict | None = None) -> tuple[np.ndarray, dict]:
        """Retry a failed pose with deterministic seeds along the Jacobian nullspace.

        The nominal solver and its 6 mm acceptance threshold remain unchanged.
        Recovery is only called after nominal IK failed. It reuses the last valid
        joint reference when available, then tests bounded ±nullspace offsets;
        all candidates still pass the same joint-limit and pose tolerances.
        """
        import time
        start = time.perf_counter()
        arm = self.arms[arm_id]
        q_now = self.data.qpos[arm["qadr"]].copy()
        base_result = baseline
        if base_result is None:
            _, base_result = self.inverse_kinematics(arm_id, target)
        if base_result.get("reachable", False):
            q, info = self.inverse_kinematics(arm_id, target)
            info.update({"recovery_used": False, "recovery_attempts": 0,
                         "recovery_wall_s": time.perf_counter() - start})
            return q, info

        scratch = mujoco.MjData(self.model)
        scratch.qpos[:] = self.data.qpos
        scratch.qvel[:] = self.data.qvel
        scratch.mocap_pos[:] = self.data.mocap_pos
        scratch.mocap_quat[:] = self.data.mocap_quat
        mujoco.mj_forward(self.model, scratch)
        jp = np.zeros((3, self.model.nv)); jr = np.zeros_like(jp)
        mujoco.mj_jacSite(self.model, scratch, jp, jr, arm["grip_id"])
        jac = np.vstack((jp[:, arm["vadr"]], .3 * jr[:, arm["vadr"]]))
        _, _, vh = np.linalg.svd(jac, full_matrices=True)
        null_direction = vh[-1].copy()
        limits = arm["limits"]
        seeds: list[tuple[str, np.ndarray]] = []
        if seed_q is not None:
            warm = np.asarray(seed_q, dtype=float)
            if warm.shape == (7,) and np.isfinite(warm).all():
                seeds.append(("last_joint_reference", np.clip(warm,
                    limits[:, 0] + 1e-5, limits[:, 1] - 1e-5)))
        # Symmetric fixed offsets are a general redundancy search, not tuned to
        # an arm, color, seed, or workspace coordinate.
        for alpha in (-.4, .4, -.7, .7, -1.0, 1.0):
            seed = np.clip(q_now + alpha * null_direction,
                           limits[:, 0] + 1e-5, limits[:, 1] - 1e-5)
            seeds.append((f"jacobian_nullspace_{alpha:+.1f}", seed))

        attempts = 0
        for label, seed in seeds:
            attempts += 1
            q, info = self.inverse_kinematics(arm_id, target, max_iter=60,
                                               seed_q=seed, rotation_weight=.3)
            # Keep fallback orientation within the same tolerance used by the
            # nominal solver's convergence condition.
            orientation_ok = info["orientation_error_rad"] < (.04 / .3)
            if (info["position_error_m"] < .006 and info["joint_limits_ok"]
                    and orientation_ok):
                info.update({"recovery_used": True, "recovery_method": label,
                             "recovery_attempts": attempts,
                             "recovery_wall_s": time.perf_counter() - start,
                             "recovery_position_error_m": info["position_error_m"]})
                return q, info
        failed = dict(base_result)
        failed.update({"reachable": False, "recovery_used": True,
                       "recovery_method": None, "recovery_attempts": attempts,
                       "recovery_wall_s": time.perf_counter() - start})
        return q_now, failed

    def set_joint_target(self, arm_id: str, target: np.ndarray) -> None:
        self.arms[arm_id]["target"] = np.asarray(target, float).copy()

    def set_gripper(self, arm_id: str, closed: bool) -> None:
        """Set that arm's official Panda gripper actuator (0 close, 255 open)."""
        arm = self.arms[arm_id]
        arm["gripper_command"] = 0.0 if closed else 255.0

    def permit_object_contact(self, arm_id: str, ball_id: str | None = None,
                              bin_body: str | None = None,
                              surface_body: str | None = None) -> None:
        self.permitted_balls[arm_id] = {ball_id} if ball_id else set()
        self.permitted_bins[arm_id] = {bin_body} if bin_body else set()
        self.permitted_surfaces[arm_id] = {surface_body} if surface_body else set()

    def _robot_contact_violations(self, data: mujoco.MjData,
                                  permitted_balls: dict[str, set[str]] | None = None,
                                  permitted_bins: dict[str, set[str]] | None = None,
                                  permitted_surfaces: dict[str, set[str]] | None = None) -> list[dict]:
        permitted_balls = permitted_balls or {}
        permitted_bins = permitted_bins or {}
        permitted_surfaces = permitted_surfaces or {}
        found = []
        for i in range(data.ncon):
            contact = data.contact[i]
            g1, g2 = int(contact.geom1), int(contact.geom2)
            b1, b2 = self._geom_bodies[g1], self._geom_bodies[g2]
            arm1, arm2 = self._body_owners.get(b1), self._body_owners.get(b2)
            if arm1 is None and arm2 is None:
                continue
            if (arm1 is None) != (arm2 is None):
                arm, robot, other_body, other_geom = (
                    (arm1, b1, b2, g2) if arm1 is not None else (arm2, b2, b1, g1))
                if robot == self._base_bodies[arm] and self._geom_labels[other_geom] == "worktable":
                    continue
                if robot in self._finger_bodies[arm]:
                    name = self._body_labels[other_body] or ""
                    if (name in permitted_balls.get(arm, ()) or name in permitted_bins.get(arm, ()) or
                            name in permitted_surfaces.get(arm, ())):
                        continue
            found.append({"geom1": self._geom_labels[g1], "geom2": self._geom_labels[g2],
                          "body1": self._body_labels[b1], "body2": self._body_labels[b2],
                          "dist_m": float(contact.dist),
                          "arms": sorted({arm for arm in (arm1,arm2) if arm is not None})})
        return found

    def check_joint_path(self, arm_id: str, target: np.ndarray,
                         max_joint_increment_rad: float = .04,
                         permitted_balls: set[str] | None = None,
                         permitted_bins: set[str] | None = None,
                         permitted_surfaces: set[str] | None = None) -> dict:
        """Sample a joint-space segment and reject any sampled robot collision.

        This is a conservative prototype check, not a continuous swept-volume proof.
        The other arm and all free bodies are held at their current physics state.
        """
        arm = self.arms[arm_id]
        start = self.data.qpos[arm["qadr"]].copy()
        target = np.asarray(target, float)
        if target.shape != (7,) or np.any(target < arm["limits"][:, 0]) or np.any(target > arm["limits"][:, 1]):
            return {"safe": False, "reason": "joint_limit_or_shape", "samples": 0, "collisions": []}
        n = max(1, int(np.ceil(np.max(np.abs(target - start)) / max_joint_increment_rad)))
        scratch = mujoco.MjData(self.model)
        scratch.qpos[:] = self.data.qpos
        scratch.qvel[:] = self.data.qvel
        scratch.mocap_pos[:] = self.data.mocap_pos
        scratch.mocap_quat[:] = self.data.mocap_quat
        collisions = []
        allowed_balls = dict(self.permitted_balls)
        allowed_bins = dict(self.permitted_bins)
        allowed_surfaces = dict(self.permitted_surfaces)
        if permitted_balls is not None:
            allowed_balls[arm_id] = permitted_balls
        if permitted_bins is not None:
            allowed_bins[arm_id] = permitted_bins
        if permitted_surfaces is not None:
            allowed_surfaces[arm_id] = permitted_surfaces
        for k in range(1, n + 1):
            scratch.qpos[arm["qadr"]] = start + (target - start) * (k / n)
            mujoco.mj_forward(self.model, scratch)
            collisions.extend(self._robot_contact_violations(
                scratch, allowed_balls, allowed_bins, allowed_surfaces))
            if collisions:
                return {"safe": False, "reason": "sampled_robot_contact", "samples": k,
                        "collisions": collisions[:20]}
        return {"safe": True, "reason": None, "samples": n, "collisions": []}

    def check_joint_paths(self, targets: dict[str, np.ndarray],
                          max_joint_increment_rad: float = .04,
                          permitted_balls: dict[str, set[str]] | None = None,
                          permitted_bins: dict[str, set[str]] | None = None,
                          permitted_surfaces: dict[str, set[str]] | None = None) -> dict:
        """Check synchronized joint-space paths for both arms in one shared world."""
        starts = {k: self.data.qpos[self.arms[k]["qadr"]].copy() for k in targets}
        goals = {k: np.asarray(v, float) for k, v in targets.items()}
        for arm_id, goal in goals.items():
            limits = self.arms[arm_id]["limits"]
            if goal.shape != (7,) or np.any(goal < limits[:, 0]) or np.any(goal > limits[:, 1]):
                return {"safe": False, "reason": f"{arm_id}_joint_limit_or_shape", "samples": 0,
                        "collisions": []}
        n = max(1, max(int(np.ceil(np.max(np.abs(goals[k] - starts[k])) /
                                  max_joint_increment_rad)) for k in goals))
        scratch = mujoco.MjData(self.model)
        scratch.qpos[:] = self.data.qpos
        scratch.qvel[:] = self.data.qvel
        scratch.mocap_pos[:] = self.data.mocap_pos
        scratch.mocap_quat[:] = self.data.mocap_quat
        for i in range(1, n + 1):
            f = i / n
            for arm_id in goals:
                scratch.qpos[self.arms[arm_id]["qadr"]] = starts[arm_id] + (goals[arm_id] - starts[arm_id]) * f
            mujoco.mj_forward(self.model, scratch)
            collisions = self._robot_contact_violations(scratch, permitted_balls, permitted_bins,
                                                         permitted_surfaces)
            if collisions:
                return {"safe": False, "reason": "synchronized_robot_contact", "samples": i,
                        "collisions": collisions[:20]}
        return {"safe": True, "reason": None, "samples": n, "collisions": []}

    def step(self, n: int = 1, after_step=None) -> dict:
        known_faults = {k: (a["violation"] or a["governor"].violation)
                        for k, a in self.arms.items()}
        for _ in range(int(n)):
            # Fail closed after any measured limit/contact fault.
            if any(a["violation"] or a["governor"].violation for a in self.arms.values()):
                for arm_id, arm in self.arms.items():
                    arm["target"] = self.data.qpos[arm["qadr"]].copy()
            for arm_id, arm in self.arms.items():
                compensation = (self.data.qfrc_bias[arm["vadr"]] /
                                self.model.actuator_gainprm[arm["aids"], 0])
                ref = arm["governor"].filter(arm["target"])
                self.data.ctrl[arm["aids"]] = np.clip(ref + compensation,
                    arm["limits"][:, 0], arm["limits"][:, 1])
                self.data.ctrl[arm["gripper_actuator"]] = arm["gripper_command"]
            mujoco.mj_step(self.model, self.data)
            for arm_id, arm in self.arms.items():
                qd = self.data.qvel[arm["vadr"]]
                arm["max_measured_qvel"] = max(arm["max_measured_qvel"], float(np.max(np.abs(qd))))
                arm["qvel_block"].append(qd.copy())
                if len(arm["qvel_block"]) == 20:
                    mean = np.mean(arm["qvel_block"], axis=0)
                    arm["qvel_block"].clear()
                    if arm["previous_mean_qvel"] is not None:
                        a20 = float(np.max(np.abs(mean - arm["previous_mean_qvel"]) / .020))
                        arm["max_measured_accel"] = max(arm["max_measured_accel"], a20)
                    arm["previous_mean_qvel"] = mean
                if arm["max_measured_qvel"] > QVEL_LIMIT + 1e-9 and arm["violation"] is None:
                    arm["violation"] = "measured_joint_velocity_limit"
                if arm["max_measured_accel"] > ACCEL_LIMIT + 1e-9 and arm["violation"] is None:
                    arm["violation"] = "measured_joint_acceleration_20ms_limit"
            violations = self._robot_contact_violations(self.data, self.permitted_balls,
                                                         self.permitted_bins, self.permitted_surfaces)
            if violations:
                for item in violations:
                    involved = item["arms"] or list(self.arms)
                    for arm_id in involved:
                        if arm_id in self.arms and self.arms[arm_id]["violation"] is None:
                            self.arms[arm_id]["violation"] = "unexpected_robot_contact"
                self.last_collision_violations = violations
            if np.any(self.data.qfrc_applied) or np.any(self.data.xfrc_applied):
                raise RuntimeError("applied forces are disabled in the dual-arm prototype")
            if after_step is not None:
                after_step(self)
            new_fault = any((a["violation"] or a["governor"].violation) and
                            not known_faults[k] for k, a in self.arms.items())
            if new_fault:
                break
        return self.safety_summary()

    def move_to_cartesian_targets(self, targets: dict[str, np.ndarray],
                                  max_sim_s: float = 8.0) -> dict:
        plans = {}
        for arm_id, target in targets.items():
            q, ik = self.inverse_kinematics(arm_id, np.asarray(target, float))
            plans[arm_id] = {"q": q, "ik": ik}
            if not ik["reachable"]:
                return {"success": False, "reason": f"{arm_id}_ik_unreachable", "plans": {
                    k: {"ik": v["ik"]} for k, v in plans.items()}}
        path = self.check_joint_paths({k: v["q"] for k, v in plans.items()})
        if not path["safe"]:
            return {"success": False, "reason": "synchronized_path_rejected", "path": path}
        for arm_id, plan in plans.items():
            self.set_joint_target(arm_id, plan["q"])
        max_steps = int(max_sim_s / self.dt)
        converged = False
        start_time = float(self.data.time)
        while self.data.time - start_time < max_sim_s and int(
                round((self.data.time - start_time) / self.dt)) < max_steps:
            self.step(20)
            if any(a["violation"] or a["governor"].violation for a in self.arms.values()):
                break
            errs = [np.linalg.norm(np.asarray(targets[k]) - self.grip_position(k)) for k in targets]
            speeds = [np.max(np.abs(self.data.qvel[self.arms[k]["vadr"]])) for k in targets]
            if max(errs, default=0.) < .008 and max(speeds, default=0.) < .08:
                converged = True
                break
        return {"success": converged and not any(a["violation"] or a["governor"].violation
                                                   for a in self.arms.values()),
                "converged": converged, "elapsed_sim_s": float(self.data.time),
                "target_xyz": {k: np.asarray(v).tolist() for k, v in targets.items()},
                "final_xyz": {k: self.grip_position(k).tolist() for k in targets},
                "position_error_m": {k: float(np.linalg.norm(np.asarray(targets[k]) -
                                                               self.grip_position(k))) for k in targets},
                "safety": self.safety_summary(), "path": path}

    def safety_summary(self) -> dict:
        contacts = []
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1, g2 = self.model.geom(int(c.geom1)), self.model.geom(int(c.geom2))
            contacts.append({"geom1": g1.name, "geom2": g2.name,
                             "dist_m": float(c.dist)})
        return {"time_s": float(self.data.time), "contacts": contacts,
                "arms": {k: {"max_reference_speed_rad_s": v["governor"].max_qvel,
                             "max_reference_acceleration_rad_s2": v["governor"].max_accel,
                             "max_measured_speed_rad_s": v["max_measured_qvel"],
                             "max_measured_acceleration_20ms_rad_s2": v["max_measured_accel"],
                             "filter_interventions": v["governor"].interventions,
                             "violation": v["violation"] or v["governor"].violation,
                             "grip_xyz": self.grip_position(k).tolist()}
                         for k, v in self.arms.items()}}


def smoke_check() -> dict:
    """Compile model; verify unique arm objects, independent IK and hold controls."""
    scene = build_dual_scene()
    sim = DualArmSimulation(scene)
    targets = {}
    for arm_id in ("arm_a", "arm_b"):
        start = sim.grip_position(arm_id)
        # A small local reachable perturbation tests IK without task-level motion.
        target = start + np.array([0.0, 0.0, .008])
        q, result = sim.inverse_kinematics(arm_id, target)
        path = sim.check_joint_path(arm_id, q)
        targets[arm_id] = {"start_xyz": start.tolist(), "target_xyz": target.tolist(),
                           "solution_q": q.tolist(), "path_check": path, **result}
        if not result["reachable"] or not path["safe"]:
            raise RuntimeError(f"{arm_id} local planning smoke failed: IK={result}, path={path}")
    # Check separate conveyor zones and bin targets, then check two simultaneous
    # approaches against each other in the shared MuJoCo world.
    zone_targets = {"arm_a": np.array([.34, -.08, .18]),
                    "arm_b": np.array([.90, -.08, .18])}
    zone_plans = {}
    for arm_id, target in zone_targets.items():
        q, ik = sim.inverse_kinematics(arm_id, target)
        path = sim.check_joint_path(arm_id, q)
        zone_plans[arm_id] = {"target_xyz": target.tolist(), **ik, "path": path,
                              "solution_q": q.tolist()}
    pair_path = sim.check_joint_paths({k: np.asarray(v["solution_q"])
                                       for k, v in zone_plans.items()})
    for arm_id, plan in zone_plans.items():
        if not plan["reachable"] or not plan["path"]["safe"]:
            raise RuntimeError(f"{arm_id} conveyor-zone approach failed: {plan}")
    if not pair_path["safe"]:
        raise RuntimeError(f"synchronized arm-zone approach failed: {pair_path}")
    bin_targets = {"arm_a": np.array([.40, -.34, .27]),
                   "arm_b": np.array([.40, .48, .27])}
    bin_checks = {}
    for arm_id, target in bin_targets.items():
        q, ik = sim.inverse_kinematics(arm_id, target)
        path = sim.check_joint_path(arm_id, q)
        bin_checks[arm_id] = {"target_xyz": target.tolist(), **ik, "path": path}
    if not all(v["reachable"] and v["path"]["safe"] for v in bin_checks.values()):
        raise RuntimeError(f"bin approach smoke failed: {bin_checks}")
    tm = default_task_manager()
    tm.upsert_ball(BallTrack("ball_0", "blue", zone_targets["arm_a"], np.zeros(3),
                             "blue", 4.0))
    first_owner = tm.assign("ball_0", 0.0, {"arm_a": .4, "arm_b": .7},
                            {"arm_a": 8., "arm_b": 9.},
                            {"arm_a": {"blue"}, "arm_b": {"blue"}})
    second_owner = tm.assign("ball_0", .1, {"arm_a": .4, "arm_b": .7},
                             {"arm_a": 8., "arm_b": 9.},
                             {"arm_a": {"blue"}, "arm_b": {"blue"}})
    ownership_ok = first_owner == second_owner and sum(
        int(a.ball_id == "ball_0") for a in tm.arms.values()) == 1
    if not ownership_ok:
        raise RuntimeError("task manager assigned one ball to multiple arms")
    tm.upsert_ball(BallTrack("ball_4", "red", zone_targets["arm_b"], np.zeros(3),
                             "red", 4.0))
    second_ball_owner = tm.assign("ball_4", .2, {"arm_a": 1.1, "arm_b": .3},
                                  {"arm_a": 10., "arm_b": 8.},
                                  {"arm_a": {"red"}, "arm_b": {"red"}})
    if second_ball_owner != "arm_b":
        raise RuntimeError(f"disjoint workspace dispatch failed: {second_ball_owner}")
    tm.transition("arm_a", ArmMode.APPROACHING)
    tm.transition("arm_a", ArmMode.GRASPING)
    transition_check = tm.arms["arm_a"].mode == ArmMode.GRASPING
    simultaneous = DualArmSimulation(scene).move_to_cartesian_targets(
        {"arm_a": np.array([.34, -.08, .24]),
         "arm_b": np.array([.90, -.08, .24])}, max_sim_s=8.0)
    if not simultaneous["success"]:
        raise RuntimeError(f"simultaneous safe-preposition pilot failed: {simultaneous}")
    # Move only arm A for 100 ms; arm B's reference and joints must remain stable.
    b_before = sim.joint_positions("arm_b")
    b_target_before = sim.arms["arm_b"]["target"].copy()
    q_a = np.asarray(targets["arm_a"]["solution_q"])
    sim.set_joint_target("arm_a", q_a)
    safety = sim.step(100)
    b_after = sim.joint_positions("arm_b")
    b_drift = float(np.max(np.abs(b_after - b_before)))
    independent = bool(np.max(np.abs(sim.arms["arm_b"]["target"] - b_target_before)) < 1e-12
                       and b_drift < .01)
    if not independent:
        raise RuntimeError("arm B moved during arm A-only command")
    return {"scene": str(scene.relative_to(ROOT)), "model_nq": sim.model.nq,
            "model_nv": sim.model.nv, "model_nu": sim.model.nu,
            "arm_a_joint_names": [sim.model.joint(f"joint{i}").name for i in range(1, 8)],
            "arm_b_joint_names": [sim.model.joint(f"arm_b__joint{i}").name for i in range(1, 8)],
            "ik": targets, "arm_a_only_command_kept_arm_b_stationary": independent,
            "arm_b_physical_drift_rad_during_100ms": b_drift,
            "conveyor_zone_ik_and_paths": zone_plans,
            "synchronized_two_arm_approach_path": pair_path,
            "separate_bin_approach_checks": bin_checks,
            "task_manager_single_owner_check": {"owner_first": first_owner,
                                                 "owner_repeated_request": second_owner,
                                                 "second_ball_owner": second_ball_owner,
                                                 "phase_transition_check": transition_check,
                                                 "passed": ownership_ok and second_ball_owner == "arm_b"
                                                          and transition_check},
            "simultaneous_safe_preposition_pilot": simultaneous,
            "safety": safety,
            "safety_limits": {"qvel_rad_s": QVEL_LIMIT, "qaccel_20ms_rad_s2": ACCEL_LIMIT},
            "path_check_note": "Joint-space samples at <=0.04 rad increments; not a continuous swept-volume proof."}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    result = smoke_check()
    (OUT / "dual_arm_smoke.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
