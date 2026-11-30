"""Independent MuJoCo pick-and-place task for ColorSortBot Task 3."""
from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from colorsortbot import HOME, ORIENTATION, RADIUS, ROOT

OUT = ROOT / "results" / "task3"
SCENE = OUT / "scene_task3.xml"
TABLE_Z = .08
ACTION_REPEAT = 25
ACTION_DELTA_M = .003
OBS_SIZE = 44
ACTION_SIZE = 4
PHASE_NAMES = ("grasp", "lift", "transfer", "place")
TRANSFER_PROGRESS_MIN_M = .0005
BOX_INNER_HALF = .076
BOX_WALL_TOP = .19
BOX_RELEASE_OFFSET = .095
BOX_DROP_Z = TABLE_Z + .046 + BOX_RELEASE_OFFSET


def build_scene(path=SCENE):
    """Build an isolated scene from the official Panda XML; Task 1 scene is untouched."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    root = ET.parse(ROOT / "vendor" / "franka_emika_panda" / "panda.xml").getroot()
    root.set("model", "ColorSortBot_Task3")
    root.find("compiler").set("meshdir", "../../vendor/franka_emika_panda/assets")
    root.find("option").set("timestep", ".001")
    root.find("option").set("iterations", "80")
    root.find("option").set("cone", "elliptic")
    key = root.find("keyframe")
    if key is not None:
        root.remove(key)
    vis = ET.SubElement(root, "visual")
    ET.SubElement(vis, "global", offwidth="1280", offheight="720")
    ET.SubElement(vis, "quality", shadowsize="2048")
    ET.SubElement(vis, "headlight", diffuse=".7 .7 .7", ambient=".35 .35 .35")
    world = root.find("worldbody")
    robot_base = world.find("body[@name='link0']")
    robot_base.set("pos", f"0 0 {TABLE_Z}")
    hand = root.find(".//body[@name='hand']")
    ET.SubElement(hand, "site", name="grip", pos="0 0 .1029", size=".004", rgba="0 1 0 0", group="4")

    ET.SubElement(world, "light", pos=".2 -.2 1.8", dir="-.1 .1 -1", diffuse=".8 .8 .8")
    ET.SubElement(world, "geom", name="worktable", type="box", pos=".25 0 .04",
                  size=".85 .8 .04", rgba=".27 .31 .36 1", friction=".8 .005 .0001")
    ET.SubElement(world, "geom", name="ground", type="plane", pos="0 0 -.72",
                  size="3 3 .1", rgba=".14 .17 .21 1")

    box = ET.SubElement(world, "body", name="target_box", pos=".40 -.34 .08", mocap="true")
    ET.SubElement(box, "site", name="box_target", pos="0 0 .046", size=".006",
                  rgba="0 0 1 0", group="4")
    ET.SubElement(box, "geom", name="box_floor", type="box", pos="0 0 .012",
                  size=".088 .088 .012", rgba=".04 .18 .85 1", friction=".8 .005 .0001")
    wall_geoms = [
        ("box_wall_xn", "-.082 0 .057", ".006 .088 .045"),
        ("box_wall_xp", ".082 0 .057", ".006 .088 .045"),
        ("box_wall_yn", "0 -.082 .057", ".076 .006 .045"),
        ("box_wall_yp", "0 .082 .057", ".076 .006 .045"),
    ]
    for name, pos, size in wall_geoms:
        ET.SubElement(box, "geom", name=name, type="box", pos=pos, size=size,
                      rgba=".05 .24 .9 .9", friction=".8 .005 .0001")

    ball = ET.SubElement(world, "body", name="ball_0", pos=".46 -.08 .102")
    ET.SubElement(ball, "freejoint", name="ball_joint_0")
    ET.SubElement(ball, "geom", name="ball_geom_0", type="sphere", size=str(RADIUS), mass=".025",
                  rgba=".05 .4 1 1", friction="1 .005 .0001", condim="6")
    for geom in world.findall("geom") + box.findall("geom") + ball.findall("geom"):
        if geom.get("solref") is None:
            geom.set("solref", ".004 1")
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    return path


OBS_SCHEMA = [
    ("ball_minus_gripper_xyz", (0, 3), "m / 0.4"),
    ("ball_world_xyz", (3, 6), "m / 0.5"),
    ("ball_linear_velocity_xyz", (6, 9), "m/s / 1"),
    ("gripper_world_xyz", (9, 12), "m / 0.5"),
    ("gripper_linear_velocity_xyz", (12, 15), "m/s / 1"),
    ("ball_minus_gripper_velocity_xyz", (15, 18), "m/s / 1"),
    ("panda_joint_positions", (18, 25), "rad / pi"),
    ("panda_joint_velocities", (25, 32), "rad/s / 4"),
    ("gripper_opening", (32, 33), "m / 0.08"),
    ("last_gripper_command", (33, 34), "-1=open, +1=close"),
    ("left_right_finger_contact", (34, 36), "binary"),
    ("table_height", (36, 37), "m / 0.2"),
    ("box_target_minus_gripper_xyz", (37, 40), "m / 0.5"),
    ("task_phase_one_hot", (40, 44), "grasp,lift,transfer,place"),
]

# Provenance notes for replacing the ideal simulator sensor later. The policy
# consumes only this normalized vector; sensor providers share the same schema.
OBS_SOURCE_METADATA = [
    ("ball_minus_gripper_xyz", "MuJoCo ground truth; future vision + calibration"),
    ("ball_world_xyz", "MuJoCo ground truth; future overhead vision"),
    ("ball_linear_velocity_xyz", "MuJoCo ground truth; future temporal vision estimate"),
    ("gripper_world_xyz", "MuJoCo ground truth; future robot kinematics / vision"),
    ("gripper_linear_velocity_xyz", "MuJoCo ground truth; future encoders + kinematics"),
    ("ball_minus_gripper_velocity_xyz", "derived from ideal MuJoCo velocities"),
    ("panda_joint_positions", "MuJoCo state; future joint encoders"),
    ("panda_joint_velocities", "MuJoCo state; future encoder differentiation"),
    ("gripper_opening", "MuJoCo joint state; future gripper encoder"),
    ("last_gripper_command", "controller command state; available internally"),
    ("left_right_finger_contact", "ideal MuJoCo contact array; future tactile sensors or contact estimator"),
    ("table_height", "known scene parameter; future calibration"),
    ("box_target_minus_gripper_xyz", "ideal MuJoCo target; future vision or task input"),
    ("task_phase_one_hot", "high-level controller state; available internally"),
]


class MuJoCoObservationAdapter:
    """Translate simulator state to the policy's fixed normalized numeric schema.

    A future OpenCV or hardware adapter can implement ``observe()`` with the
    same 44 fields. The policy itself has no MuJoCo dependency.
    """

    def __init__(self, env):
        self.env = env

    def observe(self):
        env = self.env
        ball = env.ball; grip = env.grip; box = env.box_target
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(env.model, env.data, mujoco.mjtObj.mjOBJ_BODY,
                                 env.model.body("ball_0").id, velocity, 0)
        ball_v = velocity[3:].copy(); grip_v = env._site_velocity()
        _, fingers = env.contacts()
        q = env.data.qpos[env.qadr].copy(); qv = env.data.qvel[env.vadr].copy()
        opening = float(sum(env.data.joint(f"finger_joint{i}").qpos[0] for i in (1, 2)))
        phase = np.eye(4, dtype=float)[min(env.phase, 3)]
        obs = np.concatenate([
            (ball - grip) / .4, ball / .5, ball_v / 1., grip / .5, grip_v / 1.,
            (ball_v - grip_v) / 1., q / np.pi, qv / 4., [opening / .08],
            [env.last_gripper_command],
            [float("left_finger" in fingers), float("right_finger" in fingers)],
            [TABLE_Z / .2], (box - grip) / .5, phase,
        ]).astype(np.float32)
        if obs.shape != (OBS_SIZE,) or not np.isfinite(obs).all():
            raise RuntimeError(f"invalid observation vector shape={obs.shape}")
        return obs


class PandaPickPlaceEnv:
    """Four Cartesian/gripper actions, official Panda actuators, and physical object contacts."""

    def __init__(self, seed=0, max_steps=700, task_mode="place", action_repeat=ACTION_REPEAT,
                 observation_adapter=None, grip_guard=True, transfer_guard=True):
        if task_mode not in ("pick", "place"):
            raise ValueError("task_mode must be 'pick' or 'place'")
        self.rng = np.random.default_rng(seed)
        self.max_steps = int(max_steps); self.task_mode = task_mode; self.action_repeat = int(action_repeat)
        self.grip_guard_enabled = bool(grip_guard)
        self.transfer_guard_enabled = bool(transfer_guard)
        self.model = mujoco.MjModel.from_xml_path(str(build_scene()))
        self.data = mujoco.MjData(self.model)
        self.ik_data = mujoco.MjData(self.model)
        self.joints = [f"joint{i}" for i in range(1, 8)]
        self.qadr = np.array([self.model.joint(n).qposadr[0] for n in self.joints])
        self.vadr = np.array([self.model.joint(n).dofadr[0] for n in self.joints])
        self.limits = np.array([self.model.joint(n).range.copy() for n in self.joints])
        self.gains = np.array([self.model.actuator(f"actuator{i}").gainprm[0] for i in range(1, 8)])
        self.actuator_ids = np.array([self.model.actuator(f"actuator{i}").id for i in range(1, 9)])
        self.force_limits = np.array([max(abs(self.model.actuator(f"actuator{i}").forcerange)) for i in range(1, 9)])
        self.qpos_slice = self.model.joint("ball_joint_0").qposadr[0]
        self.box_mocap_id = int(self.model.body("target_box").mocapid[0])
        self.physics_lock = nullcontext
        self.hook = None
        self.physics_hook = None
        self.sensor = observation_adapter or MuJoCoObservationAdapter(self)
        if not callable(getattr(self.sensor, "observe", None)):
            raise TypeError("observation_adapter must provide observe()")
        self.reset(seed=seed)

    @property
    def ball(self): return self.data.body("ball_0").xpos.copy()
    @property
    def grip(self): return self.data.site("grip").xpos.copy()
    @property
    def box_target(self): return self.data.site("box_target").xpos.copy()

    def _default_state(self):
        x = self.rng.uniform(.405, .535); y = self.rng.uniform(-.205, .105)
        bx = self.rng.uniform(.335, .475); by = self.rng.uniform(-.435, -.255)
        q = HOME + self.rng.uniform(-1., 1., 7) * np.array([.18, .12, .18, .10, .16, .10, .20])
        return np.r_[x, y, TABLE_Z + RADIUS, q, bx, by]

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        state = np.asarray((options or {}).get("state", self._default_state()), dtype=float)
        if state.shape != (12,):
            raise ValueError("state must be [ball_x, ball_y, ball_z, q1..q7, box_x, box_y]")
        self.initial_ball = state[:3].copy(); self.start_q = state[3:10].copy(); self.box_xy = state[10:12].copy()
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.qadr] = self.start_q
        self.data.joint("finger_joint1").qpos[0] = .04
        self.data.joint("finger_joint2").qpos[0] = .04
        self.data.joint("ball_joint_0").qpos[:] = [*self.initial_ball, 1, 0, 0, 0]
        self.data.joint("ball_joint_0").qvel[:] = 0
        self.data.mocap_pos[self.box_mocap_id] = [*self.box_xy, TABLE_Z]
        mujoco.mj_forward(self.model, self.data)
        self.target = self.start_q.copy(); self.opening = 255.; self.last_gripper_command = -1.
        self.command_xyz = self.grip.copy(); self.steps = 0; self.phase = 0
        self.bilateral_run = 0.; self.max_bilateral_run = 0.; self.lift_rewarded = False; self.lift_stable_s = 0.
        self.grasp_rewarded = False; self.placement_rewarded = False; self.placement_stable_s = 0.
        self._grasp_bonus_paid = False; self._lift_bonus_paid = False
        self.release_authorized = False
        self.early_open_block_steps = 0
        self.transfer_guard_steps = 0
        self.workspace_clip_steps = 0
        self.policy_decision_steps = 0
        self.xyz_intervention_steps = 0
        self.xyz_correction_sum_m = 0.
        self.xyz_correction_max_m = 0.
        self.gripper_intervention_steps = 0
        self.max_violation = 0.; self.max_force_excess = 0.; self.bad_robot_contacts = set()
        self.first_contact_time = None; self.stable_grasp_time = None; self.lift_time = None
        self.transfer_time = None; self.release_time = None; self.success_time = None
        self.previous_goal_distance = self._goal_distance()
        self.episode_start_time = float(self.data.time)
        self.episode_failed = False; self.failure_reason = None
        if self.hook:
            self.hook.reset_segment()
        return self.observation(), self.info()

    def contacts(self):
        """Return body-name pairs and ball/finger contact bits from the physical contact array."""
        pairs = []
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1 = self.model.geom(int(c.geom1)); g2 = self.model.geom(int(c.geom2))
            b1 = self.model.body(int(g1.bodyid[0])).name; b2 = self.model.body(int(g2.bodyid[0])).name
            pairs.append((b1, b2, g1.name, g2.name))
        fingers = set()
        for b1, b2, _, _ in pairs:
            if "ball_0" in (b1, b2):
                other = b2 if b1 == "ball_0" else b1
                if other in ("left_finger", "right_finger"):
                    fingers.add(other)
        return pairs, fingers

    def _robot_contact_guard(self, pairs):
        for b1, b2, g1, g2 in pairs:
            robot_names = {n for n in (b1, b2) if n.startswith("link") or n in ("hand", "left_finger", "right_finger")}
            if not robot_names:
                continue
            other_body = b2 if b1 in robot_names else b1
            other_geom = g2 if b1 in robot_names else g1
            allowed = (
                ("link0" in robot_names and other_geom == "worktable") or
                (robot_names <= {"left_finger", "right_finger"} and other_body == "worktable") or
                (robot_names <= {"left_finger", "right_finger"} and other_body == "target_box") or
                (robot_names <= {"left_finger", "right_finger"} and other_body == "ball_0")
            )
            if not allowed:
                self.bad_robot_contacts.add("/".join(sorted((b1, b2))))

    def _physics_step(self):
        desired = np.clip(self.target + self.data.qfrc_bias[self.vadr] / self.gains,
                          self.limits[:, 0], self.limits[:, 1])
        self.data.ctrl[self.actuator_ids[:7]] = desired
        self.data.ctrl[self.actuator_ids[7]] = self.opening
        mujoco.mj_step(self.model, self.data)
        if not np.isfinite(self.data.qpos).all():
            self.episode_failed = True; self.failure_reason = "nonfinite_state"
        if np.any(self.data.qfrc_applied) or np.any(self.data.xfrc_applied):
            raise RuntimeError("Task 3 must not use applied forces")
        q = self.data.qpos[self.qadr]
        self.max_violation = max(self.max_violation, float(np.max(np.maximum(self.limits[:, 0] - q, q - self.limits[:, 1]))))
        force = np.abs(self.data.actuator_force[self.actuator_ids])
        self.max_force_excess = max(self.max_force_excess, float(np.max(force - self.force_limits)))
        pairs, fingers = self.contacts(); self._robot_contact_guard(pairs)
        both = {"left_finger", "right_finger"} <= fingers
        self.bilateral_run = self.bilateral_run + self.model.opt.timestep if both else 0.
        self.max_bilateral_run = max(self.max_bilateral_run, self.bilateral_run)
        if fingers and self.first_contact_time is None:
            self.first_contact_time = float(self.data.time)
        if self.bilateral_run >= .25 and self.stable_grasp_time is None:
            self.stable_grasp_time = float(self.data.time)
        if self.max_violation > 1e-4:
            self.episode_failed = True; self.failure_reason = "joint_limit"
        if self.max_force_excess > 1e-6:
            self.episode_failed = True; self.failure_reason = "actuator_force"
        if self.bad_robot_contacts:
            self.episode_failed = True; self.failure_reason = "unexpected_robot_contact"
        if self.physics_hook:
            self.physics_hook(self)

    def _site_velocity(self):
        jp = np.zeros((3, self.model.nv)); jr = np.zeros_like(jp)
        mujoco.mj_jacSite(self.model, self.data, jp, jr, self.model.site("grip").id)
        return jp @ self.data.qvel

    def observation(self):
        return self.sensor.observe()

    def _phase_goal(self):
        if self.phase == 0:
            return self.ball + np.array([0., 0., .001])
        if self.phase == 1:
            return self.ball + np.array([0., 0., .12])
        if self.phase == 2:
            return self.box_target + np.array([0., 0., .12])
        return self.box_target + np.array([0., 0., .12])

    def _goal_distance(self):
        return float(np.linalg.norm(self._phase_goal() - self.grip))

    def _release_zone_valid(self):
        """Open only while still holding the ball over the safe box drop zone."""
        if self.phase != 3 or self.episode_failed:
            return False
        _, fingers = self.contacts()
        both = {"left_finger", "right_finger"} <= fingers
        grip = self.grip
        lift = float(self.ball[2] - self.initial_ball[2])
        return bool(both and lift >= .10 and np.linalg.norm(self.ball - grip) < .05 and
                    np.linalg.norm(grip[:2] - self.box_target[:2]) < .025 and
                    grip[2] > BOX_WALL_TOP + .025)

    def _guard_transfer_action(self, action):
        """Keep PPO's Cartesian action when it progresses; repair away/overshoot steps.

        This is a waypoint safety shield, not a scripted trajectory. The policy
        still supplies every XYZ action unless its proposed command would fail
        to reduce distance to the active transfer/release waypoint.
        """
        if self.task_mode != "place" or self.phase not in (2, 3):
            return action
        goal = self.box_target + np.array([0., 0., .12])
        error = goal - self.command_xyz
        distance = float(np.linalg.norm(error))
        if distance <= TRANSFER_PROGRESS_MIN_M:
            if np.linalg.norm(action[:3]) > 0:
                action[:3] = 0.
                self.transfer_guard_steps += 1
            return action
        step = action[:3] * ACTION_DELTA_M
        candidate = np.clip(self.command_xyz + step, [.22, -.58, .095], [.66, .42, .72])
        new_distance = float(np.linalg.norm(goal - candidate))
        if new_distance > distance - TRANSFER_PROGRESS_MIN_M:
            step = error / distance * min(ACTION_DELTA_M, distance)
            action[:3] = step / ACTION_DELTA_M
            self.transfer_guard_steps += 1
        return action

    def _inside_box(self):
        ball = self.ball; center = self.box_target
        in_xy = (abs(ball[0] - center[0]) < BOX_INNER_HALF - RADIUS and
                 abs(ball[1] - center[1]) < BOX_INNER_HALF - RADIUS)
        in_z = TABLE_Z + .018 <= ball[2] <= BOX_WALL_TOP - .005
        return bool(in_xy and in_z)

    def _update_phases(self):
        ball = self.ball; grip = self.grip; pairs, fingers = self.contacts()
        both = {"left_finger", "right_finger"} <= fingers
        lift = float(ball[2] - self.initial_ball[2])
        if self.phase == 0 and both and self.bilateral_run >= .25:
            self.phase = 1; self.grasp_rewarded = True
        if self.phase == 1:
            if not both:
                self.episode_failed = True; self.failure_reason = "lost_grasp_before_lift"
            elif lift >= .10 and np.linalg.norm(ball - grip) < .05:
                self.lift_stable_s += self.model.opt.timestep
                if self.lift_stable_s >= .15:
                    self.phase = 2; self.lift_rewarded = True; self.lift_time = float(self.data.time)
            else:
                self.lift_stable_s = 0.
        if self.phase == 2:
            if not both:
                self.episode_failed = True; self.failure_reason = "lost_grasp_during_transfer"
            elif (np.linalg.norm(grip[:2] - self.box_target[:2]) < .025 and
                  grip[2] > BOX_WALL_TOP + .025):
                self.phase = 3; self.transfer_time = float(self.data.time)
        if self.phase == 3:
            opened = self.data.joint("finger_joint1").qpos[0] + self.data.joint("finger_joint2").qpos[0] > .075
            no_finger_contact = not (fingers & {"left_finger", "right_finger"})
            velocity = np.zeros(6)
            mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY,
                                     self.model.body("ball_0").id, velocity, 0)
            settled = np.linalg.norm(velocity[3:]) < .025
            on_box_floor = any((g1 == "ball_geom_0" and g2 == "box_floor") or
                               (g2 == "ball_geom_0" and g1 == "box_floor") for _, _, g1, g2 in pairs)
            if opened and no_finger_contact and self._inside_box() and settled and on_box_floor:
                self.placement_stable_s += self.model.opt.timestep
            else:
                self.placement_stable_s = 0.
            if self.placement_stable_s >= .5 and self.success_time is None:
                self.success_time = float(self.data.time); self.release_time = self.success_time - .5
                self.placement_rewarded = True
        if self.task_mode == "pick" and self.phase == 2 and both and lift >= .10 and np.linalg.norm(ball - grip) < .05:
            self.success_time = float(self.data.time)
        if ball[2] < TABLE_Z - .02 or abs(ball[0] - .25) > .82 or abs(ball[1]) > .78:
            self.episode_failed = True; self.failure_reason = "ball_fell_outside_worktable"

    def _target_update(self):
        try:
            self.target = self.ik(self.command_xyz)
        except RuntimeError as exc:
            self.episode_failed = True; self.failure_reason = f"ik_unreachable: {exc}"

    def step(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != (ACTION_SIZE,) or not np.isfinite(action).all():
            raise ValueError("action must contain four finite values")
        raw_action = action.copy()
        action = np.clip(action, -1., 1.)

        # CARRY/RELEASE interlock: once grasping begins, stay closed until the
        # robot is physically above the box with the ball still stably held.
        if self.phase == 3 and self._release_zone_valid():
            self.release_authorized = True
        release_allowed = self.task_mode == "place" and self.phase == 3 and self.release_authorized
        if self.grip_guard_enabled and self.phase >= 1 and not release_allowed:
            if action[3] <= 0:
                self.early_open_block_steps += 1
                self.gripper_intervention_steps += 1
            action[3] = 1.
        self.last_gripper_command = 1. if action[3] > 0 else -1.

        xyz_before_guard = action[:3].copy()
        if self.transfer_guard_enabled:
            action = self._guard_transfer_action(action)
        correction_m = float(np.linalg.norm(action[:3] - xyz_before_guard) * ACTION_DELTA_M)
        if correction_m > 1e-12:
            self.xyz_intervention_steps += 1
            self.xyz_correction_sum_m += correction_m
            self.xyz_correction_max_m = max(self.xyz_correction_max_m, correction_m)
        self.policy_decision_steps += 1
        proposed = self.command_xyz + action[:3] * ACTION_DELTA_M
        bounded = np.clip(proposed, [.22, -.58, .095], [.66, .42, .72])
        if np.any(np.abs(proposed - bounded) > 1e-12):
            self.workspace_clip_steps += 1
        self.command_xyz = bounded
        self._target_update(); self.opening = 0. if action[3] > 0 else 255.
        if hasattr(self, "diagnostic_raw_action"):
            self.diagnostic_raw_action = raw_action.copy()
            self.diagnostic_applied_action = action.copy()
        if self.episode_failed:
            return self.observation(), -20., True, False, self.info()
        old_phase = self.phase; old_dist = self._goal_distance()
        for _ in range(self.action_repeat):
            self._physics_step()
            if self.episode_failed:
                break
            self._update_phases()
            if self.episode_failed or self.success_time is not None:
                break
        self.steps += 1
        new_dist = self._goal_distance()
        progress = float(np.clip(old_dist - new_dist, -.01, .01)) * .25
        reward = progress - .0125 - .001 * float(np.dot(action, action))
        if self.phase > old_phase:
            if self.phase >= 1 and not getattr(self, "_grasp_bonus_paid", False):
                reward += 5.; self._grasp_bonus_paid = True
            if self.phase >= 2 and not getattr(self, "_lift_bonus_paid", False):
                reward += 5.; self._lift_bonus_paid = True
        if self.success_time is not None:
            reward += 5. if self.task_mode == "pick" else 30.
        fell = self.failure_reason == "ball_fell_outside_worktable"
        ik_failure = (self.failure_reason or "").startswith("ik_unreachable")
        terminated = self.success_time is not None or (self.episode_failed and not ik_failure)
        truncated = self.steps >= self.max_steps or ik_failure
        if (terminated or truncated) and self.success_time is None:
            reward -= 15.
            if self.episode_failed and self.failure_reason == "unexpected_robot_contact":
                reward -= 20.
        if self.hook:
            self.hook(self)
        return self.observation(), float(reward), terminated, truncated, self.info(fell)

    def info(self, fell=False):
        lift = float(self.ball[2] - self.initial_ball[2])
        events = {"first_contact": self.first_contact_time, "stable_grasp": self.stable_grasp_time,
                  "lift_complete": self.lift_time, "transfer_complete": self.transfer_time,
                  "valid_release": self.release_time, "cycle_complete": self.success_time}
        def elapsed(a, b):
            return None if a is None or b is None else float(max(0., b - a))
        stages = {
            "start_to_first_contact": elapsed(self.episode_start_time, self.first_contact_time),
            "start_to_stable_grasp": elapsed(self.episode_start_time, self.stable_grasp_time),
            "first_contact_to_stable_grasp": elapsed(self.first_contact_time, self.stable_grasp_time),
            "stable_grasp_to_lift": elapsed(self.stable_grasp_time, self.lift_time),
            "lift_to_transfer": elapsed(self.lift_time, self.transfer_time),
            "transfer_to_valid_release": elapsed(self.transfer_time, self.release_time),
            "total_cycle": elapsed(self.episode_start_time, self.success_time),
        }
        return {"success": self.success_time is not None, "phase": PHASE_NAMES[min(self.phase, 3)],
                "phase_index": self.phase, "ball_xyz": self.ball, "gripper_xyz": self.grip,
                "box_xyz": self.box_target, "lift_m": lift, "bilateral_contact_s": self.max_bilateral_run,
                "placement_stable_s": float(self.placement_stable_s), "inside_box": self._inside_box(),
                "fallen": bool(fell), "failure": self.failure_reason, "sim_time_s": float(self.data.time),
                "release_authorized": bool(self.release_authorized),
                "early_open_block_steps": int(self.early_open_block_steps),
                "transfer_guard_steps": int(self.transfer_guard_steps),
                "workspace_clip_steps": int(self.workspace_clip_steps),
                "grip_guard_enabled": self.grip_guard_enabled,
                "transfer_guard_enabled": self.transfer_guard_enabled,
                "policy_decision_steps": int(self.policy_decision_steps),
                "xyz_intervention_steps": int(self.xyz_intervention_steps),
                "xyz_unmodified_steps": int(self.policy_decision_steps - self.xyz_intervention_steps),
                "xyz_correction_sum_m": float(self.xyz_correction_sum_m),
                "xyz_correction_max_m": float(self.xyz_correction_max_m),
                "gripper_intervention_steps": int(self.gripper_intervention_steps),
                "event_times_s": events, "stage_durations_s": stages,
                "max_joint_limit_violation_rad": float(self.max_violation),
                "max_actuator_force_excess": float(self.max_force_excess),
                "unexpected_robot_contacts": sorted(self.bad_robot_contacts)}

    def ik(self, position, seed=None):
        q = (self.target if seed is None else seed).copy()
        jp = np.zeros((3, self.model.nv)); jr = np.zeros_like(jp)
        for _ in range(180):
            self.ik_data.qpos[self.qadr] = q
            mujoco.mj_forward(self.model, self.ik_data)
            p = self.ik_data.site("grip").xpos.copy(); rot = self.ik_data.site("grip").xmat.reshape(3, 3).copy()
            err = np.r_[np.asarray(position) - p, .3 * Rotation.from_matrix(ORIENTATION @ rot.T).as_rotvec()]
            if np.linalg.norm(err) < .0001:
                break
            mujoco.mj_jacSite(self.model, self.ik_data, jp, jr, self.model.site("grip").id)
            jac = np.vstack([jp[:, self.vadr], .3 * jr[:, self.vadr]])
            delta = jac.T @ np.linalg.solve(jac @ jac.T + np.eye(6) * .0001, err)
            q = np.clip(q + np.clip(delta, -.08, .08), self.limits[:, 0] + .02, self.limits[:, 1] - .02)
        if np.linalg.norm(err[:3]) > .002 or np.linalg.norm(err[3:]) > .01:
            raise RuntimeError(f"IK unreachable {np.asarray(position).tolist()}, residual={err.tolist()}")
        return q

    def move_cartesian(self, position, seconds, state="baseline_move"):
        p0 = self.grip.copy(); goal = np.asarray(position, dtype=float); n = max(2, int(seconds / .04))
        path = []; seed = self.target.copy()
        for k in range(n + 1):
            u = k / n; blend = 10*u**3 - 15*u**4 + 6*u**5
            seed = self.ik(p0 + blend * (goal - p0), seed); path.append(seed.copy())
        for k in range(n):
            for j in range(40):
                a = (j + 1) / 40; self.target = (1-a) * path[k] + a * path[k+1]
                self._physics_step()
                if self.episode_failed: return
                self._update_phases()
        if self.hook: self.hook(self)

    def close(self):
        pass

