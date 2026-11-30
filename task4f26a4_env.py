"""Pre-grasp residual learning over the 4F.25D MuJoCo controller."""
from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import mujoco
import numpy as np

import task4f24c as pair
from task4f25d import SCENE, WORKSPACE

ARMS = ("arm_a", "arm_b")
COLORS = pair.COLORS
ACTION_NAMES = ("position_x", "position_y", "position_z", "roll", "pitch", "yaw",
                "close_timing", "close_rate_force", "velocity_match", "pace", "pace_ramp",
                "lift_carry_transition")
STAGES = (
    ("slow_grasp", .006, 1),
    ("fast_grasp_lift", .014, 2),
    ("short_carry", .014, -3),
    ("full_carry", .020, 3),
    ("full_sort", .020, None),
    ("diverse_sort", .020, None),
    ("shared_arms", .020, None),
)
SPLIT_SEEDS = {"train": 42640000, "validation": 42650000, "test": 42660000,
               "stationary": 42670000, "parallel": 42680000, "probe": 42690000}
CONDITIONS = (.006, .014, .020)
MOVING_ARM_B_RETREAT = (.105, .055, .12)


@dataclass(frozen=True)
class Start:
    seed: int
    arm: str
    color: str
    position: tuple[float, float, float]
    speed: float
    roll: float


def make_start(split, index, arm, color, speed):
    if not 0 <= index < 10000:
        raise ValueError("index overlaps the next split")
    seed = SPLIT_SEEDS[split] + index
    rng = np.random.default_rng(seed)
    x, y = ((.34, -.08) if arm == "arm_a" else
            (.90, -.08) if speed else (.64, .42))
    jitter = .011 if speed else .022
    position = (x + rng.uniform(-jitter, jitter), y + rng.uniform(-jitter, jitter), .122)
    return Start(seed, arm, color, position, speed, rng.uniform(.16, .42) if speed else 0.)


def rollout_options(starts, *, endpoint=None, **extra):
    by_arm = {s.arm: s for s in starts}
    sample = starts[0]
    workspaces = WORKSPACE.copy()
    if any(s.arm == "arm_b" and s.speed for s in starts):
        # The 25D arm B reference starts on the table; moving cases use the
        # existing belt inlet investigated in 26A.1.
        workspaces["arm_b"] = (np.array([.81, -.24, .08]), np.array([1.02, .10, .40]))
    return dict(seed=sample.seed, colors=tuple(by_arm[a].color if a in by_arm else "blue" for a in ARMS),
                scene=SCENE, active_arms=tuple(by_arm), controller_frame="local",
                initial_positions={a: by_arm[a].position if a in by_arm else (2., 0., .122) for a in ARMS},
                manager_workspace_overrides=workspaces, conveyor_speed_m_s=sample.speed,
                initial_roll_s=sample.roll, s1_tuning={a: {"pace_scale": 1.5} for a in ARMS},
                vertical_lift_ik={"arm_a": False, "arm_b": True},
                phase_pace_scales={"arm_a": {2: 1.5}, "arm_b": {1: 1.5, 2: 1.75}},
                withdraw_during_settle=True, stop_after_phase=endpoint, **extra)


def signals(sim, aid, bid):
    arm = sim.arms[aid]
    prefix = arm["prefix"]
    ids = {sim.model.body(prefix + side + "_finger").id: index
           for index, side in enumerate(("left", "right"))}
    ball = sim.model.body(bid).id
    geom_bodies = sim.model.geom_bodyid
    forces = np.zeros((2, 2))
    contact = np.zeros(2)
    wrench = np.zeros(6)
    for index in range(sim.data.ncon):
        c = sim.data.contact[index]
        left, right = geom_bodies[c.geom1], geom_bodies[c.geom2]
        other = right if left == ball else left if right == ball else -1
        if other in ids:
            finger = ids[other]
            contact[finger] = 1
            mujoco.mj_contactForce(sim.model, sim.data, index, wrench)
            forces[finger] += (abs(wrench[0]), np.linalg.norm(wrench[1:3]))
    return forces, contact


def observe(sim, aid, bid, color, state):
    arm = sim.arms[aid]
    prefix = arm["prefix"]
    _, rot = pair._base_frame(sim, aid)
    inv = rot.T
    grip = sim.grip_position(aid)
    ball = sim.data.body(bid).xpos
    gv = pair._site_velocity(sim, aid)
    bv = pair._body_velocity(sim, bid)
    phase = state["phase"]
    t = float(sim.data.time)
    old_gv, old_t = state.get("observation_history", (gv, t))
    accel = (gv-old_gv)/max(t-old_t, sim.dt)
    state["observation_history"] = (gv, t)
    orientation = inv @ sim.data.site(arm["grip_id"]).xmat.reshape(3, 3)
    fingers = [sim.data.joint(prefix + f"finger_joint{i}") for i in (1, 2)]
    forces, contact = signals(sim, aid, bid)
    destination = sim.data.site(pair.BIN_SITE[aid][color]).xpos + [0., 0., .12]
    if phase == 0:
        destination = ball + [0., 0., .09 if np.linalg.norm((ball-grip)[:2]) > .012 else .001]
    elif phase == 1:
        destination = ball + [0., 0., .125]
    delta = destination-grip
    start_t = state["phase_times"]["start"]
    progress = (phase + np.clip(1. - np.linalg.norm(delta)/.65, 0., 1.))/5.
    out = np.r_[inv@(ball-grip)/.2, inv@(bv-gv)/.20, inv@gv/.50, inv@accel/10.,
                orientation[:, :2].ravel(), [joint.qpos[0]/.04 for joint in fingers],
                [joint.qvel[0]/.2 for joint in fingers], forces.ravel()/8., contact,
                sim.joint_positions(aid)/np.pi, sim.data.qvel[arm["vadr"]]/2.2,
                inv@delta/.5, np.linalg.norm(delta)/.65, progress, np.eye(5)[phase],
                (t-start_t)/10., state["contact_s"]/.25,
                arm["gripper_command"]/255., state.get("residual_pace", 1.),
                state.get("last_residual", np.zeros(len(ACTION_NAMES)))]
    return np.clip(out, -10., 10.).astype(np.float32)


def feedback(sim, aid, bid, color, state):
    """Conservative, arm-local intercept and entry feedback."""
    a = np.zeros(len(ACTION_NAMES))
    ball = sim.data.body(bid).xpos
    grip = sim.grip_position(aid)
    rel = ball - grip
    _, rot = pair._base_frame(sim, aid)
    if state["phase"] == 0:
        a[8] = .85
        a[7] = .7
        if np.linalg.norm(rel[:2]) < .018:
            a[:2] = np.clip((rot.T @ rel)[:2]/.018, -.5, .5)
            a[6] = .20
        a[11] = .35
    elif state["phase"] == 1:
        a[9] = -.12
    elif state["phase"] == 2:
        a[9] = -.45
        a[2] = .12
    return a


class GraspEnv(gym.Env):
    """Run the original loop incrementally from an independent physical inlet."""
    ACTION_REPEAT = 3

    def __init__(self, seed=4264, stage=0, time_weight=.25, prior=feedback, moving_retreat=False):
        super().__init__()
        self.action_space = gym.spaces.Box(-1., 1., (len(ACTION_NAMES),), np.float32)
        self.observation_space = gym.spaces.Box(-10., 10., (68,), np.float32)
        self.rng = np.random.default_rng(seed)
        self.episode = None
        self.stage = stage
        self.time_weight = time_weight
        self.prior = prior
        self.moving_retreat = moving_retreat
        self.last_result = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.close()
        _, speed, endpoint = STAGES[self.stage]
        if self.stage >= 5:
            speed = float(self.rng.choice(CONDITIONS))
        aid = str(self.rng.choice(ARMS)) if self.stage == 6 else "arm_b"
        color = str(self.rng.choice(COLORS))
        self.start = (options or {}).get("start") or make_start(
            "train", int(self.rng.integers(10000)), aid, color, speed)
        retreat = ({"arm_b": MOVING_ARM_B_RETREAT}
                   if self.moving_retreat and self.start.arm == "arm_b" and self.start.speed else {})
        self.episode = pair.pair_episode_steps(**rollout_options(
            [self.start], endpoint=endpoint, interactive=True, retreat_offsets_m=retreat))
        self.sim, self.states = next(self.episode)
        self.aid = self.start.arm
        self.bid = pair.BALL_IDS[self.aid]
        self.state = self.states[self.aid]
        self.last_result = None
        self.action = np.zeros(len(ACTION_NAMES))
        self.progress = 0.
        self.grasp_credit = 0.
        self.sim_start = float(self.sim.data.time)
        return self._obs(), {"seed": self.start.seed}

    def _obs(self):
        return observe(self.sim, self.aid, self.bid, self.start.color, self.state)

    def compose_action(self, action):
        baseline = (self.prior(self.sim, self.aid, self.bid, self.start.color, self.state)
                    if self.prior is not None else np.zeros(len(ACTION_NAMES)))
        return np.clip(baseline + .45*action, -1., 1.)

    def step(self, action):
        if self.episode is None:
            raise RuntimeError("reset before stepping")
        action = np.asarray(action, dtype=float)
        if action.shape != self.action_space.shape or not np.isfinite(action).all():
            raise ValueError("invalid action")
        action = np.clip(action, -1., 1.)
        start_s = float(self.sim.data.time)
        slip_penalty = 0.
        grasp_delta = 0.
        failure = False
        for _ in range(self.ACTION_REPEAT):
            phase = self.state["phase"]
            command = self.compose_action(action)
            if phase <= 2:
                _, contact = signals(self.sim, self.aid, self.bid)
                relv = pair._body_velocity(self.sim, self.bid) - pair._site_velocity(self.sim, self.aid)
                dt = pair.DECISION_STEPS*self.sim.dt
                if contact.all():
                    slip = min(1., np.linalg.norm(relv)/.15)
                    slip_penalty += .30*slip*dt
                    credit = max(self.grasp_credit, 1.-slip)
                    grasp_delta += credit-self.grasp_credit
                    self.grasp_credit = credit
            try:
                self.episode.send({self.aid: command})
            except StopIteration as end:
                self.last_result = end.value
                self.episode = None
                failure = not self.last_result["success"]
                break
        obs = self._obs()
        # Monotone progress and bounded grasp credit prevent loops from
        # collecting reward while the time penalty uses the physical clock.
        progress = max(self.progress, float(obs[46]))
        elapsed = float(self.sim.data.time-start_s)
        reward = (2.*(progress-self.progress) + .35*grasp_delta -
                  self.time_weight*elapsed - slip_penalty -
                  .007*float(np.mean(action**2 + (action-self.action)**2)))
        self.progress = progress
        self.action = action
        if self.last_result is not None:
            reward += -90. if failure else 45.
        return obs, float(reward), self.last_result is not None, False, {
            "result": self.last_result, "elapsed_s": float(self.sim.data.time-self.sim_start)}

    def close(self):
        if self.episode is not None:
            self.episode.close()
            self.episode = None


