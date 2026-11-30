"""Continuous-feed bookkeeping for Task 4F.26.

The module defines deterministic feed tickets and a generic exclusive-ownership
task manager. The physical inlet backend in task4f26a4_feeder translates
emitted tickets into distinct MuJoCo balls in a persistent simulation.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Iterable

import numpy as np


class BallStatus(str, Enum):
    SCHEDULED = "SCHEDULED"
    WAITING = "WAITING"
    ASSIGNED = "ASSIGNED"
    SORTED = "SORTED"
    MISSED = "MISSED"
    ERROR = "ERROR"


@dataclass(frozen=True)
class FeederConfig:
    count: int
    interval_s: float
    conveyor_speed_m_s: float
    colors: tuple[str, ...] = ("blue", "green", "red")
    seed: int = 0
    start_time_s: float = 0.0
    arrival_jitter_s: float = 0.0
    feed_x_m: float = 0.16
    feed_y_m: float = -0.08
    feed_z_m: float = 0.122
    max_on_belt: int = 1
    ball_radius_m: float = 0.022
    clearance_m: float = 0.002

    def __post_init__(self) -> None:
        if self.count < 1 or self.max_on_belt < 1:
            raise ValueError("count and max_on_belt must be positive")
        if not self.colors or any(c not in {"blue", "green", "red"} for c in self.colors):
            raise ValueError("colors must be a non-empty subset of blue/green/red")
        vals = (self.interval_s, self.conveyor_speed_m_s, self.start_time_s,
                self.arrival_jitter_s, self.feed_x_m, self.feed_y_m, self.feed_z_m,
                self.ball_radius_m, self.clearance_m)
        if not all(math.isfinite(float(v)) for v in vals):
            raise ValueError("feeder values must be finite")
        if self.interval_s <= 0 or self.conveyor_speed_m_s < 0 or self.arrival_jitter_s < 0:
            raise ValueError("interval must be positive; speed and jitter non-negative")
        if self.arrival_jitter_s >= self.interval_s:
            raise ValueError("arrival jitter must be smaller than the nominal interval")
        min_gap_s = self.interval_s - self.arrival_jitter_s
        if self.conveyor_speed_m_s > 0:
            spatial_gap = self.conveyor_speed_m_s * min_gap_s
            required = 2 * self.ball_radius_m + self.clearance_m
            if spatial_gap < required:
                raise ValueError(
                    f"feed gap is physically overlapping: {spatial_gap:.4f}m < {required:.4f}m")


@dataclass(frozen=True)
class FeedTicket:
    ball_id: str
    sequence: int
    color: str
    arrival_time_s: float
    position_xyz_m: tuple[float, float, float]


@dataclass
class BallRecord:
    ball_id: str
    color: str
    arrival_time_s: float
    target_bin: str
    status: BallStatus = BallStatus.WAITING
    owner_arm_id: str | None = None
    outcome_time_s: float | None = None
    outcome_reason: str | None = None


@dataclass
class ArmRecord:
    arm_id: str
    available: bool = True
    mode: str = "IDLE"
    ball_id: str | None = None
    estimated_finish_s: float = 0.0


class ContinuousFeeder:
    """Seeded, time-based feeder schedule with live-capacity back-pressure."""

    def __init__(self, config: FeederConfig):
        self.config = config
        rng = np.random.default_rng(config.seed)
        colors = [config.colors[i % len(config.colors)] for i in range(config.count)]
        rng.shuffle(colors)
        jitter = rng.uniform(-config.arrival_jitter_s, config.arrival_jitter_s,
                             size=config.count) if config.arrival_jitter_s else np.zeros(config.count)
        times = [config.start_time_s]
        for i in range(1, config.count):
            times.append(times[-1] + config.interval_s + float(jitter[i]))
        self.tickets = [FeedTicket(
            ball_id=f"ball_{i:04d}", sequence=i, color=colors[i],
            arrival_time_s=float(times[i]),
            position_xyz_m=(config.feed_x_m, config.feed_y_m, config.feed_z_m),
        ) for i in range(config.count)]
        self.cursor = 0
        self.pending: list[FeedTicket] = []
        self.events: list[dict] = []

    def emit_due(self, now_s: float, live_ball_count: int) -> list[FeedTicket]:
        """Emit due tickets up to physical belt capacity; retain blocked tickets."""
        if not math.isfinite(now_s) or now_s < 0 or live_ball_count < 0:
            raise ValueError("now_s and live_ball_count must be non-negative")
        while (self.cursor < len(self.tickets) and
               self.tickets[self.cursor].arrival_time_s <= now_s + 1e-12):
            ticket = self.tickets[self.cursor]
            self.pending.append(ticket)
            self.cursor += 1
        room = max(0, self.config.max_on_belt - live_ball_count)
        emitted, self.pending = self.pending[:room], self.pending[room:]
        for ticket in emitted:
            self.events.append({"time_s": float(now_s), "event": "ball_fed",
                                "ball_id": ticket.ball_id, "color": ticket.color,
                                "scheduled_time_s": ticket.arrival_time_s})
        return emitted

    @property
    def done(self) -> bool:
        return self.cursor == len(self.tickets) and not self.pending


class ContinuousTaskManager:
    """Generic N-arm/N-ball ownership and lifecycle ledger."""

    def __init__(self, arm_ids: Iterable[str]):
        ids = tuple(arm_ids)
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("arm_ids must be non-empty and unique")
        self.arms = {arm_id: ArmRecord(arm_id) for arm_id in ids}
        self.balls: dict[str, BallRecord] = {}
        self.events: list[dict] = []

    def register(self, ticket: FeedTicket, target_bin: str | None = None) -> None:
        if ticket.ball_id in self.balls:
            raise ValueError(f"duplicate ball_id {ticket.ball_id}")
        self.balls[ticket.ball_id] = BallRecord(
            ticket.ball_id, ticket.color, ticket.arrival_time_s,
            target_bin or ticket.color)
        self.events.append({"time_s": ticket.arrival_time_s, "event": "registered",
                            "ball_id": ticket.ball_id, "color": ticket.color})

    def assign(self, ball_id: str, arm_id: str, now_s: float,
               feasible: bool = True, estimated_finish_s: float = 0.0) -> bool:
        if ball_id not in self.balls or arm_id not in self.arms:
            raise KeyError("unknown ball or arm")
        ball, arm = self.balls[ball_id], self.arms[arm_id]
        if ball.status != BallStatus.WAITING or ball.owner_arm_id is not None:
            raise ValueError("ball is not unowned and waiting")
        if not feasible or not arm.available or arm.ball_id is not None:
            self.events.append({"time_s": now_s, "event": "assignment_rejected",
                                "ball_id": ball_id, "arm_id": arm_id})
            return False
        ball.status, ball.owner_arm_id = BallStatus.ASSIGNED, arm_id
        arm.available, arm.mode, arm.ball_id = False, "TRACKING", ball_id
        arm.estimated_finish_s = float(estimated_finish_s)
        self.events.append({"time_s": now_s, "event": "assigned", "ball_id": ball_id,
                            "arm_id": arm_id})
        self._assert_invariants()
        return True

    def release_for_reassignment(self, ball_id: str, now_s: float, reason: str) -> None:
        ball = self.balls[ball_id]
        if ball.status != BallStatus.ASSIGNED or ball.owner_arm_id is None:
            raise ValueError("only an assigned ball can be released")
        arm = self.arms[ball.owner_arm_id]
        arm.ball_id, arm.mode, arm.available = None, "IDLE", True
        ball.owner_arm_id, ball.status = None, BallStatus.WAITING
        self.events.append({"time_s": now_s, "event": "assignment_released",
                            "ball_id": ball_id, "arm_id": arm.arm_id, "reason": reason})
        self._assert_invariants()

    def complete(self, ball_id: str, now_s: float) -> None:
        self._finish(ball_id, now_s, BallStatus.SORTED, "sorted")

    def mark_missed(self, ball_id: str, now_s: float, reason: str) -> None:
        if self.balls[ball_id].status == BallStatus.ASSIGNED:
            arm_id = self.balls[ball_id].owner_arm_id
            arm = self.arms[arm_id]
            arm.ball_id, arm.mode, arm.available = None, "IDLE", True
            self.balls[ball_id].owner_arm_id = None
        self._finish(ball_id, now_s, BallStatus.MISSED, reason)

    def _finish(self, ball_id: str, now_s: float, status: BallStatus, reason: str) -> None:
        ball = self.balls[ball_id]
        if ball.status not in (BallStatus.WAITING, BallStatus.ASSIGNED):
            raise ValueError("ball already has a terminal outcome")
        owner = ball.owner_arm_id
        if owner is not None:
            arm = self.arms[owner]
            arm.ball_id, arm.mode, arm.available = None, "IDLE", True
        ball.status, ball.owner_arm_id = status, None
        ball.outcome_time_s, ball.outcome_reason = float(now_s), reason
        self.events.append({"time_s": now_s, "event": reason, "ball_id": ball_id,
                            "arm_id": owner})
        self._assert_invariants()

    def _assert_invariants(self) -> None:
        owners = [b.owner_arm_id for b in self.balls.values() if b.owner_arm_id is not None]
        if len(owners) != len(set(owners)):
            raise AssertionError("one arm cannot own multiple balls")
        if len([b.ball_id for b in self.balls.values() if b.status == BallStatus.ASSIGNED]) != len(owners):
            raise AssertionError("assignment status/owner mismatch")
        for arm in self.arms.values():
            if arm.ball_id is None and not arm.available:
                raise AssertionError(f"unowned arm {arm.arm_id} is unavailable")
            if arm.ball_id is not None:
                ball = self.balls[arm.ball_id]
                if ball.owner_arm_id != arm.arm_id or ball.status != BallStatus.ASSIGNED:
                    raise AssertionError("arm and ball ownership do not agree")
