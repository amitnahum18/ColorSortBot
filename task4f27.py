"""Task 4F.27 continuous operation primitives.

The stream has no planned end and keeps only bounded scheduler state.  Physical
feeders should acquire a reusable body slot only after a verified discharge.
This module deliberately does not construct an unbounded list of tickets.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Callable, Iterable

import numpy as np


STATUSES = ("WAITING", "AVAILABLE", "RESERVED", "PICKING", "HELD",
            "SORTING", "SORTED", "DISCHARGED", "MISSED", "FAILED", "RECOVERY")
ARM_MODES = ("IDLE", "ASSIGNED", "APPROACH", "GRASP", "LIFT", "CARRY",
             "RELEASE", "RETURN", "RECOVERY", "SAFE_STOP")


@dataclass(frozen=True)
class StreamTicket:
    """One ticket generated on demand; sequence is never reused."""
    sequence: int
    ball_id: str
    color: str
    arrival_time_s: float
    position_xyz_m: tuple[float, float, float]


class InfiniteTicketSource:
    """Deterministic infinite stream with bounded pending queue/backpressure."""
    def __init__(self, *, interval_s: float = .75, seed: int = 0,
                 colors: tuple[str, ...] = ("blue", "green", "red"),
                 mode: str = "fixed", jitter_s: float = 0., burst_size: int = 4,
                 burst_gap_s: float = .2, max_pending: int = 64,
                 position=(.34, -.08, .122)):
        if interval_s <= 0 or jitter_s < 0 or jitter_s >= interval_s:
            raise ValueError("invalid stream interval/jitter")
        if mode not in {"fixed", "random", "burst", "availability"}:
            raise ValueError("unsupported feed mode")
        if not colors or any(c not in ("blue", "green", "red") for c in colors):
            raise ValueError("colors must be blue/green/red")
        if burst_size < 1 or max_pending < 1:
            raise ValueError("burst_size and max_pending must be positive")
        self.interval_s, self.jitter_s, self.mode = interval_s, jitter_s, mode
        self.burst_size, self.burst_gap_s = burst_size, burst_gap_s
        self.max_pending, self.colors = max_pending, tuple(colors)
        self.position = tuple(map(float, position))
        self.rng = np.random.default_rng(seed)
        self.sequence = 0
        self.next_time = 0.
        self.pending: deque[StreamTicket] = deque()
        self.events = deque(maxlen=2048)
        self._burst_index = 0
        self.backpressured = False

    def _next_arrival(self, now: float, available: bool) -> float:
        if self.mode == "availability" and not available:
            return math.inf
        if self.mode == "burst":
            dt = self.burst_gap_s if self._burst_index % self.burst_size else self.interval_s
            self._burst_index += 1
        else:
            dt = self.interval_s
        if self.mode == "random" and self.jitter_s:
            dt += float(self.rng.uniform(-self.jitter_s, self.jitter_s))
        return max(now, self.next_time) + dt

    def _make_ticket(self, arrival: float) -> StreamTicket:
        seq = self.sequence
        self.sequence += 1
        return StreamTicket(seq, f"ticket_{seq:012d}",
            self.colors[int(self.rng.integers(0, len(self.colors)))], float(arrival), self.position)

    def admit(self, now_s: float, *, physical_slots_free: int,
              system_available: bool = True) -> list[StreamTicket]:
        """Generate due arrivals and admit as many as both buffers can hold."""
        if not math.isfinite(now_s) or now_s < 0 or physical_slots_free < 0:
            raise ValueError("invalid time or free-slot count")
        # Only create tickets when there is bounded queue space.  A test may
        # stop after any sequence without changing operational semantics.
        while self.next_time <= now_s and len(self.pending) < self.max_pending:
            ticket = self._make_ticket(max(0., self.next_time))
            self.pending.append(ticket)
            self.events.append({"time_s": now_s, "event": "ticket_created",
                                "ticket_id": ticket.ball_id})
            self.next_time = self._next_arrival(self.next_time, system_available)
            if not math.isfinite(self.next_time):
                break
        room = min(physical_slots_free, len(self.pending))
        admitted = [self.pending.popleft() for _ in range(room)]
        blocked = bool(self.pending) or (len(self.pending) >= self.max_pending)
        if blocked != self.backpressured:
            self.backpressured = blocked
            self.events.append({"time_s": now_s, "event": "backpressure_on" if blocked else "backpressure_off",
                                "pending": len(self.pending), "free_slots": physical_slots_free})
        return admitted


class BoundedLifecycle:
    """Bounded active-state manager; durable events are streamed to a sink."""
    def __init__(self, *, max_active: int, event_sink: Callable[[dict], None] | None = None,
                 recent_events: int = 256):
        if max_active < 1:
            raise ValueError("max_active must be positive")
        self.max_active = max_active
        self.active: dict[str, dict] = {}
        self.recent = deque(maxlen=recent_events)
        self.event_sink = event_sink
        self.counts = {name: 0 for name in STATUSES}
        self.total_created = self.total_dispatched = 0
        self.high_water = 0

    def _log(self, event: dict) -> None:
        self.recent.append(event)
        if self.event_sink:
            self.event_sink(event)

    def add(self, ticket: StreamTicket, physical_slot: int, now_s: float) -> None:
        if ticket.ball_id in self.active or len(self.active) >= self.max_active:
            raise RuntimeError("duplicate ticket or active pool capacity reached")
        rec = {"ticket": ticket, "slot": int(physical_slot), "status": "AVAILABLE",
               "owner": None, "entered_s": float(now_s), "retries": 0}
        self.active[ticket.ball_id] = rec
        self.counts["AVAILABLE"] += 1
        self.total_created += 1
        self.high_water = max(self.high_water, len(self.active))
        self._log({"time_s": now_s, "ticket_id": ticket.ball_id,
                   "slot": physical_slot, "status": "AVAILABLE"})

    def transition(self, ticket_id: str, status: str, now_s: float, **details) -> None:
        if status not in STATUSES or ticket_id not in self.active:
            raise RuntimeError(f"invalid lifecycle transition: {ticket_id} -> {status}")
        rec = self.active[ticket_id]
        old = rec["status"]
        self.counts[old] = max(0, self.counts[old] - 1)
        self.counts[status] += 1
        rec.update(status=status, **details)
        self._log({"time_s": float(now_s), "ticket_id": ticket_id,
                   "slot": rec["slot"], "from": old, "status": status, **details})
        if status == "DISCHARGED":
            self.total_dispatched += 1
            del self.active[ticket_id]


class RecoveryWatchdog:
    """Finite retry budget and explicit safe-stop classification."""
    def __init__(self, max_retries: int = 2, timeout_s: float = 45.):
        if max_retries < 0 or timeout_s <= 0:
            raise ValueError("invalid watchdog policy")
        self.max_retries, self.timeout_s = max_retries, timeout_s
        self.failures = deque(maxlen=512)

    def decide(self, *, ticket_id: str, reason: str, retries: int,
               elapsed_s: float, safety_fault: bool = False) -> str:
        if safety_fault:
            action = "SAFE_STOP"
        elif elapsed_s > self.timeout_s or retries >= self.max_retries:
            action = "QUARANTINE"
        else:
            action = "RETRY_ONCE"
        self.failures.append({"ticket_id": ticket_id, "reason": reason,
                              "elapsed_s": elapsed_s, "retries": retries,
                              "action": action})
        return action


class ReusableBodyPool:
    """Fixed set of compiled MuJoCo free bodies with audited reuse rules.

    A slot becomes reusable only after its ticket has been marked DISCHARGED
    by the physical outfeed verifier.  Sorting into a bin is not sufficient.
    """
    def __init__(self, slots: Iterable[str]):
        names = tuple(slots)
        if not names or len(set(names)) != len(names):
            raise ValueError("pool must contain unique physical body names")
        self.free = deque(names)
        self.owned: dict[str, str] = {}
        self.discharge_verified: set[str] = set()
        self.high_water = 0

    def acquire(self, ticket_id: str) -> str | None:
        if ticket_id in self.owned.values():
            raise RuntimeError("ticket already owns a physical body")
        if not self.free:
            return None
        body = self.free.popleft()
        self.owned[body] = ticket_id
        self.high_water = max(self.high_water, len(self.owned))
        return body

    def verify_discharge(self, body: str, ticket_id: str, *, outside_bin: bool,
                         on_outfeed: bool, speed_m_s: float) -> None:
        if self.owned.get(body) != ticket_id:
            raise RuntimeError("discharge does not match active body ownership")
        if not outside_bin or not on_outfeed or not math.isfinite(speed_m_s) or speed_m_s >= .025:
            raise RuntimeError("physical outfeed verification failed; body remains owned")
        self.discharge_verified.add(body)

    def release(self, body: str, ticket_id: str) -> None:
        if self.owned.get(body) != ticket_id or body not in self.discharge_verified:
            raise RuntimeError("body reuse blocked until verified physical discharge")
        del self.owned[body]
        self.discharge_verified.remove(body)
        self.free.append(body)

    @property
    def free_count(self) -> int:
        return len(self.free)


class ArmFleetManager:
    """N-arm, one-ticket-per-arm dispatcher with color capabilities and fair load."""
    def __init__(self, arm_ids: Iterable[str], color_capabilities=None):
        arms = tuple(dict.fromkeys(str(a) for a in arm_ids))
        if not arms:
            raise ValueError("at least one arm is required")
        self.arm_ids = arms
        self.colors = {a: set((color_capabilities or {}).get(a, ("blue", "green", "red")))
                       for a in arms}
        self.inflight = {a: 0 for a in arms}
        self.assigned = {a: 0 for a in arms}
        self.completed = {a: 0 for a in arms}
        self.owner_by_ticket = {}
        self._cursor = 0

    def assign(self, ticket_id: str, color: str, preferred_arm: str | None = None) -> str:
        if ticket_id in self.owner_by_ticket:
            raise RuntimeError(f"duplicate ticket assignment: {ticket_id}")
        eligible = [a for a in self.arm_ids if self.inflight[a] == 0 and color in self.colors[a]]
        if preferred_arm in eligible:
            arm = preferred_arm
        elif eligible:
            order = {a: (i - self._cursor) % len(self.arm_ids) for i, a in enumerate(self.arm_ids)}
            arm = min(eligible, key=lambda a: (self.inflight[a], self.assigned[a], order[a]))
        else:
            raise RuntimeError(f"no available arm can sort {color}")
        self.owner_by_ticket[ticket_id] = arm
        self.inflight[arm] += 1
        self.assigned[arm] += 1
        self._cursor = (self.arm_ids.index(arm) + 1) % len(self.arm_ids)
        return arm

    def complete(self, ticket_id: str) -> str:
        try:
            arm = self.owner_by_ticket.pop(ticket_id)
        except KeyError as exc:
            raise RuntimeError(f"ticket has no active arm owner: {ticket_id}") from exc
        self.inflight[arm] -= 1
        self.completed[arm] += 1
        return arm

    def snapshot(self):
        return {a: {"inflight": self.inflight[a], "assigned": self.assigned[a],
                    "completed": self.completed[a], "colors": sorted(self.colors[a])}
                for a in self.arm_ids}


class BinOwnershipManager:
    """Generic exclusive bin reservation table, independent of arm count."""
    def __init__(self, bin_ids: Iterable[str]):
        self.bin_ids = tuple(dict.fromkeys(str(b) for b in bin_ids))
        if not self.bin_ids:
            raise ValueError("at least one bin is required")
        self.owner_by_bin = {}
        self.bin_by_ticket = {}

    def reserve(self, ticket_id: str, bin_id: str):
        if bin_id not in self.bin_ids or ticket_id in self.bin_by_ticket:
            raise RuntimeError("invalid or duplicate bin reservation")
        if bin_id in self.owner_by_bin:
            raise RuntimeError(f"bin already reserved: {bin_id}")
        self.owner_by_bin[bin_id] = ticket_id
        self.bin_by_ticket[ticket_id] = bin_id

    def release(self, ticket_id: str):
        if ticket_id not in self.bin_by_ticket:
            raise RuntimeError(f"ticket has no reserved bin: {ticket_id}")
        bin_id = self.bin_by_ticket.pop(ticket_id)
        del self.owner_by_bin[bin_id]
        return bin_id


class WorkspaceConflictManager:
    """Conservative N-arm swept-AABB conflict arbiter for planned task volumes."""
    def __init__(self, arm_ids: Iterable[str]):
        self.arm_ids = tuple(dict.fromkeys(str(a) for a in arm_ids))
        if not self.arm_ids:
            raise ValueError("at least one arm is required")
        self.active = {}
        self.block_count = 0

    @staticmethod
    def _overlap(a, b):
        alo, ahi = (np.asarray(v, float) for v in a)
        blo, bhi = (np.asarray(v, float) for v in b)
        if any(x.shape != (3,) for x in (alo, ahi, blo, bhi)) or np.any(alo >= ahi) or np.any(blo >= bhi):
            raise ValueError("swept AABBs must be ordered XYZ bounds")
        return bool(np.all(alo < bhi) and np.all(blo < ahi))

    def reserve(self, arm_id: str, ticket_id: str, swept_aabb):
        if arm_id not in self.arm_ids or arm_id in self.active:
            raise RuntimeError("unknown or already occupied arm")
        if any(ticket_id == rec["ticket_id"] for rec in self.active.values()):
            raise RuntimeError("ticket already has a workspace reservation")
        for other, rec in self.active.items():
            if self._overlap(swept_aabb, rec["swept_aabb"]):
                self.block_count += 1
                raise RuntimeError(f"workspace overlap: {arm_id} conflicts with {other}")
        self.active[arm_id] = {"ticket_id": ticket_id, "swept_aabb": swept_aabb}

    def release(self, arm_id: str, ticket_id: str):
        rec = self.active.get(arm_id)
        if not rec or rec["ticket_id"] != ticket_id:
            raise RuntimeError("workspace release does not match reservation owner")
        del self.active[arm_id]

