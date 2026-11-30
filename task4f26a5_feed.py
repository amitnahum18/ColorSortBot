"""Reuse the physical feeder in two-arm waves with placement capacity checks."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
import tempfile

import mujoco
import numpy as np

from task4f26 import ContinuousFeeder, ContinuousTaskManager, FeederConfig
from task4f26a4_feeder import physical_scene, run_feed
from task4f26a5 import ARMS, COLORS, OUT, START, case, pair, policy, read, table, write, rollout_options


def safe_retained(sim, row):
    inside, floor, speed = pair._inside_target(sim, row["ball_id"], row["arm"], row["color"])
    return bool(inside and floor and speed < .025)


def incoming_position(sim, arm, ticket):
    if arm == "arm_a":
        return ticket.position_xyz_m
    base_a, rot_a = pair._base_frame(sim, "arm_a")
    base_b, rot_b = pair._base_frame(sim, "arm_b")
    return base_b + rot_b @ rot_a.T @ (np.asarray(ticket.position_xyz_m)-base_a)


def balance_colors(feeder, seed):
    """Use each arm's six physical bins evenly without moving existing balls."""
    rng = np.random.default_rng(seed)
    sequence = {}
    for n, arm in enumerate(ARMS):
        arm_tickets = feeder.tickets[n::2]
        colors = [COLORS[i % len(COLORS)] for i in range(len(arm_tickets))]
        rng.shuffle(colors)
        for ticket, color in zip(arm_tickets, colors):
            sequence[ticket.sequence] = replace(ticket, color=color)
    feeder.tickets = [sequence[i] for i in range(len(feeder.tickets))]


def slot_for(sim, aid, color, previous):
    box = sim.data.site(pair.BIN_SITE[aid][color]).xpos[:2]
    parked = [sim.data.body(row["ball_id"]).xpos[:2].copy() for row in previous
              if row["arm"] == aid and row["color"] == color]
    # Corners first leave five viable positions for later arrivals.
    offsets = [(.047,.047), (-.047,-.047), (.047,-.047), (-.047,.047),
               (.047,0.), (-.047,0.), (0.,.047), (0.,-.047), (0.,0.)]
    if not parked:
        return offsets[0]
    choices = [(min(np.linalg.norm(box+offset-pos) for pos in parked), offset) for offset in offsets]
    separation, slot = max(choices)
    return slot if separation >= .044 else None


def simulate(count, seed, interval=.75, *, waves=True, slots=True, on_frame=None):
    feeder = ContinuousFeeder(FeederConfig(count, interval, 0., seed=seed,
        feed_x_m=.34, start_time_s=.10, max_on_belt=2 if waves else 1))
    balance_colors(feeder, seed)
    manager = ContinuousTaskManager(ARMS)
    rows, wave_data = [], []
    completed = {arm: None for arm in ARMS}
    arm_active = dict.fromkeys(ARMS, 0.)
    both = one = 0.
    max_queue = 0
    failure = None
    with tempfile.TemporaryDirectory(dir=OUT) as directory:
        scene = physical_scene(Path(directory)/"feeder.xml", count)
        from task4f24b import DualArmSimulation
        sim = DualArmSimulation(scene)
        width = 2 if waves else 1
        for cursor in range(0, count, width):
            group = feeder.tickets[cursor:cursor+width]
            ready_s = group[-1].arrival_time_s
            while sim.data.time + 1e-9 < ready_s:
                sim.step(1)
                if on_frame:
                    on_frame(sim, {}, len(rows), len(feeder.events), 0, {})
            now = float(sim.data.time)
            queue = sum(t.arrival_time_s <= now + 1e-9 for t in feeder.tickets[cursor:])
            max_queue = max(max_queue, queue)
            identifiers, offsets, starts = {}, {}, []
            for ticket in group:
                aid = ARMS[ticket.sequence % 2]
                if slots:
                    slot = slot_for(sim, aid, ticket.color, rows)
                    if slot is None:
                        failure = "no_clear_floor_slot"
                        break
                    offsets[aid] = slot
                position = incoming_position(sim, aid, ticket)
                start = replace(case("stationary", 500+ticket.sequence, aid, ticket.color, 0.),
                                position=tuple(position))
                starts.append(start)
                identifiers[aid] = ticket.ball_id
            if failure:
                break
            actual = feeder.emit_due(now, 0)
            if actual != group:
                raise RuntimeError("physical wave diverged from the feeder queue")
            for start, ticket in zip(starts, actual):
                joint = sim.data.joint(f"ball_joint_{ticket.sequence:04d}")
                joint.qpos[:] = [*start.position, 1., 0., 0., 0.]
                joint.qvel[:] = 0.
                sim.model.geom(f"ball_geom_{ticket.sequence:04d}").rgba[:] = pair.RGBA[ticket.color]
                manager.register(ticket)
                if not manager.assign(ticket.ball_id, start.arm, now):
                    raise RuntimeError("inlet ownership conflict")
            mujoco.mj_forward(sim.model, sim.data)
            start_count = sum(r["success"] for r in rows)
            frame = (lambda world, states: on_frame(world, states, start_count, len(feeder.events),
                                                    len(rows)-start_count, identifiers)) if on_frame else None
            result = pair.run_pair_episode(**rollout_options(starts, live_sim=sim,
                live_ball_ids=identifiers, live_drop_slots=offsets,
                residual_policy=policy(START), physics_frame=frame))
            end = float(sim.data.time)
            safety = {k: result[k] for k in ("safety_events", "collision_events", "predicted_path_stop")}
            active = []
            for start, ticket in zip(starts, actual):
                arm = start.arm
                arm_result = result["arms"][arm]
                durations = arm_result["phase_times_s"]
                event_times = [e["time_s"] for e in result["events"]
                               if e.get("arm_id") == arm and e.get("event") == "grasp_lost"]
                done = now+durations["cycle"] if durations["cycle"] is not None else min(event_times+[end])
                active.append(done-now)
                arm_active[arm] += done-now
                if arm_result["success"]:
                    manager.complete(ticket.ball_id, done)
                else:
                    manager.mark_missed(ticket.ball_id, done, arm_result["failure"])
                    failure = arm_result["failure"]
                rows.append(dict(requested=count, seed=seed, interval_s=interval, mode="two_arm_wave" if waves else "serial",
                    sequence=ticket.sequence, arm=arm, color=ticket.color, ball_id=ticket.ball_id,
                    success=arm_result["success"], failure=arm_result["failure"], safety=any(safety.values()),
                    safety_detail=safety, scheduled_s=ticket.arrival_time_s, feed_s=now,
                    queue_before_feed=queue, queue_wait_s=now-ticket.arrival_time_s, assignment_s=now,
                    next_task_gap_s=None if completed[arm] is None else now-completed[arm],
                    completed_s=done, cycle_s=durations["cycle"], slot=offsets.get(arm), reset_count=0,
                    **{k:v for k,v in durations.items() if k != "cycle"}))
                completed[arm] = done
            if any(safety.values()):
                failure = failure or "safety_stop"
            both += min(active) if len(active) == 2 else 0.
            one += max(active)-(min(active) if len(active) == 2 else 0.)
            wave_data.append(dict(start_s=now, end_s=end, arms=list(identifiers), queue=queue))
            if failure:
                break
        for row in rows:
            row["retained"] = safe_retained(sim, row)
        duration = float(sim.data.time)
    sorted_count = sum(r["success"] and r["retained"] for r in rows)
    metrics = dict(requested=count, seed=seed, interval_s=interval, mode="two_arm_wave" if waves else "serial",
        planned_rate_min=60/interval, admitted=len(rows), failure=failure,
        sorted=sorted_count, misses=len(rows)-sorted_count, unfed=count-len(rows), max_queue=max_queue,
        sim_s=duration, actual_admissions_min=60*len(rows)/duration,
        throughput=60*sorted_count/duration, success=sorted_count==count and not failure,
        mean_queue_wait_s=float(np.mean([r["queue_wait_s"] for r in rows])) if rows else 0.,
        arm_a_utilization=arm_active["arm_a"]/duration, arm_b_utilization=arm_active["arm_b"]/duration,
        both_active_s=both, one_active_s=one, idle_s=max(0.,duration-both-one),
        safety_events=sum(r["safety"] for r in rows), resets=0)
    return rows, metrics, wave_data, feeder.events, manager.events


def persist(run, label):
    rows, metrics, waves, feeds, manager = run
    write(f"feed_{label}.json", dict(rows=rows, metrics=metrics, waves=waves, feed=feeds, manager=manager))
    print(label, metrics, flush=True)


def feeder_jobs(items, workers=2):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        waiting = {pool.submit(simulate, n, seed, interval, waves=waves, slots=slots): label
                   for label,n,seed,interval,waves,slots in items}
        results = {}
        for future in as_completed(waiting):
            label = waiting[future]
            results[label] = future.result()
            persist(results[label], label)
    return results


def run_suite():
    seeds = (4284100, 4284137)
    original, feeds, ownership = run_feed(10, OUT)
    table("original_feeder_replay.csv", original)
    write("original_feeder_replay.json", dict(sorted=sum(r["success"] and r["retained_in_bin"] for r in original),
        fed=len(original), checkpoints_moving_only=True, final_s=original[-1]["end_s"]))
    if not all(r["success"] and r["retained_in_bin"] for r in original) or len(original) != 10:
        raise RuntimeError("the original ten-ball regression failed")
    results = {}
    for size in (10,20,30,50):
        cases = [(f"{size}_{seed}", size, seed,.75,True,True) for seed in seeds]
        level = feeder_jobs(cases)
        results.update(level)
        summarize()
        if not all(run[1]["success"] for run in level.values()):
            break
    if all(results.get(f"10_{seed}", (None, {}))[1].get("success") for seed in seeds):
        for interval in (.66,.58):
            runs = feeder_jobs([(f"rate_{interval}_{seed}",10,seed,interval,True,True) for seed in seeds])
            summarize()
            if not all(run[1]["success"] for run in runs.values()):
                break


def summarize():
    import json
    groups = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(OUT.glob("feed_*.json"))]
    metrics = [group["metrics"] for group in groups]
    table("sequential_sorting_results.csv", [r for group in groups for r in group["rows"]])
    table("feeder_rate_sweep.csv", metrics)
    table("arm_utilization.csv", [{key: m[key] for key in (
        "requested", "seed", "interval_s", "mode", "arm_a_utilization", "arm_b_utilization",
        "both_active_s", "one_active_s", "idle_s", "sim_s")} for m in metrics])
    write("feeder_summary.json", metrics)
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("suite", "pilot", "serial", "capacity", "summarize"))
    args = parser.parse_args()
    if args.mode == "pilot":
        feeder_jobs([("pilot_two",2,4284099,.75,True,True)])
        summarize()
    elif args.mode == "suite":
        run_suite()
    elif args.mode == "serial":
        feeder_jobs([(f"serial_10_{seed}",10,seed,.75,False,True) for seed in (4284100,4284137)])
    elif args.mode == "capacity":
        for interval in (4.2, 3.696, 3.25248):
            runs = feeder_jobs([(f"capacity_{interval}_{seed}",10,seed,interval,True,True)
                               for seed in (4284100,4284137)])
            if not all(run[1]["success"] for run in runs.values()):
                break
    else:
        summarize()


if __name__ == "__main__":
    main()
