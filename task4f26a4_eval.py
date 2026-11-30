"""Evaluation, plots and frame-accurate MuJoCo evidence for Task 4F.26A.4."""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import csv
import json
from math import ceil
import os
from pathlib import Path

import numpy as np

from task4f26a4 import (OUT, aggregate, candidate_policy, matrix, policy_for,
                        save_csv, save_json, trial)
from task4f26a4_env import (ARMS, COLORS, CONDITIONS, MOVING_ARM_B_RETREAT, STAGES,
                            feedback, make_start, pair,
                            rollout_options, signals)
from task4f26a4_feeder import run_feed

MODELS = {}


def moving_only(policy):
    def conditional(sim, aid, bid, color, state):
        belt_speed = float(sim.data.actuator("conveyor_drive").ctrl[0])
        return policy(sim, aid, bid, color, state) if abs(belt_speed) > 1e-8 else None
    return conditional


def minimal_timing(sim, aid, bid, color, state):
    """Preserve intercept and carry commands while testing quicker handoff."""
    phase = state["phase"]
    if phase == 2:
        return None
    action = np.zeros(12)
    action[11] = .85 if phase == 0 else 0.
    action[9] = .75 if phase == 1 else 0.
    return action


def resolver(name):
    name = name.removesuffix("_detour")
    if name == "4F.25D":
        return None
    if name == "feedback":
        return moving_only(feedback)
    if name == "timing_and_pace":
        return moving_only(candidate_policy)
    if name == "minimal_timing":
        return moving_only(minimal_timing)
    if name not in MODELS:
        import torch
        from stable_baselines3 import PPO
        torch.set_num_threads(1)
        blend = name.startswith("blend_")
        checkpoint = name.removeprefix("blend_")
        residual = policy_for(PPO.load(OUT/"checkpoints"/checkpoint, device="cpu"))
        if blend:
            def blended(sim, aid, bid, color, state):
                candidate = residual(sim, aid, bid, color, state)
                if candidate is None:
                    return None
                prior = minimal_timing(sim, aid, bid, color, state)
                return .40*candidate if prior is None else .60*prior + .40*candidate
            MODELS[name] = blended
        else:
            MODELS[name] = residual
    return MODELS[name]


def detour_options(starts, name):
    if name.endswith("_detour") and any(s.arm == "arm_b" and s.speed for s in starts):
        return {"retreat_offsets_m": {"arm_b": MOVING_ARM_B_RETREAT}}
    return {}


def run_job(job):
    starts, candidate, episode = job
    return [dict(episode=episode, **r) for r in trial(
        starts, candidate, resolver(candidate), **detour_options(starts, candidate))]


def evaluate(jobs, filename, workers):
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for batch in pool.map(run_job, jobs, chunksize=2):
            rows.extend(batch)
            if len(rows) % 6 == 0:
                save_csv(filename, rows)
    save_csv(filename, rows)
    return rows


def stationary(workers):
    starts = matrix("stationary", ARMS, 3, (0.,))
    rows = evaluate([([s], "4F.25D", i) for i, s in enumerate(starts)],
                    "stationary_regression.csv", workers)
    print("Stationary", {a: sum(r["success"] for r in rows if r["arm"] == a) for a in ARMS}, flush=True)
    return rows


def stationary_parity(candidate, workers):
    with (OUT/"stationary_regression.csv").open(encoding="utf-8-sig", newline="") as stream:
        baseline = {int(r["seed"]): r for r in csv.DictReader(stream)}
    starts = matrix("stationary", ARMS, 3, (0.,))
    trials = evaluate([([start], candidate, i) for i, start in enumerate(starts)],
                      "stationary_candidate_regression.csv", workers)
    matched = []
    for result in trials:
        reference = baseline[result["seed"]]
        same_outcome = result["success"] == (reference["success"] == "True")
        same_safety = result["safety"] == (reference["safety"] == "True")
        same_elapsed = abs(result["elapsed_s"]-float(reference["elapsed_s"])) <= .001
        matched.append(same_outcome and same_safety and same_elapsed)
    save_json("stationary_parity.json", {"pairs": len(matched), "matched": sum(matched),
                                        "candidate": candidate, "equivalent": all(matched)})
    print("Stationary paired parity", sum(matched), len(matched), flush=True)


def reference_comparison(workers):
    starts = matrix("validation", ("arm_b",), 2, CONDITIONS)
    names = ("4F.25D", "feedback", "timing_and_pace")
    data = evaluate([([s], n, i) for i, s in enumerate(starts) for n in names],
                    "reference_full_cycle_comparison.csv", workers)
    save_json("reference_full_cycle_comparison.json", data)
    for name in names:
        print(aggregate([r for r in data if r["candidate"] == name], name), flush=True)


def detour_pilot(workers):
    starts = [make_start("validation", i, "arm_b", color, .020)
              for i, color in ((211, "green"), (220, "red"), (210, "green"), (200, "blue"))]
    names = ("4F.25D_detour", "timing_and_pace_detour")
    results = evaluate([([start], name, i) for i, start in enumerate(starts) for name in names],
                       "retreat_pilot.csv", workers)
    for name in names:
        summary = aggregate([r for r in results if r["candidate"] == name], name)
        print(summary, flush=True)


def detour_comparison(workers):
    starts = matrix("validation", ("arm_b",), 2, CONDITIONS)
    names = ("4F.25D_detour", "timing_and_pace_detour", "minimal_timing_detour")
    data = evaluate([([s], n, i) for i, s in enumerate(starts) for n in names],
                    "retreat_full_cycle_comparison.csv", workers)
    save_json("retreat_full_cycle_comparison.json", data)
    for name in names:
        print(aggregate([r for r in data if r["candidate"] == name], name), flush=True)


def speed_pair_checkpoints(progress):
    paired = [r for r in progress if r["stage"] == "slow_grasp"]
    rank = lambda r: (int(r["safety_events"]) == 0, float(r["success_rate"]), -float(r["mean_attempt_s"]))
    low = max((r for r in paired if float(r["time_weight"]) == .25), key=rank, default={})
    high = max((r for r in paired if float(r["time_weight"]) > .25), key=rank, default={})
    return low.get("candidate"), high.get("candidate")


def early_checkpoint_comparison(workers):
    with (OUT/"training_progress.csv").open(encoding="utf-8-sig", newline="") as stream:
        low, high = speed_pair_checkpoints(list(csv.DictReader(stream)))
    if low is None or high is None:
        raise RuntimeError("reliable low and high time-penalty checkpoints are required")
    names = (low, high, high+"_detour", "blend_"+high+"_detour")
    starts = matrix("validation", ("arm_b",), 2, CONDITIONS)
    data = evaluate([([s], n, i) for i, s in enumerate(starts) for n in names],
                    "early_checkpoint_full_cycle_comparison.csv", workers)
    save_json("early_checkpoint_full_cycle_comparison.json", data)
    for name in names:
        print(aggregate([r for r in data if r["candidate"] == name], name), flush=True)


def clear_partial_cycle_fields():
    """A capped training trial has phase times and elapsed time, but no full cycle."""
    early = {name for name, _, endpoint in STAGES if endpoint is not None}
    for filename, field, incomplete in (
        ("action_space_validation.csv", "cycle_s", lambda row: bool(row["endpoint"])),
        ("action_channel_validation.csv", "cycle_s", lambda row: bool(row["endpoint"])),
        ("checkpoint_evaluation.csv", "cycle_s", lambda row: bool(row["endpoint"])),
        ("training_progress.csv", "mean_cycle_s", lambda row: row["stage"] in early),
    ):
        path = OUT/filename
        if not path.exists():
            continue
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            data = list(reader)
            fields = reader.fieldnames
        for row in data:
            if incomplete(row):
                row[field] = ""
        save_csv(filename, data, fields)


def select_and_test(workers):
    selection = json.loads((OUT/"training_selection.json").read_text(encoding="utf-8"))
    progress = list(csv.DictReader((OUT/"training_progress.csv").open(encoding="utf-8-sig")))
    low, high = speed_pair_checkpoints(progress)
    selected = selection["selected"]
    names = list(dict.fromkeys(n for n in ("4F.25D", "feedback", "timing_and_pace", low, high, selected)
                               if n))
    retreat_pilot_path = OUT/"retreat_pilot.csv"
    if retreat_pilot_path.exists():
        with retreat_pilot_path.open(encoding="utf-8-sig", newline="") as stream:
            pilot = list(csv.DictReader(stream))
        if len(pilot) == 8 and all(r["success"] == "True" and r["safety"] == "False" for r in pilot):
            names.extend(["4F.25D_detour", "timing_and_pace_detour", "minimal_timing_detour"])
            if high or selected:
                names.extend([(high or selected)+"_detour", "blend_"+(high or selected)+"_detour"])
    branch = OUT/"full_sort_branch_progress.csv"
    if branch.exists():
        with branch.open(encoding="utf-8-sig", newline="") as stream:
            branch_rows = list(csv.DictReader(stream))
        if branch_rows:
            best = max(branch_rows, key=lambda r: (int(r["safety_events"]) == 0,
                                                   float(r["success_rate"]), -float(r["mean_attempt_s"])))
            names.append(best["candidate"])
    starts = matrix("validation", ("arm_b",), 2, CONDITIONS)
    reference = OUT/"reference_full_cycle_comparison.json"
    rows = json.loads(reference.read_text(encoding="utf-8")) if reference.exists() else []
    for filename in ("retreat_full_cycle_comparison.json", "early_checkpoint_full_cycle_comparison.json"):
        additional = OUT/filename
        if additional.exists():
            rows.extend(row for row in json.loads(additional.read_text(encoding="utf-8"))
                        if row["candidate"] in names)
    retained = {row["candidate"] for row in rows}
    rows.extend(evaluate([([start], name, i) for i, start in enumerate(starts) for name in names
                          if name not in retained], "learned_full_cycle_comparison.csv", workers))
    save_csv("full_cycle_comparison.csv", rows)
    base_by_start = {r["seed"]: r for r in rows if r["candidate"] == "4F.25D"}
    stats = []
    for name in names:
        group = [r for r in rows if r["candidate"] == name]
        stat = aggregate(group, name)
        paired = [r["elapsed_s"]-base_by_start[r["seed"]]["elapsed_s"] for r in group
                  if r["success"] and base_by_start[r["seed"]]["success"]]
        stat.update(paired_success_n=len(paired),
                    paired_success_delta_s=float(np.mean(paired)) if paired else None)
        stats.append(stat)
    safe = [r for r in stats if r["safety_events"] == 0]
    candidates = sorted(safe, key=lambda r: (-r["success_rate"], r["mean_attempt_s"]))
    comparison_winner = candidates[0]["candidate"] if candidates else None
    modified = [r for r in candidates if r["candidate"] != "4F.25D"]
    if not modified:
        modified = sorted((r for r in stats if r["candidate"] != "4F.25D"),
                          key=lambda r: (r["safety_events"], -r["success_rate"], r["mean_attempt_s"]))
    research = modified[0]["candidate"]
    save_csv("speed_vs_success.csv", stats)
    save_json("full_cycle_selection.json", {"best_matched": research, "comparison_winner": comparison_winner,
                                             "candidates": stats, "low": low, "high": high})
    print("Selected on full cycles", research, flush=True)
    stationary_parity(research, workers)
    starts = [make_start("test", 1000*a+10*c+i, aid, color, CONDITIONS[i % 3])
              for a, aid in enumerate(ARMS) for c, color in enumerate(COLORS) for i in range(10)]
    rows = evaluate([([s], research, i) for i, s in enumerate(starts)],
                    "moving_ball_validation.csv", workers)
    candidate = [r for r in rows if r["candidate"] == research]
    save_json("moving_test_summary.json", {a: aggregate([r for r in candidate if r["arm"] == a], research)
                                          for a in ARMS})
    def parallel_jobs(indices):
        return [([make_start("parallel", k*2+a, aid, COLORS[(k+a) % 3], CONDITIONS[k % 3])
                  for a, aid in enumerate(ARMS)], research, k) for k in indices]

    parallel = evaluate(parallel_jobs(range(10)), "parallel_validation.csv", workers)
    for row in parallel:
        row["suite"] = "pilot"
    if all(r["success"] and not r["safety"] for r in parallel):
        extended = evaluate(parallel_jobs(range(10, 40)), "parallel_extension.csv", workers)
        parallel.extend(dict(suite="validation", **r) for r in extended)
    save_csv("parallel_validation.csv", parallel)
    total_s = sum(r["attempt_s"] for r in parallel[::2])
    pairs = list(zip(parallel[::2], parallel[1::2]))
    successful = sum(all(row["success"] and not row["safety"] for row in group) for group in pairs)
    save_json("parallel_gate.json", {"elapsed_sim_s": total_s,
                                     "effective_balls_min": 60*sum(r["sorted"] for r in parallel)/total_s,
                                     "status": "complete" if successful == 40 else "failed",
                                     "episodes": len(pairs), "fully_successful": successful,
                                     "safety_events": sum(any(r["safety"] for r in group) for group in pairs)})


def test_best_learner(workers):
    with (OUT/"full_cycle_selection.json").open(encoding="utf-8") as stream:
        selection = json.load(stream)
    learned = [r for r in selection["candidates"]
               if r["candidate"].startswith(("ppo_", "blend_"))]
    best = min(learned, key=lambda r: (r["safety_events"] > 0,
                                       -r["success_rate"], r["mean_attempt_s"]))
    candidate = best["candidate"]
    starts = [make_start("test", 1000*a+10*c+i, aid, color, CONDITIONS[i % 3])
              for a, aid in enumerate(ARMS) for c, color in enumerate(COLORS) for i in range(10)]
    records = evaluate([([start], candidate, i) for i, start in enumerate(starts)],
                       "moving_ball_rl_validation.csv", workers)
    results = {a: aggregate([r for r in records if r["arm"] == a], candidate) for a in ARMS}
    save_json("moving_rl_summary.json", results)
    print("Learned held-out validation", results, flush=True)


@contextmanager
def recorder(filename, title):
    import cv2
    import imageio.v2 as imageio
    import mujoco

    width, height = 960, 540
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.lookat[:] = [.57, .09, .22]
    camera.distance, camera.azimuth, camera.elevation = 1.73, 135., -30.
    next_frame, renderer = None, None
    path = OUT/"videos"/filename
    pending = path.with_name(f"{path.stem}.{os.getpid()}.rendering.mp4")
    phases = ("APPROACH / GRASP", "LIFT", "CARRY", "PLACE", "RETURN HOME")
    with imageio.get_writer(pending, fps=30, codec="libx264", pixelformat="yuv420p",
                            macro_block_size=None, ffmpeg_params=["-crf", "20", "-preset", "veryfast",
                                                                 "-threads", "2"]) as writer:
        def frame(sim, states, completed=0, detail="", ball_ids=None):
            nonlocal next_frame, renderer
            t = float(sim.data.time)
            if next_frame is None:
                next_frame = ceil((t-1e-9)*30)
            if t + 1e-8 < next_frame/30:
                return
            next_frame += 1
            if renderer is None:
                renderer = mujoco.Renderer(sim.model, height=height, width=width)
            renderer.update_scene(sim.data, camera=camera)
            image = renderer.render().copy()
            cv2.rectangle(image, (0, 0), (width, 108), (14, 23, 33), -1)
            sorted_count = completed + sum("placed" in s["phase_times"] for s in states.values())
            lines = [title, f"SIM {t:06.3f} s    SORTED {sorted_count}    {detail}"]
            for aid, state in states.items():
                if not state["active"]:
                    continue
                bid = (ball_ids or pair.BALL_IDS)[aid]
                forces, touch = signals(sim, aid, bid)
                speed = np.linalg.norm(pair._site_velocity(sim, aid))
                phase = "STOPPED" if state["failed"] else "READY" if state["ready"] else phases[state["phase"]]
                lines.append(f"{aid.upper()}   {phase}   tool {speed:.3f} m/s   fingers "
                             f"{int(touch[0])}/{int(touch[1])}   force {forces[0,0]:.1f}/{forces[1,0]:.1f} N")
            for i, line in enumerate(lines):
                cv2.putText(image, line, (20, 24+i*23), cv2.FONT_HERSHEY_SIMPLEX,
                            .59 if i == 0 else .49, (230, 245, 249), 1, cv2.LINE_AA)
            writer.append_data(image)
        try:
            yield frame
        finally:
            if renderer is not None:
                renderer.close()
    pending.replace(path)


def feeder_suite(render=True):
    rows = []
    runs = []
    events = []
    for n in (2, 3, 5, 10):
        if n == 10 and not any(r["requested"] == 5 and r["success"] for r in runs):
            break
        batch, feeder_log, manager_log = run_feed(n, OUT)
        rows.extend(batch)
        events.extend(dict(requested=n, **r) for r in feeder_log+manager_log)
        runs.append(dict(requested=n, attempted=len(batch), sorted=sum(r["success"] for r in batch),
                         success=len(batch) == n and all(r["success"] and r["retained_in_bin"] for r in batch),
                         elapsed_s=batch[-1]["end_s"], effective_balls_min=batch[-1]["effective_balls_min"],
                         resets=0, safety_events=sum(r["safety_event"] for r in batch)))
        save_csv("sequential_sorting_results.csv", rows)
        save_csv("feeder_physics_integration_results.csv", runs)
        save_csv("feeder_event_log.csv", events)
        print("Feeder", runs[-1], flush=True)
    if render:
        # Use the longest verified sequence to choose the replay workload.
        n = max((r["requested"] for r in runs if r["success"]), default=2)
        with recorder("sequential_no_reset.mp4", f"PHYSICAL FEED   {n} DISTINCT BALLS   NO RESET") as frame:
            def feed_frame(sim, states, count, detail):
                tokens = detail.split()
                ids = {tokens[0]: tokens[-1]} if states else {}
                frame(sim, states, count, detail, ids)
            run_feed(n, OUT, feed_frame)


def reference_videos():
    starts = [make_start("stationary", 900+i, aid, COLORS[i], 0.)
              for i, aid in enumerate(ARMS)]
    check = trial(starts, "4F.25D")
    save_csv("parallel_stationary_reference.csv", check)
    if all(r["success"] and not r["safety"] for r in check):
        with recorder("parallel_stationary_reference.mp4", "4F.25D   STATIONARY PARALLEL REFERENCE") as frame:
            pair.run_pair_episode(**rollout_options(starts, physics_frame=frame))
    start = make_start("test", 1010, "arm_b", "green", .020)
    with recorder("baseline_matched.mp4", "4F.25D   MATCHED MOVING TRIAL") as frame:
        pair.run_pair_episode(**rollout_options([start], physics_frame=lambda sim, st: frame(
            sim, st, detail="ARM B   GREEN   BELT 0.020 m/s")))


def videos():
    training = json.loads((OUT/"training_selection.json").read_text(encoding="utf-8"))
    selection = json.loads((OUT/"full_cycle_selection.json").read_text(encoding="utf-8"))
    start = make_start("test", 1010, "arm_b", "green", .020)
    for filename, title, name in (
            ("baseline_matched.mp4", "4F.25D   MATCHED MOVING TRIAL", "4F.25D"),
            ("policy_at_start.mp4", "INITIAL POLICY   MATCHED MOVING TRIAL", "initial"),
            ("after_grasp_training.mp4", "AFTER GRASP TRAINING", selection["low"]),
            ("after_speed_training.mp4", "AFTER INCREASED TIME PENALTY", selection["high"]),
            ("candidate_matched.mp4", "SELECTED CANDIDATE   MATCHED MOVING TRIAL", selection["best_matched"])):
        if name is None or (OUT/"videos"/filename).exists():
            continue
        with recorder(filename, title) as frame:
            pair.run_pair_episode(**rollout_options(
                [start], residual_policy=resolver(name), **detour_options([start], name), physics_frame=lambda sim, st: frame(
                    sim, st, detail="ARM B   GREEN   BELT 0.020 m/s")))
    parallel_path = OUT/"parallel_validation.csv"
    if parallel_path.exists():
        with parallel_path.open(encoding="utf-8-sig") as stream:
            records = list(csv.DictReader(stream))
        groups = defaultdict(list)
        for row in records:
            groups[row["episode"]].append(row)
        example = next((group for group in groups.values() if len(group) == 2 and
                        all(row["success"] == "True" for row in group)), None)
        video_dir = OUT/"videos"
        if (example and not (video_dir/"parallel_mixed.mp4").exists()
                and not list(video_dir.glob("parallel_mixed*.rendering.mp4"))):
            k = int(example[0]["episode"])
            starts = [make_start("parallel", 2*k+a, aid, COLORS[(k+a)%3], CONDITIONS[k%3])
                      for a, aid in enumerate(ARMS)]
            with recorder("parallel_mixed.mp4", "MATCHED PARALLEL PILOT   MIXED COLORS") as frame:
                pair.run_pair_episode(**rollout_options(
                    starts, residual_policy=resolver(selection["best_matched"]),
                    **detour_options(starts, selection["best_matched"]), physics_frame=frame))


def plots():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data = list(csv.DictReader((OUT/"training_progress.csv").open(encoding="utf-8-sig")))
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    colors = ("#176f9f", "#24835c", "#be6546", "#7252a3", "#967313")
    steps = [int(r["steps"]) for r in data]
    for axis, keys, title in zip(axes.flat, (
        ("success_rate", "grasp_rate", "lift_rate", "carry_rate", "sort_rate"),
        ("mean_grasp_s", "mean_lift_s", "mean_carry_s", "mean_cycle_s"),
        ("mean_attempt_s",), ("time_weight", "rejected_fraction_mean")),
        ("Validation success fractions", "Completed phase times (s)",
         "Mean simulated seconds per attempt", "Time penalty and rejected action fraction")):
        requirements = {"lift_rate": 1, "carry_rate": 3, "sort_rate": 4,
                        "mean_cycle_s": 4, "effective_balls_min": 4}
        stage_index = {name: index for index, (name, _, _) in enumerate(STAGES)}
        for key, color in zip(keys, colors):
            values = [float(r[key]) if r[key] and stage_index[r["stage"]] >= requirements.get(key, 0)
                      else np.nan for r in data]
            label = "stage success rate" if key == "success_rate" else key.replace("_", " ")
            axis.plot(steps, values, "o-", label=label, color=color)
        for i in range(1, len(data)):
            if data[i]["stage"] != data[i-1]["stage"]:
                axis.axvline((steps[i]+steps[i-1])*.5, color="#b0b6bd", linestyle="--", linewidth=.8)
        axis.set(title=title, xlabel="CPU PPO decisions")
        axis.grid(alpha=.20)
        axis.legend(fontsize=8)
    fig.savefig(OUT/"training_metrics.png", dpi=155)
    plt.close(fig)
    branch = OUT/"full_sort_branch_progress.csv"
    if branch.exists():
        with branch.open(encoding="utf-8-sig", newline="") as stream:
            branch_data = list(csv.DictReader(stream))
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.7), layout="constrained")
        for axis, key, title, color in zip(
            axes, ("success_rate", "mean_attempt_s", "effective_balls_min"),
            ("Full-cycle success rate", "Mean seconds per attempt", "Sorted balls / simulated min"), colors
        ):
            axis.plot([int(r["steps"]) for r in branch_data], [float(r[key]) for r in branch_data],
                      "o-", color=color)
            axis.set(title=title, xlabel="Additional CPU PPO decisions")
            axis.grid(alpha=.2)
        fig.savefig(OUT/"full_sort_branch_metrics.png", dpi=155)
        plt.close(fig)
    speed_csv = OUT/"speed_vs_success.csv"
    if not speed_csv.exists():
        return
    with speed_csv.open(encoding="utf-8-sig") as stream:
        stats = list(csv.DictReader(stream))
    fig, ax = plt.subplots(figsize=(11, 5.1), layout="constrained")
    markers = ("o", "s", "^", "D", "v", "p", "P", "X", "<", ">", "*")
    for i, r in enumerate(stats):
        x, y = float(r["mean_attempt_s"]), 100*float(r["success_rate"])
        ax.scatter([x], [y], s=70, marker=markers[i % len(markers)], label=r["candidate"])
    ax.legend(loc="center left", bbox_to_anchor=(1.02, .5), fontsize=8, frameon=False)
    ax.set(xlabel="Mean simulated time per attempt (s)", ylabel="Whole-cycle success (%)",
           title="Paired validation on arm B across colors and belt speeds")
    ax.grid(alpha=.2)
    fig.savefig(OUT/"speed_vs_success.png", dpi=155)
    plt.close(fig)


def safety_log():
    out = []
    for name in ("action_space_validation", "checkpoint_evaluation", "stationary_regression", "stationary_candidate_regression",
                 "full_cycle_comparison", "moving_ball_validation", "moving_ball_rl_validation", "parallel_validation",
                 "sequential_sorting_results"):
        path = OUT/(name+".csv")
        if not path.exists():
            continue
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for r in csv.DictReader(stream):
                if r.get("safety", r.get("safety_event")) == "True":
                    out.append(dict(suite=name, candidate=r.get("candidate"), seed=r.get("seed"),
                                    arm=r.get("arm"), color=r.get("color"), failure=r.get("failure"),
                                    detail=r.get("safety_detail")))
    save_csv("safety_events.csv", out, ("suite", "candidate", "seed", "arm", "color", "failure", "detail"))


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("feeder", "stationary", "reference", "reference-videos", "detour", "detour-reference", "checkpoint-reference", "final", "learner-test", "videos", "plots"))
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--no-video", action="store_true")
    args = p.parse_args()
    if args.mode == "feeder":
        feeder_suite(not args.no_video)
    elif args.mode == "stationary":
        stationary(args.workers)
    elif args.mode == "reference":
        reference_comparison(args.workers)
    elif args.mode == "detour":
        detour_pilot(args.workers)
    elif args.mode == "detour-reference":
        detour_comparison(args.workers)
    elif args.mode == "checkpoint-reference":
        early_checkpoint_comparison(args.workers)
    elif args.mode == "final":
        select_and_test(args.workers)
    elif args.mode == "learner-test":
        test_best_learner(args.workers)
    elif args.mode == "reference-videos":
        reference_videos()
    elif args.mode == "videos":
        videos()
    else:
        plots()
    safety_log()
