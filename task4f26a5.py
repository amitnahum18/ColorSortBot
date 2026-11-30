"""Continuation and matched acceptance experiments for 4F.26A.5."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import asdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from task4f26a4 import aggregate, policy_for
from task4f26a4_env import ARMS, COLORS, CONDITIONS, MOVING_ARM_B_RETREAT, GraspEnv, Start, pair, rollout_options
from task4f26a4_eval import minimal_timing, resolver

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "results/task3/4f26/26a4"
OUT = BASE.parent / "26a5"
SOURCE = BASE / "checkpoints/ppo_01536.zip"
START = "4F.26A.4 PPO blend"
ENGINEERING = "4F.26A.4 timing"
REFERENCE = "4F.25D"
STAGE_TARGETS = (12288, 24576, 49152, 98304)
SPLITS = {"train": 42800000, "monitor": 42900000, "fixed": 43000000,
          "generalization": 43100000, "test": 43200000, "parallel": 43300000,
          "stationary": 43400000, "smoke": 43500000}


def write(name, value):
    path = OUT / name
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                   default=lambda v: v.tolist()) + "\n", encoding="utf-8")
    pending.replace(path)


def table(name, rows, fields=()):
    path = OUT / name
    columns = list(dict.fromkeys([*fields, *(key for row in rows for key in row)]))
    pending = path.with_suffix(path.suffix + ".tmp")
    with pending.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(val, default=lambda v: v.tolist())
                             if isinstance(val, (dict, tuple, list)) else val for key, val in row.items()})
    pending.replace(path)


def read(name):
    with (OUT / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def case(split, index, arm, color, speed, *, hard=False):
    seed = SPLITS[split] + index
    rng = np.random.default_rng(seed)
    x, y = (.34, -.08) if arm == "arm_a" else ((.90, -.08) if speed else (.64, .42))
    spread = .022 if not speed else .014 if hard else .011
    dx, dy = rng.uniform(-spread, spread, 2)
    roll = rng.uniform(.12, .50) if hard else rng.uniform(.16, .42)
    return Start(seed, arm, color, (x+dx, y+dy, .122), speed, roll if speed else 0.)


def panel(split, repeats, stationary=False):
    return [case(split, 10000*a+1000*c+i, arm, color,
                 0. if stationary else CONDITIONS[i % len(CONDITIONS)],
                 hard=split == "generalization")
            for a, arm in enumerate(ARMS) for c, color in enumerate(COLORS) for i in range(repeats)]


class ContinuedEnv(GraspEnv):
    """The deployed blend, with the original observation and reward."""

    def __init__(self):
        super().__init__(seed=42703, stage=6, time_weight=.50, moving_retreat=True)

    def compose_action(self, action):
        candidate = super().compose_action(action)
        prior = minimal_timing(self.sim, self.aid, self.bid, self.start.color, self.state)
        return .40*candidate if prior is None else .40*candidate + .60*prior

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if options is None or "start" not in options:
            arm = str(self.rng.choice(ARMS, p=(.28, .72)))
            color = str(self.rng.choice(COLORS))
            speed = float(self.rng.choice(CONDITIONS, p=(.22, .31, .47)))
            ix = int(self.rng.integers(30000))
            options = {"start": case("train", ix, arm, color, speed,
                                     hard=arm == "arm_b" and self.rng.random() < .60)}
        return super().reset(seed=None, options=options)


def load(path, **kwargs):
    import torch
    from stable_baselines3 import PPO
    torch.set_num_threads(1)
    return PPO.load(path, device="cpu", **kwargs)


@lru_cache(maxsize=6)
def policy(label):
    if label == REFERENCE:
        return None
    if label == ENGINEERING:
        return resolver("minimal_timing")
    if label == START:
        return resolver("blend_ppo_01536_detour")
    checkpoint = OUT/"checkpoints"/label
    if not checkpoint.exists():
        checkpoint = checkpoint.with_suffix(checkpoint.suffix + ".zip")
    residual = policy_for(load(checkpoint))

    def blend(sim, aid, bid, color, state):
        action = residual(sim, aid, bid, color, state)
        if action is None:
            return None
        prior = minimal_timing(sim, aid, bid, color, state)
        return .40*action if prior is None else .40*action + .60*prior
    return blend


def trial(starts, label, cohort, episode, **extra):
    kwargs = ({"retreat_offsets_m": {"arm_b": MOVING_ARM_B_RETREAT}}
              if label != REFERENCE and any(s.arm == "arm_b" and s.speed for s in starts) else {})
    result = pair.run_pair_episode(**rollout_options(starts, residual_policy=policy(label), report_ball_outcomes=True, **kwargs, **extra))
    rows = []
    for start in starts:
        result_arm = result["arms"][start.arm]
        phases = result_arm["phase_times_s"]
        timing = result_arm["grasp_timing"]
        safety = {k: result[k] for k in ("safety_events", "collision_events", "predicted_path_stop")}
        events = [e for e in result["events"] if e.get("arm_id") == start.arm]
        released = next((e["time_s"] for e in events if e.get("event") == "release_commanded"), None)
        placed = next((e["time_s"] for e in events if e.get("event") == "placement_confirmed"), None)
        time_start = round(starts[0].roll/.001)*.001
        place_start = (None if phases["carry"] is None else
                       time_start + phases["grasp"] + phases["lift"] + phases["carry"])
        stable_start = timing["bilateral_contact_start_s"]
        failure = result_arm["failure"]
        settled = result_arm["settled_locations"]
        expected_bin = (start.arm, start.color)
        sorted_ok = bool(result_arm["placement_confirmed"] and expected_bin in settled)
        if result_arm["success"] and not sorted_ok:
            failure = "final_retention_lost"
        rows.append(dict(candidate=label, cohort=cohort, episode=episode, **asdict(start),
                         elapsed_s=result["sim_duration_s"], attempt_s=result["sim_duration_s"]+time_start,
                         success=bool(result_arm["success"] and sorted_ok), failure=failure, sorted=sorted_ok,
                         drop=bool(failure and failure.startswith("lost_grasp")),
                         wrong_bin=any(location != expected_bin for location in settled),
                         settled_locations=settled,
                         safety=any(safety.values()), safety_detail=safety,
                         cpu_s=result["cpu_s"]/len(starts), correction_mean=result_arm["residual_magnitude"]/
                         max(1, result_arm["residual_ticks"]),
                         filter_interventions=result_arm["safety"]["filter_interventions"],
                         rejected_fraction=result_arm["residual_rejections"]/max(1, result_arm["residual_ticks"]),
                         grasp=phases["grasp"] is not None, lift=phases["lift"] is not None,
                         carry=phases["carry"] is not None,
                         wait_s=time_start, approach_s=phases["s1_approach"],
                         grasp_s=phases["grasp"], final_grasp_s=phases["s2_grasp"],
                         stabilize_s=None if stable_start is None or timing["stable_grasp_s"] is None else
                         timing["stable_grasp_s"]-stable_start,
                         lift_s=phases["lift"], carry_s=phases["carry"],
                         release_s=None if released is None or place_start is None else released-place_start,
                         settle_s=None if placed is None or released is None else placed-released,
                         return_s=phases["return_ready"], cycle_s=phases["cycle"],
                         joint_speed_rad_s=result["max_joint_speed_rad_s"],
                         joint_acceleration_rad_s2=result["max_joint_accel_20ms_rad_s2"]))
    return rows


def job(args):
    return trial(*args)


def evaluate(jobs, workers, filename=None):
    collected = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(job, item): i for i, item in enumerate(jobs)}
        for future in as_completed(pending):
            collected[pending[future]] = future.result()
            if filename and len(collected) % 6 == 0:
                table(filename, [r for group in collected.values() for r in group])
    data = [r for i in sorted(collected) for r in collected[i]]
    if filename:
        table(filename, data)
    return data


def jobs(starts, labels, cohort):
    return [([start], label, cohort, i) for label in labels for i, start in enumerate(starts)]


def smoke():
    model = load(SOURCE)
    source_steps = model.num_timesteps
    optimizer = model.policy.optimizer.state_dict()
    with (BASE/"moving_ball_rl_validation.csv").open(encoding="utf-8-sig", newline="") as stream:
        old = list(csv.DictReader(stream))
    cases = [next(r for r in old if r["arm"] == a and r["success"] == "True") for a in ARMS]
    checks = []
    for i, row in enumerate(cases):
        start = Start(int(row["seed"]), row["arm"], row["color"], tuple(json.loads(row["position"])),
                      float(row["speed"]), float(row["roll"]))
        current, = trial([start], START, "replay", i)
        equal = current["success"] and not current["safety"] and abs(current["elapsed_s"]-float(row["elapsed_s"])) < .001
        checks.append(dict(seed=start.seed, arm=start.arm, physics_match=equal, seconds=current["elapsed_s"]))
    write("resume_smoke.json", dict(checkpoint=str(SOURCE.relative_to(ROOT)), source_model_timesteps=source_steps,
                                   project_prior_decisions=6144, optimizer_slots=len(optimizer["state"]),
                                   checkpoint_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                                   observation_shape=list(model.observation_space.shape),
                                   action_shape=list(model.action_space.shape), checks=checks))
    if not optimizer["state"] or not all(row["physics_match"] for row in checks):
        raise RuntimeError("continuation smoke check failed")
    print("Resume verified", checks, len(optimizer["state"]), flush=True)


def rank(row):
    cycle = row["mean_cycle_s"] if row["mean_cycle_s"] is not None else float("inf")
    return (row["safety_events"] == 0, row["success_count"], row["effective_balls_min"], -cycle)


def train(workers, max_blocks, resume=None):
    smoke()
    env = ContinuedEnv()
    model = load(resume, env=env) if resume else load(SOURCE, env=env)
    batch = model.n_steps
    source_model_steps = model.num_timesteps
    monitor = panel("monitor", 1)
    # The full independent stage uses all three velocity conditions and both arms.
    monitor = [case("monitor", i+45000, s.arm, s.color, .020 if s.arm == "arm_b" else .014, hard=True)
               for i, s in enumerate(monitor)]
    evidence = evaluate(jobs(monitor, (START,), "monitor"), workers)
    start_stats = aggregate(evidence, START)
    progress = [dict(round=0, project_steps=6144, model_steps=512,
                     time_multiplier=1., training_cpu_s=0., **start_stats)]
    history = []
    incumbent, incumbent_stats = START, start_stats
    multiplier = 1.
    steps = 6144
    plateau = 0
    block = 0
    stage = 0
    if resume:
        candidate = Path(resume).name
        if candidate.endswith(".zip"):
            candidate = candidate[:-4]
        suffix = candidate.rsplit("_", 1)[-1]
        multiplier = int(suffix)/1000 if suffix.startswith("m") else float(suffix)
        steps = int(candidate.split("_")[1])
        block = max(1, round((steps-6144)/batch))
        rows = evaluate(jobs(monitor, (candidate,), "monitor"), workers)
        evidence.extend(rows)
        stats = aggregate(rows, candidate)
        regression = stats["safety_events"] > 0 or stats["success_count"] < start_stats["success_count"]
        if not regression and rank(stats) > rank(start_stats):
            incumbent, incumbent_stats = candidate, stats
        else:
            model = load(SOURCE, env=env)
            multiplier = 1.
            plateau = 1
        progress.append(dict(round=block, project_steps=steps, model_steps=model.num_timesteps,
                             time_multiplier=multiplier, training_cpu_s=0., **stats))
        table("training_progress.csv", progress)
        table("monitor_evaluation.csv", evidence)
        write("training_state.json", dict(selected=incumbent, blocks=block, project_steps=steps,
                                          source_model_steps=512, latest=candidate,
                                          resumed_optimizer=incumbent == candidate))
        print("Resumed", candidate, "optimizer_preserved", incumbent == candidate,
              stats["success_count"], stats["n"], stats["safety_events"], flush=True)
    while block < max_blocks and stage < len(STAGE_TARGETS):
        block += 1
        env.time_weight = .50 * multiplier
        cpu_t0 = time.process_time()
        model.learn(total_timesteps=batch, reset_num_timesteps=False)
        cpu = time.process_time()-cpu_t0
        steps += batch
        name = f"ppo_{steps}_m{int(round(multiplier*1000)):04d}"
        model.save(OUT/"checkpoints"/name)
        saved_steps = model.num_timesteps
        rows = evaluate(jobs(monitor, (name,), "monitor"), workers)
        evidence.extend(rows)
        stats = aggregate(rows, name)
        improves = rank(stats) > rank(incumbent_stats)
        unsafe = stats["safety_events"] > 0
        regression = unsafe or stats["success_count"] < incumbent_stats["success_count"]
        next_multiplier = multiplier
        if improves and not regression:
            incumbent, incumbent_stats = name, stats
            plateau = 0
        else:
            plateau += 1
        if regression:
            model = load(SOURCE if incumbent == START else OUT/"checkpoints"/f"{incumbent}.zip", env=env)
            next_multiplier = 1. + (multiplier-1.)/2.
        elif block % 2 == 0 and stats["success_count"] == len(monitor):
            next_multiplier = next((v for v in (1.25,1.50,2.) if v > multiplier+1e-6), multiplier)
        progress.append(dict(round=block, project_steps=steps, model_steps=saved_steps,
                             time_multiplier=multiplier, training_cpu_s=cpu, **stats))
        history.append(dict(round=block, candidate=name, project_steps=steps, retained=incumbent,
                            rollback=regression, time_multiplier=multiplier, next_multiplier=next_multiplier))
        table("training_progress.csv", progress)
        table("monitor_evaluation.csv", evidence)
        write("reward_schedule.json", history)
        write("training_state.json", dict(selected=incumbent, blocks=block, project_steps=steps,
                                          source_model_steps=source_model_steps, latest=name))
        print("Training", block, steps, name, stats["success_count"], stats["n"], stats["safety_events"],
              stats["effective_balls_min"], "incumbent", incumbent, flush=True)
        multiplier = next_multiplier
        if steps >= STAGE_TARGETS[stage]:
            panel_rows = evaluate(jobs(panel("fixed", 10), tuple(dict.fromkeys((START, incumbent, name))),
                                       f"stage_{stage+1}"), workers, f"stage_{stage+1}_evaluation.csv")
            stage_stats = [aggregate([r for r in panel_rows if r["candidate"] == label], label)
                           for label in dict.fromkeys((START, incumbent, name))]
            evaluate(jobs(panel("generalization", 3), tuple(dict.fromkeys((START, incumbent))),
                                  f"generalization_{stage+1}"), workers, f"stage_{stage+1}_generalization.csv")
            write(f"stage_{stage+1}_summary.json", stage_stats)
            stage += 1
            if not any(rank(s) > rank(stage_stats[0]) for s in stage_stats[1:]) or plateau >= 3:
                break
        if plateau >= 5 and (any(r["time_multiplier"] > 1. for r in progress) or block >= 8):
            break
    env.close()
    write("training_end.json", dict(blocks=block, project_steps=steps, stages_completed=stage,
                                    stop="plateau" if plateau >= 3 else "compute_budget", incumbent=incumbent))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("smoke", "train", "reference", "final"))
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--blocks", type=int, default=12)
    parser.add_argument("--resume")
    args = parser.parse_args()
    (OUT/"checkpoints").mkdir(parents=True, exist_ok=True)
    (OUT/"videos").mkdir(exist_ok=True)
    if args.mode == "smoke":
        smoke()
    elif args.mode == "train":
        train(args.workers, args.blocks, args.resume)
    elif args.mode == "reference":
        evaluate(jobs(panel("fixed", 10), (REFERENCE, ENGINEERING, START), "fixed"),
                 args.workers, "reference_panel.csv")
    else:
        from task4f26a5_results import acceptance
        acceptance(args.workers)


if __name__ == "__main__":
    main()
