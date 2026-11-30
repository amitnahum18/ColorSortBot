"""CPU PPO curriculum, independent matched evaluation, and research artifacts."""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np

from task4f26a4_env import (ACTION_NAMES, ARMS, COLORS, CONDITIONS,
                            SPLIT_SEEDS, STAGES,
                            GraspEnv, feedback, make_start, observe, pair, rollout_options)

OUT = Path(__file__).resolve().parent/"results/task3/4f26/26a4"


def save_json(name, value):
    (OUT/name).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    default=lambda obj: obj.tolist())+"\n", encoding="utf-8")


def save_csv(name, rows, fields=()):
    columns = list(dict.fromkeys([*fields, *(key for row in rows for key in row)]))
    with (OUT/name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, default=lambda obj: obj.tolist())
                             if isinstance(value, (dict, list, tuple)) else value
                             for key, value in row.items()})


def matrix(split, arms, repeats, speeds):
    return [make_start(split, 1000*k+100*h+10*j+i, aid, color, speed)
            for k, aid in enumerate(arms) for h, speed in enumerate(speeds)
            for j, color in enumerate(COLORS) for i in range(repeats)]


def policy_for(model, conditionally=True):
    def policy(sim, aid, bid, color, state):
        if conditionally and abs(float(sim.data.actuator("conveyor_drive").ctrl[0])) < 1e-8:
            return None
        if state.get("held_action") is None or state["residual_ticks"] % GraspEnv.ACTION_REPEAT == 0:
            obs = observe(sim, aid, bid, color, state)
            state["held_action"], _ = model.predict(obs, deterministic=True)
        return np.clip(feedback(sim, aid, bid, color, state) + .45*state["held_action"], -1., 1.)
    return policy


def candidate_policy(sim, aid, bid, color, state):
    action = feedback(sim, aid, bid, color, state)
    if state["phase"] == 0:
        action[6] *= .4
        action[11] = .9
    elif state["phase"] == 1:
        action[9] = .72
    return action


def trial(starts, label, policy=None, endpoint=None, **kwargs):
    result = pair.run_pair_episode(**rollout_options(starts, endpoint=endpoint,
                                                     residual_policy=policy, **kwargs))
    rows = []
    for start in starts:
        row = result["arms"][start.arm]
        phases = row["phase_times_s"]
        issues = dict(runtime=result["safety_events"], collision=result["collision_events"],
                      path=result["predicted_path_stop"])
        rows.append(dict(candidate=label, **asdict(start), endpoint=endpoint, success=row["success"],
                         failure=row["failure"], grasp=phases["grasp"] is not None,
                         lift=phases["lift"] is not None, carry=phases["carry"] is not None,
                         sorted=row["placement_confirmed"], grasp_s=phases["grasp"],
                         lift_s=phases["lift"], carry_s=phases["carry"],
                         cycle_s=phases["cycle"] if endpoint is None else None, elapsed_s=result["sim_duration_s"],
                         attempt_s=result["sim_duration_s"]+starts[0].roll,
                         cpu_s=result["cpu_s"]/len(starts), drop=bool(row["failure"] and
                             row["failure"].startswith("lost_grasp")),
                         safety=any(issues.values()), safety_detail=issues,
                         max_joint_speed_rad_s=result["max_joint_speed_rad_s"],
                         max_accel_rad_s2=result["max_joint_accel_20ms_rad_s2"],
                         filter_interventions=row["safety"]["filter_interventions"],
                         residual_rejections=row["residual_rejections"],
                         correction_mean=row["residual_magnitude"]/max(1,row["residual_ticks"]),
                         rejected_fraction=(row["residual_rejections"] +
                                            int(result["predicted_path_stop"] is not None)) /
                                           row["residual_ticks"] if row["residual_ticks"] else 0.))
    return rows


def aggregate(rows, label):
    success = [r for r in rows if r["success"]]
    avg = lambda key: float(np.mean([r[key] for r in rows]))
    successful_elapsed = float(np.mean([r["elapsed_s"] for r in success])) if success else None
    return dict(candidate=label, n=len(rows), success_count=len(success), success_rate=avg("success"),
                grasp_rate=avg("grasp"), lift_rate=avg("lift"), carry_rate=avg("carry"),
                sort_rate=avg("sorted"), drops=sum(r["drop"] for r in rows),
                safety_events=sum(r["safety"] for r in rows), mean_success_s=successful_elapsed,
                mean_attempt_s=avg("elapsed_s"), effective_balls_min=60*sum(r["sorted"] for r in rows)/
                max(sum(r["attempt_s"] for r in rows), 1e-9), cpu_s=sum(r["cpu_s"] for r in rows),
                mean_correction=avg("correction_mean"), filter_intervention_mean=avg("filter_interventions"),
                rejected_fraction_mean=avg("rejected_fraction"),
                **{f"mean_{key}_s": float(np.mean(values)) if values else None
                   for key in ("grasp", "lift", "carry", "cycle")
                   for values in [[r[key+"_s"] for r in rows if r[key+"_s"] is not None]]})


def probe():
    rows = []
    for start in matrix("probe", ("arm_b",), 2, (.006, .020)):
        for label, policy in (("4F.25D", None), ("feedback", feedback),
                              ("timing_and_pace", candidate_policy)):
            rows.extend(trial([start], label, policy, endpoint=2))
        save_csv("action_space_validation.csv", rows)
    paired = {(r["seed"], r["candidate"]): r for r in rows}
    useful = sum(r["success"] and not r["safety"] and
                 (not paired[r["seed"], "4F.25D"]["success"] or
                  r["elapsed_s"] < paired[r["seed"], "4F.25D"]["elapsed_s"]-.025)
                 for r in rows if r["candidate"] == "timing_and_pace")
    save_json("action_probe_summary.json", {"safe_improved_pairs": useful, "pairs": len(rows)//3})
    print("Action probe complete, safe improved pairs", useful, flush=True)
    return useful > 0


def channel_probe():
    """Exercise every control channel from the same physical pre-grasp start."""
    start = make_start("probe", 10, "arm_b", "green", .006)
    variants = [(None, 0.)] + list(enumerate((.55, .55, .55, .8, .8, .8,
                                             .75, -.90, .85, -.75, -.90, .85)))
    rows = []
    reference_pose = None
    for index, value in variants:
        samples = []

        def capture(sim, states):
            arm = sim.arms[start.arm]
            site = sim.data.site(arm["grip_id"])
            prefix = arm["prefix"]
            samples.append(np.r_[site.xpos.copy(), site.xmat.copy(),
                                 [sim.data.joint(prefix + f"finger_joint{i}").qvel[0] for i in (1, 2)],
                                 arm["gripper_command"]])

        def perturbed(sim, aid, bid, color, state):
            action = np.zeros(len(ACTION_NAMES))
            if index is not None:
                action[index] = value
            # The ramp has an effect when combined with a non-neutral pace command.
            if index in (9, 10):
                action[9] = -.75
            return action

        label = "neutral" if index is None else ACTION_NAMES[index]
        row = trial([start], label, perturbed, endpoint=2, frame_callback=capture)[0]
        trace = np.asarray(samples)
        if index is None:
            reference_pose = trace
        matched = min(len(trace), len(reference_pose))
        delta = trace[:matched]-reference_pose[:matched]
        row.update(channel=label, value=value, matched_physics_samples=matched,
                   max_tool_displacement_mm=float(np.max(np.linalg.norm(delta[:, :3], axis=1))*1000),
                   max_rotation_matrix_delta=float(np.max(np.linalg.norm(delta[:, 3:12], axis=1))),
                   max_finger_speed_delta_m_s=float(np.max(np.abs(delta[:, 12:14]))),
                   max_gripper_command_delta=float(np.max(np.abs(delta[:, 14]))))
        rows.append(row)
        save_csv("action_channel_validation.csv", rows)


def train(rounds, batch):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_checker import check_env

    torch.set_num_threads(1)
    env = GraspEnv()
    check_env(env)
    # Zero-mean residual initialization starts near the programmed feedback.
    model = PPO("MlpPolicy", env, n_steps=batch, batch_size=64, n_epochs=4,
                learning_rate=2.5e-4, ent_coef=.001, gamma=.995,
                policy_kwargs=dict(net_arch=[48, 48], log_std_init=-1.4), device="cpu", seed=4264)
    model.policy.action_net.weight.data.zero_()
    model.policy.action_net.bias.data.zero_()
    folder = OUT/"checkpoints"
    model.save(folder/"initial")
    stage, time_weight, steps = 0, .25, 0
    decisions, progress, trials = [], [], []
    accepted = None
    reference = None
    baseline_checkpoint = None
    reliable_rounds = 0
    has_speed_round = False
    save_json("curriculum_config.json", {
        "demonstrations": "4F.25D physical stationary regression; residual initialized at feedback",
        "algorithm": "PPO", "architecture": [48, 48], "seed_splits": SPLIT_SEEDS,
        "actions": ACTION_NAMES, "decision_repeat": GraspEnv.ACTION_REPEAT,
        "stages": STAGES, "time_weight_initial": time_weight,
        "time_weight_max": 1.5, "acceptance": "independent validation, reliability before speed",
        "batch": batch, "round_limit": rounds})
    try:
        for i in range(rounds):
            stage_name, speed, endpoint = STAGES[stage]
            # Each motion condition is independently evaluated with two starts per color.
            starts = matrix("validation", ARMS if stage == 6 else ("arm_b",), 2,
                            CONDITIONS if stage >= 5 else (speed,))
            if reference is None:
                comparisons = []
                for label, candidate in (("4F.25D", None), ("feedback", feedback)):
                    comparison = [trial([start], label, candidate, endpoint)[0] for start in starts]
                    comparisons.extend(comparison)
                trials.extend(dict(round=i, stage=stage_name, **r) for r in comparisons)
            env.close()
            env.stage, env.time_weight = stage, time_weight
            raw = model.get_env()
            raw.reset()
            clock = time.process_time()
            model.learn(batch, reset_num_timesteps=True)
            training_cpu = time.process_time()-clock
            steps += batch
            name = f"ppo_{steps:05d}"
            model.save(folder/name)
            validation = [trial([start], name, policy_for(model), endpoint)[0] for start in starts]
            trials.extend(dict(round=i, stage=stage_name, **r) for r in validation)
            stats = aggregate(validation, name)
            reliable = stats["success_rate"] >= .85 and stats["safety_events"] == 0
            regressed = stats["safety_events"] > 0 or (reference is not None and
                stats["success_count"] < reference["success_count"])
            faster = reference is None or (
                stats["success_count"] == reference["success_count"] and
                (stats["mean_success_s"] or float("inf")) < (reference["mean_success_s"] or 0.))
            prev_checkpoint = accepted
            if not regressed and (faster or stats["success_count"] > reference["success_count"]):
                accepted, reference = name, stats
            if reliable and not regressed:
                reliable_rounds += 1
            else:
                reliable_rounds = 0
            next_stage, next_weight = stage, time_weight
            if time_weight == .25 and reliable:
                baseline_checkpoint = name
            elif time_weight > .25:
                has_speed_round = True
            if regressed:
                model = PPO.load(folder/(prev_checkpoint or "initial"), env=env, device="cpu")
                next_weight = max(.25, (time_weight+.25)/2)
            elif reliable_rounds >= 2:
                next_weight = min(1.50, time_weight+.25)
                # Test the time-pressure increase at the same endpoint before advancing.
                if has_speed_round and reliable and i % 2 == 0 and stage < len(STAGES)-1:
                    next_stage += 1
                    reference, reliable_rounds = None, 0
            decisions.append(dict(round=i, stage=stage_name, time_weight=time_weight,
                                  next_time_weight=next_weight, next_stage=STAGES[next_stage][0],
                                  checkpoint=name, selected=accepted, rollback=bool(regressed),
                                  validation_success=stats["success_rate"]))
            progress.append(dict(round=i, steps=steps, stage=stage_name, time_weight=time_weight,
                                 training_cpu_s=training_cpu, **stats))
            save_json("reward_schedule.json", decisions)
            save_csv("training_progress.csv", progress)
            save_csv("checkpoint_evaluation.csv", trials)
            save_json("training_selection.json", {"selected": accepted, "initial": "initial",
                                                  "low_time_weight": baseline_checkpoint,
                                                  "time_weight_checkpoints": [r["candidate"] for r in progress
                                                                               if r["time_weight"] > .25],
                                                  "steps": steps})
            print(name, stage_name, time_weight, stats["success_count"], stats["n"],
                  stats["mean_success_s"], "selected", accepted, flush=True)
            stage, time_weight = next_stage, next_weight
    finally:
        env.close()


def train_full_cycle(warm_checkpoint, rounds, batch):
    """Evaluate a bounded full-sort branch after the moving retreat is tested."""
    from concurrent.futures import ProcessPoolExecutor
    import torch
    from stable_baselines3 import PPO
    from task4f26a4_eval import run_job

    with (OUT/"retreat_pilot.csv").open(encoding="utf-8-sig", newline="") as stream:
        pilot = list(csv.DictReader(stream))
    if len(pilot) != 8 or any(r["success"] != "True" or r["safety"] != "False" for r in pilot):
        raise RuntimeError("post-release route needs a successful matched physical pilot")
    torch.set_num_threads(1)
    env = GraspEnv(seed=4264140, stage=4, time_weight=.50, moving_retreat=True)
    folder = OUT/"checkpoints"
    model = PPO.load(folder/warm_checkpoint, env=env, device="cpu", n_steps=batch)
    steps = 0
    records = []
    progress = []
    selected = warm_checkpoint
    reference = None
    try:
        for index in range(rounds):
            env.close()
            model.get_env().reset()
            clock = time.process_time()
            model.learn(batch, reset_num_timesteps=True)
            training_cpu = time.process_time()-clock
            steps += batch
            name = f"ppo_full_cycle_{steps:05d}_detour"
            model.save(folder/name.removesuffix("_detour"))
            stage = env.stage
            starts = matrix("validation", ARMS if stage == 6 else ("arm_b",), 2, (.020,))
            with ProcessPoolExecutor(max_workers=4) as pool:
                jobs = [([start], name, i) for i, start in enumerate(starts)]
                validation = [row for rows in pool.map(run_job, jobs) for row in rows]
            stats = aggregate(validation, name)
            reliable = stats["success_count"] == stats["n"] and stats["safety_events"] == 0
            rollback = not reliable and reference is not None
            weight = env.time_weight
            if reliable and (reference is None or stats["mean_attempt_s"] < reference["mean_attempt_s"]):
                reference, selected = stats, name
            if rollback:
                model = PPO.load(folder/selected.removesuffix("_detour"), env=env, device="cpu", n_steps=batch)
                env.time_weight = max(.25, env.time_weight-.125)
            if reliable and env.stage < 6:
                env.stage += 1
                if index > 0:
                    env.time_weight = min(1.5, env.time_weight+.125)
            records.extend(dict(branch_round=index, **row) for row in validation)
            progress.append(dict(round=index, steps=steps, stage=STAGES[stage][0],
                                 time_weight=weight, training_cpu_s=training_cpu,
                                 rollback=rollback, **stats))
            save_csv("full_sort_branch_evaluation.csv", records)
            save_csv("full_sort_branch_progress.csv", progress)
            save_json("full_sort_branch.json", dict(warm_checkpoint=warm_checkpoint, steps=steps,
                                                     selected=selected, rounds=len(progress)))
            print(name, stats["success_count"], stats["n"], stats["safety_events"],
                  stats["mean_attempt_s"], flush=True)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("probe", "channels", "train", "full-cycle"))
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--warm-checkpoint")
    args = parser.parse_args()
    (OUT/"checkpoints").mkdir(parents=True, exist_ok=True)
    (OUT/"videos").mkdir(exist_ok=True)
    if args.operation == "probe":
        if not probe():
            raise SystemExit("Physical action gate failed")
    elif args.operation == "channels":
        channel_probe()
    elif args.operation == "full-cycle":
        if not args.warm_checkpoint:
            parser.error("--warm-checkpoint is required for full-cycle")
        train_full_cycle(args.warm_checkpoint, args.rounds, args.batch)
    else:
        gate = json.loads((OUT/"action_probe_summary.json").read_text(encoding="utf-8"))
        if not gate["safe_improved_pairs"]:
            raise SystemExit("Physical action gate failed")
        train(args.rounds, args.batch)


if __name__ == "__main__":
    main()
