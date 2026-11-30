"""Task 3: corrected CPU PPO, numeric observations, and physical Panda pick/place."""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import mujoco

from colorsortbot import HOME, RADIUS
from task3_env import (ACTION_DELTA_M, ACTION_REPEAT, BOX_DROP_Z, BOX_RELEASE_OFFSET, OBS_SCHEMA,
                       OBS_SOURCE_METADATA, OBS_SIZE, PandaPickPlaceEnv, TABLE_Z)
from task3_ppo import PPOAgent, finite_difference_self_test

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "task3"
SPLITS = OUT / "splits_v1.npz"


def make_states(rng, n, fixed_box=False):
    rows = []
    for _ in range(n):
        ball_x = rng.uniform(.405, .535); ball_y = rng.uniform(-.205, .105)
        start_q = HOME + rng.uniform(-1., 1., 7) * np.array([.18, .12, .18, .10, .16, .10, .20])
        if fixed_box:
            box_x, box_y = .405, -.345
        else:
            box_x = rng.uniform(.335, .475); box_y = rng.uniform(-.435, -.255)
        rows.append(np.r_[ball_x, ball_y, TABLE_Z + RADIUS, start_q, box_x, box_y])
    return np.asarray(rows, dtype=np.float64)


def ensure_splits(seed=20261201):
    OUT.mkdir(parents=True, exist_ok=True)
    if SPLITS.exists():
        return
    rng = np.random.default_rng(seed)
    payload = {}
    for name, fixed in (("A", True), ("B", True), ("C", False)):
        rows = make_states(rng, 280, fixed_box=fixed); rng.shuffle(rows)
        payload[f"train_{name}"] = rows[:120]
        payload[f"validation_{name}"] = rows[120:180]
        payload[f"test_{name}"] = rows[180:280]
    np.savez(SPLITS, **payload)


def teacher_action(obs):
    """Small Cartesian demonstrator using only the public 44-value observation."""
    o = np.asarray(obs, dtype=float)
    rel_ball = o[0:3] * .4
    ball = o[3:6] * .5
    grip = o[9:12] * .5
    box_rel = o[37:40] * .5
    phase = int(np.argmax(o[40:44]))
    if phase == 0:
        pregrasp = ball + np.array([0., 0., .09])
        horizontal = float(np.linalg.norm((ball - grip)[:2]))
        if horizontal > .012:
            goal = pregrasp; close = -1.
        else:
            goal = ball + np.array([0., 0., .001])
            close = 1. if np.linalg.norm(goal - grip) < .012 else -1.
    elif phase == 1:
        goal = ball + np.array([0., 0., .125]); close = 1.
    elif phase == 2:
        goal = grip + box_rel + np.array([0., 0., .12]); close = 1.
    else:
        # Release above the box at the transfer waypoint. Lowering a closed
        # gripper into the box can push the ball against the walls before the
        # opening command arrives, so let gravity complete the placement.
        goal = grip + box_rel + np.array([0., 0., .12]); close = -1.
    delta = np.clip((goal - grip) / ACTION_DELTA_M, -1., 1.)
    if phase == 2:
        delta = np.clip(delta, -.5, .5)  # slower closed-loop carry to preserve the physical grasp
    return np.r_[delta, close].astype(np.float32)


def _advance(env, seconds):
    for _ in range(round(seconds / env.model.opt.timestep)):
        env._physics_step()
        if env.episode_failed:
            return
        env._update_phases()
        if env.success_time is not None:
            return


def baseline_trial(state, task_mode="place", physics_hook=None):
    """IK waypoint reference. All ball movement and release remain physical."""
    env = PandaPickPlaceEnv(seed=0, task_mode=task_mode)
    env.physics_hook = physics_hook
    env.reset(options={"state": state}); start_time = float(env.data.time)
    p = env.initial_ball.copy(); box = env.box_target.copy()
    pregrasp = p + np.array([0., 0., .09])
    try:
        env.move_cartesian(pregrasp, max(.35, np.linalg.norm(pregrasp-env.grip)/.16), "baseline_approach")
        if not env.episode_failed:
            env.move_cartesian(p + np.array([0., 0., .001]), .65, "baseline_descend")
        env.opening = 0.
        if not env.episode_failed:
            _advance(env, .65)
        both = {"left_finger", "right_finger"} <= env.contacts()[1]
        if task_mode == "pick" and both and env.max_bilateral_run >= .25:
            env.move_cartesian(p + np.array([0., 0., .125]), .9, "baseline_lift")
            if not env.episode_failed:
                _advance(env, .18)
        elif task_mode == "place" and both and env.max_bilateral_run >= .25:
            env.move_cartesian(p + np.array([0., 0., .125]), .9, "baseline_lift")
            if not env.episode_failed:
                _advance(env, .18)
            if not env.episode_failed and env.phase >= 2:
                env.move_cartesian(box + np.array([0., 0., .12]),
                                   max(.45, np.linalg.norm(box + np.array([0., 0., .12])-env.grip)/.06),
                                   "baseline_transfer")
                if not env.episode_failed and env.phase >= 3:
                    env.move_cartesian(box + np.array([0., 0., BOX_RELEASE_OFFSET]), .35, "baseline_lower")
                    env.opening = 255.; env.last_gripper_command = -1.
                    _advance(env, 1.2)
    except Exception as exc:
        env.episode_failed = True; env.failure_reason = f"baseline_exception: {type(exc).__name__}: {exc}"
    info = env.info(env.failure_reason == "ball_fell_outside_worktable")
    info["duration_s"] = float(env.data.time - start_time)
    info["wall_s"] = None
    info["task_mode"] = task_mode
    env.close()
    return info


def smoke_check(preflight_count=24):
    finite = finite_difference_self_test()
    if not finite["all_checks_pass"]:
        raise AssertionError(f"PPO finite-difference check failed: {finite}")
    env = PandaPickPlaceEnv(seed=38, task_mode="place")
    rng = np.random.default_rng(38); rows = []
    for i in range(preflight_count):
        state = make_states(rng, 1, fixed_box=(i % 2 == 0))[0]
        env.reset(options={"state": state})
        ball = env.ball; box = env.box_target
        targets = [ball+[0,0,.09], ball+[0,0,.001], ball+[0,0,.125],
                   box+[0,0,.12], box+[0,0,.007]]
        failures = []
        for k, goal in enumerate(targets):
            try:
                env.ik(goal)
            except Exception as exc:
                failures.append({"waypoint": k, "error": str(exc)})
        rows.append({"state_index": i, "ik_failures": failures,
                     "ball_xyz": ball.tolist(), "box_xyz": box.tolist(),
                     "start_q": env.start_q.tolist()})
    obs, info = env.reset(seed=38)
    if obs.shape != (OBS_SIZE,) or not np.isfinite(obs).all():
        raise AssertionError("invalid Task 3 observation")
    result = {"ppo_finite_difference": finite, "observation_shape": list(obs.shape),
              "action_shape": [4], "preflight_states": preflight_count,
              "reachable_states": sum(not r["ik_failures"] for r in rows),
              "unreachable": [r for r in rows if r["ik_failures"]],
              "cpu_only": True, "no_applied_forces": bool(not np.any(env.data.qfrc_applied) and not np.any(env.data.xfrc_applied)),
              "schema": [{"name": n, "indices": list(ix), "scale_or_encoding": u,
                          "source_and_future_sensor": source}
                         for (n, ix, u), (_, source) in zip(OBS_SCHEMA, OBS_SOURCE_METADATA)]}
    (OUT / "preflight.json").write_text(json.dumps({"summary": result, "states": rows}, indent=2), encoding="utf-8")
    env.close()
    return result


def collect_demos(states, task_mode, name):
    observations = []; actions = []; episodes = []
    env = PandaPickPlaceEnv(seed=51, task_mode=task_mode)
    for i, state in enumerate(states):
        episode_obs = []; episode_act = []
        obs, _ = env.reset(seed=51+i, options={"state": state})
        final = {}
        for _ in range(env.max_steps):
            action = teacher_action(obs); episode_obs.append(obs.copy()); episode_act.append(action.copy())
            obs, reward, term, trunc, final = env.step(action)
            if term or trunc: break
        final = env.info()
        final["episode"] = i + 1
        final["success"] = bool(final["success"])
        episodes.append(final)
        if final["success"]:
            observations.extend(episode_obs); actions.extend(episode_act)
        print(f"BC demo {name} {i+1}/{len(states)} success={final['success']} phase={final['phase']}", flush=True)
    env.close()
    dataset = {"observations": np.asarray(observations, dtype=np.float32),
               "actions": np.asarray(actions, dtype=np.float32)}
    np.savez(OUT / f"expert_{name}.npz", **dataset)
    save_rows(OUT / f"expert_{name}.json", episodes)
    return dataset, episodes


def train_bc(dataset, agent, epochs=200, name="bc"):
    t0 = time.perf_counter()
    loss = agent.behavior_clone(dataset["observations"], dataset["actions"], epochs=epochs)
    elapsed = time.perf_counter() - t0
    agent.save(OUT / f"{name}.npz")
    return loss, elapsed


def train_ppo(agent, task_mode, states, steps, seed, name, bc_coef=.5, rollout=512):
    env = PandaPickPlaceEnv(seed=seed, task_mode=task_mode)
    rng = np.random.default_rng(seed+1); obs, _ = env.reset(seed=seed, options={"state": states[0]})
    history = []; sample_count = 0; ep_return = 0.; episode_returns = []; t0 = time.perf_counter()
    while sample_count < steps:
        n = min(rollout, steps - sample_count)
        obs_batch=[]; latent_batch=[]; logp_batch=[]; reward_batch=[]; done_batch=[]; value_batch=[]; teacher_batch=[]
        for _ in range(n):
            action, latent, value, logp = agent.act(obs)
            teacher = teacher_action(obs)
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)
            obs_batch.append(obs.copy()); latent_batch.append(latent); logp_batch.append(logp)
            reward_batch.append(reward); done_batch.append(done); value_batch.append(value); teacher_batch.append(teacher)
            sample_count += 1; ep_return += reward; obs = next_obs
            if done:
                episode_returns.append({"return": float(ep_return), "success": bool(info["success"]),
                                        "failure": info["failure"], "duration_s": info["sim_time_s"]})
                ep_return = 0.
                state = states[rng.integers(0, len(states))]
                obs, _ = env.reset(options={"state": state})
        values = np.asarray(value_batch); rewards = np.asarray(reward_batch); dones = np.asarray(done_batch, dtype=float)
        last_value = 0. if dones[-1] else agent.value(obs)
        adv = np.zeros(n); gae = 0.; gamma=.99; lam=.95
        for t in range(n-1, -1, -1):
            nonterminal = 1. - dones[t]
            nxt = last_value if t == n-1 else values[t+1]
            delta = rewards[t] + gamma*nxt*nonterminal - values[t]
            gae = delta + gamma*lam*nonterminal*gae; adv[t] = gae
        returns = adv + values
        updates = agent.update(np.asarray(obs_batch), np.asarray(latent_batch), np.asarray(logp_batch),
                               adv, returns, np.asarray(teacher_batch), epochs=6, batch=64,
                               bc_coef=bc_coef)
        rec = {"timesteps": sample_count, "mean_reward": float(rewards.mean()),
               "episodes_completed": len(episode_returns),
               "successes_completed": sum(x["success"] for x in episode_returns),
               "mean_policy_loss": float(np.mean([x["policy_loss"] for x in updates])),
               "mean_value_loss": float(np.mean([x["value_loss"] for x in updates])),
               "mean_bc_loss": float(np.mean([x["bc_loss"] for x in updates])),
               "mean_scaled_bc_policy_grad_ratio": float(np.mean([x["scaled_bc_to_policy_grad_ratio"] for x in updates])),
               "wall_s": time.perf_counter()-t0}
        history.append(rec); print(json.dumps(rec), flush=True)
        agent.save(OUT / f"{name}.npz")
        (OUT / f"train_{name}.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    env.close()
    return history


def evaluate(method, states, task_mode, outpath, agent=None):
    rows=[]
    if method == "baseline":
        for i, state in enumerate(states):
            row = baseline_trial(state, task_mode); row["trial"] = i+1; rows.append(row)
            save_rows(outpath, rows)
        return rows
    env = PandaPickPlaceEnv(seed=90, task_mode=task_mode)
    for i, state in enumerate(states):
        obs, _ = env.reset(seed=90+i, options={"state": state}); t0=time.perf_counter()
        for _ in range(env.max_steps):
            action, latent, value, logp = agent.act(obs, deterministic=True)
            obs, reward, term, trunc, info = env.step(action)
            if term or trunc: break
        row = dict(info); row.update({"trial": i+1, "method": method,
                                      "wall_s": time.perf_counter()-t0,
                                      "duration_s": info["sim_time_s"]})
        rows.append(row); save_rows(outpath, rows)
        print(f"{method} {task_mode} {i+1}/{len(states)} success={row['success']}", flush=True)
    env.close()
    return rows


def save_rows(path, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=2, default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x.item() if isinstance(x, np.generic) else str(x)), encoding="utf-8")
    if rows:
        with path.with_suffix(".csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def summarize(rows):
    n = max(len(rows), 1); successes = [r for r in rows if r.get("success")]
    def metric(name, default=None):
        values = [r.get("event_times_s", {}).get(name) for r in rows]
        values = [v for v in values if v is not None]
        return float(np.mean(values)) if values else default
    times = [float(r.get("duration_s", r.get("sim_time_s", 0.))) for r in rows]
    return {"n": len(rows), "successes": len(successes), "success_rate": len(successes)/n,
            "grasp_rate": sum(r.get("stable_grasp_time") is not None or r.get("bilateral_contact_s",0)>=.25 for r in rows)/n,
            "mean_cycle_time_s": float(np.mean(times)) if times else None,
            "median_cycle_time_s": float(np.median(times)) if times else None,
            "mean_first_contact_s": metric("first_contact"), "mean_stable_grasp_s": metric("stable_grasp"),
            "mean_lift_complete_s": metric("lift_complete"), "mean_transfer_complete_s": metric("transfer_complete"),
            "mean_valid_release_s": metric("valid_release"), "falls": sum(bool(r.get("fallen")) for r in rows),
            "joint_safety_violations": sum(r.get("max_joint_limit_violation_rad",0)>1e-4 for r in rows),
            "force_safety_violations": sum(r.get("max_actuator_force_excess",0)>1e-6 for r in rows),
            "unexpected_collisions": sum(bool(r.get("unexpected_robot_contacts")) for r in rows)}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode", choices=["check", "baseline", "collect", "bc", "train", "evaluate", "live"])
    p.add_argument("--stage", choices=["A", "B", "C"], default="A")
    p.add_argument("--task-mode", choices=["pick", "place"], default=None)
    p.add_argument("--count", type=int, default=8); p.add_argument("--steps", type=int, default=1024)
    p.add_argument("--epochs", type=int, default=200); p.add_argument("--seed", type=int, default=13)
    p.add_argument("--bc-coef", type=float, default=.5); p.add_argument("--method", choices=["baseline", "bc", "ppo"], default="baseline")
    p.add_argument("--checkpoint", type=str, default=None,
                   help="optional checkpoint path for live demonstration")
    p.add_argument("--viewer", action="store_true"); a=p.parse_args()
    ensure_splits(); OUT.mkdir(parents=True, exist_ok=True)
    task_mode = a.task_mode or ("pick" if a.stage == "A" else "place")
    with np.load(SPLITS) as split:
        train_states=split[f"train_{a.stage}"].copy(); val_states=split[f"validation_{a.stage}"][:max(10,a.count)].copy()
        test_states=split[f"test_{a.stage}"][:a.count].copy()
    if a.mode == "check":
        print(json.dumps(smoke_check(), indent=2)); return
    if a.mode == "baseline":
        rows=evaluate("baseline", test_states, task_mode, OUT/f"baseline_{a.stage}_{a.count}.json")
        print(json.dumps(summarize(rows), indent=2)); return
    if a.mode == "collect":
        n=min(a.count, len(train_states)); data, episodes=collect_demos(train_states[:n], task_mode, f"stage{a.stage}_{task_mode}")
        print(json.dumps({"successful_episodes":sum(x["success"] for x in episodes), "episodes":len(episodes),
                          "transition_count":len(data["observations"]), "task_mode":task_mode}, indent=2)); return
    ds_path=OUT/f"expert_stage{a.stage}_{task_mode}.npz"
    if a.mode == "bc":
        with np.load(ds_path) as d: data={k:d[k].copy() for k in d.files}
        agent=PPOAgent(OBS_SIZE, seed=a.seed)
        if a.stage == "B":
            warm = OUT / "ppo_stageA_pick.npz"
            agent.load(warm)
        loss, elapsed=train_bc(data,agent,a.epochs,f"bc_stage{a.stage}_{task_mode}")
        rows=evaluate("bc", val_states, task_mode, OUT/f"bc_stage{a.stage}_{task_mode}_validation.json",agent)
        print(json.dumps({"bc_loss":loss,"bc_wall_s":elapsed,"validation":summarize(rows)},indent=2)); return
    if a.mode == "train":
        bc_path=OUT/f"bc_stage{a.stage}_{task_mode}.npz"
        if a.stage=="B" and not bc_path.exists():
            raise FileNotFoundError("Stage B first requires successful Stage A and BC demonstrations")
        agent=PPOAgent(OBS_SIZE,seed=a.seed); agent.load(bc_path)
        history=train_ppo(agent,task_mode,train_states,a.steps,a.seed,f"ppo_stage{a.stage}_{task_mode}",a.bc_coef)
        rows=evaluate("ppo",val_states,task_mode,OUT/f"ppo_stage{a.stage}_{task_mode}_validation.json",agent)
        print(json.dumps({"rollouts":len(history),"validation":summarize(rows)},indent=2)); return
    if a.mode == "evaluate":
        if a.method=="baseline":
            agent=None
        else:
            checkpoint=OUT/f"{a.method}_stage{a.stage}_{task_mode}.npz"
            agent=PPOAgent(OBS_SIZE,seed=a.seed); agent.load(checkpoint)
        rows=evaluate(a.method,test_states,task_mode,OUT/f"{a.method}_stage{a.stage}_{task_mode}_test{a.count}.json",agent)
        print(json.dumps(summarize(rows),indent=2)); return
    if a.mode == "live":
        checkpoint = Path(a.checkpoint) if a.checkpoint else OUT/f"ppo_stage{a.stage}_{task_mode}.npz"
        if not checkpoint.is_absolute(): checkpoint = ROOT / checkpoint
        agent=PPOAgent(OBS_SIZE,seed=a.seed); agent.load(checkpoint)
        env=PandaPickPlaceEnv(seed=a.seed,task_mode=task_mode); obs,_=env.reset()
        import mujoco.viewer
        import time as time_module
        with mujoco.viewer.launch_passive(env.model,env.data) as viewer:
            with viewer.lock():
                viewer.cam.lookat[:]=[.35,-.1,.24]; viewer.cam.distance=1.65
                viewer.cam.azimuth=140; viewer.cam.elevation=-28
            wall_start=time_module.perf_counter()
            while viewer.is_running():
                action,_,_,_=agent.act(obs,deterministic=True)
                obs,reward,term,trunc,info=env.step(action); viewer.sync()
                time_module.sleep(max(0.,env.data.time-(time_module.perf_counter()-wall_start)))
                if term or trunc:
                    print(json.dumps(info, default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x.item() if isinstance(x, np.generic) else str(x)),flush=True); break
        env.close(); return


if __name__ == "__main__": main()
