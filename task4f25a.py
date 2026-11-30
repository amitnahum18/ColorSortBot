"""Task 4F.25A: S1 approach tuning with one episode-level PPO action.

The frozen 4F.24C.3 teacher, IK, reference governor and collision/safety checks
remain responsible for movement. PPO selects only bounded S1 parameters for one
approach; all later phases use the original controller unchanged.
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

import task4f24b as dual
import task4f24c as pair

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/task3/4f25"
CHECKPOINTS = OUT / "checkpoints"
SCENE = OUT / "scene_4f25_dual.xml"
COLORS = ("blue", "green", "red")
SEED_BASE_TRAIN = 42510000
SEED_EVAL = 42520000
SEED_SMOKE = 42500000
N_TRAIN = 60
N_EVAL = 30
ACTION_LOW = np.array([-1., -1., -1., -1.], dtype=np.float32)
ACTION_HIGH = np.array([1., 1., 1., 1.], dtype=np.float32)


def make_contexts(count: int, seed: int, position_jitter: float = .022) -> list[dict]:
    rng = np.random.default_rng(seed)
    colors = np.tile(np.asarray(COLORS, dtype=object), int(np.ceil(count / 3)))[:count]
    rng.shuffle(colors)
    result = []
    for i, color in enumerate(colors):
        pos = np.array([.34 + rng.uniform(-position_jitter, position_jitter),
                        -.08 + rng.uniform(-position_jitter, position_jitter), .122])
        result.append({"context_id": f"{seed}_{i:03d}", "seed": int(seed + i),
                       "color": str(color), "position_xyz_m": pos.tolist()})
    return result


def position_for_arm(ctx: dict, arm_id: str) -> np.ndarray:
    """Transfer the same local setup from arm A's base frame to another arm."""
    pos_a = np.asarray(ctx["position_xyz_m"], dtype=float)
    if arm_id == "arm_a":
        return pos_a.copy()
    sim = dual.DualArmSimulation(SCENE)
    try:
        base_a, rot_a = pair._base_frame(sim, "arm_a")
        base_b, rot_b = pair._base_frame(sim, arm_id)
        local = rot_a.T @ (pos_a - base_a)
        return base_b + rot_b @ local
    finally:
        del sim


def tuning_from_action(action: np.ndarray) -> dict[str, float]:
    a = np.clip(np.asarray(action, dtype=float), -1., 1.)
    return {
        "start_delay_s": float((a[0] + 1.) * .075),
        "pace_scale": float(.90 + (a[1] + 1.) * .225),
        "approach_height_offset_m": float(a[2] * .002),
        "action_smoothing": float((a[3] + 1.) * .15),
    }


def context_observation(ctx: dict, arm_id: str = "arm_a") -> np.ndarray:
    cache_key = f"_observation_{arm_id}"
    if cache_key in ctx:
        return np.asarray(ctx[cache_key], dtype=np.float32).copy()
    pos = position_for_arm(ctx, arm_id)
    sim = dual.DualArmSimulation(SCENE)
    try:
        colors = {"arm_a": "blue", "arm_b": "blue"}
        colors[arm_id] = ctx["color"]
        positions = {"arm_a": np.array([.34, -.08, .122]),
                     "arm_b": np.array([.90, -.08, .122])}
        positions[arm_id] = pos
        pair._reset_pair(sim, colors, positions)
        obs = pair._observation(sim, arm_id, pair.BALL_IDS[arm_id],
                                ctx["color"], 0, -1.)
        obs = pair._observation_in_local_frame(sim, arm_id, obs).astype(np.float32)
        ctx[cache_key] = obs.copy()
        return obs
    finally:
        del sim


def run_trial(ctx: dict, tuning: dict[str, float] | None = None,
              arm_id: str = "arm_a", conveyor_speed: float = 0.) -> dict:
    position = position_for_arm(ctx, arm_id)
    positions = {arm_id: position}
    colors = (ctx["color"], "blue") if arm_id == "arm_a" else ("blue", ctx["color"])
    run = pair.run_pair_episode(
        seed=int(ctx["seed"]), colors=colors, parallel=True, scene=SCENE,
        active_arms=(arm_id,), initial_positions=positions,
        controller_frame="local",
        s1_tuning=({arm_id: tuning} if tuning is not None else None),
        conveyor_speed_m_s=float(conveyor_speed))
    arm = run["arms"][arm_id]
    return {"context_id": ctx["context_id"], "seed": int(ctx["seed"]),
            "arm_id": arm_id, "color": ctx["color"],
            "start_xyz_m": position.tolist(), "tuning": arm["s1_tuning"],
            "success": bool(arm["success"]), "failure": arm["failure"],
            "phase_times_s": arm["phase_times_s"],
            "safety_events": run["safety_events"],
            "collision_events": run["collision_events"],
            "predicted_path_stop": run["predicted_path_stop"],
            "max_qvel_rad_s": run["max_joint_speed_rad_s"],
            "max_qaccel_20ms_rad_s2": run["max_joint_accel_20ms_rad_s2"],
            "sim_duration_s": run["sim_duration_s"],
            "cpu_s": run["cpu_s"], "wall_s": run["wall_s"],
            "events": run["events"],
            "safety_ok": not (run["safety_events"] or run["collision_events"] or
                               run["predicted_path_stop"] is not None)}


class EpisodePPOEnv(gym.Env):
    """Contextual one-step PPO: choose bounded parameters for a complete S1 run."""
    metadata = {"render_modes": []}

    def __init__(self, contexts: list[dict], baseline: dict[str, dict], seed: int):
        super().__init__()
        self.contexts = contexts
        self.baseline = baseline
        self.rng = np.random.default_rng(seed)
        self.order = np.arange(len(contexts)); self.rng.shuffle(self.order)
        self.cursor = 0
        self.current: dict | None = None
        self.block_rows: list[dict] = []
        self.records: list[dict] = []
        self.safety_stop = False
        self.action_space = spaces.Box(ACTION_LOW, ACTION_HIGH, dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(44,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self.cursor >= len(self.order):
            self.rng.shuffle(self.order); self.cursor = 0
        self.current = self.contexts[int(self.order[self.cursor])]
        self.cursor += 1
        return context_observation(self.current), {"context_id": self.current["context_id"]}

    def step(self, action):
        if self.current is None:
            raise RuntimeError("reset() must be called before step()")
        tuning = tuning_from_action(action)
        result = run_trial(self.current, tuning)
        result["policy_action"] = np.asarray(action, dtype=float).tolist()
        phase = result["phase_times_s"]
        s1 = phase.get("s1_approach")
        base = self.baseline[self.current["context_id"]]
        base_s1 = base["phase_times_s"].get("s1_approach")
        cycle = phase.get("cycle")
        if not result["safety_ok"]:
            reward = -150.0
        elif not result["success"] or s1 is None or base_s1 is None:
            reward = -80.0
        else:
            # Matched baseline-relative S1 time dominates; full-cycle time and
            # successful physical sorting preserve downstream ability.
            reward = float(25.0 + 8.0 * (base_s1 - s1) - .15 * cycle)
        result["baseline_s1_approach_s"] = base_s1
        result["s1_speedup_s"] = (None if s1 is None or base_s1 is None else base_s1 - s1)
        result["reward"] = reward
        self.block_rows.append(result)
        self.records.append(result)
        dump_rows(OUT / "ppo_training_trials.json", self.records)
        if not result["safety_ok"]:
            self.safety_stop = True
        return context_observation(self.current), reward, True, False, result


class StopOnSafety(BaseCallback):
    def _on_step(self) -> bool:
        if any(self.training_env.get_attr("safety_stop")):
            return False
        return True


def dump_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    def encode(value):
        if isinstance(value, np.generic): return value.item()
        if isinstance(value, np.ndarray): return value.tolist()
        if isinstance(value, Path): return str(value)
        raise TypeError(f"not JSON serializable: {type(value).__name__}")
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=2, default=encode), encoding="utf-8")
    flat = []
    for r in rows:
        flat.append({k: (json.dumps(v, ensure_ascii=False, default=encode) if isinstance(v, (dict, list)) else v)
                     for k, v in r.items()})
    if flat:
        with path.with_suffix(".csv").open("w", newline="", encoding="utf-8-sig") as f:
            fieldnames = list(dict.fromkeys(k for row in flat for k in row))
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader(); writer.writerows(flat)


def run_sweep() -> list[dict]:
    # One matched setup per color is the short feasibility sweep; the later
    # independent evaluation supplies broader position variation.
    contexts = make_contexts(3, SEED_SMOKE, position_jitter=.012)
    sweep_path = OUT / "s1_action_sweep.json"
    rows = json.loads(sweep_path.read_text(encoding="utf-8")) if sweep_path.exists() else []
    complete_ids = {sid for sid in {r["sweep_id"] for r in rows}
                    if sum(r["sweep_id"] == sid for r in rows) == 6}
    for i, ctx in enumerate(contexts):
        if i in complete_ids:
            continue
        baseline = run_trial(ctx)
        rows.append({"sweep_id": i, "setting": "baseline", **baseline})
        for name, tuning in (
                ("pace_1.20", {"pace_scale": 1.20}),
                ("pace_1.30", {"pace_scale": 1.30}),
                ("delay_0.10", {"start_delay_s": .10}),
                ("height_plus_2mm", {"approach_height_offset_m": .002}),
                ("smooth_0.30", {"action_smoothing": .30})):
            result = run_trial(ctx, tuning)
            rows.append({"sweep_id": i, "setting": name, **result})
            if not result["safety_ok"]:
                dump_rows(OUT / "s1_action_sweep.json", rows)
                raise RuntimeError(f"safety gate failed during controlled action sweep: {name} {ctx}")
            print(json.dumps({"sweep_context": i + 1, "color": ctx["color"],
                              "setting": name, "success": result["success"],
                              "s1_s": result["phase_times_s"].get("s1_approach"),
                              "cycle_s": result["phase_times_s"].get("cycle")}, ensure_ascii=False), flush=True)
        dump_rows(OUT / "s1_action_sweep.json", rows)
        print(json.dumps({"action_sweep_context": i + 1, "total": len(contexts)}), flush=True)
    return rows


def train() -> dict:
    OUT.mkdir(parents=True, exist_ok=True); CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    archived_training = OUT / "training_raw.json"
    if archived_training.exists():
        previous = json.loads(archived_training.read_text(encoding="utf-8"))
        if previous.get("training_stop_reason") or previous.get("training_episodes", 0) >= N_TRAIN:
            return previous
    pair.build_pair_scene(SCENE)
    sweep = run_sweep()
    sweep_baseline = [r for r in sweep if r["setting"] == "baseline"]
    sweep_fast = [r for r in sweep if r["setting"] == "pace_1.20"]
    if (not all(x["success"] and x["safety_ok"] and x["phase_times_s"].get("s1_approach") is not None
                for x in sweep_baseline + sweep_fast) or
            np.mean([x["phase_times_s"]["s1_approach"] for x in sweep_fast]) >=
            np.mean([x["phase_times_s"]["s1_approach"] for x in sweep_baseline])):
        summary = {"decision": "NO-GO", "reason": "controlled S1 speed action did not show safe improvement",
                   "sweep_contexts": len(sweep_baseline)}
        (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        return summary

    # A short low-speed moving-ball pilot follows the stationary feasibility
    # sweep. The original 0.02 m/s conveyor command and all physics stay fixed.
    moving_contexts = make_contexts(3, SEED_SMOKE + 100, position_jitter=.006)
    moving_path = OUT / "moving_ball_pilot.json"
    moving_rows = json.loads(moving_path.read_text(encoding="utf-8")) if moving_path.exists() else []
    moving_done = {r["context_id"] for r in moving_rows}
    for ctx in moving_contexts:
        if ctx["context_id"] in moving_done:
            continue
        row = run_trial(ctx, conveyor_speed=.02)
        row["conveyor_command_m_s"] = .02
        moving_rows.append(row)
        dump_rows(moving_path, moving_rows)
        print(json.dumps({"moving_pilot": len(moving_rows), "color": ctx["color"],
                          "success": row["success"], "failure": row["failure"],
                          "s1_s": row["phase_times_s"].get("s1_approach"),
                          "safety_ok": row["safety_ok"]}, ensure_ascii=False), flush=True)
        if not row["safety_ok"]:
            summary = {"decision": "NO-GO", "reason": "safety stop in low-speed moving-ball pilot",
                       "moving_pilot": moving_rows}
            (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
            return summary

    train_contexts = make_contexts(N_TRAIN, SEED_BASE_TRAIN)
    baseline_path = OUT / "s1_train_baseline.json"
    baseline_rows = json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path.exists() else []
    completed_baseline_ids = {r["context_id"] for r in baseline_rows}
    for i, ctx in enumerate(train_contexts, 1):
        if ctx["context_id"] in completed_baseline_ids:
            continue
        row = run_trial(ctx)
        baseline_rows.append(row); dump_rows(baseline_path, baseline_rows)
        if not row["success"] or not row["safety_ok"] or row["phase_times_s"].get("s1_approach") is None:
            raise RuntimeError(f"baseline gate failed before PPO at {ctx['context_id']}: {row['failure']}")
        if i % 5 == 0:
            print(json.dumps({"baseline_completed": i, "target": N_TRAIN,
                              "mean_s1_s": float(np.mean([x["phase_times_s"]["s1_approach"]
                                                           for x in baseline_rows]))}), flush=True)
    baseline_by_id = {r["context_id"]: r for r in baseline_rows}
    env = EpisodePPOEnv(train_contexts, baseline_by_id, seed=SEED_BASE_TRAIN + 9)
    from stable_baselines3.common.env_checker import check_env
    checker_context = train_contexts[:1]
    checker_path = OUT / "gymnasium_checker_smoke.json"
    if checker_path.exists():
        checker_rows = json.loads(checker_path.read_text(encoding="utf-8"))
        if not checker_rows or not all(r.get("success") and r.get("safety_ok") for r in checker_rows):
            raise RuntimeError("previous Gymnasium checker smoke was not safely successful")
    else:
        checker_env = EpisodePPOEnv(checker_context,
            {checker_context[0]["context_id"]: baseline_by_id[checker_context[0]["context_id"]]},
            seed=42525002)
        check_env(checker_env, warn=True)
        if checker_env.safety_stop:
            raise RuntimeError("random-action Gymnasium checker smoke raised a safety stop")
        dump_rows(checker_path, checker_env.block_rows)
        checker_env.close()
    model = PPO("MlpPolicy", env, seed=42525001, device="cpu", n_steps=10,
                batch_size=10, n_epochs=5, learning_rate=5e-4, gamma=0.0,
                gae_lambda=0.0, ent_coef=.005, clip_range=.2, verbose=0,
                policy_kwargs={"net_arch": [32, 32]})
    training_rows = []
    started = time.perf_counter()
    previous_block_advantage = None
    stop_reason = None
    for block in range(1, 7):
        model.learn(total_timesteps=10, reset_num_timesteps=(block == 1), progress_bar=False,
                    callback=StopOnSafety())
        checkpoint = CHECKPOINTS / f"ppo_s1_arm_a_ep{block*10:03d}"
        model.save(str(checkpoint))
        # Each callback transition is a completed physical episode.
        current_block = list(env.block_rows)
        training_rows.extend(current_block)
        env.block_rows = []
        if env.safety_stop:
            stop_reason = "safety event; training stopped immediately"
        elif current_block:
            advantage = float(np.mean([r.get("s1_speedup_s", 0.) or 0. for r in current_block]))
            if previous_block_advantage is not None and advantage < previous_block_advantage - .15:
                stop_reason = "matched S1 improvement deteriorated by more than 0.15 s across blocks"
            previous_block_advantage = advantage
        if block in (1, 3, 6):
            print(json.dumps({"training_block": block, "episodes": block * 10,
                              "checkpoint": str(checkpoint) + ".zip"}), flush=True)
        # Safety callbacks set this shared flag as soon as a rollout reports it.
        if stop_reason:
            print(json.dumps({"training_stopped": True, "reason": stop_reason,
                              "episodes": len(training_rows)}, ensure_ascii=False), flush=True)
            break
    env.close()
    train_seconds = time.perf_counter() - started
    dump_rows(OUT / "ppo_training_trials.json", training_rows)
    model.save(str(OUT / "ppo_s1_arm_a_candidate"))
    action_matrix = np.asarray([r["policy_action"] for r in training_rows], dtype=float)
    action_stats = ({"mean": action_matrix.mean(axis=0).tolist(),
                     "std": action_matrix.std(axis=0).tolist(),
                     "fraction_near_bounds_per_dimension": (np.abs(action_matrix) >= .98).mean(axis=0).tolist()}
                    if len(action_matrix) else None)
    result = {"action_sweep": sweep, "moving_pilot": moving_rows,
              "baseline_train": baseline_rows,
              "training": training_rows, "training_wall_s": train_seconds,
              "action_stats": action_stats,
              "training_stop_reason": stop_reason,
              "training_episodes": len(training_rows),
              "checkpoint": str(OUT / "ppo_s1_arm_a_candidate.zip")}
    (OUT / "training_raw.json").write_text(json.dumps(result, indent=2, ensure_ascii=False,
        default=lambda x: x.item() if isinstance(x, np.generic) else x.tolist() if isinstance(x, np.ndarray) else str(x)),
        encoding="utf-8")
    return result


def evaluate(model_path: Path) -> dict:
    model = PPO.load(str(model_path), device="cpu")
    contexts = make_contexts(N_EVAL, SEED_EVAL)
    rows = []
    for index, ctx in enumerate(contexts, 1):
        baseline = run_trial(ctx)
        programmed = run_trial(ctx, {"pace_scale": 1.20})
        action, _ = model.predict(context_observation(ctx, "arm_a"), deterministic=True)
        learned = run_trial(ctx, tuning_from_action(action))
        row = {"context": ctx, "baseline": baseline, "programmed_1_20": programmed,
               "ppo": learned, "ppo_action": np.asarray(action, dtype=float).tolist()}
        rows.append(row)
        dump_rows(OUT / "paired_evaluation.json", rows)
        print(json.dumps({"evaluation": index, "target": N_EVAL,
                          "color": ctx["color"], "baseline_ok": baseline["success"] and baseline["safety_ok"],
                          "programmed_ok": programmed["success"] and programmed["safety_ok"],
                          "ppo_ok": learned["success"] and learned["safety_ok"],
                          "s1_s": {k: v["phase_times_s"].get("s1_approach")
                                   for k, v in (("baseline", baseline), ("programmed", programmed), ("ppo", learned))}},
                         ensure_ascii=False), flush=True)
        if not baseline["safety_ok"] or not programmed["safety_ok"] or not learned["safety_ok"]:
            raise RuntimeError(f"safety gate failed during matched evaluation at {ctx['context_id']}")
    return summarize_evaluation(rows)


def evaluate_arm_b(model_path: Path, count: int = 15) -> dict:
    model = PPO.load(str(model_path), device="cpu")
    contexts = make_contexts(count, SEED_EVAL + 5000)
    rows = []
    for index, ctx in enumerate(contexts, 1):
        baseline = run_trial(ctx, arm_id="arm_b")
        action, _ = model.predict(context_observation(ctx, "arm_b"), deterministic=True)
        learned = run_trial(ctx, tuning_from_action(action), arm_id="arm_b")
        rows.append({"context": ctx, "baseline": baseline, "ppo": learned,
                     "ppo_action": np.asarray(action, dtype=float).tolist()})
        dump_rows(OUT / "arm_b_transfer.json", rows)
        print(json.dumps({"arm_b_transfer": index, "target": count,
                          "color": ctx["color"], "baseline_ok": baseline["success"] and baseline["safety_ok"],
                          "ppo_ok": learned["success"] and learned["safety_ok"]}, ensure_ascii=False), flush=True)
        if not baseline["safety_ok"] or not learned["safety_ok"]:
            raise RuntimeError(f"arm_b transfer safety failure at {ctx['context_id']}")
    summary = summarize_evaluation([{"context": r["context"], "baseline": r["baseline"],
                                    "programmed_1_20": r["baseline"], "ppo": r["ppo"]} for r in rows])
    summary["n_independent_contexts"] = len(rows)
    return summary


def evaluate_moving_pilot(model_path: Path, contexts: list[dict]) -> list[dict]:
    model = PPO.load(str(model_path), device="cpu")
    rows = []
    for ctx in contexts:
        baseline = run_trial(ctx, conveyor_speed=.02)
        action, _ = model.predict(context_observation(ctx, "arm_a"), deterministic=True)
        learned = run_trial(ctx, tuning_from_action(action), conveyor_speed=.02)
        row = {"context": ctx, "conveyor_command_m_s": .02,
               "baseline": baseline, "ppo": learned,
               "ppo_action": np.asarray(action, dtype=float).tolist()}
        rows.append(row); dump_rows(OUT / "moving_ball_pilot_comparison.json", rows)
        if not baseline["safety_ok"] or not learned["safety_ok"]:
            raise RuntimeError(f"moving pilot safety failure at {ctx['context_id']}")
    return rows


def record_parallel_comparison(model_path: Path) -> dict:
    import subprocess
    import imageio.v2 as imageio
    import imageio_ffmpeg
    from PIL import Image, ImageDraw, ImageFont
    model = PPO.load(str(model_path), device="cpu")
    video_dir = OUT / "videos"; video_dir.mkdir(parents=True, exist_ok=True)
    seed = 42525090
    ctx = make_contexts(1, seed, position_jitter=.004)[0]
    ctx["color"] = "blue"
    pos_a = np.asarray(ctx["position_xyz_m"], dtype=float)
    pos_b = position_for_arm(ctx, "arm_b")
    positions = {"arm_a": pos_a, "arm_b": pos_b}
    colors = ("blue", "red")
    action, _ = model.predict(context_observation(ctx, "arm_a"), deterministic=True)
    cases = {"before": None, "after": tuning_from_action(action)}
    metadata = {"seed": seed, "colors": colors, "cases": {}, "fps": 30,
                "codec": "H.264/libx264", "simulation_time_not_accelerated": True}
    camera = mujoco.MjvCamera(); mujoco.mjv_defaultCamera(camera)
    camera.lookat[:] = [.49, .28, .17]; camera.distance = 2.65
    camera.azimuth = 138; camera.elevation = -27
    font = ImageFont.load_default()
    workspace = {"arm_b": (np.array([.30, .20, .08]), np.array([.86, .55, .40]))}
    for name, tuning in cases.items():
        video = video_dir / f"parallel_{name}.mp4"
        writer = imageio.get_writer(str(video), fps=30, codec="libx264",
                                    pixelformat="yuv420p", macro_block_size=1,
                                    ffmpeg_params=["-movflags", "+faststart", "-crf", "20"])
        renderer = None; next_frame = [0.]; frames = 0; result = None
        def capture(world, states):
            nonlocal renderer, frames
            if renderer is None:
                renderer = mujoco.Renderer(world.model, height=600, width=1000)
            while world.data.time + 1e-9 >= next_frame[0]:
                renderer.update_scene(world.data, camera=camera)
                frame = Image.fromarray(renderer.render())
                draw = ImageDraw.Draw(frame)
                draw.rectangle((10, 10, 990, 72), fill=(16, 24, 34))
                draw.text((20, 16), f"4F.25A {name.upper()} | sim {world.data.time:.2f}s | sorted {sum(s['sorted'] for s in states.values())}",
                          fill=(255, 255, 255), font=font)
                draw.text((20, 40), f"arm_a blue phase {states['arm_a']['phase']} | arm_b red phase {states['arm_b']['phase']}",
                          fill=(190, 220, 255), font=font)
                writer.append_data(np.asarray(frame)); frames += 1; next_frame[0] += 1/30
        try:
            result = pair.run_pair_episode(seed, colors, parallel=True, scene=SCENE,
                initial_positions=positions, controller_frame="local", frame_callback=capture,
                manager_workspace_overrides=workspace,
                s1_tuning=({"arm_a": tuning} if tuning is not None else None))
        finally:
            writer.close()
            if renderer is not None: renderer.close()
        decode = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(video),
                                 "-f", "null", "-"], capture_output=True, text=True)
        metadata["cases"][name] = {"video": str(video.relative_to(ROOT)), "frames": frames,
            "bytes": video.stat().st_size, "decoded_ok": decode.returncode == 0,
            "success": result["success"], "duration_s": result["sim_duration_s"],
            "arms": {a: {"success": d["success"], "failure": d["failure"],
                         "phase_times_s": d["phase_times_s"]} for a, d in result["arms"].items()},
            "safety_events": len(result["safety_events"]),
            "collision_events": len(result["collision_events"]), "tuning": tuning}
        if decode.returncode or not result["success"] or result["safety_events"] or result["collision_events"]:
            raise RuntimeError(f"parallel video trial {name} failed validation")
    (video_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    return metadata


def write_plots(evaluation: dict, training: list[dict]) -> None:
    import matplotlib.pyplot as plt
    methods = ("baseline", "programmed_1_20", "ppo")
    labels = ("Baseline", "Programmed ×1.20", "PPO")
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.bar(labels, [evaluation["methods"][m]["s1_mean_s"] for m in methods],
           color=("#61758a", "#4a9a76", "#4579bd"))
    ax.set_ylabel("S1 approach time (simulation seconds)"); ax.grid(axis="y", alpha=.25)
    fig.tight_layout(); fig.savefig(OUT / "s1_time_comparison.png", dpi=160); plt.close(fig)
    if training:
        fig, ax = plt.subplots(figsize=(8, 4.6))
        x = np.arange(1, len(training) + 1)
        y = [r.get("s1_speedup_s") for r in training]
        ax.plot(x, y, marker=".", alpha=.8); ax.axhline(0, color="black", linewidth=.8)
        ax.set_xlabel("PPO training episode"); ax.set_ylabel("S1 time saved vs matched baseline (s)")
        ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(OUT / "ppo_s1_learning_curve.png", dpi=160); plt.close(fig)


def summarize_evaluation(rows: list[dict]) -> dict:
    def extract(key: str, phase: str) -> np.ndarray:
        return np.asarray([r[key]["phase_times_s"].get(phase, np.nan) for r in rows], dtype=float)
    metrics = {}
    for key in ("baseline", "programmed_1_20", "ppo"):
        s1 = extract(key, "s1_approach")
        s2 = extract(key, "s2_grasp")
        cycle = extract(key, "cycle")
        trials = [r[key] for r in rows]
        metrics[key] = {
            "successes": int(sum(r["success"] for r in trials)),
            "safety_events": int(sum(not r["safety_ok"] for r in trials)),
            "s1_mean_s": float(np.nanmean(s1)), "s1_median_s": float(np.nanmedian(s1)),
            "s2_mean_s": float(np.nanmean(s2)), "cycle_mean_s": float(np.nanmean(cycle)),
            "cycle_median_s": float(np.nanmedian(cycle)),
            "max_qvel_rad_s": float(max(r["max_qvel_rad_s"] for r in trials)),
            "max_qaccel_20ms_rad_s2": float(max(r["max_qaccel_20ms_rad_s2"] for r in trials)),
            "s1_by_color_mean_s": {color: float(np.nanmean([r[key]["phase_times_s"].get("s1_approach", np.nan)
                for r in rows if r["context"]["color"] == color])) for color in COLORS},
            "cycle_by_color_mean_s": {color: float(np.nanmean([r[key]["phase_times_s"].get("cycle", np.nan)
                for r in rows if r["context"]["color"] == color])) for color in COLORS},
        }
    base_s1, ppo_s1 = extract("baseline", "s1_approach"), extract("ppo", "s1_approach")
    base_cycle, ppo_cycle = extract("baseline", "cycle"), extract("ppo", "cycle")
    return {"n_paired_contexts": len(rows), "methods": metrics,
            "ppo_minus_baseline_s1_mean_s": float(np.nanmean(ppo_s1 - base_s1)),
            "ppo_s1_time_reduction_percent": float(100. * (np.nanmean(base_s1)-np.nanmean(ppo_s1)) /
                                                     np.nanmean(base_s1)),
            "ppo_minus_baseline_cycle_mean_s": float(np.nanmean(ppo_cycle-base_cycle)),
            "s1_complete_all": bool(np.isfinite(base_s1).all() and np.isfinite(ppo_s1).all()),
            "safe_success_all": all(r[k]["success"] and r[k]["safety_ok"]
                                     for r in rows for k in ("baseline", "programmed_1_20", "ppo"))}


def main() -> None:
    trained = train()
    if trained.get("training_stop_reason"):
        # A completed run that stopped on safety is terminal for this task;
        # do not silently start another PPO or validation series on rerun.
        import finalize_4f25a
        finalize_4f25a.main()
        return
    if trained.get("decision") == "NO-GO":
        return
    evaluation = evaluate(OUT / "ppo_s1_arm_a_candidate.zip")
    (OUT / "evaluation_summary.json").write_text(json.dumps(evaluation, indent=2, ensure_ascii=False), encoding="utf-8")
    transfer = evaluate_arm_b(OUT / "ppo_s1_arm_a_candidate.zip", count=15)
    (OUT / "arm_b_transfer_summary.json").write_text(json.dumps(transfer, indent=2, ensure_ascii=False), encoding="utf-8")
    moving_comparison = evaluate_moving_pilot(OUT / "ppo_s1_arm_a_candidate.zip",
        make_contexts(3, SEED_SMOKE + 100, position_jitter=.006))
    baseline = evaluation["methods"]["baseline"]
    ppo = evaluation["methods"]["ppo"]
    programmed = evaluation["methods"]["programmed_1_20"]
    decision = "GO" if (evaluation["safe_success_all"] and ppo["s1_mean_s"] < baseline["s1_mean_s"] and
                        ppo["cycle_mean_s"] <= baseline["cycle_mean_s"] and
                        ppo["s1_mean_s"] <= programmed["s1_mean_s"] + .05 and
                        transfer["methods"]["ppo"]["successes"] == transfer["n_independent_contexts"] and
                        transfer["methods"]["ppo"]["safety_events"] == 0 and
                        all(r["baseline"]["safety_ok"] and r["ppo"]["safety_ok"]
                            for r in moving_comparison)) else "NO-GO"
    summary = {"decision": decision, "baseline": baseline, "programmed_1_20": programmed,
               "ppo": ppo, "paired_evaluation": evaluation,
               "arm_b_transfer": transfer, "moving_ball_pilot_comparison": moving_comparison,
               "training_episodes": trained.get("training_episodes"),
               "training_wall_s": trained.get("training_wall_s"),
               "moving_pilot": trained.get("moving_pilot", [])}
    if decision == "GO":
        summary["parallel_video_comparison"] = record_parallel_comparison(OUT / "ppo_s1_arm_a_candidate.zip")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    write_plots(evaluation, trained.get("training", []))
    report = ["# ColorSortBot — Task 4F.25A: S1 Approach Optimization", "",
              f"## החלטה: {decision}", "",
              "מדיניות PPO בחרה פרמטרי S1 מוגבלים; בקר התנועה, IK, governor ומסנן הבטיחות נותרו אחראים לביצוע.",
              "המדיניות הופעלה על arm_a בלבד; S2–S6 נשארו בבקר המקורי.", "",
              f"- אפיזודות PPO: {trained.get('training_episodes')}",
              f"- זמן אימון שעון CPU: {trained.get('training_wall_s', 0):.1f} שניות",
              f"- S1 ממוצע: בסיס {baseline['s1_mean_s']:.3f}s; האצה מתוכנתת 1.20 {programmed['s1_mean_s']:.3f}s; PPO {ppo['s1_mean_s']:.3f}s",
              f"- מחזור מלא ממוצע: בסיס {baseline['cycle_mean_s']:.3f}s; האצה מתוכנתת {programmed['cycle_mean_s']:.3f}s; PPO {ppo['cycle_mean_s']:.3f}s",
              f"- צמצום זמן S1 של PPO מול הבסיס: {evaluation['ppo_s1_time_reduction_percent']:.2f}%",
              f"- שיעורי הצלחה ובטיחות: בסיס {baseline['successes']}/{N_EVAL}, מתוכנת {programmed['successes']}/{N_EVAL}, PPO {ppo['successes']}/{N_EVAL}; אירועי בטיחות {baseline['safety_events']}/{programmed['safety_events']}/{ppo['safety_events']}",
              "", "## מיפוי השלבים", "",
              "S1 החדש הוא מעבר מ־assignment לנקודת pre-grasp תקפה בתוך phase 0. S2 הוא מ־pre-grasp לאחיזה דו־אצבעית מאומתת. S3 (הרמה), S4 (נשיאה), S5 (שחרור והתייצבות 0.5s) ו־S6 (חזרה) נשארו ללא שינוי. זמני `grasp` המקוריים נשמרו לצד הפיצול החדש.",
              "", "## מגבלות", "",
              "הפעולה היא בחירת פרמטרים מוגבלים פעם אחת לכל S1, לא שליטה מוטורית ישירה. בדיקת הכדורים הנעים נעשתה/תדווח בנפרד; תוצאת מסוע אינה הוכחה להכללה רציפה.",
              "", "## קבצים", "",
              "תוצאות מזווגות: `paired_evaluation.json`; סיכום: `summary.json`; מודל מועמד: `ppo_s1_arm_a_candidate.zip`."]
    (OUT / "report_he.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        OUT.mkdir(parents=True, exist_ok=True)
        failure = {"decision": "NO-GO", "error_type": type(exc).__name__, "error": str(exc)}
        (OUT / "failure.json").write_text(json.dumps(failure, ensure_ascii=False, indent=2), encoding="utf-8")
        raise
