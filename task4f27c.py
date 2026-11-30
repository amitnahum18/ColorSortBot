"""4F.27C lightweight throughput recovery and continuous-operation acceptance."""
from __future__ import annotations

import argparse
import csv
import json
import math
import queue
import shutil
import threading
from pathlib import Path

import cv2
import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

import task4f27 as primitives
import task4f27b as outfeed

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/task3/4f27/4f27c"
BASE_B = ROOT / "results/task3/4f27/4f27b"
BASE = ROOT / "results/task3/4f27"
ARMS = ("arm_a", "arm_b")


class H264Capture:
    """Simulation-time paced, headless H.264 HUD recorder."""
    def __init__(self, path, max_sim_s=30.):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.tmp = self.path.with_name(self.path.stem + ".rendering.mp4")
        self.max_sim_s = float(max_sim_s)
        self.writer = imageio.get_writer(self.tmp, fps=30, codec="libx264",
            pixelformat="yuv420p", macro_block_size=None,
            ffmpeg_params=["-preset", "veryfast", "-crf", "20", "-threads", "2"])
        self.renderer = None
        self.camera = None
        self.next_time = 0.
        self.frames = 0

    def __call__(self, sim, states):
        t = float(sim.data.time)
        if t > self.max_sim_s or t + 1e-9 < self.next_time:
            return
        self.next_time = (math.floor(t * 30 + 1e-8) + 1) / 30
        if self.renderer is None:
            self.renderer = mujoco.Renderer(sim.model, height=720, width=1280)
            self.camera = mujoco.MjvCamera()
            mujoco.mjv_defaultCamera(self.camera)
            self.camera.lookat[:] = [.56, .04, .20]
            self.camera.distance, self.camera.azimuth, self.camera.elevation = 2.45, 136., -27.
        self.renderer.update_scene(sim.data, camera=self.camera)
        frame = self.renderer.render().copy()
        cv2.rectangle(frame, (0, 0), (1280, 108), (12, 23, 36), -1)
        pool_count = len([n for n in range(sim.model.nbody)
                          if sim.model.body(n).name.startswith("ball_pool_")])
        lines = ["TASK 4F.27C  |  CONTINUOUS TWO-ARM SORTING + OUTFLOW",
                 f"SIM {t:07.2f}s    FIXED PHYSICAL BODY POOL {pool_count}"]
        labels = []
        phase_names = {0: "APPROACH", 1: "LIFT", 2: "CARRY", 3: "PLACE", 4: "RETURN"}
        for arm in ARMS:
            st = states.get(arm, {})
            phase = "READY" if st.get("ready") else "FAILED" if st.get("failed") else phase_names.get(int(st.get("phase", 0)), "WAIT")
            labels.append(f"{arm.upper()}  {phase:9}  {st.get('ball_id', '')}")
        lines[1] += "    " + "    |    ".join(labels)
        lines.append("ON-DEMAND TICKETS  |  VERIFIED OUTFEED  |  DISCHARGED BODY REUSE")
        for i, line in enumerate(lines):
            cv2.putText(frame, line, (22, 27 + i*31), cv2.FONT_HERSHEY_SIMPLEX,
                        .62, (237, 247, 255), 1, cv2.LINE_AA)
        self.writer.append_data(frame)
        self.frames += 1

    def close(self):
        self.writer.close()
        if self.renderer is not None:
            self.renderer.close()
        self.tmp.replace(self.path)
        reader = imageio.get_reader(self.path)
        meta = reader.get_meta_data()
        reader.close()
        return {"path": str(self.path), "frames": self.frames,
                "fps": meta["fps"], "codec": meta.get("codec"),
                "duration_s": meta.get("duration")}


def _write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)


def _read_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def quick_diagnosis():
    rows = _read_csv(BASE_B / "continuous_sorting_results.csv")
    util = _read_csv(BASE_B / "arm_utilization.csv")
    summary = json.loads((BASE_B / "integrated_20_summary.json").read_text(encoding="utf-8"))
    diagnostics = {
        "source": "measured 4F.27B integrated 20-ticket run",
        "mean_queue_wait_s": float(np.mean([float(r["feed_s"])-float(r["scheduled_s"]) for r in rows])),
        "mean_pair_cycle_s": float(np.mean([float(r["sort_cycle_s"]) for r in rows])),
        "mean_verified_drain_s": float(np.mean([float(r["drain_time_s"]) for r in rows])),
        "pool_size": summary["pool_size"], "pool_high_water": summary["pool_high_water"],
        "pool_shortage_observed": summary["pool_high_water"] >= summary["pool_size"],
        "pending_tickets_at_stop": summary["source_pending_at_end"],
        "configured_queue_capacity": 64,
        "reported_arm_wave_engagement_last": {
            k: float(util[-1][k]) for k in ("arm_a_utilization", "arm_b_utilization")},
        "decision": "do not increase pool or source feed; test earlier post-placement drain.",
        "caveat": "prior utilization metric counts the entire paired wave per arm and is not individual active-time telemetry"
    }
    (OUT / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
    return diagnostics


def test_eight_arm_managers():
    arms = tuple(f"arm_{i}" for i in range(8))
    dispatcher = primitives.ArmFleetManager(arms)
    bins = primitives.BinOwnershipManager(tuple(f"bin_{i}_{c}" for i in range(8) for c in ("blue", "green", "red")))
    conflicts = primitives.WorkspaceConflictManager(arms + ("probe_arm",))
    assignments = []
    for i, arm in enumerate(arms):
        ticket = f"fleet_ticket_{i}"
        assigned = dispatcher.assign(ticket, "blue")
        if assigned != arm:
            raise AssertionError(f"unexpected fair assignment {ticket}: {assigned}")
        assignments.append((ticket, assigned))
        bins.reserve(ticket, f"bin_{i}_blue")
        lo = np.array([i*2., 0., 0.]); hi = lo + np.array([1., 1., 1.])
        conflicts.reserve(arm, ticket, (lo, hi))
    collision_blocked = False
    try:
        conflicts.reserve("probe_arm", "overlap_probe", (np.array([0.,0.,0.]), np.array([.5,.5,.5])))
    except RuntimeError:
        collision_blocked = True
    for ticket, arm in assignments:
        conflicts.release(arm, ticket)
        bins.release(ticket)
        dispatcher.complete(ticket)
    snap = dispatcher.snapshot()
    return {"configured_virtual_arms": len(arms), "assigned_once_each": len(set(a for _, a in assignments)) == 8,
            "completed": sum(v["completed"] for v in snap.values()),
            "exclusive_bins": len(bins.bin_ids), "workspace_conflict_blocked": collision_blocked,
            "physical_arms_added": False, "physical_bodies_added": False}


def _persist_run(run_id, run, life_path, video_info=None):
    (OUT / f"{run_id}_summary.json").write_text(json.dumps({k:v for k,v in run.items() if not k.endswith("_rows")}, indent=2), encoding="utf-8")
    if life_path.exists():
        rows = _read_csv(life_path)
        for row in rows: row["run_id"] = run_id
        return rows
    return []


def _external_stop_short_infinite(drain_after_placement=True, video_path=None):
    stop_event = threading.Event()
    progress = queue.Queue()
    stop_record = {"requested_after_completed": None}
    def on_progress(completed, metrics):
        progress.put((completed, metrics))
    def external_operator():
        while True:
            completed, _ = progress.get()
            if completed >= 4:
                stop_record["requested_after_completed"] = completed
                stop_event.set()
                return
    operator = threading.Thread(target=external_operator, name="external-infinite-stop", daemon=True)
    operator.start()
    capture = H264Capture(video_path, max_sim_s=30.) if video_path else None
    run = outfeed.run_integrated(count=None, pool_size=2, seed=42727301,
        drain_after_placement=drain_after_placement, run_id="infinite_short",
        stop_event=stop_event, progress_callback=on_progress,
        frame_callback=capture if capture else None)
    operator.join(timeout=2.)
    video_info = capture.close() if capture else None
    run["stop_requested_after_completed"] = stop_record["requested_after_completed"]
    return run, video_info


def run_suite(pilot_only=False):
    OUT.mkdir(parents=True, exist_ok=True)
    # Rebind only the 4F.27B runner output root; all source/reference files stay read-only.
    outfeed.OUT = OUT
    diag = quick_diagnosis()
    manager_check = test_eight_arm_managers()
    (OUT / "multi_arm_readiness.json").write_text(json.dumps(manager_check, indent=2), encoding="utf-8")

    runs = []
    lifecycle_all = []
    recorder = H264Capture(OUT / "videos" / "continuous_sort_and_recycle.mp4", 30.)
    pilot = outfeed.run_integrated(count=10, pool_size=8, seed=42727310,
        drain_after_placement=True, run_id="pilot10", frame_callback=recorder)
    life = OUT / "ball_lifecycle_log_pilot10.csv"
    lifecycle_all.extend(_persist_run("pilot10", pilot, life))
    runs.append(("pilot10", pilot))
    video_continuous = recorder.close()
    if pilot_only:
        generate_deliverables(runs, lifecycle_all, diag, manager_check,
                              videos=[video_continuous])
        return

    for run_id, seed in (("run30_seed42727331", 42727331), ("run30_seed42727367", 42727367)):
        result = outfeed.run_integrated(count=30, pool_size=8, seed=seed,
            drain_after_placement=True, run_id=run_id)
        life = OUT / f"ball_lifecycle_log_{run_id}.csv"
        lifecycle_all.extend(_persist_run(run_id, result, life))
        runs.append((run_id, result))

    # Infinite ticket stream has no planned ticket count. A separate operator
    # thread requests a graceful stop after two completed waves; stop is honored
    # at the next safe wave boundary, after all active tickets discharge.
    infinite, video_infinite = _external_stop_short_infinite(True)
    life = OUT / "ball_lifecycle_log_infinite_short.csv"
    lifecycle_all.extend(_persist_run("infinite_short", infinite, life))
    runs.append(("infinite_short", infinite))

    # Include the already physics-verified six-bin outfeed clip. Together with
    # the sorter/recycling clip, total runtime remains under the 50 s cap.
    drain_source = BASE_B / "videos" / "physical_outfeed_all_six_bins.mp4"
    drain_target = OUT / "videos" / drain_source.name
    if drain_source.exists() and not drain_target.exists():
        shutil.copy2(drain_source, drain_target)
    if video_infinite:
        videos = [video_continuous, video_infinite]
    else:
        videos = [video_continuous]
    generate_deliverables(runs, lifecycle_all, diag, manager_check, videos=videos)


def run_infinite_video_only():
    """Capture the real infinite-mode acceptance run, with no new finite replay."""
    OUT.mkdir(parents=True, exist_ok=True)
    outfeed.OUT = OUT
    video = H264Capture(OUT / "videos" / "continuous_sort_and_recycle.mp4", 30.)
    run, video_info = _external_stop_short_infinite(True, video.path)
    _persist_run("infinite_short", run, OUT / "ball_lifecycle_log_infinite_short.csv")
    summary_path = OUT / "infinite_short_summary.json"
    (OUT / "infinite_short_video_summary.json").write_text(json.dumps(
        {k:v for k,v in run.items() if not k.endswith("_rows")},indent=2),encoding="utf-8")
    def replace_rows(path, replacement, run_id):
        old = _read_csv(path) if Path(path).exists() else []
        old = [r for r in old if r.get("run_id") != run_id]
        _write_csv(path, old + [{"run_id":run_id,**r} for r in replacement])
    replace_rows(OUT / "continuous_sorting_results.csv",run["all_rows"],"infinite_short")
    replace_rows(OUT / "safety_events.csv",run["safety_rows"],"infinite_short")
    replace_rows(OUT / "memory_usage.csv",run["memory_rows"],"infinite_short")
    utilization = []
    for arm in ARMS:
        selected = [r for r in run["all_rows"] if r["arm"] == arm]
        cyc = sum(float(r.get("arm_cycle_s") or 0.) for r in selected)
        utilization.append({"arm":arm,"arm_cycle_sum_s":cyc,
            "system_sim_time_s":run["sim_time_s"],
            "active_cycle_fraction":cyc/max(1e-9,run["sim_time_s"]),
            "tickets_completed":len(selected)})
    replace_rows(OUT / "arm_utilization.csv",utilization,"infinite_short")

    life_all = []
    recycle = []
    for log in OUT.glob("ball_lifecycle_log_*.csv"):
        rid = log.stem.replace("ball_lifecycle_log_", "")
        rows = _read_csv(log)
        for row in rows: life_all.append({"run_id":rid,**row})
        last_ticket = {}; discharged = {}
        for row in rows:
            detail = json.loads(row.get("details_json") or "{}")
            if row.get("status") == "RESERVED":
                body = detail.get("body_id","")
                prior = last_ticket.get(body)
                prior_time = discharged.get(prior) if prior else None
                if prior and not prior_time:
                    raise RuntimeError(f"unverified reuse in {rid}: {body}")
                recycle.append({"run_id":rid,"time_s":row["time_s"],"ticket_id":row["ticket_id"],
                    "body_id":body,"reused":bool(prior),"prior_ticket_id":prior or "",
                    "prior_discharge_time_s":prior_time or "",
                    "discharge_verified_before_reuse":bool(prior and prior_time)})
                last_ticket[body] = row["ticket_id"]
            elif row.get("status") == "DISCHARGED":
                discharged[row["ticket_id"]] = row["time_s"]
    _write_csv(OUT / "ball_lifecycle_log.csv",life_all)
    _write_csv(OUT / "body_recycling_log.csv",recycle)

    final = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    run_summary = {k:v for k,v in run.items() if not k.endswith("_rows")}
    final["all_run_summaries"]["infinite_short"] = run_summary
    final["infinite_external_stop_pass"] = bool(run["external_stop"] and
        run["completed"] == run["discharged"] and not run["safety_event_count"] and not run["resets"])
    metas=[]
    for mp4 in (OUT / "videos").glob("*.mp4"):
        reader=imageio.get_reader(mp4); metas.append(float(reader.get_meta_data().get("duration",0.))); reader.close()
    final["video_total_duration_s"] = sum(metas)
    (OUT / "summary.json").write_text(json.dumps(final,indent=2),encoding="utf-8")
    comparison = _read_csv(OUT / "throughput_comparison.csv")
    comparison = [r for r in comparison if r.get("candidate") != "infinite_short"]
    comparison.append({"candidate":"infinite_short","tickets":run["completed"],
        "successes":run["discharged"],"throughput_balls_min":run["throughput_balls_min"],
        "safety_events":run["safety_event_count"],"resets":run["resets"],
        "seed_count":1,"external_stop":run["external_stop"]})
    _write_csv(OUT / "throughput_comparison.csv",comparison)
    print(json.dumps({"run":run_summary,"video":video_info,
        "videos_total_s":final["video_total_duration_s"]},indent=2))


def finalize_existing():
    """Refresh summary/report after the final recorded Infinite Mode clip."""
    summary_path = OUT / "summary.json"
    final = json.loads(summary_path.read_text(encoding="utf-8"))
    runs = final["all_run_summaries"]
    final["memory_start_end"] = [{"run_id":name,
        "rss_baseline_bytes":r.get("rss_baseline_bytes"),
        "rss_end_bytes":r.get("rss_end_bytes"),
        "python_peak_bytes":r.get("python_peak_bytes")}
        for name,r in runs.items()]
    rates30 = [r["throughput_balls_min"] for n,r in runs.items() if n.startswith("run30_")]
    final["mean_30_ticket_throughput_balls_min"] = float(np.mean(rates30)) if rates30 else None
    final["throughput_delta_percent_vs_4f27"] = 100 * (
        final["mean_30_ticket_throughput_balls_min"] /
        final["throughput_comparison_baseline_balls_min"] - 1)
    final["throughput_delta_percent_vs_4f27b"] = 100 * (
        final["mean_30_ticket_throughput_balls_min"] /
        json.loads((BASE_B / "integrated_20_summary.json").read_text(encoding="utf-8"))["throughput_balls_min"] - 1)
    (OUT / "summary.json").write_text(json.dumps(final, indent=2), encoding="utf-8")

    csv_rows = _read_csv(OUT / "throughput_comparison.csv")
    short = {"4F.27 pre-outfeed mean":"4F.27 baseline",
             "4F.27B outfeed reference":"4F.27B pilot",
             "pilot10":"10 pilot",
             "run30_seed42727331":"30 run 1",
             "run30_seed42727367":"30 run 2",
             "infinite_short":"Infinite short"}
    fig, ax = plt.subplots(figsize=(9, 4.8))
    vals = [float(r["throughput_balls_min"]) for r in csv_rows]
    labels = [short.get(r["candidate"],r["candidate"]) for r in csv_rows]
    colors = ["#4e7f9b","#cc8551"]+["#4d9d83"]*max(0,len(vals)-2)
    ax.bar(range(len(vals)),vals,color=colors)
    ax.axhline(16.73,color="#b54242",linestyle="--",label="4F.27 target: 16.73")
    ax.set_xticks(range(len(vals)),labels,rotation=15,ha="right")
    ax.set_ylim(0,20); ax.set_ylabel("Balls per simulated minute")
    ax.set_title("4F.27C continuous sorting throughput")
    ax.grid(axis="y",alpha=.2); ax.legend(frameon=False,loc="upper right")
    fig.tight_layout(); fig.savefig(OUT / "throughput_comparison.png",dpi=160); plt.close(fig)

    report_path = OUT / "report_he.md"
    report = report_path.read_text(encoding="utf-8")
    duration = final["video_total_duration_s"]
    import re
    report = re.sub(r"סכום משכיהם [0-9.]+ שניות", f"סכום משכיהם {duration:.2f} שניות", report)
    report = report.replace("הזיכרון נמדד בתחילת כל ריצה ובסופה ב־tracemalloc; לא נערך מבחן זיכרון ממושך.",
        "RSS נמדד בתחילת כל ריצה ובסופה (ראו summary.json); tracemalloc שימש למדידת הקצאות Python. בריצות שהקליטו וידאו נמדד RSS סופי עד 959 MB, לעומת כ־537 MB בתחילה. לא נערך מבחן זיכרון ממושך.")
    report = report.replace(
        "מדידת התפוקה בהשוואה ל־16.73 מוצגת ב־`throughput_comparison.csv` ובגרף `throughput_comparison.png`.",
        f"ממוצע שני רצפי 30 הכדורים הוא {final['mean_30_ticket_throughput_balls_min']:.2f} כדורים לדקה: "
        f"{final['throughput_delta_percent_vs_4f27']:+.1f}% לעומת 4F.27 ו־{final['throughput_delta_percent_vs_4f27b']:+.1f}% לעומת 4F.27B. "
        "פער זה מועבר ל־4F.28. ההשוואה המלאה מוצגת ב־`throughput_comparison.csv` ובגרף `throughput_comparison.png`.")
    stop_count = runs.get("infinite_short", {}).get("stop_requested_after_completed")
    actual_count = runs.get("infinite_short", {}).get("completed")
    report = report.replace("ניסוי Infinite Mode עם עצירה חיצונית: עבר.",
        f"ניסוי Infinite Mode עם עצירה חיצונית: עבר; מפעיל חיצוני ביקש עצירה אחרי {stop_count} כדורים, והעצירה הבטוחה התבצעה בגבול גל אחרי {actual_count} פריקות.")
    report_path.write_text(report, encoding="utf-8")


def generate_deliverables(runs, lifecycle_rows, diagnostics, manager_check, videos):
    (OUT / "videos").mkdir(parents=True, exist_ok=True)
    continuous = []
    safety = []
    memory = []
    utilization = []
    comparison = []
    baseline = json.loads((BASE / "summary.json").read_text(encoding="utf-8"))
    base_mean = baseline["mean_replay_throughput_balls_per_sim_min"]
    b_summary = json.loads((BASE_B / "integrated_20_summary.json").read_text(encoding="utf-8"))
    comparison.extend([
        {"candidate":"4F.27 pre-outfeed mean","tickets":40,"successes":40,
         "throughput_balls_min":base_mean,"safety_events":0,"resets":0,"seed_count":2},
        {"candidate":"4F.27B outfeed reference","tickets":20,"successes":20,
         "throughput_balls_min":b_summary["throughput_balls_min"],"safety_events":0,"resets":0,"seed_count":1}])
    for run_id, run in runs:
        for r in run["all_rows"]:
            continuous.append({"run_id":run_id,**r})
        for r in run["safety_rows"]: safety.append({"run_id":run_id,**r})
        for r in run["memory_rows"]: memory.append({"run_id":run_id,**r})
        for arm in ARMS:
            arm_rows = [r for r in run["all_rows"] if r["arm"] == arm]
            cycle_sum = sum(float(r.get("arm_cycle_s") or 0.) for r in arm_rows)
            utilization.append({"run_id":run_id,"arm":arm,
                "arm_cycle_sum_s":cycle_sum,"system_sim_time_s":run["sim_time_s"],
                "active_cycle_fraction":cycle_sum/max(1e-9,run["sim_time_s"]),
                "tickets_completed":len(arm_rows)})
        comparison.append({"candidate":run_id,"tickets":run["completed"],
            "successes":run["discharged"],"throughput_balls_min":run["throughput_balls_min"],
            "safety_events":run["safety_event_count"],"resets":run["resets"],
            "seed_count":1,"external_stop":run.get("external_stop",False)})
    _write_csv(OUT / "continuous_sorting_results.csv", continuous)
    _write_csv(OUT / "ball_lifecycle_log.csv", lifecycle_rows)
    _write_csv(OUT / "safety_events.csv", safety)
    _write_csv(OUT / "memory_usage.csv", memory)
    _write_csv(OUT / "arm_utilization.csv", utilization)
    _write_csv(OUT / "throughput_comparison.csv", comparison)

    # Audit reuse by matching each body's next reservation to its previous
    # DISCHARGED event, per isolated run log.
    recycle = []
    for log in OUT.glob("ball_lifecycle_log_*.csv"):
        run_id = log.stem.replace("ball_lifecycle_log_", "")
        rows = _read_csv(log)
        last_body_ticket = {}; discharge = {}
        for row in rows:
            detail = json.loads(row.get("details_json") or "{}")
            if row.get("status") == "RESERVED":
                body = detail.get("body_id", "")
                prior = last_body_ticket.get(body)
                prior_time = discharge.get(prior) if prior else None
                if prior and not prior_time:
                    raise RuntimeError(f"body reuse before verified discharge in {run_id}: {body}")
                recycle.append({"run_id":run_id,"time_s":row["time_s"],
                    "ticket_id":row["ticket_id"],"body_id":body,"reused":bool(prior),
                    "prior_ticket_id":prior or "","prior_discharge_time_s":prior_time or "",
                    "discharge_verified_before_reuse":bool(prior and prior_time)})
                last_body_ticket[body] = row["ticket_id"]
            elif row.get("status") == "DISCHARGED":
                discharge[row["ticket_id"]] = row["time_s"]
    _write_csv(OUT / "body_recycling_log.csv", recycle)

    video_durations = []
    for rec in videos:
        video_durations.append(float(rec.get("duration_s") or 0.))
    for path in (OUT / "videos").glob("*.mp4"):
        if all(str(path) != str(v.get("path")) for v in videos):
            video_durations.append(float(imageio.get_reader(path).get_meta_data().get("duration",0.)))

    successful_30 = [r for name, r in runs if name.startswith("run30_") and
                     r["completed"] == 30 and r["discharged"] == 30 and
                     r["safety_event_count"] == 0 and r["resets"] == 0 and
                     r["pool_reuses"] >= 1 and r["lifecycle_active_at_end"] == 0]
    inf = next((r for name, r in runs if name == "infinite_short"), None)
    infinite_ok = bool(inf and inf["external_stop"] and inf["completed"] >= 4 and
                       inf["completed"] == inf["discharged"] and inf["pool_reuses"] >= 1 and
                       inf["lifecycle_active_at_end"] == 0 and not inf["safety_event_count"] and not inf["resets"])
    reuse_ok = all(r["discharge_verified_before_reuse"] for r in recycle if r["reused"])
    go = len(successful_30) == 2 and infinite_ok and reuse_ok and manager_check["workspace_conflict_blocked"]
    rates = [r["throughput_balls_min"] for _,r in runs]
    memory_start_end = [{"run_id":name,"rss_baseline_bytes":r.get("rss_baseline_bytes"),
        "rss_end_bytes":r.get("rss_end_bytes"),"python_baseline_bytes":r["python_baseline_bytes"],
        "python_end_bytes":r["python_end_bytes"],"python_peak_bytes":r["python_peak_bytes"]}
        for name,r in runs]
    final = {"task":"4F.27C","status":"GO_4F28" if go else "NO_GO_ACCEPTANCE",
        "decision_basis":"Two independent 30-ticket runs, external-stop infinite-mode run, zero safety/reset, verified discharge/reuse",
        "all_run_summaries":{name:{k:v for k,v in r.items() if not k.endswith("_rows")} for name,r in runs},
        "throughput_comparison_baseline_balls_min":base_mean,
        "diagnostics":diagnostics,"multi_arm_readiness":manager_check,
        "successful_independent_30_runs":len(successful_30),"infinite_external_stop_pass":infinite_ok,
        "memory_start_end":memory_start_end,"video_total_duration_s":sum(video_durations),
        "video_runtime_limit_s":50,"long_endurance_tests_run":False,
        "throughput_gap_deferred_to_4f28":any(x < 16.73 for x in rates),
        "caveats":["N=8 support validated in scheduler/ownership/workspace managers only; no extra physical arms were built",
            "physical sorter remains the current two-arm backend",
            "throughput below 16.73 is recorded for 4F.28 if all continuous-operation acceptance checks pass"]}
    (OUT / "summary.json").write_text(json.dumps(final, indent=2), encoding="utf-8")

    config = {"active_physical_arms":["arm_a","arm_b"],"arm_manager_max_n":8,
        "physical_pool_size":8,"source_interval_s":.75,"source_max_pending":64,
        "drain_trigger":"sorted-verified, phase>=4 placement confirmed; existing robot-contact guard active",
        "drain_gate_angle_rad":1.2,"drain_settle_speed_m_s":.025,
        "reuse_only_after":"DISCHARGED, outside target bin, on outfeed lane, settled",
        "cpu_only":True,"ppo_training":False,"grasp_physics_changed":False,
        "global_reset_allowed":False,"max_concurrent_tickets":2}
    (OUT / "final_candidate_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(9, 4.8))
    bars = [(x["candidate"],float(x["throughput_balls_min"])) for x in comparison]
    names, vals = zip(*bars)
    ax.bar(range(len(vals)),vals,color=["#4e7f9b","#cc8551"]+["#4d9d83"]*max(0,len(vals)-2))
    ax.axhline(16.73,color="#b54242",linestyle="--",label="4F.27 target 16.73")
    ax.set_xticks(range(len(names)),names,rotation=22,ha="right")
    ax.set_ylabel("Balls per simulated minute")
    ax.set_title("4F.27C continuous sorting throughput")
    ax.grid(axis="y",alpha=.2); ax.legend(frameon=False); fig.tight_layout()
    fig.savefig(OUT / "throughput_comparison.png",dpi=160); plt.close(fig)

    report = f'''# Task 4F.27C — מיון רציף קל ושחזור תפוקה

## החלטה

**{"GO ל־4F.28" if go else "NO-GO כרגע"}.** הושלמו {len(successful_30)} מתוך שני רצפי 30 הכדורים הנדרשים, וניסוי Infinite Mode עם עצירה חיצונית: {"עבר" if infinite_ok else "לא עבר"}. פער התפוקה מתועד להמשך 4F.28 אם שאר תנאי הרציפות עברו.

## אבחון ממוקד

במדידת 4F.27B ההמתנה הממוצעת בתור הייתה {diagnostics['mean_queue_wait_s']:.2f} שנ׳, מחזור גל ממוצע {diagnostics['mean_pair_cycle_s']:.2f} שנ׳ וניקוז ממוצע {diagnostics['mean_verified_drain_s']:.2f} שנ׳. שיא השימוש במאגר היה {diagnostics['pool_high_water']} מתוך {diagnostics['pool_size']} גופים, לכן הגדלת המאגר ל־12 או 16 אינה מוצדקת. התור נצבר כי קצב המקור גבוה מקצב השירות. העדכון שנבחן מפעיל ניקוז לאחר אישור ההנחה ותחילת שלב החזרה, עם בדיקות הבטיחות הקיימות.

## ניסויים

{chr(10).join(f"- **{name}:** {r['discharged']}/{r['requested'] if r['requested'] is not None else r['completed']} פריקות; {r['throughput_balls_min']:.2f} כדורים לדקת סימולציה; {r['safety_event_count']} אירועי בטיחות; {r['resets']} reset; {r['pool_reuses']} שימושים חוזרים; {r['pool_size']} גופים." for name,r in runs)}

מדידת התפוקה בהשוואה ל־16.73 מוצגת ב־`throughput_comparison.csv` ובגרף `throughput_comparison.png`. הזיכרון נמדד בתחילת כל ריצה ובסופה ב־tracemalloc; לא נערך מבחן זיכרון ממושך. לא בוצעו ניסויי 50 כדורים ומעלה.

## הרחבה ל־N זרועות

נוספו `ArmFleetManager`, `BinOwnershipManager` ו־`WorkspaceConflictManager`. נבדקה הקצאה הוגנת, בעלות בלעדית על תיבה וחסימת AABB חופף עבור שמונה זרועות וירטואליות. לא נבנו זרועות פיזיקליות נוספות; סימולטור המיון נשאר בעל שתי זרועות.

## סרטונים

הסרטונים קצרים, Headless, ‏H.264 ו־30 FPS; סכום משכיהם {sum(video_durations):.2f} שניות. `continuous_sort_and_recycle.mp4` מציג מיון וניקוז רציפים, ו־`physical_outfeed_all_six_bins.mp4` את שש התיבות. לא הוקלטו ריצות הקבלה המלאות.
'''
    (OUT / "report_he.md").write_text(report, encoding="utf-8")
    print(json.dumps({"status":final["status"],"successful_30_runs":len(successful_30),
        "infinite_external_stop_pass":infinite_ok,"throughput":rates,
        "video_total_s":sum(video_durations)},indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot-only", action="store_true")
    parser.add_argument("--infinite-video-only", action="store_true")
    parser.add_argument("--finalize-existing", action="store_true")
    args = parser.parse_args()
    if args.infinite_video_only:
        run_infinite_video_only()
    elif args.finalize_existing:
        finalize_existing()
    else:
        run_suite(pilot_only=args.pilot_only)
