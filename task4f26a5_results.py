"""Independent acceptance, Pareto analysis, report and rollout rendering."""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import contextmanager
import csv
import json
from math import ceil
import os
from pathlib import Path
from statistics import mean

import numpy as np

from task4f26a5 import (ARMS, BASE, COLORS, CONDITIONS, ENGINEERING, OUT, REFERENCE,
                        START, aggregate, case, evaluate, jobs, panel, rank, read, table, trial, write)


PHASES = ("wait_s", "approach_s", "final_grasp_s", "stabilize_s", "lift_s", "carry_s",
          "release_s", "settle_s", "return_s", "cycle_s")
NUMERIC = PHASES + ("elapsed_s", "attempt_s", "cpu_s", "correction_mean", "filter_interventions",
                       "rejected_fraction", "grasp_s", "roll", "speed", "joint_speed_rad_s",
                       "joint_acceleration_rad_s2")
VALIDATION = ("success", "safety", "sorted", "wrong_bin", "drop", "grasp", "lift", "carry")


def load_json(name, default=None):
    path = OUT / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def typed(name):
    if not (OUT/name).exists():
        return []
    rows = read(name)
    for row in rows:
        for key in VALIDATION:
            row[key] = row.get(key) == "True"
        for key in NUMERIC:
            row[key] = float(row[key]) if row.get(key) else None
        for key in ("seed", "episode"):
            row[key] = int(row[key])
    return rows


def stats_for(rows, label):
    stats = aggregate(rows, label)
    stats["wrong_bins"] = sum(r["wrong_bin"] for r in rows)
    return stats


def checkpoint_shortlist():
    progress = read("training_progress.csv")
    safe = [r for r in progress if int(r["safety_events"]) == 0 and r["candidate"] != START]
    state = load_json("training_state.json", {})
    if not safe:
        return ()
    reliability = max(safe, key=lambda row: (float(row["success_rate"]), float(row["effective_balls_min"])))
    comparable = [r for r in safe if r["success_count"] == reliability["success_count"] and r["mean_cycle_s"]]
    fast = min(comparable, key=lambda row: float(row["mean_cycle_s"])) if comparable else reliability
    throughput = max(safe, key=lambda row: float(row["effective_balls_min"]))
    speed = [r for r in safe if float(r["time_multiplier"]) > 1.]
    accelerated = max(speed, key=lambda row: (float(row["success_rate"]), float(row["effective_balls_min"])),
                      default=reliability)
    labels = (state.get("selected"), reliability["candidate"], fast["candidate"],
              throughput["candidate"], accelerated["candidate"])
    return tuple(dict.fromkeys(n for n in labels if n and n != START))


def frontier(stats):
    eligible = [r for r in stats if r["safety_events"] == r["wrong_bins"] == 0 and r["mean_cycle_s"] is not None]

    def dominates(a, b):
        dims_a = (a["success_rate"], -a["mean_cycle_s"], a["effective_balls_min"])
        dims_b = (b["success_rate"], -b["mean_cycle_s"], b["effective_balls_min"])
        return all(x >= y for x, y in zip(dims_a, dims_b)) and dims_a != dims_b

    return [dict(**x, pareto=not any(dominates(y, x) for y in eligible)) for x in eligible]


def pairs(split, count, stationary=False):
    return [[case(split, 2*k+a, arm, COLORS[(k+(k//3)+2*a) % 3],
                  0. if stationary else CONDITIONS[k % 3])
             for a, arm in enumerate(ARMS)] for k in range(count)]


def grouped_jobs(groups, labels, cohort):
    return [(starts, label, cohort, i) for label in labels for i, starts in enumerate(groups)]


def collect_phase_comparison(data, cohort):
    out = []
    reference_name = REFERENCE if cohort == "stationary" else START
    reference = {(r["seed"], r["arm"]): r for r in data if r["candidate"] == reference_name and r["success"]}
    for label in dict.fromkeys(r["candidate"] for r in data):
        for arm in ARMS:
            successes = [r for r in data if r["candidate"] == label and r["arm"] == arm and r["success"]]
            matches = [(r, reference[r["seed"], arm]) for r in successes if (r["seed"], arm) in reference]
            for phase in PHASES:
                times = [r[phase] for r in successes if r[phase] is not None]
                deltas = [r[phase]-ref[phase] for r, ref in matches if r[phase] is not None and ref[phase] is not None]
                out.append(dict(cohort=cohort, candidate=label, arm=arm, phase=phase,
                                successful_n=len(times), mean_s=mean(times) if times else None,
                                matched_n=len(deltas), paired_delta_s=mean(deltas) if deltas else None))
    return out


def acceptance(workers):
    shortlist = checkpoint_shortlist()
    previous = typed("reference_panel.csv")
    if len(previous) != 180:
        previous = evaluate(jobs(panel("fixed", 10), (REFERENCE, ENGINEERING, START), "fixed"),
                            workers, "reference_panel.csv")
    retained = {}
    for path in sorted(OUT.glob("stage_*_evaluation.csv")):
        for row in typed(path.name):
            retained[row["candidate"], row["seed"]] = row
    required = [(starts, label, group, n) for starts, label, group, n in jobs(panel("fixed",10), shortlist, "fixed")
                if (label, starts[0].seed) not in retained]
    new = evaluate(required, workers, "continuation_panel.csv") if required else []
    data = previous + new + [r for (name,_), r in retained.items() if name in shortlist]
    stats = [stats_for([r for r in data if r["candidate"] == label], label)
             for label in (REFERENCE, ENGINEERING, START, *shortlist)]
    learned = [r for r in stats if r["candidate"] not in (REFERENCE, ENGINEERING) and
               r["safety_events"] == r["wrong_bins"] == 0]
    if not learned:
        learned = [r for r in stats if r["candidate"] == START]
    selected = max(learned, key=rank)["candidate"]
    end = load_json("training_end.json", {})
    table("checkpoint_evaluation.csv", data)
    table("speed_vs_success.csv", stats)
    table("pareto_frontier.csv", frontier(stats))
    write("selection.json", dict(selected=selected, candidates=stats, train=end,
                                eligible_for_acceptance=selected in {x["candidate"] for x in learned}))
    table("phase_time_comparison.csv", collect_phase_comparison(data, "fixed"))
    print("Fixed-panel candidate", selected, flush=True)

    general = evaluate(jobs(panel("generalization",3), tuple(dict.fromkeys((START,selected))), "generalization"),
                       workers, "generalization_evaluation.csv")
    write("generalization_summary.json", [stats_for([r for r in general if r["candidate"] == n], n)
                                         for n in dict.fromkeys((START,selected))])

    test = evaluate(jobs(panel("test",30),(selected,),"acceptance"), workers, "moving_ball_validation.csv")
    write("moving_summary.json", {a: stats_for([r for r in test if r["arm"] == a], selected) for a in ARMS})
    print("Moving", {a: sum(r["success"] for r in test if r["arm"] == a) for a in ARMS}, flush=True)

    group = pairs("parallel",100)
    parallel = evaluate(grouped_jobs(group,(selected,),"acceptance_parallel"), workers, "parallel_validation.csv")
    by_episode = defaultdict(list)
    for row in parallel:
        by_episode[row["episode"]].append(row)
    elapsed = sum(max(row["attempt_s"] for row in entries) for entries in by_episode.values())
    write("parallel_summary.json", dict(candidate=selected, episodes=len(by_episode),
          fully_successful=sum(len(entries)==2 and all(r["success"] for r in entries) for entries in by_episode.values()),
          success_balls=sum(r["success"] for r in parallel), sorted=sum(r["sorted"] for r in parallel),
          safety_events=sum(any(r["safety"] for r in entries) for entries in by_episode.values()),
          drops=sum(r["drop"] for r in parallel), wrong_bins=sum(r["wrong_bin"] for r in parallel),
          seconds=elapsed, throughput=60*sum(r["sorted"] for r in parallel)/elapsed))
    print("Parallel", load_json("parallel_summary.json"), flush=True)

    stationary = evaluate(grouped_jobs(pairs("stationary",15,True),(REFERENCE,selected),"stationary"),
                          workers, "stationary_regression.csv")
    old = {(r["episode"],r["arm"]):r for r in stationary if r["candidate"] == REFERENCE}
    new = [r for r in stationary if r["candidate"] == selected]
    fields = ("success","safety","drop","wrong_bin","elapsed_s","stabilize_s")
    parity = sum(all(r[key] == old[r["episode"],r["arm"]][key] for key in fields) for r in new)
    write("stationary_summary.json", dict(paired_matches=parity, pairs=len(new),
                                         reference_success=sum(r["success"] for r in old.values()),
                                         selected_success=sum(r["success"] for r in new)))
    table("phase_time_comparison.csv", collect_phase_comparison(data,"fixed")+
          collect_phase_comparison(general,"generalization")+
          collect_phase_comparison(stationary,"stationary"))
    compile_report()


def compile_safety():
    rows = []
    for name in ("monitor_evaluation.csv","checkpoint_evaluation.csv","moving_ball_validation.csv",
                 "generalization_evaluation.csv","parallel_validation.csv","stationary_regression.csv",
                 "sequential_sorting_results.csv"):
        if (OUT/name).exists():
            rows.extend(dict(source=name, **r) for r in read(name) if r.get("safety") == "True")
    table("safety_events.csv", rows, ("source","candidate","seed","arm","safety_detail"))


def compile_report():
    compile_safety()
    train = load_json("training_end.json", load_json("training_state.json", {}))
    selected = load_json("selection.json", {})
    moving = load_json("moving_summary.json", {})
    parallel = load_json("parallel_summary.json", {})
    stationary = load_json("stationary_summary.json", {})
    feeder = load_json("feeder_summary.json", [])
    best_feed = max((x for x in feeder if x["success"] and not x["safety_events"] and x["requested"] >= 10),
                    key=lambda x: x["throughput"], default={})
    winner = next((r for r in selected.get("candidates",[]) if r["candidate"] == selected["selected"]), {})
    baseline = next((r for r in selected.get("candidates",[]) if r["candidate"] == START), {})
    improves = bool(winner and baseline and winner["success_count"] >= baseline["success_count"] and
                    winner["effective_balls_min"] > baseline["effective_balls_min"] and
                    winner["mean_cycle_s"] <= baseline["mean_cycle_s"])
    promoted = (len(moving)==2 and all(r["success_count"]==90 and r["safety_events"]==r["drops"]==r["wrong_bins"]==0
                                     for r in moving.values()) and
        parallel.get("success_balls")==200 and parallel.get("safety_events")==parallel.get("drops")==parallel.get("wrong_bins")==0
        and stationary.get("pairs")==stationary.get("paired_matches")==30 and improves and bool(best_feed))
    videos = [p.name for p in sorted((OUT/"videos").glob("*.mp4")) if ".rendering." not in p.name and p.stat().st_size>1024]
    write("summary.json", dict(status="GO" if promoted else "research_only", resume=load_json("resume_smoke.json",{}),
          train=train, selection=selected, moving=moving, parallel=parallel, stationary=stationary, feeder=feeder,
          best_feed=best_feed, improves_matched=improves, videos=videos))
    resume = load_json("resume_smoke.json", {})
    source_steps = resume.get("source_model_timesteps")
    lines = ["# 4F.26A.5 — המשך אימון ותפוקה", "",
             "סטטוס הקבלה הוא GO." if promoted else "סטטוס הקבלה הוא מחקר. 4F.25D היא גרסת הייחוס המאומתת.", "",
             "## המשך אימון", "",
             "האימון חודש מ־ppo_01536, רכיב ה־PPO של המועמד המשולב מ־4F.26A.4. "
             "נשמרו משקלי הרשת ומצב האופטימייזר. התצפיות משתמשות באותם סולמות קבועים ובאותו מרחב פעולות. "
             f"6,144 מציין את תקציב ההחלטות המצטבר במשימה הקודמת. מונה המודל בקובץ המקור היה {source_steps}.", ""]
    if train:
        lines.append(f"האימון הגיע ל־{train['project_steps']:,} החלטות מצטברות בפרויקט. "
                     f"מספר ההחלטות הנוספות הוא {train['project_steps']-6144:,}.")
    if train.get("stop"):
        lines.append(f"סיבת סיום הריצה היא `{train['stop']}`. מדרגות מלאות שהוערכו: {train['stages_completed']}.")
    if winner:
        lines.extend(["", "## השוואה בתנאים מזווגים", "",
            f"המועמד שנבחר בוולידציה הקבועה הוא `{selected['selected']}`.", "",
            "| מועמד | מחזורים מוצלחים | זמן מחזור מוצלח ממוצע בשניות | כדורים לדקת סימולציה | אירועי בטיחות |",
            "|---|---:|---:|---:|---:|"])
        for r in selected["candidates"]:
            cycle = "—" if r["mean_cycle_s"] is None else f"{r['mean_cycle_s']:.3f}"
            lines.append(f"| {r['candidate']} | {r['success_count']}/{r['n']} | {cycle} "
                         f"| {r['effective_balls_min']:.2f} | {r['safety_events']} |")
        lines.extend(["","זמני המחזור המוצלח ותפוקה הכוללת המתנה וניסיונות כושלים מוצגים בעמודות נפרדות."])
    lines.extend(["","## מדגמי קבלה עצמאיים",""])
    for arm,r in moving.items():
        lines.append(f"- {arm} בכדור נע — {r['success_count']}/{r['n']}, {r['drops']} אובדני אחיזה, "
                     f"{r['wrong_bins']} מיונים שגויים, ו־{r['safety_events']} אירועי בטיחות.")
    if parallel:
        lines.append(f"- עבודה מקבילית בכדורים נעים — {parallel['success_balls']}/{2*parallel['episodes']} כדורים, "
                     f"{parallel['fully_successful']}/{parallel['episodes']} אפיזודות מוצלחות, "
                     f"{parallel['throughput']:.2f} כדורים לדקה ו־{parallel['safety_events']} אירועי בטיחות.")
    if stationary:
        lines.append(f"- רגרסיה נייחת — {stationary['paired_matches']}/{stationary['pairs']} זוגות "
                     "תאמו בהצלחה, באירועי בטיחות, באחיזה ובזמן הביצוע.")
    if not (moving and parallel and stationary):
        lines.append("- מהלך הקבלה מלא כאשר שלושת מדגמי הקבלה מופיעים בקובצי הסיכום שלעיל.")
    lines.extend(["","## עבודה רציפה ותפוקה","",
                  "ניסויי ההזנה כאן משתמשים בכדורים נייחים. שתי זרועות עובדות בגלים באותה סימולציה. "
                  "כדורים שהוזנו שומרים על מזהה ובעלות עד לסיום, ותפוסת הפחים נבדקת בלי להזיז כדורים שכבר הונחו. "
                  "המרווח המתוכנן מתזמן כרטיסי הגעה. הקליטה הפיזיקלית בפועל תלויה בקיבולת הגל ובזמינות הזרועות."])
    for r in feeder:
        lines.append(f"- seed ‏{r['seed']}, ‏{r['sorted']}/{r['requested']} כדורים, מרווח {r['interval_s']:.2f} שניות, "
                     f"תפוקה {r['throughput']:.2f}, תור מרבי {r['max_queue']} ואירועי בטיחות {r['safety_events']}."
                     + (f" כשל `{r['failure']}`." if r.get("failure") else ""))
    if best_feed:
        lines.append(f"הרצף המהיר ביותר שנצפה הסתיים בתפוקה של {best_feed['throughput']:.2f} כדורים לדקה "
                     f"עם {best_feed['sorted']}/{best_feed['requested']} כדורים. יש לבחון את כל הזרעים "
                     "באותה רמת עומס כדי להעריך יציבות.")
    lines.extend(["","נתוני 4F.25D של 16.97 כדורים לדקה מקורם במיון מקבילי של כדורים נייחים. "
                  "נתוני 4F.26A.4 של 11.17 בכדורים נעים ו־8.85 בהזנה הנייחת הרציפה מייצגים עומסים שונים.", "",
                  "## תוצרים", "", *[f"- [{v}](videos/{v})" for v in videos]])
    (OUT/"report_he.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def plots():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if (OUT/"training_progress.csv").exists():
        rows=read("training_progress.csv")
        fig,axes=plt.subplots(1,3,figsize=(12,3.5),layout="constrained")
        for ax,k,title in zip(axes,("success_rate","mean_cycle_s","effective_balls_min"),
                               ("Success fraction","Successful cycle (s)","Sorted balls per simulated min")):
            ax.plot([int(r["project_steps"]) for r in rows], [float(r[k]) if r[k] else np.nan for r in rows],"o-")
            ax.set(title=title,xlabel="Project PPO decisions")
            ax.grid(alpha=.2)
        fig.savefig(OUT/"training_metrics.png",dpi=155)
        plt.close(fig)
    if (OUT/"speed_vs_success.csv").exists():
        rows=read("speed_vs_success.csv")
        fig,ax=plt.subplots(figsize=(10,4.5),layout="constrained")
        front=[]
        for r in rows:
            if r["mean_cycle_s"]:
                ax.scatter(float(r["mean_cycle_s"]),100*float(r["success_rate"]),
                           s=25+6*float(r["effective_balls_min"]),label=r["candidate"])
                if r.get("safety_events", "0") in ("0", "0.0") and r.get("wrong_bins", "0") in ("0", "0.0"):
                    front.append(r)
        ax.set(xlabel="Successful cycle (s)",ylabel="Success (%)",title="Matched controller validation")
        ax.grid(alpha=.2)
        ax.legend(loc="center left",bbox_to_anchor=(1.02,.5),fontsize=8)
        fig.savefig(OUT/"speed_vs_success.png",dpi=155)
        plt.close(fig)
        fig,ax=plt.subplots(figsize=(9,5),layout="constrained")
        valid=frontier([{**r,"success_rate":float(r["success_rate"]),
                         "mean_cycle_s":float(r["mean_cycle_s"]),
                         "effective_balls_min":float(r["effective_balls_min"]),
                         "safety_events":int(float(r.get("safety_events",0))),
                         "wrong_bins":int(float(r.get("wrong_bins",0)))} for r in front])
        for r in valid:
            ax.scatter(r["mean_cycle_s"],100*r["success_rate"],
                       s=30+5*r["effective_balls_min"],
                       marker="o" if r["pareto"] else "x",
                       label=f'{r["candidate"]} ({r["effective_balls_min"]:.1f}/min)')
            ax.annotate(r["candidate"],(r["mean_cycle_s"],100*r["success_rate"]),
                        xytext=(4,4),textcoords="offset points",fontsize=7)
        line=sorted((r for r in valid if r["pareto"]),key=lambda r:r["mean_cycle_s"])
        if len(line)>1:
            ax.plot([r["mean_cycle_s"] for r in line],[100*r["success_rate"] for r in line],
                    color="#356f91",alpha=.55,linewidth=1.5)
        ax.set(xlabel="Successful cycle (s), lower is faster",ylabel="Success (%)",
               title="Safety-filtered Pareto frontier · bubble size = balls/min")
        ax.grid(alpha=.2)
        ax.legend(loc="best",fontsize=7)
        fig.savefig(OUT/"pareto_frontier.png",dpi=155)
        plt.close(fig)
    if (OUT/"phase_time_comparison.csv").exists():
        chosen=load_json("selection.json",{}).get("selected",START)
        rows=[r for r in read("phase_time_comparison.csv") if r["cohort"]=="fixed" and
              r["arm"]=="arm_b" and r["candidate"] in (START,chosen)]
        fig,ax=plt.subplots(figsize=(11,4.4),layout="constrained")
        for i,name in enumerate(dict.fromkeys((START,chosen))):
            values={r["phase"]:float(r["mean_s"]) for r in rows if r["candidate"]==name and r["mean_s"]}
            ax.bar(np.arange(len(PHASES))-.18+i*.36,[values.get(p,np.nan) for p in PHASES],width=.36,label=name)
        ax.set_xticks(np.arange(len(PHASES)),[p.removesuffix("_s") for p in PHASES],rotation=25)
        ax.set(ylabel="Seconds",title="Arm B physical phase timings")
        ax.legend(fontsize=8)
        fig.savefig(OUT/"phase_times.png",dpi=155)
        plt.close(fig)
    feeder=load_json("feeder_summary.json",[])
    if feeder:
        fig,axes=plt.subplots(1,2,figsize=(11,4.2),layout="constrained")
        for m in feeder:
            axes[0].scatter(m["planned_rate_min"],m["throughput"],
                            marker="o" if m["success"] else "x",color="#177694")
        axes[0].set(xlabel="Offered arrivals per minute",ylabel="Retained balls per minute",title="Stationary feeder")
        for i,m in enumerate(feeder):
            axes[1].bar(i-.17,100*m["arm_a_utilization"],width=.33,color="#177694",label="A" if i==0 else None)
            axes[1].bar(i+.17,100*m["arm_b_utilization"],width=.33,color="#d06b41",label="B" if i==0 else None)
        axes[1].set(xlabel="Feeder experiment index",ylabel="Active time (%)",title="Arm utilization")
        axes[1].legend()
        fig.savefig(OUT/"feeder_throughput_utilization.png",dpi=155)
        plt.close(fig)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("mode", choices=("report","plots"))
    args=parser.parse_args()
    if args.mode=="report":
        compile_report()
    else:
        plots()


if __name__=="__main__":
    main()
