"""Summarize persisted Task 4F.25A results without running simulations."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/task3/4f25"
COLORS = ("blue", "green", "red")


def load(name):
    path = OUT / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def avg(values):
    values = [float(v) for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(values)) if values else None


def summarize_trial_set(rows):
    return {
        "n": len(rows), "successes": sum(bool(r.get("success")) for r in rows),
        "safety_stops": sum(not bool(r.get("safety_ok")) for r in rows),
        "s1_mean_s": avg([r.get("phase_times_s", {}).get("s1_approach") for r in rows]),
        "s2_mean_s": avg([r.get("phase_times_s", {}).get("s2_grasp") for r in rows]),
        "cycle_mean_s": avg([r.get("phase_times_s", {}).get("cycle") for r in rows]),
        "cycle_median_s": (float(np.median([r["phase_times_s"]["cycle"] for r in rows
                              if r.get("phase_times_s", {}).get("cycle") is not None]))
                           if any(r.get("phase_times_s", {}).get("cycle") is not None for r in rows) else None),
        "cpu_s_sum": float(sum(r.get("cpu_s", 0.) for r in rows)),
    }


def main():
    baseline = load("s1_train_baseline.json")
    training = load("ppo_training_trials.json")
    sweep = load("s1_action_sweep.json")
    moving = load("moving_ball_pilot.json")
    partial_eval = load("paired_evaluation.json")
    raw = load("training_raw.json")
    means = {"baseline": summarize_trial_set(baseline),
             "ppo_training": summarize_trial_set(training)}
    sweep_summary = {}
    for setting in sorted({r["setting"] for r in sweep}):
        group = [r for r in sweep if r["setting"] == setting]
        sweep_summary[setting] = summarize_trial_set(group)
    partial = {}
    for key in ("baseline", "programmed_1_20", "ppo"):
        group = [r[key] for r in partial_eval]
        partial[key] = summarize_trial_set(group)
    blocks = []
    for start in range(0, len(training), 10):
        group = training[start:start+10]
        blocks.append({"episode_start": start + 1, "episodes": len(group),
                       "successes": sum(bool(r.get("success")) for r in group),
                       "s1_saved_mean_s": avg([r.get("s1_speedup_s") for r in group]),
                       "s1_mean_s": avg([r.get("phase_times_s", {}).get("s1_approach") for r in group]),
                       "cycle_mean_s": avg([r.get("phase_times_s", {}).get("cycle") for r in group])})
    actions = [r.get("policy_action", []) for r in training if r.get("policy_action")]
    action_matrix = np.asarray(actions, float) if actions else np.empty((0, 4))
    action_summary = None
    if len(action_matrix):
        action_summary = {"mean": action_matrix.mean(axis=0).tolist(),
                          "fraction_near_bounds_per_dimension": (np.abs(action_matrix) >= .98).mean(axis=0).tolist(),
                          "labels": ["start delay", "pace", "height offset", "action smoothing"]}
    last_bad = next((r for r in training if not r.get("safety_ok", True)), None)
    summary = {
        "task": "4F.25A", "decision": "NO-GO",
        "reason": "training stopped by S1 path safety filter; no complete paired validation or transfer gate",
        "baseline": means["baseline"], "ppo_training": means["ppo_training"],
        "action_sweep": sweep_summary,
        "training_blocks": blocks, "training_episodes": len(training),
        "training_stop_reason": raw.get("training_stop_reason"),
        "training_wall_s": raw.get("training_wall_s"), "ppo_updates_completed": sum(b["episodes"] == 10 for b in blocks),
        "action_distribution": action_summary,
        "training_safety_stop": last_bad,
        "moving_ball_pilot": [{"color": r["color"], "success": r["success"],
                                "failure": r["failure"], "s1_s": r["phase_times_s"].get("s1_approach"),
                                "safety_ok": r["safety_ok"]} for r in moving],
        "partial_holdout_diagnostic": {"n_contexts": len(partial_eval), "methods": partial,
                                        "complete_validation": False},
        "arm_b_transfer": {"performed": False},
        "parallel_demo": {"performed": False},
        "checkpoints": [str(p.relative_to(ROOT)) for p in sorted((OUT / "checkpoints").glob("*.zip"))],
        "candidate_checkpoint": str((OUT / "ppo_s1_arm_a_candidate.zip").relative_to(ROOT))
            if (OUT / "ppo_s1_arm_a_candidate.zip").exists() else None,
        "promoted_checkpoint": None,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if last_bad:
        pstop = last_bad.get("predicted_path_stop") or {}
        cols = pstop.get("collisions", [])
        safety_line = (f"ב־episode {last_bad['context_id']} קדם־בדיקת המסלול עצרה את פקודת S1 (`{pstop.get('reason')}`). "
                       f"היא חזתה חדירה עד {min((c.get('dist_m', 0) for c in cols), default=0)*1000:.2f} מ״מ בין אצבע ימין לכדור היעד. "
                       "הפקודה לא בוצעה; לא נרשמו מגע בפועל או collision event.")
    else:
        safety_line = "לא נרשמה עצירת בטיחות באימון."
    b, tr = means["baseline"], means["ppo_training"]
    trained_reduction = (100*(b["s1_mean_s"]-tr["s1_mean_s"])/b["s1_mean_s"]
                         if b["s1_mean_s"] and tr["s1_mean_s"] else 0.)
    prog = sweep_summary.get("pace_1.20", {})
    prog13 = sweep_summary.get("pace_1.30", {})
    report = [
        "# ColorSortBot — Task 4F.25A: אופטימיזציית הגעה S1", "",
        "## החלטה: NO-GO לקידום המדיניות", "",
        "ה־baseline נבדק על 60 מצבי התחלה (20 לכל צבע) והצליח 60/60 ללא אירועי בטיחות. PPO התחילה מאותו בקר, הפעילה רק פרמטרי S1 מוגבלים, ונעצרה באפיזודה 47 על ידי מסנן בטיחות לפני ביצוע פקודת המסלול. לכן לא הושלמו 30 ניסויי ולידציה, העברה ל־arm_b או הדגמת שתי זרועות עם המדיניות.", "",
        "## תוצאות", "",
        f"- בסיס S1: {b['s1_mean_s']:.3f} שנ׳ בממוצע; מחזור מלא {b['cycle_mean_s']:.3f} שנ׳; הצלחה {b['successes']}/{b['n']}; עצירות בטיחות {b['safety_stops']}. ",
        f"- PPO באימון: {tr['n']} אפיזודות, {tr['successes']} מיון מלא מוצלח; ממוצע S1 {tr['s1_mean_s']:.3f} שנ׳ ({trained_reduction:.1f}% מהיר יותר מהבסיס באותם מצבי אימון); מחזור מלא {tr['cycle_mean_s']:.3f} שנ׳ בקרב האפיזודות שהושלמו.",
        f"- עדכוני PPO שהושלמו: {summary['ppo_updates_completed']}; זמן אימון CPU (שעון קיר): {summary['training_wall_s']:.1f} שנ׳.",
        f"- האצה מתוכנתת בפיילוט: קצב 1.20 — S1 {prog.get('s1_mean_s', float('nan')):.3f} שנ׳ ב־{prog.get('successes',0)}/{prog.get('n',0)}; קצב 1.30 — {prog13.get('s1_mean_s', float('nan')):.3f} שנ׳ ב־{prog13.get('successes',0)}/{prog13.get('n',0)}. הפיילוט כולל שלושה מצבים בלבד, אחד לכל צבע.",
        "- בדיקת holdout החלה, אך נעצרה לאחר 6/30 הקשרים לאחר גילוי אירוע האימון; כל שש הבדיקות החלקיות עברו, אך הן אינן ולידציה מספקת.",
        "", "## פירוק השלבים בבסיס", "",
        "S1 נמדד מהקצאת המשימה עד pre-grasp; S2 מתחיל שם ומסתיים לאחר מגע דו־אצבעי מאומת של 250ms. זמני S3–S6 נשמרו מהגדרות 4F.24C.3: הרמה, נשיאה, שחרור/התייצבות וחזרה למוכנות. המדידה `grasp` הישנה נשארה בקובץ לצד הפיצול.", "",
        "| מעבר | ממוצע בסיס (שניות) |", "|---|---:|",
        *[f"| {name} | {avg([r['phase_times_s'].get(key) for r in baseline]):.3f} |" for name,key in (
            ("S1 הגעה", "s1_approach"), ("S2 תפיסה", "s2_grasp"), ("S3 הרמה", "lift"),
            ("S4 נשיאה", "carry"), ("S5 שחרור/התייצבות", "place_and_settle"),
            ("S6 חזרה", "return_ready"))],
        "", "## אירוע הבטיחות וההתערבות", "", safety_line,
        "האירוע היה `predicted_path_collision` מסוג `synchronized_robot_contact`: מסנן המסלול זיהה מסלול IK העובר עמוק מדי דרך כדור המטרה בזמן הגישה. זהו חסם מתוכנן ולא מגע פיזי. ה־S1 הגיע ל־pre-grasp במהירות, אך ההמשך לא היה תקף לפי מסנן המסלול.", "",
        "## תוצאות המסוע וההכללה", "",
        "בפיילוט המסוע ב־0.02 מ׳/ש׳: כחול 1/1 וירוק 1/1 הצליחו; אדום נכשל באובדן אחיזה בזמן הנשיאה. כשל האדום אינו כשל S1 ואינו נכלל באופטימיזציית PPO.",
        "הבדיקה החלקית של שישה הקשרים הראתה שה־PPO הצליחה בכל שש; הזמן הממוצע הראשוני היה כ־1.77 שנ׳ לעומת כ־1.94 בסיס, והאצה מתוכנתת ×1.20 הייתה כ־1.64 שנ׳. המדגם קטן ונבחר חלקית, ולכן אינו מוכיח הכללה או יתרון של PPO על פני קצב קבוע.",
        "", "## מדיניות ומרחב פעולות", "",
        "Observation: 44 ערכים מקומיים; לא שונתה ארכיטקטורת BC או מודל התנועה. PPO בחרה פעם אחת לכל ניסיון S1 ארבעה פרמטרים: השהיית התחלה 0–150ms, קצב ×0.90–1.35, היסט גובה ±2mm והחלקת פקודה 0–0.30. תנועה בוצעה על ידי המורה הקיים, IK ובדיקות בטיחות בכל צעד. זהו בחירת פרמטרים ברמת הניסיון ולא פלט מוטורי ישיר.",
        "תגמול: הצלחה 25 + 8×חיסכון S1 מול אותו baseline − 0.15×זמן מחזור; כשל −80; עצירת מסלול בטיחות −150. התגמול ניתן פעם אחת בסוף הניסיון.",
        "", "## Checkpoints ותוצרים", "",
        "כל ה־checkpoints נשמרו בנפרד בתיקיית `checkpoints`. `ppo_s1_arm_a_candidate.zip` הוא checkpoint ניסיוני שהופק לאחר העצירה ואינו מאושר לשימוש. `ep030` הוא המודל האחרון שהריץ אחריו עשר אפיזודות רצופות ללא עצירה, אך לא עבר הערכת holdout מלאה. לא נוצר סרטון מקבילי לאחר אימון, כי שער ההוכחה לא הושלם.",
        "", "## החלטת המשך", "",
        "NO-GO לקידום ל־arm_b או למיומנות הבאה. לא מבצעים אימון נוסף במסגרת 4F.25A. האצה מתוכנתת ×1.20/×1.30 הראתה אפקט מדיד בפיילוט הנייח, ואילו PPO הראתה מגמת קיצור אך גם גרמה למסנן לעצור מסלול מסוכן. יש לשמור את התוצרים כמחקר; אין לקדם checkpoint."
    ]
    (OUT / "report_he.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    (OUT / "failure.json").write_text(json.dumps({"decision": "NO-GO", "reason": summary["reason"],
        "training_stop_episode": last_bad.get("context_id") if last_bad else None,
        "physical_collision": False}, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        import matplotlib.pyplot as plt
        names = ["baseline", "pace_1.20", "pace_1.30", "ppo_training"]
        labels = ["Baseline", "Programmed ×1.20", "Programmed ×1.30", "PPO training"]
        values = [b["s1_mean_s"], prog.get("s1_mean_s"), prog13.get("s1_mean_s"), tr["s1_mean_s"]]
        fig, ax = plt.subplots(figsize=(8, 4.5)); ax.bar(labels, values, color=["#6b7e91", "#52a07c", "#337f5c", "#4579bd"])
        ax.set_ylabel("S1 time (simulation seconds)"); ax.grid(axis="y", alpha=.25); fig.tight_layout()
        fig.savefig(OUT / "s1_pilot_comparison.png", dpi=160); plt.close(fig)
        fig, ax = plt.subplots(figsize=(8, 4.5)); x = np.arange(1, len(training)+1)
        ax.plot(x, [r.get("s1_speedup_s", np.nan) for r in training], marker=".", alpha=.7)
        ax.axhline(0, color="black", lw=.8); ax.set_xlabel("Training episode")
        ax.set_ylabel("S1 time saved vs matched baseline (s)"); ax.grid(alpha=.25); fig.tight_layout()
        fig.savefig(OUT / "ppo_training_curve.png", dpi=160); plt.close(fig)
    except Exception:
        pass
    print(json.dumps({"decision": "NO-GO", "baseline_s1_s": b["s1_mean_s"],
                      "ppo_train_s1_s": tr["s1_mean_s"], "episodes": len(training),
                      "eval_partial_contexts": len(partial_eval)}, indent=2))


if __name__ == "__main__":
    main()
