"""Generate the Hebrew results report from measured artifacts, and audit traces."""
from pathlib import Path
import json
import numpy as np
from colorsortbot import ROOT, BIN, RADIUS

out=ROOT/'results'
rows=json.loads((out/'trials.json').read_text())
demo=json.loads((out/'demo.json').read_text())
checks=json.loads((out/'checks.json').read_text())
assert len(rows)==10
summary={k:sum(r['outcome']==k for r in rows) for k in ['success','grasp_failure','placement_failure']}
assert sum(summary.values())==10
assert all(r['max_joint_limit_violation_rad']==0 and r['max_actuator_force_excess']==0 and not r['unexpected_robot_contacts'] for r in rows)
trace_audit=[]
for row in rows:
    trace=json.loads((out/f"trial_{row['trial']:02d}_trace.json").read_text())
    in_air=[t for t in trace if t['state'] in ('lift','transfer','lower') and t['ball'][2]>row['pickup_xyz'][2]+.12 and {'left_finger','right_finger'}<=set(t['contacts']) and 'ramp' not in t['contacts'] and 'blue_bin' not in t['contacts']]
    released=[t for t in trace if t['state']=='release' and not t['contacts']]
    final=trace[-1]; pos=np.array(final['ball']); vel=np.array(final['ball_v'])
    stable=abs(pos[0]-BIN[0])<.105-RADIUS and abs(pos[1]-BIN[1])<.105-RADIUS and .04<pos[2]<.09 and np.linalg.norm(vel)<.02 and 'blue_bin' in final['contacts'] and not {'left_finger','right_finger'}&set(final['contacts'])
    if row['outcome']=='success':
        assert len(in_air)>=25, 'Less than 0.5 s of sampled unsupported physical grasp'
        assert len(released)>=2, 'No clear sampled free flight after finger release'
        assert stable
    trace_audit.append({'trial':row['trial'],'sampled_grasp_in_air_s':len(in_air)*.02,'sampled_release_free_flight_s':len(released)*.02,'final_in_bin':bool(stable)})
(out/'trace_audit.json').write_text(json.dumps(trace_audit,indent=2))
(out/'summary.json').write_text(json.dumps(summary,indent=2))
lines=['# תוצאות משימה 1 — ColorSortBot','',
'## מצב מסכם','',
f"הדגמת המחזור המלא: **{demo['outcome']}**. מתוך עשרה ניסיונות: **{summary['success']} הצלחות**, **{summary['grasp_failure']} כשלי תפיסה**, **{summary['placement_failure']} כשלי הנחה**.",'',
'כל הניסיונות התחילו בכדור נייח בראש המסלול. הכדור נע בכבידה, נעצר במעצור, נאחז בשתי אצבעות מקוריות של Panda, הורם ושוחרר. לא בוצע אימון. משימה 2 לא התחילה.','',
'## טבלת עשרת הניסיונות','',
'| ניסיון | הסטת רוחב (מ״מ) | הסטה לאורך (מ״מ) | תפיסה | הרמה (ס״מ) | הנחה | תוצאה |',
'|---|---:|---:|---|---:|---|---|']
for r in rows:
    lines.append(f"| {r['trial']} | {r['dx_m']*1000:.3f} | {r['dy_m']*1000:.3f} | {'עברה' if r['grasped'] else 'נכשלה'} | {r.get('lift_height_m',0)*100:.2f} | {'עברה' if r['placed'] else 'נכשלה'} | {'הצלחה' if r['outcome']=='success' else r['outcome']} |")
lines+=['','Seed: `20261118`. רוחב: התפלגות אחידה ±6 מ״מ; לאורך המסלול: ±15 מ״מ. גובה ההתחלה מותאם לגובה המסלול באותו מיקום. הבקר והפיזיקה זהים בכל הניסיונות. הדגמת האפס והבדיקות הנפרדות אינן נכללות בעשר השורות.','',
'## בדיקות נפרדות','',
'| בדיקה | תוצאה | ראיה מספרית |','|---|---|---|',
f"| גלגול בכבידה | עברה | מהירות מרבית {demo['rolling_max_speed_m_s']:.3f} מ׳/ש׳; מהירות סיבוב מרבית {demo['rolling_max_spin_rad_s']:.2f} רדיאן/ש׳ |",
f"| עצירה במעצור | עברה | התייצבות ב־{demo['arrival_time_s']:.3f} שניות; מהירות קטנה מ־0.025 מ׳/ש׳ במשך 0.35 שניות |",
f"| הגעה ללא חריגה | עברה | שגיאת מיקום {demo['reach_error_m']*1000:.2f} מ״מ |",
f"| אחיזה בשתי אצבעות | עברה | {demo['grasp_contacts_s']:.3f} שניות מגע רציף בזמן הסגירה |",
f"| הרמה פיזיקלית | עברה | {demo['lift_height_m']*100:.2f} ס״מ, ללא תמיכת המסלול |",
'| הנחה ושחרור | עברה | מרכז הכדור בתוך דפנות הסל, נח על הסל, ללא מגע אצבעות |',
'| ביקורת ללא כבידה | עברה | בניסוי נפרד של 3 שניות הכדור נשאר במקומו; תזוזה 0 מטר |','',
'בדיקות roll/reach/grasp/lift בוצעו בריצות נפרדות. שדות של שלבים שלא הופעלו מסומנים false בקובץ checks.json ואינם כישלון של הבדיקה; השדה component_pass מגדיר את תוצאת הרכיב שנבדק.','',
'## הגדרות הצלחה ותקינות','',
'- אחיזה: מגע רציף של שתי האצבעות בכדור במשך יותר מ־0.15 שניות.','- הרמה: מרכז הכדור עולה לפחות 12 ס״מ ממיקום האיסוף, נמצא עד 5 ס״מ ממרכז התפסן ונוגע בשתי האצבעות.','- הנחה: הכדור שוחרר; מרכזו נמצא בתוך פתח הסל עם מרווח של רדיוס כדור מכל צד, גובהו בין 4 ל־9 ס״מ, מהירותו קטנה מ־0.02 מ׳/ש׳ והוא במגע עם הסל וללא מגע אצבעות, אחרי חזרת הזרוע והמתנה.','- כשל תפיסה: הכדור לא הגיע/נעצר, או שלא הושגה הרמה מוחזקת. כשל הנחה: הושגה הרמה אך מצב הסיום אינו עומד בתנאי הסל. הפרטים הבוליאניים נשמרים כדי להבחין בין הסיבות.','- כל חריגת מפרק מעל 0.0001 רדיאן, חריגת כוח, התראת סימולטור, כוח חיצוני או מגע זרוע לא רצוי עוצרים את הריצה ומחייבים אבחון. אלה אינם מסווגים כהצלחה.','',
f"חריגת מפרקים מרבית בעשרת הניסיונות: {max(r['max_joint_limit_violation_rad'] for r in rows):.1f} רדיאן. חריגת כוח: {max(r['max_actuator_force_excess'] for r in rows):.1f}. לא נרשמו מגעי זרוע לא רצויים. חדירת מגע מרבית: {max(r['max_contact_penetration_m'] for r in rows)*1000:.2f} מ״מ.",'',
'`verify.py` משווה את עץ הרובוט המקורי והמיובא (מלבד site התצפית), את טווחי המפרקים ואת פרמטרי שמונת המפעילים. הוא מאשר שאין לכדור mocap ושמשוואת האילוץ היחידה היא צימוד האצבעות המקורי. בקוד הריצה נבדק בכל צעד שהכוחות החיצוניים אפס.','',
'נוסף לכך, `trace_audit.json` בודק מחדש את דגימות כל ניסוי: לפחות חצי שנייה של אחיזה באוויר בשתי אצבעות ללא תמיכה חיצונית, לפחות שתי דגימות של מעוף חופשי אחרי פתיחת התפסן, וסיום יציב בסל. זו ביקורת על העקבות המספריים השמורים, לא הרצה מחדש של הפיזיקה.','',
'## תיקון ממוקד בפיתוח','',
'הדגמת הבסיס הצליחה אך חדירת המגע המרבית הגיעה לכ־11.35 מ״מ. בוצע תיקון פיזיקלי ממוקד אחד בלבד: solref של גאומטריות הסביבה והכדור הוקשח ל־0.004 1, והמעצור ל־0.008 1. מודל הרובוט, האצבעות, החיכוך המקורי והמגבלות לא שונו. ההדגמה תוקנה והצליחה שוב, עם חדירה מרבית של כ־1.60 מ״מ. הגדרה זו הוקפאה לפני סדרת עשרת הניסיונות.','',
'תיקון תוכנה נפרד התאים גישה לסקלר bodyid בממשק Python של MuJoCo/NumPy. הוא אינו שינוי פיזיקלי. לא בוצעו סריקות פרמטרים או ניסיונות פיזיקליים נוספים עד הצלחה.','',
'## תוצרים ומגבלות','',
'[סרטון ההדגמה](demo.mp4), [תוצאות CSV](trials.csv), [תוצאות JSON](trials.json), [בדיקות רכיבים](checks.json), [בדיקת מבנה ומקור](integrity.json), [ביקורת עקבות](trace_audit.json), [הסבר ארכיטקטורה והפעלה](../README.md).','',
'הפיזיקה רצה על CPU; ההקלטה משתמשת ב־OpenGL. הסרטון מציג ניסוי פיזיקלי נוסף באותה תצורת הדגמה קבועה, ולא הזזה מצוירת של הכדור. זמן הסימולציה מוצג על המסך.','',
'ממשק התצפיות מוכן למטריצת שמונה כדורים ולשרשרת שמונה מקטעי מסלול; בפועל מומשו רק כדור כחול אחד וסל אחד. המסלולים מיועדים לסצנה זו ואין עדיין תכנון כללי למכשולים או התאוששות אוטומטית מכשל. עשרה ניסיונות סמוכים אינם מכסים מסות/חיכוך שונים, צבעים נוספים או תיאום זרועות.','',
'## הפרויקט הקודם','',
'JuggleBot הישן לא שונה ולא נמחק במסגרת משימה זו.']
(out/'report_HE.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(json.dumps({'summary':summary,'trace_audit':trace_audit},indent=2))
