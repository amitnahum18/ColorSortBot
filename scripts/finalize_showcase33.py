"""Aggregate all three attempted pilots, with no additional simulation runs."""
from pathlib import Path
import json,csv
ROOT=Path(__file__).resolve().parents[1]

def main():
    pilots=[]
    for cap in (6,10,15):
        folder=next((ROOT/f'results/showcase33/cap_{cap}').glob('4arms_*'))
        analysis=folder/'showcase_analysis.json'
        if analysis.exists():p=json.loads(analysis.read_text());p['completed']=True
        else:
            p=json.loads((folder/'pilot_outcome.json').read_text());failure=json.loads((folder/'failure.json').read_text())
            p.update(sorted=failure['sorted'],sim_time_s=failure['sim_s'],completed=False,physical_safety_violations=[a['violation'] for a in failure['safety']['arms'].values() if a['violation']],failure_details=failure)
        p['folder']=str(folder.relative_to(ROOT)).replace('\\','/');pilots.append(p)
    successful=[p for p in pilots if p.get('success') and p.get('safety_events')==0]
    selected=max(successful,key=lambda p:(p['sorting_task_concurrency_peak'],p['measured_moving_arms_peak'],p['measured_moving_balls_on_belt_peak'],p['throughput_balls_min']))
    folder=ROOT/selected['folder'];validation=json.loads((folder/'video_validation.json').read_text())
    result={'task':'4F.33','physical_pilot_attempts':3,'selected_capacity':selected['pool_size'],'selected':selected,'pilots':pilots,'video':validation,'video_path':'videos/ColorSortBot_Evolution_30s.mp4','hero_path':'assets/final_high_load_hero.png','prior_video_backup':str((folder/'evolution_before_showcase33.mp4').relative_to(ROOT)).replace('\\','/'),'training_runs':0,'new_robot_motion_or_grasp_optimization':False,'physics_playback_rate':1.0,'limitations':['Only three small pilots; the capacity-10 attempt stopped at an eight-ticket software capacity guard before any pick.','Showcase feeding is finite and paced in batches, with supply gaps explicitly recorded; not a sustained industrial throughput test.','Throughput includes upstream line filling, transport, input gaps, sorting and final discharge. Historical 22.52 and shared-line 3.62 values are separate results.','A busy sorting task can include a placement hold; measured joint-motion concurrency is reported separately.']}
    (ROOT/'results/final/showcase_metrics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    config=dict(selected['config']);config.update(physical_scene=selected['folder']+'/shared_conveyor.xml',styled_scene=selected['folder']+'/shared_conveyor_portfolio.xml',compiled_ball_pool_size=selected['pool_size'],bounded_lifecycle_capacity=selected['pool_size'],source_initialization_only=True,body_recycle_after_verified_discharge_only=True)
    (ROOT/'results/final/high_load_showcase_config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    lines=['# 4F.33 — High-Load Cinematic Showcase','',
      '## Measured outcome','',
      f"Selected capacity: {selected['pool_size']} physical ball bodies. {selected['sorted']}/{selected['requested']} complete SORTED and DISCHARGED results, {selected['pool_reuses']} verified reuses, zero reset/safety events. Full-run throughput **{selected['throughput_balls_min']:.3f} balls per simulated minute**, over {selected['sim_time_s']:.3f} simulation seconds. This includes startup, upstream travel, scheduled supply gaps and final outfeed.",
      '',f"Observed peaks: {selected['observed_active_balls_peak']} active bodies; {selected['measured_moving_balls_on_belt_peak']} physically moving belt balls; {selected['sorting_task_concurrency_peak']} active sorting tasks; {selected['measured_moving_arms_peak']} moving arm chains. Four active sorting tasks overlapped for {selected['four_arms_in_sorting_tasks_s']:.3f}s; all four arm chains exceeded 0.08 rad/s for {selected['four_arms_moving_s']:.3f}s. A task may include a genuine placement hold, so these are separate metrics.",
      '',f"Opening source excerpt: simulation {selected['best_hook_sim_s']:.3f}–{selected['best_hook_sim_s']+3:.3f}s. Minimum active sorting tasks: {selected['hook_minimum_active_sorting_tasks']}; minimum simultaneously moving chains: {selected['minimum_moving_arms_in_best_3s']}; minimum belt balls: {selected['hook_minimum_balls_on_belt']}. No claim that four chains move continuously is made unless this measured minimum equals four.",
      '',f"Per-arm sorted counts: {selected['per_arm_sorted']}. Recycling audit: {selected['reuse_audit']}.",
      '', '## All three physical attempts','',
      '| Capacity | Requested | Sorted | Outcome | Throughput / sim min |', '|---:|---:|---:|---|---:|']
    for p in pilots:
        lines.append(f"| {p['config']['active_ball_capacity']} | {p['config']['pilot_ball_count']} | {p['sorted']} | {'Completed' if p['completed'] else p['error']} | {format(p['throughput_balls_min'],'.3f') if p['completed'] else 'Not measured'} |")
    lines += ['', 'The capacity-10 attempt stopped at 36.004s while registering the ninth body because the inherited lifecycle bound was eight. The failing attempt is preserved; it was not rerun. The bound was made consistent with the fixed 15-body pool for the third and final attempt. Collision/joint/grasp limits were untouched. No further pilots were performed.',
      '', '## Configuration and physical authenticity','',
      'The isolated task_high_load_showcase.py adapter reuses task_shared_conveyor.py, its asynchronous reach-window dispatcher and the existing controllers. Only the input buffer length, compiled body capacity and source pacing change. The verified earlier scenes and runtime modules remain available. Upstream contact-driven slats are extended; the work zones, arm bases, bin outlets and their physics are retained. Source bodies are initialized at one inlet and moved by contacts. Bodies become reusable only after verified gravity outfeed. Exclusive ownership and the inlet occupancy interlock remain enabled.',
      '', 'The selected arrival schedule is preserved in high_load_showcase_config.json. It is a finite paced batch workload with real gaps, chosen to supply the downstream stations. It is not uniform continuous demand. Arm clocks, joint trajectories and simulation speed were not retimed for the film. Busy-task and moving-joint metrics are calculated from 30Hz state records; lifecycle events independently verify body reuse.',
      '', '## Film and delivery','',
      'The 30-second film opens immediately on real final-system action. Five archival three-second excerpts show prototype, grasp, motion, two-arm coordination and four-arm scaling. Seconds 18–21 show actual high-load belt transport and feeding, followed by actual parallel sorting and a brief close-up. The final three seconds continue the simulation with the newly measured full-run results. An edit manifest records every source time. All excerpts play at 1x. Camera changes and short image dissolves add no bodies or robot motion.',
      '', 'MuJoCo renders the stored physical states; display materials/labels use the previous industrial skin. portfolio_physics_equivalence.json checks unchanged masses, inertias, geometry, contact masks and solver/contact parameters. Assets are resolved relative to each output scene. The local video pipeline was used because the HyperFrames npm tooling was unavailable in this environment. No unlicensed music was added.',
      '',f"Validated encoding: {validation['frames']} frames, {validation['duration_s']} seconds, {validation['size']}, {validation['fps']} FPS, {validation['codec']}. Previous canonical movie: `{result['prior_video_backup']}`. Prior validated configurations and original hero remain intact. Temporary preview/QA frames from this task are removed after visual review.",
      '', 'No training, endurance tests, safety relaxation, artificial sorting animation or additional development cycle was performed. A failed software-capacity pilot is included above and is not counted as a sorting success.']
    (ROOT/'results/final/showcase_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    readme=ROOT/'README.md';s=readme.read_text(encoding='utf-8').replace('![Four-arm industrial sorting cell](assets/final_hero.png)','[![Four-arm high-load shared conveyor](assets/final_high_load_hero.png)](videos/ColorSortBot_Evolution_30s.mp4)')
    marker='## High-Load Showcase (4F.33)'
    if marker not in s:
        text=f"{marker}\n\n[Watch the 30-second evolution film](videos/ColorSortBot_Evolution_30s.mp4): real-time high-load action opens the film, with the measured {selected['sorted']}/{selected['requested']} sorting result and **{selected['throughput_balls_min']:.2f} balls per simulated minute**. Peak {selected['measured_moving_balls_on_belt_peak']} physically moving belt balls and {selected['sorting_task_concurrency_peak']} concurrent sorting tasks; {selected['measured_moving_arms_peak']} moving arm chains. Zero reset/safety events in the selected pilot. Feeding is finite and paced in batches; full-run timing includes line filling and input gaps.\n\n[Showcase metrics](results/final/showcase_metrics.json) · [All pilot outcomes](results/final/showcase_report.md) · [Configuration](results/final/high_load_showcase_config.json). The prior shared-line acceptance and historical station results below remain separate.\n\n"
        s=s.replace('## Latest release: one shared conveyor',text+'## Latest release: one shared conveyor')
    readme.write_text(s,encoding='utf-8')
    print(json.dumps({'selected_capacity':selected['pool_size'],'sorted':selected['sorted'],'throughput':selected['throughput_balls_min'],'video':validation},indent=2))

if __name__=='__main__':main()
