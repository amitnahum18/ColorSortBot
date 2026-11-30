from __future__ import annotations
import json,sys,statistics
from pathlib import Path
import numpy as np
import task4f24b as dual
import task4f24c as pair
import task4f25a as base

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/task3/4f25/4f25d'
SCENE=ROOT/'results/task3/4f24/4f24c2/scene_matched_baseline.xml'
WORKSPACE={'arm_b':(np.array([.30,.20,.08]),np.array([.86,.55,.40]))}
COLORS=('blue','green','red')
def save(name,obj):
    p=OUT/name; p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else x.tolist() if isinstance(x,np.ndarray) else str(x)),encoding='utf-8')
    tmp.replace(p)
def trial(ctx,arm,scale=1.0,profile=False,phase=2,withdraw=False):
    pos=base.position_for_arm(ctx,arm)
    colors=(ctx['color'],'blue') if arm=='arm_a' else ('blue',ctx['color'])
    r=pair.run_pair_episode(seed=int(ctx['seed']),colors=colors,parallel=True,scene=SCENE,
        active_arms=(arm,),initial_positions={arm:pos},controller_frame='local',
        manager_workspace_overrides=WORKSPACE if arm=='arm_b' else None,
        s1_tuning={arm:{'pace_scale':1.5}},
        vertical_lift_ik={arm:arm=='arm_b'},
        phase_pace_scales=({arm:{phase:scale}} if scale!=1 else None),
        withdraw_during_settle=withdraw,
        profile_timing=profile)
    x=r['arms'][arm]
    return {'arm':arm,'color':ctx['color'],'context_id':ctx['context_id'],'seed':ctx['seed'],
        'scale_phase':scale,'phase_tuned':phase,'success':x['success'],'failure':x['failure'],'phase_times_s':x['phase_times_s'],
        'phase_motion_s':x['phase_motion_s'],'phase_wait_s':x['phase_wait_s'],
        'phase_planning_wall_s':x['phase_planning_wall_s'],'phase_physics_wall_s':x['phase_physics_wall_s'],
        'early_withdraw_started_s':x['early_withdraw_started_s'],
        'safety_events':r['safety_events'],'collision_events':r['collision_events'],
        'predicted_path_stop':r['predicted_path_stop'],'max_joint_speed_rad_s':r['max_joint_speed_rad_s'],
        'max_joint_accel_20ms_rad_s2':r['max_joint_accel_20ms_rad_s2'],
        'cpu_s':r['cpu_s'],'wall_s':r['wall_s'],'events':r['events']}
def contexts_per_color(n_each,seed,jitter=.022):
    out=[]
    for i,c in enumerate(COLORS):
        cs=base.make_contexts(n_each,seed+i*1000,position_jitter=jitter)
        for j,z in enumerate(cs):z['color']=c; z['context_id']=f'{seed}_{c}_{j:03d}'
        out.extend(cs)
    return out
def mixed_six(seed):
    cs=base.make_contexts(6,seed,position_jitter=.022)
    for i,z in enumerate(cs):
        z['color']=COLORS[i%3];z['context_id']=f'{seed}_{i:03d}'
    return cs
def run_profile():
    rows=[];cs=contexts_per_color(3,42560000)
    for arm in ('arm_a','arm_b'):
        for i,c in enumerate(cs,1):
            r=trial(c,arm,profile=True);rows.append(r);save('profile_baseline.json',rows)
            print(json.dumps({'suite':'baseline_profile','arm':arm,'i':i,'color':c['color'],'success':r['success'],'cycle':r['phase_times_s']['cycle'],'wall':r['wall_s']},ensure_ascii=False),flush=True)
            if not r['success'] or r['safety_events'] or r['collision_events'] or r['predicted_path_stop'] is not None:
                raise RuntimeError('baseline profile failure; stopping')
    return rows
def sweep_phase(phase=2,name='carry',factors=(1.10,1.25,1.50,1.75,2.00),arms=('arm_a','arm_b'),file_name=None):
    file_name=file_name or f'{name}_sweep.json'
    contexts=mixed_six(42562000);rows=[]
    for arm in arms:
        for c in contexts:
            r=trial(c,arm,1.0,False,phase);r['candidate']='baseline';rows.append(r)
            save(file_name,rows)
            print(json.dumps({'suite':f'{name}_sweep','arm':arm,'factor':1.0,'context':c['context_id'],'ok':r['success']},ensure_ascii=False),flush=True)
        for factor in factors:
            batch=[];failed_candidate=False
            for c in contexts:
                r=trial(c,arm,factor,False,phase);r['candidate']=name;batch.append(r);rows.append(r)
                print(json.dumps({'suite':f'{name}_sweep','arm':arm,'factor':factor,'context':c['context_id'],'ok':r['success'],'phase_s':r['phase_times_s'].get({1:'lift',2:'carry',3:'place_and_settle'}[phase]),'cycle':r['phase_times_s']['cycle']},ensure_ascii=False),flush=True)
                save(file_name,rows)
                if not r['success'] or r['safety_events'] or r['collision_events'] or r['predicted_path_stop'] is not None:
                    failed_candidate=True;break
            base_rows=[x for x in rows if x['arm']==arm and x.get('candidate')=='baseline' and x['context_id'] in {c['context_id'] for c in contexts}]
            valid=all(x['success'] and not x['safety_events'] and not x['collision_events'] and x['predicted_path_stop'] is None for x in batch)
            metric={1:'lift',2:'carry',3:'place_and_settle'}[phase]
            bmean=statistics.mean(x['phase_times_s'][metric] for x in base_rows)
            cmean=statistics.mean(x['phase_times_s'][metric] for x in batch if x['phase_times_s'][metric] is not None)
            print(json.dumps({'decision':f'{name}_candidate','arm':arm,'factor':factor,'valid_six':valid,'baseline_phase_s':bmean,'candidate_phase_s':cmean,'saving_s':bmean-cmean},ensure_ascii=False),flush=True)
            if failed_candidate:break
    return rows

def sweep_carry():return sweep_phase(2,'carry')
def sweep_carry_b():return sweep_phase(2,'carry',(1.10,1.25,1.50,1.75,2.00),('arm_b',),'carry_sweep_arm_b.json')
def sweep_lift():return sweep_phase(1,'lift',(1.10,1.25,1.50))
def sweep_place():return sweep_phase(3,'place',(1.10,1.25,1.50))
def sweep_early_withdraw():
    contexts=mixed_six(42562000);rows=[]
    for arm in ('arm_a','arm_b'):
        for withdraw in (False,True):
            batch=[]
            for c in contexts:
                r=trial(c,arm,withdraw=withdraw);r['candidate']='early_withdraw' if withdraw else 'baseline'
                batch.append(r);rows.append(r);save('early_withdraw_sweep.json',rows)
                print(json.dumps({'suite':'early_withdraw','arm':arm,'candidate':r['candidate'],
                    'context':c['context_id'],'ok':r['success'],'cycle_s':r['phase_times_s']['cycle'],
                    'withdraw_event':sum(e.get('event')=='early_withdraw_during_settle_started' for e in r['events']),
                    'rejected_event':sum(e.get('event')=='early_withdraw_during_settle_rejected' for e in r['events'])},ensure_ascii=False),flush=True)
                if not r['success'] or r['safety_events'] or r['collision_events'] or r['predicted_path_stop'] is not None:
                    break
            print(json.dumps({'decision':'early_withdraw','arm':arm,'candidate':r['candidate'],
                'n':len(batch),'successes':sum(x['success'] for x in batch),
                'cycle_s':statistics.mean(x['phase_times_s']['cycle'] for x in batch if x['phase_times_s']['cycle'] is not None),
                'mean_withdraw_started_s':statistics.mean(x['early_withdraw_started_s'] for x in batch if x['early_withdraw_started_s'] is not None) if any(x['early_withdraw_started_s'] is not None for x in batch) else None},ensure_ascii=False),flush=True)
    return rows
def combined_pilot():
    contexts=mixed_six(42562000);rows=[]
    for arm in ('arm_a','arm_b'):
        for candidate in ('baseline','combined'):
            for c in contexts:
                if candidate=='baseline':
                    r=trial(c,arm)
                else:
                    pos=base.position_for_arm(c,arm)
                    colors=(c['color'],'blue') if arm=='arm_a' else ('blue',c['color'])
                    raw=pair.run_pair_episode(seed=int(c['seed']),colors=colors,parallel=True,scene=SCENE,
                        active_arms=(arm,),initial_positions={arm:pos},controller_frame='local',
                        manager_workspace_overrides=WORKSPACE if arm=='arm_b' else None,
                        s1_tuning={arm:{'pace_scale':1.5}},vertical_lift_ik={arm:arm=='arm_b'},
                        phase_pace_scales={arm:{1:1.5,2:1.75}},withdraw_during_settle=True)
                    x=raw['arms'][arm]
                    r={'arm':arm,'color':c['color'],'context_id':c['context_id'],'seed':c['seed'],
                       'success':x['success'],'failure':x['failure'],'phase_times_s':x['phase_times_s'],
                       'safety_events':raw['safety_events'],'collision_events':raw['collision_events'],
                       'predicted_path_stop':raw['predicted_path_stop'],'max_joint_speed_rad_s':raw['max_joint_speed_rad_s'],
                       'max_joint_accel_20ms_rad_s2':raw['max_joint_accel_20ms_rad_s2'],
                       'cpu_s':raw['cpu_s'],'wall_s':raw['wall_s'],'events':raw['events'],
                       'early_withdraw_started_s':x['early_withdraw_started_s'],
                       'phase_pace_scales':x['phase_pace_scales'],'withdraw_during_settle':True}
                r['candidate']=candidate;rows.append(r);save('combined_pilot.json',rows)
                print(json.dumps({'suite':'combined_pilot','arm':arm,'candidate':candidate,
                    'context':c['context_id'],'ok':r['success'],'cycle_s':r['phase_times_s']['cycle'],
                    'safety':bool(r['safety_events'] or r['collision_events'] or r['predicted_path_stop'])},ensure_ascii=False),flush=True)
                if not r['success'] or r['safety_events'] or r['collision_events'] or r['predicted_path_stop'] is not None:
                    break
            batch=[z for z in rows if z['arm']==arm and z['candidate']==candidate]
            print(json.dumps({'decision':'combined_pilot','arm':arm,'candidate':candidate,'n':len(batch),
                'successes':sum(z['success'] for z in batch),'mean_cycle_s':statistics.mean(z['phase_times_s']['cycle'] for z in batch if z['phase_times_s']['cycle'] is not None)},ensure_ascii=False),flush=True)
    return rows
def carry_withdraw_arm_a():
    rows=[]
    for c in mixed_six(42562000):
        pos=base.position_for_arm(c,'arm_a')
        raw=pair.run_pair_episode(seed=int(c['seed']),colors=(c['color'],'blue'),parallel=True,scene=SCENE,
            active_arms=('arm_a',),initial_positions={'arm_a':pos},controller_frame='local',
            s1_tuning={'arm_a':{'pace_scale':1.5}},phase_pace_scales={'arm_a':{2:1.75}},
            withdraw_during_settle=True)
        x=raw['arms']['arm_a']; r={'arm':'arm_a','color':c['color'],'context_id':c['context_id'],'seed':c['seed'],
            'success':x['success'],'failure':x['failure'],'phase_times_s':x['phase_times_s'],
            'safety_events':raw['safety_events'],'collision_events':raw['collision_events'],
            'predicted_path_stop':raw['predicted_path_stop'],'max_joint_speed_rad_s':raw['max_joint_speed_rad_s'],
            'max_joint_accel_20ms_rad_s2':raw['max_joint_accel_20ms_rad_s2'],'cpu_s':raw['cpu_s'],
            'wall_s':raw['wall_s'],'events':raw['events'],'early_withdraw_started_s':x['early_withdraw_started_s'],
            'phase_pace_scales':x['phase_pace_scales'],'withdraw_during_settle':True,
            'candidate':'carry175_withdraw_original_lift'}
        rows.append(r);save('carry_withdraw_arm_a.json',rows)
        print(json.dumps({'suite':'carry_withdraw_a','context':c['context_id'],'ok':r['success'],
            'cycle_s':r['phase_times_s']['cycle'],'safety':bool(r['safety_events'] or r['collision_events'] or r['predicted_path_stop'])},ensure_ascii=False),flush=True)
        if not r['success'] or r['safety_events'] or r['collision_events'] or r['predicted_path_stop'] is not None: break
    return rows
def candidate_trial(ctx,arm,carry_factor=1.75):
    pos=base.position_for_arm(ctx,arm)
    colors=(ctx['color'],'blue') if arm=='arm_a' else ('blue',ctx['color'])
    phase_scales={2:float(carry_factor)}
    if arm=='arm_b': phase_scales[1]=1.5
    raw=pair.run_pair_episode(seed=int(ctx['seed']),colors=colors,parallel=True,scene=SCENE,
        active_arms=(arm,),initial_positions={arm:pos},controller_frame='local',
        manager_workspace_overrides=WORKSPACE if arm=='arm_b' else None,
        s1_tuning={arm:{'pace_scale':1.5}},vertical_lift_ik={arm:arm=='arm_b'},
        phase_pace_scales={arm:phase_scales},withdraw_during_settle=True)
    x=raw['arms'][arm]
    return {'arm':arm,'color':ctx['color'],'context_id':ctx['context_id'],'seed':ctx['seed'],
        'success':x['success'],'failure':x['failure'],'phase_times_s':x['phase_times_s'],
        'safety_events':raw['safety_events'],'collision_events':raw['collision_events'],
        'predicted_path_stop':raw['predicted_path_stop'],'max_joint_speed_rad_s':raw['max_joint_speed_rad_s'],
        'max_joint_accel_20ms_rad_s2':raw['max_joint_accel_20ms_rad_s2'],
        'cpu_s':raw['cpu_s'],'wall_s':raw['wall_s'],'early_withdraw_started_s':x['early_withdraw_started_s'],
        'phase_pace_scales':x['phase_pace_scales'],'withdraw_during_settle':True,
        'events':raw['events']}
def validation30():
    contexts=contexts_per_color(10,42570000,jitter=.022);rows=[]
    for arm in ('arm_a','arm_b'):
        for c in contexts:
            b=trial(c,arm); b['candidate']='baseline';rows.append(b);save('validation30_paired.json',rows)
            print(json.dumps({'suite':'validation30','arm':arm,'candidate':'baseline','context':c['context_id'],
                'ok':b['success'],'cycle_s':b['phase_times_s']['cycle']},ensure_ascii=False),flush=True)
            r=candidate_trial(c,arm);r['candidate']='optimized';rows.append(r);save('validation30_paired.json',rows)
            safe=not r['safety_events'] and not r['collision_events'] and r['predicted_path_stop'] is None
            print(json.dumps({'suite':'validation30','arm':arm,'candidate':'optimized','context':c['context_id'],
                'ok':r['success'],'safe':safe,'cycle_s':r['phase_times_s']['cycle']},ensure_ascii=False),flush=True)
            if not b['success'] or not r['success'] or not safe:
                print(json.dumps({'decision':'NO_GO','arm':arm,'context':c['context_id']},ensure_ascii=False),flush=True)
                break
        a=[x for x in rows if x['arm']==arm and x['candidate']=='baseline']
        z=[x for x in rows if x['arm']==arm and x['candidate']=='optimized']
        print(json.dumps({'decision':'validation30_summary','arm':arm,'paired_n':len(z),
            'baseline_successes':sum(x['success'] for x in a),'optimized_successes':sum(x['success'] for x in z),
            'baseline_mean_cycle_s':statistics.mean(x['phase_times_s']['cycle'] for x in a if x['phase_times_s']['cycle'] is not None),
            'optimized_mean_cycle_s':statistics.mean(x['phase_times_s']['cycle'] for x in z if x['phase_times_s']['cycle'] is not None)},ensure_ascii=False),flush=True)
        if len(z)<30 or not all(x['success'] and not x['safety_events'] and not x['collision_events'] and x['predicted_path_stop'] is None for x in z):
            break
    return rows
def final_validation():
    all_rows=[];contexts=contexts_per_color(30,42580000,jitter=.022)
    for arm in ('arm_a','arm_b'):
        arm_rows=[]
        for c in contexts:
            r=candidate_trial(c,arm);r['suite']='final_independent_90';r['candidate']='optimized'
            arm_rows.append(r);all_rows.append(r);save('final_independent_90.json',all_rows)
            print(json.dumps({'suite':'final_independent_90','arm':arm,'color':c['color'],
                'context':c['context_id'],'ok':r['success'],'safe':not bool(r['safety_events'] or r['collision_events'] or r['predicted_path_stop']),
                'cycle_s':r['phase_times_s']['cycle']},ensure_ascii=False),flush=True)
            if not r['success'] or r['safety_events'] or r['collision_events'] or r['predicted_path_stop'] is not None:
                save('final_independent_90.json',all_rows)
                print(json.dumps({'decision':'NO_GO','suite':'final_independent_90','arm':arm,
                    'context':c['context_id']},ensure_ascii=False),flush=True)
                return all_rows
        print(json.dumps({'decision':'arm_90_summary','arm':arm,'n':len(arm_rows),
            'successes':sum(r['success'] for r in arm_rows),
            'mean_cycle_s':statistics.mean(r['phase_times_s']['cycle'] for r in arm_rows if r['phase_times_s']['cycle'] is not None)},ensure_ascii=False),flush=True)
    rng=np.random.default_rng(42590000)
    ca=np.tile(np.asarray(COLORS,dtype=object),34)[:100];cb=np.tile(np.asarray(COLORS,dtype=object),34)[:100]
    rng.shuffle(ca);rng.shuffle(cb)
    parallel_rows=[]
    for i in range(100):
        seed=42590000+i
        ctxa=base.make_contexts(1,seed*2,position_jitter=.022)[0]
        ctxb=base.make_contexts(1,seed*2+1,position_jitter=.022)[0]
        pa=base.position_for_arm(ctxa,'arm_a');pb=base.position_for_arm(ctxb,'arm_b')
        raw=pair.run_pair_episode(seed=seed,colors=(str(ca[i]),str(cb[i])),parallel=True,scene=SCENE,
            active_arms=('arm_a','arm_b'),initial_positions={'arm_a':pa,'arm_b':pb},controller_frame='local',
            s1_tuning={'arm_a':{'pace_scale':1.5},'arm_b':{'pace_scale':1.5}},
            vertical_lift_ik={'arm_a':False,'arm_b':True},
            phase_pace_scales={'arm_a':{2:1.75},'arm_b':{1:1.5,2:1.75}},
            withdraw_during_settle=True,track_inter_arm_separation=True)
        row={'episode':i,'seed':seed,'colors':{'arm_a':str(ca[i]),'arm_b':str(cb[i])},
            'success':raw['success'],'sim_duration_s':raw['sim_duration_s'],'wall_s':raw['wall_s'],'cpu_s':raw['cpu_s'],
            'arms':raw['arms'],'inter_arm_separation':raw['inter_arm_separation'],
            'safety_events':raw['safety_events'],'collision_events':raw['collision_events'],
            'predicted_path_stop':raw['predicted_path_stop']}
        parallel_rows.append(row);save('final_parallel_100.json',parallel_rows)
        print(json.dumps({'suite':'final_parallel_100','episode':i,'ok':row['success'],
            'sim_duration_s':row['sim_duration_s'],'safety':bool(row['safety_events'] or row['collision_events'] or row['predicted_path_stop'])},ensure_ascii=False),flush=True)
        if not row['success'] or row['safety_events'] or row['collision_events'] or row['predicted_path_stop'] is not None:
            print(json.dumps({'decision':'NO_GO','suite':'final_parallel_100','episode':i},ensure_ascii=False),flush=True)
            break
    return all_rows
def replay_green_failure():
    ctx=[x for x in contexts_per_color(30,42580000,jitter=.022) if x['context_id']=='42580000_green_027'][0]
    rows=[]
    b=trial(ctx,'arm_a');b['candidate']='baseline';rows.append(b)
    print(json.dumps({'suite':'green_failure_replay','candidate':'baseline','ok':b['success'],
        'cycle_s':b['phase_times_s']['cycle'],'failure':b['failure'],'predicted_path_stop':b['predicted_path_stop']},ensure_ascii=False),flush=True)
    for factor in (1.5,1.25):
        r=candidate_trial(ctx,'arm_a',carry_factor=factor);r['candidate']=f'carry_{factor}'
        rows.append(r);save('green_failure_replay.json',rows)
        print(json.dumps({'suite':'green_failure_replay','candidate':r['candidate'],'ok':r['success'],
            'cycle_s':r['phase_times_s']['cycle'],'failure':r['failure'],'predicted_path_stop':r['predicted_path_stop']},ensure_ascii=False),flush=True)
        if not r['success'] or r['safety_events'] or r['collision_events'] or r['predicted_path_stop'] is not None: break
    return rows
def corrected_validation30_a():
    rows=[]
    contexts=contexts_per_color(10,42570000,jitter=.022)
    for c in contexts:
        b=trial(c,'arm_a');b['candidate']='baseline';rows.append(b);save('corrected_validation30_arm_a.json',rows)
        r=candidate_trial(c,'arm_a',carry_factor=1.5);r['candidate']='optimized_carry15';rows.append(r);save('corrected_validation30_arm_a.json',rows)
        safe=not r['safety_events'] and not r['collision_events'] and r['predicted_path_stop'] is None
        print(json.dumps({'suite':'corrected_validation30_arm_a','context':c['context_id'],
            'baseline_ok':b['success'],'optimized_ok':r['success'],'safe':safe,
            'baseline_cycle_s':b['phase_times_s']['cycle'],'optimized_cycle_s':r['phase_times_s']['cycle']},ensure_ascii=False),flush=True)
        if not b['success'] or not r['success'] or not safe: break
    cand=[x for x in rows if x['candidate']=='optimized_carry15']
    print(json.dumps({'decision':'corrected_validation30_arm_a','n':len(cand),
        'successes':sum(x['success'] for x in cand),
        'mean_cycle_s':statistics.mean(x['phase_times_s']['cycle'] for x in cand if x['phase_times_s']['cycle'] is not None)},ensure_ascii=False),flush=True)
    return rows
def final_corrected_validation():
    all_rows=[];contexts=contexts_per_color(30,42582000,jitter=.022)
    for arm in ('arm_a','arm_b'):
        arm_rows=[];factor=1.5 if arm=='arm_a' else 1.75
        for c in contexts:
            r=candidate_trial(c,arm,carry_factor=factor);r['suite']='corrected_final_independent_90';r['candidate']='optimized'
            arm_rows.append(r);all_rows.append(r);save('corrected_final_independent_90.json',all_rows)
            print(json.dumps({'suite':'corrected_final_independent_90','arm':arm,'color':c['color'],
                'context':c['context_id'],'ok':r['success'],'safe':not bool(r['safety_events'] or r['collision_events'] or r['predicted_path_stop']),
                'cycle_s':r['phase_times_s']['cycle']},ensure_ascii=False),flush=True)
            if not r['success'] or r['safety_events'] or r['collision_events'] or r['predicted_path_stop'] is not None:
                print(json.dumps({'decision':'NO_GO','suite':'corrected_final_independent_90','arm':arm,
                    'context':c['context_id']},ensure_ascii=False),flush=True)
                return all_rows
        print(json.dumps({'decision':'corrected_arm_90_summary','arm':arm,'n':len(arm_rows),
            'successes':sum(r['success'] for r in arm_rows),
            'mean_cycle_s':statistics.mean(r['phase_times_s']['cycle'] for r in arm_rows if r['phase_times_s']['cycle'] is not None)},ensure_ascii=False),flush=True)
    rng=np.random.default_rng(42592000)
    ca=np.tile(np.asarray(COLORS,dtype=object),34)[:100];cb=np.tile(np.asarray(COLORS,dtype=object),34)[:100]
    rng.shuffle(ca);rng.shuffle(cb);parallel_rows=[]
    for i in range(100):
        seed=42592000+i
        ctxa=base.make_contexts(1,seed*2,position_jitter=.022)[0]
        ctxb=base.make_contexts(1,seed*2+1,position_jitter=.022)[0]
        raw=pair.run_pair_episode(seed=seed,colors=(str(ca[i]),str(cb[i])),parallel=True,scene=SCENE,
            active_arms=('arm_a','arm_b'),initial_positions={'arm_a':base.position_for_arm(ctxa,'arm_a'),
                'arm_b':base.position_for_arm(ctxb,'arm_b')},controller_frame='local',
            manager_workspace_overrides=WORKSPACE,
            s1_tuning={'arm_a':{'pace_scale':1.5},'arm_b':{'pace_scale':1.5}},
            vertical_lift_ik={'arm_a':False,'arm_b':True},
            phase_pace_scales={'arm_a':{2:1.5},'arm_b':{1:1.5,2:1.75}},
            withdraw_during_settle=True,track_inter_arm_separation=True)
        row={'episode':i,'seed':seed,'colors':{'arm_a':str(ca[i]),'arm_b':str(cb[i])},
            'success':raw['success'],'sim_duration_s':raw['sim_duration_s'],'wall_s':raw['wall_s'],'cpu_s':raw['cpu_s'],
            'arms':raw['arms'],'inter_arm_separation':raw['inter_arm_separation'],
            'safety_events':raw['safety_events'],'collision_events':raw['collision_events'],
            'predicted_path_stop':raw['predicted_path_stop']}
        parallel_rows.append(row);save('corrected_final_parallel_100.json',parallel_rows)
        print(json.dumps({'suite':'corrected_final_parallel_100','episode':i,'ok':row['success'],
            'sim_duration_s':row['sim_duration_s'],'safety':bool(row['safety_events'] or row['collision_events'] or row['predicted_path_stop'])},ensure_ascii=False),flush=True)
        if not row['success'] or row['safety_events'] or row['collision_events'] or row['predicted_path_stop'] is not None:
            print(json.dumps({'decision':'NO_GO','suite':'corrected_final_parallel_100','episode':i},ensure_ascii=False),flush=True)
            break
    return all_rows
def parallel_pilot():
    pairs=[('blue','blue'),('green','green'),('red','red'),('blue','green'),('green','red'),('red','blue')]
    rows=[]
    for i,(ca,cb) in enumerate(pairs):
        seed=42591900+i
        xa=base.make_contexts(1,seed*2,.022)[0];xb=base.make_contexts(1,seed*2+1,.022)[0]
        raw=pair.run_pair_episode(seed=seed,colors=(ca,cb),parallel=True,scene=SCENE,
            active_arms=('arm_a','arm_b'),initial_positions={'arm_a':base.position_for_arm(xa,'arm_a'),
                'arm_b':base.position_for_arm(xb,'arm_b')},controller_frame='local',
            manager_workspace_overrides=WORKSPACE,
            s1_tuning={'arm_a':{'pace_scale':1.5},'arm_b':{'pace_scale':1.5}},
            vertical_lift_ik={'arm_a':False,'arm_b':True},
            phase_pace_scales={'arm_a':{2:1.5},'arm_b':{1:1.5,2:1.75}},
            withdraw_during_settle=True,track_inter_arm_separation=True)
        row={'episode':i,'seed':seed,'colors':{'arm_a':ca,'arm_b':cb},'success':raw['success'],
            'sim_duration_s':raw['sim_duration_s'],'arms':raw['arms'],'safety_events':raw['safety_events'],
            'collision_events':raw['collision_events'],'predicted_path_stop':raw['predicted_path_stop'],
            'inter_arm_separation':raw['inter_arm_separation']}
        rows.append(row);save('corrected_parallel_pilot.json',rows)
        print(json.dumps({'suite':'corrected_parallel_pilot','episode':i,'colors':row['colors'],
            'ok':row['success'],'sim_duration_s':row['sim_duration_s'],
            'safety':bool(row['safety_events'] or row['collision_events'] or row['predicted_path_stop'])},ensure_ascii=False),flush=True)
        if not row['success'] or row['safety_events'] or row['collision_events'] or row['predicted_path_stop'] is not None: break
    return rows
if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    mode=sys.argv[1] if len(sys.argv)>1 else 'profile'
    if mode=='profile':run_profile()
    elif mode=='carry_sweep':sweep_carry()
    elif mode=='carry_sweep_b':sweep_carry_b()
    elif mode=='lift_sweep':sweep_lift()
    elif mode=='place_sweep':sweep_place()
    elif mode=='early_withdraw':sweep_early_withdraw()
    elif mode=='combined_pilot':combined_pilot()
    elif mode=='carry_withdraw_a':carry_withdraw_arm_a()
    elif mode=='validation30':validation30()
    elif mode=='final_validation':final_validation()
    elif mode=='replay_green_failure':replay_green_failure()
    elif mode=='corrected_validation30_arm_a':corrected_validation30_a()
    elif mode=='final_corrected_validation':final_corrected_validation()
    elif mode=='parallel_pilot':parallel_pilot()
    else:raise SystemExit('mode must be profile, carry_sweep, carry_sweep_b, lift_sweep, or place_sweep')
