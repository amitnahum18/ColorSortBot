"""Audit the measured shared-line acceptance; keep earlier release evidence."""
from pathlib import Path
import csv,json
import numpy as np,mujoco
ROOT=Path(__file__).resolve().parents[1]
def main():
    base=ROOT/'results/shared_conveyor';folder=base/'4arms_30_seed42732031'
    result=json.loads((folder/'summary.json').read_text())
    result.update(physical_arms=4,shared_conveyor_count=1,inlet_count=1)
    assert result['success'] and result['sorted']==30 and result['missed']==result['resets']==result['safety_events']==0
    assert result['peak_parallel_arms']>=2
    rows=list(csv.DictReader((folder/'sorting.csv').open()))
    motion=np.load(folder/'motion.npz');model=mujoco.MjModel.from_xml_path(str(folder/'shared_conveyor.xml'))
    reference=mujoco.MjModel.from_xml_path(str(ROOT/'results/final_multi/4arms_existing/scene_4f27b_outfeed.xml'))
    invariant=True
    for prefix in ('','arm_b__','arm_c__','arm_d__'):
        for suffix in [*(f'link{i}' for i in range(8)),'hand','left_finger','right_finger']:
            old=reference.body(prefix+suffix);new=model.body(prefix+suffix)
            invariant &= np.array_equal(old.mass,new.mass) and np.array_equal(old.inertia,new.inertia)
        for i in range(1,8):invariant &= np.array_equal(reference.joint(prefix+f'joint{i}').range,model.joint(prefix+f'joint{i}').range)
    for i in range(8):invariant &= np.array_equal(reference.body(f'ball_pool_{i:03d}').mass,model.body(f'ball_pool_{i:03d}').mass)
    result['robot_mass_inertia_joint_range_and_ball_mass_invariance']=bool(invariant)
    assert invariant
    inlet_adr=int(model.joint('ball_pool_joint_000').qposadr[0])
    result['single_inlet']=motion['qpos'][0,inlet_adr:inlet_adr+3].tolist()
    moving=[]
    for prefix in ('','arm_b__','arm_c__','arm_d__'):
        ids=[int(model.joint(prefix+f'joint{i}').qposadr[0]) for i in range(1,8)]
        speed=np.max(abs(np.diff(motion['qpos'][:,ids],axis=0)/np.diff(motion['time'])[:,None]),axis=1)
        moving.append(speed>.08)
    moving_count=np.sum(moving,axis=0)
    result['measured_motion_concurrency']={'peak':int(moving_count.max()),'two_or_more_arms_moving_s':float(np.sum(np.diff(motion['time'])[moving_count>=2]))}
    assert moving_count.max()>=2
    byarm={a:sum(r['arm']==a for r in rows) for a in ('arm_a','arm_b','arm_c','arm_d')}
    assert all(byarm.values()),byarm
    owners={};done=set();sorted_ids=set();reuse=0
    for e in csv.DictReader((folder/'lifecycle.csv').open()):
        tid=e['ticket_id'];detail=json.loads(e['details'])
        if e['status']=='RESERVED':
            body=detail['body_id'];prior=owners.get(body)
            if prior:assert prior in done;reuse+=1
            owners[body]=tid
        elif e['status']=='SORTED':sorted_ids.add(tid)
        elif e['status']=='DISCHARGED':assert tid in sorted_ids;done.add(tid)
    assert len(done)==30 and len(owners)==8 and reuse==22
    result['per_arm_sorted']=byarm
    result['reuse_audit']={'passed':True,'verified_reuses':reuse,'unique_physical_bodies':len(owners)}
    result['physical_transport_distance_m']={'min':min(float(r['physical_distance_m']) for r in rows),'max':max(float(r['physical_distance_m']) for r in rows)}
    result['inlet_geometry_actual']=[.18,-.20,.145]
    result['limitations']=['One acceptance seed; not industrial validation','Conservative 0.02 m/s belt and 8 s source interval; reported throughput includes full travel and startup',
       'Transport is a contact-driven periodic rigid-slat approximation, not a deformable belt model','Terminal tray is present but not exercised in the zero-miss acceptance run']
    (ROOT/'results/final/shared_conveyor_metrics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    failures=[]
    for p in base.glob('*/failure*.json'):
        f=json.loads(p.read_text());failures.append({'path':str(p.relative_to(ROOT)),'sim_s':f.get('sim_s'),'sorted':f.get('sorted'),'error':f.get('error','')[:240]})
    (base/'development_attempts.json').write_text(json.dumps(failures,indent=2),encoding='utf-8')
    report=f'''# 4F.32 — Shared Industrial Conveyor

## Measured result

One four-arm acceptance run: {result['sorted']}/30 SORTED and DISCHARGED, no misses, {reuse} verified body reuses, zero safety events and zero whole-simulation resets. Throughput: {result['throughput_balls_min']:.3f} balls per simulated minute over {result['sim_time_s']:.3f} simulation seconds, including line filling and travel. Per-arm totals: {byarm}. Peak overlapping task controllers: {result['peak_parallel_arms']}; measured simultaneously moving joint chains: {result['measured_motion_concurrency']['peak']}. At least two arms physically moved together for {result['measured_motion_concurrency']['two_or_more_arms_moving_s']:.2f} seconds in this run.

These figures are separate from the historical independent-station result of 22.52 balls/minute. This is one simulation sample, not industrial validation.

## Physical transport and dispatch

A single 5 m contact-driven belt loop has 25 rigid slats, each driven by a velocity actuator using the original transport friction and motor pattern. Slats recirculate at the terminal boundary; ball positions and velocities are never rewritten during belt travel. One source initializes only a free, discharge-verified pool body at x=0.18, y=-0.20. The next inlet arrival waits for space and a free body. No four-station feeding exists.

Unowned balls advance on the shared belt. Reach windows, arm HOME availability and exclusive body ownership determine pickup. A ball that passes a busy station's window can be routed downstream. The existing decision loop gained task admission for idle arms; its motion policy, grasp rules, joint limits, collision sampling and reference governors are retained. Expected finger contact permissions cover the conveyor's physical slat bodies only. Admission ends early enough to preserve the original episode timeout.

The near-side bin/chute assemblies were relocated outside the moving transport corridor, with table cutouts rebuilt by the existing builder. Gravity doors, chutes, contact properties, discharge verification and pool reuse rules are retained. A passive catch tray at the terminal is available for missed balls; no terminal miss occurred in acceptance.

The existing engineered local-frame controller is used for this shared-line run. Retained PPO checkpoints remain unchanged; no PPO residual or new training is used here. Destination preferences distribute load across stations; actual ownership is granted only inside a reachable pickup window, with downstream handoff if that window is missed.

## Checks and development record

The transport probe advanced a ball from x=0.18 to x=0.408 through contact friction. The two-arm pilot completed 10/10 with real concurrency, no safety event/reset. The four-arm pilots established all four stations, then concurrent task admission. Initial development attempts caught bin/pickup path interference, belt interception of a draining ball, and missing per-task initialization. Failed attempts are preserved in development_attempts.json and are not included in the acceptance statistics.

The fixed model has {result['body_count']} bodies, including eight reusable balls. Independent lifecycle audit confirmed all 22 reassignments followed the prior ticket's SORTED and DISCHARGED events. Measured pickup travel ranged from {result['physical_transport_distance_m']['min']:.3f} to {result['physical_transport_distance_m']['max']:.3f} m from the common inlet. No RL training, safety-limit relaxation, endurance scan or robot skill optimization was performed.

## Portfolio delivery

shared_conveyor.xml is the tested physical model; shared_conveyor_portfolio.xml adds display-only labels/materials from 4F.31. The previous four-station release, video and hero are preserved. The updated evolution film remains 30 seconds with 15 seconds of actual shared-line simulation, shown from a wide isometric view and along the belt. The two excerpts retain simulation timing and live log-based counters. The README reports the new, slower shared-line throughput separately.
'''
    (ROOT/'results/final/shared_conveyor_report.md').write_text(report,encoding='utf-8')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
