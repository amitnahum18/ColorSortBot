"""At most three configuration-only showcase pilots; reuse shared-line control."""
from pathlib import Path
import argparse,csv,json,time
import numpy as np,mujoco
import task_final_multi
ROOT=Path(__file__).resolve().parent
CONFIGS={6:(12,5.0,42733006),10:(16,4.5,42733010),15:(20,4.2,42733015)}

def pilot(cap):
    count,interval,seed=CONFIGS[cap]
    output=f'results/showcase33/cap_{cap}'
    changes=[
      ("OUT=ROOT/'results/shared_conveyor'",f"OUT=ROOT/'{output}'"),
      ('LENGTH=5.','LENGTH=6.'),
      ('SLATS=25',f'SLATS=30\nBELT_START=-1.\nINLET_X=-.82\nPOOL_SIZE={cap}\nFEED_INTERVAL={interval}'),
      ('b.build_outfeed_scene(path,8)','b.build_outfeed_scene(path,POOL_SIZE)'),
      ("set('pos','0 -.20 .091')","set('pos',f'{BELT_START} -.20 .091')"),
      ("f'{i*PITCH} -.20 .091'","f'{BELT_START+i*PITCH} -.20 .091'"),
      ('id,i*PITCH))','id,BELT_START+i*PITCH))'),
      ('>LENGTH:', '>BELT_START+LENGTH:'),
      ('range(8)', 'range(POOL_SIZE)'),
      ('BoundedLifecycle(max_active=8,', 'BoundedLifecycle(max_active=POOL_SIZE,'),
      ('np.array([.18,-.20])','np.array([INLET_X,-.20])'),
      ('now,(.18,-.20,.145)','now,(INLET_X,-.20,.145)'),
      ("'feed_x':.18", "'feed_x':INLET_X"),
      ('nextfeed=now+8.', 'nextfeed=now+FEED_INTERVAL'),
      ("'initial_x':.18", "'initial_x':INLET_X"),
      ("rec['pickup_x']-.18", "rec['pickup_x']-INLET_X"),
      ("'pool_size':8", "'pool_size':POOL_SIZE"),
      ("'single_inlet':[.18,-.20,.145]", "'single_inlet':[INLET_X,-.20,.145]"),
      ("'feed_interval_s':8.", "'feed_interval_s':FEED_INTERVAL"),
      ("pos=f'2.4 {y} .04',size='2.6 .018 .035'","pos=f'2.0 {y} .04',size='3.1 .018 .035'"),
      ('for x in (.1,1.65,3.2,4.8):','for x in (-.9,.1,1.65,3.2,4.8):'),
      ('emitted=0;nextfeed=0.;nextcapture=0.;','phases=[];actives=[];onbelt=[]\n    emitted=0;nextfeed=0.;nextcapture=0.;'),
      ("times.append(now);poses.append(sim.data.qpos.copy());colors.append(sim.model.geom_rgba.astype(np.float32));nextcapture+=1/30",'''times.append(now);poses.append(sim.data.qpos.copy());colors.append(sim.model.geom_rgba.astype(np.float32));nextcapture+=1/30
            phases.append([int(current_states.get(a,{}).get('phase',-1)) if current_states.get(a,{}).get('active') and not current_states.get(a,{}).get('ready') else -1 for a in ('arm_a','arm_b','arm_c','arm_d')])
            actives.append(len(pool.owned))
            onbelt.append(sum(abs(sim.data.body(body).xpos[1]+.20)<.07 and sim.data.body(body).xpos[2]<.17 and -1.1<sim.data.body(body).xpos[0]<5.1 for body in pool.owned))'''),
      ('rgba=np.array(colors,dtype=np.float32))','rgba=np.array(colors,dtype=np.float32),phase=np.array(phases,dtype=np.int8),active_count=np.array(actives,dtype=np.int8),belt_count=np.array(onbelt,dtype=np.int8))')]
    arrival_recipe=None
    if cap==15:
        # A real paced batch workload fills the longer upstream buffer before
        # reaching the stations. The task manager and arm clocks are untouched.
        arrival_recipe=[0.,4.2,8.4,12.6,20.,24.2,28.4,32.6,60.,64.2,103.,107.2,160.,167.,171.2,175.4,198.,202.2,206.4,210.6]
        changes.append(('LENGTH=6.','LENGTH=7.2'))
        changes.append(('SLATS=30\nBELT_START=-1.\nINLET_X=-.82',f'SLATS=36\nBELT_START=-2.2\nINLET_X=-2.02\nFEED_TIMES={arrival_recipe!r}'))
        changes.append(('nextfeed=now+FEED_INTERVAL','nextfeed=FEED_TIMES[emitted] if emitted<len(FEED_TIMES) else math.inf'))
        changes.append(("pos=f'2.0 {y} .04',size='3.1 .018 .035'","pos=f'1.4 {y} .04',size='3.7 .018 .035'"))
        changes.append(('for x in (-.9,.1,1.65,3.2,4.8):','for x in (-2.1,-.9,.1,1.65,3.2,4.8):'))
    changes.append(('-1.1<sim.data.body(body).xpos[0]<5.1','BELT_START-.1<sim.data.body(body).xpos[0]<5.1'))
    runtime=task_final_multi.module('high_load_runtime','task_shared_conveyor.py',changes)
    folder=ROOT/output/f'4arms_{count}_seed{seed}'
    folder.mkdir(parents=True,exist_ok=True)
    config={'name':'High-Load Showcase','active_ball_capacity':cap,'pilot_ball_count':count,'feed_interval_s':interval,'belt_speed_command_m_s':.02,'inlet_xyz':[-.82,-.20,.145],'belt_extent_x_m':[-1.,5.],'arm_controller':'unchanged shared-line controller','manager':'unchanged reach-window asynchronous dispatcher','seed':seed,'no_new_training':True}
    if arrival_recipe:
        config.update(inlet_xyz=[-2.02,-.20,.145],belt_extent_x_m=[-2.2,5.],feed_mode='paced batch arrivals',scheduled_arrivals_s=arrival_recipe)
    (folder/'showcase_config.json').write_text(json.dumps(config,indent=2))
    try:runtime.run(count,4,seed,False)
    except Exception as exc:
        (folder/'pilot_outcome.json').write_text(json.dumps({'completed':False,'error':str(exc),'config':config},indent=2));raise
    analyze(folder)

def analyze(folder):
    config=json.loads((folder/'showcase_config.json').read_text())
    cap=config['active_ball_capacity']
    d=json.loads((folder/'summary.json').read_text())
    with np.load(folder/'motion.npz') as data:
        q=data['qpos'];t=data['time'];ph=data['phase'];active=data['active_count'];belt=data['belt_count']
    model=mujoco.MjModel.from_xml_path(str(folder/'shared_conveyor.xml'))
    moving=[]
    for prefix in ('','arm_b__','arm_c__','arm_d__'):
        ids=[int(model.joint(prefix+f'joint{i}').qposadr[0]) for i in range(1,8)]
        moving.append(np.max(abs(np.diff(q[:,ids],axis=0)/np.diff(t)[:,None]),axis=1)>.08)
    parallel=np.sum(moving,axis=0)
    busy=np.sum(ph>=0,axis=1)
    moving_balls=[]
    for i in range(cap):
        adr=int(model.joint(f'ball_pool_joint_{i:03d}').qposadr[0]);xyz=q[:,adr:adr+3]
        vx=np.diff(xyz[:,0])/np.diff(t)
        moving_balls.append((xyz[1:,0]>config['belt_extent_x_m'][0]-.1)&(xyz[1:,0]<5.1)&(abs(xyz[1:,1]+.20)<.07)&(xyz[1:,2]<.17)&(xyz[1:,2]>.11)&(vx>.003)&(vx<.06))
    moving_balls_peak=int(np.sum(moving_balls,axis=0).max())
    window=90
    if len(parallel)>=window:
        # Prefer genuine four-arm sorting activity (including placement holds),
        # then measured joint motion, then visible balls. No task is retimed.
        frame_score=1000*(busy[1:]==4)+100*(parallel==4)+20*(busy[1:]==3)+parallel+.03*belt[1:]
        score=np.convolve(frame_score,np.ones(window),mode='valid')
        start=int(np.argmax(score));hook_s=float(t[start+1])
        minimum=int(np.min(parallel[start:start+window]))
    else:hook_s=0.;minimum=0
    d.update(config=config,observed_active_balls_peak=int(active.max()),observed_on_belt_peak=int(belt.max()),measured_moving_balls_on_belt_peak=moving_balls_peak,measured_moving_arms_peak=int(parallel.max()),sorting_task_concurrency_peak=int(busy.max()),four_arms_in_sorting_tasks_s=float(np.sum(np.diff(t)[busy[1:]==4])),four_arms_moving_s=float(np.sum(np.diff(t)[parallel==4])),two_or_more_moving_s=float(np.sum(np.diff(t)[parallel>=2])),best_hook_sim_s=hook_s,minimum_moving_arms_in_best_3s=minimum)
    select=(t>=hook_s)&(t<hook_s+3)
    d['hook_minimum_active_sorting_tasks']=int(busy[select].min())
    d['hook_minimum_balls_on_belt']=int(belt[select].min())
    rows=list(csv.DictReader((folder/'sorting.csv').open()))
    feed_times=sorted(float(r['feed_s']) for r in rows)
    d['observed_feed_times_s']=feed_times
    if config.get('feed_mode')=='paced batch arrivals':
        d['feed_interval_s']=None
        d['minimum_scheduled_feed_spacing_s']=config['feed_interval_s']
        d['config']['feed_interval_interpretation']='minimum scheduled spacing; actual arrivals follow scheduled_arrivals_s'
    d['per_arm_sorted']={a:sum(r['arm']==a for r in rows) for a in ('arm_a','arm_b','arm_c','arm_d')}
    owners={};done=set();sorted_ids=set();reuses=0
    for event in csv.DictReader((folder/'lifecycle.csv').open()):
        detail=json.loads(event['details']);ticket=event['ticket_id']
        if event['status']=='RESERVED':
            body=detail['body_id'];prior=owners.get(body)
            if prior:assert prior in done;reuses+=1
            owners[body]=ticket
        elif event['status']=='SORTED':sorted_ids.add(ticket)
        elif event['status']=='DISCHARGED':assert ticket in sorted_ids;done.add(ticket)
    assert len(done)==d['sorted'] and reuses==d['pool_reuses']
    d['reuse_audit']={'passed':True,'verified_reuses':reuses,'unique_physical_bodies':len(owners)}
    (folder/'showcase_analysis.json').write_text(json.dumps(d,indent=2))
    print(json.dumps(d,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cap',type=int,choices=[6,10,15],required=True);a=p.parse_args();pilot(a.cap)
