"""Shared physical slat conveyor, single inlet, reach-aware task dispatch."""
from pathlib import Path
from dataclasses import replace
import argparse,copy,csv,json,math,time,xml.etree.ElementTree as ET
import numpy as np,mujoco
import task_final_multi
from task4f27 import ReusableBodyPool,BoundedLifecycle,StreamTicket
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/shared_conveyor'
SPEED=.02
PITCH=.2
LENGTH=5.
SLATS=25

def install_async_dispatch(b,p):
    """Expose task admission at existing controller decision boundaries.

    No motion equations, gains, speed limits, grasp rules or collision checks
    change. A HOME-ready arm can accept a new owned ball while peers continue.
    """
    import inspect,sys
    source=inspect.getsource(p.pair_episode_steps)
    # inspect reads the frozen file; retain the multi-arm adapter changes.
    source=source.replace('len(colors) != 2','len(colors) != len(BALL_IDS)')
    source=source.replace('for arm_id in ("arm_a", "arm_b"):','for arm_id in BALL_IDS:')
    source=source.replace('color_by_arm = {"arm_a": colors[0], "arm_b": colors[1]}','color_by_arm = dict(zip(BALL_IDS, colors))')
    source=source.replace('[.20, -.58, .095], [1.08, .74, .72]','np.array([.20, -.58, .095])+SHIFT.get(arm_id,0), np.array([1.08, .74, .72])+SHIFT.get(arm_id,0)')
    anchor='        tick = control_index * simulation_step_steps'
    inject='''        for incoming_arm, payload in (residuals or {}).get("__assign__", {}).items():
            if not states[incoming_arm]["ready"] or states[incoming_arm]["failed"]:
                raise RuntimeError("attempted assignment to a busy arm")
            active_arms = tuple(dict.fromkeys((*active_arms, incoming_arm)))
            ball_by_arm[incoming_arm] = payload["body"]
            color_by_arm[incoming_arm] = payload["color"]
            positions[incoming_arm] = np.asarray(payload["position"], float)
            slots[incoming_arm] = np.zeros(3)
            states[incoming_arm] = new_state(incoming_arm)
            decision_intervals[incoming_arm] = DECISION_STEPS
            states[incoming_arm]["phase_times"]["start"] = float(sim.data.time)
            manager.arms[incoming_arm].available = True
            manager.arms[incoming_arm].workspace = payload["workspace"]
            manager.upsert_ball(dual.BallTrack(payload["body"],payload["color"],positions[incoming_arm].copy(),np.zeros(3),payload["color"],float("inf")))
            assign_t0=time.perf_counter()
            owner=manager.assign(payload["body"],float(sim.data.time),{incoming_arm:.5},{incoming_arm:9.},{incoming_arm:set(COLORS)})
            if owner!=incoming_arm:raise RuntimeError("new task ownership rejected")
            assignment_wall[incoming_arm]=(assign_t0,time.perf_counter())
            manager.transition(incoming_arm,dual.ArmMode.APPROACHING)
'''
    assert anchor in source
    source=source.replace(anchor,inject+anchor)
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'controller_task_admission.py').write_text(source,encoding='utf-8')
    exec(compile(source,'<shared-task-admission>','exec'),p.__dict__)
    source=inspect.getsource(b.run_pair_with_concurrent_outfeed)
    source=source.replace('__import__("task4f26a4_env")','__import__("final_env")')
    source=source.replace('sign=-1 if arm=="arm_a" else 1','sign=1 if arm=="arm_b" else -1')
    source=source.replace('frame=episode.send({})','frame=episode.send({"__assign__":sim.dispatch(states, tickets, rows_by_ticket, drained)})')
    exec(compile(source,'<shared-concurrent-dispatch>','exec'),b.__dict__)

def build(b,path):
    b.build_outfeed_scene(path,8)
    tree=ET.parse(path);root=tree.getroot();w=root.find('worldbody');act=root.find('actuator')
    # Move the existing near-side bin/chute assemblies away from the shared
    # pickup corridor. Their geometry and gravity-door mechanism are unchanged.
    for arm,shift in [('arm_a',0.),('arm_c',1.8),('arm_d',3.6)]:
        for color,x in [('red',.20),('blue',.40),('green',.60)]:
            body=w.find("body[@name='"+b.pair.BIN_BODY[arm][color]+"']")
            oldpos=np.fromstring(body.get('pos'),sep=' ');newpos=np.array([x+shift,-.44,oldpos[2]])
            delta=newpos-oldpos;body.set('pos',' '.join(map(str,newpos)))
            prefix='' if arm=='arm_a' else arm+'__'
            for node in w.findall('geom'):
                if node.get('name','').startswith(prefix+'outfeed_arm_a_'+color+'_'):
                    pos=np.fromstring(node.get('pos'),sep=' ')+delta;node.set('pos',' '.join(map(str,pos)))
    # Reuse the existing table-cutout builder at the relocated bins.
    for node in list(w):
        if 'outfeed_table_panel_' in node.get('name',''):w.remove(node)
    for index,(shift,owners) in enumerate([(0.,['arm_a','arm_b']),(1.8,['arm_c']),(3.6,['arm_d'])]):
        ET.SubElement(w,'geom',name='worktable',type='box',pos=f'{.25+shift} 0 .04',size='.85 .8 .04',rgba='.12 .17 .21 1',friction='.8 .005 .0001',solref='.004 1')
        bins=[(arm,c,w.find("body[@name='"+b.pair.BIN_BODY[arm][c]+"']"),1 if arm=='arm_b' else -1) for arm in owners for c in b.pair.COLORS]
        b._cut_table_openings(w,bins)
        for node in w.findall('geom'):
            if node.get('name','').startswith('outfeed_table_panel_'):node.set('name',f'shared_table_{index}_'+node.get('name'))
    belt=w.find("body[@name='conveyor']");belt.set('pos','0 -.20 .091')
    j=belt.find('joint');j.set('limited','false');j.attrib.pop('range',None)
    belt.find('geom').set('size','.10005 .065 .01')
    belt.find('geom').set('rgba','.045 .065 .085 1')
    for i in range(1,SLATS):
        part=copy.deepcopy(belt);part.set('name',f'conveyor_{i}');part.set('pos',f'{i*PITCH} -.20 .091')
        part.find('joint').set('name',f'conveyor_slide_{i}');part.find('geom').set('name',f'conveyor_surface_{i}')
        w.append(part)
        ET.SubElement(act,'velocity',name=f'conveyor_drive_{i}',joint=f'conveyor_slide_{i}',kv='80',ctrlrange='-.1 .1',forcerange='-50 50')
    # The existing table panels stay as support beneath the common belt.
    # A static gravity catch tray collects missed balls beyond the moving slats.
    ET.SubElement(w,'geom',name='terminal_tray',type='box',pos='5.20 -.20 -.64',size='.42 .24 .025',rgba='.32 .38 .42 1',friction='.8 .005 .0001')
    for y in (-.33,.17):ET.SubElement(w,'geom',name='terminal_rail_'+str(y),type='box',pos=f'5.2 {y} -.56',size='.44 .015 .10',rgba='.4 .45 .5 1')
    ET.SubElement(w,'geom',name='terminal_stop',type='box',pos='5.65 -.08 -.56',size='.015 .25 .10',rgba='.4 .45 .5 1')
    root.find('compiler').set('meshdir',str(ROOT/'vendor/franka_emika_panda/assets').replace('\\','/'))
    # Display-only connected metallic frame and feed hopper surround.
    for y in (-.27,.11):
        ET.SubElement(w,'geom',name='shared_visual_frame_'+str(y),type='box',pos=f'2.4 {y} .04',size='2.6 .018 .035',contype='0',conaffinity='0',mass='0',rgba='.35 .42 .46 1')
    for x in (.1,1.65,3.2,4.8):
        for y in (-.27,.11):ET.SubElement(w,'geom',name=f'shared_visual_leg_{x}_{y}',type='box',pos=f'{x} {y} -.32',size='.025 .025 .37',contype='0',conaffinity='0',mass='0',rgba='.2 .27 .31 1')
    visual=root.find('visual')
    ET.SubElement(visual,'headlight',ambient='.3 .3 .3',diffuse='.4 .4 .4') if visual.find('headlight') is None else None
    asset=root.find('asset');ET.SubElement(asset,'texture',name='shared_sky',type='skybox',builtin='gradient',rgb1='.15 .18 .21',rgb2='.35 .39 .43',width='512',height='3072')
    ET.indent(tree);tree.write(path,encoding='utf-8',xml_declaration=True)
    return path

def initialize(arms,folder):
    b=task_final_multi.setup(4,'existing');p=__import__('final_pair');env=__import__('final_env')
    p._inside_target=b.inside_bin
    install_async_dispatch(b,p)
    folder.mkdir(parents=True,exist_ok=True)
    scene=build(b,folder/'shared_conveyor.xml')
    surfaces={'conveyor'}|{f'conveyor_{i}' for i in range(1,SLATS)}
    Base=b.dual.DualArmSimulation
    class Sim(Base):
        def __init__(self,path):
            super().__init__(path);self.hook=None;self.wraps=0
            self.transport=[]
            for i in range(SLATS):
                suffix='' if i==0 else '_'+str(i)
                self.transport.append((self.data.joint('conveyor_slide'+suffix),self.model.actuator('conveyor_drive'+suffix).id,i*PITCH))
        def _robot_contact_violations(self,data,permitted_balls=None,permitted_bins=None,permitted_surfaces=None):
            expanded={a:(surfaces if 'conveyor' in s else s) for a,s in (permitted_surfaces or {}).items()}
            return super()._robot_contact_violations(data,permitted_balls,permitted_bins,expanded)
        def step(self,n=1,after_step=None):
            for _ in range(n):
                for joint,actuator,offset in self.transport:
                    # Reset belt elements only after they pass the terminal edge.
                    # No free-ball state is changed by the transport mechanism.
                    if offset+float(joint.qpos[0])>LENGTH:
                        joint.qpos[0]-=LENGTH;self.wraps+=1
                    self.data.ctrl[actuator]=SPEED
                super().step(1,after_step=after_step)
                if self.hook:self.hook(self)
            return self.safety_summary()
    sim=Sim(scene);b.configure_gates(sim)
    return b,p,env,sim

def run(count=10,arms=4,seed=42732031,transport=False):
    folder=OUT/('transport' if transport else f'{arms}arms_{count}_seed{seed}')
    b,p,env,sim=initialize(arms,folder)
    pool=ReusableBodyPool([f'ball_pool_{i:03d}' for i in range(8)])
    fp=(folder/'lifecycle.csv').open('w',newline='',encoding='utf-8');w=csv.DictWriter(fp,fieldnames=['time_s','ticket_id','status','details']);w.writeheader()
    def log(e):w.writerow({'time_s':e['time_s'],'ticket_id':e['ticket_id'],'status':e['status'],'details':json.dumps(e)});fp.flush()
    life=BoundedLifecycle(max_active=8,event_sink=log)
    rng=np.random.default_rng(seed);waiting={};records={};rows=[];poses=[];times=[];colors=[]
    emitted=0;nextfeed=0.;nextcapture=0.;misses=0;uses={};peak_parallel=0;current_states={}
    station={'arm_a':.34,'arm_b':.90,'arm_c':2.14,'arm_d':3.94}
    active_arms=tuple(station)[:arms]
    def feed(sim):
        nonlocal emitted,nextfeed,nextcapture,misses
        now=float(sim.data.time)
        if any(a['violation'] or a['governor'].violation for a in sim.arms.values()):
            raise RuntimeError('safety fault during shared-conveyor operation')
        if emitted<count and pool.free_count and now>=nextfeed:
            # Single inlet interlock; never initialize an active body in flight.
            occupied=any(np.linalg.norm(sim.data.body(r['body_id']).xpos[:2]-np.array([.18,-.20]))<.075 for r in records.values() if not r.get('discharged'))
            if not occupied:
                ticket=StreamTicket(emitted,f'shared_{emitted:05d}',str(rng.choice(p.COLORS)),now,(.18,-.20,.145))
                body=pool.acquire(ticket.ball_id);uses[body]=uses.get(body,0)+1
                b._set_ball(sim,body,ticket.position_xyz_m,ticket.color)
                life.add(ticket,int(body[-3:]),now)
                rec={'ticket':ticket,'body_id':body,'target':active_arms[emitted%len(active_arms)],'feed_s':now,'color':ticket.color,'feed_x':.18,'body_use_count':uses[body]}
                waiting[ticket.ball_id]=rec;records[ticket.ball_id]=rec
                emitted+=1;nextfeed=now+8.
        for tid,rec in list(waiting.items()):
            pos=sim.data.body(rec['body_id']).xpos
            if pos[0]>4.85 and pos[2]<-.50 and b.ball_speed(sim,rec['body_id'])<.025:
                misses+=1;life.transition(tid,'MISSED',now,exit_xyz=pos.tolist())
                pool.verify_discharge(rec['body_id'],tid,outside_bin=True,on_outfeed=True,speed_m_s=b.ball_speed(sim,rec['body_id']))
                life.transition(tid,'DISCHARGED',now,exit='terminal');pool.release(rec['body_id'],tid)
                rec['discharged']=True;waiting.pop(tid)
        if now>=nextcapture:
            times.append(now);poses.append(sim.data.qpos.copy());colors.append(sim.model.geom_rgba.astype(np.float32));nextcapture+=1/30
    sim.hook=feed
    started=time.perf_counter();initial={a:sim.joint_positions(a).copy() for a in sim.arms}
    try:
        if transport:
            while sim.data.time<12.:sim.step(1)
            rec=next(iter(records.values()));pos=sim.data.body(rec['body_id']).xpos.copy()
            result={'transport_pass':bool(pos[0]>.30 and abs(pos[1]+.20)<.1),'initial_x':.18,'final_xyz':pos.tolist(),'physical_drive':'velocity-actuated slats; contact friction','ball_position_writes':'initialization at shared inlet only','wraps':sim.wraps,'safety':sim.safety_summary()}
        else:
            while len(rows)+misses<count and sim.data.time<800.:
                picks={}
                for tid,rec in waiting.items():
                    arm=rec['target'];x=sim.data.body(rec['body_id']).xpos[0]
                    # A missed pickup window passes the still-unowned ball to
                    # the next reachable station. Bodies remain on the belt.
                    upper=.10
                    if x>station[arm]+upper:
                        remaining=[a for a in active_arms if station[a]>x+.03]
                        if remaining:arm=rec['target']=remaining[0]
                    if arm not in picks and station[arm]-.005<=x<=station[arm]+upper:
                        picks[arm]=(tid,rec)
                if not picks:
                    sim.step(1);continue
                # Inlet queue is bounded by the fixed pool. Gate closure is a
                # measured interlock before a new target can be assigned.
                for arm,(tid,rec) in picks.items():
                    aid=sim.model.actuator('drain_gate_'+arm+'_'+rec['color']+'_act').id;sim.data.ctrl[aid]=0.
                starts=[];identifiers={};slots={};tickets=[];byticket={}
                for arm,(tid,rec) in picks.items():
                    ticket=rec['ticket'];rec['arm']=arm
                    life.transition(tid,'RESERVED',float(sim.data.time),owner=arm,body_id=rec['body_id'])
                    life.transition(tid,'PICKING',float(sim.data.time));waiting.pop(tid)
                    pos=sim.data.body(rec['body_id']).xpos.copy()
                    starts.append(env.Start(seed+ticket.sequence,arm,ticket.color,tuple(pos),SPEED,0.))
                    identifiers[arm]=rec['body_id'];slots[arm]=(0.,0.);tickets.append(ticket);byticket[tid]=rec
                    rec['pickup_x']=float(pos[0]);rec['pickup_s']=float(sim.data.time)
                peak_parallel=max(peak_parallel,len(picks))
                episode_start=float(sim.data.time)
                def dispatch(states,ongoing,by_id,finished):
                    nonlocal peak_parallel
                    now=float(sim.data.time);cmd={}
                    if now-episode_start>14.:return cmd
                    for tid,rec in list(waiting.items()):
                        arm=rec['target'];x=float(sim.data.body(rec['body_id']).xpos[0])
                        if arm in cmd or not states[arm]['ready'] or states[arm]['failed']:continue
                        if any(t.ball_id not in finished and by_id[t.ball_id]['arm']==arm for t in ongoing):continue
                        if not station[arm]-.005<=x<=station[arm]+.10:continue
                        gate='drain_gate_'+arm+'_'+rec['color']+'_joint'
                        if abs(float(sim.data.joint(gate).qpos[0]))>.025:continue
                        ticket=rec['ticket'];rec['arm']=arm;rec['pickup_x']=x;rec['pickup_s']=now
                        life.transition(tid,'RESERVED',now,owner=arm,body_id=rec['body_id']);life.transition(tid,'PICKING',now)
                        waiting.pop(tid);ongoing.append(ticket);by_id[tid]=rec
                        pos=sim.data.body(rec['body_id']).xpos.copy()
                        low=np.array([station[arm]-.2,-.24,.08]);high=np.array([station[arm]+.2,.1,.4])
                        if arm=='arm_b':low[0]=.81;high[0]=1.02
                        cmd[arm]={'body':rec['body_id'],'color':rec['color'],'position':pos,'workspace':(low,high)}
                    peak_parallel=max(peak_parallel,sum(not s['ready'] and not s['failed'] for s in states.values())+len(cmd))
                    return cmd
                sim.dispatch=dispatch
                def state_frame(world,states):
                    current_states.clear();current_states.update(states)
                    for rec in byticket.values():
                        st=states[rec['arm']]
                        if st['ready'] and abs(st['phase_times']['start']-rec['pickup_s'])<.03:
                            rec['arm_ready_s']=st['phase_times'].get('ready',float(world.data.time))
                import task4f27_probe
                result,drained=b.run_pair_with_concurrent_outfeed(sim,starts,identifiers,slots,tickets,byticket,pool,life,
                    lambda *args:None,task4f27_probe.planner,drain_after_placement=True,frame_callback=state_frame)
                if result['safety_events'] or result['collision_events'] or result['predicted_path_stop']:raise RuntimeError('safety stop: '+str(result['events'][-3:]))
                for ticket in tickets:
                    rec=byticket[ticket.ball_id];arm=rec['arm']
                    if not result['arms'][arm]['success'] or ticket.ball_id not in drained:raise RuntimeError('sort failed: '+str(result['arms'][arm]))
                    rec['discharged']=True
                    rows.append({'ticket':ticket.ball_id,'arm':arm,'color':ticket.color,'body_id':rec['body_id'],'feed_s':rec['feed_s'],'pickup_s':rec['pickup_s'],'arm_ready_s':rec.get('arm_ready_s',drained[ticket.ball_id]['discharged_s']),'pickup_x':rec['pickup_x'],'physical_distance_m':rec['pickup_x']-.18,'discharged_s':drained[ticket.ball_id]['discharged_s'],'reused':rec['body_use_count']>1})
                print(json.dumps({'requested':count,'sorted':len(rows),'fed':emitted,'sim_s':float(sim.data.time),'arms':arms,'peak_parallel':peak_parallel}),flush=True)
            result={'requested':count,'fed':emitted,'sorted':len(rows),'discharged':len(rows),'missed':misses,'success':len(rows)==count,'sim_time_s':float(sim.data.time),'throughput_balls_min':len(rows)*60/sim.data.time,'pool_size':8,'pool_reuses':sum(max(0,v-1) for v in uses.values()),'peak_parallel_arms':peak_parallel,'safety_events':0,'resets':0,'body_count':sim.model.nbody,'wall_s':time.perf_counter()-started,'single_inlet':[.18,-.20,.145],'belt_speed':SPEED,'feed_interval_s':8.,'belt_wraps':sim.wraps}
        (folder/'summary.json').write_text(json.dumps(result,indent=2))
        if rows:
            with (folder/'sorting.csv').open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        np.savez_compressed(folder/'motion.npz',time=np.array(times),qpos=np.array(poses),rgba=np.array(colors,dtype=np.float32))
        print(json.dumps(result,indent=2))
    except Exception as exc:
        (folder/'failure.json').write_text(json.dumps({'error':str(exc),'sim_s':float(sim.data.time),'sorted':len(rows),'safety':sim.safety_summary()},indent=2,default=str));raise
    finally:fp.close()

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--arms',type=int,choices=[2,3,4],default=4);ap.add_argument('--count',type=int,default=10);ap.add_argument('--seed',type=int,default=42732031);ap.add_argument('--transport',action='store_true');a=ap.parse_args()
    if not 1<=a.count<=30:ap.error('short experiments require 1 to 30 balls')
    run(a.count,a.arms,a.seed,a.transport)
